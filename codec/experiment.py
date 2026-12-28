"""Repository paths, configuration I/O, execution recipes, checkpoint state, selection serialization, and experiment construction."""


from __future__ import annotations


from collections.abc import Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import subprocess
from typing import Literal, NamedTuple, TypeAlias

import torch
from torch.utils._pytree import tree_leaves
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQConfig

from codec.metrics import PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES
from codec.presentation import (
    TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
    TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
    TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_MODEL_STATE_SCOPE,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
    task_basis_selection_for_step,
)
from codec.runtime import open_frozen_epsilon_ztc_online_runtime
from codec.task_basis_source_operations import open_task_basis_source
from src.artifact_publication import atomic_binary_publication
from src.data.dataset_service import (
    DecodedTensorCache,
    dataset_discovery_config_from_mapping,
    dataset_discovery_config_mapping,
)
from src.data.frozen_epsilon_ztc_model_artifact import (
    frozen_epsilon_ztc_model_artifact_reference_from_mapping,
    frozen_epsilon_ztc_model_artifact_reference_mapping,
)
from src.data.header import (
    CurrentEpsilonPDF,
    FrozenEpsilonPDF,
    LogLinearPDF,
    PDF,
    PriorPDF,
    UniformPDF,
    canonical_json_sha256,
    same_pdf,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_members_from_mapping,
)
from src.data.task_basis_types import (
    Budget,
    Selection,
    UniformBudget,
    budget_interval,
)
from src.dnn.modules.epsilon_ztc_estimator import EpsilonZTCEstimatorConfig
from src.dnn.modules.sparse_packed_attention import ProjectedAttentionConfig
from src.dnn.modules.task_basis_modules import GraphFieldRVQConfig
from src.dnn.modules.task_basis_modules import (
    TaskBasisSITConfig,
    TaskBasisSpectralTokenizer,
    TaskBasisTransformerConfig,
)
from src.literal_json import literal_json_loads
from src.literal_numeric import literal_fields, literal_integer, literal_string


# --- repository_paths ---

ROOT = Path(__file__).resolve().parents[1]


def repository_reference(
    path: str | Path,
    *,
    root: Path = ROOT,
    require_relative: bool = False,
) -> str:
    match path:
        case (str() | Path()) as value:
            candidate = Path(value)
        case malformed:
            raise TypeError(f"evidence reference is not text: {malformed!r}")
    match require_relative:
        case True:
            match (candidate.is_absolute(), ".." in candidate.parts, candidate.parts):
                case (False, False, (_first, *_remaining)):
                    return candidate.as_posix()
                case _:
                    raise ValueError(
                        f"evidence reference is not repository-relative: {candidate}"
                    )
        case False:
            return candidate.expanduser().resolve().relative_to(root).as_posix()


def repository_revision() -> str:
    """Return the committed revision that owns the executing checkout."""

    return subprocess.check_output(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        text=True,
    ).strip()


# --- sit_execution_recipe ---

RECIPE_SCHEMA = "sit.execution-recipe/v3"

# v2 hard migration: recipe keys that lower onto de_fault_transformer
# parameters use the library's exact leaf names. v3 splits the formerly
# ambiguous native_kernel_target between attention and FFN lowering.
_RETIRED_SCHEMA_V1 = "sit.execution-recipe/v1"
_RETIRED_SCHEMA_V2 = "sit.execution-recipe/v2"


class _ExecutionRecipe(NamedTuple):
    schema: str
    name: str
    projection_backend: str
    training_precision: str
    portable_expert_kernel: str | None
    portable_expert_precision: str | None
    model_execution_mode: str
    attention_backend: str
    attention_native_kernel_target: str | None
    rope_native_kernel_target: str | None
    ffn_native_kernel_target: str | None
    row_plan_growth_factor: float


def execution_recipe_from_mapping(values: object) -> _ExecutionRecipe:
    match values:
        case {"schema": schema} if schema == _RETIRED_SCHEMA_V1:
            raise ValueError(
                f"SIT execution recipe schema {_RETIRED_SCHEMA_V1!r} is retired;"
                f" migrate the recipe to {RECIPE_SCHEMA!r} by renaming"
                " expert_kernel -> portable_expert_kernel,"
                " expert_precision -> portable_expert_precision, and"
                " expert_training_precision -> training_precision"
                " (the de_fault_transformer FFNConfig leaf names), and by"
                " splitting native_kernel_target into"
                " attention_native_kernel_target and ffn_native_kernel_target."
            )
        case {"schema": schema} if schema == _RETIRED_SCHEMA_V2:
            raise ValueError(
                f"SIT execution recipe schema {_RETIRED_SCHEMA_V2!r} is retired;"
                f" migrate the recipe to {RECIPE_SCHEMA!r} by splitting"
                " native_kernel_target into attention_native_kernel_target"
                " (consumed only by attention/head lowering) and"
                " ffn_native_kernel_target (consumed only by backbone ffn"
                " lowering); every other key keeps its name."
            )
        case {"schema": schema} if schema == RECIPE_SCHEMA:
            fields = literal_fields(
                values,
                "SIT execution recipe",
                strings=(
                    "schema",
                    "name",
                    "projection_backend",
                    "training_precision",
                    "model_execution_mode",
                    "attention_backend",
                ),
                optional_strings=(
                    "portable_expert_kernel",
                    "portable_expert_precision",
                    "attention_native_kernel_target",
                    "rope_native_kernel_target",
                    "ffn_native_kernel_target",
                ),
                reals=("row_plan_growth_factor",),
            )
            return _ExecutionRecipe(**fields)
        case {"schema": schema}:
            raise ValueError(
                f"SIT execution recipe must use {RECIPE_SCHEMA!r}, not "
                f"{schema!r}"
            )
        case malformed:
            raise TypeError(f"SIT execution recipe is malformed: {malformed!r}")


def _mutable_child(
    values: MutableMapping[str, object], name: str, scope: str
) -> MutableMapping[str, object]:
    match values[name]:
        case MutableMapping() as child:
            return child
        case _:
            raise TypeError(f"{scope} must be a mapping")


def apply_execution_recipe(
    model_configuration: Mapping[str, object],
    recipe: Mapping[str, object],
) -> dict[str, object]:
    """Return one graph whose physical arithmetic comes from one recipe."""

    retained = execution_recipe_from_mapping(recipe)
    memo: dict[int, object] = {}
    model = {
        key: deepcopy(value, memo)
        for key, value in model_configuration.items()
    }
    row_growth = retained.row_plan_growth_factor

    for name in ("basis_row_embedding", "basis_row_unembedding"):
        _mutable_child(model, name, name)["row_plan_growth_factor"] = row_growth

    backbone_fields = {
        "attention_backend": retained.attention_backend,
        "attention_native_kernel_target": (
            retained.attention_native_kernel_target
        ),
        "rope_native_kernel_target": retained.rope_native_kernel_target,
        "ffn_native_kernel_target": retained.ffn_native_kernel_target,
    }
    ffn_fields = {
        "training_precision": retained.training_precision,
        "model_execution_mode": retained.model_execution_mode,
        "portable_expert_kernel": retained.portable_expert_kernel,
        "portable_expert_precision": retained.portable_expert_precision,
    }
    for name in ("encoder_backbone", "decoder_backbone"):
        backbone = _mutable_child(model, name, name)
        backbone.update(backbone_fields)
        _mutable_child(backbone, "projection", f"{name}.projection").update(
            backend=retained.projection_backend,
            row_plan_growth_factor=row_growth,
        )
        _mutable_child(backbone, "ffn", f"{name}.ffn").update(ffn_fields)

    model["execution_recipe"] = retained._asdict()
    return model


# --- sit_configuration_io ---

class MergeConfiguration(NamedTuple):
    path: Path


class ApplyExecutionRecipe(NamedTuple):
    path: Path


class LoadedConfiguration(NamedTuple):
    """One resolved repository path and its fully folded literal mapping."""

    path: Path
    values: Mapping[str, object]


ConfigurationImport: TypeAlias = MergeConfiguration | ApplyExecutionRecipe


def merge_configuration(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        previous = merged[name] if name in merged else None
        match (previous, value):
            case (Mapping() as previous, Mapping() as replacement):
                merged[name] = merge_configuration(previous, replacement)
            case _:
                merged[name] = value
    return merged


def _require_repository_path(path: Path, message: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError(message) from error
    return resolved


def _configuration_path(reference: str) -> Path:
    path = Path(reference)
    match path.is_absolute():
        case True:
            raise ValueError(
                f"configuration imports are repository-relative: {reference!r}"
            )
        case False:
            return _require_repository_path(
                ROOT / path,
                f"configuration import escapes the repository: {reference!r}",
            )


def _load_literal_mapping(path: Path, scope: str) -> Mapping[str, object]:
    match literal_json_loads(path.read_text()):
        case Mapping() as values:
            return values
        case malformed:
            raise TypeError(f"{scope} root is not a mapping: {malformed!r}")


def _configuration_import(values: Mapping[str, object]) -> ConfigurationImport:
    match values:
        case {"merge": str() as reference, **remaining} if not remaining:
            return MergeConfiguration(_configuration_path(reference))
        case {
            "apply_execution_recipe": str() as reference,
            **remaining,
        } if not remaining:
            return ApplyExecutionRecipe(_configuration_path(reference))
        case _:
            raise TypeError(f"unknown configuration import {values!r}")


def _apply_import(
    configuration: Mapping[str, object],
    imported: ConfigurationImport,
    import_stack: tuple[Path, ...],
) -> dict[str, object]:
    match imported:
        case MergeConfiguration(path):
            return merge_configuration(
                configuration,
                _load_configuration(path, import_stack),
            )
        case ApplyExecutionRecipe(path):
            match configuration:
                case {"model": Mapping() as model}:
                    pass
                case malformed:
                    raise TypeError(
                        "execution recipe precedes the model configuration: "
                        f"{malformed!r}"
                    )
            return {
                **configuration,
                "model": apply_execution_recipe(
                    model,
                    _load_literal_mapping(path, "execution recipe"),
                ),
            }


def _load_configuration(
    path: Path,
    import_stack: tuple[Path, ...],
) -> dict[str, object]:
    resolved = _require_repository_path(
        path,
        f"configuration is outside the repository: {path}",
    )
    match resolved in import_stack:
        case True:
            cycle = " -> ".join(
                str(member.relative_to(ROOT))
                for member in import_stack + (resolved,)
            )
            raise ValueError(f"configuration import cycle: {cycle}")
        case False:
            stack = import_stack + (resolved,)

    match _load_literal_mapping(resolved, "configuration"):
        case {"imports": list() as imports, **local}:
            configuration: dict[str, object] = {}
            for values in imports:
                match values:
                    case Mapping() as import_values:
                        configuration = _apply_import(
                            configuration,
                            _configuration_import(import_values),
                            stack,
                        )
                    case _:
                        raise TypeError(
                            f"configuration import is not a mapping: {values!r}"
                        )
            return merge_configuration(configuration, local)
        case configuration:
            return dict(configuration)


def load_configuration(path: Path) -> LoadedConfiguration:
    """Bind a repository path to one left-to-right import fold."""

    resolved = path.expanduser().resolve()
    return LoadedConfiguration(resolved, _load_configuration(resolved, ()))


# --- task_basis_configuration ---

def dtype_from_name(value: object, scope: str) -> torch.dtype:
    """Lower one exact configured scalar dtype without a name registry."""

    match literal_string(value, scope):
        case "float32":
            return torch.float32
        case "float16":
            return torch.float16
        case "bfloat16":
            return torch.bfloat16
        case unsupported:
            raise ValueError(f"unsupported {scope} {unsupported!r}")


_ATTENTION_INTEGERS = ("num_heads", "context_length", "rotary_dims")
_ATTENTION_REALS = ("rope_theta",)
_ATTENTION_STRINGS = ("attention_backend", "flex_kernel_backend", "rope_kind")
_ATTENTION_OPTIONAL_STRINGS = (
    "attention_native_kernel_target",
    "rope_native_kernel_target",
)
_ATTENTION_INTEGER_LISTS = ("rope_dims",)


def _projection(values: object, scope: str) -> IndependentProjectionConfig:
    return IndependentProjectionConfig(
        **literal_fields(
            values,
            scope,
            strings=("backend",),
            integers=("seed", "rht_seed"),
            reals=("regularization_weight", "row_plan_growth_factor"),
            booleans=("bias",),
        )
    )


def _ffn(values: object, hidden_dim: int, scope: str) -> FFNConfig:
    fields = literal_fields(
        values,
        scope,
        strings=(
            "activation",
            "training_precision",
            "scoring_func",
            "router_compute_dtype",
            "moe_activation",
            "model_execution_mode",
            "sm120_weight_gradient_policy",
        ),
        optional_strings=("portable_expert_kernel", "portable_expert_precision"),
        integers=(
            "intermediate_dim",
            "num_experts",
            "top_k",
            "num_shared_experts",
            "n_group",
            "topk_group",
            "expert_intermediate_dim",
            "sm120_weight_gradient_row_tiles_per_split",
            "sm120_weight_gradient_max_splits",
            "sm120_weight_gradient_workspace_bytes",
        ),
        reals=("router_bias_update_rate",),
        booleans=(
            "normalize_top_k",
            "parallel_dense_moe",
            "residual_dense_gelu",
            "sm120_static_fp8_weight_shadows",
            "quack_dynamic_scheduler",
        ),
    )
    fields["ffn_dim"] = fields.pop("intermediate_dim")
    fields["moe_intermediate_size"] = fields.pop("expert_intermediate_dim")
    fields["norm_topk_prob"] = fields.pop("normalize_top_k")
    return FFNConfig(hidden_dim=hidden_dim, **fields)


def _attention(fields: dict[str, object]) -> ProjectedAttentionConfig:
    return ProjectedAttentionConfig(
        **{name: fields.pop(name) for name in ProjectedAttentionConfig._fields}
    )


def _transformer(values: object, scope: str) -> TaskBasisTransformerConfig:
    fields = literal_fields(
        values,
        scope,
        strings=_ATTENTION_STRINGS,
        optional_strings=_ATTENTION_OPTIONAL_STRINGS + ("ffn_native_kernel_target",),
        integers=_ATTENTION_INTEGERS + ("num_layers", "hidden_dim"),
        reals=_ATTENTION_REALS + ("normalization_eps",),
        integer_lists=_ATTENTION_INTEGER_LISTS,
        mappings=("projection", "ffn"),
    )
    projection = _projection(fields.pop("projection"), f"{scope} projection")
    ffn = _ffn(fields.pop("ffn"), fields["hidden_dim"], f"{scope} FFN")
    attention = _attention(fields)
    return TaskBasisTransformerConfig(
        **fields,
        projection=projection,
        ffn=ffn,
        attention=attention,
    )


def _graph_field(values: object, scope: str) -> GraphFieldRVQConfig:
    return GraphFieldRVQConfig(
        **literal_fields(
            values,
            scope,
            integers=("field_width", "block_width", "stage_count", "codebook_size"),
        )
    )


def _metadata(values: object) -> tuple[IntegerMetadataRVQConfig, torch.dtype, int]:
    scope = "metadata RVQ"
    fields = literal_fields(
        values,
        scope,
        strings=("dtype",),
        integers=(
            "descriptor_width",
            "active_stage_count",
            "exact_residual_radix",
            "token_id_base",
        ),
        reals=("codebook_initial_span",),
        integer_lists=("codebook_sizes",),
    )
    dtype = dtype_from_name(fields.pop("dtype"), f"{scope} dtype")
    stage_count = fields.pop("active_stage_count")
    return IntegerMetadataRVQConfig(**fields), dtype, stage_count


def _estimator(values: object) -> EpsilonZTCEstimatorConfig:
    scope = "epsilon-ZTC estimator"
    fields = literal_fields(
        values,
        scope,
        strings=_ATTENTION_STRINGS,
        optional_strings=_ATTENTION_OPTIONAL_STRINGS,
        integers=_ATTENTION_INTEGERS + ("query_block_size", "key_block_size"),
        reals=_ATTENTION_REALS + ("normalization_eps", "minimum_precision"),
        integer_lists=_ATTENTION_INTEGER_LISTS,
        mappings=("projection",),
    )
    projection = _projection(fields.pop("projection"), f"{scope} projection")
    attention = _attention(fields)
    return EpsilonZTCEstimatorConfig(
        **fields,
        projection=projection,
        attention=attention,
    )


def task_basis_sit_config_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSITConfig:
    fields = literal_fields(
        values,
        "task-basis model",
        strings=("dtype",),
        integers=("initialization_seed", "hidden_dim", "latent_dim", "coefficients_per_patch"),
        reals=("coefficient_projection_gain_exponent",),
        mappings=(
            "task_basis_loss",
            "coefficient_support_energy",
            "basis_row_embedding",
            "basis_row_unembedding",
            "metadata_rvq",
            "metadata_sparsity_rvq",
            "epsilon_ztc_estimator",
            "encoder_backbone",
            "decoder_backbone",
        ),
        optional=("execution_recipe",),
    )
    match values:
        case {"execution_recipe": recipe}:
            execution_recipe_from_mapping(recipe)
        case _:
            pass
    dtype_from_name(fields.pop("dtype"), "model dtype")
    fields.pop("initialization_seed")
    fields.pop("coefficient_support_energy")
    literal_fields(
        fields.pop("task_basis_loss"),
        "task-basis loss",
        reals=(
            "coefficient_value",
            "realized_support",
            "intrinsic_sparsity_field",
            "epsilon_ztc_estimator",
            "metadata_rvq",
        ),
    )
    sparsity = literal_fields(
        fields.pop("metadata_sparsity_rvq"),
        "metadata sparsity RVQ",
        mappings=("intrinsic_field", "realized_graph"),
    )
    metadata, metadata_dtype, metadata_stages = _metadata(
        fields.pop("metadata_rvq")
    )
    embedding = _projection(
        fields.pop("basis_row_embedding"), "basis-row embedding projection"
    )
    unembedding = _projection(
        fields.pop("basis_row_unembedding"), "basis-row unembedding projection"
    )
    estimator = _estimator(fields.pop("epsilon_ztc_estimator"))
    encoder = _transformer(fields.pop("encoder_backbone"), "encoder transformer")
    decoder = _transformer(fields.pop("decoder_backbone"), "decoder transformer")
    return TaskBasisSITConfig(
        **fields,
        basis_row_embedding=embedding,
        basis_row_unembedding=unembedding,
        metadata_rvq=metadata,
        metadata_rvq_dtype=metadata_dtype,
        metadata_rvq_stage_count=metadata_stages,
        intrinsic_sparsity_rvq=_graph_field(
            sparsity["intrinsic_field"], "intrinsic-field RVQ"
        ),
        realized_sparsity_rvq=_graph_field(
            sparsity["realized_graph"], "realized-graph RVQ"
        ),
        epsilon_ztc_estimator=estimator,
        encoder_backbone=encoder,
        decoder_backbone=decoder,
    )


# --- task_basis_selection_serialization ---

_FROZEN_EPSILON_PDF_CASE = "frozen_epsilon_pdf_v1"
_UNIFORM_INTEGER_BUDGET_CASE = "uniform_integer_budget_v1"


def pdf_from_value(
    value: object,
    scope: str,
) -> PDF:
    """Interpret one explicitly admitted complete-row PDF policy."""

    match value:
        case "uniform_pdf_v1":
            return UniformPDF()
        case "log_linear_pdf_v1":
            return LogLinearPDF()
        case "prior_pdf_v1":
            return PriorPDF()
        case "current_epsilon_pdf_v1":
            return CurrentEpsilonPDF()
        case {
            "case": case_name,
            "model_artifact": Mapping() as model_artifact,
            "discovery": Mapping() as discovery,
            **remaining,
        } if case_name == _FROZEN_EPSILON_PDF_CASE:
            match tuple(remaining):
                case ():
                    discovery_config = dataset_discovery_config_from_mapping(
                        discovery
                    )
                    match dict(discovery) == dataset_discovery_config_mapping(
                        discovery_config
                    ):
                        case True:
                            pass
                        case False:
                            raise TypeError(
                                f"unsupported {scope} frozen-online discovery "
                                f"configuration {discovery!r}"
                            )
                    return FrozenEpsilonPDF(
                        frozen_epsilon_ztc_model_artifact_reference_from_mapping(
                            model_artifact
                        ),
                        discovery_config,
                    )
                case unsupported:
                    raise TypeError(
                        f"unsupported {scope} frozen epsilon PDF fields "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unsupported {scope} PDF policy "
                f"{unsupported!r}"
            )


def pdf_mapping(
    pdf: PDF,
) -> object:
    """Serialize every PDF policy with all equality-bearing operands."""

    match pdf:
        case UniformPDF():
            return "uniform_pdf_v1"
        case LogLinearPDF():
            return "log_linear_pdf_v1"
        case PriorPDF():
            return "prior_pdf_v1"
        case CurrentEpsilonPDF():
            return "current_epsilon_pdf_v1"
        case FrozenEpsilonPDF(
            model_artifact,
            discovery,
        ):
            return {
                "case": _FROZEN_EPSILON_PDF_CASE,
                "model_artifact": (
                    frozen_epsilon_ztc_model_artifact_reference_mapping(
                        model_artifact
                    )
                ),
                "discovery": dataset_discovery_config_mapping(discovery),
            }
        case unsupported:
            raise TypeError(
                "unsupported PDF policy "
                f"{unsupported!r}"
            )


def pdf_descriptor(
    pdf: PDF,
) -> str:
    """Return the path-safe descriptor for one admitted PDF policy."""

    match pdf:
        case UniformPDF():
            return "uniform_pdf"
        case LogLinearPDF():
            return "log_linear_pdf"
        case PriorPDF():
            return "prior_pdf"
        case CurrentEpsilonPDF():
            return "current_epsilon_pdf"
        case FrozenEpsilonPDF(
            model_artifact,
            _,
        ):
            identity = canonical_json_sha256(
                frozen_epsilon_ztc_model_artifact_reference_mapping(
                    model_artifact
                )
            )
            return (
                f"frozen_epsilon_pdf_{identity}"
            )
        case unsupported:
            raise TypeError(
                "unsupported PDF policy "
                f"{unsupported!r}"
            )


def budget_from_value(
    value: object,
    scope: str,
) -> Budget:
    """Interpret one configuration value for the document budget law."""

    match value:
        case bool():
            pass
        case int() as fixed:
            budget_interval(fixed)
            return fixed
        case {
            "case": case_name,
            "minimum": minimum_value,
            "maximum": maximum_value,
            **remaining,
        } if case_name == _UNIFORM_INTEGER_BUDGET_CASE:
            match tuple(remaining):
                case ():
                    minimum = literal_integer(
                        minimum_value,
                        f"{scope} minimum coefficient row budget",
                    )
                    maximum = literal_integer(
                        maximum_value,
                        f"{scope} maximum coefficient row budget",
                    )
                    distribution = UniformBudget(
                        minimum,
                        maximum,
                    )
                    budget_interval(distribution)
                    return distribution
                case unsupported:
                    raise TypeError(
                        f"{scope} coefficient row budget distribution has "
                        f"unsupported fields {unsupported!r}"
                    )
        case _:
            pass
    raise TypeError(f"unsupported {scope} coefficient row budget {value!r}")


def budget_mapping(
    budget: Budget,
) -> object:
    """Serialize a fixed scalar or variable budget policy."""

    budget_interval(budget)
    match budget:
        case int() as fixed:
            return fixed
        case UniformBudget(
            minimum=minimum,
            maximum=maximum,
        ):
            return {
                "case": _UNIFORM_INTEGER_BUDGET_CASE,
                "minimum": minimum,
                "maximum": maximum,
            }


def budget_descriptor(
    budget: Budget,
) -> str:
    """Return one path-safe literal budget policy descriptor."""

    budget_interval(budget)
    match budget:
        case int() as fixed:
            return f"budget_{fixed:d}"
        case UniformBudget(
            minimum=minimum,
            maximum=maximum,
        ):
            return f"budget_uniform_integer_{minimum:d}_to_{maximum:d}"


def selection_mapping(
    selection: Selection,
    selection_replay_seed: int,
) -> dict[str, object]:
    """Serialize the complete PDF, budget policy, and replay state once."""

    return {
        "pdf": pdf_mapping(selection.pdf),
        "budget": budget_mapping(selection.budget),
        "selection_replay_seed": selection_replay_seed,
    }


# --- task_basis_checkpoint_state ---

def task_basis_training_contract(
    configuration: Mapping[str, object],
) -> dict[str, object]:
    """Retain every resolved operand that determines one optimizer run."""

    match configuration:
        case {
            "name": str() as name,
            "model": Mapping() as model,
            "training": Mapping() as training,
            "execution": Mapping() as execution,
            "task_basis_source_members": Mapping() as source_members,
            "population": {"training": Mapping() as population},
        }:
            return {
                "name": name,
                "model": model,
                "training": training,
                "execution": execution,
                "task_basis_source_members": source_members,
                "population": population,
            }
        case malformed:
            raise TypeError(
                f"unsupported resolved task-basis training contract {malformed!r}"
            )


TaskBasisCheckpointPolicy: TypeAlias = Literal[
    "complete_autoencoder",
    "production_autoembedding",
]


class CheckpointModelStateFiniteness(NamedTuple):
    floating_tensor_count: int
    floating_element_count: int
    nonfinite_tensor_count: int
    nonfinite_element_count: int


class TaskBasisCheckpointTensorState(NamedTuple):
    model_state: Mapping[str, object]
    optimizer_state: Mapping[str, object]


class TaskBasisCheckpointSnapshot:
    """Retain the last committed update in reusable device-owned tensor storage."""

    def __init__(self, state: TaskBasisCheckpointTensorState) -> None:
        self._buffers = tuple(
            torch.empty_like(value) for value in tree_leaves(state)
            if isinstance(value, torch.Tensor)
        )
        self.capture(state)

    @torch.no_grad()
    def capture(self, state: TaskBasisCheckpointTensorState) -> None:
        tensors = tuple(value for value in tree_leaves(state)
                        if isinstance(value, torch.Tensor))
        torch._foreach_copy_(self._buffers, tensors)
        # Keep state_dict attributes (including _metadata), optimizer scalar
        # state and mapping structure. Only tensor storage is substituted.
        self.state = deepcopy(state, memo={
            id(value): buffer for value, buffer in zip(tensors, self._buffers, strict=True)
        })


class BoundTaskBasisCheckpoint(NamedTuple):
    """One verified checkpoint envelope reduced to its live authorities."""

    policy: TaskBasisCheckpointPolicy
    configuration_reference: str
    training_state: Mapping[str, object]
    training_contract: Mapping[str, object]
    model_state: Mapping[str, object]
    training_contract_sha256: str
    model_configuration_sha256: str
    finiteness: CheckpointModelStateFiniteness


def task_basis_checkpoint_policy(
    configuration: Mapping[str, object],
) -> TaskBasisCheckpointPolicy:
    """Select the checkpoint interpretation authored by training config."""

    match configuration:
        case {
            "training": {
                "policy": (
                    "complete_autoencoder" | "production_autoembedding"
                ) as policy
            }
        }:
            return policy
        case {"training": {"policy": unsupported}}:
            raise ValueError(
                f"unsupported task-basis checkpoint policy: {unsupported!r}"
            )
        case malformed:
            raise TypeError(
                "task-basis configuration lacks a literal checkpoint policy: "
                f"{malformed!r}"
            )


def task_basis_telemetry_record_format(
    policy: TaskBasisCheckpointPolicy,
) -> str:
    """Return the telemetry relation authored by one training policy."""

    match policy:
        case "complete_autoencoder":
            return TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT
        case "production_autoembedding":
            return TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT
        case unsupported:
            raise TypeError(f"unsupported training policy: {unsupported!r}")


class TaskBasisCheckpointPublication:
    """One bounded CPU snapshot and durable writer owned by a training run."""

    def __init__(self, directory: Path, envelope: Mapping[str, object]) -> None:
        self.directory = directory
        self.envelope = envelope
        self._writer = ThreadPoolExecutor(max_workers=1)
        self._pending = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        try:
            if self._pending is not None:
                self._pending.result()
        finally:
            self._writer.shutdown(wait=True)

    def publish(self, path: Path, payload: Mapping[str, object]) -> Path:
        if self._pending is not None:
            self._pending.result()
        # Snapshot on the producing streams before later optimizer mutations.
        # Only the writer waits for D2H completion; training can enqueue its
        # next work while serialization and durable filesystem flush proceed.
        tensors = {id(value): value for value in tree_leaves(payload)
                   if isinstance(value, torch.Tensor)}
        copies = tuple(torch.empty_like(value, device="cpu", pin_memory=True)
                       for value in tensors.values())
        torch._foreach_copy_(copies, tuple(tensors.values()), non_blocking=True)
        events = []
        for device in dict.fromkeys(value.device for value in tensors.values() if value.is_cuda):
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            events.append(event)
        snapshot = deepcopy(payload, memo=dict(zip(tensors, copies, strict=True)))
        self._pending = self._writer.submit(self._write, path, snapshot, tuple(events))
        return path

    @staticmethod
    def _write(path: Path, snapshot, events) -> None:
        for event in events:
            event.synchronize()
        with atomic_binary_publication(path) as stream:
            torch.save(snapshot, stream)


def task_basis_checkpoint_publication(
    directory: str | Path,
    checkpoint_format: str,
    model_state_scope: str,
    configuration: Mapping[str, object],
    configuration_reference: str,
    **additional_envelope: object,
) -> TaskBasisCheckpointPublication:
    """Bind one checkpoint series' immutable envelope fields once."""

    contract = task_basis_training_contract(configuration)
    return TaskBasisCheckpointPublication(
        Path(directory),
        {
            **additional_envelope,
            "format": checkpoint_format,
            "model_state_scope": model_state_scope,
            "configuration": configuration,
            "configuration_reference": configuration_reference,
            "training_contract": contract,
            "training_contract_sha256": canonical_json_sha256(contract),
        },
    )


def publish_task_basis_checkpoint(
    publication: TaskBasisCheckpointPublication,
    checkpoint_label: str,
    model_state: Mapping[str, object],
    optimizer_state: Mapping[str, object],
    *,
    step: int,
    training_seconds: float,
    presented_documents: int,
    presented_documents_by_source: Mapping[str, int],
    **policy_state: object,
) -> Path:
    """Publish one initial, middle, or final checkpoint from shared identity."""

    path = publication.directory / f"{checkpoint_label}.pt"
    return publication.publish(path, {
        **publication.envelope,
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "training_state": {
            **policy_state,
            "step": step,
            "training_seconds": training_seconds,
            "presented_documents": presented_documents,
            "presented_documents_by_source": dict(presented_documents_by_source),
        },
    })


def _finite_checkpoint_model_state(
    model_state: Mapping[str, object],
) -> CheckpointModelStateFiniteness:
    """Return a compact receipt after validating every state value."""

    floating_tensor_count = 0
    floating_element_count = 0
    nonfinite_tensor_count = 0
    nonfinite_element_count = 0
    for value in model_state.values():
        match value:
            case torch.Tensor() as tensor:
                match torch.is_floating_point(tensor):
                    case True:
                        floating_tensor_count += 1
                        floating_element_count += tensor.numel()
                        tensor_nonfinite = int(
                            torch.logical_not(torch.isfinite(tensor))
                            .count_nonzero()
                        )
                        match tensor_nonfinite:
                            case 0:
                                pass
                            case _:
                                nonfinite_tensor_count += 1
                                nonfinite_element_count += tensor_nonfinite
                    case False:
                        pass
            case unsupported:
                raise TypeError(
                    "checkpoint model state contains a non-tensor value "
                    f"{unsupported!r}"
                )
    receipt = CheckpointModelStateFiniteness(
        floating_tensor_count,
        floating_element_count,
        nonfinite_tensor_count,
        nonfinite_element_count,
    )
    match receipt.nonfinite_element_count:
        case 0:
            return receipt
        case _:
            raise ValueError(
                "checkpoint model state is non-finite: "
                f"{receipt.nonfinite_tensor_count} tensors contain "
                f"{receipt.nonfinite_element_count} non-finite elements"
            )


def bind_task_basis_checkpoint_envelope(
    envelope: Mapping[str, object],
    policy: TaskBasisCheckpointPolicy,
) -> BoundTaskBasisCheckpoint:
    """Reduce common envelope identity before selecting its strict policy type."""

    match envelope:
        case {
            "format": str() as checkpoint_format,
            "model_state_scope": str() as model_state_scope,
            "model_state": Mapping() as model_state,
            "configuration_reference": str() as configuration_reference,
            "training_state": Mapping() as training_state,
            "training_contract": Mapping() as training_contract,
            "training_contract_sha256": str() as retained_contract_sha256,
        }:
            pass
        case malformed:
            raise TypeError(
                "task-basis checkpoint lacks required report metadata, model "
                f"state, or retained training contract: {malformed!r}"
            )
    match training_contract:
        case {"model": Mapping() as model_configuration}:
            pass
        case malformed:
            raise TypeError(
                "task-basis checkpoint training contract has no model "
                f"mapping: {malformed!r}"
            )
    computed_contract_sha256 = canonical_json_sha256(training_contract)
    match policy:
        case "complete_autoencoder":
            expected_format = TASK_BASIS_CHECKPOINT_FORMAT
            expected_scope = TASK_BASIS_MODEL_STATE_SCOPE
        case "production_autoembedding":
            expected_format = TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT
            expected_scope = TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE
        case unsupported:
            raise TypeError(f"unsupported checkpoint policy {unsupported!r}")
    match (
        checkpoint_format == expected_format,
        model_state_scope == expected_scope,
        retained_contract_sha256 == computed_contract_sha256,
    ):
        case True, True, True:
            pass
        case _:
            raise ValueError(
                "task-basis checkpoint format, model-state scope, or retained "
                "training contract digest is invalid"
            )
    fields = (
        configuration_reference,
        training_state,
        training_contract,
        model_state,
        computed_contract_sha256,
        canonical_json_sha256(model_configuration),
        _finite_checkpoint_model_state(model_state),
    )
    match policy:
        case "complete_autoencoder":
            return BoundTaskBasisCheckpoint(policy, *fields)
        case "production_autoembedding":
            covered_prefixes = tuple(
                prefix
                for prefix in PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES
                if any(
                    name.startswith(f"{prefix}.") for name in model_state
                )
            )
            unsupported_names = tuple(
                name
                for name in model_state
                if not any(
                    name.startswith(f"{prefix}.")
                    for prefix in PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES
                )
            )
            match covered_prefixes, unsupported_names:
                case prefixes, () if (
                    prefixes == PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES
                ):
                    return BoundTaskBasisCheckpoint(policy, *fields)
                case malformed:
                    raise ValueError(
                        "production autoembedding state does not bind exactly "
                        f"the four affine-module prefixes: {malformed!r}"
                    )


def load_task_basis_checkpoint(
    path: str | Path,
    policy: TaskBasisCheckpointPolicy,
) -> BoundTaskBasisCheckpoint:
    """Load one envelope once before its strict policy reduction."""

    source = Path(path).expanduser().resolve()
    envelope = torch.load(source, map_location="cpu", weights_only=True)
    match envelope:
        case Mapping():
            return bind_task_basis_checkpoint_envelope(envelope, policy)
        case malformed:
            raise TypeError(
                f"task-basis checkpoint envelope is not a mapping: {malformed!r}"
            )


# --- task_basis_experiment ---

class OpenTaskBasisTrainingExperiment(NamedTuple):
    configuration: LoadedConfiguration
    device: torch.device
    dtype: torch.dtype
    model: TaskBasisSpectralTokenizer
    source_members: tuple[TaskBasisSourceMember, ...]
    sources: Mapping[str, object]
    pdf_runtime: "PDFRuntime"


class PDFRuntime(NamedTuple):
    """One exact PDF policy and its resolved run-scoped state."""

    pdf: PDF
    runtime: object


def open_pdf_runtime(
    pdf: PDF,
    current_model: TaskBasisSpectralTokenizer,
    device: torch.device,
) -> PDFRuntime:
    """Open PDF runtime state once at the run or evaluation boundary."""

    match pdf:
        case UniformPDF() | LogLinearPDF() | PriorPDF():
            runtime = None
        case CurrentEpsilonPDF():
            runtime = current_model
        case FrozenEpsilonPDF(
            model_artifact,
            discovery,
        ):
            runtime = open_frozen_epsilon_ztc_online_runtime(
                model_artifact,
                discovery,
                device=device,
            )
        case unsupported:
            raise TypeError(
                "unsupported PDF runtime policy "
                f"{unsupported!r}"
            )
    return PDFRuntime(pdf, runtime)


def resolve_pdf_runtime(
    runtimes: tuple[PDFRuntime, ...],
    pdf: PDF,
) -> object:
    """Resolve runtime state by full PDF-product equality."""

    match tuple(runtime for runtime in runtimes if same_pdf(runtime.pdf, pdf)):
        case (PDFRuntime(_, runtime),):
            return runtime
        case malformed:
            raise KeyError(
                "complete coefficient-row PDF runtime is not singular for "
                f"{pdf!r}: {malformed!r}"
            )


def _bind_projection_backend(
    projection: Mapping[str, object],
    device: torch.device | str,
) -> None:
    match projection["backend"]:
        case str() as backend:
            pass
        case malformed:
            raise TypeError(f"projection backend is not a string: {malformed!r}")
    target = torch.device(device)
    match (target.type, backend.startswith("selfopt_nvfp4_")):
        case ("cuda", True):
            from de_fault_transformer.selfopt_nvfp4.selfopt_cuda_ops import (
                bind_selfopt_cuda_extension,
            )

            device_index = (
                torch.cuda.current_device()
                if target.index is None
                else target.index
            )
            bind_selfopt_cuda_extension(device_index)
        case _:
            return


def build_task_basis_codec(
    model_configuration: Mapping[str, object],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> TaskBasisSpectralTokenizer:
    values = model_configuration
    model = task_basis_sit_config_from_mapping(values)
    torch.manual_seed(
        literal_integer(values["initialization_seed"], "model initialization seed")
    )
    for projection in (
        values["basis_row_embedding"],
        values["basis_row_unembedding"],
        values["encoder_backbone"]["projection"],
        values["decoder_backbone"]["projection"],
    ):
        _bind_projection_backend(projection, device)
    # The pure-data source case is resolved outside the shared model.
    return TaskBasisSpectralTokenizer(
        model,
        device=device,
        dtype=dtype,
    )


def open_task_basis_training_experiment(
    loaded_configuration: LoadedConfiguration,
) -> OpenTaskBasisTrainingExperiment:
    """Lower one already-folded configuration into common training operands."""

    match loaded_configuration:
        case LoadedConfiguration(_, configuration):
            pass
    match configuration:
        case {
            "execution": {
                "task_basis_document_continuation": {
                    "decoded_cache_byte_capacity": decoded_cache_capacity,
                },
            },
            "model": Mapping() as model_configuration,
            "training": Mapping() as training,
            "population": {"training": Mapping()},
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported task-basis training configuration {malformed!r}"
            )
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = dtype_from_name(model_configuration["dtype"], "model dtype")
    model = build_task_basis_codec(
        model_configuration,
        device=device,
        dtype=dtype,
    )
    source_members = task_basis_source_members_from_mapping(configuration)
    selection, _ = task_basis_selection_for_step(training, 0)
    pdf_runtime = open_pdf_runtime(
        selection.pdf,
        model,
        device,
    )
    decoded_cache = DecodedTensorCache(literal_integer(
        decoded_cache_capacity,
        "decoded tensor cache byte capacity",
    ))
    sources: dict[str, object] = {}
    for member in source_members:
        match member:
            case TaskBasisSourceMember(
                name=name,
                source_case=source_case,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            ):
                sources[name] = open_task_basis_source(
                    source_case,
                    dataset_configuration=dataset_configuration,
                    source_configuration=source_configuration,
                    device=device,
                    decoded_cache=decoded_cache,
                )
    return OpenTaskBasisTrainingExperiment(
        configuration=loaded_configuration,
        device=device,
        dtype=dtype,
        model=model,
        source_members=source_members,
        sources=sources,
        pdf_runtime=pdf_runtime,
    )


__all__ = [
    "BoundTaskBasisCheckpoint",
    "CheckpointModelStateFiniteness",
    "LoadedConfiguration",
    "OpenTaskBasisTrainingExperiment",
    "PDFRuntime",
    "RECIPE_SCHEMA",
    "ROOT",
    "TaskBasisCheckpointPolicy",
    "TaskBasisCheckpointPublication",
    "TaskBasisCheckpointSnapshot",
    "TaskBasisCheckpointTensorState",
    "apply_execution_recipe",
    "bind_task_basis_checkpoint_envelope",
    "budget_descriptor",
    "budget_from_value",
    "budget_mapping",
    "build_task_basis_codec",
    "dtype_from_name",
    "execution_recipe_from_mapping",
    "load_configuration",
    "load_task_basis_checkpoint",
    "merge_configuration",
    "open_pdf_runtime",
    "open_task_basis_training_experiment",
    "pdf_descriptor",
    "pdf_from_value",
    "pdf_mapping",
    "publish_task_basis_checkpoint",
    "repository_reference",
    "repository_revision",
    "resolve_pdf_runtime",
    "selection_mapping",
    "task_basis_checkpoint_policy",
    "task_basis_checkpoint_publication",
    "task_basis_sit_config_from_mapping",
    "task_basis_telemetry_record_format",
    "task_basis_training_contract",
]
