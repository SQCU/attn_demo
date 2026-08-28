"""Bound the retained joint production-autoembedding evidence pair."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from codec import task_basis_formats as format_schema
from codec.production_autoembedding_binding import (
    CHECKPOINT_NAMES,
    PRODUCTION_AUTOEMBEDDING_FIGURE_NAME,
    PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME,
    ProductionAutoembeddingCheckpointBinding,
    ProductionAutoembeddingEvidenceReference,
)
from codec.production_autoembedding_contract import (
    production_autoembedding_contract_sha256,
)
from codec.task_basis_formats import (
    TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT,
)
from src.data import production_autoembedding_schema as auto_schema
from src.data.production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
    PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
)


PRODUCTION_AUTOEMBEDDING_SERIES_SCHEMA = (
    TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT
)
class _TrainingPoint(NamedTuple):
    step: int
    seconds: float


class _ProjectionCoverage(NamedTuple):
    selected_scalars: tuple[int, ...]
    out_of_bound_scalars: tuple[int, ...]
    nonfinite_scalars: tuple[int, ...]


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            match source.read(1024 * 1024):
                case b"":
                    return digest.hexdigest()
                case block:
                    digest.update(block)


def _artifact(path: Path, maximum: int) -> ProductionAutoembeddingEvidenceReference:
    match path.is_file(), path.is_symlink():
        case True, False:
            size = path.stat().st_size
        case malformed:
            raise FileNotFoundError(f"artifact is not ordinary: {malformed!r}")
    match 0 < size <= maximum:
        case True:
            return ProductionAutoembeddingEvidenceReference(
                path,
                size,
                _sha256_path(path),
            )
        case False:
            raise ValueError(f"artifact size is inadmissible: {size}")


def _figure_artifact(path: Path) -> ProductionAutoembeddingEvidenceReference:
    artifact = _artifact(path, 64 * 1024 * 1024)
    with Image.open(path) as retained:
        retained.load()
        binding = retained.format, retained.mode, retained.size
    match binding:
        case "PNG", "RGB", (1380, 1798):
            return artifact
        case malformed:
            raise ValueError(
                f"production autoembedding figure is malformed: {malformed!r}"
            )


def _reference(value: object) -> Path:
    match value:
        case str() as reference:
            path = Path(reference)
        case malformed:
            raise TypeError(f"reference is not text: {malformed!r}")
    match path.is_absolute(), ".." in path.parts, path.parts:
        case False, False, (_first, *_remaining):
            return path
        case malformed:
            raise ValueError(f"reference is not repository-local: {malformed!r}")


def _unique_mapping(pairs: list[tuple[str, object]]) -> dict[str, object]:
    retained: dict[str, object] = {}
    for key, value in pairs:
        match key in retained:
            case False:
                retained[key] = value
            case True:
                raise ValueError(f"JSON repeats key {key!r}")
    return retained


def _metric_number(value: object) -> float:
    match value:
        case bool():
            pass
        case (int() | float()) as number:
            return float(number)
        case _:
            pass
    raise TypeError(f"metric value is not numeric: {value!r}")


def _count_value(value: object) -> int:
    number = _metric_number(value)
    integer = int(number)
    match math.isfinite(number), number == integer, integer >= 0:
        case True, True, True:
            return integer
        case malformed:
            raise ValueError(f"metric value is not a count: {malformed!r}")


def _metric_columns(
    columns: Mapping[str, object],
    names: tuple[str, ...],
    row_count: int,
) -> dict[str, tuple[float, ...]]:
    retained = {}
    for name in names:
        match columns[name]:
            case list() as values:
                match len(values) == row_count:
                    case True:
                        retained[name] = tuple(
                            _metric_number(value) for value in values
                        )
                    case False:
                        raise ValueError(
                            f"metric column {name!r} has {len(values)} rows"
                        )
            case malformed:
                raise TypeError(
                    f"metric column {name!r} is malformed: {malformed!r}"
                )
    return retained


def _nonempty_signal_relation(
    value: object,
    source_identities: tuple[int, ...],
) -> _ProjectionCoverage:
    match value:
        case {
            "basis": "production_coefficient_autoembedding_v1",
            "retained_population_tables": [
                "document",
                "projection_family",
            ],
            "tables": [Mapping() as document, Mapping() as projection],
        }:
            pass
        case malformed:
            raise ValueError(f"coefficient relation is malformed: {malformed!r}")
    match document, projection:
        case (
            {
                "name": "document",
                "axes": ["source_member_ordinal", "source_identity"],
                "population_row_count": int() as document_count,
                "coordinates": list() as document_coordinates,
                "columns": Mapping() as document_columns,
            },
            {
                "name": "projection_family",
                "axes": [
                    "source_member_ordinal",
                    "source_identity",
                    "projection_family",
                ],
                "population_row_count": int() as projection_count,
                "coordinates": list() as projection_coordinates,
                "columns": Mapping() as projection_columns,
            },
        ):
            binding = (
                document_count,
                projection_count,
                document_coordinates,
                projection_coordinates,
                tuple(document_columns),
                tuple(projection_columns),
            )
        case malformed:
            raise ValueError(f"coefficient tables are malformed: {malformed!r}")
    expected_coordinates = (
        [
            [member_ordinal, identity]
            for member_ordinal, identity in enumerate(source_identities)
        ],
        [
            [member_ordinal, identity, family]
            for member_ordinal, identity in enumerate(source_identities)
            for family in range(
                len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES)
            )
        ],
    )
    expected = (
        len(source_identities),
        len(source_identities)
        * len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES),
        *expected_coordinates,
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
    )
    match binding == expected:
        case True:
            pass
        case False:
            raise ValueError("coefficient relation schema or coordinates shifted")
    document_values = _metric_columns(
        document_columns,
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        len(source_identities),
    )
    projection_values = _metric_columns(
        projection_columns,
        PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
        len(source_identities)
        * len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES),
    )
    document_rows = tuple(
        _count_value(value)
        for value in document_values[
            "selected_autoembedding_coefficient_rows"
        ]
    )
    document_scalars = tuple(
        _count_value(value)
        for value in document_values[
            "selected_autoembedding_coefficient_scalars"
        ]
    )
    projection_rows = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_coefficient_rows"
        ]
    )
    projection_scalars = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_coefficient_scalars"
        ]
    )
    out_of_bound = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_density_out_of_bound_scalars"
        ]
    )
    nonfinite = tuple(
        _count_value(value)
        for value in projection_values[
            "selected_autoembedding_nonfinite_scalars"
        ]
    )
    family_count = len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES)
    for source_ordinal, signal in enumerate(
        document_values["selected_autoembedding_target_coefficient_rms"]
    ):
        begin = source_ordinal * family_count
        end = begin + family_count
        family_rows = projection_rows[begin:end]
        family_scalars = projection_scalars[begin:end]
        match (
            document_rows[source_ordinal] == sum(family_rows),
            document_scalars[source_ordinal] == sum(family_scalars),
            sum(family_rows) > 0,
            sum(family_scalars) > 0,
            math.isfinite(signal),
            signal > 0.0,
        ):
            case True, True, True, True, True, True:
                pass
            case malformed:
                raise ValueError(
                    "autoembedding document signal is incomplete: "
                    f"{malformed!r}"
                )
    joint_family_coverage = (
        tuple(
            sum(projection_rows[family::family_count]) > 0
            for family in range(family_count)
        ),
        tuple(
            sum(projection_scalars[family::family_count]) > 0
            for family in range(family_count)
        ),
    )
    match joint_family_coverage:
        case (True, True), (True, True):
            pass
        case malformed:
            raise ValueError(
                "joint autoembedding projection coverage is incomplete: "
                f"{malformed!r}"
            )
    return _ProjectionCoverage(
        projection_scalars,
        out_of_bound,
        nonfinite,
    )


def _count_tensor(value: object, shape: tuple[int, ...]) -> int:
    match shape:
        case ():
            match value:
                case bool():
                    pass
                case int() as count:
                    match count >= 0:
                        case True:
                            return count
                        case False:
                            pass
                case _:
                    pass
            raise ValueError(f"density bin is not a count: {value!r}")
        case (extent, *remaining):
            match value:
                case list() as values:
                    match len(values) == extent:
                        case True:
                            return sum(
                                _count_tensor(item, tuple(remaining))
                                for item in values
                            )
                        case False:
                            pass
                case _:
                    pass
            raise ValueError(f"density shape shifted at {shape!r}")


def _density(
    value: object,
    source_count: int,
    coverage: _ProjectionCoverage,
) -> None:
    match value:
        case {
            "name": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
            "coefficient_normalization": "coefficient_row_l2_rms_v1",
            "projection_families": list() as families,
            "axis_order": list() as axes,
            "bin_count": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
            "minimum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
            "maximum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
            "counts": counts,
        }:
            binding = tuple(families), tuple(axes)
        case malformed:
            raise ValueError(f"density is malformed: {malformed!r}")
    expected = (
        PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
        (
            "source_member_ordinal",
            "projection_family",
            "normalized_target_bin",
            "normalized_output_bin",
        ),
    )
    match binding == expected:
        case True:
            _count_tensor(
                counts,
                (
                    source_count,
                    len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES),
                    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
                    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
                ),
            )
        case False:
            raise ValueError(f"density axes shifted: {binding!r}")
    family_count = len(PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES)
    for source_ordinal in range(source_count):
        for family_ordinal in range(family_count):
            position = source_ordinal * family_count + family_ordinal
            in_bound = _count_tensor(
                counts[source_ordinal][family_ordinal],
                (
                    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
                    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
                ),
            )
            retained = (
                in_bound
                + coverage.out_of_bound_scalars[position]
                + coverage.nonfinite_scalars[position]
            )
            match retained == coverage.selected_scalars[position]:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "density population does not equal selected scalars at "
                        f"source/family {(source_ordinal, family_ordinal)!r}"
                    )


def _member_identities(
    members: object,
    names: Sequence[str],
) -> tuple[int, ...]:
    match members:
        case Mapping() as retained:
            match tuple(retained) == tuple(names):
                case True:
                    pass
                case False:
                    raise ValueError("member order shifted")
        case malformed:
            raise TypeError(f"members are malformed: {malformed!r}")
    identities = []
    for name in names:
        match retained[name]:
            case {
                "source_identity": int() as identity,
            }:
                identities.append(identity)
            case malformed:
                raise ValueError(f"member {name!r} is malformed: {malformed!r}")
    return tuple(identities)


def _contract_member_coordinates(
    contract: Mapping[str, object],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    match contract:
        case {"members": list() as members}:
            pass
        case malformed:
            raise TypeError(
                "production autoembedding contract members are malformed: "
                f"{malformed!r}"
            )
    names = []
    identities = []
    for expected_ordinal, member in enumerate(members):
        match member:
            case {
                "member_ordinal": int() as member_ordinal,
                "member_name": str() as member_name,
                "source_identity": int() as source_identity,
            }:
                binding = member_ordinal == expected_ordinal
            case malformed:
                raise TypeError(
                    "production autoembedding contract member is malformed: "
                    f"{malformed!r}"
                )
        match binding:
            case True:
                names.append(member_name)
                identities.append(source_identity)
            case False:
                raise ValueError(
                    "production autoembedding contract member ordinal shifted: "
                    f"{member_ordinal!r} != {expected_ordinal!r}"
                )
    return tuple(names), tuple(identities)


def _checkpoint_bindings(
    records: object,
    expected: Sequence[ProductionAutoembeddingCheckpointBinding],
) -> None:
    match records:
        case list() as retained:
            match len(retained) == len(expected):
                case True:
                    pass
                case False:
                    raise ValueError("checkpoint input count shifted")
        case malformed:
            raise TypeError(f"checkpoint inputs are malformed: {malformed!r}")
    for record, checkpoint in zip(retained, expected, strict=True):
        match record:
            case {
                "checkpoint": str() as name,
                "path": str() as path,
                "size": int() as size,
                "sha256": str() as sha256,
            }:
                binding = name, _reference(path), size, sha256
            case malformed:
                raise ValueError(f"checkpoint record is malformed: {malformed!r}")
        match binding == tuple(checkpoint):
            case True:
                pass
            case False:
                raise ValueError(f"checkpoint is not input-bound: {binding!r}")


def _training_point(value: object) -> _TrainingPoint:
    match value:
        case {
            "step": int() as step,
            "training_seconds": (int() | float()) as seconds,
        }:
            match math.isfinite(float(seconds)):
                case True:
                    return _TrainingPoint(step, float(seconds))
                case False:
                    pass
        case _:
            pass
    raise ValueError(f"training state is malformed: {value!r}")


def _checkpoint_observations(
    values: object,
    checkpoints: Sequence[ProductionAutoembeddingCheckpointBinding],
    source_identities: tuple[int, ...],
) -> None:
    match values:
        case list() as observations:
            match len(observations) == len(checkpoints):
                case True:
                    pass
                case False:
                    raise ValueError("observation count shifted")
        case malformed:
            raise TypeError(f"observations are malformed: {malformed!r}")
    preceding = None
    for observation, checkpoint in zip(
        observations,
        checkpoints,
        strict=True,
    ):
        match observation:
            case {
                "checkpoint": str() as name,
                "checkpoint_sha256": str() as sha256,
                "training_state": state,
                "serialized_coefficient_relation": relation,
                "density": density,
            }:
                pass
            case malformed:
                raise ValueError(f"observation is malformed: {malformed!r}")
        point = _training_point(state)
        match (
            name == checkpoint.checkpoint,
            sha256 == checkpoint.sha256,
            checkpoint.checkpoint,
            preceding,
            point,
        ):
            case True, True, "initial", None, _TrainingPoint(0, 0.0):
                pass
            case (
                True,
                True,
                "middle" | "final",
                _TrainingPoint() as prior,
                _TrainingPoint() as current,
            ):
                match (
                    current.step > prior.step,
                    current.seconds > prior.seconds,
                ):
                    case True, True:
                        pass
                    case malformed:
                        raise ValueError(f"training order shifted: {malformed!r}")
            case malformed:
                raise ValueError(f"observation binding shifted: {malformed!r}")
        preceding = point
        coverage = _nonempty_signal_relation(relation, source_identities)
        _density(density, len(source_identities), coverage)


def production_autoembedding_evidence_references(
    output_directory: Path,
    training_configuration: Path,
    training_contract_sha256: str,
    autoembedding_contract: Mapping[str, object],
    autoembedding_contract_sha256: str,
    member_names: Sequence[str],
    checkpoints: Sequence[ProductionAutoembeddingCheckpointBinding],
    repository_root: Path,
) -> tuple[ProductionAutoembeddingEvidenceReference, ...]:
    """Close one bounded four-source by three-checkpoint evidence pair."""

    output = repository_root / output_directory
    expected_names = (
        PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME,
        PRODUCTION_AUTOEMBEDDING_FIGURE_NAME,
    )
    match output.is_dir():
        case True:
            names = tuple(sorted(path.name for path in output.iterdir()))
        case False:
            raise FileNotFoundError(f"evidence directory is absent: {output}")
    match names == expected_names:
        case True:
            pass
        case False:
            raise ValueError(f"evidence directory contains {names!r}")
    manifest_reference = (
        output_directory / PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME
    )
    figure_reference = (
        output_directory / PRODUCTION_AUTOEMBEDDING_FIGURE_NAME
    )
    manifest_artifact = _artifact(
        repository_root / manifest_reference,
        16 * 1024 * 1024,
    )
    figure_artifact = _figure_artifact(repository_root / figure_reference)
    manifest = json.loads(
        (repository_root / manifest_reference).read_text(),
        object_pairs_hook=_unique_mapping,
    )
    match manifest:
        case {
            "schema": (
                format_schema.TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT
            ),
            "status": "complete",
            "training_configuration": str() as retained_configuration,
            "training_contract_sha256": str() as retained_contract,
            "production_autoembedding_contract": (
                Mapping() as retained_autoembedding_contract
            ),
            "production_autoembedding_contract_sha256": (
                str() as retained_autoembedding_digest
            ),
            "checkpoint_inputs": checkpoint_inputs,
            "shared_execution": Mapping() as shared,
            "member_names": list() as retained_names,
            "members": members,
            "checkpoint_observations": observations,
            "joint_figure": {
                "path": str() as figure_path,
                "size": int() as figure_size,
                "sha256": str() as figure_sha256,
            },
        }:
            identity = (
                _reference(retained_configuration),
                retained_contract,
                dict(retained_autoembedding_contract),
                retained_autoembedding_digest,
                tuple(retained_names),
            )
        case malformed:
            raise ValueError(f"manifest is malformed: {malformed!r}")
    expected_identity = (
        training_configuration,
        training_contract_sha256,
        dict(autoembedding_contract),
        autoembedding_contract_sha256,
        tuple(member_names),
    )
    binding = (
        identity == expected_identity,
        tuple(checkpoint.checkpoint for checkpoint in checkpoints)
        == CHECKPOINT_NAMES,
        len(tuple(member_names)) == 4,
        len({checkpoint.path for checkpoint in checkpoints}) == 3,
        len({checkpoint.sha256 for checkpoint in checkpoints}) == 3,
        production_autoembedding_contract_sha256(
            retained_autoembedding_contract
        )
        == retained_autoembedding_digest,
    )
    match binding:
        case True, True, True, True, True, True:
            pass
        case malformed:
            raise ValueError(f"manifest identity is unbound: {malformed!r}")
    expected_shared = {
        "packet_relation": "PackedBasisRows",
        "packed_member_count": 4,
        "input_relation": "training_policy_selected_coefficient_rows",
        "representative_training_update": 1,
        "production_function": (
            "src.dnn.modules.task_basis_operations."
            "production_autoembedding_evidence"
        ),
        "model_path": (
            "shared_encoder_basis_row_embedding_then_"
            "shared_decoder_basis_row_unembedding"
        ),
        "transformer_trunks": "omitted",
        "source_synthesis": "not_applied",
        "source_specific_renderer": "none",
    }
    match dict(shared) == expected_shared:
        case True:
            pass
        case False:
            raise ValueError(f"shared execution shifted: {shared!r}")
    contract_member_names, contract_source_identities = (
        _contract_member_coordinates(retained_autoembedding_contract)
    )
    manifest_source_identities = _member_identities(
        members,
        contract_member_names,
    )
    match (
        tuple(member_names) == contract_member_names,
        tuple(retained_names) == contract_member_names,
        manifest_source_identities == contract_source_identities,
    ):
        case True, True, True:
            pass
        case malformed:
            raise ValueError(
                "retained member coordinates do not equal the observation "
                f"contract: {malformed!r}"
            )
    _checkpoint_bindings(checkpoint_inputs, checkpoints)
    _checkpoint_observations(
        observations,
        checkpoints,
        contract_source_identities,
    )
    retained_figure = (
        _reference(figure_path),
        figure_size,
        figure_sha256,
    )
    expected_figure = (
        figure_reference,
        figure_artifact.size,
        figure_artifact.sha256,
    )
    match retained_figure == expected_figure:
        case True:
            pass
        case False:
            raise ValueError(f"figure is unbound: {retained_figure!r}")
    return (
        ProductionAutoembeddingEvidenceReference(
            manifest_reference,
            manifest_artifact.size,
            manifest_artifact.sha256,
        ),
        ProductionAutoembeddingEvidenceReference(
            figure_reference,
            figure_artifact.size,
            figure_artifact.sha256,
        ),
    )


__all__ = [
    "CHECKPOINT_NAMES",
    "PRODUCTION_AUTOEMBEDDING_FIGURE_NAME",
    "PRODUCTION_AUTOEMBEDDING_MANIFEST_NAME",
    "PRODUCTION_AUTOEMBEDDING_SERIES_SCHEMA",
    "ProductionAutoembeddingCheckpointBinding",
    "ProductionAutoembeddingEvidenceReference",
    "production_autoembedding_evidence_references",
]
