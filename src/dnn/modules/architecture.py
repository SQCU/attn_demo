"""Architectural allowlist and composition-only source checker.

The checker is intentionally AST based. Substring linting cannot distinguish a
docstring from an executed constructor and import linting alone cannot catch
``torch.matmul`` or an image-layout method reached through a tensor.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import NamedTuple


APPROVED_RUNTIME_EXPORTS = frozenset(
    {
        "AdditiveCouplingBlock",
        "CodexIIITokenization",
        "CodexIIITokenizer",
        "CodexIIIVocabulary",
        "PackedCausalTransformer",
        "ContinuousSITConfig",
        "ContinuousSITTransformerConfig",
        "ContinuousSITDecoder",
        "ContinuousSITDecoding",
        "ContinuousSITEncoder",
        "ContinuousSITEncoding",
        "ContinuousSITOutput",
        "ContinuousSpectralImageTokenizer",
        "ReferenceContinuousSpectralImageTokenizer",
        "ContinuousEpsilonZTCField",
        "EpsilonZTCFieldEstimate",
        "EpsilonZTCFieldEstimator",
        "EpsilonZTCFieldEstimatorConfig",
        "EpsilonZTCFieldRVQ",
        "EpsilonZTCFieldRVQEncoding",
        "PackedEpsilonZTCSequence",
        "epsilon_ztc_mask_logits",
        "FactorizedSliceReadout",
        "FactorizedSparseVocabulary",
        "FactorizedTokenization",
        "FiniteScalarTokenization",
        "HardIdentityQuantization",
        "HouseholderMatrixTile",
        "HouseholderTilePlan",
        "IntercodeVAux",
        "IntercodeIV",
        "IntercodeIVContext",
        "IntercodeVContext",
        "IntercodeVCore",
        "IntercodeVEncoding",
        "IdentityGatedOrthogonalFrames",
        "AdaLNFreeH3SparseBlock",
        "CompiledH3SparseSwiGLU",
        "H3ConditionExpertRouter",
        "H3ExpertRouting",
        "H3FourierTimestepCarrier",
        "H3SparseBlockOutput",
        "H3SparseFFNOutput",
        "CompiledH3BidirectionalSparseAttention",
        "H3IndexerSelection",
        "H3SparseAttentionOperands",
        "AdaLNFreeSparseH3Denoiser",
        "SparseH3DenoiserOutput",
        "SparseH3TokenRefiner",
        "SparseH3TokenRefinerOutput",
        "LearnedRoutedSparseAttention",
        "LearnedSparseExpertFFN",
        "LearnedTopKRouter",
        "LearnedVariableSupportRouter",
        "PackedDeltaReadout",
        "PrefixZeroUnpack",
        "RMSPostNorm",
        "CausalSourceRelativeRMSGate",
        "ReversibleCouplingOutput",
        "ReversibleCouplingStack",
        "ReversibleModule",
        "ReversibleVectorAnalysis",
        "ReversibleVectorSynthesis",
        "RouterOutput",
        "RoutedSparseSequenceUpdate",
        "SparseAttentionAux",
        "SparseFFNAux",
        "StreamingHouseholder",
        "TopKRouting",
        "TiedOrthogonalFiniteScalarQuantizer",
        "UpdateOutput",
        "VariableSupportRouter",
        "VariableSupportRouting",
        "VariableSupportTokenizer",
        "VectorAnalysisOutput",
        "VectorPack",
        "VectorPrefix",
        "hard_identity_quantization",
        "multi_rate_reconstruction_loss",
        "paired_identity_reflectors",
        "packed_document_mean",
        "topk_straight_through",
        "reference_selected_h3_swiglu",
        "variable_topk_straight_through",
    }
)

COMPOSITION_ONLY_CODEC_BASENAMES = frozenset(
    {
        "encoder_iv.py",
        "intercode_v.py",
        "decoder_iv.py",
        "encoder_sit_continuous.py",
        "decoder_sit_continuous.py",
        "sit_continuous.py",
    }
)

FORBIDDEN_ARCHITECTURE_FRAGMENTS = frozenset(
    {
        "attention",
        "conv",
        "grid_sample",
        "im2col",
        "kernel_attention",
        "linear_attention",
        "multihead",
        "patch",
        "pixel_shuffle",
        "unfold",
    }
)


class CompositionOnlyPolicy(NamedTuple):
    """Imports and constructors permitted in thin codec compositions."""

    allowed_import_roots: frozenset[str] = frozenset(
        {
            "__future__",
            "torch",
            "src.dnn.modules",
        }
    )
    allowed_runtime_exports: frozenset[str] = APPROVED_RUNTIME_EXPORTS
    allowed_builtins: frozenset[str] = frozenset(
        {
            "ValueError",
            "bool",
            "float",
            "int",
            "len",
            "list",
            "range",
            "super",
            "tuple",
        }
    )
    forbidden_fragments: frozenset[str] = FORBIDDEN_ARCHITECTURE_FRAGMENTS
    allow_direct_tensor_algebra: bool = False


class CompositionViolation(NamedTuple):
    line: int
    column: int
    message: str

    def format(self, filename: str) -> str:
        return (
            f"{filename}:{self.line}:{self.column}: "
            f"{self.message}"
        )


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return None if parent is None else f"{parent}.{node.attr}"
    return None


class _CompositionVisitor(ast.NodeVisitor):
    def __init__(self, policy: CompositionOnlyPolicy):
        self.policy = policy
        self.violations = []
        self.approved_aliases = set(policy.allowed_runtime_exports)

    def _violation(self, node: ast.AST, message: str) -> None:
        self.violations.append(
            CompositionViolation(
                line=getattr(node, "lineno", 1),
                column=getattr(node, "col_offset", 0) + 1,
                message=message,
            )
        )

    def _import_is_allowed(self, module: str) -> bool:
        return any(
            module == root or module.startswith(root + ".")
            for root in self.policy.allowed_import_roots
        )

    def _has_forbidden_fragment(self, name: str) -> bool:
        lowered = name.lower()
        return any(
            fragment in lowered
            for fragment in self.policy.forbidden_fragments
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not self._import_is_allowed(alias.name):
                self._violation(
                    node,
                    f"import {alias.name!r} is outside the composition allowlist",
                )
            elif alias.name.startswith("src.dnn.modules."):
                self._violation(
                    node,
                    "codec compositions must import from the public "
                    "'src.dnn.modules' boundary",
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if not self._import_is_allowed(module):
            self._violation(
                node,
                f"import from {module!r} is outside the composition allowlist",
            )
        elif module.startswith("src.dnn.modules."):
            self._violation(
                node,
                "codec compositions must import from the public "
                "'src.dnn.modules' boundary",
            )
        if module == "src.dnn.modules":
            for alias in node.names:
                if alias.name not in self.policy.allowed_runtime_exports:
                    self._violation(
                        node,
                        f"{alias.name!r} is not an approved DNN module export",
                    )
                else:
                    self.approved_aliases.add(alias.asname or alias.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for base in node.bases:
            name = _dotted_name(base)
            if (
                name is not None
                and name.startswith("torch.")
                and name != "torch.nn.Module"
            ):
                self._violation(
                    base,
                    f"codec wrapper cannot inherit runtime primitive {name!r}",
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _dotted_name(node.func)
        super_method = (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
        )
        if name is not None and self._has_forbidden_fragment(name):
            self._violation(
                node,
                f"forbidden architectural call {name!r}",
            )
        elif super_method:
            pass
        elif name in self.approved_aliases:
            pass
        elif name in self.policy.allowed_builtins:
            pass
        elif name is not None and name.startswith("self."):
            pass
        else:
            self._violation(
                node,
                f"call {name or '<dynamic>'!r} is not composition-only",
            )
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if (
            not self.policy.allow_direct_tensor_algebra
            and isinstance(
                node.op,
                (
                    ast.Add,
                    ast.Div,
                    ast.FloorDiv,
                    ast.MatMult,
                    ast.Mod,
                    ast.Mult,
                    ast.Pow,
                    ast.Sub,
                ),
            )
        ):
            self._violation(
                node,
                "direct tensor/scalar algebra is not composition-only",
            )
        self.generic_visit(node)


def composition_only_violations(
    source: str,
    *,
    filename: str = "<source>",
    policy: CompositionOnlyPolicy | None = None,
) -> tuple[CompositionViolation, ...]:
    """Return deterministic AST/import violations for one source string."""

    selected_policy = CompositionOnlyPolicy() if policy is None else policy
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as error:
        return (
            CompositionViolation(
                line=error.lineno or 1,
                column=error.offset or 1,
                message=f"syntax error: {error.msg}",
            ),
        )
    visitor = _CompositionVisitor(selected_policy)
    visitor.visit(tree)
    return tuple(visitor.violations)


def assert_composition_only(
    path: str | Path,
    *,
    policy: CompositionOnlyPolicy | None = None,
) -> None:
    """Assert that a codec source file contains composition, not new kernels."""

    source_path = Path(path)
    violations = composition_only_violations(
        source_path.read_text(),
        filename=str(source_path),
        policy=policy,
    )
    if violations:
        details = "\n".join(
            violation.format(str(source_path))
            for violation in violations
        )
        raise AssertionError(
            f"{source_path} is not composition-only:\n{details}"
        )


def assert_composition_only_codec_tree(
    repository_root: str | Path,
    *,
    policy: CompositionOnlyPolicy | None = None,
    require_all: bool = False,
) -> tuple[Path, ...]:
    """Check every standing composition-only codec target that exists.

    The targets intentionally become enforced one at a time as their thin
    wrappers land. Set ``require_all`` only after all three wrappers exist.
    """

    root = Path(repository_root)
    codec_root = root / "codec"
    checked: list[Path] = []
    missing: list[Path] = []
    for basename in sorted(COMPOSITION_ONLY_CODEC_BASENAMES):
        path = codec_root / basename
        if path.exists():
            assert_composition_only(path, policy=policy)
            checked.append(path)
        else:
            missing.append(path)
    if require_all and missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"missing composition-only codec targets: {formatted}"
        )
    return tuple(checked)
