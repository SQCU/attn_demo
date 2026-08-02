"""Shared construction and multi-scale objective for continuous SIT runs."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F

from codec.sit_continuous import Codec
from codec.sit_continuous_configuration import (
    continuous_sit_config_from_mapping,
)
from src.data import (
    CoefficientBatch,
    PackedSpectralPatches,
    pack_documents,
    prepare_spectral_patches,
    reconstruct_spectral_patches,
)
from src.dnn.modules import coefficient_reconstruction_losses


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
CHECKPOINT_FORMAT = "sit_continuous_training_v1"


class ContinuousSITLosses(NamedTuple):
    """Balanced scale-local and marginal prefix reconstruction geometry."""

    total: torch.Tensor
    prefix: torch.Tensor
    band_relative: torch.Tensor
    marginal_gain: torch.Tensor
    inactive_leakage: torch.Tensor
    document_mean: torch.Tensor
    document_rms: torch.Tensor
    document_covariance: torch.Tensor


class _PatchPrefixLosses(NamedTuple):
    """Prefix metrics reduced directly over the patch permutation."""

    total: torch.Tensor
    charbonnier: torch.Tensor
    document_mean: torch.Tensor
    document_rms: torch.Tensor
    document_covariance: torch.Tensor


def _merge_configuration(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        previous = merged.get(name)
        merged[name] = (
            _merge_configuration(previous, value)
            if isinstance(previous, Mapping) and isinstance(value, Mapping)
            else value
        )
    return merged


def load_configuration(path: Path) -> dict[str, object]:
    """Resolve the paper model configuration into one experiment mapping."""

    configuration = json.loads(path.read_text())
    experiment_path = configuration.pop("experiment_configuration", None)
    if experiment_path is not None:
        reference = Path(experiment_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        configuration = _merge_configuration(
            load_configuration(reference),
            configuration,
        )
    model_path = configuration.pop("model_configuration", None)
    if model_path is not None:
        reference = Path(model_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        base = json.loads(reference.read_text())
        model = dict(base["model"])
        model.update(configuration.get("model", {}))
        configuration["model"] = model
        if "data" not in configuration:
            configuration["data"] = base["data"]
    return configuration


def model_coefficients(
    coefficients: CoefficientBatch,
    dtype: torch.dtype,
) -> CoefficientBatch:
    return CoefficientBatch(
        bricks=coefficients.bricks.to(dtype=dtype),
        geometry=coefficients.geometry,
        source_parameters=coefficients.source_parameters,
    )


def model_patches(
    coefficients: CoefficientBatch,
    *,
    tokens_per_scale: int | Sequence[int],
    cells_per_patch: Sequence[int] | None = None,
    dtype: torch.dtype,
) -> PackedSpectralPatches:
    patches = prepare_spectral_patches(
        coefficients,
        tokens_per_scale=tokens_per_scale,
        cells_per_patch=cells_per_patch,
    )
    return PackedSpectralPatches(
        scale_values=tuple(
            values.to(dtype=dtype) for values in patches.scale_values
        ),
        framing=patches.framing,
    )


def build_codec(
    model_configuration: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> Codec:
    return Codec(
        continuous_sit_config_from_mapping(
            model_configuration,
            patch_dimensions,
        ),
        device=device,
        dtype=dtype,
    )


def prefix_reconstructions(
    scale_values: tuple[torch.Tensor, ...],
    framing,
    full_reconstruction: CoefficientBatch | None = None,
) -> tuple[CoefficientBatch, ...]:
    """Decode every complete scale prefix, zeroing only unavailable octaves."""

    incomplete = tuple(
        reconstruct_spectral_patches(
            tuple(
                values if scale <= prefix else torch.zeros_like(values)
                for scale, values in enumerate(scale_values)
            ),
            framing,
        )
        for prefix in range(len(scale_values) - 1)
    )
    complete = (
        reconstruct_spectral_patches(scale_values, framing)
        if full_reconstruction is None
        else full_reconstruction
    )
    return (*incomplete, complete)


def marginal_prefix_reconstructions(
    scale_values: tuple[torch.Tensor, ...],
    framing,
) -> tuple[CoefficientBatch, ...]:
    """Expose one scale's output gradient in each cumulative reconstruction."""

    return tuple(
        reconstruct_spectral_patches(
            tuple(
                (
                    values.detach()
                    if scale < prefix
                    else values
                    if scale == prefix
                    else torch.zeros_like(values)
                )
                for scale, values in enumerate(scale_values)
            ),
            framing,
        )
        for prefix in range(len(scale_values))
    )


def repeated_prefix_documents(
    prefixes: tuple[CoefficientBatch, ...],
    target: CoefficientBatch,
) -> tuple[CoefficientBatch, CoefficientBatch]:
    """Put document-major scale prefixes into the shared multi-rate reducer."""

    reconstructions = pack_documents(
        tuple(
            prefixes[prefix].document(document)
            for document in range(target.document_count)
            for prefix in range(len(prefixes))
        )
    )
    targets = pack_documents(
        tuple(
            target.document(document)
            for document in range(target.document_count)
            for _ in prefixes
        )
    )
    return reconstructions, targets


def paired_prefix_documents(
    reconstructions: tuple[CoefficientBatch, ...],
    targets: tuple[CoefficientBatch, ...],
) -> tuple[CoefficientBatch, CoefficientBatch]:
    """Pack corresponding learned and oracle band-limited prefixes."""

    return (
        pack_documents(
            tuple(
                reconstructions[prefix].document(document)
                for document in range(targets[0].document_count)
                for prefix in range(len(targets))
            )
        ),
        pack_documents(
            tuple(
                targets[prefix].document(document)
                for document in range(targets[0].document_count)
                for prefix in range(len(targets))
            )
        ),
    )


def _ragged_scale_context(
    expected: tuple[torch.Tensor, ...],
    framing,
    denominator_epsilon: float,
):
    documents = framing.document_offsets.shape[0] - 1
    document_ids = tuple(
        torch.repeat_interleave(
            torch.arange(
                documents,
                dtype=torch.int64,
                device=values.device,
            ),
            offsets.diff().to(torch.int64),
        )
        for values, offsets in zip(
            expected,
            framing.scale_document_offsets,
        )
    )
    square_sum = expected[0].new_zeros(documents, dtype=torch.float32)
    scalar_count = expected[0].new_zeros(documents, dtype=torch.float32)
    for values, ids, validity in zip(
        expected,
        document_ids,
        framing.scale_validity,
    ):
        valid = validity.float()
        square_sum.scatter_add_(
            0,
            ids,
            (values.float().square() * valid).sum(dim=-1),
        )
        scalar_count.scatter_add_(
            0,
            ids,
            valid.sum(dim=-1),
        )
    rms_square = (
        square_sum / scalar_count.clamp(min=1.0)
        + denominator_epsilon
    ).detach()
    return document_ids, rms_square


def _document_sum(
    row_values: torch.Tensor,
    document_ids: torch.Tensor,
    documents: int,
) -> torch.Tensor:
    return row_values.new_zeros(documents).scatter_add_(
        0,
        document_ids,
        row_values,
    )


def _ragged_epsilon_distortion(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    framing,
    *,
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
    gradient_geometry: str,
) -> torch.Tensor:
    document_ids, rms_square = _ragged_scale_context(
        expected,
        framing,
        denominator_epsilon,
    )
    documents = rms_square.shape[0]
    scale_distortions = []
    for prediction, target, ids, validity in zip(
        predicted,
        expected,
        document_ids,
        framing.scale_validity,
    ):
        prediction = prediction.float()
        target = target.float()
        valid = validity.float()
        epsilon_distortions = []
        for relative_epsilon in relative_epsilons:
            epsilon = (
                torch.sqrt(rms_square).index_select(0, ids)[:, None]
                * relative_epsilon
                + denominator_epsilon
            )
            temperature = (
                epsilon * gate_temperature + denominator_epsilon
            )
            live = (
                torch.sigmoid(
                    (target.detach().abs() - epsilon) / temperature
                )
                * valid
            )
            if gradient_geometry == "charbonnier":
                live_mass = _document_sum(
                    live.sum(dim=-1),
                    ids,
                    documents,
                )
                error = prediction - target
                measured = _document_sum(
                    (
                        live
                        * (
                            torch.sqrt(error.square() + epsilon.square())
                            - epsilon
                        )
                    ).sum(dim=-1),
                    ids,
                    documents,
                ) / (live_mass + denominator_epsilon)
                null = _document_sum(
                    (
                        live
                        * (
                            torch.sqrt(target.square() + epsilon.square())
                            - epsilon
                        )
                    ).sum(dim=-1),
                    ids,
                    documents,
                ) / (live_mass + denominator_epsilon)
                value = measured / (
                    null.detach() + denominator_epsilon
                )
            else:
                target_energy = _document_sum(
                    (live * target.square()).sum(dim=-1),
                    ids,
                    documents,
                )
                error_energy = _document_sum(
                    (live * (prediction - target).square()).sum(dim=-1),
                    ids,
                    documents,
                )
                relative = error_energy / (
                    target_energy.detach() + denominator_epsilon
                )
                gradient_value = (
                    error_energy
                    / torch.sqrt(
                        target_energy.detach() + denominator_epsilon
                    )
                    if gradient_geometry == "energy_balanced"
                    else (2.0**0.5)
                    * error_energy
                    / torch.sqrt(
                        (
                            target_energy + error_energy.detach()
                        ).detach()
                        + denominator_epsilon
                    )
                )
                value = gradient_value + (
                    relative - gradient_value
                ).detach()
            epsilon_distortions.append(value)
        scale_distortions.append(
            torch.stack(tuple(epsilon_distortions)).mean(dim=0).mean()
        )
    return torch.stack(tuple(scale_distortions))


def _ragged_inactive_leakage(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    framing,
    *,
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
) -> torch.Tensor:
    document_ids, rms_square = _ragged_scale_context(
        expected,
        framing,
        denominator_epsilon,
    )
    documents = rms_square.shape[0]
    scale_leakages = []
    for prediction, target, ids, validity in zip(
        predicted,
        expected,
        document_ids,
        framing.scale_validity,
    ):
        prediction = prediction.float()
        target = target.float()
        valid = validity.float()
        epsilon_leakages = []
        for relative_epsilon in relative_epsilons:
            epsilon = (
                torch.sqrt(rms_square).index_select(0, ids)[:, None]
                * relative_epsilon
                + denominator_epsilon
            )
            temperature = (
                epsilon * gate_temperature + denominator_epsilon
            )
            inactive = (
                1.0
                - torch.sigmoid(
                    (target.detach().abs() - epsilon) / temperature
                )
            ) * valid
            inactive_mass = _document_sum(
                inactive.sum(dim=-1),
                ids,
                documents,
            )
            null_energy = (
                rms_square * inactive_mass + denominator_epsilon
            ).detach()
            leakage_energy = _document_sum(
                (inactive * prediction.square()).sum(dim=-1),
                ids,
                documents,
            )
            relative = leakage_energy / null_energy
            bounded_gradient = (
                (2.0**0.5)
                * leakage_energy
                / torch.sqrt(null_energy + leakage_energy.detach())
            )
            epsilon_leakages.append(
                bounded_gradient
                + (relative - bounded_gradient).detach()
            )
        scale_leakages.append(
            torch.stack(tuple(epsilon_leakages)).mean(dim=0).mean()
        )
    return torch.stack(tuple(scale_leakages))


def epsilon_relative_band_distortion(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    *,
    tokens_per_scale: tuple[int, ...],
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
    framing=None,
) -> torch.Tensor:
    """Return null-normalized distortion for every wavelet scale.

    The target-derived gate is smooth and detached. A zero-valued prediction
    has distortion approximately one at every scale containing coefficients
    above the requested relative precision, irrespective of coefficient RMS
    or patch width.
    """

    if framing is not None and framing.patchification == "morton_chunks":
        return _ragged_epsilon_distortion(
            predicted,
            expected,
            framing,
            relative_epsilons=relative_epsilons,
            gate_temperature=gate_temperature,
            denominator_epsilon=denominator_epsilon,
            gradient_geometry="charbonnier",
        )
    documents = expected[0].shape[0] // tokens_per_scale[0]
    expected_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(expected, tokens_per_scale)
    )
    predicted_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(predicted, tokens_per_scale)
    )
    square_sum = torch.stack(
        tuple(values.square().sum(dim=-1) for values in expected_documents)
    ).sum(dim=0)
    scalar_count = sum(values.shape[-1] for values in expected_documents)
    document_rms = torch.sqrt(
        square_sum / scalar_count + denominator_epsilon
    ).detach()
    scale_distortions = []
    for prediction, target in zip(
        predicted_documents,
        expected_documents,
    ):
        epsilon_distortions = []
        for relative_epsilon in relative_epsilons:
            epsilon = (
                document_rms[:, None] * relative_epsilon
                + denominator_epsilon
            )
            temperature = (
                epsilon * gate_temperature + denominator_epsilon
            )
            live_weight = torch.sigmoid(
                (target.detach().abs() - epsilon) / temperature
            )
            live_mass = live_weight.sum(dim=-1) + denominator_epsilon
            error = prediction - target
            error_distance = (
                torch.sqrt(error.square() + epsilon.square()) - epsilon
            )
            null_distance = (
                torch.sqrt(target.square() + epsilon.square()) - epsilon
            )
            measured = (
                live_weight * error_distance
            ).sum(dim=-1) / live_mass
            null = (
                live_weight * null_distance
            ).sum(dim=-1) / live_mass
            epsilon_distortions.append(
                measured / (null.detach() + denominator_epsilon)
            )
        scale_distortions.append(
            torch.stack(tuple(epsilon_distortions)).mean(dim=0).mean()
        )
    return torch.stack(tuple(scale_distortions))


def epsilon_energy_balanced_band_distortion(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    *,
    tokens_per_scale: tuple[int, ...],
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
    framing=None,
) -> torch.Tensor:
    """Report relative band energy while equalizing its initial gradient norm.

    For squared error E and target energy N, E/N is the relative distortion,
    but its zero-predictor gradient norm grows as N^{-1/2}. E/sqrt(N) has
    constant zero-predictor output-gradient norm. The detached correction keeps
    the reported forward value E/N while using the latter derivative.
    """

    if framing is not None and framing.patchification == "morton_chunks":
        return _ragged_epsilon_distortion(
            predicted,
            expected,
            framing,
            relative_epsilons=relative_epsilons,
            gate_temperature=gate_temperature,
            denominator_epsilon=denominator_epsilon,
            gradient_geometry="energy_balanced",
        )
    documents = expected[0].shape[0] // tokens_per_scale[0]
    expected_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(expected, tokens_per_scale)
    )
    predicted_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(predicted, tokens_per_scale)
    )
    square_sum = torch.stack(
        tuple(values.square().sum(dim=-1) for values in expected_documents)
    ).sum(dim=0)
    scalar_count = sum(values.shape[-1] for values in expected_documents)
    document_rms = torch.sqrt(
        square_sum / scalar_count + denominator_epsilon
    ).detach()
    scale_distortions = []
    for prediction, target in zip(
        predicted_documents,
        expected_documents,
    ):
        epsilon_distortions = []
        for relative_epsilon in relative_epsilons:
            epsilon = (
                document_rms[:, None] * relative_epsilon
                + denominator_epsilon
            )
            temperature = (
                epsilon * gate_temperature + denominator_epsilon
            )
            live_weight = torch.sigmoid(
                (target.detach().abs() - epsilon) / temperature
            )
            target_energy = (
                live_weight * target.square()
            ).sum(dim=-1)
            error_energy = (
                live_weight * (prediction - target).square()
            ).sum(dim=-1)
            relative = error_energy / (
                target_energy.detach() + denominator_epsilon
            )
            gradient_balanced = error_energy / torch.sqrt(
                target_energy.detach() + denominator_epsilon
            )
            epsilon_distortions.append(
                gradient_balanced
                + (relative - gradient_balanced).detach()
            )
        scale_distortions.append(
            torch.stack(tuple(epsilon_distortions)).mean(dim=0).mean()
        )
    return torch.stack(tuple(scale_distortions))


def epsilon_prediction_bounded_band_distortion(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    *,
    tokens_per_scale: tuple[int, ...],
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
    framing=None,
) -> torch.Tensor:
    """Report relative error with bounded prediction-side gradient energy.

    The reported value remains E/N.  The derivative surrogate is
    sqrt(2) E / sqrt(N + stopgrad(E)).  With soft live weights in [0, 1], its
    per-epsilon output-gradient norm is no greater than two at the zero
    predictor (E=N) and no greater than 2 sqrt(2) during an arbitrarily large
    prediction excursion.  This retains the scale-balanced initialization
    while removing the sqrt(E/N) amplification of low-energy, badly predicted
    documents.
    """

    if framing is not None and framing.patchification == "morton_chunks":
        return _ragged_epsilon_distortion(
            predicted,
            expected,
            framing,
            relative_epsilons=relative_epsilons,
            gate_temperature=gate_temperature,
            denominator_epsilon=denominator_epsilon,
            gradient_geometry="prediction_bounded",
        )
    documents = expected[0].shape[0] // tokens_per_scale[0]
    expected_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(expected, tokens_per_scale)
    )
    predicted_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(predicted, tokens_per_scale)
    )
    square_sum = torch.stack(
        tuple(values.square().sum(dim=-1) for values in expected_documents)
    ).sum(dim=0)
    scalar_count = sum(values.shape[-1] for values in expected_documents)
    document_rms = torch.sqrt(
        square_sum / scalar_count + denominator_epsilon
    ).detach()
    scale_distortions = []
    for prediction, target in zip(
        predicted_documents,
        expected_documents,
    ):
        epsilon_distortions = []
        for relative_epsilon in relative_epsilons:
            epsilon = (
                document_rms[:, None] * relative_epsilon
                + denominator_epsilon
            )
            temperature = (
                epsilon * gate_temperature + denominator_epsilon
            )
            live_weight = torch.sigmoid(
                (target.detach().abs() - epsilon) / temperature
            )
            target_energy = (
                live_weight * target.square()
            ).sum(dim=-1)
            error_energy = (
                live_weight * (prediction - target).square()
            ).sum(dim=-1)
            relative = error_energy / (
                target_energy.detach() + denominator_epsilon
            )
            bounded_gradient = (2.0**0.5) * error_energy / torch.sqrt(
                (
                    target_energy
                    + error_energy.detach()
                ).detach()
                + denominator_epsilon
            )
            epsilon_distortions.append(
                bounded_gradient
                + (relative - bounded_gradient).detach()
            )
        scale_distortions.append(
            torch.stack(tuple(epsilon_distortions)).mean(dim=0).mean()
        )
    return torch.stack(tuple(scale_distortions))


def epsilon_inactive_band_leakage(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    *,
    tokens_per_scale: tuple[int, ...],
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
    framing=None,
) -> torch.Tensor:
    """Penalize detail written outside target epsilon support.

    The live-support objectives reward recovery of important target
    coefficients but give their complement no direct relative-error gradient.
    This term treats that complement as a zero code at each requested epsilon.
    Its reported value is false-support energy divided by document RMS energy
    over the inactive coordinates. The backward surrogate bounds the
    prediction-side gradient norm by ``2 sqrt(2)`` even when an early decoder
    writes a large structured residual into an almost-empty fine band.
    """

    if framing is not None and framing.patchification == "morton_chunks":
        return _ragged_inactive_leakage(
            predicted,
            expected,
            framing,
            relative_epsilons=relative_epsilons,
            gate_temperature=gate_temperature,
            denominator_epsilon=denominator_epsilon,
        )
    documents = expected[0].shape[0] // tokens_per_scale[0]
    expected_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(expected, tokens_per_scale)
    )
    predicted_documents = tuple(
        values.float().reshape(documents, tokens, -1).flatten(1)
        for values, tokens in zip(predicted, tokens_per_scale)
    )
    square_sum = torch.stack(
        tuple(values.square().sum(dim=-1) for values in expected_documents)
    ).sum(dim=0)
    scalar_count = sum(values.shape[-1] for values in expected_documents)
    document_rms_square = (
        square_sum / scalar_count + denominator_epsilon
    ).detach()
    scale_leakages = []
    for prediction, target in zip(
        predicted_documents,
        expected_documents,
    ):
        epsilon_leakages = []
        for relative_epsilon in relative_epsilons:
            epsilon = (
                torch.sqrt(document_rms_square)[:, None] * relative_epsilon
                + denominator_epsilon
            )
            temperature = (
                epsilon * gate_temperature + denominator_epsilon
            )
            live_weight = torch.sigmoid(
                (target.detach().abs() - epsilon) / temperature
            )
            inactive_weight = 1.0 - live_weight
            inactive_mass = inactive_weight.sum(dim=-1)
            null_energy = (
                document_rms_square * inactive_mass
                + denominator_epsilon
            ).detach()
            leakage_energy = (
                inactive_weight * prediction.square()
            ).sum(dim=-1)
            relative = leakage_energy / null_energy
            bounded_gradient = (2.0**0.5) * leakage_energy / torch.sqrt(
                null_energy + leakage_energy.detach()
            )
            epsilon_leakages.append(
                bounded_gradient
                + (relative - bounded_gradient).detach()
            )
        scale_leakages.append(
            torch.stack(tuple(epsilon_leakages)).mean(dim=0).mean()
        )
    return torch.stack(tuple(scale_leakages))


def cumulative_full_target_reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> ContinuousSITLosses:
    """Retain the first run's cumulative full-target objective verbatim."""

    prefixes = prefix_reconstructions(
        scale_values,
        target_patches.framing,
    )
    reconstruction, repeated_target = repeated_prefix_documents(
        prefixes,
        target,
    )
    accumulation_dtype = DTYPES[
        str(loss_configuration["accumulation_dtype"])
    ]
    values = coefficient_reconstruction_losses(
        model_coefficients(reconstruction, accumulation_dtype),
        model_coefficients(repeated_target, accumulation_dtype),
        rates=len(prefixes),
        charbonnier_weight=float(
            loss_configuration["charbonnier_weight"]
        ),
        charbonnier_epsilon=float(
            loss_configuration["charbonnier_epsilon"]
        ),
        document_mean_weight=float(
            loss_configuration["document_mean_weight"]
        ),
        document_rms_weight=float(
            loss_configuration["document_rms_weight"]
        ),
        document_covariance_weight=float(
            loss_configuration["document_covariance_weight"]
        ),
    )
    inactive = torch.zeros_like(values.total)
    return ContinuousSITLosses(
        total=values.total,
        prefix=values.charbonnier,
        band_relative=inactive,
        marginal_gain=inactive,
        inactive_leakage=inactive,
        document_mean=values.document_mean,
        document_rms=values.document_rms,
        document_covariance=values.document_covariance,
    )


def _patch_prefix_reconstruction_losses(
    predicted_scales: tuple[torch.Tensor, ...],
    expected_scales: tuple[torch.Tensor, ...],
    framing,
    *,
    charbonnier_weight: float,
    charbonnier_epsilon: float,
    document_mean_weight: float,
    document_rms_weight: float,
    document_covariance_weight: float,
) -> _PatchPrefixLosses:
    """Reduce the exact prefix objective without rebuilding documents.

    Morton chunking and coefficient-brick packing are permutations. The
    objective uses only coordinatewise distances and document scalar moments,
    so its sufficient statistics can be accumulated over valid patch values
    directly. Each earlier scale is detached at a later prefix, preserving the
    existing marginal-scale gradient contract.
    """

    documents = framing.document_offsets.shape[0] - 1
    scale_statistics = []
    full_scalar_counts = predicted_scales[0].new_zeros(documents)
    for prediction, target, offsets, validity, valid_coefficients in zip(
        predicted_scales,
        expected_scales,
        framing.scale_document_offsets,
        framing.scale_validity,
        framing.scale_valid_coefficients,
    ):
        row_counts = offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                documents,
                dtype=torch.int64,
                device=prediction.device,
            ),
            row_counts,
            output_size=prediction.shape[0],
        )
        valid = validity.to(dtype=prediction.dtype)
        difference = prediction - target
        row_statistics = torch.stack(
            (
                (
                    (
                        torch.sqrt(
                            difference.square()
                            + charbonnier_epsilon**2
                        )
                        - charbonnier_epsilon
                    )
                    * valid
                ).sum(dim=-1),
                (prediction * valid).sum(dim=-1),
                (prediction.square() * valid).sum(dim=-1),
                (target * valid).sum(dim=-1),
                (target.square() * valid).sum(dim=-1),
            ),
            dim=-1,
        )
        scale_statistics.append(
            prediction.new_zeros(documents, 5).index_add_(
                0,
                document_ids,
                row_statistics,
            )
        )
        full_scalar_counts.index_add_(
            0,
            document_ids,
            valid_coefficients.to(dtype=prediction.dtype),
        )

    prefix_charbonnier = []
    prefix_mean = []
    prefix_rms = []
    prefix_covariance = []
    previous = torch.zeros_like(scale_statistics[0])
    scalar_counts = full_scalar_counts.clamp(min=1.0)
    for current in scale_statistics:
        statistics = previous.detach() + current
        (
            charbonnier_sum,
            predicted_sum,
            predicted_square_sum,
            expected_sum,
            expected_square_sum,
        ) = statistics.unbind(dim=-1)
        predicted_mean = predicted_sum / scalar_counts
        expected_mean = expected_sum / scalar_counts
        predicted_square_mean = predicted_square_sum / scalar_counts
        expected_square_mean = expected_square_sum / scalar_counts
        expected_rms_square = (
            expected_square_mean + charbonnier_epsilon**2
        )
        expected_rms = torch.sqrt(expected_rms_square)
        predicted_rms = torch.sqrt(
            predicted_square_mean + charbonnier_epsilon**2
        )
        predicted_covariance = (
            predicted_square_mean - predicted_mean.square()
        ).clamp_min(0)
        expected_covariance = (
            expected_square_mean - expected_mean.square()
        ).clamp_min(0)
        prefix_charbonnier.append(
            (
                charbonnier_sum
                / scalar_counts
                / expected_rms
            ).mean()
        )
        prefix_mean.append(
            (
                (predicted_mean - expected_mean).square()
                / expected_rms_square
            ).mean()
        )
        prefix_rms.append(
            (
                (predicted_rms - expected_rms).square()
                / expected_rms_square
            ).mean()
        )
        prefix_covariance.append(
            (
                (predicted_covariance - expected_covariance).square()
                / (
                    expected_covariance.square()
                    + charbonnier_epsilon**2
                )
            ).mean()
        )
        previous = previous + current

    charbonnier = torch.stack(tuple(prefix_charbonnier))
    document_mean = torch.stack(tuple(prefix_mean))
    document_rms = torch.stack(tuple(prefix_rms))
    document_covariance = torch.stack(tuple(prefix_covariance))
    total = (
        charbonnier_weight * charbonnier
        + document_mean_weight * document_mean
        + document_rms_weight * document_rms
        + document_covariance_weight * document_covariance
    )
    return _PatchPrefixLosses(
        total=total,
        charbonnier=charbonnier,
        document_mean=document_mean,
        document_rms=document_rms,
        document_covariance=document_covariance,
    )


def _balanced_scale_reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
    band_distortion: Callable[..., torch.Tensor],
    inactive_leakage: Callable[..., torch.Tensor] | None = None,
) -> ContinuousSITLosses:
    """Train every scale against its own band and band-limited field target."""

    accumulation_dtype = DTYPES[
        str(loss_configuration["accumulation_dtype"])
    ]
    predicted_scales = tuple(
        values.to(dtype=accumulation_dtype) for values in scale_values
    )
    expected_scales = tuple(
        values.to(dtype=accumulation_dtype)
        for values in target_patches.scale_values
    )
    prefix = _patch_prefix_reconstruction_losses(
        predicted_scales,
        expected_scales,
        target_patches.framing,
        charbonnier_weight=float(
            loss_configuration["charbonnier_weight"]
        ),
        charbonnier_epsilon=float(
            loss_configuration["charbonnier_epsilon"]
        ),
        document_mean_weight=float(
            loss_configuration["document_mean_weight"]
        ),
        document_rms_weight=float(
            loss_configuration["document_rms_weight"]
        ),
        document_covariance_weight=float(
            loss_configuration["document_covariance_weight"]
        ),
    )
    relative_epsilons = tuple(
        float(value)
        for value in loss_configuration["relative_epsilons"]
    )
    band_relative = band_distortion(
        predicted_scales,
        expected_scales,
        tokens_per_scale=target_patches.framing.tokens_per_scale,
        relative_epsilons=relative_epsilons,
        gate_temperature=float(loss_configuration["gate_temperature"]),
        denominator_epsilon=float(
            loss_configuration["denominator_epsilon"]
        ),
        framing=target_patches.framing,
    )
    minimum_gain = float(
        loss_configuration["minimum_marginal_recovery"]
    )
    gain_temperature = float(
        loss_configuration["marginal_gain_temperature"]
    )
    marginal_gain = gain_temperature * F.softplus(
        (
            band_relative - (1.0 - minimum_gain)
        ) / gain_temperature
    )
    leakage = (
        torch.zeros_like(band_relative)
        if inactive_leakage is None
        else inactive_leakage(
            predicted_scales,
            expected_scales,
            tokens_per_scale=target_patches.framing.tokens_per_scale,
            relative_epsilons=relative_epsilons,
            gate_temperature=float(loss_configuration["gate_temperature"]),
            denominator_epsilon=float(
                loss_configuration["denominator_epsilon"]
            ),
            framing=target_patches.framing,
        )
    )
    leakage_scale_weights = torch.as_tensor(
        tuple(
            float(value)
            for value in loss_configuration.get(
                "inactive_leakage_scale_weights",
                (1.0,) * len(predicted_scales),
            )
        ),
        device=band_relative.device,
        dtype=band_relative.dtype,
    )
    unweighted_total = (
        float(loss_configuration["prefix_weight"]) * prefix.total
        + float(loss_configuration["band_relative_weight"])
        * band_relative
        + float(loss_configuration["marginal_gain_weight"])
        * marginal_gain
        + float(loss_configuration.get("inactive_leakage_weight", 0.0))
        * leakage
        * leakage_scale_weights
    )
    scale_weights = torch.as_tensor(
        tuple(
            float(value)
            for value in loss_configuration.get(
                "scale_weights",
                (1.0,) * len(predicted_scales),
            )
        ),
        device=unweighted_total.device,
        dtype=unweighted_total.dtype,
    )
    total = unweighted_total * scale_weights / scale_weights.mean()
    return ContinuousSITLosses(
        total=total,
        prefix=prefix.charbonnier,
        band_relative=band_relative,
        marginal_gain=marginal_gain,
        inactive_leakage=leakage,
        document_mean=prefix.document_mean,
        document_rms=prefix.document_rms,
        document_covariance=prefix.document_covariance,
    )


def balanced_scale_reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> ContinuousSITLosses:
    """Apply fully null-normalized Charbonnier band gradients."""

    return _balanced_scale_reconstruction_losses(
        scale_values,
        target_patches,
        target,
        loss_configuration,
        epsilon_relative_band_distortion,
    )


def gradient_balanced_scale_reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> ContinuousSITLosses:
    """Apply null-relative values with energy-balanced scale gradients."""

    return _balanced_scale_reconstruction_losses(
        scale_values,
        target_patches,
        target,
        loss_configuration,
        epsilon_energy_balanced_band_distortion,
    )


def support_preserving_scale_reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> ContinuousSITLosses:
    """Balance live recovery against bounded false-support writes."""

    return _balanced_scale_reconstruction_losses(
        scale_values,
        target_patches,
        target,
        loss_configuration,
        epsilon_energy_balanced_band_distortion,
        epsilon_inactive_band_leakage,
    )


def prediction_bounded_scale_reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> ContinuousSITLosses:
    """Use relative band values with bounded scale-balanced gradients."""

    return _balanced_scale_reconstruction_losses(
        scale_values,
        target_patches,
        target,
        loss_configuration,
        epsilon_prediction_bounded_band_distortion,
    )


LOSS_FUNCTIONS = {
    "coefficient_charbonnier_moments": (
        cumulative_full_target_reconstruction_losses
    ),
    "epsilon_relative_band_marginal_prefix": (
        balanced_scale_reconstruction_losses
    ),
    "epsilon_energy_balanced_marginal_prefix": (
        gradient_balanced_scale_reconstruction_losses
    ),
    "epsilon_energy_balanced_support_preserving_prefix": (
        support_preserving_scale_reconstruction_losses
    ),
    "epsilon_prediction_bounded_marginal_prefix": (
        prediction_bounded_scale_reconstruction_losses
    ),
}


def reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> ContinuousSITLosses:
    """Apply the configuration-selected coefficient-native task geometry."""

    return LOSS_FUNCTIONS[str(loss_configuration["name"])](
        scale_values,
        target_patches,
        target,
        loss_configuration,
    )


__all__ = [
    "CHECKPOINT_FORMAT",
    "ContinuousSITLosses",
    "DTYPES",
    "build_codec",
    "balanced_scale_reconstruction_losses",
    "cumulative_full_target_reconstruction_losses",
    "load_configuration",
    "model_coefficients",
    "model_patches",
    "prefix_reconstructions",
    "marginal_prefix_reconstructions",
    "paired_prefix_documents",
    "epsilon_relative_band_distortion",
    "epsilon_energy_balanced_band_distortion",
    "epsilon_prediction_bounded_band_distortion",
    "epsilon_inactive_band_leakage",
    "gradient_balanced_scale_reconstruction_losses",
    "support_preserving_scale_reconstruction_losses",
    "prediction_bounded_scale_reconstruction_losses",
    "reconstruction_losses",
    "repeated_prefix_documents",
]
