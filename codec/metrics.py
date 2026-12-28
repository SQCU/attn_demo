"""Source-form metric relations, RGB metrics, text terminal OCR, and autoembedding bindings."""


from __future__ import annotations


from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import TYPE_CHECKING, NamedTuple

from PIL import Image
import torch

from src.artifact_publication import file_sha256
from src.data.header import (
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    SampledFieldDocumentErrorEnergy,
    TaskMetricRelation,
    TaskMetricTable,
    packed_owner_ids,
    packed_task_metric_coordinate_rows,
    sampled_field_document_error_energy,
    sampled_field_domains_equal,
    task_metric_coordinate_column,
    task_metric_table,
)
from src.data.immutable_artifact_identity import valid_sha256_identity
from src.literal_numeric import (
    literal_boolean,
    literal_integer,
    literal_real,
    literal_string,
)


if TYPE_CHECKING:
    from codec.presentation import SourceFormArtifactArrival


# --- field_temporal_metric_relation ---

class TaskBasisInterpretation(NamedTuple):
    """One secondary relation and its optional source-form pair."""

    relation: TaskMetricRelation
    target: object | None
    reconstruction: object | None


def representative_document_indices(
    document_relation: TaskMetricTable,
    source_identities: tuple[int, ...],
) -> torch.Tensor:
    """Resolve configured identities on device without source-type inference."""

    requested = torch.tensor(
        source_identities,
        dtype=document_relation.axis_coordinates.values.dtype,
        device=document_relation.axis_coordinates.values.device,
    )
    document_source_identities = task_metric_coordinate_column(
        document_relation.axis_coordinates,
        0,
    )
    matches = (
        document_source_identities[:, None]
        == requested[None, :]
    )
    match bool(matches.sum(0).eq(1).all().to("cpu")):
        case True:
            return matches.to(torch.int64).argmax(0)
        case False:
            raise KeyError(
                "representative identities are absent or non-unique: "
                f"{matches.sum(0).to('cpu').tolist()!r}"
            )


class SampledFieldSourceFormFunctional(NamedTuple):
    """Exact sampled-field synthesis identity and its named error column."""

    basis_name: str
    metric_name: str


def _source_form_mse_relation(
    source_identities: torch.Tensor,
    metric_columns: torch.Tensor,
    functional: SampledFieldSourceFormFunctional,
    additional_document_metrics: tuple[tuple[str, torch.Tensor], ...],
) -> TaskMetricRelation:
    additional_names = tuple(name for name, _ in additional_document_metrics)
    additional_columns = tuple(
        values.to(dtype=torch.float64)[:, None]
        for _, values in additional_document_metrics
    )
    return TaskMetricRelation(
        basis_name=functional.basis_name,
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    source_identities[:, None]
                ),
                metric_names=(functional.metric_name, *additional_names),
                metric_columns=torch.cat(
                    (metric_columns, *additional_columns),
                    dim=1,
                ),
            ),
        ),
    )


def packed_field_source_form_interpretation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional: SampledFieldSourceFormFunctional,
    additional_compatibility: bool,
    additional_document_metrics: tuple[tuple[str, torch.Tensor], ...] = (),
) -> TaskBasisInterpretation:
    """Measure a full source-authored target against named reconstruction."""

    match (
        sampled_field_domains_equal(target.geometry, reconstruction.geometry)
        and additional_compatibility
    ):
        case False:
            raise ValueError(
                f"{functional.basis_name} produced an incompatible target and "
                "reconstruction sampled-field relation"
            )
        case True:
            match sampled_field_document_error_energy(target, reconstruction):
                case SampledFieldDocumentErrorEnergy(
                    squared_error=squared_error,
                    scalar_counts=scalar_counts,
                ):
                    pass
            metric_columns = (
                squared_error
                / scalar_counts.to(torch.float64).clamp_min(1.0)
            )[:, None]
    return TaskBasisInterpretation(
        relation=_source_form_mse_relation(
            source_identities,
            metric_columns,
            functional,
            additional_document_metrics,
        ),
        target=target,
        reconstruction=reconstruction,
    )


def _selected_packed_field_documents(
    fields: PackedSampledFields,
    selected_documents: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Extract only explicitly selected terminal presentation fields."""

    return tuple(
        fields.values[
            int(fields.geometry.document_offsets[document]) : int(
                fields.geometry.document_offsets[document + 1]
            ),
            : int(fields.geometry.runtime_scalar_counts[document]),
        ].reshape(
            *(int(value) for value in fields.geometry.domain_extents[document]),
            int(fields.geometry.runtime_scalar_counts[document]),
        )
        for document in selected_documents
    )


def packed_sampled_field_documents(
    fields: PackedSampledFields,
) -> tuple[torch.Tensor, ...]:
    """Expose every ragged sampled-field document at its native geometry."""

    return _selected_packed_field_documents(
        fields,
        range(fields.geometry.domain_extents.shape[0]),
    )


def selected_representative_packed_field_pairs(
    relation: TaskMetricRelation,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    representative_source_identities: tuple[int, ...],
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
]:
    """Resolve and extract the terminal representative field pairs once."""

    selected = representative_document_indices(
        task_metric_table(relation, "document"),
        representative_source_identities,
    )
    selected_documents = tuple(int(value) for value in selected)
    return (
        selected,
        _selected_packed_field_documents(target, selected_documents),
        _selected_packed_field_documents(reconstruction, selected_documents),
    )


# --- image_source_form_metrics ---

RGB_HISTOGRAM_BIN_COUNT = 64
IMAGE_METRIC_EPSILON = 1.0e-8
IMAGE_HISTOGRAM_CHUNK_PIXELS = 262144
_TEXT_OCR_DISTRIBUTION_NAMES = (
    "character_recovery",
    "mismatched_character_recovery",
    "word_support",
    "mismatched_word_support",
)


def _sanitize_unit_pixels(values: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(
        values.to(torch.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)


def _quantize_bins(values: torch.Tensor, bin_count: int) -> torch.Tensor:
    return (values * bin_count).to(torch.int64).clamp_max(bin_count - 1)


def _guarded_cosine(
    numerator: torch.Tensor,
    energy_a: torch.Tensor,
    energy_b: torch.Tensor,
) -> torch.Tensor:
    denominator = (energy_a * energy_b).sqrt()
    return torch.where(
        denominator.gt(IMAGE_METRIC_EPSILON),
        numerator / denominator.clamp_min(IMAGE_METRIC_EPSILON),
        energy_a.le(IMAGE_METRIC_EPSILON)
        & energy_b.le(IMAGE_METRIC_EPSILON),
    ).to(torch.float64)


def sampled_fields_after_scalar_lane_to_rgb(
    fields: PackedSampledFields,
    presentation: PackedScalarLaneToRGBPresentation,
) -> PackedSampledFields:
    """Apply one explicit per-document scalar-lane projection to display RGB."""

    lane_positions = presentation.scalar_lane_positions.to(
        dtype=torch.int64,
        device=fields.values.device,
    )
    doc_ids = packed_owner_ids(
        fields.geometry.document_offsets.to(device=fields.values.device),
        row_count=fields.values.shape[0],
    )
    values = fields.values.gather(1, lane_positions.index_select(0, doc_ids))
    return PackedSampledFields(
        values,
        fields.geometry._replace(
            runtime_scalar_counts=torch.full_like(
                fields.geometry.runtime_scalar_counts,
                3,
            )
        ),
    )


def rgb_histogram_probabilities(
    fields: tuple[torch.Tensor, ...],
    *,
    bin_count: int = RGB_HISTOGRAM_BIN_COUNT,
) -> torch.Tensor:
    """Measure one bounded RGB histogram for every ragged image document."""

    histograms = []
    for field in fields:
        channel_count = field.shape[-1]
        pixels = field.reshape(-1, channel_count)
        counts = torch.zeros(
            (channel_count, bin_count),
            dtype=torch.int64,
            device=field.device,
        )
        for begin in range(0, pixels.shape[0], IMAGE_HISTOGRAM_CHUNK_PIXELS):
            chunk = _sanitize_unit_pixels(
                pixels[begin : begin + IMAGE_HISTOGRAM_CHUNK_PIXELS]
            )
            indices = _quantize_bins(chunk, bin_count)
            flat_indices = (
                indices
                + torch.arange(
                    channel_count,
                    dtype=torch.int64,
                    device=field.device,
                )[None, :]
                * bin_count
            ).reshape(-1)
            counts.view(-1).scatter_add_(
                0,
                flat_indices,
                torch.ones_like(flat_indices),
            )
        floating_counts = counts.to(torch.float64)
        histograms.append(
            floating_counts
            / floating_counts.sum(-1, keepdim=True).clamp_min(1.0)
        )
    return torch.stack(tuple(histograms))


def _support_kl(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    present = target.gt(0.0)
    return torch.where(
        present,
        target
        * (
            target.clamp_min(IMAGE_METRIC_EPSILON).log()
            - reconstruction.clamp_min(IMAGE_METRIC_EPSILON).log()
        ),
        0.0,
    ).sum(-1)


def _spatial_correlation_error(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    target_values = target.reshape(-1, target.shape[-1]).to(torch.float64)
    reconstruction_values = reconstruction.reshape(
        -1, reconstruction.shape[-1]
    ).to(torch.float64)
    target_centered = target_values - target_values.mean(0, keepdim=True)
    reconstruction_centered = (
        reconstruction_values
        - reconstruction_values.mean(0, keepdim=True)
    )
    numerator = (target_centered * reconstruction_centered).sum(0)
    target_energy = target_centered.square().sum(0)
    reconstruction_energy = reconstruction_centered.square().sum(0)
    correlation = _guarded_cosine(
        numerator,
        target_energy,
        reconstruction_energy,
    )
    return 1.0 - correlation.mean()


def _gradient_cosine_error(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    target_gradient = torch.cat(
        (
            (target[1:] - target[:-1]).reshape(-1),
            (target[:, 1:] - target[:, :-1]).reshape(-1),
        )
    ).to(torch.float64)
    reconstruction_gradient = torch.cat(
        (
            (reconstruction[1:] - reconstruction[:-1]).reshape(-1),
            (reconstruction[:, 1:] - reconstruction[:, :-1]).reshape(-1),
        )
    ).to(torch.float64)
    cosine = _guarded_cosine(
        (target_gradient * reconstruction_gradient).sum(),
        target_gradient.square().sum(),
        reconstruction_gradient.square().sum(),
    )
    return 1.0 - cosine


def _opponent_histogram_probabilities(
    fields: tuple[torch.Tensor, ...],
    *,
    bin_count: int,
) -> torch.Tensor:
    device = fields[0].device
    flat = torch.cat(tuple(field.reshape(-1, 3) for field in fields), dim=0)
    sizes = torch.tensor(
        tuple(field.numel() // 3 for field in fields),
        dtype=torch.int64,
        device=device,
    )
    finite = _sanitize_unit_pixels(flat)
    red, green, blue = finite.unbind(-1)
    red_green = (0.5 * (red - green + 1.0)).clamp(0.0, 1.0)
    blue_green = (0.5 * (blue - green + 1.0)).clamp(0.0, 1.0)
    bins_sq = bin_count * bin_count
    indices = (
        _quantize_bins(red_green, bin_count) * bin_count
        + _quantize_bins(blue_green, bin_count)
    )
    doc_ids = torch.repeat_interleave(
        torch.arange(len(fields), dtype=torch.int64, device=device),
        sizes,
    )
    counts = torch.bincount(
        doc_ids * bins_sq + indices,
        minlength=len(fields) * bins_sq,
    ).reshape(len(fields), bins_sq).to(torch.float64)
    return counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)


def image_source_form_interpretation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional: SampledFieldSourceFormFunctional,
    rgb_presentation: PackedScalarLaneToRGBPresentation,
) -> TaskBasisInterpretation:
    """Measure spatial and colour fidelity against full source-authored images."""

    target_documents = packed_sampled_field_documents(target)
    reconstruction_documents = packed_sampled_field_documents(reconstruction)
    rgb_target = sampled_fields_after_scalar_lane_to_rgb(
        target,
        rgb_presentation,
    )
    rgb_reconstruction = sampled_fields_after_scalar_lane_to_rgb(
        reconstruction,
        rgb_presentation,
    )
    rgb_target_documents = packed_sampled_field_documents(rgb_target)
    rgb_reconstruction_documents = packed_sampled_field_documents(
        rgb_reconstruction
    )
    spatial_error = torch.stack(
        tuple(
            _spatial_correlation_error(target_field, reconstruction_field)
            for target_field, reconstruction_field in zip(
                target_documents,
                reconstruction_documents,
                strict=True,
            )
        )
    )
    gradient_error = torch.stack(
        tuple(
            _gradient_cosine_error(target_field, reconstruction_field)
            for target_field, reconstruction_field in zip(
                target_documents,
                reconstruction_documents,
                strict=True,
            )
        )
    )
    target_histograms = rgb_histogram_probabilities(rgb_target_documents)
    reconstruction_histograms = rgb_histogram_probabilities(
        rgb_reconstruction_documents
    )
    rgb_kl = _support_kl(
        target_histograms,
        reconstruction_histograms,
    ).mean(-1)
    rgb_w1 = (
        (target_histograms - reconstruction_histograms)
        .cumsum(-1)
        .abs()
        .sum(-1)
        .mean(-1)
        / RGB_HISTOGRAM_BIN_COUNT
    )
    target_chroma = _opponent_histogram_probabilities(
        rgb_target_documents,
        bin_count=RGB_HISTOGRAM_BIN_COUNT,
    )
    reconstruction_chroma = _opponent_histogram_probabilities(
        rgb_reconstruction_documents,
        bin_count=RGB_HISTOGRAM_BIN_COUNT,
    )
    chroma_kl = _support_kl(target_chroma, reconstruction_chroma)
    document_count = source_identities.shape[0]
    match document_count > 1:
        case True:
            mismatch_offset = max(document_count // 2, 1)
            mismatched_rgb_kl = _support_kl(
                target_histograms.roll(mismatch_offset, dims=0),
                reconstruction_histograms,
            ).mean(-1)
            conditioning = (mismatched_rgb_kl - rgb_kl) / torch.maximum(
                torch.maximum(mismatched_rgb_kl, rgb_kl),
                torch.full_like(rgb_kl, IMAGE_METRIC_EPSILON),
            )
        case False:
            conditioning = torch.full_like(rgb_kl, torch.nan)
    suffix = f"after_{functional.basis_name}"
    interpretation = packed_field_source_form_interpretation(
        source_identities,
        target,
        reconstruction,
        functional=functional,
        additional_compatibility=True,
        additional_document_metrics=(
            (f"spatial_correlation_error_{suffix}", spatial_error),
            (f"gradient_cosine_error_{suffix}", gradient_error),
            (f"color_histogram_w1_{suffix}", rgb_w1),
            (f"color_histogram_kl_{suffix}", rgb_kl),
            (f"chroma_histogram_kl_{suffix}", chroma_kl),
            (f"color_histogram_conditioning_{suffix}", conditioning),
        ),
    )
    return interpretation._replace(
        target=rgb_target,
        reconstruction=rgb_reconstruction,
    )


# --- text_terminal_evaluation ---

class TextTerminalOCRConfiguration(NamedTuple):
    """Explicit operands of the recovered deployed Tesseract invocation."""

    executable: str
    page_segmentation_mode: int
    timeout_seconds: float


class TextOCRRuntimeIdentity(NamedTuple):
    """Observed runtime identity; the historical config did not pin a binary."""

    requested_executable: str
    resolved_executable: str
    binary_sha256: str
    version: str
    version_return_code: int
    command: tuple[str, ...]


class TextOCRObservation(NamedTuple):
    text: str
    return_code: int | None
    timed_out: bool


class TextTerminalMetricsReceipt(NamedTuple):
    """Validated compact binding retained by the evidence closure."""

    runtime: TextOCRRuntimeIdentity
    source_identities: tuple[int, ...]
    timeout_seconds: float
    character_recovery: float
    character_error: float | None
    mismatched_character_recovery: float
    word_support: float
    mismatched_word_support: float


def text_terminal_ocr_configuration(
    presentation: object,
) -> TextTerminalOCRConfiguration:
    """Read the exact text-owned OCR product from member presentation config."""

    match presentation:
        case {
            "ocr": {
                "executable": executable,
                "page_segmentation_mode": page_segmentation_mode,
                "timeout_seconds": timeout_seconds,
                **ocr_remaining,
            },
            **presentation_remaining,
        } if not ocr_remaining:
            return TextTerminalOCRConfiguration(
                literal_string(executable, "text OCR executable"),
                literal_integer(
                    page_segmentation_mode,
                    "text OCR page segmentation mode",
                ),
                literal_real(timeout_seconds, "text OCR timeout seconds"),
            )
        case malformed:
            raise TypeError(
                f"unsupported TinyStories terminal OCR configuration {malformed!r}"
            )


def _normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _sequence_recovery(reference, prediction) -> float:
    match reference:
        case () | "":
            return 0.0
        case _:
            return SequenceMatcher(
                None,
                tuple(reference),
                tuple(prediction),
                autojunk=False,
            ).ratio()


def _character_edit_distance(reference: str, prediction: str) -> int:
    """Unit-cost Levenshtein distance with one linear-space dynamic row."""
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference
    previous = list(range(len(prediction) + 1))
    for row, character in enumerate(reference, 1):
        current = [row]
        for column, predicted in enumerate(prediction, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (character != predicted),
            ))
        previous = current
    return previous[-1]


def _word_support(reference: str, prediction: str) -> float:
    reference_words = set(re.findall(r"[a-z0-9]+", reference))
    prediction_words = set(re.findall(r"[a-z0-9]+", prediction))
    return len(reference_words & prediction_words) / max(
        len(reference_words),
        1,
    )


def _ocr_runtime_identity(
    configuration: TextTerminalOCRConfiguration,
) -> TextOCRRuntimeIdentity:
    executable = shutil.which(configuration.executable)
    match executable:
        case str() as resolved:
            pass
        case None:
            raise FileNotFoundError(
                "configured historical OCR executable is unavailable: "
                f"{configuration.executable!r}"
            )
    version_process = subprocess.run(
        (resolved, "--version"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=configuration.timeout_seconds,
        check=False,
    )
    version = version_process.stdout.decode(
        "utf-8",
        errors="replace",
    ).strip()
    return TextOCRRuntimeIdentity(
        requested_executable=configuration.executable,
        resolved_executable=resolved,
        binary_sha256=file_sha256(resolved),
        version=version,
        version_return_code=version_process.returncode,
        command=(
            configuration.executable,
            "stdin",
            "stdout",
            "--psm",
            str(configuration.page_segmentation_mode),
        ),
    )


def _ocr_terminal_image(
    image: Image.Image,
    configuration: TextTerminalOCRConfiguration,
    runtime: TextOCRRuntimeIdentity,
) -> TextOCRObservation:
    payload = BytesIO()
    image.save(payload, format="PNG")
    try:
        process = subprocess.run(
            (
                runtime.resolved_executable,
                "stdin",
                "stdout",
                "--psm",
                str(configuration.page_segmentation_mode),
            ),
            input=payload.getvalue(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=configuration.timeout_seconds,
            check=False,
        )
        return TextOCRObservation(
            _normalized_text(
                process.stdout.decode("utf-8", errors="replace")
            ),
            process.returncode,
            False,
        )
    except subprocess.TimeoutExpired as timeout:
        return TextOCRObservation(
            _normalized_text(
                (timeout.stdout or b"").decode("utf-8", errors="replace")
            ),
            None,
            True,
        )


def _distribution(
    documents: list[dict[str, object]],
    name: str,
) -> dict[str, object]:
    values = [float(document[name]) for document in documents]
    return {
        "values": values,
        "mean": statistics.fmean(values) if values else 0.0,
        "standard_deviation": (
            statistics.pstdev(values) if len(values) > 1 else 0.0
        ),
        "minimum": min(values) if values else 0.0,
        "maximum": max(values) if values else 0.0,
    }


def _paired_terminal_ocr_report(
    representatives: list[object],
    configuration: TextTerminalOCRConfiguration,
) -> dict[str, object]:
    from codec.experiment import ROOT

    runtime = _ocr_runtime_identity(configuration)
    parses = []
    for representative in representatives:
        match representative:
            case {
                "source_identity": int() as source_identity,
                "source_form_images": {
                    "target": str() as target_reference,
                    "reconstruction": str() as reconstruction_reference,
                    "difference": str(),
                    **image_remaining,
                },
                **representative_remaining,
            } if not image_remaining:
                pass
            case malformed:
                raise TypeError(
                    "TinyStories terminal OCR requires the shared paired image "
                    f"artifact: {malformed!r}"
                )
        with Image.open(ROOT / target_reference) as target_image:
            target = _ocr_terminal_image(target_image, configuration, runtime)
        with Image.open(
            ROOT / reconstruction_reference
        ) as reconstruction_image:
            reconstruction = _ocr_terminal_image(
                reconstruction_image,
                configuration,
                runtime,
            )
        parses.append((source_identity, target, reconstruction))

    document_count = len(parses)
    mismatch_offset = max(document_count // 2, 1)
    documents = []
    for position, (source_identity, target, reconstruction) in enumerate(parses):
        mismatched = parses[(position + mismatch_offset) % document_count][2]
        documents.append({
            "source_identity": source_identity,
            "target_text": target.text,
            "reconstruction_text": reconstruction.text,
            "character_edit_distance": _character_edit_distance(target.text, reconstruction.text),
            "target_character_count": len(target.text),
            "reconstruction_character_count": len(reconstruction.text),
            "target_return_code": target.return_code,
            "reconstruction_return_code": reconstruction.return_code,
            "target_timed_out": target.timed_out,
            "reconstruction_timed_out": reconstruction.timed_out,
            "character_recovery": _sequence_recovery(
                target.text,
                reconstruction.text,
            ),
            "mismatched_character_recovery": _sequence_recovery(
                target.text,
                mismatched.text,
            ),
            "word_support": _word_support(
                target.text,
                reconstruction.text,
            ),
            "mismatched_word_support": _word_support(
                target.text,
                mismatched.text,
            ),
        })
    distributions = {
        name: _distribution(documents, name)
        for name in _TEXT_OCR_DISTRIBUTION_NAMES
    }
    character_recovery = float(distributions["character_recovery"]["mean"])
    return {
        "case": "tinystories_paired_terminal_ocr_v1",
        "comparison": "target_ocr_to_reconstruction_ocr",
        "runtime": runtime._asdict(),
        "timeout_seconds": configuration.timeout_seconds,
        "character_recovery": character_recovery,
        "character_error": statistics.mean(
            document["character_edit_distance"] / max(
                document["target_character_count"],
                document["reconstruction_character_count"], 1,
            )
            for document in documents if document["target_character_count"] > 0
        ) if any(document["target_character_count"] > 0 for document in documents) else None,
        "mismatched_character_recovery": float(
            distributions["mismatched_character_recovery"]["mean"]
        ),
        "word_support": float(distributions["word_support"]["mean"]),
        "mismatched_word_support": float(
            distributions["mismatched_word_support"]["mean"]
        ),
        "distributions": distributions,
        "documents": documents,
    }


def consume_text_terminal_artifacts(
    arrival: SourceFormArtifactArrival,
    presentation: object,
    output_directory: str | Path,
) -> dict[str, object]:
    """Consume the one shared arrival, then OCR its retained terminal pages."""

    from codec.presentation import consume_source_form_artifacts

    receipt = consume_source_form_artifacts(arrival, output_directory)
    match receipt:
        case {
            "representatives": [_, *_remaining] as representatives,
            **_receipt_remaining,
        }:
            pass
        case malformed:
            raise ValueError(
                f"TinyStories terminal artifact relation is empty: {malformed!r}"
            )
    return {
        **receipt,
        "terminal_text_metrics": _paired_terminal_ocr_report(
            representatives,
            text_terminal_ocr_configuration(presentation),
        ),
    }


def _optional_return_code(value: object, scope: str) -> int | None:
    match value:
        case None:
            return None
        case _:
            return literal_integer(value, scope)


def text_terminal_metrics_receipt(
    value: object,
    expected_source_identities: tuple[int, ...],
) -> TextTerminalMetricsReceipt:
    """Validate the source-owned OCR relation retained in an artifact report."""

    match value:
        case {
            "case": "tinystories_paired_terminal_ocr_v1",
            "comparison": "target_ocr_to_reconstruction_ocr",
            "runtime": {
                "requested_executable": requested_executable,
                "resolved_executable": resolved_executable,
                "binary_sha256": binary_sha256,
                "version": version,
                "version_return_code": version_return_code,
                "command": list() as command,
                **runtime_remaining,
            },
            "timeout_seconds": timeout_seconds,
            "character_recovery": character_recovery,
            "character_error": character_error,
            "mismatched_character_recovery": mismatched_character_recovery,
            "word_support": word_support,
            "mismatched_word_support": mismatched_word_support,
            "distributions": dict() as distributions,
            "documents": list() as documents,
            **remaining,
        } if not runtime_remaining and not remaining:
            pass
        case malformed:
            raise TypeError(
                f"unsupported TinyStories terminal metric receipt {malformed!r}"
            )
    runtime = TextOCRRuntimeIdentity(
        literal_string(requested_executable, "OCR requested executable"),
        literal_string(resolved_executable, "OCR resolved executable"),
        literal_string(binary_sha256, "OCR executable sha256"),
        literal_string(version, "OCR executable version"),
        literal_integer(version_return_code, "OCR version return code"),
        tuple(literal_string(item, "OCR command operand") for item in command),
    )
    if not valid_sha256_identity(runtime.binary_sha256):
        raise ValueError("OCR executable identity is not a lowercase SHA-256")
    if set(distributions) != set(_TEXT_OCR_DISTRIBUTION_NAMES):
        raise ValueError(
            "TinyStories OCR distributions are not the declared metric relation"
        )
    for name in _TEXT_OCR_DISTRIBUTION_NAMES:
        match distributions[name]:
            case {
                "values": list() as values,
                "mean": mean,
                "standard_deviation": standard_deviation,
                "minimum": minimum,
                "maximum": maximum,
                **distribution_remaining,
            } if not distribution_remaining:
                pass
            case malformed:
                raise TypeError(
                    f"TinyStories OCR distribution {name!r} is malformed: "
                    f"{malformed!r}"
                )
        for item in values:
            literal_real(item, f"OCR {name} value")
        for item in (mean, standard_deviation, minimum, maximum):
            literal_real(item, f"OCR {name} summary")
        if len(values) != len(documents):
            raise ValueError(
                f"TinyStories OCR distribution {name!r} has a different extent"
            )
    source_identities = []
    for document in documents:
        match document:
            case {
                "source_identity": source_identity,
                "target_text": target_text,
                "reconstruction_text": reconstruction_text,
                "character_edit_distance": _,
                "target_character_count": target_character_count,
                "reconstruction_character_count": reconstruction_character_count,
                "target_return_code": target_return_code,
                "reconstruction_return_code": reconstruction_return_code,
                "target_timed_out": target_timed_out,
                "reconstruction_timed_out": reconstruction_timed_out,
                "character_recovery": document_character_recovery,
                "mismatched_character_recovery": document_mismatch_recovery,
                "word_support": document_word_support,
                "mismatched_word_support": document_mismatch_word_support,
                **document_remaining,
            } if not document_remaining:
                pass
            case malformed:
                raise TypeError(
                    f"TinyStories OCR document metric is malformed: {malformed!r}"
                )
        target = literal_string(target_text, "OCR target text")
        reconstruction = literal_string(
            reconstruction_text,
            "OCR reconstruction text",
        )
        if (
            literal_integer(target_character_count, "OCR target character count")
            != len(target)
            or literal_integer(
                reconstruction_character_count,
                "OCR reconstruction character count",
            )
            != len(reconstruction)
        ):
            raise ValueError("OCR text and character counts differ")
        _optional_return_code(target_return_code, "OCR target return code")
        _optional_return_code(
            reconstruction_return_code,
            "OCR reconstruction return code",
        )
        literal_boolean(target_timed_out, "OCR target timeout")
        literal_boolean(reconstruction_timed_out, "OCR reconstruction timeout")
        for metric in (
            document_character_recovery,
            document_mismatch_recovery,
            document_word_support,
            document_mismatch_word_support,
        ):
            literal_real(metric, "OCR document metric")
        source_identities.append(
            literal_integer(source_identity, "OCR source identity")
        )
    if tuple(source_identities) != expected_source_identities:
        raise ValueError(
            "TinyStories OCR documents differ from artifact representatives"
        )
    retained_timeout_seconds = literal_real(
        timeout_seconds,
        "OCR timeout seconds",
    )
    metrics = tuple(
        None if metric is None else literal_real(metric, "OCR aggregate metric")
        for metric in (
            character_recovery,
            character_error,
            mismatched_character_recovery,
            word_support,
            mismatched_word_support,
        )
    )
    return TextTerminalMetricsReceipt(
        runtime,
        tuple(source_identities),
        retained_timeout_seconds,
        *metrics,
    )


# --- task_basis_autoembedding ---

PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES = (
    "encoder.coarsest_basis_row_embedding",
    "encoder.refined_basis_row_embedding",
    "decoder.coarsest_basis_row_unembedding",
    "decoder.refined_basis_row_unembedding",
)
PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND = "torch_bf16"


class ProductionAutoembeddingBinding(NamedTuple):
    state_prefixes: tuple[str, ...]
    modules: torch.nn.ModuleList


def production_autoembedding_binding(
    model: torch.nn.Module,
    *,
    trainable: bool,
) -> ProductionAutoembeddingBinding:
    """Bind the four Torch-BF16 production affines by stable state prefix."""

    configured_backends = (
        model.config.basis_row_embedding.backend,
        model.config.basis_row_unembedding.backend,
    )
    required_backends = (
        PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND,
        PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND,
    )
    if configured_backends != required_backends:
        raise ValueError(
            "standalone autoembedding requires torch_bf16 coefficient "
            "embedding and unembedding because its compact execution is an "
            "affine composition; input-quantizing projection backends are "
            f"not affine: got {configured_backends!r}"
        )

    modules = torch.nn.ModuleList(
        (
            model.encoder.coarsest_basis_row_embedding,
            model.encoder.refined_basis_row_embedding,
            model.decoder.coarsest_basis_row_unembedding,
            model.decoder.refined_basis_row_unembedding,
        )
    )
    model.requires_grad_(False)
    modules.requires_grad_(trainable)
    return ProductionAutoembeddingBinding(
        PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES,
        modules,
    )


def production_autoembedding_state(
    binding: ProductionAutoembeddingBinding,
) -> dict[str, torch.Tensor]:
    """Retain only the four production affine-module states."""

    return {
        f"{prefix}.{name}": value.detach().cpu().clone()
        for prefix, module in zip(*binding, strict=True)
        for name, value in module.state_dict().items()
    }


def load_production_autoembedding_state_(
    binding: ProductionAutoembeddingBinding,
    state: Mapping[str, object],
) -> None:
    """Strictly load the four module-local states without touching a trunk."""

    retained_names = []
    module_states = []
    for prefix, module in zip(*binding, strict=True):
        prefix_with_separator = f"{prefix}."
        module_state = {
            name.removeprefix(prefix_with_separator): value
            for name, value in state.items()
            if name.startswith(prefix_with_separator)
        }
        module_states.append((module, module_state))
        retained_names.extend(
            f"{prefix}.{name}" for name in module.state_dict()
        )
    match frozenset(state) == frozenset(retained_names):
        case True:
            pass
        case False:
            raise ValueError(
                "production autoembedding checkpoint does not contain exactly "
                f"the four affine-module states: {tuple(state)!r} != "
                f"{tuple(retained_names)!r}"
            )
    for module, module_state in module_states:
        module.load_state_dict(module_state, strict=True)


__all__ = [
    "IMAGE_HISTOGRAM_CHUNK_PIXELS",
    "IMAGE_METRIC_EPSILON",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND",
    "PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES",
    "ProductionAutoembeddingBinding",
    "RGB_HISTOGRAM_BIN_COUNT",
    "SampledFieldSourceFormFunctional",
    "TaskBasisInterpretation",
    "TextOCRRuntimeIdentity",
    "TextTerminalMetricsReceipt",
    "TextTerminalOCRConfiguration",
    "consume_text_terminal_artifacts",
    "image_source_form_interpretation",
    "load_production_autoembedding_state_",
    "packed_field_source_form_interpretation",
    "packed_sampled_field_documents",
    "production_autoembedding_binding",
    "production_autoembedding_state",
    "representative_document_indices",
    "rgb_histogram_probabilities",
    "sampled_fields_after_scalar_lane_to_rgb",
    "selected_representative_packed_field_pairs",
    "text_terminal_metrics_receipt",
    "text_terminal_ocr_configuration",
]
