"""Text-selected OCR over already-published terminal interpretation pages.

This terminal application makes no claim that text is ontologically raster.
Text scene analysis remains coefficient-native; the module begins only after
the source integration has materialized the complete authored target and the
selected model rows have synthesized the reconstruction page.  It adds no
renderer, coefficient path, model path, or artifact publisher.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import TYPE_CHECKING, NamedTuple

from PIL import Image

from codec.literal_numeric import (
    literal_boolean,
    literal_integer,
    literal_real,
    literal_string,
)
from codec.repository_paths import ROOT
from src.artifact_publication import file_sha256

if TYPE_CHECKING:
    from codec.document_presentation import SourceFormArtifactArrival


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
        for name in (
            "character_recovery",
            "mismatched_character_recovery",
            "word_support",
            "mismatched_word_support",
        )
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

    from codec.document_presentation import consume_source_form_artifacts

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
    if not re.fullmatch(r"[0-9a-f]{64}", runtime.binary_sha256):
        raise ValueError("OCR executable identity is not a lowercase SHA-256")
    expected_distribution_names = (
        "character_recovery",
        "mismatched_character_recovery",
        "word_support",
        "mismatched_word_support",
    )
    if tuple(distributions) != expected_distribution_names:
        raise ValueError(
            "TinyStories OCR distributions are not the declared metric relation"
        )
    for name in expected_distribution_names:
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
        tuple(literal_real(item, f"OCR {name} value") for item in values)
        tuple(
            literal_real(item, f"OCR {name} summary")
            for item in (mean, standard_deviation, minimum, maximum)
        )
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
                "character_edit_distance": character_edit_distance,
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
        tuple(
            literal_real(metric, "OCR document metric")
            for metric in (
                document_character_recovery,
                document_mismatch_recovery,
                document_word_support,
                document_mismatch_word_support,
            )
        )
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


__all__ = [
    "TextOCRRuntimeIdentity",
    "TextTerminalOCRConfiguration",
    "TextTerminalMetricsReceipt",
    "consume_text_terminal_artifacts",
    "text_terminal_ocr_configuration",
    "text_terminal_metrics_receipt",
]
