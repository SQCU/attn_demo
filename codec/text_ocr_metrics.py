"""Terminal OCR measurements for rendered coefficient documents."""

from difflib import SequenceMatcher
from io import BytesIO
import re
import statistics
import subprocess

import numpy as np
from PIL import Image


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def sequence_recovery(reference, prediction) -> float:
    if not reference:
        return 0.0
    return SequenceMatcher(
        None,
        tuple(reference),
        tuple(prediction),
        autojunk=False,
    ).ratio()


def word_support(reference: str, prediction: str) -> float:
    reference_words = set(re.findall(r"[a-z0-9]+", reference))
    prediction_words = set(re.findall(r"[a-z0-9]+", prediction))
    return len(reference_words & prediction_words) / max(
        len(reference_words),
        1,
    )


def paired_parse_distribution(
    references: list[str],
    predictions: list[str],
) -> dict[str, object]:
    """Retain paired OCR agreement and its mismatched-image control."""

    if len(references) != len(predictions):
        raise ValueError("OCR reference and prediction counts must agree")
    count = len(references)
    mismatch_offset = max(count // 2, 1)
    documents = []
    for index, (reference, prediction) in enumerate(
        zip(references, predictions, strict=True)
    ):
        mismatch = predictions[(index + mismatch_offset) % count]
        documents.append({
            "target_text": reference,
            "reconstruction_text": prediction,
            "target_character_count": len(reference),
            "reconstruction_character_count": len(prediction),
            "character_recovery": sequence_recovery(reference, prediction),
            "mismatched_character_recovery": sequence_recovery(
                reference,
                mismatch,
            ),
            "word_support": word_support(reference, prediction),
            "mismatched_word_support": word_support(reference, mismatch),
        })

    def distribution(name: str) -> dict[str, object]:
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

    distributions = {
        "character_recovery": distribution("character_recovery"),
        "mismatched_character_recovery": distribution(
            "mismatched_character_recovery"
        ),
        "word_support": distribution("word_support"),
        "mismatched_word_support": distribution("mismatched_word_support"),
    }
    character_recovery = float(distributions["character_recovery"]["mean"])
    return {
        "character_recovery": character_recovery,
        "character_error": 1.0 - character_recovery,
        "mismatched_character_recovery": float(
            distributions["mismatched_character_recovery"]["mean"]
        ),
        "word_support": float(distributions["word_support"]["mean"]),
        "mismatched_word_support": float(
            distributions["mismatched_word_support"]["mean"]
        ),
        "distributions": distributions,
        "target_character_counts": [len(value) for value in references],
        "reconstruction_character_counts": [
            len(value) for value in predictions
        ],
        "documents": documents,
    }


def paired_image_ocr_distribution(
    targets,
    reconstructions,
    *,
    executable: str,
    page_segmentation_mode: int,
    timeout_seconds: float,
) -> dict[str, object]:
    """OCR the exact target/reconstruction arrays and compare their parses."""

    target_texts = []
    reconstruction_texts = []
    for target, reconstruction in zip(targets, reconstructions, strict=True):
        target_texts.append(
            ocr(
                terminal_image(target),
                executable=executable,
                page_segmentation_mode=page_segmentation_mode,
                timeout_seconds=timeout_seconds,
            )
        )
        reconstruction_texts.append(
            ocr(
                terminal_image(reconstruction),
                executable=executable,
                page_segmentation_mode=page_segmentation_mode,
                timeout_seconds=timeout_seconds,
            )
        )
    return paired_parse_distribution(target_texts, reconstruction_texts)


def paired_evidence_ocr_distribution(
    evidence_paths,
    *,
    panel_side: int,
    executable: str,
    page_segmentation_mode: int,
    timeout_seconds: float,
) -> dict[str, object]:
    """OCR the input/reconstruction panels of arrived evidence artifacts."""

    target_texts = []
    reconstruction_texts = []
    header_height = 30
    for path in evidence_paths:
        with Image.open(path) as strip:
            image = strip.convert("RGB")
            target = image.crop(
                (0, header_height, panel_side, header_height + panel_side)
            )
            reconstruction = image.crop(
                (
                    panel_side,
                    header_height,
                    2 * panel_side,
                    header_height + panel_side,
                )
            )
            target_texts.append(
                ocr(
                    target,
                    executable=executable,
                    page_segmentation_mode=page_segmentation_mode,
                    timeout_seconds=timeout_seconds,
                )
            )
            reconstruction_texts.append(
                ocr(
                    reconstruction,
                    executable=executable,
                    page_segmentation_mode=page_segmentation_mode,
                    timeout_seconds=timeout_seconds,
                )
            )
    return paired_parse_distribution(target_texts, reconstruction_texts)


def terminal_image(array: np.ndarray) -> Image.Image:
    pixels = np.round(
        np.clip(np.moveaxis(array, 0, -1), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    return Image.fromarray(pixels)


def ocr(
    image: Image.Image,
    *,
    executable: str,
    page_segmentation_mode: int,
    timeout_seconds: float,
) -> str:
    payload = BytesIO()
    image.save(payload, format="PNG")
    try:
        process = subprocess.run(
            (
                executable,
                "stdin",
                "stdout",
                "--psm",
                str(page_segmentation_mode),
            ),
            input=payload.getvalue(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
        )
        stdout = process.stdout
    except subprocess.TimeoutExpired as timeout:
        stdout = timeout.stdout or b""
    return normalized_text(stdout.decode("utf-8", errors="replace"))


__all__ = [
    "normalized_text",
    "ocr",
    "paired_image_ocr_distribution",
    "paired_evidence_ocr_distribution",
    "paired_parse_distribution",
    "sequence_recovery",
    "terminal_image",
    "word_support",
]
