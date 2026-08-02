"""Terminal OCR measurements for rendered coefficient documents."""

from difflib import SequenceMatcher
from io import BytesIO
import re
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
    "sequence_recovery",
    "terminal_image",
    "word_support",
]
