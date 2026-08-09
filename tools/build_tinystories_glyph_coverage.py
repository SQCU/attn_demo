#!/usr/bin/env python3
"""Build exact sparse Pillow/FreeType BASIC glyph coverage tensor slabs."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import ImageFont, __version__ as pillow_version, features

CODEPOINT_START = 32
CODEPOINT_COUNT = 95
PHASE_COUNT = 64
STORY_SEPARATOR = b"<|endoftext|>"
TINYSTORIES_GLYPH_COVERAGE_FORMAT = (
    "attn_demo_tinystories_sparse_glyph_coverage_v1"
)


def _sanitize(text: str) -> str:
    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )
    printable = "".join(
        character if 32 <= ord(character) < 127 else " "
        for character in text
    )
    return re.sub(r"\s+", " ", printable).strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _write_array(destination: Path, name: str, value: np.ndarray) -> dict:
    value = np.ascontiguousarray(value)
    path = destination / f"{name}.{value.dtype.name}"
    value.tofile(path)
    return {
        "file": path.name,
        "dtype": value.dtype.name,
        "shape": list(value.shape),
        "byte_size": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _describe_raw(path: Path, dtype: np.dtype, shape: tuple[int, ...]) -> dict:
    return {
        "file": path.name,
        "dtype": dtype.name,
        "shape": list(shape),
        "byte_size": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _q6(value: float) -> int:
    scaled = value * PHASE_COUNT
    rounded = round(scaled)
    if abs(scaled - rounded) > 1e-7:
        raise RuntimeError("Pillow advance is not represented in 26.6 units")
    return int(rounded)


def _reconstructed_bbox(
    text: str,
    glyph_layout_boxes: np.ndarray,
    glyph_advances: np.ndarray,
    pair_advances: np.ndarray,
) -> tuple[int, int, int, int]:
    x_q6 = 0
    left = top = 1 << 30
    right = bottom = -(1 << 30)
    codes = [ord(character) - CODEPOINT_START for character in text]
    for position, code in enumerate(codes):
        x = (x_q6 + PHASE_COUNT // 2) // PHASE_COUNT
        box_left, box_top, box_right, box_bottom = glyph_layout_boxes[code]
        left = min(left, x + int(box_left))
        top = min(top, int(box_top))
        right = max(right, x + int(box_right))
        bottom = max(bottom, int(box_bottom))
        if position + 1 < len(codes):
            x_q6 += int(pair_advances[code, codes[position + 1]])
        else:
            x_q6 += int(glyph_advances[code])
    return (left, top, right, bottom)


def _validation_candidates(paths: tuple[Path, ...], limit: int) -> tuple[str, ...]:
    candidates = []
    for path in paths:
        with path.open("rb", buffering=0) as stream:
            pending = bytearray()
            while len(candidates) < limit and (block := stream.read(1 << 20)):
                pending.extend(block)
                while len(candidates) < limit:
                    boundary = pending.find(STORY_SEPARATOR)
                    if boundary < 0:
                        break
                    text = _sanitize(
                        pending[:boundary].decode("utf-8", errors="replace")
                    )
                    del pending[: boundary + len(STORY_SEPARATOR)]
                    words = text.split()
                    current = ""
                    for word in words:
                        current = word if not current else f"{current} {word}"
                        if len(current) >= 16:
                            candidates.append(current)
                            current = ""
                            if len(candidates) >= limit:
                                break
    return tuple(candidates)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--font", action="append", type=Path, required=True)
    parser.add_argument("--font-size", action="append", type=int, required=True)
    parser.add_argument("--validation-corpus", action="append", type=Path, default=[])
    parser.add_argument("--validation-count", type=int, default=4096)
    parser.add_argument("--destination", type=Path, required=True)
    arguments = parser.parse_args()
    fonts = tuple(path.expanduser().resolve() for path in arguments.font)
    sizes = tuple(arguments.font_size)
    destination = arguments.destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)

    layout_engine = ImageFont.Layout.BASIC
    styles = len(fonts) * len(sizes)
    glyph_advances = np.empty((styles, CODEPOINT_COUNT), dtype=np.int32)
    pair_advances = np.empty(
        (styles, CODEPOINT_COUNT, CODEPOINT_COUNT), dtype=np.int32
    )
    glyph_layout_boxes = np.empty(
        (styles, CODEPOINT_COUNT, 4), dtype=np.int16
    )
    glyph_boxes = np.empty(
        (styles, CODEPOINT_COUNT, PHASE_COUNT, 6), dtype=np.int16
    )
    coverage_offsets = [0]
    coverage_count = 0
    coverage_y_path = destination / "coverage_y.int16"
    coverage_x_path = destination / "coverage_x.int16"
    coverage_alpha_path = destination / "coverage_alpha.uint8"
    validation = _validation_candidates(
        tuple(path.expanduser().resolve() for path in arguments.validation_corpus),
        arguments.validation_count,
    )

    with (
        coverage_y_path.open("xb") as coverage_y_stream,
        coverage_x_path.open("xb") as coverage_x_stream,
        coverage_alpha_path.open("xb") as coverage_alpha_stream,
    ):
        for face, font_path in enumerate(fonts):
            for size_index, size in enumerate(sizes):
                style = face * len(sizes) + size_index
                font = ImageFont.truetype(
                    str(font_path), size, layout_engine=layout_engine
                )
                characters = tuple(
                    chr(CODEPOINT_START + index)
                    for index in range(CODEPOINT_COUNT)
                )
                for code, character in enumerate(characters):
                    glyph_advances[style, code] = _q6(font.getlength(character))
                    glyph_layout_boxes[style, code] = font.getbbox(character)
                    for next_code, next_character in enumerate(characters):
                        pair_advances[style, code, next_code] = _q6(
                            font.getlength(character + next_character)
                            - font.getlength(next_character)
                        )
                    for phase in range(PHASE_COUNT):
                        mask, (offset_x, offset_y) = font.getmask2(
                            character,
                            mode="L",
                            start=(phase / PHASE_COUNT, 0.0),
                        )
                        width, height = mask.size
                        values = np.asarray(mask, dtype=np.uint8).reshape(
                            height, width
                        )
                        ys, xs = np.nonzero(values)
                        if ys.shape[0]:
                            ink_box = (
                                xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                            )
                        else:
                            ink_box = (0, 0, 0, 0)
                        glyph_boxes[style, code, phase] = (
                            offset_x,
                            offset_y,
                            *ink_box,
                        )
                        ys.astype(np.int16, copy=False).tofile(coverage_y_stream)
                        xs.astype(np.int16, copy=False).tofile(coverage_x_stream)
                        values[ys, xs].tofile(coverage_alpha_stream)
                        coverage_count += ys.shape[0]
                        coverage_offsets.append(coverage_count)
                for candidate in validation:
                    expected = tuple(
                        int(value) for value in font.getbbox(candidate)
                    )
                    actual = _reconstructed_bbox(
                        candidate,
                        glyph_layout_boxes[style],
                        glyph_advances[style],
                        pair_advances[style],
                    )
                    if actual != expected:
                        raise RuntimeError(
                            "pair-shaping reconstruction disagrees with Pillow "
                            f"for {font_path}:{size} {candidate!r}: "
                            f"{actual} != {expected}"
                        )

    arrays = {
        "font_sizes": _write_array(
            destination, "font_sizes", np.asarray(sizes, dtype=np.int32)
        ),
        "glyph_advances_q6": _write_array(
            destination, "glyph_advances_q6", glyph_advances
        ),
        "pair_advances_q6": _write_array(
            destination, "pair_advances_q6", pair_advances
        ),
        "glyph_layout_boxes": _write_array(
            destination, "glyph_layout_boxes", glyph_layout_boxes
        ),
        "glyph_phase_boxes": _write_array(
            destination, "glyph_phase_boxes", glyph_boxes
        ),
        "glyph_phase_coverage_offsets": _write_array(
            destination,
            "glyph_phase_coverage_offsets",
            np.asarray(coverage_offsets, dtype=np.int64),
        ),
        "coverage_y": _describe_raw(
            coverage_y_path, np.dtype(np.int16), (coverage_count,)
        ),
        "coverage_x": _describe_raw(
            coverage_x_path, np.dtype(np.int16), (coverage_count,)
        ),
        "coverage_alpha": _describe_raw(
            coverage_alpha_path, np.dtype(np.uint8), (coverage_count,)
        ),
    }
    identity = hashlib.sha256()
    identity.update(TINYSTORIES_GLYPH_COVERAGE_FORMAT.encode())
    identity.update(pillow_version.encode())
    identity.update(str(features.version_module("freetype2")).encode())
    for path in fonts:
        identity.update(bytes.fromhex(_sha256(path)))
    for name in sorted(arrays):
        identity.update(bytes.fromhex(arrays[name]["sha256"]))
    manifest = {
        "format": TINYSTORIES_GLYPH_COVERAGE_FORMAT,
        "artifact_identity": identity.hexdigest(),
        "pillow_version": pillow_version,
        "freetype_version": features.version_module("freetype2"),
        "layout_engine": "Pillow.ImageFont.Layout.BASIC",
        "raqm_available_at_build": bool(features.check("raqm")),
        "fonts": [
            {"source_name": path.name, "source_sha256": _sha256(path)}
            for path in fonts
        ],
        "font_sizes_px": list(sizes),
        "face_count": len(fonts),
        "size_count": len(sizes),
        "codepoint_start": CODEPOINT_START,
        "codepoint_count": CODEPOINT_COUNT,
        "phase_count": PHASE_COUNT,
        "validation_candidate_count": len(validation),
        "arrays": arrays,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
