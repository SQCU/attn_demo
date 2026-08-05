#!/usr/bin/env python3
"""Codec-only HCI-128 mouse trajectory falsifier.

The experiment learns a rank-linked Haar RVQ over serialized mouse increments,
decodes held-out chunks, and develops them sequentially in pointing-device
state space.  It has no image, engine, policy-service, or viewer dependency.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time
from typing import Any, Iterable

import numpy as np

from .haar import (
    haar_band_slices,
    inverse_orthonormal_haar,
    orthonormal_haar,
)


REPORT_SCHEMA = "iji.hci128-mouse-haar-rvq-falsifier/v2"
TOKEN_SCHEMA = "iji.hci128-mouse-token-corpus/v2"


class MouseCodecError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class MouseStream:
    session: str
    agent: int
    skill: int
    input_dx: np.ndarray
    input_dy: np.ndarray
    dyaw_degrees: np.ndarray
    dpitch_degrees: np.ndarray

    @property
    def ticks(self) -> int:
        return int(self.input_dx.shape[0])


@dataclass(frozen=True, slots=True)
class ChunkCorpus:
    values: np.ndarray
    stream: np.ndarray
    ordinal: np.ndarray
    source_state: np.ndarray


@dataclass(frozen=True, slots=True)
class Target:
    name: str
    topology: str
    fields: tuple[str, ...]
    components: tuple[str, ...]
    state_components: tuple[str, ...]
    units: tuple[str, ...]
    identities: tuple[float, ...]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Target":
        value = config["target"]
        components = tuple(value["components"])
        if not components:
            raise MouseCodecError("mouse codec target has no components")
        return cls(
            name=str(value["name"]),
            topology=str(value["topology"]),
            fields=tuple(str(component["field"]) for component in components),
            components=tuple(str(component["name"]) for component in components),
            state_components=tuple(
                str(component["state_name"]) for component in components
            ),
            units=tuple(str(component["unit"]) for component in components),
            identities=tuple(float(component["identity"]) for component in components),
        )

    def values(self, stream: MouseStream) -> np.ndarray:
        try:
            values = [np.asarray(getattr(stream, field)) for field in self.fields]
        except AttributeError as error:
            raise MouseCodecError(f"unknown target field {error.name!r}") from error
        if len({len(value) for value in values}) != 1:
            raise MouseCodecError("target component streams have different lengths")
        return np.column_stack(values).astype(np.float64, copy=False)

    def source_state_columns(self) -> tuple[str, ...]:
        return tuple(
            [
                f"position_{component}_{unit}"
                for component, unit in zip(
                    self.state_components, self.units, strict=True
                )
            ]
            + [
                f"velocity_{component}_{unit}_per_second"
                for component, unit in zip(
                    self.state_components, self.units, strict=True
                )
            ]
            + [
                f"acceleration_{component}_{unit}_per_second2"
                for component, unit in zip(
                    self.state_components, self.units, strict=True
                )
            ]
        )


@dataclass(frozen=True, slots=True)
class EmpiricalRankLink:
    values: tuple[np.ndarray, ...]
    probabilities: tuple[np.ndarray, ...]
    identity_probabilities: tuple[float, ...]

    @classmethod
    def fit(
        cls,
        values: np.ndarray,
        tail_probability: float,
        identities: tuple[float, ...],
    ) -> "EmpiricalRankLink":
        coordinates: list[np.ndarray] = []
        probabilities: list[np.ndarray] = []
        identity_probabilities: list[float] = []
        for coordinate in range(values.shape[-1]):
            unique, counts = np.unique(values[..., coordinate], return_counts=True)
            cumulative = np.cumsum(counts, dtype=np.float64)
            midrank = (cumulative - 0.5 * counts) / cumulative[-1]
            coordinates.append(unique.astype(np.float64, copy=False))
            clipped = np.clip(midrank, tail_probability, 1.0 - tail_probability)
            probabilities.append(clipped)
            identity_probabilities.append(
                float(np.interp(identities[coordinate], unique, clipped))
            )
        return cls(
            tuple(coordinates),
            tuple(probabilities),
            tuple(identity_probabilities),
        )

    def encode(self, values: np.ndarray) -> np.ndarray:
        result = np.empty_like(values, dtype=np.float64)
        for coordinate, (knots, probabilities, identity) in enumerate(
            zip(
                self.values,
                self.probabilities,
                self.identity_probabilities,
                strict=True,
            )
        ):
            probability = np.interp(
                values[..., coordinate],
                knots,
                probabilities,
                left=probabilities[0],
                right=probabilities[-1],
            )
            centered = np.where(
                probability >= identity,
                (probability - identity) / (1.0 - identity),
                (probability - identity) / identity,
            )
            result[..., coordinate] = np.arctanh(centered)
        return result

    def decode(self, latent: np.ndarray) -> np.ndarray:
        result = np.empty_like(latent, dtype=np.float64)
        centered = np.tanh(latent)
        for coordinate, (knots, probabilities, identity) in enumerate(
            zip(
                self.values,
                self.probabilities,
                self.identity_probabilities,
                strict=True,
            )
        ):
            probability = np.where(
                centered[..., coordinate] >= 0.0,
                identity + centered[..., coordinate] * (1.0 - identity),
                identity + centered[..., coordinate] * identity,
            )
            result[..., coordinate] = np.interp(
                probability, probabilities, knots
            )
        return result


def _decompress(path: Path) -> bytes:
    payload = path.read_bytes()
    if not (path.suffix == ".zst" or payload.startswith(b"\x28\xb5\x2f\xfd")):
        return payload
    try:
        from compression import zstd

        return zstd.decompress(payload)
    except ImportError:
        try:
            import zstandard
        except ImportError as error:
            raise MouseCodecError(
                "reading .zst requires Python 3.14 compression.zstd or zstandard"
            ) from error
        return zstandard.ZstdDecompressor().decompress(payload)


def _decode_zigzag_stream(payload: memoryview, maximum: int) -> np.ndarray:
    result = np.empty(maximum, dtype=np.int32)
    position = 0
    count = 0
    while position < len(payload):
        value = 0
        shift = 0
        while True:
            if position >= len(payload) or shift > 63:
                raise MouseCodecError("TARD varint stream is truncated or overlong")
            byte = payload[position]
            position += 1
            value |= (byte & 0x7F) << shift
            if byte & 0x80 == 0:
                break
            shift += 7
        if count >= maximum:
            raise MouseCodecError("TARD stream exceeds its header tick count")
        result[count] = (value >> 1) ^ -(value & 1)
        count += 1
    return result[:count].copy()


def read_tard_mouse_streams(path: Path) -> tuple[MouseStream, ...]:
    data = memoryview(_decompress(path))
    if len(data) < 43 or data[:4] != b"TARD":
        raise MouseCodecError(f"{path} is not a complete TARD object")
    version = struct.unpack_from("<H", data, 4)[0]
    if version != 1:
        raise MouseCodecError(f"unsupported TARD version {version}")
    tick_count = struct.unpack_from("<I", data, 38)[0]
    player_count = data[42]
    position = 43
    players: list[tuple[int, int]] = []
    for _ in range(player_count):
        agent, _team, skill = struct.unpack_from("<HBH", data, position)
        position += struct.calcsize("<HBH")
        players.append((agent, skill))
    weapon_count = data[position]
    position += 1 + weapon_count * 32
    streams: list[MouseStream] = []
    for agent, skill in players:
        encoded: list[memoryview] = []
        for _ in range(11):
            length = struct.unpack_from("<I", data, position)[0]
            position += 4
            end = position + length
            if end > len(data):
                raise MouseCodecError("TARD player stream exceeds its object")
            encoded.append(data[position:end])
            position = end
        position += 12
        mouse_x, mouse_y, yaw, pitch = (
            _decode_zigzag_stream(encoded[index], tick_count)
            for index in range(4)
        )
        if len({len(mouse_x), len(mouse_y), len(yaw), len(pitch)}) != 1:
            raise MouseCodecError("TARD mouse/view streams have different tick counts")
        streams.append(
            MouseStream(
                session=path.stem.removesuffix(".tard"),
                agent=agent,
                skill=skill,
                input_dx=mouse_x,
                input_dy=mouse_y,
                dyaw_degrees=yaw.astype(np.float64) / 100.0,
                dpitch_degrees=pitch.astype(np.float64) / 100.0,
            )
        )
    if len(data) - position != 8:
        raise MouseCodecError("TARD object has an unexpected footer extent")
    return tuple(streams)


def _source_states(increments: np.ndarray, starts: np.ndarray, rate: float) -> np.ndarray:
    dimensions = increments.shape[1]
    cumulative = np.vstack((np.zeros((1, dimensions)), np.cumsum(increments, axis=0)))
    state = np.zeros((len(starts), dimensions * 3), dtype=np.float64)
    state[:, :dimensions] = cumulative[starts]
    previous = np.maximum(starts - 1, 0)
    state[:, dimensions : dimensions * 2] = increments[previous] * rate
    previous_previous = np.maximum(starts - 2, 0)
    state[:, dimensions * 2 :] = (
        increments[previous] - increments[previous_previous]
    ) * rate**2
    state[starts == 0, dimensions:] = 0.0
    return state


def chunk_streams(
    streams: Iterable[MouseStream], config: dict[str, Any]
) -> tuple[ChunkCorpus, ChunkCorpus, tuple[MouseStream, ...]]:
    streams = tuple(streams)
    target = Target.from_config(config)
    chunk_ticks = int(config["chunk_ticks"])
    fraction = float(config["train_fraction"])
    rate = float(config["sample_rate_hz"])
    partitions: list[list[np.ndarray]] = [[], []]
    stream_ids: list[list[np.ndarray]] = [[], []]
    ordinals: list[list[np.ndarray]] = [[], []]
    states: list[list[np.ndarray]] = [[], []]
    for stream_id, stream in enumerate(streams):
        increments = target.values(stream)
        count = stream.ticks // chunk_ticks
        train_count = min(count - 1, max(1, int(math.floor(count * fraction))))
        starts = np.arange(count, dtype=np.int64) * chunk_ticks
        chunks = increments[: count * chunk_ticks].reshape(
            count, chunk_ticks, len(target.components)
        )
        source = _source_states(increments, starts, rate)
        for partition, selection in enumerate(
            (slice(0, train_count), slice(train_count, count))
        ):
            selected_count = len(chunks[selection])
            if selected_count:
                partitions[partition].append(chunks[selection])
                stream_ids[partition].append(
                    np.full(selected_count, stream_id, dtype=np.int32)
                )
                ordinals[partition].append(
                    np.arange(count, dtype=np.int32)[selection]
                )
                states[partition].append(source[selection])

    def corpus(partition: int) -> ChunkCorpus:
        return ChunkCorpus(
            values=np.concatenate(partitions[partition]),
            stream=np.concatenate(stream_ids[partition]),
            ordinal=np.concatenate(ordinals[partition]),
            source_state=np.concatenate(states[partition]),
        )

    return corpus(0), corpus(1), streams


def sensitivity_report(
    stream: MouseStream, config: dict[str, Any], quantiles: list[float]
) -> dict[str, Any]:
    def fit(pair: dict[str, Any]) -> dict[str, Any]:
        source = np.asarray(getattr(stream, str(pair["input_field"])))
        target = np.asarray(getattr(stream, str(pair["output_field"])))
        if "output_period" in pair:
            period = float(pair["output_period"])
            target = (target + period / 2.0) % period - period / 2.0
        source = source.astype(np.float64, copy=False)
        denominator = float(source @ source)
        gain = float(source @ target) / denominator if denominator else 0.0
        residual = target - source * gain
        centered = target - target.mean()
        total = float(centered @ centered)
        return {
            "gain": gain,
            "gain_unit": str(pair["gain_unit"]),
            "r_squared": 1.0 - float(residual @ residual) / total if total else 1.0,
            "absolute_residual": distribution(np.abs(residual), quantiles),
        }

    result = {
        "session": stream.session,
        "agent": stream.agent,
        "skill": stream.skill,
        "ticks": stream.ticks,
    }
    result.update(
        {
            str(pair["name"]): fit(pair)
            for pair in config["diagnostics"]["sensitivity_pairs"]
        }
    )
    return result


def _coefficient_mask(
    components: int, chunk_ticks: int, levels: int, bands: Iterable[int]
) -> np.ndarray:
    mask = np.zeros((components, chunk_ticks), dtype=np.float32)
    slices = haar_band_slices(chunk_ticks, levels)
    for band in bands:
        mask[:, slices[int(band)]] = 1.0
    return mask.reshape(-1)


def _assign(
    values: np.ndarray, centroids: np.ndarray, block_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    assignments = np.empty(values.shape[0], dtype=np.int32)
    errors = np.empty(values.shape[0], dtype=np.float32)
    centroid_norm = np.einsum("ij,ij->i", centroids, centroids)
    for begin in range(0, values.shape[0], block_rows):
        block = values[begin : begin + block_rows]
        distances = (
            np.einsum("ij,ij->i", block, block)[:, None]
            + centroid_norm[None, :]
            - 2.0 * block @ centroids.T
        )
        chosen = np.argmin(distances, axis=1)
        assignments[begin : begin + len(block)] = chosen
        errors[begin : begin + len(block)] = distances[
            np.arange(len(block)), chosen
        ]
    return assignments, np.maximum(errors, 0.0)


def _kmeans(
    values: np.ndarray,
    vocabulary_size: int,
    iterations: int,
    block_rows: int,
    reserve_zero: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    first = 1 if reserve_zero else 0
    sample = rng.choice(
        len(values), vocabulary_size - first, replace=len(values) < vocabulary_size - first
    )
    centroids = np.zeros((vocabulary_size, values.shape[1]), dtype=np.float32)
    centroids[first:] = values[sample]
    for _ in range(iterations):
        assignments, _ = _assign(values, centroids, block_rows)
        sums = np.zeros_like(centroids, dtype=np.float64)
        np.add.at(sums, assignments, values)
        counts = np.bincount(assignments, minlength=vocabulary_size)
        update = np.flatnonzero(counts)
        if reserve_zero:
            update = update[update != 0]
        centroids[update] = (sums[update] / counts[update, None]).astype(np.float32)
        if reserve_zero:
            centroids[0] = 0.0
    return centroids


def train_rvq(
    values: np.ndarray, config: dict[str, Any]
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    rvq = config["rvq"]
    stages = config["stages"]
    limit = min(len(values), int(rvq["training_chunk_limit"]))
    rng = np.random.default_rng(int(rvq["seed"]))
    selected = rng.choice(len(values), limit, replace=False)
    residual = values[selected].astype(np.float32, copy=True)
    codebooks: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for stage in stages:
        mask = _coefficient_mask(
            len(Target.from_config(config).components),
            int(config["chunk_ticks"]),
            int(config["wavelet_levels"]),
            stage["coefficient_bands"],
        )
        centroids = _kmeans(
            residual * mask,
            int(stage["vocabulary_size"]),
            int(rvq["kmeans_iterations"]),
            int(rvq["assignment_block_rows"]),
            bool(rvq["reserve_zero_refinement"]),
            rng,
        )
        assignments, _ = _assign(
            residual * mask, centroids, int(rvq["assignment_block_rows"])
        )
        residual -= centroids[assignments]
        codebooks.append(centroids)
        masks.append(mask)
    return tuple(codebooks), tuple(masks)


def encode_rvq(
    values: np.ndarray,
    codebooks: tuple[np.ndarray, ...],
    masks: tuple[np.ndarray, ...],
    block_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    residual = values.astype(np.float32, copy=True)
    reconstruction = np.zeros_like(residual)
    codes = np.empty((len(values), len(codebooks)), dtype=np.uint16)
    for stage, (codebook, mask) in enumerate(zip(codebooks, masks, strict=True)):
        assignments, _ = _assign(residual * mask, codebook, block_rows)
        selected = codebook[assignments]
        codes[:, stage] = assignments
        reconstruction += selected
        residual -= selected
    return codes, reconstruction


def wavelet_coefficients(
    chunks: np.ndarray, link: EmpiricalRankLink, levels: int
) -> np.ndarray:
    latent = link.encode(chunks).transpose(0, 2, 1)
    return orthonormal_haar(latent, levels).reshape(len(chunks), -1)


def decode_coefficients(
    coefficients: np.ndarray,
    link: EmpiricalRankLink,
    components: int,
    chunk_ticks: int,
    levels: int,
) -> np.ndarray:
    latent = inverse_orthonormal_haar(
        coefficients.reshape(len(coefficients), components, chunk_ticks), levels
    ).transpose(0, 2, 1)
    return link.decode(latent)


@dataclass(frozen=True, slots=True)
class FrozenMouseCodec:
    """Self-contained movement-to-code and code-to-movement program."""

    codebooks: tuple[np.ndarray, ...]
    masks: tuple[np.ndarray, ...]
    coefficient_mean: np.ndarray
    coefficient_scale: np.ndarray
    link: EmpiricalRankLink
    components: int
    chunk_ticks: int
    wavelet_levels: int
    stage_offsets: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "FrozenMouseCodec":
        with np.load(path, allow_pickle=False) as artifact:
            stage_offsets = artifact["stage_vocabulary_offsets"].astype(np.int64)
            stages = len(stage_offsets) - 1
            codebooks = tuple(
                artifact[f"codebook_{stage}"].astype(np.float32)
                for stage in range(stages)
            )
            masks = tuple(
                artifact[f"codebook_mask_{stage}"].astype(np.float32)
                if f"codebook_mask_{stage}" in artifact
                else np.any(codebooks[stage] != 0.0, axis=0).astype(np.float32)
                for stage in range(stages)
            )
            components = len(artifact["target_components"])
            link = EmpiricalRankLink(
                tuple(
                    artifact[f"rank_values_{index}"].astype(np.float64)
                    for index in range(components)
                ),
                tuple(
                    artifact[f"rank_probabilities_{index}"].astype(np.float64)
                    for index in range(components)
                ),
                tuple(
                    float(value)
                    for value in artifact["rank_identity_probabilities"]
                ),
            )
            return cls(
                codebooks=codebooks,
                masks=masks,
                coefficient_mean=artifact["coefficient_mean"].astype(np.float64),
                coefficient_scale=artifact["coefficient_scale"].astype(np.float64),
                link=link,
                components=components,
                chunk_ticks=int(artifact["codec_chunk_ticks"].reshape(()).item()),
                wavelet_levels=int(
                    artifact["codec_wavelet_levels"].reshape(()).item()
                ),
                stage_offsets=stage_offsets,
            )

    def encode(self, chunks: np.ndarray, *, block_rows: int) -> np.ndarray:
        coefficients = wavelet_coefficients(chunks, self.link, self.wavelet_levels)
        normalized = (
            (coefficients - self.coefficient_mean) / self.coefficient_scale
        ).astype(np.float32)
        codes, _ = encode_rvq(
            normalized, self.codebooks, self.masks, block_rows
        )
        return codes

    def token_ids(self, codes: np.ndarray) -> np.ndarray:
        return (np.asarray(codes) + self.stage_offsets[:-1]).reshape(-1)

    def decode(self, codes: np.ndarray, *, stages: int | None = None) -> np.ndarray:
        codes = np.asarray(codes)
        prefix = codes.shape[1] if stages is None else stages
        coefficients = np.zeros(
            (len(codes), len(self.coefficient_mean)), dtype=np.float32
        )
        for stage in range(prefix):
            coefficients += self.codebooks[stage][codes[:, stage]]
        return decode_coefficients(
            coefficients * self.coefficient_scale + self.coefficient_mean,
            self.link,
            self.components,
            self.chunk_ticks,
            self.wavelet_levels,
        )


def distribution(values: np.ndarray, quantiles: list[float]) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    result = {"mean": float(values.mean()), "maximum": float(values.max())}
    result.update(
        {f"p{quantile:g}": float(np.quantile(values, quantile)) for quantile in quantiles}
    )
    return result


def rms_scaled_epsilon_comparison(
    reference: np.ndarray,
    candidate: np.ndarray,
    proportions: dict[str, Any],
) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape:
        raise MouseCodecError("epsilon comparison vectors have different shapes")
    residual = candidate - reference
    reference_rms = float(np.sqrt(np.mean(reference**2)))
    residual_rms = float(np.sqrt(np.mean(residual**2)))
    maximum_residual = float(np.max(np.abs(residual)))
    rms_epsilon = float(proportions["rms_residual_proportion"]) * reference_rms
    maximum_epsilon = (
        float(proportions["maximum_residual_proportion"]) * reference_rms
    )

    def relative(value: float) -> float | None:
        if reference_rms:
            return value / reference_rms
        return 0.0 if value == 0.0 else None

    return {
        "reference_rms": reference_rms,
        "residual_rms": residual_rms,
        "maximum_absolute_residual": maximum_residual,
        "residual_rms_proportion": relative(residual_rms),
        "maximum_residual_proportion": relative(maximum_residual),
        "rms_epsilon": rms_epsilon,
        "maximum_epsilon": maximum_epsilon,
        "indistinguishable": (
            residual_rms <= rms_epsilon and maximum_residual <= maximum_epsilon
        ),
    }


def source_entropy_report(
    streams: tuple[MouseStream, ...], target: Target, sample_rate: float
) -> dict[str, float | int]:
    values = np.concatenate([target.values(stream) for stream in streams])
    _symbols, identifiers, counts = np.unique(
        values, axis=0, return_inverse=True, return_counts=True
    )
    probability = counts / counts.sum()
    marginal = float(-np.sum(probability * np.log2(probability)))
    previous: list[np.ndarray] = []
    following: list[np.ndarray] = []
    position = 0
    for stream in streams:
        stream_ids = identifiers[position : position + stream.ticks]
        position += stream.ticks
        previous.append(stream_ids[:-1])
        following.append(stream_ids[1:])
    previous_ids = np.concatenate(previous).astype(np.int64, copy=False)
    following_ids = np.concatenate(following).astype(np.int64, copy=False)
    vocabulary = len(counts)
    keys, transition_counts = np.unique(
        previous_ids * vocabulary + following_ids, return_counts=True
    )
    source_counts = np.bincount(previous_ids, minlength=vocabulary)
    transition_probability = transition_counts / transition_counts.sum()
    conditional = float(
        -np.sum(
            transition_probability
            * np.log2(
                transition_counts / source_counts[(keys // vocabulary).astype(int)]
            )
        )
    )
    repeat_fraction = float(np.mean(previous_ids == following_ids))
    return {
        "unique_vectors": vocabulary,
        "marginal_bits_per_tick": marginal,
        "marginal_bits_per_second": marginal * sample_rate,
        "previous_vector_bits_per_tick": conditional,
        "previous_vector_bits_per_second": conditional * sample_rate,
        "repeat_fraction": repeat_fraction,
    }


def reconstruction_report(
    corpus: ChunkCorpus,
    reconstruction: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    target = Target.from_config(config)
    if target.topology != "euclidean-increments":
        raise MouseCodecError(f"unsupported target topology {target.topology!r}")
    quantiles = [float(value) for value in config["report_quantiles"]]
    rate = float(config["sample_rate_hz"])
    increment_error = reconstruction - corpus.values
    report: dict[str, Any] = {
        "increment_error": {
            "norm_unit": target.units[0],
            **distribution(
            np.linalg.norm(increment_error, axis=-1), quantiles
            ),
        },
        "coordinate_rmse": {
            component: {
                "unit": unit,
                "value": float(np.sqrt(np.mean(increment_error[..., index] ** 2))),
            }
            for index, (component, unit) in enumerate(
                zip(target.components, target.units, strict=True)
            )
        },
        "coordinate_bias": {
            component: {
                "unit": unit,
                "value": float(increment_error[..., index].mean()),
            }
            for index, (component, unit) in enumerate(
                zip(target.components, target.units, strict=True)
            )
        },
    }
    identity = np.asarray(target.identities)
    identity_ticks = np.all(corpus.values == identity, axis=-1)
    report["identity_tick_fraction"] = float(identity_ticks.mean())
    if np.any(identity_ticks):
        report["identity_reconstruction_error"] = {
            "norm_unit": target.units[0],
            **distribution(
                np.linalg.norm(increment_error[identity_ticks], axis=-1), quantiles
            ),
        }
    path_errors: list[np.ndarray] = []
    endpoints: list[float] = []
    endpoint_path_fractions: list[float] = []
    composition_errors: list[float] = []
    derivative_errors: dict[int, list[np.ndarray]] = {
        int(order): [] for order in config["derivative_orders"]
    }
    horizon_errors: dict[int, list[float]] = {
        int(horizon): [] for horizon in config["path_horizons_ticks"]
    }
    for stream_id in np.unique(corpus.stream):
        selection = np.flatnonzero(corpus.stream == stream_id)
        selection = selection[np.argsort(corpus.ordinal[selection])]
        dimensions = len(target.components)
        reference = corpus.values[selection].reshape(-1, dimensions)
        decoded = reconstruction[selection].reshape(-1, dimensions)
        delta = decoded - reference
        combined = np.linalg.norm(np.cumsum(delta, axis=0), axis=1)
        path_errors.append(combined)
        endpoints.append(float(combined[-1]))
        path_length = float(np.linalg.norm(reference, axis=1).sum())
        endpoint_path_fractions.append(
            float(combined[-1] / path_length) if path_length else 0.0
        )
        composition_errors.append(
            float(
                np.linalg.norm(
                    decoded.reshape(-1, int(config["chunk_ticks"]), decoded.shape[1])
                    .sum(axis=1)
                    .sum(axis=0)
                    - np.cumsum(decoded, axis=0)[-1]
                )
            )
        )
        for horizon, values in horizon_errors.items():
            for begin in range(0, len(delta) - horizon + 1, horizon):
                endpoint = delta[begin : begin + horizon].sum(axis=0)
                values.append(float(np.linalg.norm(endpoint)))
        for order, values in derivative_errors.items():
            ref = reference
            rec = decoded
            for _ in range(order - 1):
                ref = np.diff(ref, axis=0)
                rec = np.diff(rec, axis=0)
            values.append(np.linalg.norm(rec - ref, axis=1) * rate**order)
    norm_unit = target.units[0]
    report["continuous_path_error"] = {
        "unit": norm_unit,
        **distribution(np.concatenate(path_errors), quantiles),
    }
    report["stream_endpoint_error"] = {
        "unit": norm_unit,
        **distribution(np.asarray(endpoints), quantiles),
    }
    report["stream_endpoint_error_fraction_of_path_length"] = distribution(
        np.asarray(endpoint_path_fractions), quantiles
    )
    report["composed_chunk_error"] = {
        "unit": norm_unit,
        **distribution(np.asarray(composition_errors), quantiles),
    }
    report["horizon_endpoint_error"] = {
        str(horizon): {
            "unit": norm_unit,
            **distribution(np.asarray(values), quantiles),
        }
        for horizon, values in horizon_errors.items()
        if values
    }
    report["jet_error"] = {
        str(order): {
            "units": f"{norm_unit}/second^{order}",
            **distribution(np.concatenate(values), quantiles),
        }
        for order, values in derivative_errors.items()
    }
    report["implicit_resets"] = 0
    return report


def codebook_report(
    codes: np.ndarray, config: dict[str, Any]
) -> tuple[dict[str, Any], ...]:
    report = []
    for stage, stage_config in enumerate(config["stages"]):
        vocabulary = int(stage_config["vocabulary_size"])
        counts = np.bincount(codes[:, stage], minlength=vocabulary)
        probability = counts[counts > 0] / counts.sum()
        perplexity = float(np.exp(-np.sum(probability * np.log(probability))))
        report.append(
            {
                "stage": stage,
                "vocabulary_size": vocabulary,
                "used_codes": int(np.count_nonzero(counts)),
                "dead_code_fraction": float(np.count_nonzero(counts == 0) / vocabulary),
                "perplexity": perplexity,
                "largest_code_fraction": float(counts.max() / counts.sum()),
            }
        )
    return tuple(report)


def token_baseline(
    train: ChunkCorpus,
    train_codes: np.ndarray,
    validation: ChunkCorpus,
    validation_codes: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    alpha = float(config["token_transition_alpha"])
    all_codes = {
        (int(stream), int(ordinal)): codes
        for stream, ordinal, codes in zip(
            np.concatenate((train.stream, validation.stream)),
            np.concatenate((train.ordinal, validation.ordinal)),
            np.concatenate((train_codes, validation_codes)),
            strict=True,
        )
    }
    stages = []
    for stage, stage_config in enumerate(config["stages"]):
        vocabulary = int(stage_config["vocabulary_size"])
        unigram = np.bincount(train_codes[:, stage], minlength=vocabulary).astype(np.float64)
        transitions = np.zeros((vocabulary, vocabulary), dtype=np.float64)
        for stream, ordinal, code in zip(
            train.stream, train.ordinal, train_codes[:, stage], strict=True
        ):
            previous = all_codes.get((int(stream), int(ordinal) - 1))
            if previous is not None:
                transitions[int(previous[stage]), int(code)] += 1.0
        unigram_probability = (unigram + alpha) / (unigram.sum() + alpha * vocabulary)
        transition_probability = (transitions + alpha) / (
            transitions.sum(axis=1, keepdims=True) + alpha * vocabulary
        )
        unigram_bits: list[float] = []
        transition_bits: list[float] = []
        for stream, ordinal, code in zip(
            validation.stream, validation.ordinal, validation_codes[:, stage], strict=True
        ):
            previous = all_codes.get((int(stream), int(ordinal) - 1))
            if previous is None:
                continue
            unigram_bits.append(float(-np.log2(unigram_probability[int(code)])))
            transition_bits.append(
                float(-np.log2(transition_probability[int(previous[stage]), int(code)]))
            )
        unigram_nll = float(np.mean(unigram_bits))
        transition_nll = float(np.mean(transition_bits))
        stages.append(
            {
                "stage": stage,
                "unigram_bits_per_token": unigram_nll,
                "previous_token_bits_per_token": transition_nll,
                "improvement_bits_per_token": unigram_nll - transition_nll,
            }
        )
    chunks_per_second = float(config["sample_rate_hz"]) / int(config["chunk_ticks"])
    unigram_bits = sum(stage["unigram_bits_per_token"] for stage in stages)
    previous_bits = sum(stage["previous_token_bits_per_token"] for stage in stages)
    return {
        "conditioning": "previous same-stage code",
        "stages": stages,
        "aggregate": {
            "unigram_bits_per_chunk": unigram_bits,
            "unigram_bits_per_second": unigram_bits * chunks_per_second,
            "previous_token_bits_per_chunk": previous_bits,
            "previous_token_bits_per_second": previous_bits * chunks_per_second,
            "improvement_bits_per_second": (
                unigram_bits - previous_bits
            ) * chunks_per_second,
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_tokens(
    path: Path,
    train: ChunkCorpus,
    train_codes: np.ndarray,
    validation: ChunkCorpus,
    validation_codes: np.ndarray,
    codebooks: tuple[np.ndarray, ...],
    masks: tuple[np.ndarray, ...],
    link: EmpiricalRankLink,
    coefficient_mean: np.ndarray,
    coefficient_scale: np.ndarray,
    config: dict[str, Any],
) -> None:
    target = Target.from_config(config)
    vocabulary_sizes = np.asarray(
        [int(stage["vocabulary_size"]) for stage in config["stages"]],
        dtype=np.uint32,
    )
    stage_offsets = np.concatenate(
        (np.zeros(1, dtype=np.uint32), np.cumsum(vocabulary_sizes, dtype=np.uint32))
    )

    def sequence(corpus: ChunkCorpus, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        token_ids = (codes.astype(np.uint32) + stage_offsets[:-1]).reshape(-1)
        boundaries = np.flatnonzero(
            np.concatenate(
                (
                    np.asarray([True]),
                    corpus.stream[1:] != corpus.stream[:-1],
                    np.asarray([True]),
                )
            )
        )
        return token_ids, boundaries.astype(np.uint64) * codes.shape[1]

    train_token_ids, train_sequence_offsets = sequence(train, train_codes)
    validation_token_ids, validation_sequence_offsets = sequence(
        validation, validation_codes
    )
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    values: dict[str, np.ndarray] = {
        "schema": np.asarray(TOKEN_SCHEMA),
        "codec_chunk_ticks": np.asarray(int(config["chunk_ticks"])),
        "codec_wavelet_levels": np.asarray(int(config["wavelet_levels"])),
        "target_name": np.asarray(target.name),
        "target_topology": np.asarray(target.topology),
        "target_fields": np.asarray(target.fields),
        "target_components": np.asarray(target.components),
        "target_state_components": np.asarray(target.state_components),
        "target_units": np.asarray(target.units),
        "target_identities": np.asarray(target.identities),
        "source_state_columns": np.asarray(target.source_state_columns()),
        "stage_vocabulary_offsets": stage_offsets,
        "train_codes": train_codes,
        "train_token_ids": train_token_ids,
        "train_sequence_offsets": train_sequence_offsets,
        "train_stream": train.stream,
        "train_chunk_ordinal": train.ordinal,
        "train_source_state": train.source_state,
        "train_target_chunks": train.values,
        "validation_codes": validation_codes,
        "validation_token_ids": validation_token_ids,
        "validation_sequence_offsets": validation_sequence_offsets,
        "validation_stream": validation.stream,
        "validation_chunk_ordinal": validation.ordinal,
        "validation_source_state": validation.source_state,
        "validation_target_chunks": validation.values,
        "coefficient_mean": coefficient_mean,
        "coefficient_scale": coefficient_scale,
    }
    for index, (codebook, mask) in enumerate(zip(codebooks, masks, strict=True)):
        values[f"codebook_{index}"] = codebook
        values[f"codebook_mask_{index}"] = mask
    for index, (knots, probabilities) in enumerate(
        zip(link.values, link.probabilities, strict=True)
    ):
        values[f"rank_values_{index}"] = knots
        values[f"rank_probabilities_{index}"] = probabilities
    values["rank_identity_probabilities"] = np.asarray(
        link.identity_probabilities, dtype=np.float64
    )
    try:
        with temporary.open("xb") as output:
            np.savez_compressed(output, **values)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cold_decode_validation_tokens(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as artifact:
        codes = artifact["validation_codes"]
        coefficients = np.zeros(
            (len(codes), len(artifact["coefficient_mean"])), dtype=np.float64
        )
        for stage in range(codes.shape[1]):
            coefficients += artifact[f"codebook_{stage}"][codes[:, stage]]
        coefficients = coefficients.astype(np.float32)
        components = len(artifact["target_components"])
        link = EmpiricalRankLink(
            tuple(artifact[f"rank_values_{index}"] for index in range(components)),
            tuple(
                artifact[f"rank_probabilities_{index}"]
                for index in range(components)
            ),
            tuple(float(value) for value in artifact["rank_identity_probabilities"]),
        )
        return decode_coefficients(
            coefficients * artifact["coefficient_scale"]
            + artifact["coefficient_mean"],
            link,
            components,
            int(artifact["codec_chunk_ticks"]),
            int(artifact["codec_wavelet_levels"]),
        )


def run(config_path: Path, inputs: list[Path], output: Path) -> dict[str, Any]:
    started = time.monotonic()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "iji.hci128-mouse-codec-experiment/v2":
        raise MouseCodecError("unsupported mouse codec experiment configuration")
    target = Target.from_config(config)
    streams = tuple(
        stream for path in inputs for stream in read_tard_mouse_streams(path)
    )
    train, validation, streams = chunk_streams(streams, config)
    quantiles = [float(value) for value in config["report_quantiles"]]
    link = EmpiricalRankLink.fit(
        train.values,
        float(config["tail_probability"]),
        target.identities,
    )
    train_coefficients = wavelet_coefficients(
        train.values, link, int(config["wavelet_levels"])
    )
    validation_coefficients = wavelet_coefficients(
        validation.values, link, int(config["wavelet_levels"])
    )
    coefficient_mean = train_coefficients.mean(axis=0)
    coefficient_scale = train_coefficients.std(axis=0)
    coefficient_scale = np.maximum(
        coefficient_scale, float(config["minimum_coefficient_scale"])
    )
    train_normalized = ((train_coefficients - coefficient_mean) / coefficient_scale).astype(
        np.float32
    )
    validation_normalized = (
        (validation_coefficients - coefficient_mean) / coefficient_scale
    ).astype(np.float32)
    codebooks, masks = train_rvq(train_normalized, config)
    block_rows = int(config["rvq"]["assignment_block_rows"])
    train_codes, _ = encode_rvq(train_normalized, codebooks, masks, block_rows)
    validation_codes, _ = encode_rvq(
        validation_normalized, codebooks, masks, block_rows
    )
    output.mkdir(parents=True, exist_ok=True)
    tokens_path = output / "mouse-token-corpus.npz"
    _write_tokens(
        tokens_path,
        train,
        train_codes,
        validation,
        validation_codes,
        codebooks,
        masks,
        link,
        coefficient_mean,
        coefficient_scale,
        config,
    )
    prefix_coefficients = np.zeros_like(validation_normalized)
    prefix_bits = 0.0
    rate_distortion = []
    for stage, (stage_config, codebook) in enumerate(
        zip(config["stages"], codebooks, strict=True), start=1
    ):
        prefix_coefficients += codebook[validation_codes[:, stage - 1]]
        prefix_bits += math.log2(int(stage_config["vocabulary_size"]))
        reconstructed = decode_coefficients(
            prefix_coefficients * coefficient_scale + coefficient_mean,
            link,
            len(target.components),
            int(config["chunk_ticks"]),
            int(config["wavelet_levels"]),
        )
        rate_distortion.append(
            {
                "stages": stage,
                "bits_per_chunk": prefix_bits,
                "bits_per_native_tick": prefix_bits / int(config["chunk_ticks"]),
                "bits_per_second": prefix_bits
                * float(config["sample_rate_hz"])
                / int(config["chunk_ticks"]),
                "reconstruction": reconstruction_report(
                    validation, reconstructed, config
                ),
            }
        )
    serialized_decoder_equivalence = rms_scaled_epsilon_comparison(
        reconstructed,
        cold_decode_validation_tokens(tokens_path),
        config["epsilon_indistinguishability"],
    )
    if not serialized_decoder_equivalence["indistinguishable"]:
        raise MouseCodecError(
            "serialized token decoder exceeds its RMS-scaled epsilon envelope: "
            f"{serialized_decoder_equivalence}"
        )
    stage_bits = prefix_bits
    report = {
        "schema": REPORT_SCHEMA,
        "config": {
            "path": str(config_path.resolve()),
            "sha256": _sha256(config_path),
            "value": config,
        },
        "inputs": [
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in inputs
        ],
        "population": {
            "streams": len(streams),
            "ticks": sum(stream.ticks for stream in streams),
            "train_chunks": len(train.values),
            "validation_chunks": len(validation.values),
        },
        "target": {
            "name": target.name,
            "topology": target.topology,
            "fields": list(target.fields),
            "components": list(target.components),
            "state_components": list(target.state_components),
            "units": list(target.units),
            "identities": list(target.identities),
        },
        "source_entropy": source_entropy_report(
            streams, target, float(config["sample_rate_hz"])
        ),
        "view_sensitivity_diagnostic": [
            sensitivity_report(stream, config, quantiles) for stream in streams
        ],
        "rate": {
            "bits_per_chunk": stage_bits,
            "bits_per_native_tick": stage_bits / int(config["chunk_ticks"]),
            "bits_per_second": stage_bits
            * float(config["sample_rate_hz"])
            / int(config["chunk_ticks"]),
        },
        "rate_distortion": rate_distortion,
        "reconstruction": rate_distortion[-1]["reconstruction"],
        "serialized_decoder_equivalence": serialized_decoder_equivalence,
        "codebook_health": codebook_report(validation_codes, config),
        "token_prediction_baseline": token_baseline(
            train, train_codes, validation, validation_codes, config
        ),
        "token_corpus": {
            "path": str(tokens_path),
            "bytes": tokens_path.stat().st_size,
            "sha256": _sha256(tokens_path),
            "source_state_columns": list(target.source_state_columns()),
            "autoregressive_layout": (
                "stage-disjoint token IDs with per-stream sequence offsets"
            ),
        },
        "wall_seconds": time.monotonic() - started,
    }
    report_path = output / "report.json"
    _write_json(report_path, report)
    return report


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    report = run(arguments.config, arguments.inputs, arguments.output)
    reconstruction = report["reconstruction"]
    path_error = reconstruction["continuous_path_error"]
    endpoint_error = reconstruction["stream_endpoint_error"]
    print(
        "hci128_mouse_codec"
        f"\tstreams={report['population']['streams']}"
        f"\tticks={report['population']['ticks']}"
        f"\tbits_per_second={report['rate']['bits_per_second']:.6g}"
        f"\tpath_p95={path_error['p0.95']:.6g}{path_error['unit']}"
        f"\tendpoint_p95={endpoint_error['p0.95']:.6g}{endpoint_error['unit']}"
        f"\twall_seconds={report['wall_seconds']:.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
