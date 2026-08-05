#!/usr/bin/env python3
"""Train and evaluate a causal transformer over an HCI-128 mouse codec corpus.

The transformer sees prior codec tokens plus the causal pointing-device state at
the start of the target chunk.  It never sees images.  Held-out teacher-forced
token predictions are decoded through the serialized codec at every RVQ prefix,
so token NLL and action-space error share one report.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable

import numpy as np


from .codec import (
    ChunkCorpus,
    EmpiricalRankLink,
    MouseCodecError,
    decode_coefficients,
    reconstruction_report,
)


CONFIG_SCHEMA = "iji.hci128-mouse-gpt-probe-config/v1"
REPORT_SCHEMA = "iji.hci128-mouse-gpt-probe-report/v1"
TOKEN_SCHEMA = "iji.hci128-mouse-token-corpus/v2"


class MouseGptProbeError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Partition:
    tokens: np.ndarray
    codes: np.ndarray
    sequence_offsets: np.ndarray
    source_state: np.ndarray
    target_chunks: np.ndarray
    stream: np.ndarray
    ordinal: np.ndarray


@dataclass(frozen=True, slots=True)
class Corpus:
    path: Path
    stage_offsets: np.ndarray
    train: Partition
    validation: Partition
    decoder: dict[str, Any]
    metadata: dict[str, Any]

    @property
    def stage_count(self) -> int:
        return len(self.stage_offsets) - 1

    @property
    def vocabulary_size(self) -> int:
        return int(self.stage_offsets[-1])

    @property
    def local_vocabulary_size(self) -> int:
        widths = np.diff(self.stage_offsets)
        if not np.all(widths == widths[0]):
            raise MouseGptProbeError(
                "shared stage-local output head requires equal stage vocabularies"
            )
        return int(widths[0])


@dataclass(frozen=True, slots=True)
class EvalWindow:
    target_start: int
    target_length: int
    score_start: int
    score_end: int
    sequence_start: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise MouseGptProbeError(f"{path} does not contain a JSON object")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _scalar(array: np.ndarray) -> Any:
    return array.reshape(()).item()


def _load_partition(artifact: Any, name: str, stages: int) -> Partition:
    partition = Partition(
        tokens=artifact[f"{name}_token_ids"].astype(np.int64),
        codes=artifact[f"{name}_codes"].astype(np.int64),
        sequence_offsets=artifact[f"{name}_sequence_offsets"].astype(np.int64),
        source_state=artifact[f"{name}_source_state"].astype(np.float32),
        target_chunks=artifact[f"{name}_target_chunks"].astype(np.float64),
        stream=artifact[f"{name}_stream"].astype(np.int64),
        ordinal=artifact[f"{name}_chunk_ordinal"].astype(np.int64),
    )
    if partition.codes.ndim != 2 or partition.codes.shape[1] != stages:
        raise MouseGptProbeError(f"{name} code matrix has incompatible stage geometry")
    if len(partition.tokens) != len(partition.codes) * stages:
        raise MouseGptProbeError(f"{name} token and chunk counts disagree")
    if len(partition.source_state) != len(partition.codes):
        raise MouseGptProbeError(f"{name} source state and chunk counts disagree")
    if (
        partition.sequence_offsets.ndim != 1
        or len(partition.sequence_offsets) < 2
        or partition.sequence_offsets[0] != 0
        or partition.sequence_offsets[-1] != len(partition.tokens)
        or np.any(np.diff(partition.sequence_offsets) <= 0)
        or np.any(partition.sequence_offsets % stages)
    ):
        raise MouseGptProbeError(f"{name} sequence offsets are not canonical")
    return partition


def load_corpus(path: Path) -> Corpus:
    with np.load(path, allow_pickle=False) as artifact:
        schema = str(_scalar(artifact["schema"]))
        if schema != TOKEN_SCHEMA:
            raise MouseGptProbeError(f"unsupported token corpus schema {schema!r}")
        stage_offsets = artifact["stage_vocabulary_offsets"].astype(np.int64)
        if (
            stage_offsets.ndim != 1
            or len(stage_offsets) < 2
            or stage_offsets[0] != 0
            or np.any(np.diff(stage_offsets) <= 0)
        ):
            raise MouseGptProbeError("stage vocabulary offsets are not canonical")
        stages = len(stage_offsets) - 1
        components = len(artifact["target_components"])
        decoder = {
            "codebooks": tuple(
                artifact[f"codebook_{stage}"].astype(np.float32)
                for stage in range(stages)
            ),
            "coefficient_mean": artifact["coefficient_mean"].astype(np.float64),
            "coefficient_scale": artifact["coefficient_scale"].astype(np.float64),
            "link": EmpiricalRankLink(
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
            ),
            "components": components,
            "chunk_ticks": int(_scalar(artifact["codec_chunk_ticks"])),
            "wavelet_levels": int(_scalar(artifact["codec_wavelet_levels"])),
        }
        metadata = {
            "source_state_columns": [
                str(value) for value in artifact["source_state_columns"]
            ],
            "target_name": str(_scalar(artifact["target_name"])),
            "target_topology": str(_scalar(artifact["target_topology"])),
        }
        train = _load_partition(artifact, "train", stages)
        validation = _load_partition(artifact, "validation", stages)
    corpus = Corpus(path, stage_offsets, train, validation, decoder, metadata)
    for name, partition in (("train", train), ("validation", validation)):
        expected = corpus.stage_offsets[:-1][None, :] + partition.codes
        if not np.array_equal(expected.reshape(-1), partition.tokens):
            raise MouseGptProbeError(f"{name} stage-disjoint token layout is inconsistent")
    return corpus


def evaluation_windows(partition: Partition, context: int, stride: int) -> list[EvalWindow]:
    windows: list[EvalWindow] = []
    for sequence_start, sequence_end in zip(
        partition.sequence_offsets[:-1], partition.sequence_offsets[1:], strict=True
    ):
        for score_start in range(int(sequence_start), int(sequence_end), stride):
            score_end = min(score_start + stride, int(sequence_end))
            target_start = max(int(sequence_start), score_end - context)
            windows.append(
                EvalWindow(
                    target_start=target_start,
                    target_length=score_end - target_start,
                    score_start=score_start,
                    score_end=score_end,
                    sequence_start=int(sequence_start),
                )
            )
    return windows


def _device_name(torch: Any, priorities: Iterable[str]) -> str:
    for candidate in priorities:
        if candidate == "cuda" and torch.cuda.is_available():
            return candidate
        if candidate == "mps" and torch.backends.mps.is_available():
            return candidate
        if candidate == "cpu":
            return candidate
    raise MouseGptProbeError("none of the configured execution devices is available")


def _dtype(torch: Any, name: str) -> Any:
    try:
        value = getattr(torch, name)
    except AttributeError as error:
        raise MouseGptProbeError(f"unknown compute dtype {name!r}") from error
    if value not in (torch.float32, torch.bfloat16, torch.float16):
        raise MouseGptProbeError(f"unsupported compute dtype {name!r}")
    return value


def _autocast(torch: Any, device: str, dtype: Any):
    if dtype is torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device, dtype=dtype)


def _runtime_imports() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional
    from dc_attention import (
        NATIVE_ATTENTION_BACKEND,
        PORTABLE_STREAMING_ATTENTION_BACKEND,
        SM120_TILED_ATTENTION_BACKEND,
        CausalLocalMask,
        PortableCausalMaskDescriptor,
        create_block_mask_descriptor,
        create_interval_presence_mask_descriptor,
        native_fwd_v3_layer_attention,
        portable_streaming_layer_attention,
        sm120_tiled_layer_attention,
    )
    from de_fault_transformer.config import (
        FFNConfig,
        TransformerConfig,
    )
    from de_fault_transformer.model import TransformerModel

    return locals()


def categorical_code_distribution(logits: Any, *, temperature: float) -> Any:
    """Return the categorical PMF induced by one or more code logits."""

    import torch

    return torch.softmax(logits.float() / temperature, dim=-1)


def sample_categorical_codes(
    logits: Any, *, temperature: float, generator: Any | None = None
) -> tuple[Any, Any]:
    """Return the PMF and one draw for every categorical logit row."""

    import torch

    probabilities = categorical_code_distribution(logits, temperature=temperature)
    shape = probabilities.shape[:-1]
    samples = torch.multinomial(
        probabilities.reshape(-1, probabilities.shape[-1]),
        1,
        generator=generator,
    ).reshape(shape)
    return probabilities, samples


def _model_and_mask(
    runtime: dict[str, Any], config: dict[str, Any], corpus: Corpus, device: str
) -> tuple[Any, Any, dict[str, Any]]:
    torch = runtime["torch"]
    nn = runtime["nn"]
    model_config = config["model"]
    execution = config["execution"]
    hidden = int(model_config["hidden_dim"])
    layers = int(model_config["num_layers"])
    heads = int(model_config["num_heads"])
    head_dim = int(model_config["head_dim"])
    context = int(model_config["context_tokens"])
    window = int(model_config["attention_window_tokens"])
    backend = str(execution["attention_backend"])

    operation = None
    attention_backend = runtime["NATIVE_ATTENTION_BACKEND"]
    native_target = str(execution["native_kernel_target"])
    model_mode = "native"
    if backend == "sm90-fwd-v3":
        operation = runtime["native_fwd_v3_layer_attention"]
    elif backend == "sm120-tiled":
        operation = runtime["sm120_tiled_layer_attention"]
        attention_backend = runtime["SM120_TILED_ATTENTION_BACKEND"]
    elif backend == "portable-streaming":
        operation = runtime["portable_streaming_layer_attention"]
        attention_backend = runtime["PORTABLE_STREAMING_ATTENTION_BACKEND"]
        model_mode = "portable-simple"
    else:
        raise MouseGptProbeError(f"unknown configured attention backend {backend!r}")

    ffn = runtime["FFNConfig"](
        hidden_dim=hidden,
        ffn_dim=int(model_config["ffn_dim"]),
        activation=str(model_config["activation"]),
        model_execution_mode=model_mode,
    )
    transformer_config = runtime["TransformerConfig"](
        hidden_dim=hidden,
        num_layers=layers,
        num_heads=heads,
        head_dim=head_dim,
        window_size=window,
        ctx_len=context,
        ffn=ffn,
        attention=runtime["TransformerConfig"].make_attention(
            "L", layers, gated=bool(model_config["gated_attention"])
        ),
        norm_type=str(model_config["norm_type"]),
        norm_eps=float(model_config["norm_epsilon"]),
        gated_attention=bool(model_config["gated_attention"]),
        use_output_proj=bool(model_config["backbone_output_projection"]),
        rope_kind=str(model_config["rope_kind"]),
        rope_dims=[int(value) for value in model_config["rope_dims"]],
        rope_theta=float(model_config["rope_theta"]),
        attention_type=str(model_config["attention_type"]),
        num_kv_heads=heads,
        attention_backend=attention_backend,
        native_kernel_target=native_target,
        sm90_attention_backend=str(execution["sm90_attention_backend"]),
        activation_checkpointing=str(model_config["activation_checkpointing"]),
    )

    class MouseTokenGpt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dev = torch.device(device)
            self.bos = corpus.vocabulary_size
            self.token_embedding = nn.Embedding(
                corpus.vocabulary_size + 1, hidden, device=dev
            )
            self.stage_embedding = nn.Embedding(corpus.stage_count, hidden, device=dev)
            self.state_projection = nn.Linear(
                corpus.train.source_state.shape[1], hidden, bias=False, device=dev
            )
            self.transformer = runtime["TransformerModel"](
                transformer_config,
                device=device,
                attention_operation=operation,
            )
            self.output = nn.Linear(
                hidden, corpus.local_vocabulary_size, bias=False, device=dev
            )
            self.embedding_scale = float(model_config["embedding_scale"])

        def forward(self, inputs: Any, stages: Any, source_state: Any, mask: Any) -> Any:
            hidden_state = (
                self.token_embedding(inputs) * self.embedding_scale
                + self.stage_embedding(stages)
                + self.state_projection(source_state)
            )
            hidden_state = self.transformer(hidden_state, block_mask=mask)
            return self.output(hidden_state)

    model = MouseTokenGpt()
    mask_device = torch.device(device)
    if mask_device.type == "cuda" and mask_device.index is None:
        mask_device = torch.device("cuda", torch.cuda.current_device())
    if backend == "sm120-tiled":
        rows = torch.arange(context, device=mask_device, dtype=torch.int64)
        presence = torch.ones((1, context), device=mask_device, dtype=torch.bool)
        begin = torch.clamp(rows - window + 1, min=0)
        end = rows + 1
        mask = runtime["create_interval_presence_mask_descriptor"](
            key_presence=presence,
            key_begin=begin,
            key_end=end,
            query_rows=context,
            logical_head_count=1,
        )
    elif backend == "portable-streaming":
        mask = runtime["PortableCausalMaskDescriptor"](window=window)
    else:
        mask = runtime["create_block_mask_descriptor"](
            runtime["CausalLocalMask"](window),
            B=1,
            H=1,
            Q_LEN=context,
            KV_LEN=context,
            device=mask_device,
            batch_indexed=False,
            head_indexed=False,
        )
    architecture = {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "transformer": transformer_config,
        "bos_token_id": model.bos,
        "attention_operation": operation.__name__,
    }
    return model, mask, architecture


def _normalize_source(corpus: Corpus, floor: float) -> tuple[np.ndarray, np.ndarray]:
    mean = corpus.train.source_state.mean(axis=0, dtype=np.float64)
    scale = corpus.train.source_state.std(axis=0, dtype=np.float64)
    scale = np.maximum(scale, floor)
    return mean, scale


class DeviceData:
    def __init__(
        self,
        torch: Any,
        corpus: Corpus,
        device: str,
        context: int,
        state_mean: np.ndarray,
        state_scale: np.ndarray,
    ) -> None:
        self.torch = torch
        self.device = device
        self.context = context
        self.stages = corpus.stage_count
        self.stage_offsets = torch.as_tensor(
            corpus.stage_offsets[:-1], dtype=torch.int64, device=device
        )
        self.bos = corpus.vocabulary_size
        self.position = torch.arange(context, dtype=torch.int64, device=device)
        self.train = self._partition(corpus.train, state_mean, state_scale)
        self.validation = self._partition(corpus.validation, state_mean, state_scale)

        sequence_lengths = torch.diff(self.train["sequence_offsets"])
        counts = torch.clamp(sequence_lengths - context + 1, min=0)
        keep = counts > 0
        self.train_sequence_starts = self.train["sequence_offsets"][:-1][keep]
        self.train_start_counts = counts[keep]
        self.train_start_cumulative = torch.cumsum(self.train_start_counts, dim=0)
        if not len(self.train_start_cumulative):
            raise MouseGptProbeError("no training stream is long enough for the context")
        self.total_train_starts = int(self.train_start_cumulative[-1])
        self.train_start_previous = torch.cat(
            (self.train_start_cumulative.new_zeros(1), self.train_start_cumulative[:-1])
        )

    def _partition(
        self, partition: Partition, mean: np.ndarray, scale: np.ndarray
    ) -> dict[str, Any]:
        normalized = ((partition.source_state.astype(np.float64) - mean) / scale).astype(
            np.float32
        )
        return {
            "tokens": self.torch.as_tensor(
                partition.tokens, dtype=self.torch.int64, device=self.device
            ),
            "source": self.torch.as_tensor(
                normalized, dtype=self.torch.float32, device=self.device
            ),
            "sequence_offsets": self.torch.as_tensor(
                partition.sequence_offsets, dtype=self.torch.int64, device=self.device
            ),
        }

    def _batch(
        self,
        partition: dict[str, Any],
        starts: Any,
        lengths: Any,
        sequence_starts: Any,
        score_starts: Any,
        score_ends: Any,
    ) -> dict[str, Any]:
        target_positions = starts[:, None] + self.position[None, :]
        valid = self.position[None, :] < lengths[:, None]
        safe_targets = self.torch.where(valid, target_positions, starts[:, None])
        inputs_at = self.torch.clamp(safe_targets - 1, min=0)
        inputs = partition["tokens"][inputs_at]
        inputs = self.torch.where(
            safe_targets == sequence_starts[:, None], self.bos, inputs
        )
        stages = safe_targets.remainder(self.stages)
        global_targets = partition["tokens"][safe_targets]
        targets = global_targets - self.stage_offsets[stages]
        source = partition["source"][safe_targets.div(self.stages, rounding_mode="floor")]
        scored = (
            valid
            & (target_positions >= score_starts[:, None])
            & (target_positions < score_ends[:, None])
        )
        return {
            "inputs": inputs,
            "stages": stages,
            "source": source,
            "targets": targets,
            "target_positions": target_positions,
            "valid": valid,
            "scored": scored,
        }

    def training_batch(self, batch_size: int, generator: Any) -> dict[str, Any]:
        draws = self.torch.randint(
            self.total_train_starts,
            (batch_size,),
            generator=generator,
            device=self.device,
        )
        sequence = self.torch.bucketize(
            draws, self.train_start_cumulative, right=True
        )
        previous = self.train_start_previous[sequence]
        sequence_starts = self.train_sequence_starts[sequence]
        starts = sequence_starts + draws - previous
        lengths = starts.new_full(starts.shape, self.context)
        ends = starts + self.context
        return self._batch(
            self.train, starts, lengths, sequence_starts, starts, ends
        )

    def evaluation_batch(
        self, windows: list[EvalWindow], batch_size: int
    ) -> dict[str, Any]:
        padded = list(windows)
        if len(padded) < batch_size:
            padded.extend(
                EvalWindow(0, 0, 0, 0, 0) for _ in range(batch_size - len(padded))
            )
        def tensor(field: str) -> Any:
            return self.torch.tensor(
                [getattr(window, field) for window in padded],
                dtype=self.torch.int64,
                device=self.device,
            )
        return self._batch(
            self.validation,
            tensor("target_start"),
            tensor("target_length"),
            tensor("sequence_start"),
            tensor("score_start"),
            tensor("score_end"),
        )


def _optimizer(torch: Any, model: Any, config: dict[str, Any], device: str) -> Any:
    optimization = config["optimization"]
    kwargs = {
        "lr": float(optimization["learning_rate"]),
        "betas": tuple(float(value) for value in optimization["betas"]),
        "eps": float(optimization["epsilon"]),
        "weight_decay": float(optimization["weight_decay"]),
    }
    if bool(optimization["fused"]) and device == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(model.parameters(), **kwargs)


def _schedule(config: dict[str, Any], progress: float) -> float:
    optimization = config["optimization"]
    warmup = float(optimization["warmup_fraction"])
    minimum = float(optimization["minimum_learning_rate_fraction"])
    if warmup > 0.0 and progress < warmup:
        factor = progress / warmup
    else:
        phase = (progress - warmup) / max(1.0 - warmup, np.finfo(np.float64).eps)
        factor = minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * phase))
    return float(optimization["learning_rate"]) * max(minimum, factor)


def _sync(torch: Any, device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _budget_complete(budget: dict[str, Any], step: int, elapsed: float) -> bool:
    kind = str(budget["kind"])
    value = float(budget["value"])
    if kind == "steps":
        return step >= int(value)
    if kind == "wall-seconds":
        return elapsed >= value
    raise MouseGptProbeError(f"unknown training budget kind {kind!r}")


def train(
    runtime: dict[str, Any],
    model: Any,
    mask: Any,
    data: DeviceData,
    config: dict[str, Any],
    device: str,
    compute_dtype: Any,
) -> tuple[list[dict[str, Any]], float, int]:
    torch = runtime["torch"]
    functional = runtime["functional"]
    training = config["training"]
    batch_size = int(training["batch_size"])
    generator = torch.Generator(device=device)
    generator.manual_seed(int(training["seed"]))
    optimizer = _optimizer(torch, model, config, device)
    model.train()

    for _ in range(int(training["compile_warmup_steps"])):
        batch = data.training_batch(batch_size, generator)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(torch, device, compute_dtype):
            logits = model(batch["inputs"], batch["stages"], batch["source"], mask)
            loss = functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                batch["targets"].reshape(-1),
            )
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
    _sync(torch, device)
    generator.manual_seed(int(training["seed"]))

    logs: list[dict[str, Any]] = []
    step = 0
    elapsed = 0.0
    started = time.monotonic()
    interval = int(training["synchronization_interval_steps"])
    budget = training["budget"]
    while True:
        progress = (
            min(1.0, elapsed / float(budget["value"]))
            if budget["kind"] == "wall-seconds"
            else min(1.0, step / float(budget["value"]))
        )
        learning_rate = _schedule(config, progress)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        batch = data.training_batch(batch_size, generator)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(torch, device, compute_dtype):
            logits = model(batch["inputs"], batch["stages"], batch["source"], mask)
            loss = functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                batch["targets"].reshape(-1),
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["optimization"]["gradient_norm"])
        )
        optimizer.step()
        step += 1
        if step % interval == 0 or budget["kind"] == "steps":
            _sync(torch, device)
            elapsed = time.monotonic() - started
            record = {
                "step": step,
                "elapsed_seconds": elapsed,
                "loss_nats_per_token": float(loss.detach()),
                "loss_bits_per_token": float(loss.detach()) / math.log(2.0),
                "gradient_norm": float(grad_norm.detach()),
                "learning_rate": learning_rate,
                "tokens_per_second": (
                    step * batch_size * data.context / max(elapsed, np.finfo(float).eps)
                ),
            }
            logs.append(record)
            print(json.dumps({"training": record}, sort_keys=True), flush=True)
            if _budget_complete(budget, step, elapsed):
                break
    return logs, elapsed, step


def evaluate(
    runtime: dict[str, Any],
    model: Any,
    mask: Any,
    data: DeviceData,
    corpus: Corpus,
    config: dict[str, Any],
    device: str,
    compute_dtype: Any,
) -> tuple[dict[str, Any], np.ndarray]:
    torch = runtime["torch"]
    functional = runtime["functional"]
    evaluation = config["evaluation"]
    windows = evaluation_windows(
        corpus.validation,
        data.context,
        int(evaluation["scored_tokens_per_window"]),
    )
    if evaluation["coverage"] == "window-limit":
        windows = windows[: int(evaluation["window_limit"])]
    elif evaluation["coverage"] != "complete":
        raise MouseGptProbeError(f"unknown evaluation coverage {evaluation['coverage']!r}")
    batch_size = int(evaluation["batch_size"])
    stage_nll = np.zeros(corpus.stage_count, dtype=np.float64)
    stage_correct = np.zeros(corpus.stage_count, dtype=np.int64)
    stage_count = np.zeros(corpus.stage_count, dtype=np.int64)
    predictions = np.full_like(corpus.validation.codes, -1, dtype=np.int64)
    flat_predictions = predictions.reshape(-1)

    # DFT deliberately reserves no-grad eval() for a captured whole-model serving
    # program. This is a trainer-side teacher-forced pass; keep its autograd
    # reference program selected and detach each batch before metric reduction.
    model.train()
    started = time.monotonic()
    for begin in range(0, len(windows), batch_size):
        batch = data.evaluation_batch(windows[begin : begin + batch_size], batch_size)
        with _autocast(torch, device, compute_dtype):
            logits = model(batch["inputs"], batch["stages"], batch["source"], mask)
        logits = logits.detach()
        flat_logits = logits.float().reshape(-1, logits.shape[-1])
        flat_targets = batch["targets"].reshape(-1)
        nll = functional.cross_entropy(
            flat_logits, flat_targets, reduction="none"
        ).reshape(batch["targets"].shape)
        predicted = logits.argmax(dim=-1)
        select = batch["scored"]
        host = {
            "stage": batch["stages"][select].cpu().numpy(),
            "target": batch["targets"][select].cpu().numpy(),
            "position": batch["target_positions"][select].cpu().numpy(),
            "nll": nll[select].cpu().numpy(),
            "predicted": predicted[select].cpu().numpy(),
        }
        np.add.at(stage_nll, host["stage"], host["nll"])
        np.add.at(stage_count, host["stage"], 1)
        np.add.at(
            stage_correct,
            host["stage"],
            (host["predicted"] == host["target"]).astype(np.int64),
        )
        flat_predictions[host["position"]] = host["predicted"]
    _sync(torch, device)
    elapsed = time.monotonic() - started
    covered = flat_predictions >= 0
    if evaluation["coverage"] == "complete" and not np.all(covered):
        raise MouseGptProbeError("complete evaluation did not score every validation token")

    stages = []
    for stage in range(corpus.stage_count):
        count = int(stage_count[stage])
        bits = float(stage_nll[stage]) / math.log(2.0) / count if count else math.nan
        accuracy = float(stage_correct[stage]) / count if count else math.nan
        stages.append(
            {
                "stage": stage,
                "tokens": count,
                "nll_bits_per_token": bits,
                "perplexity": 2.0**bits if count else math.nan,
                "top1_accuracy": accuracy,
                "top1_error": 1.0 - accuracy,
            }
        )
    summary = {
        "coverage": str(evaluation["coverage"]),
        "scored_tokens": int(covered.sum()),
        "available_tokens": len(flat_predictions),
        "wall_seconds": elapsed,
        "tokens_per_second": float(covered.sum()) / max(elapsed, np.finfo(float).eps),
        "stages": stages,
    }
    return summary, predictions


def _decode_prefix(corpus: Corpus, codes: np.ndarray, stages: int) -> np.ndarray:
    coefficients = np.zeros(
        (len(codes), len(corpus.decoder["coefficient_mean"])), dtype=np.float32
    )
    for stage in range(stages):
        coefficients += corpus.decoder["codebooks"][stage][codes[:, stage]]
    return decode_coefficients(
        coefficients * corpus.decoder["coefficient_scale"]
        + corpus.decoder["coefficient_mean"],
        corpus.decoder["link"],
        int(corpus.decoder["components"]),
        int(corpus.decoder["chunk_ticks"]),
        int(corpus.decoder["wavelet_levels"]),
    )


def prefix_frontier(
    corpus: Corpus,
    predictions: np.ndarray,
    evaluation: dict[str, Any],
    codec_report: dict[str, Any],
) -> list[dict[str, Any]]:
    if np.any(predictions < 0):
        return []
    codec_config = codec_report["config"]["value"]
    validation = ChunkCorpus(
        values=corpus.validation.target_chunks,
        stream=corpus.validation.stream,
        ordinal=corpus.validation.ordinal,
        source_state=corpus.validation.source_state,
    )
    chunk_rate = float(codec_config["sample_rate_hz"]) / int(codec_config["chunk_ticks"])
    baseline_stages = codec_report["token_prediction_baseline"]["stages"]
    frontier = []
    cumulative_gpt_bits = 0.0
    cumulative_bigram_bits = 0.0
    for prefix in range(1, corpus.stage_count + 1):
        stage_metric = evaluation["stages"][prefix - 1]
        cumulative_gpt_bits += float(stage_metric["nll_bits_per_token"])
        cumulative_bigram_bits += float(
            baseline_stages[prefix - 1]["previous_token_bits_per_token"]
        )
        exact = np.all(
            predictions[:, :prefix] == corpus.validation.codes[:, :prefix], axis=1
        )
        decoded = _decode_prefix(corpus, predictions, prefix)
        frontier.append(
            {
                "stages": prefix,
                "oracle_codec": codec_report["rate_distortion"][prefix - 1],
                "gpt": {
                    "teacher_forced_bits_per_chunk": cumulative_gpt_bits,
                    "teacher_forced_bits_per_second": cumulative_gpt_bits * chunk_rate,
                    "previous_same_stage_bigram_bits_per_chunk": cumulative_bigram_bits,
                    "previous_same_stage_bigram_bits_per_second": (
                        cumulative_bigram_bits * chunk_rate
                    ),
                    "mean_stage_top1_error": float(
                        np.mean(
                            [
                                metric["top1_error"]
                                for metric in evaluation["stages"][:prefix]
                            ]
                        )
                    ),
                    "prefix_exact_chunk_accuracy": float(exact.mean()),
                    "top1_reconstruction": reconstruction_report(
                        validation, decoded, codec_config
                    ),
                },
            }
        )
    return frontier


def _serializable_architecture(architecture: dict[str, Any]) -> dict[str, Any]:
    transformer = architecture["transformer"]
    return {
        "parameters": int(architecture["parameters"]),
        "bos_token_id": int(architecture["bos_token_id"]),
        "attention_operation": str(architecture["attention_operation"]),
        "hidden_dim": int(transformer.hidden_dim),
        "num_layers": int(transformer.num_layers),
        "num_heads": int(transformer.num_heads),
        "head_dim": int(transformer.head_dim),
        "context_tokens": int(transformer.ctx_len),
        "attention_window_tokens": int(transformer.window_size),
        "ffn_dim": int(transformer.ffn.ffn_dim),
        "model_execution_mode": str(transformer.ffn.model_execution_mode),
    }


def run(
    config_path: Path,
    corpus_path: Path,
    codec_report_path: Path,
    output: Path,
) -> dict[str, Any]:
    started = time.monotonic()
    config = _load_json(config_path)
    if config.get("schema") != CONFIG_SCHEMA:
        raise MouseGptProbeError("unsupported GPT probe configuration schema")
    codec_report = _load_json(codec_report_path)
    corpus = load_corpus(corpus_path)
    runtime = _runtime_imports()
    torch = runtime["torch"]
    execution = config["execution"]
    device = _device_name(torch, [str(value) for value in execution["device_priority"]])
    compute_dtype = _dtype(torch, str(execution["compute_dtype"]))
    seed = int(config["training"]["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision(str(execution["float32_matmul_precision"]))

    state_mean, state_scale = _normalize_source(
        corpus, float(config["conditioning"]["minimum_state_scale"])
    )
    model, mask, architecture = _model_and_mask(runtime, config, corpus, device)
    data = DeviceData(
        torch,
        corpus,
        device,
        int(config["model"]["context_tokens"]),
        state_mean,
        state_scale,
    )
    training_log, training_seconds, steps = train(
        runtime, model, mask, data, config, device, compute_dtype
    )
    evaluation, predictions = evaluate(
        runtime, model, mask, data, corpus, config, device, compute_dtype
    )
    frontier = prefix_frontier(corpus, predictions, evaluation, codec_report)

    output.mkdir(parents=True, exist_ok=True)
    predictions_path = output / "validation-predictions.npz"
    np.savez_compressed(
        predictions_path,
        schema=np.asarray("iji.hci128-mouse-gpt-predictions/v1"),
        predicted_codes=predictions,
        reference_codes=corpus.validation.codes,
    )
    checkpoint_path = output / "model.pt"
    if bool(config["artifacts"]["save_checkpoint"]):
        temporary = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp-{os.getpid()}")
        try:
            torch.save(model.state_dict(), temporary)
            os.replace(temporary, checkpoint_path)
        finally:
            temporary.unlink(missing_ok=True)

    device_record: dict[str, Any] = {"type": device}
    if device == "cuda":
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        device_record.update(
            {
                "name": properties.name,
                "compute_capability": [properties.major, properties.minor],
                "memory_bytes": properties.total_memory,
                "cuda_runtime": torch.version.cuda,
            }
        )
    elif device == "mps":
        device_record["name"] = "Apple Metal Performance Shaders"
    else:
        device_record["name"] = platform.processor()

    report = {
        "schema": REPORT_SCHEMA,
        "config": {
            "path": str(config_path.resolve()),
            "sha256": _sha256(config_path),
            "value": config,
        },
        "inputs": {
            "token_corpus": {
                "path": str(corpus_path.resolve()),
                "sha256": _sha256(corpus_path),
            },
            "codec_report": {
                "path": str(codec_report_path.resolve()),
                "sha256": _sha256(codec_report_path),
            },
        },
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device_record,
        },
        "corpus": {
            "train_tokens": len(corpus.train.tokens),
            "validation_tokens": len(corpus.validation.tokens),
            "train_sequences": len(corpus.train.sequence_offsets) - 1,
            "validation_sequences": len(corpus.validation.sequence_offsets) - 1,
            "stages": corpus.stage_count,
            "stage_vocabulary_offsets": corpus.stage_offsets.tolist(),
            **corpus.metadata,
        },
        "conditioning": {
            "semantics": (
                "prior ground-truth codec tokens and causal source state at the "
                "start of each target chunk; no image stream"
            ),
            "source_state_mean": state_mean.tolist(),
            "source_state_scale": state_scale.tolist(),
        },
        "architecture": _serializable_architecture(architecture),
        "training": {
            "steps": steps,
            "wall_seconds": training_seconds,
            "tokens": steps
            * int(config["training"]["batch_size"])
            * int(config["model"]["context_tokens"]),
            "log": training_log,
        },
        "evaluation": evaluation,
        "prefix_frontier": frontier,
        "artifacts": {
            "predictions": {
                "path": str(predictions_path.resolve()),
                "sha256": _sha256(predictions_path),
            },
            "checkpoint": (
                {
                    "path": str(checkpoint_path.resolve()),
                    "sha256": _sha256(checkpoint_path),
                }
                if checkpoint_path.exists()
                else None
            ),
        },
        "wall_seconds": time.monotonic() - started,
    }
    _atomic_json(output / "report.json", report)
    return report


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--codec-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    arguments = _arguments(argv)
    report = run(
        arguments.config,
        arguments.corpus,
        arguments.codec_report,
        arguments.output,
    )
    print(
        json.dumps(
            {
                "report": str((arguments.output / "report.json").resolve()),
                "steps": report["training"]["steps"],
                "training_seconds": report["training"]["wall_seconds"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
