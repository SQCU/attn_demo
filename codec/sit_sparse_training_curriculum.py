"""Arrival-driven curriculum observations for sparse SIT training."""

from __future__ import annotations

from collections import deque

import torch
import torch.distributed as distributed

from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.sit_sparse_training_observations import document_scale_counts


def curriculum_observation_tensors(
    *,
    coefficients,
    model_forward,
    policy_operands,
    losses,
    documents: int,
    world_size: int,
    synchronize_ranks: bool,
):
    ground_truth_counts = document_scale_counts(
        coefficients.scale_document_offsets
    )
    a_counts = document_scale_counts(
        model_forward.a_route.scale_document_offsets
    )
    b_counts = document_scale_counts(
        model_forward.b_route.scale_document_offsets
    )
    a_authored = policy_operands.a_estimator_selections[:documents].to(
        torch.int64
    )
    b_authored = policy_operands.b_estimator_selections[:documents].to(
        torch.int64
    )
    a_authored_scales = a_authored[:, None]
    b_authored_scales = b_authored[:, None]
    route_tokens_by_document = (
        model_forward.sparsity_operand.token_document_offsets.diff()
    )
    metadata_tokens_by_document = (
        model_forward.encoding.metadata_document_offsets.diff()
    )
    values = (
        ("a_ground_truth_nll", losses.a_target_nll.detach()),
        ("b_ground_truth_nll", losses.b_route_nll.detach()),
        ("a_estimator_documents", a_authored.sum().reshape(1)),
        ("b_estimator_documents", b_authored.sum().reshape(1)),
        ("a_ground_truth_rows", ground_truth_counts * a_authored_scales),
        (
            "a_ground_truth_capacities",
            coefficients.scale_capacities * a_authored_scales,
        ),
        ("b_ground_truth_rows", a_counts * b_authored_scales),
        (
            "b_ground_truth_capacities",
            coefficients.scale_capacities * b_authored_scales,
        ),
        ("a_sampled_rows", a_counts * a_authored_scales),
        ("b_sampled_rows", b_counts * b_authored_scales),
        ("public_route_tokens", route_tokens_by_document * b_authored),
        ("metadata_tokens", metadata_tokens_by_document * b_authored),
        (
            "geometry_words",
            b_authored
            * model_forward.encoding.geometry_word_count
            // max(documents, 1),
        ),
    )
    control_world_size = world_size if synchronize_ranks else 1
    if control_world_size == 1:
        return values, documents

    reduced = list(values)
    distributed.all_reduce(reduced[0][1])
    distributed.all_reduce(reduced[1][1])
    reduced[0][1].div_(control_world_size)
    reduced[1][1].div_(control_world_size)
    for index in range(2, len(reduced)):
        name, value = reduced[index]
        contiguous = value.contiguous()
        gathered = contiguous.new_empty(
            (contiguous.shape[0] * control_world_size, *contiguous.shape[1:])
        )
        distributed.all_gather_into_tensor(gathered, contiguous)
        reduced[index] = (name, gathered)
    return tuple(reduced), documents * control_world_size


class SparseCurriculumController:
    """Own nonblocking device observations and host curriculum updates."""

    __slots__ = (
        "_curriculum",
        "_pending",
        "_publisher",
        "_state",
        "_training",
        "latest",
    )

    def __init__(self, *, device, dtype, training, state, curriculum) -> None:
        self._publisher = CudaNamedTensorArrivalPublisher(device, dtype)
        self._pending = deque()
        self._training = training
        self._state = state
        self._curriculum = curriculum
        self.latest = None

    def enqueue(self, values, *, documents: int, scales: int) -> bool:
        arrival = self._publisher.publish(values)
        if arrival is None:
            self.drain_ready()
            arrival = self._publisher.publish(values)
        if arrival is None:
            return False
        self._pending.append((arrival, documents, scales))
        return True

    def _apply(self, values, documents: int, scales: int) -> None:
        ema_weight = float(self._training["route_nll_ema_new_weight"])
        self._state["a_ground_truth_nll_ema"] = (
            (1.0 - ema_weight)
            * float(self._state["a_ground_truth_nll_ema"])
            + ema_weight * values["a_ground_truth_nll"][0]
        )
        self._state["b_ground_truth_nll_ema"] = (
            (1.0 - ema_weight)
            * float(self._state["b_ground_truth_nll_ema"])
            + ema_weight * values["b_ground_truth_nll"][0]
        )
        if scales != self._curriculum.active_scale_count:
            self.latest = {
                "stale_observation_scale_count": scales,
                "active_scale_count": self._curriculum.active_scale_count,
                "admitted_next_scale": False,
            }
            return

        a_observations = sum(
            int(value) for value in values["a_estimator_documents"]
        )
        b_observations = sum(
            int(value) for value in values["b_estimator_documents"]
        )
        if a_observations == 0 or b_observations == 0:
            self.latest = {
                "active_scale_count": self._curriculum.active_scale_count,
                "a_estimator_authored_documents": a_observations,
                "b_estimator_authored_documents": b_observations,
                "admitted_next_scale": False,
                "reason": "awaiting estimator-authored A and B routes",
            }
            return

        def matrix(name):
            flat = values[name]
            return tuple(
                tuple(
                    int(flat[document * scales + scale])
                    for scale in range(scales)
                )
                for document in range(documents)
            )

        self.latest = self._curriculum.observe_sparse_multilod(
            document_scale_a_ground_truth_rows=matrix("a_ground_truth_rows"),
            document_scale_a_capacities=matrix("a_ground_truth_capacities"),
            document_scale_a_sampled_rows=matrix("a_sampled_rows"),
            document_scale_b_ground_truth_rows=matrix("b_ground_truth_rows"),
            document_scale_b_capacities=matrix("b_ground_truth_capacities"),
            document_scale_b_sampled_rows=matrix("b_sampled_rows"),
            public_route_tokens_per_document=tuple(
                int(value) for value in values["public_route_tokens"]
            ),
            semantic_metadata_tokens_per_document=tuple(
                int(value) for value in values["metadata_tokens"]
            ),
            geometry_words_per_document=tuple(
                int(value) for value in values["geometry_words"]
            ),
            a_observation_count=a_observations,
            b_observation_count=b_observations,
        )
        self._state["resolution_curriculum"] = self._curriculum.state_dict()

    def drain_ready(self) -> None:
        while self._pending:
            arrival, documents, scales = self._pending[0]
            polled = arrival.consume_if_ready(
                lambda values: (values, documents, scales)
            )
            if not polled.arrived:
                return
            self._pending.popleft()
            values, arrived_documents, arrived_scales = polled.value
            self._apply(values, arrived_documents, arrived_scales)

    def finish(self) -> None:
        while self._pending:
            arrival, documents, scales = self._pending.popleft()
            values = arrival.wait_consume(lambda arrived: arrived)
            self._apply(values, documents, scales)


__all__ = [
    "SparseCurriculumController",
    "curriculum_observation_tensors",
]
