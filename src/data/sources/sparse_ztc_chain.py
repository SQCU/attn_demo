"""Configured coefficient-native source for extreme sparse ZTC images."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_ztc_example import sparse_ztc_chain_image
from src.data.sparse_coefficient_rejection_kernels import (
    RejectionFamilyConfiguration,
    draw_rejection_operands,
)


class StagedSparseZTCChainBatch:
    def __init__(
        self,
        slot_index: int,
        sample_ids: torch.Tensor,
        document_count: int,
    ) -> None:
        self.slot_index = slot_index
        self.sample_ids = sample_ids
        self.document_count = document_count
        self.coefficients: object | None = None


class _SparseZTCChainSlot:
    def __init__(
        self,
        *,
        sample_ids: torch.Tensor,
        device_sample_ids: torch.Tensor,
        completion: torch.cuda.Event,
        reuse: torch.cuda.Event,
    ) -> None:
        self.sample_ids = sample_ids
        self.device_sample_ids = device_sample_ids
        self.completion = completion
        self.reuse = reuse
        self.acquired = False


class SparseZTCChainSource:
    """Two-slot device producer whose storage follows retained tree rows only."""

    def __init__(
        self,
        *,
        device: torch.device,
        stream: torch.cuda.Stream,
        slots: tuple[_SparseZTCChainSlot, _SparseZTCChainSlot],
        stages: tuple[
            StagedSparseZTCChainBatch, StagedSparseZTCChainBatch
        ],
        next_slot: int,
        edge_power: int,
        coarsest_power: int,
        channels: int,
        cells_per_brick: int,
        rejection_family: RejectionFamilyConfiguration,
    ) -> None:
        self.device = device
        self.stream = stream
        self.slots = slots
        self.stages = stages
        self.next_slot = next_slot
        self.edge_power = edge_power
        self.coarsest_power = coarsest_power
        self.channels = channels
        self.cells_per_brick = cells_per_brick
        self.rejection_family = rejection_family
        self.maximum_public_metadata_rows_per_document = 0

    def acquire_batch(
        self, document_count: int
    ) -> tuple[SparseZTCChainSource, StagedSparseZTCChainBatch]:
        index = self.next_slot
        slot = self.slots[index]
        if slot.acquired:
            self.stream.wait_event(slot.reuse)
        if document_count > slot.sample_ids.shape[0]:
            slot.sample_ids = torch.empty(
                document_count,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            slot.device_sample_ids = torch.empty(
                document_count, dtype=torch.int64, device=self.device
            )
        slot.acquired = True
        self.next_slot = (index + 1) % 2
        staged = self.stages[index]
        staged.sample_ids = slot.sample_ids[:document_count]
        staged.document_count = document_count
        staged.coefficients = None
        return self, staged

    def stage_batch(
        self,
        staged: StagedSparseZTCChainBatch,
        maximum_scale_count: int,
    ) -> tuple[SparseZTCChainSource, StagedSparseZTCChainBatch]:
        full_scale_count = self.edge_power - self.coarsest_power + 1
        if maximum_scale_count != full_scale_count:
            raise ValueError(
                "the extreme-chain source is an exact full-depth operand: "
                f"requested {maximum_scale_count} scales for a "
                f"{full_scale_count}-scale image"
            )
        slot = self.slots[staged.slot_index]
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            device_sample_ids = slot.device_sample_ids[: staged.document_count]
            device_sample_ids.copy_(staged.sample_ids, non_blocking=True)
            coefficients = sparse_ztc_chain_image(
                torch.empty(0, dtype=torch.float32, device=self.device),
                edge_power=self.edge_power,
                coarsest_power=self.coarsest_power,
                document_count=staged.document_count,
                channels=self.channels,
                cells_per_brick=self.cells_per_brick,
            )
            rejection = self.rejection_family
            w_own, w_sibling, w_concentration, budget, seed = (
                draw_rejection_operands(
                    device_sample_ids,
                    sampling_seed=rejection.sampling_seed,
                    w_own_bounds=rejection.w_own_bounds,
                    w_sibling_deviation_bounds=(
                        rejection.w_sibling_deviation_bounds
                    ),
                    w_concentration_bounds=rejection.w_concentration_bounds,
                    budget_bounds=rejection.budget_bounds,
                )
            )
            staged.coefficients = coefficients._replace(
                rejection_w_own=w_own,
                rejection_w_sibling_deviation=w_sibling,
                rejection_w_concentration=w_concentration,
                rejection_budget=budget,
                rejection_tiebreak_seed=seed,
                rejection_minimum_threshold_scale=(
                    rejection.minimum_threshold_scale
                ),
                rejection_budget_minimum_scale=rejection.budget_minimum_scale,
            )
            slot.completion.record(self.stream)
        return self, staged

    def retire_batch(
        self, staged: StagedSparseZTCChainBatch
    ):
        self.slots[staged.slot_index].completion.synchronize()
        return self, staged.coefficients

    def release_batch(
        self,
        staged: StagedSparseZTCChainBatch,
        consumer_stream: torch.cuda.Stream,
    ) -> SparseZTCChainSource:
        self.slots[staged.slot_index].reuse.record(consumer_stream)
        return self

    def statistics(
        self,
        coefficients,
        document_row_counts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {}


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    rejection_configuration: RejectionFamilyConfiguration,
) -> SparseZTCChainSource:
    values = config if isinstance(config, Mapping) else vars(config)
    document_capacity = int(values["initial_document_capacity"])
    slots = tuple(
        _SparseZTCChainSlot(
            sample_ids=torch.empty(
                document_capacity,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            ),
            device_sample_ids=torch.empty(
                document_capacity, dtype=torch.int64, device=device
            ),
            completion=torch.cuda.Event(blocking=False),
            reuse=torch.cuda.Event(blocking=False),
        )
        for _ in range(2)
    )
    stages = tuple(
        StagedSparseZTCChainBatch(
            slot_index=index,
            sample_ids=slots[index].sample_ids[:0],
            document_count=0,
        )
        for index in range(2)
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    return SparseZTCChainSource(
        device=device,
        stream=stream,
        slots=slots,
        stages=stages,
        next_slot=0,
        edge_power=int(values["edge_power"]),
        coarsest_power=int(values["coarsest_power"]),
        channels=int(values["channels"]),
        cells_per_brick=serialization.cells_per_brick,
        rejection_family=rejection_configuration,
    )


__all__ = [
    "SparseZTCChainSource",
    "StagedSparseZTCChainBatch",
    "open_source",
]
