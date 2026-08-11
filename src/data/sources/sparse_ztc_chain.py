"""Configured coefficient-native source for extreme sparse ZTC images."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_ztc_example import sparse_ztc_chain_image


@dataclass(slots=True)
class StagedSparseZTCChainBatch:
    slot_index: int
    sample_ids: torch.Tensor
    document_count: int
    coefficients: object | None = None


@dataclass(slots=True)
class _SparseZTCChainSlot:
    sample_ids: torch.Tensor
    completion: torch.cuda.Event
    reuse: torch.cuda.Event
    acquired: bool = False


@dataclass(slots=True)
class SparseZTCChainSource:
    """Two-slot device producer whose storage follows retained tree rows only."""

    device: torch.device
    stream: torch.cuda.Stream
    slots: tuple[_SparseZTCChainSlot, _SparseZTCChainSlot]
    stages: tuple[StagedSparseZTCChainBatch, StagedSparseZTCChainBatch]
    next_slot: int
    edge_power: int
    coarsest_power: int
    channels: int
    cells_per_brick: int

    def acquire_batch(
        self, document_count: int
    ) -> StagedSparseZTCChainBatch:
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
        slot.acquired = True
        self.next_slot = (index + 1) % 2
        staged = self.stages[index]
        staged.sample_ids = slot.sample_ids[:document_count]
        staged.document_count = document_count
        staged.coefficients = None
        return staged

    def stage_batch(
        self,
        staged: StagedSparseZTCChainBatch,
        maximum_scale_count: int,
        *,
        depth_step_probability: float | None = None,
        epsilon_anchor_probability: float | None = None,
        source_member_weights: tuple[float, ...] | None = None,
    ) -> None:
        full_scale_count = self.edge_power - self.coarsest_power + 1
        if maximum_scale_count != full_scale_count:
            raise ValueError(
                "the extreme-chain source is an exact full-depth operand: "
                f"requested {maximum_scale_count} scales for a "
                f"{full_scale_count}-scale image"
            )
        slot = self.slots[staged.slot_index]
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            staged.coefficients = sparse_ztc_chain_image(
                torch.empty(0, dtype=torch.float32, device=self.device),
                edge_power=self.edge_power,
                coarsest_power=self.coarsest_power,
                document_count=staged.document_count,
                channels=self.channels,
                cells_per_brick=self.cells_per_brick,
            )
            slot.completion.record(self.stream)

    def retire_batch(
        self, staged: StagedSparseZTCChainBatch
    ):
        self.slots[staged.slot_index].completion.synchronize()
        return staged.coefficients

    def release_batch(
        self,
        staged: StagedSparseZTCChainBatch,
        consumer_stream: torch.cuda.Stream,
    ) -> None:
        self.slots[staged.slot_index].reuse.record(consumer_stream)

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
    )


__all__ = [
    "SparseZTCChainSource",
    "StagedSparseZTCChainBatch",
    "open_source",
]
