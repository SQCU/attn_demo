"""Settle one AVC program's counted storage before sample publication."""

from __future__ import annotations

import torch

from .video_serial_cuda import AvcMacroblockPublicationOperand
from .video_serial_ring import (
    AvcSerialProgramRing,
    avc_serial_lowering_receipt,
    avc_serial_slot_properties_contain,
    replace_avc_serial_program_ring_slot,
)
from .video_source_plan import DirectVideoResidentGroup
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_resident_execution import (
    VideoResidentProgramGroup,
    stage_video_resident_program_group,
)


def _capacity_status(metadata_status: int, entropy_status: int) -> bool:
    if metadata_status not in (0, 1, 2, 3):
        raise RuntimeError(
            "AVC prediction metadata lowering failed with status "
            f"{metadata_status}"
        )
    if entropy_status not in (0, -10, -20):
        raise RuntimeError(
            f"AVC entropy lowering failed with status {entropy_status}"
        )
    return metadata_status != 0 or entropy_status != 0


def settle_video_resident_program_storage(
    group: DirectVideoResidentGroup,
    *,
    ring: AvcSerialProgramRing,
    corpus: DirectVideoCorpus,
    descriptors: torch.Tensor,
    stream: torch.cuda.Stream,
    ring_slot: int,
    publication: AvcMacroblockPublicationOperand,
) -> tuple[VideoResidentProgramGroup, AvcSerialProgramRing]:
    """Stage, exactly grow if exhausted, and replay one identical lowering."""

    physical = ring_slot % len(ring.slots)
    resident, ring = stage_video_resident_program_group(
        group,
        ring=ring,
        corpus=corpus,
        descriptors=descriptors,
        stream=stream,
        ring_slot=physical,
        publication=publication,
    )
    receipt = avc_serial_lowering_receipt(ring, resident.staged_program)
    requires_growth = _capacity_status(
        receipt.metadata_status, receipt.entropy_status
    ) or not avc_serial_slot_properties_contain(
        ring.slots[physical].properties, receipt.required
    )
    if not requires_growth:
        return resident, ring

    ring = replace_avc_serial_program_ring_slot(
        ring,
        publication.publish_all,
        physical,
        properties=receipt.required,
        maximum_macroblock_width=corpus.maximum_macroblock_width,
        topology_macroblocks_per_packet=(
            corpus.maximum_macroblock_width
            * corpus.maximum_macroblock_height
        ),
    )
    resident, ring = stage_video_resident_program_group(
        group,
        ring=ring,
        corpus=corpus,
        descriptors=descriptors,
        stream=stream,
        ring_slot=physical,
        publication=publication,
    )
    replay = avc_serial_lowering_receipt(ring, resident.staged_program)
    if _capacity_status(replay.metadata_status, replay.entropy_status):
        raise RuntimeError(
            "exactly sized AVC lowering replay exhausted its storage"
        )
    if not avc_serial_slot_properties_contain(
        ring.slots[physical].properties, replay.required
    ):
        raise RuntimeError(
            "AVC lowering exposed additional storage demand after its exact "
            "replay"
        )
    return resident, ring


__all__ = ["settle_video_resident_program_storage"]
