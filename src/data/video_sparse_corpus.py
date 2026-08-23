"""Open encoded-video corpus relations consumed by the direct AVC kernels."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_bitstream_aot import (
    AVC_CODEC,
    AvcParameterSetRelation,
    MatroskaVideoIndex,
    index_matroska_video,
    load_video_bitstream_artifact,
    parse_avc_parameter_sets,
)
from .video_manifest import VideoMediaRecord
from .video_packet_transport import open_video_packet_descriptors
from .video_sampling_schedule import VideoMediaCatalog, compile_video_media_catalog
from .video_serial_cuda import load_video_decode_cuda_artifact
from .video_serial_schedule import (
    VideoSerialMediaRelation,
    compile_serial_media_relation,
)


class DirectVideoCorpus(NamedTuple):
    records: tuple[VideoMediaRecord, ...]
    catalog: VideoMediaCatalog
    indices: tuple[MatroskaVideoIndex, ...]
    media: VideoSerialMediaRelation
    parameters: tuple[AvcParameterSetRelation, ...]
    device_sequence_values: tuple[torch.Tensor, ...]
    device_picture_values: tuple[torch.Tensor, ...]
    descriptors: torch.Tensor
    image_sizes: torch.Tensor
    maximum_macroblock_width: int
    maximum_macroblock_height: int


def open_direct_video_corpus(
    populations: tuple[tuple[VideoMediaRecord, ...], ...],
    device: torch.device,
) -> DirectVideoCorpus:
    """Index each serial artifact once and retain only tensor relations."""

    load_video_bitstream_artifact()
    load_video_decode_cuda_artifact()
    records = tuple(record for population in populations for record in population)
    indices = tuple(index_matroska_video(record.path) for record in records)
    if any(index.codec != AVC_CODEC for index in indices):
        raise ValueError("the direct sparse source currently admits AVC only")
    parameters = tuple(
        parse_avc_parameter_sets(index.codec_private) for index in indices
    )
    sequence_values = tuple(
        relation.sequence_values.to(device=device, non_blocking=True)
        for relation in parameters
    )
    picture_values = tuple(
        relation.picture_values.to(device=device, non_blocking=True)
        for relation in parameters
    )
    maximum_width = max(
        int(relation.sequence_values[:, 18].max()) for relation in parameters
    )
    maximum_height = max(
        int(relation.sequence_values[:, 19].max()) for relation in parameters
    )
    return DirectVideoCorpus(
        records=records,
        catalog=compile_video_media_catalog(populations),
        indices=indices,
        media=compile_serial_media_relation(indices),
        parameters=parameters,
        device_sequence_values=sequence_values,
        device_picture_values=picture_values,
        descriptors=open_video_packet_descriptors(records),
        image_sizes=torch.tensor(
            tuple((record.height, record.width) for record in records),
            dtype=torch.int64,
        ),
        maximum_macroblock_width=maximum_width,
        maximum_macroblock_height=maximum_height,
    )


__all__ = ["DirectVideoCorpus", "open_direct_video_corpus"]
