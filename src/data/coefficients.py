"""Typed storage for packed coarse-to-fine Morton coefficient documents."""

from dataclasses import dataclass
import math

import torch

from src.data.morton import plane_order
import wavelets


@dataclass(frozen=True)
class CoefficientLayout:
    """Public geometry required to interpret one coefficient document.

    ``height`` and ``width`` describe the sampled continuous field and the
    critically sampled coefficient count. They do not type ``bricks`` as a
    raster: the physical axis is Morton rank in a packed Mallat plane.
    """

    height: int
    width: int
    channels: int
    levels: int
    cells_per_brick: int

    @property
    def coefficient_count(self) -> int:
        return self.height * self.width

    @property
    def brick_count(self) -> int:
        return -(-self.coefficient_count // self.cells_per_brick)

    @property
    def brick_width(self) -> int:
        return self.channels * self.cells_per_brick


@dataclass(frozen=True)
class CoefficientDocument:
    """One model-ready coefficient document."""

    bricks: torch.Tensor
    layout: CoefficientLayout
    source_parameters: object


@dataclass(frozen=True)
class CoefficientGeometry:
    """Public framing required to decode packed coefficient documents.

    The geometry contains no sampled field values and no source parameters.
    It is therefore the complete non-token input admitted at the decoder
    boundary.
    """

    document_offsets: torch.Tensor
    layouts: tuple[CoefficientLayout, ...]
    layout_coordinates: torch.Tensor

    @property
    def document_count(self) -> int:
        return len(self.layouts)

    @property
    def brick_count(self) -> int:
        return sum(layout.brick_count for layout in self.layouts)

    def materialize(self, bricks: torch.Tensor) -> "CoefficientBatch":
        return CoefficientBatch(
            bricks=bricks,
            geometry=self,
            source_parameters=(None,) * self.document_count,
        )


@dataclass(frozen=True)
class CoefficientBatch:
    """A heterogeneous training pack with no padded document axis.

    ``bricks`` is the concatenation of complete Morton coefficient documents.
    ``document_offsets`` names their half-open spans exactly as ``cu_seqlens``
    does for packed attention.  Resolution and aspect ratio therefore change
    only an individual span's length; they never determine which documents may
    share an optimization batch.

    Local Morton rank is ``brick_index - document_offsets[document]``.  It is
    deliberately not stored as a second per-brick tensor.
    """

    bricks: torch.Tensor
    geometry: CoefficientGeometry
    source_parameters: tuple[object, ...]

    @property
    def document_count(self) -> int:
        return self.geometry.document_count

    @property
    def document_offsets(self) -> torch.Tensor:
        return self.geometry.document_offsets

    @property
    def layouts(self) -> tuple[CoefficientLayout, ...]:
        return self.geometry.layouts

    @property
    def layout_coordinates(self) -> torch.Tensor:
        return self.geometry.layout_coordinates

    def document(self, index: int) -> CoefficientDocument:
        start = sum(layout.brick_count for layout in self.layouts[:index])
        layout = self.layouts[index]
        stop = start + layout.brick_count
        return CoefficientDocument(
            bricks=self.bricks[start:stop],
            layout=layout,
            source_parameters=self.source_parameters[index],
        )

    def slice(self, start: int, stop: int) -> "CoefficientBatch":
        return pack_documents(
            tuple(self.document(index) for index in range(start, stop))
        )


@dataclass(frozen=True)
class EncoderCoefficientStream:
    """Causal Morton prefixes explored by the encoder.

    ``document_offsets`` delimit only prefix rows presented to the encoder.
    Complete decoder geometry remains outside this type. Increasing a field's
    declared resolution therefore changes only shared layout coordinates after
    the configured context maximum has been reached.
    """

    bricks: torch.Tensor
    document_offsets: torch.Tensor
    layout_coordinates: torch.Tensor
    explored_block_counts: tuple[int, ...]

    @property
    def document_count(self) -> int:
        return len(self.explored_block_counts)


@dataclass(frozen=True)
class CoefficientExecutionCapacity:
    """Fixed decoder workspace framing with a ragged packed readback map."""

    document_offsets: torch.Tensor
    document_counts: torch.Tensor
    packed_indices: torch.Tensor
    brick_capacity: int


def pack_documents(
    documents: tuple[CoefficientDocument, ...],
) -> CoefficientBatch:
    """Concatenate unrelated document lengths into one packed training unit."""

    offsets = [0]
    for document in documents:
        offsets.append(offsets[-1] + document.layout.brick_count)
    device = documents[0].bricks.device
    layouts = tuple(document.layout for document in documents)
    return CoefficientBatch(
        bricks=torch.cat(tuple(document.bricks for document in documents)),
        geometry=CoefficientGeometry(
            document_offsets=torch.tensor(
                offsets,
                dtype=torch.int32,
                device=device,
            ),
            layouts=layouts,
            layout_coordinates=torch.tensor(
                tuple(
                    (
                        math.log2(layout.height),
                        math.log2(layout.width),
                        math.log2(layout.channels),
                        float(layout.levels),
                        math.log2(layout.cells_per_brick),
                    )
                    for layout in layouts
                ),
                dtype=torch.float32,
                device=device,
            ),
        ),
        source_parameters=tuple(
            document.source_parameters for document in documents
        ),
    )


def pack_encoder_morton_prefixes(
    coefficients: CoefficientBatch,
    maximum_blocks: int,
) -> EncoderCoefficientStream:
    """Pack at most ``maximum_blocks`` leading Morton blocks per document.

    Selection is value-blind and strictly prefix-causal. No suffix block is
    embedded, routed, padded, or materialized in the encoder stream.
    """

    prefixes = []
    explored_counts = []
    stream_offsets = [0]
    source_offset = 0
    for layout in coefficients.layouts:
        explored_count = min(maximum_blocks, layout.brick_count)
        prefixes.append(
            coefficients.bricks[
                source_offset : source_offset + explored_count
            ]
        )
        explored_counts.append(explored_count)
        stream_offsets.append(stream_offsets[-1] + explored_count)
        source_offset += layout.brick_count
    return EncoderCoefficientStream(
        bricks=torch.cat(tuple(prefixes)),
        document_offsets=torch.tensor(
            stream_offsets,
            dtype=torch.int32,
            device=coefficients.bricks.device,
        ),
        layout_coordinates=coefficients.layout_coordinates,
        explored_block_counts=tuple(explored_counts),
    )


def coefficient_execution_capacity(
    coefficients: CoefficientBatch,
    per_document_brick_capacity: int,
) -> CoefficientExecutionCapacity:
    """Map ragged coefficient rows into fixed per-document kernel storage."""

    document_count = coefficients.document_offsets.shape[0] - 1
    document_counts = (
        coefficients.document_offsets[1:]
        - coefficients.document_offsets[:-1]
    )
    capacity_offsets = torch.arange(
        document_count + 1,
        dtype=torch.int32,
        device=coefficients.bricks.device,
    ) * per_document_brick_capacity
    packed_document_ids = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=coefficients.bricks.device,
        ),
        document_counts,
        output_size=coefficients.bricks.shape[0],
    )
    packed_positions = (
        torch.arange(
            coefficients.bricks.shape[0],
            dtype=torch.int64,
            device=coefficients.bricks.device,
        )
        - coefficients.document_offsets[:-1][packed_document_ids]
    )
    packed_indices = (
        packed_document_ids * per_document_brick_capacity
        + packed_positions
    )
    return CoefficientExecutionCapacity(
        document_offsets=capacity_offsets,
        document_counts=document_counts,
        packed_indices=packed_indices,
        brick_capacity=document_count * per_document_brick_capacity,
    )


def pack_subbands(
    bands: wavelets.Subbands,
    layout: CoefficientLayout,
) -> torch.Tensor:
    """Pack CDF 9/7 subbands into Morton-ranked coefficient bricks."""

    plane = wavelets.to_mallat(bands)
    lead = plane.shape[:-3]
    order, _ = plane_order(
        layout.height,
        layout.width,
        plane.device,
    )
    sequence = plane.reshape(
        *lead,
        layout.channels,
        layout.coefficient_count,
    )[..., order]
    padded_count = layout.brick_count * layout.cells_per_brick
    padding = padded_count - layout.coefficient_count
    if padding:
        sequence = torch.cat(
            (
                sequence,
                sequence.new_zeros(*lead, layout.channels, padding),
            ),
            dim=-1,
        )
    return sequence.reshape(
        *lead,
        layout.channels,
        layout.brick_count,
        layout.cells_per_brick,
    ).movedim(-2, -3).reshape(
        *lead,
        layout.brick_count,
        layout.brick_width,
    )


def unpack_subbands(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> wavelets.Subbands:
    """Recover the CDF 9/7 subband view without synthesizing a sample grid."""

    lead = bricks.shape[:-2]
    _, inverse = plane_order(
        layout.height,
        layout.width,
        bricks.device,
    )
    sequence = bricks.reshape(
        *lead,
        layout.brick_count,
        layout.channels,
        layout.cells_per_brick,
    ).movedim(-3, -2).reshape(
        *lead,
        layout.channels,
        layout.brick_count * layout.cells_per_brick,
    )
    plane = sequence[..., : layout.coefficient_count][..., inverse].reshape(
        *lead,
        layout.channels,
        layout.height,
        layout.width,
    )
    return wavelets.from_mallat(
        plane,
        layout.levels,
        shape=(layout.height, layout.width),
    )
