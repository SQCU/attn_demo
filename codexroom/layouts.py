import dataclasses

import torch

import mortcoder

from .masks import PAD_DOC
from .randomizers import TrainingDraws


BOS_MAP = -1
PAD_MAP = -2


def _pad(x, block, value, *, at_least_one=False):
    tail = (-int(x.shape[0])) % int(block)
    if at_least_one and x.shape[0] == 0:
        tail = int(block)
    if tail == 0:
        return x
    fill = torch.full(
        (tail,) + tuple(x.shape[1:]),
        value,
        dtype=x.dtype,
        device=x.device,
    )
    return torch.cat([x, fill], dim=0)


def _cat(parts, *, device, dtype=torch.int64):
    if parts:
        return torch.cat(parts, dim=0)
    return torch.empty(0, dtype=dtype, device=device)


def _tree_levels(total_bricks, k):
    branch = 1 << k
    capacity = 1
    levels = 0
    while capacity < max(1, int(total_bricks)):
        capacity *= branch
        levels += 1
    return max(1, levels)


@dataclasses.dataclass(frozen=True)
class PackedFields:
    x: torch.Tensor
    ordinals: torch.Tensor
    tree_levels: torch.Tensor
    doc_ids: torch.Tensor
    lengths: tuple
    offsets: tuple
    total_bricks: tuple
    real_count: int
    k: int
    block: int

    @property
    def num_documents(self):
        return len(self.lengths)


def pack_fields(fields, spec):
    """Concatenate SparseField brick streams and add only a final block-multiple tail."""
    fields = tuple(fields)
    if not fields:
        raise ValueError("at least one SparseField is required")
    k = int(fields[0].k)
    if k not in mortcoder.K_SUPPORTED:
        raise ValueError(f"k={k} unsupported; expected {mortcoder.K_SUPPORTED}")
    if any(int(field.k) != k for field in fields):
        raise ValueError("all fields in one packed batch must have the same dimension")

    device = fields[0].bricks.device
    dtype = fields[0].bricks.dtype
    width = int(spec.width.brick)
    x_parts = []
    ordinal_parts = []
    level_parts = []
    doc_parts = []
    lengths = []
    totals = []

    for document, field in enumerate(fields):
        if field.bricks.device != device or field.bricks.dtype != dtype:
            raise ValueError("all packed fields must share device and dtype")
        brick_width = 1
        for extent in field.bricks.shape[1:]:
            brick_width *= int(extent)
        if brick_width != width:
            raise ValueError(
                f"brick has {brick_width} coefficients, config width.brick is {width}")
        flat = field.bricks.reshape(field.bricks.shape[0], brick_width)
        ordinals = field.ordinals.to(device=device, dtype=torch.int64)
        if ordinals.numel() != flat.shape[0]:
            raise ValueError("SparseField ordinals and bricks have different lengths")
        if bool((ordinals < 0).any()):
            raise ValueError("SparseField ordinals must be non-negative")
        if ordinals.numel() > 1 and bool((ordinals[1:] <= ordinals[:-1]).any()):
            raise ValueError("SparseField ordinals must be strictly increasing")
        count = int(flat.shape[0])
        if int(field.total_bricks) < count:
            raise ValueError("SparseField stores more bricks than total_bricks")
        if ordinals.numel() and int(ordinals[-1]) >= int(field.total_bricks):
            raise ValueError("SparseField ordinal lies outside total_bricks")

        level = _tree_levels(field.total_bricks, k)
        x_parts.append(flat)
        ordinal_parts.append(ordinals)
        level_parts.append(torch.full(
            (count,), level, dtype=torch.int64, device=device))
        doc_parts.append(torch.full(
            (count,), document, dtype=torch.int64, device=device))
        lengths.append(count)
        totals.append(int(field.total_bricks))

    x = torch.cat(x_parts, dim=0)
    ordinals = _cat(ordinal_parts, device=device)
    levels = _cat(level_parts, device=device)
    docs = _cat(doc_parts, device=device)
    real_count = int(x.shape[0])
    block = int(spec.mask.block)
    x = _pad(x, block, 0.0, at_least_one=True)
    ordinals = _pad(ordinals, block, 0, at_least_one=True)
    levels = _pad(levels, block, 0, at_least_one=True)
    docs = _pad(docs, block, PAD_DOC, at_least_one=True)

    offsets = []
    at = 0
    for count in lengths:
        offsets.append(at)
        at += count
    return PackedFields(
        x=x,
        ordinals=ordinals,
        tree_levels=levels,
        doc_ids=docs,
        lengths=tuple(lengths),
        offsets=tuple(offsets),
        total_bricks=tuple(totals),
        real_count=real_count,
        k=k,
        block=block,
    )


@dataclasses.dataclass(frozen=True)
class CodecLayout:
    query_doc: torch.Tensor
    query_ordinal: torch.Tensor
    query_stage_count: torch.Tensor
    query_count: int
    render_z_doc: torch.Tensor
    render_z_base: torch.Tensor
    encoder_doc: torch.Tensor
    encoder_x: torch.Tensor
    encoder_ordinal: torch.Tensor
    encoder_tree_level: torch.Tensor
    encoder_target_x: torch.Tensor
    encoder_rope: torch.Tensor
    encoder_prediction_rows: torch.Tensor
    encoder_prediction_targets: torch.Tensor
    prior_doc: torch.Tensor
    prior_source_base: torch.Tensor
    prior_source_stage: torch.Tensor
    prior_target_base: torch.Tensor
    prior_target_stage: torch.Tensor
    prior_rope: torch.Tensor
    prior_prediction_rows: torch.Tensor
    prior_prediction_base: torch.Tensor
    prior_prediction_stage: torch.Tensor
    decoder_doc: torch.Tensor
    decoder_bos: torch.Tensor
    decoder_z: torch.Tensor
    decoder_x: torch.Tensor
    decoder_target_x: torch.Tensor
    decoder_rope: torch.Tensor
    decoder_prediction_rows: torch.Tensor
    decoder_prediction_targets: torch.Tensor
    z_symbol_count: int


def build_layout(packed, draws, spec):
    """Build all causal sequences and index maps before model execution."""
    if not isinstance(draws, TrainingDraws):
        raise TypeError("draws must be TrainingDraws")
    documents = packed.num_documents
    if draws.budgets.numel() != documents:
        raise ValueError("draw count does not match packed document count")
    if bool((draws.budgets < 0).any()) or bool(
            (draws.budgets > spec.codebook.tokens).any()):
        raise ValueError("token budget lies outside the configured stream")
    if bool((draws.stages < 1).any()) or bool(
            (draws.stages > spec.codebook.stages).any()):
        raise ValueError("stage count lies outside the configured residual stack")

    device = packed.x.device
    block = packed.block
    query_doc = []
    query_ordinal = []
    query_stage_count = []
    render_z_doc = []
    render_z_base = []
    encoder_doc = []
    encoder_x = []
    encoder_ordinal = []
    encoder_level = []
    encoder_target = []
    encoder_rope = []
    prior_doc = []
    prior_source_base = []
    prior_source_stage = []
    prior_target_base = []
    prior_target_stage = []
    prior_rope = []
    decoder_doc = []
    decoder_bos = []
    decoder_z = []
    decoder_x = []
    decoder_target = []
    decoder_rope = []

    query_offset = 0
    z_symbol_count = 0
    for document, (x_count, x_offset) in enumerate(
            zip(packed.lengths, packed.offsets)):
        budget = int(draws.budgets[document])
        stages = int(draws.stages[document])
        base_local = torch.arange(budget, device=device, dtype=torch.int64)
        base_global = base_local + query_offset
        x_global = torch.arange(
            x_offset, x_offset + x_count, device=device, dtype=torch.int64)
        x_ord = packed.ordinals[x_offset:x_offset + x_count]
        x_level = packed.tree_levels[x_offset:x_offset + x_count]

        query_doc.append(torch.full(
            (budget,), document, device=device, dtype=torch.int64))
        query_ordinal.append(base_local)
        query_stage_count.append(torch.full(
            (budget,), stages, device=device, dtype=torch.int64))
        render_z_doc.append(torch.full(
            (budget + 1,), document, device=device, dtype=torch.int64))
        render_z_base.append(torch.cat([
            torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
            base_global,
        ]))

        encoder_doc.append(torch.full(
            (x_count + 1,), document, device=device, dtype=torch.int64))
        encoder_x.append(torch.cat([
            torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
            x_global,
        ]))
        encoder_ordinal.append(torch.cat([
            torch.zeros(1, device=device, dtype=torch.int64),
            x_ord,
        ]))
        encoder_level.append(torch.cat([
            torch.zeros(1, device=device, dtype=torch.int64),
            x_level,
        ]))
        encoder_target.append(torch.cat([
            x_global,
            torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
        ]))
        encoder_rope.append(torch.cat([
            torch.zeros(1, device=device, dtype=torch.int64),
            x_ord + 1,
        ]))

        flat_base = torch.repeat_interleave(base_global, stages)
        flat_stage = torch.arange(
            stages, device=device, dtype=torch.int64).repeat(budget)
        symbols = int(flat_base.numel())
        z_symbol_count += symbols
        prior_doc.append(torch.full(
            (symbols + 1,), document, device=device, dtype=torch.int64))
        prior_source_base.append(torch.cat([
            torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
            flat_base,
        ]))
        prior_source_stage.append(torch.cat([
            torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
            flat_stage,
        ]))
        prior_target_base.append(torch.cat([
            flat_base,
            torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
        ]))
        prior_target_stage.append(torch.cat([
            flat_stage,
            torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
        ]))
        prior_rope.append(torch.arange(
            symbols + 1, device=device, dtype=torch.int64))

        decoder_doc.append(torch.full(
            (budget + x_count + 1,), document, device=device, dtype=torch.int64))
        decoder_bos.append(torch.cat([
            torch.ones(1, device=device, dtype=torch.bool),
            torch.zeros(
                budget + x_count, device=device, dtype=torch.bool),
        ]))
        decoder_z.append(torch.cat([
            torch.full((1,), PAD_MAP, device=device, dtype=torch.int64),
            base_global,
            torch.full((x_count,), PAD_MAP, device=device, dtype=torch.int64),
        ]))
        decoder_x.append(torch.cat([
            torch.full(
                (budget + 1,), PAD_MAP, device=device, dtype=torch.int64),
            x_global,
        ]))
        if x_count:
            target_z = torch.cat([
                torch.full(
                    (budget,), BOS_MAP, device=device, dtype=torch.int64),
                x_global[:1],
            ])
            target_x = torch.cat([
                x_global[1:],
                torch.full((1,), BOS_MAP, device=device, dtype=torch.int64),
            ])
        else:
            target_z = torch.full(
                (budget + 1,), BOS_MAP, device=device, dtype=torch.int64)
            target_x = torch.empty(0, device=device, dtype=torch.int64)
        decoder_target.append(torch.cat([target_z, target_x]))
        decoder_rope.append(torch.cat([
            torch.zeros(1, device=device, dtype=torch.int64),
            base_local + 1,
            budget + 1 + x_ord,
        ]))
        query_offset += budget

    encoder_target_unpadded = _cat(encoder_target, device=device)
    encoder_prediction_rows = (encoder_target_unpadded >= 0).nonzero().flatten()
    prior_target_base_unpadded = _cat(prior_target_base, device=device)
    prior_target_stage_unpadded = _cat(prior_target_stage, device=device)
    prior_prediction_rows = (
        prior_target_base_unpadded >= 0).nonzero().flatten()
    decoder_target_unpadded = _cat(decoder_target, device=device)
    decoder_prediction_rows = (
        decoder_target_unpadded >= 0).nonzero().flatten()

    return CodecLayout(
        query_doc=_pad(
            _cat(query_doc, device=device), block, PAD_DOC, at_least_one=True),
        query_ordinal=_pad(
            _cat(query_ordinal, device=device), block, 0, at_least_one=True),
        query_stage_count=_pad(
            _cat(query_stage_count, device=device),
            block,
            0,
            at_least_one=True,
        ),
        query_count=query_offset,
        render_z_doc=_pad(
            _cat(render_z_doc, device=device), block, PAD_DOC),
        render_z_base=_pad(
            _cat(render_z_base, device=device), block, PAD_MAP),
        encoder_doc=_pad(_cat(encoder_doc, device=device), block, PAD_DOC),
        encoder_x=_pad(_cat(encoder_x, device=device), block, PAD_MAP),
        encoder_ordinal=_pad(
            _cat(encoder_ordinal, device=device), block, 0),
        encoder_tree_level=_pad(
            _cat(encoder_level, device=device), block, 0),
        encoder_target_x=_pad(
            encoder_target_unpadded, block, PAD_MAP),
        encoder_rope=_pad(_cat(encoder_rope, device=device), block, 0),
        encoder_prediction_rows=encoder_prediction_rows,
        encoder_prediction_targets=encoder_target_unpadded[
            encoder_prediction_rows],
        prior_doc=_pad(_cat(prior_doc, device=device), block, PAD_DOC),
        prior_source_base=_pad(
            _cat(prior_source_base, device=device), block, PAD_MAP),
        prior_source_stage=_pad(
            _cat(prior_source_stage, device=device), block, PAD_MAP),
        prior_target_base=_pad(
            prior_target_base_unpadded, block, PAD_MAP),
        prior_target_stage=_pad(
            prior_target_stage_unpadded, block, PAD_MAP),
        prior_rope=_pad(_cat(prior_rope, device=device), block, 0),
        prior_prediction_rows=prior_prediction_rows,
        prior_prediction_base=prior_target_base_unpadded[
            prior_prediction_rows],
        prior_prediction_stage=prior_target_stage_unpadded[
            prior_prediction_rows],
        decoder_doc=_pad(_cat(decoder_doc, device=device), block, PAD_DOC),
        decoder_bos=_pad(
            _cat(decoder_bos, device=device, dtype=torch.bool),
            block,
            False,
        ),
        decoder_z=_pad(_cat(decoder_z, device=device), block, PAD_MAP),
        decoder_x=_pad(_cat(decoder_x, device=device), block, PAD_MAP),
        decoder_target_x=_pad(
            decoder_target_unpadded, block, PAD_MAP),
        decoder_rope=_pad(_cat(decoder_rope, device=device), block, 0),
        decoder_prediction_rows=decoder_prediction_rows,
        decoder_prediction_targets=decoder_target_unpadded[
            decoder_prediction_rows],
        z_symbol_count=z_symbol_count,
    )
