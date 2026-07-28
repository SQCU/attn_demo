import dataclasses

import torch

import flex_masks as F


PAD_DOC = -1


@dataclasses.dataclass(frozen=True)
class MaskPolicy:
    """Caller-owned choice of local layers and periodic full causal layers."""

    window: int | None = None
    full_every: int | None = None

    def __post_init__(self):
        if self.window is not None and self.window < 1:
            raise ValueError("window must be positive or None")
        if self.full_every is not None and self.full_every < 1:
            raise ValueError("full_every must be positive or None")

    def use_full(self, layer):
        if self.window is None:
            return True
        return self.full_every is not None and (layer + 1) % self.full_every == 0


def _validate_packed_docs(doc_ids, block, name):
    if doc_ids.ndim != 1 or doc_ids.dtype != torch.int64:
        raise TypeError(f"{name} must be int64 [N]")
    F.assert_block_aligned(block, **{name: int(doc_ids.shape[0])})
    if doc_ids.numel() == 0:
        raise ValueError(f"{name} cannot be empty")
    valid = doc_ids != PAD_DOC
    if bool((doc_ids[valid] < 0).any()):
        raise ValueError(f"{name} contains an invalid negative document id")
    if bool(valid.any()):
        real = doc_ids[valid]
        if real.numel() > 1 and bool((real[1:] < real[:-1]).any()):
            raise ValueError(f"{name} document ids must be nondecreasing")
        last_real = int(valid.nonzero()[-1])
        if bool((~valid[:last_real + 1]).any()):
            raise ValueError(f"{name} padding must be a trailing suffix")
    return valid


def _key_validity(valid, block):
    return F.key_block_validity(valid[None, :], block)


def _document_starts(doc_ids):
    length = int(doc_ids.numel())
    index = torch.arange(length, device=doc_ids.device, dtype=torch.int64)
    valid = doc_ids != PAD_DOC
    previous = torch.cat([
        torch.full((1,), PAD_DOC, dtype=doc_ids.dtype, device=doc_ids.device),
        doc_ids[:-1],
    ])
    begins = valid & (doc_ids != previous)
    markers = torch.where(begins, index, torch.zeros_like(index))
    starts = torch.cummax(markers, dim=0).values
    return torch.where(valid, starts, torch.full_like(starts, length))


def packed_causal_mask(doc_ids, block, window=None):
    """Build a causal, document-isolated BlockMask from block-level bounds."""
    valid = _validate_packed_docs(doc_ids, block, "sequence")
    length = int(doc_ids.numel())
    blocks = length // block
    key_any, key_all = _key_validity(valid, block)

    starts = _document_starts(doc_ids)
    lo_start, hi_start = F.qblock_bounds(
        starts[None, :], block, monotonic=True)
    lower = F.suffix_blocks(
        lo_start,
        hi_start,
        blocks,
        block,
        key_any=key_any,
        key_all=key_all,
    )

    causal_bound = torch.arange(
        length, device=doc_ids.device, dtype=torch.int64)
    lo_end, hi_end = F.qblock_bounds(
        causal_bound[None, :], block, monotonic=True)
    if window is None:
        upper = F.prefix_blocks(
            lo_end,
            hi_end,
            blocks,
            block,
            key_any=key_any,
            key_all=key_all,
        )
    else:
        upper = F.window_blocks(
            lo_end,
            hi_end,
            int(window),
            blocks,
            block,
            key_any=key_any,
            key_all=key_all,
        )
    occupancy = F.intersect_blocks(lower, upper)
    pad = torch.as_tensor(
        PAD_DOC, dtype=doc_ids.dtype, device=doc_ids.device)
    if window is None:
        def mask_mod(_batch, _head, query, key):
            return (
                (doc_ids[query] != pad)
                & (doc_ids[query] == doc_ids[key])
                & (key <= query)
            )
    else:
        width = torch.as_tensor(
            int(window), dtype=torch.int64, device=doc_ids.device)

        def mask_mod(_batch, _head, query, key):
            return (
                (doc_ids[query] != pad)
                & (doc_ids[query] == doc_ids[key])
                & (key <= query)
                & (key > query - width)
            )
    return F.build_block_mask(occupancy, mask_mod, block)


def _key_spans(q_doc, kv_doc):
    q_valid = q_doc != PAD_DOC
    kv_valid = kv_doc != PAD_DOC
    if not bool(q_valid.any()):
        length = int(kv_doc.numel())
        return (
            torch.full_like(q_doc, length),
            torch.full_like(q_doc, -1),
        )
    max_doc = int(torch.maximum(
        q_doc[q_valid].max(),
        kv_doc[kv_valid].max() if bool(kv_valid.any())
        else q_doc[q_valid].max(),
    ))
    counts = torch.bincount(kv_doc[kv_valid], minlength=max_doc + 1)
    starts = torch.cat([
        torch.zeros(1, device=kv_doc.device, dtype=torch.int64),
        counts.cumsum(0)[:-1],
    ])
    safe = q_doc.clamp(min=0, max=max_doc)
    start = starts[safe]
    end = start + counts[safe] - 1
    missing = (~q_valid) | (counts[safe] == 0)
    return (
        torch.where(missing, torch.full_like(start, int(kv_doc.numel())), start),
        torch.where(missing, torch.full_like(end, -1), end),
    )


def packed_cross_mask(q_doc, kv_doc, block):
    """Build a rectangular same-document cross-attention BlockMask."""
    if q_doc.device != kv_doc.device:
        raise ValueError("query and key document ids must share a device")
    _validate_packed_docs(q_doc, block, "queries")
    kv_valid = _validate_packed_docs(kv_doc, block, "keys")
    key_blocks = int(kv_doc.numel()) // block
    key_any, key_all = _key_validity(kv_valid, block)
    start, end = _key_spans(q_doc, kv_doc)
    lo_start, hi_start = F.qblock_bounds(
        start[None, :], block, monotonic=False)
    lo_end, hi_end = F.qblock_bounds(
        end[None, :], block, monotonic=False)
    lower = F.suffix_blocks(
        lo_start,
        hi_start,
        key_blocks,
        block,
        key_any=key_any,
        key_all=key_all,
    )
    upper = F.prefix_blocks(
        lo_end,
        hi_end,
        key_blocks,
        block,
        key_any=key_any,
        key_all=key_all,
    )
    occupancy = F.intersect_blocks(lower, upper)
    pad = torch.as_tensor(PAD_DOC, dtype=q_doc.dtype, device=q_doc.device)

    def mask_mod(_batch, _head, query, key):
        return (
            (q_doc[query] != pad)
            & (q_doc[query] == kv_doc[key])
        )

    return F.build_block_mask(occupancy, mask_mod, block)


def causal_schedule(doc_ids, depth, block, policy):
    if depth < 1:
        raise ValueError("causal stack depth must be positive")
    full = packed_causal_mask(doc_ids, block)
    local = (
        None if policy.window is None
        else packed_causal_mask(doc_ids, block, window=policy.window)
    )
    return tuple(
        full if policy.use_full(layer) else local
        for layer in range(depth)
    )


@dataclasses.dataclass(frozen=True)
class CodecMasks:
    encoder: tuple
    encoder_readout: object
    prior: tuple
    decoder: tuple
    render: object | None


def build_codec_masks(layout, packed, spec, policy=None):
    """Construct every model mask outside the model forward."""
    policy = MaskPolicy() if policy is None else policy
    if not isinstance(policy, MaskPolicy):
        raise TypeError("policy must be MaskPolicy")
    block = int(spec.mask.block)
    render = None
    if packed.doc_ids.numel():
        render = packed_cross_mask(
            packed.doc_ids, layout.render_z_doc, block)
    return CodecMasks(
        encoder=causal_schedule(
            layout.encoder_doc, int(spec.depth.encoder), block, policy),
        encoder_readout=packed_cross_mask(
            layout.query_doc, layout.encoder_doc, block),
        prior=causal_schedule(
            layout.prior_doc, int(spec.prior.depth), block, policy),
        decoder=causal_schedule(
            layout.decoder_doc, int(spec.depth.decoder), block, policy),
        render=render,
    )
