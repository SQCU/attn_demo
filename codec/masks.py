import torch

import flex_masks as F

PAD_DOC = -1


def pad_to(x, block, value=0):
    n = int(x.shape[0])
    m = (-n) % block
    if m == 0:
        return x, n
    tail = torch.full((m,) + tuple(x.shape[1:]), value, dtype=x.dtype, device=x.device)
    return torch.cat([x, tail]), n


def _spans(doc):
    n = doc.shape[0]
    idx = torch.arange(n, device=doc.device)
    key = doc - doc.min()
    k = int(key.max()) + 1
    first = torch.full((k,), n, dtype=torch.int64, device=doc.device)
    last = torch.full((k,), -1, dtype=torch.int64, device=doc.device)
    first.scatter_reduce_(0, key, idx, "amin", include_self=True)
    last.scatter_reduce_(0, key, idx, "amax", include_self=True)
    return first[key], last[key]


def _occupancy(doc, block, causal):
    n = doc.shape[0]
    n_kv = n // block
    start, end = _spans(doc)
    lo_s, hi_s = F.qblock_bounds(start[None], block, monotonic=True)
    lower = F.suffix_blocks(lo_s, hi_s, n_kv, block)
    bound = torch.arange(n, device=doc.device) if causal else end
    lo_e, hi_e = F.qblock_bounds(bound[None], block, monotonic=True)
    upper = F.prefix_blocks(lo_e, hi_e, n_kv, block)
    return F.intersect_blocks(lower, upper)


def doc_bidirectional(doc, spec):
    block = spec.mask.block
    F.assert_block_aligned(block, seq=int(doc.shape[0]))

    def mod(_b, _h, q, k):
        return doc[q] == doc[k]

    return F.build_block_mask(_occupancy(doc, block, False), mod, block)


def doc_causal(doc, spec):
    block = spec.mask.block
    F.assert_block_aligned(block, seq=int(doc.shape[0]))

    def mod(_b, _h, q, k):
        return (doc[q] == doc[k]) & (k <= q)

    return F.build_block_mask(_occupancy(doc, block, True), mod, block)
