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


def layout(lengths, device):
    """doc layout from host-side lengths: one H2D copy, no device reductions, no syncs."""
    lt = torch.tensor(lengths, dtype=torch.int64)
    doc = torch.repeat_interleave(torch.arange(len(lengths)), lt).to(device)
    starts, at = [], 0
    for n in lengths:
        starts.append(at)
        at += n
    return doc, starts, at


def _bounds(values, lengths, n_pad, fill, device):
    v = torch.repeat_interleave(torch.tensor(values, dtype=torch.int64),
                                torch.tensor(lengths, dtype=torch.int64))
    if n_pad > v.shape[0]:
        v = torch.cat([v, torch.full((n_pad - v.shape[0],), fill, dtype=torch.int64)])
    return v.to(device)[None]


def causal_from_lengths(doc_p, starts, lengths, spec, mutable=False):
    """doc-isolated causal mask with occupancy built from host ints -- zero syncs.
    mutable=True: doc_p is a buffer rewritten after construction (live/dead ids), so
    every tile must run mask_mod -- full tiles are demoted (F.demote_full)."""
    block = spec.mask.block
    n = int(doc_p.shape[0])
    n_kv = n // block
    dev = doc_p.device
    lo = _bounds(starts, lengths, n, n, dev)
    lo_s, hi_s = F.qblock_bounds(lo, block, monotonic=True)
    lower = F.suffix_blocks(lo_s, hi_s, n_kv, block)
    pos = torch.arange(n, device=dev)[None]
    lo_e, hi_e = F.qblock_bounds(pos, block, monotonic=True)
    upper = F.prefix_blocks(lo_e, hi_e, n_kv, block)

    def mod(_b, _h, q, k):
        return (doc_p[q] == doc_p[k]) & (k <= q)

    occ = F.intersect_blocks(lower, upper)
    return F.build_block_mask(F.demote_full(occ) if mutable else occ, mod, block)


def cross_from_lengths(q_doc_p, q_lengths, kv_doc_p, kv_starts, kv_lengths, spec,
                       mutable=False, kv_off=None, kv_limit=None):
    """rectangular doc-matched mask; every bound is host arithmetic -- zero syncs.
    mutable=True: kv_doc_p is rewritten after construction; demote full tiles.
    kv_off/kv_limit: restrict keys to within-doc offset < kv_limit -- the token-axis
    CAUSAL family. Evaluated at every limit j in 1..T it materializes the prediction
    after every token prefix from one set of trunk states; full tiles demote because
    the mod is stricter than the bounds."""
    block = spec.mask.block
    nq = int(q_doc_p.shape[0])
    n_kv = int(kv_doc_p.shape[0]) // block
    dev = q_doc_p.device
    kv_len_total = int(kv_doc_p.shape[0])
    kv_ends = [s + max(n - 1, 0) if n > 0 else -1
               for s, n in zip(kv_starts, kv_lengths)]
    lo = _bounds([kv_starts[d] if kv_lengths[d] > 0 else kv_len_total
                  for d in range(len(q_lengths))], q_lengths, nq, kv_len_total, dev)
    hi = _bounds([kv_ends[d] for d in range(len(q_lengths))], q_lengths, nq, -1, dev)
    lo_s, hi_s = F.qblock_bounds(lo, block, monotonic=False)
    lower = F.suffix_blocks(lo_s, hi_s, n_kv, block)
    lo_e, hi_e = F.qblock_bounds(hi, block, monotonic=False)
    upper = F.prefix_blocks(lo_e, hi_e, n_kv, block)

    if kv_off is not None:
        lim = torch.tensor(int(kv_limit), dtype=torch.int64, device=dev)

        def mod(_b, _h, q, kv):
            return (q_doc_p[q] == kv_doc_p[kv]) & (kv_off[kv] < lim)
        mutable = True
    else:
        def mod(_b, _h, q, kv):
            return q_doc_p[q] == kv_doc_p[kv]

    occ = F.intersect_blocks(lower, upper)
    return F.build_block_mask(F.demote_full(occ) if mutable else occ, mod, block)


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


def doc_cross(q_doc, kv_doc, spec):
    """rectangular: query stream positions attend key/value stream positions of the SAME
    document. Both streams padded to the mask block with PAD_DOC; PAD matches only PAD, so
    real queries never read pad keys."""
    block = spec.mask.block
    F.assert_block_aligned(block, q=int(q_doc.shape[0]), kv=int(kv_doc.shape[0]))
    n_kv = int(kv_doc.shape[0]) // block
    shift = int(min(int(q_doc.min()), int(kv_doc.min())))
    qk = q_doc - shift
    kk = kv_doc - shift
    k = int(max(int(qk.max()), int(kk.max()))) + 1
    idx = torch.arange(kv_doc.shape[0], device=kv_doc.device)
    first = torch.full((k,), int(kv_doc.shape[0]), dtype=torch.int64, device=kv_doc.device)
    last = torch.full((k,), -1, dtype=torch.int64, device=kv_doc.device)
    first.scatter_reduce_(0, kk, idx, "amin", include_self=True)
    last.scatter_reduce_(0, kk, idx, "amax", include_self=True)
    lo_s, hi_s = F.qblock_bounds(first[qk][None], block, monotonic=False)
    lower = F.suffix_blocks(lo_s, hi_s, n_kv, block)
    lo_e, hi_e = F.qblock_bounds(last[qk][None], block, monotonic=False)
    upper = F.prefix_blocks(lo_e, hi_e, n_kv, block)

    def mod(_b, _h, q, kv):
        return q_doc[q] == kv_doc[kv]

    return F.build_block_mask(F.intersect_blocks(lower, upper), mod, block)
