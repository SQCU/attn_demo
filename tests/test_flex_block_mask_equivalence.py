# the MTP head's flex masks: does the COMPOSITION of flex_masks primitives describe the
# same attention the dense SDPA arm computes?
#
# the generic primitives are pinned by tests/test_flex_masks.py. this file tests only
# what is MTP-specific: that borrow = prefix(anchor, pad), that own =
# window(anchor, W, pad) ++ block-diagonal(K), and that the resulting BlockMasks satisfy
# the safety contract against the head's own dense reference.
#
# this is the to_dense equivalence test the 2026-07-24 commit message described and did
# not ship. it did not exist anywhere in the repo; "now exact across adversarial seeds"
# was prose. it exists now and it runs on cpu.
#
# THE CONTRACT (flex_masks.py states it in full):
#   full  must be a SUBSET   of truly-all-allowed blocks -- flex skips mask_mod inside
#         them, so an over-claim silently attends padding. this is builder v1's bug.
#   live  must be a SUPERSET of any-allowed blocks -- an under-claim silently drops
#         attention. builder v2's non-contiguous own-window "bug" was an over-listing,
#         which under this contract is legal and costs only kernel time.
# a dense reference is built HERE, at tiny shapes, purely to check those two directions.
# the production path never builds one; lint_mask_traffic.py enforces that.

import torch

from conftest import tiny_mtp_config, tiny_mtp_batch, T, DEPTH, NUM_ANCHORS
from mtp_head import FLEX_BLOCK, MTPBlockHead


def _dense_from_mod(mod, B, Q, KV):
    b = torch.arange(B)[:, None, None]
    q = torch.arange(Q)[None, :, None]
    kv = torch.arange(KV)[None, None, :]
    return mod(b, torch.zeros_like(b), q, kv).expand(B, Q, KV)


def _true_occupancy(dense, block=FLEX_BLOCK):
    B, Q, KV = dense.shape
    v = dense.view(B, Q // block, block, KV // block, block)
    return v.any(4).any(2), v.all(4).all(2)


def _expand(x, block=FLEX_BLOCK):
    return x.repeat_interleave(block, 1).repeat_interleave(block, 2)


def _full_set(bm):
    """the FULL block set as a bool [B, n_qb, n_kvb], read out of the CSR lists."""
    listed = bm.to_dense()[:, 0].bool()
    full = torch.zeros_like(listed)
    fn, fi = bm.full_kv_num_blocks[:, 0], bm.full_kv_indices[:, 0]
    for b in range(listed.size(0)):
        for qb in range(listed.size(1)):
            n = int(fn[b, qb])
            if n:
                full[b, qb, fi[b, qb, :n].long()] = True
    return listed, full


def assert_block_mask_matches_dense(bm, dense, label):
    """the two safety directions plus exact reconstruction, stated against a BlockMask.

    NB: in torch 2.5.1 BlockMask.to_dense() is BLOCK-level ([B, H, n_qb, n_kvb]), not
    element-level -- worth saying, since "to_dense equivalence" reads like the latter."""
    any_live, all_live = _true_occupancy(dense)
    listed, full = _full_set(bm)
    part = listed & ~full

    over = full & ~all_live
    assert not bool(over.any()), (
        f"{label}: {int(over.sum())} block(s) claimed FULL that are not all-allowed -- "
        f"flex skips mask_mod inside them, so this attends forbidden keys")
    missed = any_live & ~listed
    assert not bool(missed.any()), (
        f"{label}: {int(missed.sum())} any-allowed block(s) unlisted -- attention dropped")
    recon = _expand(full) | (_expand(part) & dense)
    assert torch.equal(recon, dense), (
        f"{label}: reconstruction differs at {int((recon ^ dense).sum())} of {dense.numel()}")
    return int((listed & ~any_live).sum()), int(any_live.sum())


def _head_masks(head, targets, dec_mask, seed):
    B = targets.size(0)
    A, K = min(NUM_ANCHORS, T), DEPTH
    torch.manual_seed(seed)
    anchors, _ = head._select_anchors(targets.clone(), T, A)
    apq = anchors[:, :, None].expand(B, A, K).reshape(B, A * K)
    borrow_bm, own_bm = head.block_masks(anchors, apq, dec_mask, T, A, K)
    borrow_ref, own_ref = head.reference_masks(apq, dec_mask, T, A, K)
    borrow_mod, own_mod = head.mask_mods(apq, dec_mask, T, A, K)
    return anchors, apq, borrow_bm, own_bm, borrow_ref, own_ref, borrow_mod, own_mod


# ---------------------------------------------------------------------------------
# the mask_mods must equal the dense reference exactly (that is what runs in-kernel)
# ---------------------------------------------------------------------------------

def test_mask_mods_equal_the_dense_reference():
    head = MTPBlockHead(tiny_mtp_config("flex"))
    B = 2
    A, K = min(NUM_ANCHORS, T), DEPTH
    for seed in range(12):
        _, targets, _, _, dec_mask = tiny_mtp_batch(B=B, seed=seed, real_len=131 + seed * 9)
        _, _, _, _, b_ref, o_ref, b_mod, o_mod = _head_masks(head, targets, dec_mask, seed)
        assert torch.equal(_dense_from_mod(b_mod, B, A * K, T), b_ref), f"borrow mod seed={seed}"
        assert torch.equal(_dense_from_mod(o_mod, B, A * K, T + A * K), o_ref), \
            f"own mod seed={seed}"


# ---------------------------------------------------------------------------------
# the block masks must satisfy the contract, across adversarial seeds
# ---------------------------------------------------------------------------------

def test_head_block_masks_across_seeds_and_pad_boundaries():
    """40 seeds crossed with a real_len sweep that walks the padding boundary through
    every position inside a 128-wide block -- the case that made builder v1 attend
    padding through a full-block claim."""
    head = MTPBlockHead(tiny_mtp_config("flex"))
    B = 2
    waste_b = live_b = waste_o = live_o = 0
    for seed in range(40):
        real_len = 129 + (seed * 7) % 120
        _, targets, _, _, dec_mask = tiny_mtp_batch(B=B, seed=seed, real_len=real_len)
        _, _, b_bm, o_bm, b_ref, o_ref, _, _ = _head_masks(head, targets, dec_mask, seed)
        w, l = assert_block_mask_matches_dense(b_bm, b_ref, f"borrow seed={seed} len={real_len}")
        waste_b += w
        live_b += l
        w, l = assert_block_mask_matches_dense(o_bm, o_ref, f"own seed={seed} len={real_len}")
        waste_o += w
        live_o += l
    print(f"\nover-listed blocks (legal; costs only kernel time): "
          f"borrow {waste_b}/{live_b + waste_b}, own {waste_o}/{live_o + waste_o}")


def test_pad_boundary_block_is_never_claimed_full():
    """the specific v1 regression, isolated: padding starting inside a kv block."""
    head = MTPBlockHead(tiny_mtp_config("flex"))
    B = 2
    real_len = FLEX_BLOCK + 40                # padding starts mid block 1
    _, targets, _, _, dec_mask = tiny_mtp_batch(B=B, seed=1, real_len=real_len)
    _, _, b_bm, _, b_ref, _, _, _ = _head_masks(head, targets, dec_mask, 1)
    assert_block_mask_matches_dense(b_bm, b_ref, "pad-boundary")
    fn, fi = b_bm.full_kv_num_blocks[:, 0], b_bm.full_kv_indices[:, 0]
    for b in range(B):
        for qb in range(fn.size(1)):
            claimed = fi[b, qb, :int(fn[b, qb])].tolist()
            assert 1 not in claimed, "block straddling the pad boundary claimed full"
            assert 0 not in claimed, "block 0 holds the rolled-in pad at key 0; not full"


def test_gapped_own_window_is_over_listed_not_wrong():
    """builder v2's case: with W=16 and 64 anchors over 256 positions the per-q-block
    union of canonical windows is non-contiguous. the hull over-lists; mask_mod filters.
    the result must still be exact, and no canonical block may be claimed full."""
    head = MTPBlockHead(tiny_mtp_config("flex", own_window=16))
    B = 2
    _, targets, _, _, dec_mask = tiny_mtp_batch(B=B, seed=9, real_len=200)
    _, _, _, o_bm, _, o_ref, _, _ = _head_masks(head, targets, dec_mask, 9)
    assert_block_mask_matches_dense(o_bm, o_ref, "gapped-own-window")
    assert int(o_bm.full_kv_num_blocks.sum()) == 0, \
        "a 16-wide window cannot fill a 128-wide block; nothing here may be claimed full"
    assert o_ref[:, :, :T].float().mean() < 0.15, "the canonical region should be sparse"


# ---------------------------------------------------------------------------------
# the production path must not build a dense mask
# ---------------------------------------------------------------------------------

def test_flex_block_mask_build_never_allocates_a_dense_mask():
    """the mechanical ban, applied to the real head. every tensor allocated while
    building the block masks must be block-scale or key-linear, never Q*KV."""
    from lint_mask_traffic import AllocationAudit
    head = MTPBlockHead(tiny_mtp_config("flex"))
    B = 2
    A, K = min(NUM_ANCHORS, T), DEPTH
    _, targets, _, _, dec_mask = tiny_mtp_batch(B=B, seed=0, real_len=200)
    anchors, _ = head._select_anchors(targets.clone(), T, A)
    apq = anchors[:, :, None].expand(B, A, K).reshape(B, A * K)
    budget = B * (A * K)                       # the bound tensor itself; nothing larger
    dense_elems = B * (A * K) * (T + A * K)
    with AllocationAudit(max_elems=budget) as audit:
        head.block_masks(anchors, apq, dec_mask, T, A, K)
    print(f"\nlargest tensor during block_masks: {audit.largest} elements "
          f"(a dense own mask would be {dense_elems}, {dense_elems // max(audit.largest,1)}x)")
    assert audit.largest <= budget, audit.report()


def test_the_allocation_auditor_is_not_vacuous():
    """the DENSE arm legitimately builds a [B,Q,KV] mask; running it under the same
    budget must fail, or the audit above proves nothing."""
    from lint_mask_traffic import AllocationAudit, DenseMaskViolation
    head = MTPBlockHead(tiny_mtp_config("dense"))
    B = 2
    A, K = min(NUM_ANCHORS, T), DEPTH
    _, targets, _, _, dec_mask = tiny_mtp_batch(B=B, seed=0, real_len=200)
    anchors, _ = head._select_anchors(targets.clone(), T, A)
    apq = anchors[:, :, None].expand(B, A, K).reshape(B, A * K)
    try:
        with AllocationAudit(max_elems=B * (A * K), raise_on_violation=True):
            head.reference_masks(apq, dec_mask, T, A, K)
    except DenseMaskViolation:
        return
    raise AssertionError("the allocation auditor failed to notice a dense [B,Q,KV] mask")
