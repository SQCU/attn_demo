# the four head bugs found in the 2026-07-24 audit, each with the test that would have
# caught it.

import re

import pytest
import torch

from conftest import tiny_mtp_config, tiny_mtp_batch, PAD, T, DEPTH, NUM_ANCHORS
from mtp_head import MTPBlockHead
import pgptlformer


# ---------------------------------------------------------------------------------
# 1. anchor selection covered ~A/T of the sequence FOREVER
# ---------------------------------------------------------------------------------

def _anchor_histogram(sampling, steps=200, real_len=200, seed=0):
    head = MTPBlockHead(tiny_mtp_config("dense", anchor_sampling=sampling))
    _, targets, _, _, _ = tiny_mtp_batch(B=2, seed=seed, real_len=real_len)
    hist = torch.zeros(T)
    torch.manual_seed(1)
    for _ in range(steps):
        anchors, keep = head._select_anchors(targets.clone(), T, NUM_ANCHORS)
        hist.scatter_add_(0, anchors[keep].reshape(-1),
                          torch.ones_like(anchors[keep].reshape(-1), dtype=torch.float))
    return hist


def test_legacy_topk_anchors_are_frozen():
    """the original code. topk over a 0/1 validity vector is DETERMINISTIC, so the same
    64 of 200 valid positions were anchored on every step of every epoch and the MTP
    objective never saw the other 135.

    WHICH 64 is a tie-breaking artifact of the topk kernel and is NOT portable -- an
    earlier version of this test asserted the anchored set was `arange(1, 64)`, which
    held on arm64 cpu and on cuda but not on x86 cpu:

        cuda (H200)        positions   1..64     (top of the raster)
        cpu  (x86_64)      positions 101..197    (middle)
        cpu  (arm64/macos) positions   1..64

    all three cover exactly 64/199 and all three are frozen. the defect is the FREEZE,
    not the addresses, so that is what this asserts. (on the hardware the study actually
    ran on -- cuda -- it was the low indices, i.e. the head only ever saw the top of the
    image.)"""
    steps = 50
    hist = _anchor_histogram("topk", steps=steps, real_len=200)
    covered = int((hist > 0).sum())
    assert covered == NUM_ANCHORS, \
        f"expected exactly {NUM_ANCHORS} positions ever anchored, got {covered}"
    # every anchored position was anchored on EVERY step of both batch rows: the set is
    # frozen, not merely small. this is the actual bug and it is platform-independent.
    assert bool((hist[hist > 0] == steps * 2).all()), "the topk anchor set was not constant"
    anchored = torch.nonzero(hist > 0).flatten()
    # the anchored positions are contiguous-ish and all valid (never 0, never >= real_len)
    assert int(anchored.min()) >= 1 and int(anchored.max()) < 200
    print(f"\nlegacy topk anchored positions: {anchored.tolist()[:5]} ... {anchored.tolist()[-3:]} "
          f"({covered}/199 valid positions, same set every step)")


def test_random_anchors_cover_the_whole_valid_region():
    """the fix. over 200 steps every valid position must be anchored, and roughly
    uniformly -- the objective sees the whole sequence, not its first third."""
    real_len = 200
    hist = _anchor_histogram("random", steps=200, real_len=real_len)
    valid = hist[1:real_len]                       # position 0 is the rolled-in pad
    assert int((valid > 0).sum()) == real_len - 1, \
        f"only {int((valid > 0).sum())} of {real_len - 1} valid positions were ever anchored"
    assert hist[0] == 0, "position 0 was anchored: its attention row would be all-masked"
    assert hist[real_len:].sum() == 0, "a padding position was kept as a real anchor"
    # uniformity: expected count = steps * B * A / n_valid; allow a wide band, we are
    # ruling out systematic bias, not testing the RNG.
    expected = 200 * 2 * NUM_ANCHORS / (real_len - 1)
    assert valid.min() > 0.4 * expected, f"coldest position {valid.min():.0f} vs expected {expected:.0f}"
    assert valid.max() < 1.8 * expected, f"hottest position {valid.max():.0f} vs expected {expected:.0f}"
    print(f"\ncoverage: {int((valid>0).sum())}/{real_len-1} positions, "
          f"per-position count min={valid.min():.0f} mean={valid.mean():.1f} max={valid.max():.0f} "
          f"(expected {expected:.0f})")


def test_anchor_shapes_are_static_regardless_of_validity():
    """the randomization must not introduce a data-dependent shape (that would recompile
    every step, which is worse than the bug it fixes)."""
    head = MTPBlockHead(tiny_mtp_config("dense"))
    torch.manual_seed(0)
    for real_len in (8, 100, 200, T):
        _, targets, _, _, _ = tiny_mtp_batch(B=2, seed=real_len, real_len=real_len)
        anchors, keep = head._select_anchors(targets.clone(), T, NUM_ANCHORS)
        assert anchors.shape == (2, NUM_ANCHORS) and keep.shape == (2, NUM_ANCHORS)
        assert torch.equal(anchors, anchors.sort(dim=1).values), "anchors must stay sorted"
        # un-kept anchors route to T-1 and are excluded from the loss
        assert bool((anchors[~keep] == T - 1).all())


# ---------------------------------------------------------------------------------
# 2. zip(self.borrowed, borrowed_kvs) truncated silently
# ---------------------------------------------------------------------------------

def test_out_of_range_borrow_layer_raises():
    """num_layers=4, so decoder block 9 does not exist. the trunk captured nothing for
    it, zip() dropped the corresponding head layer, and that layer never executed and
    never received gradient -- with no error anywhere."""
    with pytest.raises(AssertionError, match="not a valid decoder index"):
        MTPBlockHead(tiny_mtp_config("dense", borrow_layers=[1, 9]))


def test_duplicate_borrow_layer_raises():
    with pytest.raises(AssertionError, match="duplicates"):
        MTPBlockHead(tiny_mtp_config("dense", borrow_layers=[2, 2]))


def test_empty_borrow_layers_raises():
    with pytest.raises(AssertionError, match="empty"):
        MTPBlockHead(tiny_mtp_config("dense", borrow_layers=[]))


def test_unsorted_borrow_layers_are_sorted_not_swapped():
    """the trunk captures K/V in ascending decoder depth; the head's ModuleList follows
    the config list. an unsorted config silently paired head layer 0 with trunk block 3's
    K/V and vice versa -- no error, just a different (wrong) model."""
    head = MTPBlockHead(tiny_mtp_config("dense", borrow_layers=[3, 1]))
    assert head.borrow_layers == [1, 3]


def test_kv_count_mismatch_is_caught_not_zipped_away():
    head = MTPBlockHead(tiny_mtp_config("dense"))
    enc, targets, dec_in, _, dec_mask = tiny_mtp_batch(B=2, seed=0)
    hidden = torch.randn(2, T, 32)
    emb = torch.nn.Embedding(64, 32)
    unembed = torch.nn.Linear(32, 64, bias=False)
    one_kv = [(torch.randn(2, T, 4, 8), torch.randn(2, T, 4, 8))]   # head wants 2
    with pytest.raises(AssertionError, match="zip\\(\\) would have dropped"):
        head(hidden, dec_in, targets, dec_mask, one_kv, emb, unembed)


# ---------------------------------------------------------------------------------
# 3. the "key 0 is always pad" invariant -- validated at the DATA, once, not per step
# ---------------------------------------------------------------------------------

def test_dataset_invariant_helper_accepts_the_trainer_convention():
    from paired_loader import validate_decoder_pad_convention
    _, _, dec_in, _, dec_mask = tiny_mtp_batch(B=4, seed=0, real_len=180)
    validate_decoder_pad_convention(dec_mask)     # must not raise


def test_dataset_invariant_helper_rejects_a_live_position_zero():
    """a dataset whose position 0 is a real token makes the head's anchors-start-at-1
    rule drop a legitimate position and (historically) made the dense and decomposed
    arms diverge silently. caught once, at loader construction, not every step."""
    from paired_loader import validate_decoder_pad_convention
    _, _, _, _, dec_mask = tiny_mtp_batch(B=4, seed=0, real_len=180)
    bad = dec_mask.clone()
    bad[:, 0] = True
    with pytest.raises(ValueError, match="position 0"):
        validate_decoder_pad_convention(bad)


def test_dataset_invariant_helper_rejects_interior_padding():
    """trailing-only padding is assumed by every mask in the head. an interior pad makes
    the causal-prefix masks and the windowed own mask disagree about what is live."""
    from paired_loader import validate_decoder_pad_convention
    _, _, _, _, dec_mask = tiny_mtp_batch(B=4, seed=0, real_len=180)
    bad = dec_mask.clone()
    bad[1, 50] = False
    with pytest.raises(ValueError, match="interior"):
        validate_decoder_pad_convention(bad)


# ---------------------------------------------------------------------------------
# 4. the deleted arms must stay deleted
# ---------------------------------------------------------------------------------

@pytest.mark.parametrize("impl", ["decomposed", "own_decomposed"])
def test_deleted_arms_fail_loudly(impl):
    with pytest.raises(AssertionError, match="deleted"):
        MTPBlockHead(tiny_mtp_config(impl))


def test_flex_requires_block_aligned_shapes():
    with pytest.raises(AssertionError, match="not multiples of it"):
        MTPBlockHead(tiny_mtp_config("flex", num_anchors=63))
