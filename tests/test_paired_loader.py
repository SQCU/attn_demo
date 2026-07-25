# the paired loader's held-out split, sharding, and the data-prep fault tolerance.

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "data"))
from paired_loader import PairedT5DataLoader, derive_split, SPLIT_SEED  # noqa: E402

PAD = 1024
DEC_LEN = 49


def make_npz(tmp_path, n=500, with_split=False, val_fraction=0.02):
    enc = np.tile(np.arange(n, dtype=np.int16)[:, None], (1, 16))
    img = np.zeros((n, DEC_LEN), dtype=np.int16)
    img[:, :DEC_LEN - 1] = 256 + (np.arange(n)[:, None] % 200)
    img[:, DEC_LEN - 1] = 1025
    path = str(tmp_path / "pairs.npz")
    kw = {}
    if with_split:
        s = np.zeros(n, dtype=np.int8)
        s[:50] = 1
        kw["split"] = s
    np.savez(path, enc_tokens=enc, img_tokens=img, **kw)
    return path


def rows_of(loader, batches):
    """the enc row ids this loader hands out (enc row i is filled with the value i)."""
    seen = []
    for _ in range(batches):
        enc, _ = loader.next_batch()
        seen.extend(enc[:, 0].tolist())
    return seen


def test_train_and_val_do_not_overlap(tmp_path):
    """`val_loader = train_loader` meant every "validation" number in the readme's table
    was a training number."""
    p = make_npz(tmp_path, n=500)
    tr = PairedT5DataLoader(p, B=8, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="train", verbose=False)
    va = PairedT5DataLoader(p, B=8, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="val", verbose=False)
    assert not (set(tr.indices.tolist()) & set(va.indices.tolist()))
    assert len(tr.indices) + len(va.indices) == 500


def test_validation_does_not_consume_the_training_permutation(tmp_path):
    """the shared `self.pos` meant every val pass reset the training permutation
    mid-epoch, silently changing the training data order."""
    p = make_npz(tmp_path, n=500)
    tr = PairedT5DataLoader(p, B=8, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="train", verbose=False)
    va = PairedT5DataLoader(p, B=8, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="val", verbose=False)
    first = rows_of(tr, 2)
    pos_before = tr.pos
    va.reset(); rows_of(va, 2)
    assert tr.pos == pos_before, "the val loader moved the training loader's cursor"
    second = rows_of(tr, 2)
    assert not (set(first) & set(second)), "training rows repeated within an epoch"


def test_ranks_shard_disjointly_and_cover_the_split(tmp_path):
    """__init__ accepted process_rank/num_processes and sharded nothing: every rank did
    a full pass over the whole dataset per 'epoch'."""
    p = make_npz(tmp_path, n=500)
    shards = [PairedT5DataLoader(p, B=8, T=64, process_rank=r, num_processes=4,
                                 pad_token_id=PAD, split="train", verbose=False).indices
              for r in range(4)]
    sets = [set(s.tolist()) for s in shards]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (sets[i] & sets[j]), f"ranks {i} and {j} share rows"
    union = set().union(*sets)
    train_all = set(np.nonzero(~derive_split(500, 0.02))[0].tolist())
    assert union == train_all
    assert max(len(s) for s in sets) - min(len(s) for s in sets) <= 1


def test_npz_recorded_split_wins_over_derivation(tmp_path):
    p = make_npz(tmp_path, n=500, with_split=True)
    va = PairedT5DataLoader(p, B=8, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="val", verbose=False)
    assert sorted(va.indices.tolist()) == list(range(50))


def test_split_membership_is_nested_in_val_fraction():
    """derive_split takes a PREFIX of one fixed permutation, so val(0.02) is a subset of
    val(0.10). that makes a train/val val_fraction mismatch degrade to overlap rather
    than to an arbitrary reshuffle -- worth knowing, since loader.py must pass the same
    args.val_fraction to both loaders and nothing can cross-check that from inside one
    of them."""
    small = np.nonzero(derive_split(1000, 0.02))[0]
    big = np.nonzero(derive_split(1000, 0.10))[0]
    assert set(small.tolist()) < set(big.tolist())


def test_split_is_stable_across_processes_and_runs():
    a = derive_split(1000, 0.02)
    b = derive_split(1000, 0.02)
    assert np.array_equal(a, b)
    assert a.sum() == 20
    assert not np.array_equal(a, derive_split(1000, 0.02, seed=SPLIT_SEED + 1))


def test_batches_carry_the_trainer_pad_convention(tmp_path):
    p = make_npz(tmp_path, n=200)
    tr = PairedT5DataLoader(p, B=4, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="train", verbose=False)
    _, tgt = tr.next_batch()
    assert tgt.shape == (4, 64)
    assert bool((tgt[:, DEC_LEN:] == PAD).all()), "targets not right-padded to T"


def test_loader_rejects_a_dataset_that_breaks_the_pad_invariant(tmp_path):
    """interior padding in the decoder rows makes the head's masks disagree about which
    keys are live. caught at construction, once."""
    n = 200
    enc = np.zeros((n, 16), dtype=np.int16)
    img = np.full((n, DEC_LEN), 300, dtype=np.int16)
    img[3, 10] = PAD                       # an interior pad
    path = str(tmp_path / "bad.npz")
    np.savez(path, enc_tokens=enc, img_tokens=img)
    with pytest.raises(ValueError, match="interior"):
        PairedT5DataLoader(path, B=4, T=64, process_rank=0, num_processes=1,
                           pad_token_id=PAD, split="train", verbose=False)


# ---------------------------------------------------------------------------------
# data prep fault tolerance
# ---------------------------------------------------------------------------------

def test_render_batch_bisects_around_a_bad_snippet(monkeypatch):
    """one pdflatex failure in 200 batches used to raise out of imap_unordered and
    destroy hours of rendering. now the batch is bisected and only the irreducible bad
    row is dropped."""
    import prepare_tinystories_latex as prep

    calls = []

    # _render_pages now takes (items, td, tag, engine, font_dir) and items are
    # (text, layout_row) pairs -- the renderer partitions a batch by engine, because the
    # tall family goes through lualatex while the CM families go through pdflatex.
    def fake_render(items, td, tag, engine, font_dir):
        texts = [t for t, _ in items]
        calls.append(len(texts))
        if "BOOM" in texts:
            raise RuntimeError(f"{tag}: pages != snippets (overflow)")
        return np.stack([np.full(prep.IMG_TOKENS, ord(t[0]), dtype=np.uint8)
                         for t in texts])

    monkeypatch.setattr(prep, "_render_pages", fake_render)
    snips = ["a"] * 4 + ["BOOM"] + ["b"] * 3
    lay = prep.sample_layout(len(snips), seed=0)
    items = [(t, {k: v[i] for k, v in lay.items()}) for i, t in enumerate(snips)]
    bi, img, ok = prep.render_batch((7, items, None))
    assert bi == 7
    assert ok.tolist() == [True] * 4 + [False] + [True] * 3
    assert img[0][0] == ord("a") and img[5][0] == ord("b")
    assert img[4].sum() == 0
    # log2(8)-ish bisection, not 8 individual retries
    assert len(calls) <= 8, calls


def test_render_batch_survives_every_snippet_failing(monkeypatch):
    import prepare_tinystories_latex as prep
    monkeypatch.setattr(prep, "_render_pages",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("nope")))
    lay = prep.sample_layout(4, seed=0)
    items = [("x", {k: v[i] for k, v in lay.items()}) for i in range(4)]
    bi, img, ok = prep.render_batch((0, items, None))
    assert not ok.any() and img.sum() == 0


# --- raster mode (srvq) ---------------------------------------------------------------
# under srvq the img_tokens row is not the decoder target row, it is the RASTER the codec
# encodes. the decoder row is built per step from the codec's argmax, so this loader stops
# padding to T -- the 481-token analytic row does not fit, and must not be made to fit, in
# the 384-wide decoder rows an srvq config declares.

def make_raster_npz(tmp_path, n=64, img_len=481):
    enc = np.tile(np.arange(n, dtype=np.int16)[:, None], (1, 16))
    img = np.zeros((n, img_len), dtype=np.int32)
    rng = np.random.default_rng(0)
    img[:, :480] = 256 + rng.integers(0, 256, size=(n, 480))
    img[:, 480] = 1025                     # the analytic row's trailing eos
    path = str(tmp_path / "raster.npz")
    np.savez(path, enc_tokens=enc, img_tokens=img)
    return path


def test_raster_mode_hands_over_the_row_unpadded_and_untruncated(tmp_path):
    p = make_raster_npz(tmp_path)
    ld = PairedT5DataLoader(p, B=4, T=384, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="train", val_fraction=0.25,
                            verbose=False, raster_mode=True)
    enc, img = ld.next_batch()
    assert img.shape == (4, 481), "the raster was padded or truncated to T"
    assert img.dtype == torch.int64
    # and it is a raster srvq can actually unpack.
    import srvq
    bits = srvq.unpack_image_tokens(img)
    assert bits.shape == (4, 30, 128)
    assert set(bits.unique().tolist()) <= {0.0, 1.0}


def test_raster_mode_rejects_tokens_outside_the_image_range(tmp_path):
    """srvq.unpack_image_tokens is a shift-and-mask with no range check -- that check
    belongs here, once, not in the forward pass. a row outside [256, 511] would alias
    silently into a different raster."""
    n = 64
    enc = np.tile(np.arange(n, dtype=np.int16)[:, None], (1, 16))
    img = np.full((n, 481), 40, dtype=np.int32)       # ascii ids, not image tokens
    path = str(tmp_path / "wrong.npz")
    np.savez(path, enc_tokens=enc, img_tokens=img)
    with pytest.raises(ValueError, match="image tokens must lie in"):
        PairedT5DataLoader(path, B=4, T=384, process_rank=0, num_processes=1,
                           pad_token_id=PAD, split="train", val_fraction=0.25,
                           verbose=False, raster_mode=True)


def test_raster_mode_is_off_by_default_and_the_analytic_row_is_unchanged(tmp_path):
    p = make_npz(tmp_path, n=500)
    ld = PairedT5DataLoader(p, B=4, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="train", val_fraction=0.02,
                            verbose=False)
    _, tgt = ld.next_batch()
    assert tgt.shape == (4, 64) and (tgt[:, DEC_LEN:] == PAD).all()
