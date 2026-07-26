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
# a tiny stand-in for the corpus's page geometry (the real one is 128x256x3).
PAGE_H, PAGE_W, N_CH = 8, 16, 3


def make_npz(tmp_path, n=500, with_split=False, val_fraction=0.02):
    """the corpus shape: enc_tokens + `img`, the JPEG XL q90 DECODE as uint8 samples.

    there is no `img_tokens` and no decoder target row. under the one codec the decoder
    targets are an argmax over the codec's own parameters, rebuilt every step."""
    enc = np.tile(np.arange(n, dtype=np.int16)[:, None], (1, 16))
    img = np.zeros((n, PAGE_H, PAGE_W, N_CH), dtype=np.uint8)
    img[:, 0, 0, 0] = (np.arange(n) % 256).astype(np.uint8)
    path = str(tmp_path / "pairs.npz")
    kw = {}
    if with_split:
        s = np.zeros(n, dtype=np.int8)
        s[:50] = 1
        kw["split"] = s
    np.savez(path, enc_tokens=enc, img=img, **kw)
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


def test_the_batch_is_the_image_and_only_the_image(tmp_path):
    """ONE MODE. the second element is the q90 decode as uint8 samples -- not padded, not
    truncated, not a decoder target row. `raster_mode` is deleted along with the analytic
    480-token bit-packed row it switched between."""
    p = make_npz(tmp_path, n=200)
    tr = PairedT5DataLoader(p, B=4, T=64, process_rank=0, num_processes=1,
                            pad_token_id=PAD, split="train", verbose=False)
    enc, img = tr.next_batch()
    assert img.shape == (4, PAGE_H, PAGE_W, N_CH)
    assert img.dtype == torch.uint8, "uint8 across the bus; /255 happens on the device"
    assert not hasattr(tr, "raster_mode")
    # and it is what the codec's one adapter consumes.
    import srvq
    samples = srvq.samples_from_uint8(img)
    assert samples.dtype == torch.float32
    assert float(samples.min()) >= 0.0 and float(samples.max()) <= 1.0


def test_a_corpus_without_the_image_is_refused_loudly(tmp_path):
    """a corpus built with --store_pixels no carries only the JPEG XL bitstreams. there is
    NO fallback path: silently training on a different representation is exactly the
    failure this loader exists to make impossible."""
    n = 64
    np.savez(str(tmp_path / "nopix.npz"),
             enc_tokens=np.zeros((n, 16), dtype=np.int16),
             jxl_data=np.zeros(8, dtype=np.uint8))
    with pytest.raises(ValueError, match="no 'img' array"):
        PairedT5DataLoader(str(tmp_path / "nopix.npz"), B=4, T=64, process_rank=0,
                           num_processes=1, pad_token_id=PAD, split="train", verbose=False)


def test_a_flat_image_array_is_refused(tmp_path):
    """[N, L] is the shape the retired bit-packing had. it is not an image."""
    n = 64
    np.savez(str(tmp_path / "flat.npz"),
             enc_tokens=np.zeros((n, 16), dtype=np.int16),
             img=np.zeros((n, 481), dtype=np.uint8))
    with pytest.raises(ValueError, match=r"img must be \[N, page_h"):
        PairedT5DataLoader(str(tmp_path / "flat.npz"), B=4, T=64, process_rank=0,
                           num_processes=1, pad_token_id=PAD, split="train", verbose=False)


# ---------------------------------------------------------------------------------
# THE DECODER-PAD CONVENTION IS STILL CHECKED, JUST NOT HERE.
#
# `validate_decoder_pad_convention` survives in paired_loader.py and is exercised by
# tests/test_srvq.py against the row srvq.SRVQCodec.build_decoder_stream BUILDS, at both
# extremes of the presence-prefix curriculum. it left this file with the npz-shipped
# decoder row, because this loader no longer produces one.
#
# the data-prep fault-tolerance tests (render_batch bisecting around a bad snippet) moved
# to tests/test_jxl_renderer.py along with the renderer itself. they were never loader
# tests.
# ---------------------------------------------------------------------------------
