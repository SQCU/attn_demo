# paired_loader.py -- the (ascii encoder rows, continuous-tone image) npz loader for the
# tinystories->latex-image task, lifted out of loader.py so it can be imported and
# TESTED without executing loader.py's module-scope training script.
#
# what changed vs the version that lived in loader.py (2026-07-24 audit):
#   * there is a real held-out validation split. loader.py aliased `val_loader =
#     train_loader`, which (a) validated on training data and (b) shared the mutable
#     `self.pos`/`self.perm`, so every validation pass silently consumed and reset the
#     training permutation mid-epoch. both runs' "val loss" was train loss.
#   * process_rank/num_processes actually shard. the old __init__ accepted them,
#     seeded its rng with process_rank, and then handed every rank the SAME N rows in
#     a different order -- num_processes ranks each doing a full pass over the whole
#     dataset per "epoch".
#   * the split is derived from a FIXED seed independent of rank/run, so train and val
#     are disjoint for every rank and stable across runs and restarts. if the npz was
#     built by a prepare script that recorded its own split (key "split": 0=train,
#     1=val), that split wins -- provenance beats re-derivation.

import os

import numpy as np
import torch

# fixed forever: changing it re-shuffles which rows are held out and silently makes
# old and new runs' val numbers incomparable.
SPLIT_SEED = 20260724


def derive_split(n, val_fraction, seed=SPLIT_SEED):
    """deterministic held-out mask [n] bool (True = validation). pure function of
    (n, val_fraction, seed) so every rank and every restart agrees."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    is_val = np.zeros(n, dtype=bool)
    is_val[perm[:n_val]] = True
    return is_val


def validate_decoder_pad_convention(decoder_padding_mask, sample_rows=None):
    """the "key 0 is always pad, padding is trailing-only" invariant, checked ONCE.

    three places in mtp_head.py's masks depend on it (anchors are forced >= 1 so no
    attention row is fully masked; the causal-prefix and windowed masks both assume the
    live region is a contiguous prefix). the deleted decomposed arm depended on it in a
    fourth, uglier way -- it used dec_pad.long().sum(-1) as a LAST INDEX, which is only
    the last index when padding is trailing-only.

    this is a property of the DATASET, so it is validated at loader-construction time on
    a sample of rows rather than inside forward() on every step forever: a per-step
    .any() over a device tensor is a host-device sync in the hot path, which costs more
    than the bug it guards against.

    decoder_padding_mask: bool [N, T], True = real token."""
    import torch as _torch
    m = _torch.as_tensor(decoder_padding_mask).bool()
    if sample_rows is not None and m.size(0) > sample_rows:
        m = m[:sample_rows]
    if bool(m[:, 0].any()):
        row = int(_torch.nonzero(m[:, 0])[0])
        raise ValueError(
            f"decoder position 0 is a real token in row {row}. this data path violates "
            f"the rolled-in-pad convention the MTP head's masks assume; anchors are "
            f"forced to >= 1 and position 0 would be silently unlearnable.")
    # trailing-only: after the rolled-in pad at 0, once a row goes pad it must stay pad.
    body = m[:, 1:]
    lengths = body.long().sum(dim=1)
    idx = _torch.arange(body.size(1))[None, :]
    prefix = idx < lengths[:, None]
    if not bool((prefix == body).all()):
        row = int(_torch.nonzero((prefix != body).any(dim=1))[0])
        raise ValueError(
            f"row {row} has interior padding. every mask in mtp_head.py assumes the live "
            f"region is a contiguous prefix; interior pads make the arms disagree about "
            f"which keys are live, silently.")
    return True


class PairedT5DataLoader:
    """Paired seq2seq batches from a prebuilt npz: ascii encoder rows + the image.

    Built for the tinystories->latex-render task (data/prepare_tinystories_jxl.py):
        enc_data/enc_offsets      packed ascii ids, ONE WHOLE STORY per row
        img        [N, page_h, page_w, 3] uint8  THE JPEG XL q90 DECODE

    next_batch() returns (enc [B, enc_len] int64, img [B, page_h, page_w, 3] uint8).

    THERE IS ONE MODE.  The second element is always the IMAGE -- the source the one
    codec encodes -- and never a decoder target row: under SRVQ the decoder targets are an
    argmax over the codec's own parameters, rebuilt every step by
    srvq.SRVQCodec.build_decoder_stream, so this loader has no target row to pad or
    truncate.  The `raster_mode=False` branch that produced analytic 480-token bit-packed
    decoder rows is DELETED with the bit-packing it served; so is the one-time
    `validate_raster_batch` check, which asserted that every token lay in the 256..511
    byte range that packing needed.  uint8 samples have no such convention to violate.

    The decoder-row conventions the MTP head's masks assume (rolled-in pad at position 0,
    trailing-only padding) are still validated once per run -- in loader.main, against the
    row build_decoder_stream actually builds, at both extremes of the curriculum.  See
    `validate_decoder_pad_convention` above, which this class no longer calls because it
    no longer produces such a row."""

    def __init__(self, npz_path, B, T, process_rank, num_processes, pad_token_id,
                 split="train", val_fraction=0.02, verbose=True):
        assert split in ("train", "val"), split
        assert num_processes >= 1 and 0 <= process_rank < num_processes
        self.B, self.T = B, T
        self.process_rank, self.num_processes = process_rank, num_processes
        self.pad_token_id = pad_token_id
        self.split = split
        data = np.load(npz_path)
        # THE ENCODER TEXT IS PACKED. one page is one WHOLE TinyStory, 100..5500 characters,
        # so the corpus stores the ascii as a flat run plus offsets rather than a
        # rectangular array that would be five-sixths PAD_ID. the rectangular view is built
        # here, once, from the whole story: nothing is truncated at build time and nothing
        # is truncated here. see data/prepare_tinystories_jxl.enc_matrix.
        if 'enc_data' in data.files:
            import sys as _sys
            _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             'data'))
            from prepare_tinystories_jxl import enc_matrix
            self.enc = enc_matrix(data['enc_data'], data['enc_offsets'],
                                  pad_id=int(data['pad_id']) if 'pad_id' in data.files
                                  else pad_token_id)
        else:
            self.enc = data['enc_tokens']
        if 'img' not in data.files:
            raise ValueError(
                f"{npz_path} has no 'img' array. the corpus stores the JPEG XL q90 DECODE "
                f"as img [N, page_h, page_w, 3] uint8; a corpus built with "
                f"--store_pixels no carries only the bitstreams and must be decoded first "
                f"(see data/prepare_tinystories_jxl.py). there is no fallback path here on "
                f"purpose -- silently training on a different representation is the "
                f"failure this loader exists to make impossible.")
        self.img = data['img']
        if self.img.ndim != 4:
            raise ValueError(
                f"img must be [N, page_h, page_w, channels], got shape {self.img.shape}")
        n_total = self.enc.shape[0]

        if 'split' in data.files:
            # prepare-script-recorded split (0 = train, 1 = val). authoritative.
            is_val = np.asarray(data['split']).astype(bool)
            assert is_val.shape[0] == n_total, "npz 'split' length != number of pairs"
            split_source = "npz"
        else:
            is_val = derive_split(n_total, val_fraction)
            split_source = f"derived(seed={SPLIT_SEED}, val_fraction={val_fraction})"
        want_val = (split == "val")
        self.indices = np.nonzero(is_val == want_val)[0]
        assert self.indices.size > 0, f"{split} split is empty ({n_total} pairs)"
        # rank shard: strided so every rank sees the same class distribution.
        self.indices = self.indices[process_rank::num_processes]
        self.N = self.indices.size
        assert self.N >= B, \
            f"rank {process_rank} {split} shard has {self.N} rows < batch {B}"

        # per-rank rng only affects ORDER within this rank's shard, never membership.
        # ONE-TIME dataset validation. the MTP head's masks assume a rolled-in pad at
        # decoder position 0 and trailing-only padding after it; that is a property of
        # this npz, so it is checked here (once, on a sample) instead of inside the
        # forward pass on every step.
        self.rng = np.random.default_rng(1234 + process_rank + (7919 if want_val else 0))
        if verbose:
            print(f"[Rank {process_rank}] PairedT5DataLoader({split}) from {npz_path}: "
                  f"{self.N}/{n_total} pairs, enc_len {self.enc.shape[1]}, "
                  f"image {'x'.join(str(d) for d in self.img.shape[1:])}, "
                  f"split={split_source}")
        self.reset()

    def reset(self):
        self.perm = self.rng.permutation(self.N)
        self.pos = 0

    def next_batch(self):
        if self.pos + self.B > self.N:
            self.reset()
        sel = self.indices[self.perm[self.pos:self.pos + self.B]]
        self.pos += self.B
        enc = torch.from_numpy(self.enc[sel].astype(np.int64))
        # THE IMAGE, as recorded: uint8 sRGB, the q90 decode. kept uint8 across the
        # host->device transfer (4x less traffic than float32) and divided by 255 on the
        # device by srvq.samples_from_uint8, which is the one place the [0, 1] convention
        # is stated.
        img = torch.from_numpy(np.ascontiguousarray(self.img[sel]))
        return enc, img
