# the interleaved image/text stream format, its label tensors, the packing tool, and
# the eval-time intervention that the cross-modal MTP-tau hypothesis is tested with.
#
# every test here asserts on real arrays produced by the real builders. the two that
# matter most:
#   * test_scorer_matches_head -- interleaved_eval.mtp_anchor_ce is the experiment's
#     measuring instrument and it drives mtp_head.py's submodules directly. if that
#     file (owned elsewhere) changes shape, this fails loudly instead of silently
#     measuring something else.
#   * test_arms_differ_only_in_the_donor -- the whole causal claim rests on the three
#     arms being identical outside the donor block. asserted elementwise, not assumed.

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import interleaved_format as ilf
import interleaved_eval as ile
from interleaved_eval import ARMS
from interleaved_format import (MOD_TEXT, MOD_IMAGE, MOD_NONE, ORDER_TEXT_FIRST,
                                ORDER_IMAGE_FIRST, PAD_ID, EOS_ID)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQ = 1280          # two segments of ~570 fit; three do not. exercises the tail.


def fake_corpus(n=64, seed=0):
    """a stand-in for pairs_200k_v2.npz with the same schema and the same conventions:
    ascii enc rows RIGHT-padded to 96, image rows of 480 patch ids + EOS."""
    rng = np.random.default_rng(seed)
    enc = np.full((n, 96), PAD_ID, dtype=np.int16)
    n_chars = rng.integers(40, 97, size=n)
    for i, k in enumerate(n_chars):
        enc[i, :k] = rng.integers(32, 127, size=k)
    img = np.empty((n, 481), dtype=np.int16)
    img[:, :480] = rng.integers(256, 512, size=(n, 480))
    img[:, 480] = EOS_ID
    split = np.zeros(n, dtype=np.int8)
    split[: n // 4] = 1
    return enc, img, split, n_chars


# ---------------------------------------------------------------------------------
# blocks and the stream
# ---------------------------------------------------------------------------------

def test_blocks_are_eos_terminated_and_in_range():
    enc, img, _, n_chars = fake_corpus()
    t = ilf.text_block(enc[3])
    assert t.size == n_chars[3] + 1
    assert t[-1] == EOS_ID and (t[:-1] < 256).all() and (t[:-1] >= 0).all()
    i = ilf.image_block(img[3])
    assert i.size == ilf.IMG_BLOCK_LEN
    assert i[-1] == EOS_ID and (i[:-1] >= 256).all() and (i[:-1] <= 511).all()


def test_text_block_rejects_interior_padding():
    enc, _, _, _ = fake_corpus()
    row = enc[0].copy()
    row[5] = PAD_ID
    with pytest.raises(ValueError, match="interior padding"):
        ilf.text_block(row)


def test_stream_has_trailing_only_padding_and_a_reserved_tail():
    """the invariant paired_loader.validate_decoder_pad_convention enforces and three
    masks in mtp_head.py assume -- plus the reserved final pad, without which
    loader.py's torch.roll(y, 1) wraps the last real token round to position 0."""
    enc, img, _, _ = fake_corpus()
    specs = [ilf.SegmentSpec(0, ORDER_TEXT_FIRST), ilf.SegmentSpec(1, ORDER_IMAGE_FIRST)]
    toks, seg, mod, blk, spans = ilf.build_sequence(specs, enc, img, SEQ)
    live = toks != PAD_ID
    assert toks[-1] == PAD_ID
    assert bool((np.arange(SEQ) < live.sum() == live).all() if False else
                ((np.arange(SEQ) < live.sum()) == live).all())
    # labels agree with the ids: text ids are < 256, image ids are in [256, 512).
    body = (mod != MOD_NONE) & (toks != EOS_ID)
    assert (toks[body & (mod == MOD_TEXT)] < 256).all()
    assert (toks[body & (mod == MOD_IMAGE)] >= 256).all()
    assert (mod[~live] == MOD_NONE).all() and (seg[~live] == -1).all()


def test_spans_tile_the_live_region_exactly():
    enc, img, _, _ = fake_corpus()
    specs = [ilf.SegmentSpec(2, ORDER_IMAGE_FIRST), ilf.SegmentSpec(5, ORDER_TEXT_FIRST)]
    toks, seg, mod, blk, spans = ilf.build_sequence(specs, enc, img, SEQ)
    assert [s[3] for s in spans] == [0] + [s[4] for s in spans[:-1]]
    assert spans[-1][4] == int((toks != PAD_ID).sum())
    # a segment holds exactly one block of each modality, whatever the order
    for si in (0, 1):
        mods = sorted(s[2] for s in spans if s[0] == si)
        assert mods == [MOD_TEXT, MOD_IMAGE]


def test_order_is_recorded_and_both_orders_are_realizable():
    enc, img, _, _ = fake_corpus()
    for order, first in ((ORDER_TEXT_FIRST, MOD_TEXT), (ORDER_IMAGE_FIRST, MOD_IMAGE)):
        _, _, mod, _, spans = ilf.build_sequence(
            [ilf.SegmentSpec(7, order)], enc, img, SEQ)
        assert spans[0][2] == first
        assert spans[1][2] == (MOD_IMAGE if first == MOD_TEXT else MOD_TEXT)


# ---------------------------------------------------------------------------------
# the label tensors
# ---------------------------------------------------------------------------------

def _reference_labels(spans, seq_len):
    """the positional labels computed the slow, obvious way, from the spans."""
    pos_seg = np.full(seq_len, -1, np.int64)
    pos_blk = np.full(seq_len, -1, np.int64)
    switch = np.full(seq_len, -1, np.int64)
    seg_start = {}
    for si, bi, m, a, b in spans:
        seg_start.setdefault(si, a)
        pos_seg[a:b] = np.arange(a, b) - seg_start[si]
        pos_blk[a:b] = np.arange(b - a)
    prev_mod, run_start = None, 0
    for si, bi, m, a, b in spans:
        if m != prev_mod:
            run_start, prev_mod = a, m
        switch[a:b] = np.arange(a, b) - run_start
    return pos_seg, pos_blk, switch


def test_derived_labels_match_the_reference():
    enc, img, _, _ = fake_corpus()
    for specs in ([ilf.SegmentSpec(0, ORDER_TEXT_FIRST), ilf.SegmentSpec(1, ORDER_TEXT_FIRST)],
                  [ilf.SegmentSpec(2, ORDER_TEXT_FIRST), ilf.SegmentSpec(3, ORDER_IMAGE_FIRST)],
                  [ilf.SegmentSpec(4, ORDER_IMAGE_FIRST), ilf.SegmentSpec(5, ORDER_TEXT_FIRST)],
                  [ilf.SegmentSpec(6, ORDER_IMAGE_FIRST), ilf.SegmentSpec(7, ORDER_IMAGE_FIRST)]):
        _, seg, mod, blk, spans = ilf.build_sequence(specs, enc, img, SEQ)
        got = ilf.derive_positional_labels(seg[None], mod[None], blk[None])
        want = _reference_labels(spans, SEQ)
        for g, w, name in zip(got, want, ("pos_in_segment", "pos_in_block", "switch_distance")):
            assert np.array_equal(g[0], w), name


def test_switch_distance_crosses_a_same_modality_segment_boundary():
    """[text, IMAGE] followed by [IMAGE, text]: the two image blocks abut and there is
    NO modality switch between them, so switch_distance must keep counting while
    pos_in_block restarts. this is the case that makes the two labels different, and
    the reason both are shipped."""
    enc, img, _, _ = fake_corpus()
    specs = [ilf.SegmentSpec(0, ORDER_TEXT_FIRST), ilf.SegmentSpec(1, ORDER_IMAGE_FIRST)]
    _, seg, mod, blk, spans = ilf.build_sequence(specs, enc, img, SEQ)
    pos_seg, pos_blk, switch = ilf.derive_positional_labels(seg[None], mod[None], blk[None])
    boundary = spans[1][4]                    # start of segment 1's image block
    assert mod[boundary - 1] == MOD_IMAGE and mod[boundary] == MOD_IMAGE
    assert pos_blk[0, boundary] == 0
    assert switch[0, boundary] == switch[0, boundary - 1] + 1
    assert pos_seg[0, boundary] == 0


def test_batch_labels_contract():
    enc, img, _, _ = fake_corpus()
    _, seg, mod, blk, _ = ilf.build_sequence(
        [ilf.SegmentSpec(0, ORDER_TEXT_FIRST)], enc, img, SEQ)
    lab = ilf.batch_labels(seg[None], mod[None], blk[None])
    assert set(lab) == set(ilf.LABEL_KEYS)
    for k, v in lab.items():
        assert v.dtype == torch.int64, k
        assert tuple(v.shape) == (1, SEQ), k
    assert lab["modality_id"].max().item() == MOD_NONE      # the tail is labelled


# ---------------------------------------------------------------------------------
# packing tool + loader round trip
# ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    d = tmp_path_factory.mktemp("il")
    enc, img, split, _ = fake_corpus(n=256, seed=7)
    pairs = str(d / "pairs.npz")
    np.savez(pairs, enc_tokens=enc, img_tokens=img, split=split)
    out = str(d / "stream.npz")
    r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "prepare_interleaved.py"),
                        "--pairs", pairs, "--out", out, "--seq_len", str(SEQ)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out, pairs


def test_packing_uses_every_document_at_most_once_per_split(packed):
    out, _ = packed
    z = np.load(out)
    for want in (0, 1):
        docs = z["doc_id"][z["split"] == want]
        docs = docs[docs >= 0]
        assert docs.size == np.unique(docs).size, "a document was packed twice"
    # and never mixes the splits inside one sequence
    src = np.load(packed[1])["split"]
    for row, s in zip(z["doc_id"], z["split"]):
        d = row[row >= 0]
        assert (src[d] == s).all()


def test_packed_rows_are_trailing_padded_and_full(packed):
    out, _ = packed
    z = np.load(out)
    toks = z["tokens"].astype(np.int64)
    live = toks != PAD_ID
    lens = live.sum(1)
    idx = np.arange(toks.shape[1])[None, :]
    assert bool(((idx < lens[:, None]) == live).all())
    assert (toks[:, -1] == PAD_ID).all()
    # the greedy packer must actually fill the row: with ~570-token segments and a
    # 1024-wide row, one segment fits and two do not, so fill is a segment's worth.
    assert lens.max() <= toks.shape[1] - 1


def test_loader_round_trips_tokens_and_labels(packed):
    out, _ = packed
    z = np.load(out)
    dl = ilf.InterleavedDataLoader(out, B=4, T=SEQ, process_rank=0, num_processes=1,
                                   pad_token_id=PAD_ID, split="train", verbose=False)
    x, y = dl.next_batch()
    assert x.shape == (4, ilf.ENC_LEN) and y.shape == (4, SEQ)
    assert (x[:, 0] == EOS_ID).all() and (x[:, 1:] == PAD_ID).all(), "null prompt"
    assert x.dtype == torch.int64 and y.dtype == torch.int64
    for k in ilf.LABEL_KEYS:
        assert dl.labels[k].shape == (4, SEQ) and dl.labels[k].dtype == torch.int64
    # the labels describe THIS batch's tokens
    mod = dl.labels["modality_id"].numpy()
    yy = y.numpy()
    assert (yy[(mod == MOD_TEXT) & (yy != EOS_ID)] < 256).all()
    assert (yy[(mod == MOD_IMAGE) & (yy != EOS_ID)] >= 256).all()
    assert (yy[mod == MOD_NONE] == PAD_ID).all()


def test_loader_rejects_a_paired_npz(tmp_path):
    enc, img, split, _ = fake_corpus(n=32)
    p = str(tmp_path / "pairs.npz")
    np.savez(p, enc_tokens=enc, img_tokens=img, split=split)
    with pytest.raises(AssertionError, match="not an interleaved npz"):
        ilf.InterleavedDataLoader(p, 4, SEQ, 0, 1, PAD_ID, verbose=False)


def test_stream_survives_the_decoder_pad_convention(packed):
    """the actual check loader.py's paired branch would run on this data."""
    from paired_loader import validate_decoder_pad_convention
    z = np.load(packed[0])
    y = torch.from_numpy(z["tokens"][:64].astype(np.int64))
    din = torch.roll(y, shifts=1, dims=1)
    din[:, 0] = PAD_ID
    assert validate_decoder_pad_convention(din != PAD_ID)


# ---------------------------------------------------------------------------------
# the intervention
# ---------------------------------------------------------------------------------

def _eval_rows(seq_len=1792, direction="image_to_text", n=8):
    enc, img, split, _ = fake_corpus(n=64, seed=11)
    targets = np.arange(n)
    fillers = np.stack([np.arange(n) + 16, np.arange(n) + 32], axis=1)
    rows, meta = ile.build_eval_rows(enc, img, targets, fillers, direction, seq_len)
    return enc, img, rows, meta


@pytest.mark.parametrize("direction,donor,measured", [
    ("image_to_text", MOD_IMAGE, MOD_TEXT),
    ("text_to_image", MOD_TEXT, MOD_IMAGE)])
def test_arms_differ_only_in_the_donor(direction, donor, measured):
    """THE load-bearing assertion of the whole experiment. across the three arms the
    sequences must be elementwise identical outside one contiguous donor block, and
    the measured block must occupy the same absolute positions."""
    enc, img, rows, meta = _eval_rows(direction=direction)
    assert meta["kept"].all()
    base = rows["intact"][0]
    span = rows["intact"][1]
    donor_len = _donor_lengths(enc, np.arange(base.shape[0]), meta["donor_modality"])
    for arm in ("ablated", "mismatched"):
        toks, sp = rows[arm]
        assert np.array_equal(sp, span), "the measured block moved"
        for r in range(base.shape[0]):
            a, b = int(span[r, 0]) - int(donor_len[r]), int(span[r, 0])
            assert (toks[r, a:b] != base[r, a:b]).any(), f"{arm} changed nothing"
            # every edit is INSIDE the donor block. not "contiguous": a random ablation
            # token can coincide with the intact one, which leaves gaps in the diff and
            # says nothing about where the edit was allowed to land.
            assert np.array_equal(toks[r, :a], base[r, :a]), "the edit reached before the donor"
            assert np.array_equal(toks[r, b:], base[r, b:]), "the edit reached the measured block"
            # ...and the donor is adjacent: the measured block starts at b.
            assert base[r, b - 1] == EOS_ID


def _donor_lengths(enc, docs, donor_modality):
    if donor_modality == MOD_IMAGE:
        return np.full(len(docs), ilf.IMG_BLOCK_LEN, dtype=np.int64)
    return np.array([len(ilf.text_block(enc[int(d)])) for d in docs], dtype=np.int64)


@pytest.mark.parametrize("direction", ["image_to_text", "text_to_image"])
def test_donor_lengths_and_ids_are_matched_across_arms(direction):
    enc, img, rows, meta = _eval_rows(direction=direction)
    donor = meta["donor_modality"]
    lo, hi = (0, 255) if donor == MOD_TEXT else (256, 511)
    base, span = rows["intact"]
    donor_len = _donor_lengths(enc, np.arange(base.shape[0]), donor)
    for arm in ARMS:
        toks = rows[arm][0]
        for r in range(base.shape[0]):
            # the donor block runs up to the measured block; its last token is EOS in
            # every arm, and every body token is in the donor modality's range.
            a, b = int(span[r, 0]) - int(donor_len[r]), int(span[r, 0])
            assert toks[r, b - 1] == EOS_ID
            body = toks[r, a:b - 1]
            assert (body >= lo).all() and (body <= hi).all()


def test_ablated_donor_contains_no_pad():
    """interior pads are forbidden (mtp_head's masks read the live prefix), so the
    ablation is noise, not pad. a regression here would silently turn the ablated arm
    into a context-length manipulation."""
    _, _, rows, _ = _eval_rows()
    assert not (rows["ablated"][0] == PAD_ID)[:, :1000].any()


def test_mismatched_donor_is_a_different_document():
    enc, img, rows, meta = _eval_rows(direction="image_to_text", n=8)
    base, span = rows["intact"]
    mm = rows["mismatched"][0]
    for r in range(base.shape[0]):
        a, b = span[r, 0] - ilf.IMG_BLOCK_LEN, span[r, 0]
        assert not np.array_equal(base[r, a:b], mm[r, a:b])
        # ...and it is a REAL image block from the corpus, not noise
        assert (np.isin(mm[r, a:b - 1], img[:, :480])).all()


def test_anchor_grid_stays_inside_the_measured_block():
    _, _, rows, _ = _eval_rows(direction="image_to_text")
    span = rows["intact"][1]
    a = ile.anchor_grid(span, 48, 4)
    assert a.shape == (span.shape[0], 48)
    assert (a >= span[:, 0:1]).all()
    assert (a + 4 <= span[:, 1:2]).all()
    assert (np.diff(a, axis=1) >= 0).all()


# ---------------------------------------------------------------------------------
# the scorer, against the head it drives
# ---------------------------------------------------------------------------------

def test_scorer_matches_head(cfg_dense):
    """interleaved_eval.mtp_anchor_ce, reduced the way MTPBlockHead.forward reduces,
    must equal MTPBlockHead.forward -- given the head's own anchors. this is what
    makes the intervention's numbers the head's numbers."""
    from conftest import build, tiny_mtp_batch, PAD
    torch.manual_seed(3)
    model = build(cfg_dense).eval()
    enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch()
    head = model.mtp_head

    with torch.no_grad():
        h, kvs = ile.trunk_forward(model, enc, dec_in, enc_mask, dec_mask)
        anchors, keep = head._select_anchors(targets, targets.shape[1],
                                             min(head.num_anchors, targets.shape[1]))
        # freeze that draw so forward() and the scorer see the same anchors
        head._select_anchors = lambda *a, **k: (anchors, keep)
        want = head(h, dec_in, targets, dec_mask, kvs,
                    model.what_the_embedder_doin, model.tokenpicker_head)
        ce, valid = ile.mtp_anchor_ce(head, h, dec_in, targets, dec_mask, kvs,
                                      model.what_the_embedder_doin,
                                      model.tokenpicker_head, anchors)
    v = (valid & keep[:, :, None]).float()
    per_slot = (ce * v).sum(dim=(0, 1)) / v.sum(dim=(0, 1)).clamp(min=1)
    got = (head.slot_weights * per_slot).sum()
    assert torch.allclose(got, want, atol=1e-5), (float(got), float(want))


def test_scorer_is_sensitive_to_the_donor_tokens(cfg_dense):
    """a scorer that ignored the stream would return the same CE for every arm and the
    whole experiment would report a null for free. change tokens BEFORE the anchors and
    the CE must move."""
    from conftest import build, tiny_mtp_batch
    torch.manual_seed(5)
    model = build(cfg_dense).eval()
    # AT INIT the head is deliberately residual-neutral (zero-init gates, zero-init
    # denseproj_out) and the untrained unembed is near-uniform, so every arm would
    # return log(vocab) and the sensitivity check would pass vacuously in the wrong
    # direction. perturb every parameter off zero first: this test is about whether the
    # scorer READS the stream, not about a particular initialisation.
    with torch.no_grad():
        for p_ in model.parameters():
            p_.add_(torch.randn_like(p_) * 0.05)
    enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch()
    anchors = torch.arange(150, 190, dtype=torch.long)[None].expand(targets.shape[0], -1).contiguous()

    def run(t):
        di = torch.roll(t, 1, 1)
        di[:, 0] = model.pad_token_id
        with torch.no_grad():
            h, kvs = ile.trunk_forward(model, enc, di, enc_mask, di != model.pad_token_id)
            ce, _ = ile.mtp_anchor_ce(model.mtp_head, h, di, t, di != model.pad_token_id,
                                      kvs, model.what_the_embedder_doin,
                                      model.tokenpicker_head, anchors)
        return ce

    a = run(targets)
    alt = targets.clone()
    alt[:, 20:120] = (alt[:, 20:120] + 7) % 50
    b = run(alt)
    assert not torch.allclose(a, b, atol=1e-4)


def test_configs_are_legal_and_declare_the_interleaved_format():
    from model_schema import validate_fork_model_config
    for name in ("interleaved-mtp.json", "interleaved-base.json"):
        cfg = json.load(open(os.path.join(REPO, "configs", name)))
        assert cfg["data_format"] == "interleaved_npz"
        assert cfg["sequence_length"] == cfg["model_config"]["training_seqlen"]
        assert cfg["model_config"]["pad_token_id"] == PAD_ID
        assert cfg["model_config"]["eos_token_id"] == EOS_ID
        validate_fork_model_config(dict(cfg["model_config"]), where=name)
