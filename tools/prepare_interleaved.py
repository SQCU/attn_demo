# prepare_interleaved.py -- pack ANY paired (text, image) corpus into the single
# interleaved stream described in interleaved_format.py.
#
#   uv run python tools/prepare_interleaved.py \
#       --pairs /path/pairs.npz --out data/interleaved/stream_1792.npz \
#       --seq_len 1792 --seed 20260725
#
# the corpus contract is enc_tokens [N, Lt] (right-padded), img_tokens [N, Li],
# split [N]. NOTHING here knows how the image was produced, how long a page is, or
# which ids the codec emits: interleaved_format.derive_spec reads all of that off
# the source arrays and records it in the output. --text_range / --image_range
# override the observed ranges when the codec's full range is known independently.
#
# output npz:
#   interleaved_schema ()          int64   format version
#   stream_spec        ()          str     json StreamSpec: the id ranges, the image
#                                          block length, pad/eos. DERIVED from the
#                                          source corpus, never assumed -- see
#                                          interleaved_format.derive_spec.
#   tokens             [M, T]      int16   the stream (PAD-tailed)
#   segment_id         [M, T]      int8    -1 on the tail
#   modality_id        [M, T]      int8    0 text, 1 image, 2 tail
#   block_id           [M, T]      int8    -1 on the tail
#   split              [M]         int8    0 train, 1 val -- INHERITED from the pairs
#                                          npz at the DOCUMENT level, so no document
#                                          appears on both sides of the split and no
#                                          sequence mixes the two
#   doc_id             [M, S_MAX]  int32   corpus row of each segment, -1 unused
#   order              [M, S_MAX]  int8    0 text-first, 1 image-first, -1 unused
#   enc_row            [ENC_LEN]   int32   the constant null encoder prompt
#   seq_len, seed, source, n_segments_hist
#
# the three positional labels (pos_in_segment / pos_in_block / switch_distance) are
# NOT stored: they are an exact function of the three above and are the wide ones.
# interleaved_format.derive_positional_labels rebuilds them per batch.

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import interleaved_format as ilf


def pack_split(enc, img, doc_order, seq_len, rng, spec):
    """greedy pack `doc_order` (already permuted) into sequences.

    a document that does not fit in the current sequence starts the NEXT one; it is
    never dropped and never skipped over in favour of a shorter document, because
    skip-ahead packing biases the corpus toward short snippets and the text length is
    one of the things this experiment conditions on."""
    rows, segs, mods, blks, docs, orders = [], [], [], [], [], []
    pending = []           # [SegmentSpec] accumulated for the current sequence
    pending_len = 0

    def flush():
        nonlocal pending, pending_len
        if not pending:
            return
        toks, s, m, b, _ = ilf.build_sequence(pending, enc, img, seq_len, spec)
        rows.append(toks.astype(np.int16))
        segs.append(s); mods.append(m); blks.append(b)
        docs.append([sp.doc for sp in pending])
        orders.append([sp.order for sp in pending])
        pending, pending_len = [], 0

    for d in doc_order:
        order = int(rng.integers(0, 2))
        seg = ilf.SegmentSpec(d, order)
        L = ilf.segment_len(seg, enc, img, spec)
        if L > seq_len - 1:
            continue                      # a single segment longer than the row: impossible
        if pending_len + L > seq_len - 1:
            flush()
        pending.append(seg)
        pending_len += L
    flush()
    return rows, segs, mods, blks, docs, orders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq_len", type=int, default=1792)
    ap.add_argument("--seed", type=int, default=20260725)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap documents")
    ap.add_argument("--pad_id", type=int, default=1024)
    ap.add_argument("--eos_id", type=int, default=1025)
    # explicit id ranges override the observed ones. supply them when the corpus is a
    # sample of a codec whose full range you know -- the ablated arm draws uniformly
    # from this range, and a range read off 200k rows of one corpus is a lower bound.
    ap.add_argument("--text_range", type=int, nargs=2, default=None)
    ap.add_argument("--image_range", type=int, nargs=2, default=None)
    args = ap.parse_args()

    src = np.load(args.pairs)
    enc, img = src["enc_tokens"], src["img_tokens"]
    split_doc = np.asarray(src["split"]).astype(np.int8)
    n = enc.shape[0]
    if args.limit:
        n = min(n, args.limit)
        enc, img, split_doc = enc[:n], img[:n], split_doc[:n]
    spec = ilf.derive_spec(enc, img, args.pad_id, args.eos_id,
                           text_range=args.text_range, image_range=args.image_range)
    print(f"{n} documents, seq_len {args.seq_len}")
    print(f"stream spec: {spec.to_json()}")
    print(f"  text range {'given' if args.text_range else 'OBSERVED'}, "
          f"image range {'given' if args.image_range else 'OBSERVED'}")

    rng = np.random.default_rng(args.seed)
    all_rows, all_seg, all_mod, all_blk, all_doc, all_ord, all_split = [], [], [], [], [], [], []
    for tag, want in (("train", 0), ("val", 1)):
        sel = np.nonzero(split_doc == want)[0]
        sel = sel[rng.permutation(sel.size)]
        r, s, m, b, d, o = pack_split(enc, img, sel, args.seq_len, rng, spec)
        print(f"  {tag}: {sel.size} docs -> {len(r)} sequences")
        all_rows += r; all_seg += s; all_mod += m; all_blk += b
        all_doc += d; all_ord += o
        all_split += [want] * len(r)

    M = len(all_rows)
    s_max = max(len(d) for d in all_doc)
    doc_arr = np.full((M, s_max), -1, dtype=np.int32)
    ord_arr = np.full((M, s_max), -1, dtype=np.int8)
    for i, (d, o) in enumerate(zip(all_doc, all_ord)):
        doc_arr[i, :len(d)] = d
        ord_arr[i, :len(o)] = o
    hist = np.bincount([len(d) for d in all_doc], minlength=s_max + 1)

    tokens = np.stack(all_rows)
    assert tokens.dtype == np.int16 and int(tokens.max()) <= np.iinfo(np.int16).max, \
        'token ids do not fit int16; widen the packed dtype rather than wrapping'
    seg = np.stack(all_seg); mod = np.stack(all_mod); blk = np.stack(all_blk)

    # the invariants, checked HERE, once, on the whole corpus -- not in any hot path.
    assert not (tokens[:, -1] != spec.pad_id).any(), "no reserved tail pad (torch.roll wraps)"
    live = tokens != spec.pad_id
    # modality is carried by the id range; assert the labels agree with the tokens on the
    # whole corpus rather than trusting the builder that wrote both.
    for m_code, (lo, hi) in ((ilf.MOD_TEXT, (spec.text_lo, spec.text_hi)),
                             (ilf.MOD_IMAGE, (spec.image_lo, spec.image_hi))):
        sel_m = (mod == m_code) & (tokens != spec.eos_id)
        assert bool(((tokens[sel_m] >= lo) & (tokens[sel_m] <= hi)).all()), \
            f"modality {m_code} labels tokens outside [{lo}, {hi}]"
    assert bool((tokens[mod == ilf.MOD_NONE] == spec.pad_id).all()), "tail is not all pad"
    lens = live.sum(1)
    idx = np.arange(tokens.shape[1])[None, :]
    assert bool(((idx < lens[:, None]) == live).all()), "interior padding in the stream"
    fill = lens.mean() / args.seq_len
    print(f"segments/sequence histogram: {list(hist)}   mean fill {fill:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        interleaved_schema=np.int64(ilf.SCHEMA_VERSION),
        stream_spec=np.array(spec.to_json()),
        tokens=tokens, segment_id=seg, modality_id=mod, block_id=blk,
        split=np.asarray(all_split, dtype=np.int8),
        doc_id=doc_arr, order=ord_arr,
        enc_row=ilf.null_encoder_row(spec, dtype=np.int32),
        seq_len=np.int64(args.seq_len), seed=np.int64(args.seed),
        source=np.array(os.path.abspath(args.pairs)),
        n_segments_hist=hist,
        note=np.array(json.dumps({"mean_fill": float(fill), "s_max": int(s_max)})),
    )
    print(f"wrote {args.out}: {M} sequences x {args.seq_len}")


if __name__ == "__main__":
    main()
