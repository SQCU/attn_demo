# interleaved_format.py -- the single-stream interleaved image/text format, and the
# eval-time interventions that make the cross-modal MTP claim falsifiable.
#
# ==================================================================================
# WHAT THIS IS FOR
# ==================================================================================
# The DeepSeek-v3-style MTP hypothesis under test here:
#
#     if we interleave image and text tokens in a pretraining context, the image
#     tokens for a segment should give better MTP tau for that segment's text (and
#     vice versa), REGARDLESS of the order in which {image, text} are inserted.
#
# Two properties make it a test rather than a slope, and both are structural to this
# format, not to the analysis:
#
#   * CROSS-MODAL. "later positions are easier" is a within-modality position effect
#     and cannot produce a cross-modal one. The measured tokens are in modality M and
#     the manipulated tokens are in modality !M.
#   * ORDER-INVARIANT. Every segment draws its own modality order, so image->text and
#     text->image both exist in training AND in the eval at matched geometry. An
#     effect in one direction only is "one modality predicts the stream better", not
#     transfer, and this format refuses to let that read as a win.
#
# ==================================================================================
# THE STREAM LAYOUT
# ==================================================================================
# source corpus: ANY paired npz of the shape
#     enc_tokens [N, Lt] int   text modality ids, RIGHT-PADDED with pad_id
#     img_tokens [N, Li] int   image modality ids, optionally eos-terminated
#     split      [N]     int   0 train, 1 val
# where the two modalities occupy DISJOINT id ranges. Nothing here knows how the image
# was produced or how many tokens a page is.
#
# THIS IS A DELIBERATE REWRITE (2026-07-26). The first cut hardcoded the retired
# pdflatex -> 1-bit PBM -> 16-bytes-per-row pipeline: IMG_TOKENS = 480, image ids
# pinned to 256..511, text ids pinned to ascii 0..255. That corpus is gone (continuous
# tone, three augmentation arms, JPEG XL q90 decode IS the image), and the constants
# would have been silently wrong rather than loudly absent -- an image block of the
# wrong length still packs, and a noise donor drawn from 256..511 still looks like a
# donor. Everything corpus-specific now lives in StreamSpec, is DERIVED from the source
# npz by the packing tool, and is RECORDED in the packed npz so a reader never guesses.
#
# the image is a rendering OF that row's text, so the two modalities of one document
# carry (nearly) the same information -- which is exactly the mutual information the
# transfer claim predicts the model can move across the modality boundary. Two
# different documents share nothing but corpus statistics; that is the `mismatched`
# control.
#
# a BLOCK is one modality of one document, EOS-terminated:
#     text block  = the row's live (non-pad) prefix ++ [EOS]   (variable)
#     image block = spec.image_body_len ids ++ [EOS]           (fixed)
# a SEGMENT is one document's two blocks, in an order drawn per segment:
#     order 0 (TEXT_FIRST)  = [text block][image block]
#     order 1 (IMAGE_FIRST) = [image block][text block]
# a SEQUENCE is segments concatenated, greedily packed to `seq_len`, tail PAD.
#
# ---- DELIMITERS: the decision, and why ------------------------------------------
# NO NEW TOKEN IDS. The vocabulary already separates the modalities by RANGE (ascii
# 0-255, image patches 256-511) so a modality switch is self-delimiting from the ids
# alone; adding a <modality> token would hand the model a free switch detector and
# would also change the vocab, which four other things in this repo depend on.
#
# What is NOT self-delimiting is the END of a variable-length text block and the
# boundary between two same-modality blocks (segment [T,I] followed by segment [I,T]
# puts two image blocks adjacent). So EVERY block is terminated by EOS (1025), which
# the corpus already puts at the end of every image row. EOS is therefore the ONLY
# delimiter and it means exactly one thing: "this modality block ends here". A
# segment boundary is then inferable causally -- a segment holds exactly one block of
# each modality, so the second EOS of a segment closes it.
#
# JUDGEMENT CALL, worth reviewing: image blocks are FIXED at 481 tokens, so within a
# run of image blocks the boundary is also inferable from position arithmetic. That
# is a property of the corpus (every page is 128x30), not of this format, and it is
# harmless for the experiment: the `mismatched` arm holds ALL structure fixed --
# same lengths, same boundaries, same modality pattern, same everything except which
# document the donor tokens came from -- so no amount of structural predictability
# can produce a mismatched-vs-intact difference.
#
# ---- PACKING AND THE TAIL --------------------------------------------------------
# Documents are consumed from a fixed permutation, in order, one per segment. A
# sequence takes segments until the next one would not fit in `seq_len - 1`; the
# document that did not fit becomes segment 0 of the NEXT sequence (it is never
# dropped and never skipped over in favour of a shorter one -- skip-ahead packing
# would silently bias the corpus toward short snippets). The remainder of the row is
# PAD.
#
# Two invariants the rest of the repo depends on, and this packing satisfies:
#   * PADDING IS TRAILING-ONLY. paired_loader.validate_decoder_pad_convention
#     enforces it and three masks in mtp_head.py assume it. This is also why the
#     `ablated` intervention arm below uses NOISE and not PAD: a PAD id in the
#     interior of the stream would change which keys the MTP head's masks consider
#     live, and the ablation would be measuring mask geometry instead of content.
#   * AT LEAST ONE PAD AT THE END. loader.py builds decoder inputs with
#     torch.roll(y, 1), which WRAPS; reserving the last position guarantees the
#     wrapped element is a pad and nothing from the end of the row reappears at
#     position 0.
#
# ---- THE ENCODER SIDE ------------------------------------------------------------
# The trunk is a T5 (pgptlformer.forward_t5): there is an encoder and the decoder
# cross-attends to it. This experiment needs the interleaved stream to be the ONLY
# source of information about any document -- if the encoder carried the text, every
# decoder position could read segment B's text bidirectionally no matter what
# segment A contained, and the transfer test would measure nothing.
#
# So the encoder row is a constant NULL PROMPT: [EOS, PAD x (ENC_LEN-1)], identical
# for every row in the corpus. Exactly one live encoder key means cross-attention is
# a softmax over one element -- a constant bias vector added to every decoder
# position, carrying zero bits about the document -- and no attention row is fully
# masked (which would be a NaN). The model is a decoder-only AR model wearing the
# repo's T5 plumbing, which is what a DeepSeek-style MTP pretraining setup is.
#
# ==================================================================================
# WHAT A LONGER ROW COSTS  (read this before picking seq_len)
# ==================================================================================
# Interleaving buys the cross-modal test by making the row LONGER, and attention is
# O(T^2), so seq_len is the most expensive number in the config. The 2026-07-26 run at
# seq_len 1792 measured 2150 ms/step against 182 ms/step for the paired study at 512.
# Roughly 4-6x of that is arithmetic (3.5x the row, 1.75x the tokens); the rest is two
# structural things, and only one of them is this format's to fix.
#
#   * THE TRUNK NEVER USES FLASH ATTENTION. pgptlformer.create_attention_mask builds a
#     dense [B, T, T] bool and every block hands it to SDPA as `attn_mask`, which makes
#     the flash backend ineligible; loader.py disables math, so everything runs
#     mem_efficient with a mask read from HBM. The surcharge is B*T^2 bytes against a
#     K/V working set of 4*B*T*dim bytes -- T/(4*dim), which is 17% at T=512 and 58% at
#     T=1792. It is invisible at the paired study's length and dominant at this one.
#     Fixing it is a trunk change (pass is_causal=True and lean on the right-padding
#     paired_loader.validate_decoder_pad_convention already guarantees) and is NOT made
#     here. tests/test_interleaved_format.py carries the arithmetic.
#   * DEVICE BATCH. a ~10 GiB share of a shared GPU at T=1792 forced device_batch 4,
#     i.e. 16 accumulation micro-steps for the same tokens the paired study did in 4.
#     That is the argument for the shorter row the shipped configs declare.
#
# This module's own contribution to the step is bounded and tested: the loader emits
# ONE shape forever (variable segment counts live in label VALUES, never in a shape, so
# nothing recompiles), the null encoder batch is built once, and the label tensors are
# derived lazily so a run with the tau probe off never pays for them.
#
# ==================================================================================
# THE LABEL TENSORS  (contract with mtp_head.py's binned loss reduction)
# ==================================================================================
# batch_labels() returns a dict of torch.int64 tensors, each SHAPE [B, T], aligned
# with `targets` (position t of a label describes the token AT targets[:, t]):
#
#   "segment_id"       0..S-1, index of the segment within the sequence.   -1 = tail
#   "modality_id"      MOD_TEXT(0) | MOD_IMAGE(1) | MOD_NONE(2) = tail/pad
#   "block_id"         0 = first block of its segment, 1 = second.         -1 = tail
#   "pos_in_segment"   0-based offset within the segment.                  -1 = tail
#   "pos_in_block"     0-based offset within the modality block.           -1 = tail
#   "switch_distance"  tokens since the most recent MODALITY CHANGE; 0 on the first
#                      token after a switch. NOT the same as pos_in_block: when two
#                      same-modality blocks abut across a segment boundary the count
#                      continues across it, because no switch happened.
#                                                                          -1 = tail
#
# A block's terminating EOS carries the modality of the block it closes (it is that
# block's last token, and predicting it is part of predicting that modality).
#
# dtypes are int64 because that is what tensor.gather / one_hot / scatter_add want on
# an anchor index path; the npz stores them narrower and batch_labels widens once per
# batch on the host, alongside the token copy that already happens there.

import dataclasses
import json

import numpy as np
import torch

ENC_LEN = 8                   # the null prompt's width; see "THE ENCODER SIDE"

# modality codes
MOD_TEXT, MOD_IMAGE, MOD_NONE = 0, 1, 2
# segment modality orders
ORDER_TEXT_FIRST, ORDER_IMAGE_FIRST = 0, 1

# npz self-description. the loader refuses an npz that does not carry it, because the
# paired loader would happily read an interleaved npz as a pair and train nonsense.
SCHEMA_KEY = "interleaved_schema"
SCHEMA_VERSION = 2            # v1 hardcoded the retired 1-bit/480-token corpus

LABEL_KEYS = ("segment_id", "modality_id", "block_id",
              "pos_in_segment", "pos_in_block", "switch_distance")
# the three that are STORED; the other three are derived (see derive_positional_labels)
STORED_LABEL_KEYS = ("segment_id", "modality_id", "block_id")


@dataclasses.dataclass(frozen=True)
class StreamSpec:
    """everything about the stream that is a property of the CORPUS rather than of the
    interleaving. derived once by the packing tool, recorded in the npz, never guessed.

    the ranges are INCLUSIVE. they must be disjoint from each other and must not
    contain pad_id or eos_id -- otherwise a noise donor could emit a pad into the
    interior of the stream (which mtp_head's masks read as the end of the live prefix)
    or an eos in the middle of a block (which is the block delimiter)."""

    text_lo: int
    text_hi: int
    image_lo: int
    image_hi: int
    image_body_len: int        # ids per image block, NOT counting the EOS terminator
    pad_id: int
    eos_id: int

    def __post_init__(self):
        for name, lo, hi in (("text", self.text_lo, self.text_hi),
                             ("image", self.image_lo, self.image_hi)):
            if lo > hi:
                raise ValueError(f"{name} id range is empty: [{lo}, {hi}]")
            for special in ("pad_id", "eos_id"):
                v = getattr(self, special)
                if lo <= v <= hi:
                    raise ValueError(
                        f"{special}={v} lies inside the {name} id range [{lo}, {hi}]. a "
                        f"noise donor would emit it into the interior of the stream.")
        if self.text_lo <= self.image_hi and self.image_lo <= self.text_hi:
            raise ValueError(
                f"text [{self.text_lo}, {self.text_hi}] and image [{self.image_lo}, "
                f"{self.image_hi}] id ranges overlap. modality is carried by the id "
                f"range -- overlapping ranges make the stream not self-delimiting and "
                f"make the modality label unverifiable against the tokens.")
        if self.image_body_len < 1:
            raise ValueError(f"image_body_len={self.image_body_len}")

    @property
    def image_block_len(self):
        return self.image_body_len + 1

    def range_of(self, modality):
        return ((self.text_lo, self.text_hi) if modality == MOD_TEXT
                else (self.image_lo, self.image_hi))

    def to_json(self):
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @staticmethod
    def from_json(s):
        return StreamSpec(**json.loads(str(s)))


def derive_spec(enc_tokens, img_tokens, pad_id, eos_id,
                text_range=None, image_range=None):
    """read a StreamSpec off a paired corpus. explicit ranges win; otherwise the
    OBSERVED min/max of the live ids is used, and that is the honest estimate -- a
    codec that never emitted its extreme codes in this corpus has no other evidence
    of them here. the tool prints which it used."""
    enc = np.asarray(enc_tokens)
    img = np.asarray(img_tokens)
    # an image row may or may not already carry its EOS terminator.
    body = img[:, :-1] if bool((img[:, -1] == eos_id).all()) else img
    live_text = enc[(enc != pad_id) & (enc != eos_id)]
    if text_range is None:
        text_range = (int(live_text.min()), int(live_text.max()))
    if image_range is None:
        image_range = (int(body.min()), int(body.max()))
    return StreamSpec(text_lo=text_range[0], text_hi=text_range[1],
                      image_lo=image_range[0], image_hi=image_range[1],
                      image_body_len=int(body.shape[1]),
                      pad_id=int(pad_id), eos_id=int(eos_id))


def null_encoder_row(spec, enc_len=ENC_LEN, dtype=np.int64):
    """the constant encoder prompt. one live key, zero document information."""
    row = np.full(enc_len, spec.pad_id, dtype=dtype)
    row[0] = spec.eos_id
    return row


def text_block(enc_row, spec):
    """[live text ids ++ EOS] from one enc_tokens row. trailing pads stripped.

    the pads MUST be trailing-only in the source row; an interior pad would land
    inside the stream and break the trailing-only invariant the whole repo assumes,
    so it is checked here rather than discovered as a NaN in an attention row."""
    row = np.asarray(enc_row)
    live = row != spec.pad_id
    n = int(live.sum())
    if n and not bool(live[:n].all()):
        raise ValueError("enc row has interior padding; the stream would inherit it")
    return np.concatenate([row[:n].astype(np.int64),
                           np.array([spec.eos_id], dtype=np.int64)])


def image_block(img_row, spec):
    """[spec.image_body_len ids ++ EOS]. the terminator is REBUILT rather than trusted
    from the source row, so an intact, an ablated and a mismatched donor are identical
    in shape and in terminator whatever the source corpus did."""
    row = np.asarray(img_row)[:spec.image_body_len].astype(np.int64)
    if row.size != spec.image_body_len:
        raise ValueError(f"image row has {row.size} ids, spec says {spec.image_body_len}")
    return np.concatenate([row, np.array([spec.eos_id], dtype=np.int64)])


def noise_block(n_tokens, modality, rng, spec):
    """a same-length, same-modality, CONTENT-FREE donor: i.i.d. uniform ids from the
    modality's id range, EOS-terminated exactly like a real block.

    this is the `ablated` arm. it is NOT pad-filled: interior pads are forbidden (see
    the header), and a pad-filled donor would also shorten the live prefix, so the
    ablation would confound "no information" with "less context"."""
    lo, hi = spec.range_of(modality)
    body = rng.integers(lo, hi + 1, size=n_tokens - 1, dtype=np.int64)
    return np.concatenate([body, np.array([spec.eos_id], dtype=np.int64)])


# ==================================================================================
# building one sequence
# ==================================================================================

class SegmentSpec:
    """one segment's plan: which document, which modality order, and (optionally) an
    OVERRIDE for one of its two blocks -- which is the entire intervention mechanism.

    `override` is (modality, token_array); the named modality's block is replaced by
    the array verbatim. Everything else about the sequence -- the other block, the
    other segments, the packing, the lengths -- is untouched, so two sequences that
    differ only in an override differ ONLY in the donor's content."""

    __slots__ = ("doc", "order", "override")

    def __init__(self, doc, order, override=None):
        assert order in (ORDER_TEXT_FIRST, ORDER_IMAGE_FIRST)
        self.doc = int(doc)
        self.order = int(order)
        self.override = override


def segment_blocks(seg, enc_tokens, img_tokens, spec):
    """-> [(modality, tokens), (modality, tokens)] in stream order."""
    t = text_block(enc_tokens[seg.doc], spec)
    i = image_block(img_tokens[seg.doc], spec)
    if seg.override is not None:
        mod, toks = seg.override
        toks = np.asarray(toks, dtype=np.int64)
        if mod == MOD_TEXT:
            t = toks
        else:
            i = toks
    if seg.order == ORDER_TEXT_FIRST:
        return [(MOD_TEXT, t), (MOD_IMAGE, i)]
    return [(MOD_IMAGE, i), (MOD_TEXT, t)]


def segment_len(seg, enc_tokens, img_tokens, spec):
    return sum(len(b) for _, b in segment_blocks(seg, enc_tokens, img_tokens, spec))


def build_sequence(segs, enc_tokens, img_tokens, seq_len, spec):
    """concatenate `specs` into one [seq_len] stream + its stored labels.

    returns (tokens int64 [T], segment_id int8 [T], modality_id int8 [T],
             block_id int8 [T], spans) where `spans` is
    [(segment_index, block_index, modality, start, stop)] -- the geometry the
    intervention harness measures against, in absolute stream coordinates.

    raises if the specs do not fit in seq_len - 1 (the reserved tail pad); callers
    that pack greedily are expected to have checked."""
    toks = np.full(seq_len, spec.pad_id, dtype=np.int64)
    seg = np.full(seq_len, -1, dtype=np.int8)
    mod = np.full(seq_len, MOD_NONE, dtype=np.int8)
    blk = np.full(seq_len, -1, dtype=np.int8)
    spans = []
    cur = 0
    for si, one in enumerate(segs):
        for bi, (m, body) in enumerate(segment_blocks(one, enc_tokens, img_tokens, spec)):
            stop = cur + len(body)
            if stop > seq_len - 1:
                raise ValueError(f"segments overflow seq_len={seq_len}")
            toks[cur:stop] = body
            seg[cur:stop] = si
            mod[cur:stop] = m
            blk[cur:stop] = bi
            spans.append((si, bi, m, cur, stop))
            cur = stop
    return toks, seg, mod, blk, spans


# ==================================================================================
# label derivation (the three positional labels, from the three stored ones)
# ==================================================================================

def _cumcount(change):
    """[B, T] bool, True at every group start (and at column 0) -> [B, T] int64 offset
    within the current group. pure numpy, no python loop over T."""
    B, T = change.shape
    idx = np.arange(T, dtype=np.int64)[None, :]
    starts = np.where(change, idx, 0)
    np.maximum.accumulate(starts, axis=1, out=starts)
    return idx - starts


def derive_positional_labels(segment_id, modality_id, block_id):
    """(pos_in_segment, pos_in_block, switch_distance), each int64 [B, T], -1 on tail.

    kept OUT of the npz on purpose: they are an exact function of the three stored
    int8 arrays, they are the three WIDE ones (int16, ~230 MB each at 65k x 1792), and
    reconstructing them is three cumulative maxima over the batch on the host, next to
    the token copy that already happens there. tests/test_interleaved_format.py pins
    derive() against the builder's own bookkeeping."""
    seg = np.asarray(segment_id, dtype=np.int64)
    mod = np.asarray(modality_id, dtype=np.int64)
    blk = np.asarray(block_id, dtype=np.int64)
    tail = seg < 0

    def _changes(key):
        ch = np.empty(key.shape, dtype=bool)
        ch[:, 0] = True
        ch[:, 1:] = key[:, 1:] != key[:, :-1]
        return ch

    pos_seg = _cumcount(_changes(seg))
    pos_blk = _cumcount(_changes(seg * 4 + blk + 1))     # (segment, block) joint key
    switch = _cumcount(_changes(mod))
    for a in (pos_seg, pos_blk, switch):
        a[tail] = -1
    return pos_seg, pos_blk, switch


def batch_labels(segment_id, modality_id, block_id, device=None):
    """the dict handed to the MTP head's binned reduction. keys and semantics are
    documented at the top of this file; every value is torch.int64 [B, T]."""
    pos_seg, pos_blk, switch = derive_positional_labels(segment_id, modality_id, block_id)
    out = {
        "segment_id": np.asarray(segment_id, dtype=np.int64),
        "modality_id": np.asarray(modality_id, dtype=np.int64),
        "block_id": np.asarray(block_id, dtype=np.int64),
        "pos_in_segment": pos_seg,
        "pos_in_block": pos_blk,
        "switch_distance": switch,
    }
    tt = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}
    if device is not None:
        tt = {k: v.to(device) for k, v in tt.items()}
    return tt


# ==================================================================================
# the loader
# ==================================================================================

class InterleavedDataLoader:
    """(encoder rows, decoder target rows) from an interleaved npz, with the per-token
    label tensors of the batch available on `.labels` after every next_batch().

    Deliberately the SAME (x, y) arity as PairedT5DataLoader so loader.py's paired
    branch drives it with no second code path: x is the constant null prompt, y is the
    interleaved stream, already exactly seq_len wide. The labels ride alongside rather
    than through the return tuple, because the trainer's paired branch does not know
    about them and must not have to.

    TWO THINGS ARE NOT DONE PER BATCH, on purpose:
      * the null encoder row is the SAME [B, ENC_LEN] tensor every time. it was being
        rebuilt with np.tile + from_numpy on every next_batch(), i.e. once per
        gradient-accumulation micro-step, to produce a tensor that is a compile-time
        constant. it is built once in __init__.
      * the label tensors are LAZY. `labels` is a property that derives the three
        positional labelings on first access and caches per batch. training with the
        tau probe off never touches them, and deriving six [B, T] int64 tensors per
        micro-step for a consumer that does not exist is exactly the kind of quiet
        per-step host work this repo bans in the hot path."""

    def __init__(self, npz_path, B, T, process_rank, num_processes, pad_token_id,
                 split="train", verbose=True):
        assert split in ("train", "val"), split
        assert num_processes >= 1 and 0 <= process_rank < num_processes
        data = np.load(npz_path)
        assert SCHEMA_KEY in data.files, (
            f"{npz_path} is not an interleaved npz (no {SCHEMA_KEY!r}). the paired "
            f"loader would read it as an encoder/decoder pair and train nonsense.")
        assert int(data[SCHEMA_KEY]) == SCHEMA_VERSION, \
            f"interleaved schema v{int(data[SCHEMA_KEY])}, this code speaks v{SCHEMA_VERSION}"
        self.spec = StreamSpec.from_json(data["stream_spec"])
        assert pad_token_id == self.spec.pad_id, \
            f"stream was built with pad {self.spec.pad_id}, config says {pad_token_id}"
        self.B, self.T = B, T
        self.tokens = data["tokens"]
        assert self.tokens.shape[1] == T, \
            f"npz rows are {self.tokens.shape[1]} wide, config sequence_length is {T}"
        self.stored = {k: data[k] for k in STORED_LABEL_KEYS}
        self.enc_batch = torch.from_numpy(
            np.ascontiguousarray(np.tile(np.asarray(data["enc_row"]).astype(np.int64),
                                         (B, 1))))
        is_val = np.asarray(data["split"]).astype(bool)
        self.indices = np.nonzero(is_val == (split == "val"))[0][process_rank::num_processes]
        self.N = self.indices.size
        assert self.N >= B, f"rank {process_rank} {split} shard has {self.N} rows < batch {B}"
        self.rng = np.random.default_rng(1234 + process_rank + (7919 if split == "val" else 0))
        self._sel = None
        self._labels = None
        if verbose:
            print(f"[Rank {process_rank}] InterleavedDataLoader({split}) from {npz_path}: "
                  f"{self.N}/{self.tokens.shape[0]} sequences of {T}, spec "
                  f"text[{self.spec.text_lo},{self.spec.text_hi}] "
                  f"image[{self.spec.image_lo},{self.spec.image_hi}] "
                  f"image_block={self.spec.image_block_len}")
        self.reset()

    def reset(self):
        self.perm = self.rng.permutation(self.N)
        self.pos = 0

    @property
    def labels(self):
        """{name: int64 [B, T]} for the batch next_batch() last returned. derived on
        demand; None before the first batch."""
        if self._sel is None:
            return None
        if self._labels is None:
            self._labels = batch_labels(*(self.stored[k][self._sel]
                                          for k in STORED_LABEL_KEYS))
        return self._labels

    def next_batch(self):
        if self.pos + self.B > self.N:
            self.reset()
        sel = self.indices[self.perm[self.pos:self.pos + self.B]]
        self.pos += self.B
        self._sel, self._labels = sel, None
        y = torch.from_numpy(self.tokens[sel].astype(np.int64))
        return self.enc_batch, y
