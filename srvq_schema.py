# srvq_schema.py -- the schema for the nested `srvq` model-config block.
#
# WHY THIS IS A SEPARATE FILE AND NOT AN EDIT TO model_schema.py
#
# model_schema.py extends config_utils.MODEL_CONFIG_SCHEMA with this fork's keys, and
# tests/test_config_schema.py asserts
#
#     {k.name for k in FORK_MODEL_CONFIG_SCHEMA} == set(loader.Hyperparameters().model_config)
#
# so a key added to FORK_MODEL_CONFIG_SCHEMA is a key that must ALSO appear in loader.py's
# Hyperparameters dataclass, in the same commit, or that test goes red.  IT IS NOW
# INSTALLED: model_schema.py imports SRVQ_MODEL_KEY into FORK_MODEL_CONFIG_SCHEMA and calls
# validate_srvq_block from validate_fork_model_config, loader.Hyperparameters.model_config
# carries `"srvq": None`, and the two shipped configs have MOVED UP into configs/ where
# tests/test_config_schema.py's `configs/*.json` glob covers them like every other file.
# This file stays separate for the reason it always was: it must not drag torch, and the
# srvq block is big enough that inlining it would bury MTP_SCHEMA.
#
# THE IMPORT DIRECTION IS DELIBERATE.  model_schema imports THIS file; this file must not
# import model_schema at module scope or the two deadlock on whichever is imported first.
# `SRVQ_MODEL_CONFIG_SCHEMA` is therefore resolved lazily (module __getattr__ below) and
# every function that needs the fork validator imports it inside its body.
#
# Everything below is checked at STARTUP only, exactly like the rest of this repo's schema
# work: it is O(number of keys), touches no tensor and no device, and is nowhere near a
# forward pass.

from config_utils import ConfigError, Key, NORM_KINDS, is_doc_key, validate_model_config
from config_utils import extend_schema

__all__ = ["SRVQ_SCHEMA", "SRVQ_MODEL_KEY", "SRVQ_MODEL_CONFIG_SCHEMA",
           "SELECTION_KINDS", "DEAD_SRVQ_KEYS",
           "validate_srvq_block", "validate_srvq_model_config"]

# restated here rather than imported from srvq.py for the same reason config_utils restates
# pgptlformer's NORM_KINDS: this file must not drag torch into every config consumer.
# tests/test_srvq.py asserts the two tuples are identical.
SELECTION_KINDS = ("nearest", "categorical")

# KEYS THAT USED TO EXIST AND MUST NOW BE REJECTED RATHER THAN IGNORED, same discipline
# and same reason as model_schema.DEAD_MTP_KEYS. every one of them either named an
# ALTERNATIVE the study does not have, or belonged to the 1-bit bit-packed corpus that was
# retired on 2026-07-25 in favour of continuous-tone JPEG XL q90 pages.
#
#   simvq                    -- off | per_position | shared. a codebook reparameterization
#                               offered as a three-way choice; every arm of the six-arm
#                               result that motivated and measured it was taken on the
#                               retired corpus, so the result is void as well as plural.
#   encoder_causal           -- an image is not a streamed time series. the support encoder
#                               is bidirectional and there is no other option.
#   prefix_depth_granularity -- round | position. a mid-round cut declares absent some
#                               slots produced by the same op as the slots kept; that is
#                               not a variant of this codec, it is an inconsistent one.
#   ink_pos_weight           -- the pos_weight of a binary BCE over a 1-bit raster, and the
#                               ln(w) decision threshold that came with it. the objective
#                               is now MSE over continuous samples. there is nothing to
#                               threshold.
#   tile_height, tile_width  -- a (height, width) pair existed to express non-square tiles,
#                               which existed to express a glyph-shaped prior on a 1-bit
#                               raster. replaced by ONE square `patch`, which is the
#                               renderer's patch (image_arms.PATCH).
DEAD_SRVQ_KEYS = ("simvq", "encoder_causal", "prefix_depth_granularity",
                  "ink_pos_weight", "tile_height", "tile_width")


SRVQ_SCHEMA = (
    # --- the page and the tiling -------------------------------------------------------
    Key("page_height", int, 128, lo=1, required=True,
        doc="page rows. THE RENDERER'S, not a choice: image_arms.PAGE_H. a config that "
            "disagrees with the corpus it reads fails on the first batch's reshape."),
    Key("page_width", int, 256, lo=1, required=True,
        doc="page columns. image_arms.PAGE_W."),
    Key("channels", int, 3, lo=1, required=True,
        doc="colour channels. 3: arm 1 draws two bright colours and arm 2 produces "
            "channel-correlated chromatic fringing, so the page is RGB and there is no "
            "grayscale shortcut. the channel axis lives INSIDE the patch feature vector, "
            "because a codec that quantizes the three channels of a subpixel-antialiased "
            "glyph edge independently cannot represent their correlation at any rate."),
    Key("patch", int, 16, lo=1, required=True,
        doc="ONE square patch edge, in pixels. MUST divide both page dimensions. 16 is "
            "image_arms.PATCH: 2 DCT blocks at this page size, giving 16x8 = 128 tokens "
            "of 16*16*3 = 768 continuous samples. it replaces the tile_height/tile_width "
            "pair, which existed to express non-square tiles, which existed to express a "
            "glyph-shaped prior on a 1-bit raster. there is no such prior here."),

    # --- the trunk of the codec ----------------------------------------------------------
    Key("width", int, 256, lo=1, required=True,
        doc="residual width of the codec's encoder, quantizer and decoder. must be "
            "divisible by `heads`."),
    Key("heads", int, 8, lo=1, required=True,
        doc="attention heads for every attention in the codec."),
    Key("ff_mult", int, 4, lo=1, required=True,
        doc="SwiGLU hidden width as a multiple of `width`, same meaning as the trunk's."),
    Key("encoder_layers", int, 4, lo=1, required=True,
        doc="support-encoder blocks over the tile tokens."),
    Key("decoder_layers", int, 2, lo=1, required=True,
        doc="reconstruction-decoder blocks (self-attn over target queries, cross-attn to "
            "the code prefix, SwiGLU FF). the reference decoder is a single cross-attn+FF "
            "over independent coordinate queries; reference-equivalence is not claimed for "
            "the decoder, which is a measurement instrument for the codec."),
    Key("norm", str, "rmsnorm", choices=NORM_KINDS, required=True,
        doc="norm kind for every norm in the codec, drawn from the same table as the "
            "trunk's layerwisenorm via pgptlformer.getnorm."),

    # --- the code layout -------------------------------------------------------------------
    Key("slots", int, 32, lo=1, required=True,
        doc="independent code slots per round. slots in one round are computed jointly and "
            "may not depend on each other. code_count = slots * rounds."),
    Key("rounds", int, 10, lo=1, required=True,
        doc="round-causal refinement rounds. round r sees the full support plus present "
            "codes from rounds < r, and nothing from rounds >= r. slots*rounds is the "
            "DECODER STREAM LENGTH, which must be meaningfully longer than the MTP head's "
            "num_anchors: 32*10 = 320 = 2 * the shipped mtp num_anchors of 160."),
    Key("codebook_size", int, 512, lo=2, required=True,
        doc="entries per (round, slot) codebook. the t5 vocab must reserve this many ids "
            "starting at code_token_base; the code's (round, slot) is implied by its "
            "POSITION in the decoder stream, so one id range of this size suffices for all "
            "slots*rounds codebooks."),
    Key("code_dimension", int, 64, lo=1, required=True,
        doc="codebook vector width. selection score is 2*q.t - ||t||^2, which is argmin "
            "||q-t||^2 up to a constant that does not depend on t's index."),
    Key("code_token_base", int, 0, lo=0, required=True,
        doc="first t5 vocab id of the code range; code id k serializes as "
            "code_token_base + k. required in the file because it must agree with "
            "pad_token_id / eos_token_id / vocab_size, and a silent overlap would train the "
            "model to emit pad as a legal code."),
    Key("selection", str, "nearest", choices=SELECTION_KINDS, required=True,
        doc="'nearest' = argmax of 2*q.t - ||t||^2. 'categorical' adds a learned per-entry "
            "code_bias to the score, as in the reference's policy channels."),

    # --- the presence-prefix curriculum -------------------------------------------------
    Key("prefix_depth_probabilities", list, None, required=True,
        doc="unnormalized weights of the drawn code depth, the variable code-depth "
            "curriculum that makes the code stream a NESTED PREFIX (a t5 decoder may stop "
            "early and still decode). the cut is always at a ROUND boundary, so length "
            "must be `rounds` and entry i weights a prefix of i+1 rounds. must be "
            "non-negative and sum > 0. the drawn depth is always >= slots >= 1, which is "
            "what stops the prior-code attention from ever seeing a fully masked key row "
            "(a NaN softmax)."),

    # --- objective weights: each rides with its term in LossBundle.aux --------------------
    Key("reconstruction_weight", (int, float), 1.0, lo=0, required=True,
        doc="weight of the 'srvq_recon' term: MEAN SQUARED ERROR against the JPEG XL q90 "
            "decode's samples in [0, 1]. there is exactly one reconstruction objective and "
            "it is never measured against a lossless raster -- the pre-encode float buffer "
            "does not survive the renderer. the weight is handed to LossBundle.aux next to "
            "its tensor and is never folded into any other term."),
    Key("codebook_weight", (int, float), 1.0, lo=0, required=True,
        doc="weight of 'srvq_codebook' = ||selected - sg(q)||^2, the term that moves the "
            "codebook toward the queries."),
    Key("commitment_weight", (int, float), 0.25, lo=0, required=True,
        doc="weight of 'srvq_commit' = ||q - sg(selected)||^2, the term that moves the "
            "encoder toward its chosen code. 0.25 is the reference's value. NOTE the "
            "reference multiplies this in inside the module; this port returns the term "
            "UNWEIGHTED so the weight lives next to the term in LossBundle.aux."),
    # --- telemetry (a RESULT, never a guard) ----------------------------------------------
    Key("utilization_ema_decay", (int, float), 0.99, lo=0, hi=0.999999, required=True,
        doc="decay of the per-(round,slot,code) usage EMA that backs the utilization, "
            "perplexity and dead-code telemetry. this buffer is an INSTRUMENT: nothing in "
            "any forward path reads it and no parameter is written from it. there is no "
            "anti-collapse machinery in srvq.py -- no EMA codebook, no dead-code restarts, "
            "no rotation trick, no entropy bonus. if the codebook collapses, this study is "
            "where that is demonstrated."),
    Key("dead_code_threshold", (int, float), 1e-3, lo=0, required=True,
        doc="EMA usage below which a code counts as dead in 'srvq/dead_codes_slot'. a "
            "reporting threshold only; nothing acts on it.")
)


SRVQ_MODEL_KEY = Key(
    "srvq", (dict, type(None)), None, required=False,
    doc="the learned vector-quantization tokenizer that REPLACES the analytic 480-token "
        "bit-packing. absent or null = the analytic tokenizer and a model bit-identical to "
        "the trunk. t5 only. see SRVQ_SCHEMA in srvq_schema.py for the nested keys.")

# the full model-config schema a srvq run validates against: this fork's, plus `srvq`.
# NOW that SRVQ_MODEL_KEY is installed, this is the same table as
# model_schema.FORK_MODEL_CONFIG_SCHEMA -- extend_schema OVERRIDES a key of the same name
# rather than duplicating it, so the identity is by construction and is asserted in
# tests/test_srvq.py.  The name is kept because it says what it is at the call site.
#
# It is resolved LAZILY: model_schema imports this module, so importing model_schema back
# at module scope would fail for whichever of the two is imported first.


def __getattr__(name):
    if name == "SRVQ_MODEL_CONFIG_SCHEMA":
        from model_schema import FORK_MODEL_CONFIG_SCHEMA
        return extend_schema(SRVQ_MODEL_KEY, base=FORK_MODEL_CONFIG_SCHEMA)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def validate_srvq_block(srvq, where="model_config.srvq", config=None):
    """validate the nested `srvq` block, plus the cross-key invariants.

    raises ConfigError listing EVERY problem, not the first -- fixing a config one exception
    at a time is how a config ends up half-migrated. returns the block (or None)."""
    if srvq is None:
        return None
    if not isinstance(srvq, dict):
        raise ConfigError(f"{where} must be an object, got {type(srvq).__name__}")
    # DEAD KEYS FIRST, and by name, because the alternative is a bare "unknown key
    # 'simvq'" that reads as a typo rather than as a deleted arm.
    dead = [k for k in DEAD_SRVQ_KEYS if k in srvq]
    if dead:
        raise ConfigError(
            f"{where}: these keys no longer exist -- each named an ALTERNATIVE the study "
            f"does not have, or belonged to the retired 1-bit corpus: "
            f"{', '.join(dead)}. delete them; see DEAD_SRVQ_KEYS in srvq_schema.py.")
    validate_model_config(srvq, schema=SRVQ_SCHEMA, where=where, require_present=True)

    errors = []
    ph, pw, patch = srvq["page_height"], srvq["page_width"], srvq["patch"]
    if ph % patch:
        errors.append(f"patch {patch} does not divide page_height {ph}")
    if pw % patch:
        errors.append(f"patch {patch} does not divide page_width {pw}")
    if srvq["width"] % srvq["heads"]:
        errors.append(f"width {srvq['width']} is not divisible by heads {srvq['heads']}")

    rounds, slots = srvq["rounds"], srvq["slots"]
    code_count = rounds * slots
    probs = srvq["prefix_depth_probabilities"]
    if len(probs) != rounds:
        errors.append(
            f"prefix_depth_probabilities has {len(probs)} entries; the prefix is cut at "
            f"ROUND boundaries, so it must have one per round ({rounds})")
    bad = [p for p in probs
           if isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0]
    if bad:
        errors.append(f"prefix_depth_probabilities must be non-negative numbers; got {bad}")
    elif sum(probs) <= 0:
        errors.append("prefix_depth_probabilities sum to 0: every depth would be impossible")

    if config is not None:
        # the code range must fit the vocab and must not collide with the special ids. a
        # silent overlap trains the model to emit pad as a legal code, which no downstream
        # check would ever notice.
        base, k = srvq["code_token_base"], srvq["codebook_size"]
        vocab = config.get("vocab_size")
        if isinstance(vocab, int) and not isinstance(vocab, bool) and base + k > vocab:
            errors.append(
                f"code ids [{base}, {base + k}) do not fit vocab_size {vocab}")
        for name in ("pad_token_id", "eos_token_id", "mask_token_start_id"):
            v = config.get(name)
            if isinstance(v, int) and not isinstance(v, bool) and base <= v < base + k:
                errors.append(
                    f"{name}={v} lies inside the srvq code id range [{base}, {base + k})")
        if config.get("is_t5", False) is not True:
            errors.append("'srvq' is only meaningful on the t5 forward path, but is_t5 is "
                          "not true")
        # THE DECODER ROW HAS TO HOLD THE STREAM.  srvq.SRVQCodec.build_decoder_stream
        # writes 1 rolled-in pad + code_count codes + 1 eos into a training_seqlen-wide
        # row; if it does not fit, the eos (and then the codes) fall off the end and the
        # run trains on a silently truncated tokenization.  merge_config overwrites
        # training_seqlen from the top-level sequence_length, so this is the same number
        # the run will actually use.
        seqlen = config.get("training_seqlen")
        if isinstance(seqlen, int) and not isinstance(seqlen, bool) \
                and code_count + 2 > seqlen:
            errors.append(
                f"the decoder row does not fit the code stream: 1 rolled-in pad + "
                f"code_count={code_count} codes + 1 eos = {code_count + 2} > "
                f"training_seqlen={seqlen}")
        # the MTP head anchors A positions in a stream of code_count codes.
        mtp = config.get("mtp")
        if isinstance(mtp, dict):
            a, depth = mtp.get("num_anchors"), mtp.get("depth")
            if isinstance(a, int) and not isinstance(a, bool) and a >= code_count:
                errors.append(
                    f"mtp.num_anchors={a} is not smaller than the srvq decoder stream "
                    f"length code_count={code_count}; the head would anchor every position")
            if (isinstance(a, int) and isinstance(depth, int)
                    and not isinstance(a, bool) and not isinstance(depth, bool)
                    and a + depth > code_count):
                errors.append(
                    f"mtp.num_anchors + mtp.depth = {a + depth} exceeds code_count "
                    f"{code_count}; the deepest slot of the last anchor has no target")
    if errors:
        raise ConfigError(f"{where} failed schema validation:\n  - " + "\n  - ".join(errors))
    return srvq


def validate_srvq_model_config(config, where="model_config", require_present=True):
    """validate a WHOLE model config that carries an `srvq` block.

    SRVQ_MODEL_KEY is installed, so this is now exactly
    model_schema.validate_fork_model_config -- top-level table, nested mtp block, nested
    srvq block, one path.  It is kept as a name because it says at the call site which
    kind of config is being validated, and because tests/test_srvq.py is written in terms
    of it.  There is deliberately no second implementation: two validators that agree
    today are two validators that disagree in six weeks."""
    from model_schema import validate_fork_model_config
    return validate_fork_model_config(config, where=where, require_present=require_present)
