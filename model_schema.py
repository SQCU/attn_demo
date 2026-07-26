# model_schema.py -- this fork's model config schema: the trunk's, plus what the MTP
# research adds.
#
# config_utils.MODEL_CONFIG_SCHEMA is upstream's table and is deliberately NOT edited here.
# upstream ships extend_schema() for exactly this: a fork that adds a module with its own
# keys declares them in its own file and passes the extended tuple, so the two schemas stay
# separately maintainable and config_utils.py stays byte-identical across a rebase. same
# arrangement as lint_attention_dtypes.py taking an additional allowlist json.
#
# two things are added at the top level:
#
#   z_loss_coefficient  -- upstream keeps this a top-level Hyperparameter and weights the
#                          z term in the trainer. this fork moved the WEIGHT next to its
#                          TERM (see pgptlformer.LossBundle: three call sites had come to
#                          disagree about what the objective was), so loader.py injects it
#                          into the model config and the forward reads it. it is therefore
#                          a model-config key HERE and not upstream, and it is not required
#                          in the file, because the file states it at the top level and the
#                          trainer copies it down.
#   mtp                 -- the head's own block, with its own nested schema below.
#
# the nested `mtp` block is validated with the same machinery, one level down: a Key table
# and validate_model_config(). that is worth doing rather than hand-rolling, because the
# whole point of the schema is that there is ONE description of what a config may contain.

from config_utils import (ConfigError, Key, MODEL_CONFIG_SCHEMA, extend_schema,
                          is_doc_key, validate_model_config)
from srvq_schema import SRVQ_MODEL_KEY, validate_srvq_block

__all__ = ["FORK_MODEL_CONFIG_SCHEMA", "MTP_SCHEMA", "validate_fork_model_config",
           "ATTN_DTYPE_KINDS", "DEAD_MTP_KEYS"]


ATTN_DTYPE_KINDS = ("bfloat16", "bf16", "float16", "fp16", "float32", "fp32")

# KEYS THAT USED TO EXIST AND MUST NOW BE REJECTED RATHER THAN IGNORED.
#
# every one of these was an ARM of something -- a second attention implementation, a
# second anchor sampler, a knob on a mask builder that no longer exists. the study's
# question is MTP-on vs MTP-off; a config that still carries one of these is a config
# whose author believes an alternative is available, and silently ignoring the key would
# let them keep believing it. rejecting is the point: there is no deprecation window and
# no default-to-one-value, because a flag pinned to one value is still a claim that
# somebody might reasonably pick the other.
#
#   attn_impl        -- "dense" | "flex". the study's question is MTP-on vs MTP-off, and it
#                       does not need two attention implementations with two mask
#                       definitions that must agree. what survives is the ONE that measured
#                       faster and smaller, not the one that was easier to delete: an
#                       earlier consolidation cut flex on the strength of a "flex ties
#                       dense" number taken BEFORE the build-from-bounds rewrite, and that
#                       number was stale when it was read. do not re-derive it from here.
#   anchor_sampling  -- "random" | "topk". topk was the original and is a known bug (it
#                       anchored the same A positions every step). a bug is not an arm.
#   flex_mask_build,
#   flex_mask_compile-- configured an eager island in a mask builder that no longer exists.
DEAD_MTP_KEYS = ("attn_impl", "anchor_sampling", "flex_mask_build", "flex_mask_compile")


MTP_SCHEMA = (
    Key("depth", int, 4, lo=1, required=True,
        doc="K, the number of future slots predicted per anchor. targets are t+1..t+K."),
    Key("alpha", (int, float), 0.2, lo=0, required=True,
        doc="weight of the MTP term against the main CE. it rides in LossBundle.aux "
            "alongside the term itself, so total() cannot forget it. gradients flow into "
            "the trunk on purpose."),
    Key("slot_decay_gamma", (int, float), 2.0, lo=0, required=True,
        doc="exp(-k/gamma) per-slot decay: slot k=0 (the next token) is weighted most."),
    Key("own_window", int, 64, lo=1, required=True,
        doc="W, the canonical-history window the head's own attention layer sees."),
    Key("num_anchors", int, 160, lo=1, required=True,
        doc="A, the number of anchor positions sampled per sequence. STATIC, because it "
            "is a compile-time shape. anchors are sampled uniformly at random from the "
            "valid positions afresh every step; there is no sampler choice."),
    Key("borrow_layers", list, None, required=True,
        doc="decoder block indices whose post-qknorm post-rotary K/V the Q-only head "
            "layers borrow. must be in range, duplicate-free and non-empty; mtp_head "
            "sorts them, because capture order follows trunk depth."),
    Key("attn_dtype", (str, type(None)), None, choices=ATTN_DTYPE_KINDS, required=False,
        doc="optional DECLARED activation dtype for the head's attention, checked once at "
            "construction against the real autocast dtype. it does not cast anything; it "
            "exists so a 16-bit-vs-16-bit claim is verified rather than assumed."),
)


FORK_MODEL_CONFIG_SCHEMA = extend_schema(
    Key("z_loss_coefficient", (int, float), 0.0, lo=0, required=False,
        doc="weight of the z-loss term, injected into the model config by loader.py from "
            "Hyperparameters.z_loss_coefficient (0.0 when use_z_loss is false). it lives "
            "next to its term in LossBundle.aux rather than being passed to total() per "
            "call site, which is how three call sites came to disagree about the "
            "objective. not required in the file: the file states it at the top level."),
    Key("mtp", (dict, type(None)), None, required=False,
        doc="the joint-pretraining multi-slot prediction head. absent or null = no head, "
            "and the model is bit-identical to the trunk. t5 only. see MTP_SCHEMA for the "
            "nested keys."),
    # the nested `srvq` block lives in srvq_schema.py -- it is as big as this whole file
    # and it must not drag torch. THE IMPORT IS ONE-WAY: srvq_schema never imports this
    # module at scope (see its header), so this line cannot deadlock.
    SRVQ_MODEL_KEY,
)


def validate_fork_model_config(config, where="model_config", require_present=True):
    """validate_model_config against this fork's schema, then the nested mtp block.

    startup-time only, same as upstream's. raises ConfigError listing every problem."""
    validate_model_config(config, schema=FORK_MODEL_CONFIG_SCHEMA, where=where,
                          require_present=require_present)
    mtp = config.get("mtp")
    if mtp is None:
        # the srvq block is validated whether or not there is an mtp head: the base arm of
        # the study has no head and its tokenizer still has to be coherent.
        validate_srvq_block(config.get("srvq"), where=f"{where}.srvq", config=config)
        return config
    if not isinstance(mtp, dict):
        raise ConfigError(f"{where}: 'mtp' must be an object, got {type(mtp).__name__}")

    errors = []
    for dead in DEAD_MTP_KEYS:
        if dead in mtp:
            errors.append(
                f"'mtp.{dead}' no longer exists: it named an ALTERNATIVE, and the study has "
                f"none. delete the key; see DEAD_MTP_KEYS in model_schema.py for what "
                f"replaced it.")
    if config.get("is_t5", False) is not True:
        errors.append("'mtp' is only wired for the t5 forward path, but is_t5 is not true")
    # cross-key: borrow_layers must index real decoder blocks, be duplicate-free and
    # non-empty. mtp_head asserts all three at construction; saying it here means a config
    # FILE is rejected before anything is built.
    borrow, layers = mtp.get("borrow_layers"), config.get("num_layers")
    if isinstance(borrow, list):
        if not borrow:
            errors.append("'mtp.borrow_layers' is empty: the head would have no context layers")
        if len(set(map(repr, borrow))) != len(borrow):
            errors.append(f"'mtp.borrow_layers' has duplicates: {borrow}; "
                          f"the trunk captures each layer once")
        for li in borrow:
            if not isinstance(li, int) or isinstance(li, bool):
                errors.append(f"'mtp.borrow_layers' contains {li!r}, which is not an int")
            elif isinstance(layers, int) and not 0 <= li < layers:
                errors.append(f"'mtp.borrow_layers' contains {li}, not a valid decoder "
                              f"index for num_layers={layers}")
    if errors:
        raise ConfigError(f"{where}.mtp failed schema validation:\n  - " + "\n  - ".join(errors))

    validate_model_config({k: v for k, v in mtp.items() if not is_doc_key(k)},
                          schema=MTP_SCHEMA, where=f"{where}.mtp",
                          require_present=require_present)
    # LAST, because its cross-key checks read the mtp block (num_anchors and depth against
    # the code_count that IS the decoder stream length) and there is no point reporting
    # "num_anchors does not fit" about an mtp block that is not itself legal.
    validate_srvq_block(config.get("srvq"), where=f"{where}.srvq", config=config)
    return config
