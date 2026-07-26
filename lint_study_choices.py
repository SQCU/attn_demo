#!/usr/bin/env python
# lint_study_choices.py -- there is exactly one of everything in the study path.
#
# WHAT THIS EXISTS TO STOP.  An alternative left in a study config is a claim that
# somebody might reasonably pick it, and the cost is not the code -- it is that a reader
# of the config cannot tell what the experiment is.  This lint is what keeps them out, in
# the same spirit as lint_attention_dtypes.py and lint_mask_traffic.py: a static pass over
# declared source, run in CI, costing the training loop zero.
#
# THE HARD PART, and why the rule is not "no enums in the study config".
# ---------------------------------------------------------------------
# A LEFTOVER ALTERNATIVE and a DECLARED SEARCH DIMENSION are both "a key with more than
# one legal value", and no purely syntactic rule separates them.  `optimizer` has three
# implementations and is NOT a leftover: the study's design is to optimize the MTP
# configuration for its fastest loss descent, optimize the non-MTP configuration for its
# fastest loss descent, and hold only compute constant -- so anything that affects descent
# speed is a search dimension by definition, and the optimal optimizer MAY DIFFER between
# the two arms.  That difference is a RESULT.  Pinning it would destroy the signal the
# design exists to capture.  The difference is in the study's design, not in the syntax.
#
# So the rule is a REGISTRY, not an inference.  Every key in a study config must be
# accounted for by exactly one of four declarations below, and an unaccounted key fails.
# Adding a new arm therefore requires editing this file, which is the entire mechanism:
# the tripwire is not that the lint is clever, it is that the lint must be edited by name
# and the edit shows up in the diff beside the config change.
#
#   PINNED   a trunk capability that is real, measured and documented upstream, which the
#            study fixes to ONE value.  the lint asserts the value.  it is not deleted --
#            it belongs to SQCU/attn_demo and has its own era-1 measurements there -- but
#            the study path does not exercise the alternatives.
#   SEARCH   a hyperparameter a descent search sweeps.  free to vary, free to DIFFER
#            BETWEEN THE TWO ARMS, and recorded in the run header so a comparison can
#            state where each arm sat.
#   ARM      the axis of the study itself, plus the labels that follow it. the ONLY keys
#            on which the two study configs may differ other than SEARCH keys.
#   FIXED    everything else: geometry, ids, weights, the corpus. one value, stated in
#            both files, identical in both files, asserted identical here.
#
# usage:
#   uv run python lint_study_choices.py          # report; exit 1 on any violation
#   uv run python lint_study_choices.py --json
# tests/test_study_choices.py pins the result, including a planted-violation case.

import argparse
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# the study, by path. two files, and the diff between them is the specification.
STUDY_CONFIGS = ("configs/study-base.json", "configs/study-mtp.json")


# ---------------------------------------------------------------------------------
# the four declarations
# ---------------------------------------------------------------------------------

# PINNED: dotted key -> the one value the study runs at, and WHY it is not a choice here.
PINNED = {
    "data_format": ("jxl_npz",
                    "one corpus: continuous-tone JPEG XL q90 pages. 'bin'/'audio'/"
                    "'interleaved_npz' are other branches of the repo, not arms of this "
                    "study."),
    "model_config.is_t5": (True,
                           "the study is an encoder-decoder over (text, image) pairs. the "
                           "AR path is a different model, not an arm."),
    "model_config.lambda": (True, "era-1 trunk capability, pinned."),
    "model_config.layerwisenorm": ("rmsnorm", "era-1 trunk capability, pinned."),
    "model_config.qknorm": ("dynamic_shape_rmsnorm",
                            "era-1 trunk capability with its own upstream measurements. "
                            "the qknorm VARIANTS are real and are not deleted; the study "
                            "does not sweep them, because a norm variant is an "
                            "inductive-bias choice and this study measures MTP."),
    "model_config.attention_deux": (True, "era-1 trunk capability (attention-II), pinned."),
    "model_config.attention_deux_norm": ("none", "attention-II's normalization, pinned."),
    "model_config.attn_gate": ("none", "era-1 trunk capability, pinned."),
    "model_config.rotary_embedding_base": (1000, "era-1 trunk capability, pinned."),
    "model_config.srvq.norm": ("rmsnorm", "the codec's norm, from the trunk's table. pinned."),
    "model_config.srvq.selection": (
        "nearest",
        "JUDGEMENT CALL, flagged for review: 'categorical' adds a learned per-entry "
        "code_bias to the selection score and is the reference SupportConditionedRVQ's "
        "other mode. it is PINNED rather than deleted because unlike simvq it is a "
        "faithfulness-to-the-reference capability rather than a remedy invented here -- but "
        "it is codec code, not upstream trunk code, so the pin is weaker than the ones "
        "above and deleting it would also be defensible."),
}

# SEARCH: keys a descent search sweeps. free to vary and free to differ between arms.
SEARCH = {
    "optimizer":
        "THE CONTESTED ONE, and it is a search dimension, not a pin. three "
        "implementations (bnb Adam8bit / Muon / Aurora). the study optimizes each arm for "
        "its own fastest loss descent and holds only compute constant, so anything "
        "affecting descent speed is a search dimension; and the optimal optimizer may "
        "differ BETWEEN the MTP and non-MTP arms, which is a result rather than a "
        "nuisance. recorded in the run header (loader.py) so a comparison can state where "
        "each arm sat instead of assuming they matched.",
    "batch_size": "descent search.",
    "device_batch_size": "a memory-fit consequence of batch_size, not an independent axis.",
    "num_iterations": "compute budget; the thing held constant across arms.",
    "attack": "lr schedule shape.",
    "release": "lr schedule shape.",
    "weight_decay": "descent search.",
    "aurora_lr": "descent search (only read when optimizer is aurora/muon).",
    "srvq_lr": "descent search, the codec's own lr.",
    # THE CODEC'S RATE KNOBS.  the study measures the codec's RATE at q90's distortion, and
    # rate = code_count * log2(codebook_size) + scale bits, with code_count = slots *
    # (levels + 1). every factor of that product is therefore an axis the measurement moves,
    # and none of the three has a citation or a measurement behind its current value. they
    # are declared here rather than left as FIXED constants, because a rate knob pinned
    # without evidence is exactly the laundered `FORCED` this registry exists to prevent.
    "model_config.srvq.levels":
        "CDF 9/7 decomposition levels; rounds = levels + 1, so this sets the token count. "
        "default 7, which is the deepest a 128x256 page admits -- the ceiling is a fact "
        "about the shape, sitting on it is a choice.",
    "model_config.srvq.slots":
        "atoms per scale, i.e. the per-round support size. default 32.",
    "model_config.srvq.codebook_size":
        "atoms in each (round, slot) dictionary; log2 of it is the bits one token costs. "
        "default 512.",
    "model_config.num_layers": "MODEL SIZE. a search dimension.",
    "model_config.dim": "MODEL SIZE.",
    "model_config.dim_head": "MODEL SIZE.",
    "model_config.headcount": "MODEL SIZE.",
    "model_config.ff_mult": "MODEL SIZE.",
}

# ARM: the study's own axis, and the labels that name it.
ARM = {
    "model_config.mtp": "THE ABLATION. present in study-mtp.json, absent in study-base.json.",
    "run_name": "names the arm.",
    "_study": "says which arm the file is.",
}

# instrument gating: measurement may distinguish anything, the objective may distinguish
# nothing. these are allowed to vary and are NOT part of the objective.
INSTRUMENT_PREFIXES = ("grad_instrument", "instrument_", "capture_rollout",
                       "srvq_array_log", "val_loss_every", "val_tokens", "save_every")

# doc keys. a leading underscore means prose; the schema already ignores them.
def _is_doc(key):
    return key.rsplit(".", 1)[-1].startswith("_")


# ---------------------------------------------------------------------------------
# the pass
# ---------------------------------------------------------------------------------

def flatten(obj, prefix=""):
    """{dotted key: value}. a dict VALUE is emitted as a key too, so `model_config.mtp`
    is visible as a whole -- that is the unit the ablation switches."""
    out = {}
    for k, v in obj.items():
        dotted = f"{prefix}{k}"
        out[dotted] = v
        if isinstance(v, dict):
            out.update(flatten(v, dotted + "."))
    return out


def classify(key):
    if _is_doc(key):
        return "doc"
    if key in ARM:
        return "arm"
    if key in PINNED:
        return "pinned"
    if key in SEARCH:
        return "search"
    leaf = key.rsplit(".", 1)[-1]
    if any(leaf.startswith(p) or key.startswith(p) for p in INSTRUMENT_PREFIXES):
        return "instrument"
    return "fixed"


def choice_keys(schema):
    """{key name: choices tuple} for every schema Key that offers more than one value."""
    return {k.name: tuple(k.choices) for k in schema
            if getattr(k, "choices", None) and len(k.choices) > 1}


def scan(root=ROOT, configs=STUDY_CONFIGS):
    """-> (findings, report). a finding is (severity, key, message); severity 'error'
    fails the lint."""
    import config_utils
    import model_schema
    import srvq_schema

    findings = []
    loaded = {}
    for rel in configs:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            findings.append(("error", rel, "study config is missing"))
            continue
        loaded[rel] = flatten(json.load(open(path)))
    if len(loaded) != len(configs):
        return findings, {}

    # 1. every key is accounted for, and PINNED keys carry their pinned value.
    for rel, flat in loaded.items():
        for key, val in sorted(flat.items()):
            kind = classify(key)
            if kind == "pinned":
                want = PINNED[key][0]
                if val != want:
                    findings.append((
                        "error", f"{rel}:{key}",
                        f"pinned to {want!r} but the config says {val!r}. {PINNED[key][1]}"))

    # 2. the two arms differ ONLY on ARM and SEARCH keys. this is the check that makes
    #    "the diff IS the study" a fact rather than an aspiration.
    a, b = configs
    for key in sorted(set(loaded[a]) | set(loaded[b])):
        if _is_doc(key):
            continue
        va, vb = loaded[a].get(key, KeyError), loaded[b].get(key, KeyError)
        if va == vb:
            continue
        # a CONTAINER differs whenever any leaf inside it does, and every leaf is compared
        # on its own below/above. reporting the container too would report `model_config`
        # as a difference in every run, with the whole dict inline, and bury the leaf that
        # actually differs.
        if isinstance(va, dict) or isinstance(vb, dict):
            if key != "model_config.mtp":
                continue
        kind = classify(key)
        if kind in ("arm", "search", "instrument"):
            continue
        # a key UNDER model_config.mtp is part of the arm, not a separate difference
        if key.startswith("model_config.mtp."):
            continue
        findings.append((
            "error", key,
            f"the two study arms disagree: {a} has {va!r}, {b} has {vb!r}. the arms may "
            f"differ only on the ablation itself and on declared search dimensions."))

    # 3. THE TRIPWIRE. a key in a study config that the schema declares as a multi-valued
    #    CHOICE, and that no declaration above accounts for, is a new alternative.
    schema_choices = choice_keys(model_schema.FORK_MODEL_CONFIG_SCHEMA)
    schema_choices.update(choice_keys(model_schema.MTP_SCHEMA))
    srvq_choices = choice_keys(srvq_schema.SRVQ_SCHEMA)
    for rel, flat in loaded.items():
        for key in sorted(flat):
            if _is_doc(key):
                continue
            leaf = key.rsplit(".", 1)[-1]
            table = srvq_choices if ".srvq." in key else schema_choices
            if leaf not in table:
                continue
            if classify(key) in ("pinned", "search", "arm", "instrument"):
                continue
            findings.append((
                "error", f"{rel}:{key}",
                f"is choice-shaped ({'|'.join(map(str, table[leaf]))}) and is not declared "
                f"in PINNED, SEARCH or ARM in lint_study_choices.py. a new alternative in "
                f"the study path is a claim that somebody might reasonably pick it. either "
                f"delete the alternative, or pin the key here with a stated reason, or -- "
                f"if it really is something a descent search sweeps -- declare it in SEARCH."))

    # 4. a key under `model_config` that the schema does not declare is not a key of this
    #    model. the schema raises on it at load; this says so at the study path, where the
    #    message names the config file.
    declared = {k.name for k in model_schema.FORK_MODEL_CONFIG_SCHEMA}
    declared |= {k.name for k in config_utils.MODEL_CONFIG_SCHEMA}
    mtp_declared = {k.name for k in model_schema.MTP_SCHEMA}
    srvq_declared = {k.name for k in srvq_schema.SRVQ_SCHEMA}
    for rel, flat in loaded.items():
        for key in sorted(flat):
            if _is_doc(key) or not key.startswith("model_config."):
                continue
            rest = key[len("model_config."):]
            if rest.startswith("srvq."):
                table, where = srvq_declared, "model_config.srvq"
            elif rest.startswith("mtp."):
                table, where = mtp_declared, "model_config.mtp"
            elif "." in rest:
                continue                      # a leaf of some other nested block
            else:
                table, where = declared, "model_config"
            if rest.rsplit(".", 1)[-1] not in table:
                findings.append((
                    "error", f"{rel}:{key}",
                    f"is not a key of {where}. the schema rejects it at load; delete it."))

    report = {
        "configs": list(configs),
        "pinned": {k: v[0] for k, v in PINNED.items()},
        "search": sorted(SEARCH),
        "arm": sorted(ARM),
        "keys_by_kind": {
            kind: sorted(k for k in loaded[a] if classify(k) == kind)
            for kind in ("arm", "search", "pinned", "instrument", "fixed", "doc")
        },
    }
    return findings, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    findings, report = scan()
    if a.json:
        print(json.dumps({"findings": findings, "report": report}, indent=2))
    else:
        for kind in ("arm", "search", "pinned"):
            print(f"{kind.upper():<10} {len(report.get('keys_by_kind', {}).get(kind, []))} "
                  f"keys: {', '.join(report.get('keys_by_kind', {}).get(kind, []))}")
        print(f"FIXED      {len(report.get('keys_by_kind', {}).get('fixed', []))} keys")
        if findings:
            print(f"\n{len(findings)} violation(s):")
            for sev, key, msg in findings:
                print(f"  [{sev}] {key}: {msg}")
        else:
            print("\nno violations: there is exactly one of everything in the study path.")
    return 1 if any(s == "error" for s, _, _ in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
