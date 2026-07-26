"""wildcard config resolution and persistence -- docs/wildcard-configs-and-wavelet-srvq.md
part 1.

the design document names three properties and each one prevents a specific, named failure.
this file is organised by them, because a test that does not say which property it defends
is a test nobody dares delete:

  1. REPRODUCIBLE   -- same spec + same seed -> same config, on any machine, and NOT off
                       torch's global generator, which the trainer also consumes.
  2. GROUP-SCOPED   -- two arms of one comparison share a group seed and resolve every
                       SHARED key identically, while the block that IS the study still
                       differs. this is blocking (a paired design), not bias prevention;
                       see wildcard.py's header for why that distinction is not pedantry.
  3. VALIDATED TWICE -- after resolution against the by-value schema, AND at declaration
                       time, so an out-of-schema candidate fails when the config is written
                       rather than on the unlucky run that draws it.

and the acceptance criterion the doc states outright: resolve -> write -> re-load ->
resolve again is a FIXED POINT, with no wildcards left. `resolved_config.json` must be
runnable as is, and a file that cannot be re-loaded is not.

nothing here needs torch except the one test that deliberately perturbs torch's global
seed, and nothing here needs a gpu.
"""
import copy
import json

import pytest

import config_utils as cu
import wildcard as wc
from config_utils import Key
from wildcard import WildcardError


# --- fixtures -----------------------------------------------------------------------------
# a config shaped like the two shipped study arms: a top level of Hyperparameters, a
# model_config, and the nested srvq / mtp blocks. shrunk, because what is under test is the
# resolution machinery and not the model.

def arm_config(with_mtp=False, **top):
    cfg = {
        "_note": "a test config. this doc key must never be traversed.",
        "run_name": "arm-mtp" if with_mtp else "arm-base",
        "sequence_length": 384,
        "num_iterations": 100,
        "wildcard_group_seed": 4242,
        "model_config": {
            "vocab_size": 1088,
            "num_layers": 6,
            "dim": 768,
            "dim_head": 64,
            "headcount": 12,
            "ff_mult": 4,
            "training_seqlen": 384,
            "layerwisenorm": "rmsnorm",
            "qknorm": "dynamic_shape_rmsnorm",
            "lambda": True,
            "is_t5": True,
            "attention_deux": True,
            "attention_deux_norm": "none",
            "attn_gate": "none",
            "rotary_embedding_base": 1000,
            "pad_token_id": 1024,
            "eos_token_id": 1025,
            "mask_token_start_id": 1026,
            "srvq": srvq_block(),
        },
    }
    if with_mtp:
        cfg["model_config"]["mtp"] = {
            "depth": 4, "alpha": 0.2, "slot_decay_gamma": 2.0, "own_window": 64,
            "num_anchors": 160, "borrow_layers": [2, 5], "attn_impl": "dense",
        }
    cfg.update(top)
    return cfg


def srvq_block(**overrides):
    block = {
        "page_height": 30, "page_width": 128, "tile_height": 30, "tile_width": 1,
        "width": 256, "heads": 8, "ff_mult": 4, "encoder_layers": 4,
        "encoder_causal": False, "decoder_layers": 2, "norm": "rmsnorm",
        "slots": 32, "rounds": 10, "codebook_size": 512, "code_dimension": 64,
        "code_token_base": 256, "selection": "nearest",
        "prefix_depth_granularity": "round",
        "prefix_depth_probabilities": [1, 1, 1, 1, 1, 1, 1, 1, 1, 9],
        "reconstruction_weight": 1.0, "codebook_weight": 1.0, "commitment_weight": 0.25,
        "ink_pos_weight": 4.0, "simvq": "off",
        "utilization_ema_decay": 0.99, "dead_code_threshold": 0.001,
    }
    block.update(overrides)
    return block


def key_for_path(path):
    """the loader's resolver, which is the one production uses. imported through loader so
    that the tests exercise the real join between wildcard syntax and the config shape."""
    import loader
    return loader.wildcard_key_for_path(path)


# --- detection and traversal ---------------------------------------------------------------

def test_only_an_object_with_a_dollar_key_is_a_wildcard():
    """the opt-in rule is syntactic, so nothing can become a wildcard by accident."""
    assert wc.is_wildcard({"$choice": [1, 2]})
    assert wc.is_wildcard({"$uniform": [0, 1]})
    assert not wc.is_wildcard({"choice": [1, 2]})
    assert not wc.is_wildcard([{"$choice": [1]}])
    assert not wc.is_wildcard("$choice")
    assert not wc.is_wildcard(4)
    assert not wc.is_wildcard({"depth": 4})


def test_two_distribution_keys_in_one_object_is_an_error():
    """a precedence rule here would be a rule nobody remembers on the day it matters."""
    with pytest.raises(WildcardError, match="exactly one"):
        wc.validate_wildcard_declarations({"x": {"$choice": [1], "$uniform": [0, 1]}},
                                          key_for_path=lambda p: None)


def test_a_wildcard_cannot_also_carry_literal_keys():
    with pytest.raises(WildcardError, match="extra key"):
        wc.validate_wildcard_declarations({"x": {"$choice": [1], "depth": 2}},
                                          key_for_path=lambda p: None)


def test_doc_keys_are_not_traversed():
    """'_'-prefixed keys are prose. merge_config drops them, so a wildcard inside one would
    resolve into a value nothing ever reads."""
    cfg = {"_note": {"$choice": ["a", "b"]}, "run_name": "x"}
    assert list(wc.iter_wildcards(cfg)) == []
    assert not wc.has_wildcards(cfg)


def test_a_key_containing_a_dot_is_rejected_rather_than_mis_pointed():
    """pointers are dotted, so a dotted key would produce an ambiguous pointer and $ref
    would silently resolve to the wrong node."""
    with pytest.raises(WildcardError, match="ambiguous"):
        list(wc.iter_wildcards({"a.b": {"$choice": [1]}}))


def test_wildcards_are_found_at_every_depth_including_inside_lists():
    cfg = {"model_config": {"srvq": {"rounds": {"$intuniform": [4, 10]},
                                     "prefix_depth_probabilities": [1, {"$choice": [2, 3]}]}}}
    assert [p for p, _ in wc.iter_wildcards(cfg)] == [
        "model_config.srvq.prefix_depth_probabilities.1",
        "model_config.srvq.rounds",
    ]


# --- property 1: reproducible ---------------------------------------------------------------

def test_resolution_is_a_pure_function_of_spec_and_seed():
    cfg = arm_config()
    cfg["model_config"]["srvq"]["rounds"] = {"$intuniform": [4, 12]}
    cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm"]}
    a, log_a = wc.resolve(cfg, 17)
    b, log_b = wc.resolve(cfg, 17)
    assert a == b and log_a == log_b
    # and the input is not mutated: resolve() returning a config that aliases its argument
    # would make the second call's "same answer" vacuous.
    assert wc.has_wildcards(cfg)


def test_a_different_seed_gives_a_different_draw_somewhere():
    """a 'reproducible' resolver that returns a constant is trivially reproducible."""
    spec = {"x": {"$intuniform": [0, 1000]}}
    values = {wc.resolve(spec, seed)[0]["x"] for seed in range(40)}
    assert len(values) > 20, values


def test_canonical_order_makes_insertion_order_irrelevant():
    """THE ORDERING TEST. json preserves key order and so do python dicts, so without a
    canonical walk two files differing only in the order two keys were typed would draw
    different values -- and no diff would explain it."""
    forward = {"alpha": {"$uniform": [0.0, 1.0]},
               "beta": {"$choice": ["a", "b", "c"]},
               "gamma": {"$intuniform": [0, 100]}}
    shuffled = {k: forward[k] for k in ("gamma", "alpha", "beta")}
    assert list(shuffled) != list(forward)
    a, log_a = wc.resolve(forward, 99)
    b, log_b = wc.resolve(shuffled, 99)
    assert a == b
    # the LOG is canonically ordered too, so two orderings of one file produce byte-identical
    # resolution.json, which is what makes them diffable across a sweep.
    assert [r["pointer"] for r in log_a] == [r["pointer"] for r in log_b] \
        == ["alpha", "beta", "gamma"]


def test_resolution_does_not_consume_or_depend_on_torchs_global_generator():
    """PROPERTY 1's real content. the trainer draws from torch's global generator all run
    long; if the config drew from it too, then inserting one torch.randn anywhere before
    startup would change which config ran while the file still claimed to be the same file.
    perturb torch's seed between two resolutions and demand the same answer -- and demand
    that resolving does not move torch's stream either."""
    import torch

    spec = {"x": {"$uniform": [0.0, 1.0]}, "y": {"$intuniform": [0, 1_000_000]}}
    torch.manual_seed(0)
    first, _ = wc.resolve(spec, 5)

    torch.manual_seed(1234)
    torch.randn(64)
    torch.manual_seed(99)
    second, _ = wc.resolve(spec, 5)
    assert first == second

    # the converse: resolving must not advance torch's stream, or a run that resolved a
    # wildcard would initialise its weights differently from one that did not.
    torch.manual_seed(7)
    before = torch.randn(8)
    torch.manual_seed(7)
    wc.resolve(spec, 5)
    after = torch.randn(8)
    assert torch.equal(before, after)


def test_resolution_does_not_depend_on_pythons_salted_string_hash():
    """the seed material is sha256'd, not hash()'d: hash(str) is salted per process, so a
    resolver keyed on it would not reproduce on the next machine or the next morning. this
    checks the hash is stable across values that a salted hash would reorder -- run under a
    different PYTHONHASHSEED, the recorded values below must still come out."""
    spec = {"a": {"$intuniform": [0, 10 ** 9]}, "b": {"$intuniform": [0, 10 ** 9]}}
    out, _ = wc.resolve(spec, 12345)
    # RECORDED, not computed: this is the golden number that makes cross-machine
    # reproducibility a test rather than a claim. if the rng or the seed derivation ever
    # changes, this fails and the change has to be a deliberate one.
    assert out == {"a": 427895851, "b": 641165888}


def test_weighted_choice_follows_its_weights():
    """$p is not decoration. a 100:1 weight that draws uniformly would silently make a sweep
    spend most of its GPU-hours on the arm it was told to de-emphasise."""
    drawn = [wc.resolve({"x": {"$choice": ["rare", "common"], "$p": [0.01, 0.99]}}, s)[0]["x"]
             for s in range(400)]
    assert 0 < drawn.count("rare") < 40, drawn.count("rare")


def test_intuniform_is_inclusive_at_both_ends_and_uniform_stays_in_range():
    seen = {wc.resolve({"x": {"$intuniform": [3, 5]}}, s)[0]["x"] for s in range(200)}
    assert seen == {3, 4, 5}
    for s in range(200):
        v = wc.resolve({"x": {"$uniform": [-2.0, 2.0]}}, s)[0]["x"]
        assert -2.0 <= v <= 2.0
        assert isinstance(v, float)


def test_loguniform_is_log_spaced():
    """the reason it exists: a learning-rate sweep over [1e-5, 1e-1] drawn uniformly puts
    90% of its samples in the top decade and never looks at 1e-5."""
    values = [wc.resolve({"lr": {"$loguniform": [1e-5, 1e-1]}}, s)[0]["lr"] for s in range(600)]
    assert all(1e-5 <= v <= 1e-1 for v in values)
    below = sum(v < 1e-3 for v in values)     # half the log range
    assert 0.4 < below / len(values) < 0.6, below / len(values)


# --- property 2: group-scoped, not run-scoped ------------------------------------------------

def test_two_arms_sharing_a_group_seed_resolve_every_shared_key_identically():
    """THE BLOCKING TEST. the two arms differ only by the `mtp` block. a group seed holds
    every drawn nuisance fixed WITHIN the pair, which is a paired design: it removes the
    variance the nuisance explains from the per-pair estimate. (it is not bias prevention --
    an independent per-run draw would marginalize over the nuisance, not confound the arm.)
    """
    base = arm_config(with_mtp=False)
    mtp = arm_config(with_mtp=True)
    for cfg in (base, mtp):
        cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm", "l2norm"]}
        cfg["model_config"]["srvq"]["rounds"] = {"$intuniform": [6, 12]}
        cfg["model_config"]["srvq"]["commitment_weight"] = {"$uniform": [0.1, 0.9]}

    seed = 20260724
    rb, _ = wc.resolve(base, seed)
    rm, _ = wc.resolve(mtp, seed)

    shared = ("norm", "rounds", "commitment_weight")
    for key in shared:
        assert rb["model_config"]["srvq"][key] == rm["model_config"]["srvq"][key], key
    # every shared key, not only the wildcarded ones: the whole model_config apart from the
    # mtp block and the run name must still be identical after resolution.
    stripped_b = {k: v for k, v in rb["model_config"].items() if k != "mtp"}
    stripped_m = {k: v for k, v in rm["model_config"].items() if k != "mtp"}
    assert stripped_b == stripped_m
    # and the thing that IS the study still differs.
    assert rb["model_config"].get("mtp") is None
    assert rm["model_config"]["mtp"]["depth"] == 4


def test_an_arm_with_extra_wildcards_does_not_desync_the_shared_ones():
    """the case a single shared rng stream would get WRONG, and the reason this file seeds
    per site. arm 2 wildcards something under `mtp`; arm 1 has no mtp block at all. 'mtp'
    sorts before 'srvq', so one stream would consume a draw in arm 2 that arm 1 never
    consumes and every srvq draw after it would differ between the arms -- silently, and
    only for the pair that used the feature."""
    base = arm_config(with_mtp=False)
    mtp = arm_config(with_mtp=True)
    for cfg in (base, mtp):
        cfg["model_config"]["srvq"]["rounds"] = {"$intuniform": [6, 12]}
        cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm"]}
    mtp["model_config"]["mtp"]["alpha"] = {"$uniform": [0.1, 0.4]}

    rb, _ = wc.resolve(base, 31337)
    rm, _ = wc.resolve(mtp, 31337)
    assert rb["model_config"]["srvq"]["rounds"] == rm["model_config"]["srvq"]["rounds"]
    assert rb["model_config"]["srvq"]["norm"] == rm["model_config"]["srvq"]["norm"]


def test_the_same_pointer_in_two_files_draws_the_same_value_regardless_of_the_rest():
    """what 'shared key' means, reduced to its smallest statement."""
    a, _ = wc.resolve({"x": {"$intuniform": [0, 10 ** 6]}}, 8)
    b, _ = wc.resolve({"x": {"$intuniform": [0, 10 ** 6]}, "z": {"$choice": [1, 2, 3]}}, 8)
    assert a["x"] == b["x"]


def test_different_pointers_with_the_same_spec_draw_independently():
    """the converse of the above: per-site seeding must not make every site draw the SAME
    value, which would be a very quiet way to lose a whole sweep dimension."""
    spec = {"$intuniform": [0, 10 ** 6]}
    out, _ = wc.resolve({"a": dict(spec), "b": dict(spec), "c": dict(spec)}, 3)
    assert len(set(out.values())) == 3, out


# --- property 3: validated twice --------------------------------------------------------------

def test_declaration_time_rejects_an_out_of_schema_choice_candidate():
    """THE 'banana' TEST, verbatim from the design doc: an out-of-schema candidate must fail
    when the config is WRITTEN, not on the one run in three that happens to draw it."""
    cfg = arm_config()
    cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm", "banana"]}
    with pytest.raises(WildcardError, match="banana"):
        wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)
    # every candidate is checked, not just the first, and the passing case still passes.
    cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm"]}
    wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)


def test_declaration_time_rejects_a_range_straddling_a_schema_bound():
    """CONTINUOUS wildcards cannot be enumerated, so what is checked is the ENDPOINTS. every
    distribution here is supported on the closed interval [lo, hi] and each schema bound is
    an interval too, so 'both endpoints in-schema' is exactly 'every drawable value
    in-schema'. utilization_ema_decay is declared lo=0, hi=0.999999."""
    cfg = arm_config()
    cfg["model_config"]["srvq"]["utilization_ema_decay"] = {"$uniform": [0.9, 1.0]}
    with pytest.raises(WildcardError, match=r"hi endpoint 1.0"):
        wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)
    cfg["model_config"]["srvq"]["utilization_ema_decay"] = {"$uniform": [-0.5, 0.99]}
    with pytest.raises(WildcardError, match=r"lo endpoint -0.5"):
        wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)
    cfg["model_config"]["srvq"]["utilization_ema_decay"] = {"$uniform": [0.9, 0.999]}
    wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)


def test_declaration_time_rejects_a_continuous_range_on_an_int_or_choice_key():
    cfg = arm_config()
    cfg["model_config"]["srvq"]["rounds"] = {"$uniform": [4, 12]}
    with pytest.raises(WildcardError, match="use .intuniform"):
        wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)
    cfg["model_config"]["srvq"]["rounds"] = {"$intuniform": [4, 12]}
    wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)

    cfg["model_config"]["srvq"]["selection"] = {"$uniform": [0.0, 1.0]}
    with pytest.raises(WildcardError, match="use .choice"):
        wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)


def test_declaration_time_rejects_an_int_range_outside_a_schema_bound():
    cfg = arm_config()
    cfg["model_config"]["srvq"]["rounds"] = {"$intuniform": [0, 10]}   # rounds is lo=1
    with pytest.raises(WildcardError, match=r"lo endpoint 0"):
        wc.validate_wildcard_declarations(cfg, key_for_path=key_for_path)


def test_declaration_time_checks_the_top_level_hyperparameters_too():
    """the top level of a config file is the dataclass, not a Key table, so loader supplies
    the resolver. an unknown name is an error, and a float drawn into an int field is an
    error, for the same reason merge_config raises on an unknown key."""
    with pytest.raises(WildcardError, match="unknown top-level"):
        wc.validate_wildcard_declarations({"num_iteratoins": {"$intuniform": [1, 2]}},
                                          key_for_path=key_for_path)
    with pytest.raises(WildcardError, match="use .intuniform"):
        wc.validate_wildcard_declarations({"num_iterations": {"$uniform": [1.0, 2.0]}},
                                          key_for_path=key_for_path)
    with pytest.raises(WildcardError, match="must be bool"):
        wc.validate_wildcard_declarations({"torch_compile": {"$choice": [True, "no"]}},
                                          key_for_path=key_for_path)
    wc.validate_wildcard_declarations({"num_iterations": {"$intuniform": [100, 200]},
                                       "srvq_lr": {"$loguniform": [1e-5, 1e-3]}},
                                      key_for_path=key_for_path)


def test_the_group_seed_cannot_itself_be_a_wildcard():
    """it is the seed every wildcard in the file is drawn against; drawing it would have to
    draw itself."""
    with pytest.raises(WildcardError, match="cannot itself be a wildcard"):
        wc.validate_wildcard_declarations({"wildcard_group_seed": {"$intuniform": [0, 9]}},
                                          key_for_path=key_for_path)


def test_declaration_time_rejects_a_key_no_schema_declares_under_model_config():
    with pytest.raises(WildcardError, match="not a key of model_config.srvq"):
        wc.validate_wildcard_declarations(
            {"model_config": {"srvq": {"roundz": {"$intuniform": [1, 4]}}}},
            key_for_path=key_for_path)


def test_malformed_declarations_are_rejected():
    bad = [
        ({"x": {"$choice": []}}, "non-empty list"),
        ({"x": {"$choice": "abc"}}, "non-empty list"),
        ({"x": {"$choice": [1, 2], "$p": [1]}}, "one weight per"),
        ({"x": {"$choice": [1, 2], "$p": [0, 0]}}, "sums to 0"),
        ({"x": {"$choice": [1, 2], "$p": [1, -1]}}, "non-negative"),
        ({"x": {"$uniform": [1.0]}}, r"takes \[lo, hi\]"),
        ({"x": {"$uniform": [1.0, 0.0]}}, "lo > hi"),
        ({"x": {"$loguniform": [0.0, 1.0]}}, "needs lo > 0"),
        ({"x": {"$intuniform": [0.5, 3]}}, "whole numbers"),
        ({"x": {"$uniform": ["a", "b"]}}, "must be numbers"),
        ({"x": {"$ref": 3}}, "dotted path"),
        ({"x": {"$choice": [{"$choice": [1]}]}}, "itself a wildcard"),
    ]
    for cfg, why in bad:
        with pytest.raises(WildcardError, match=why):
            wc.validate_wildcard_declarations(cfg, key_for_path=lambda p: None)


def test_resolution_output_survives_the_repos_own_by_value_validator():
    """the OTHER half of property 3: the concrete result goes through exactly the validator
    every config has always gone through. a wildcard machine that produced configs the
    schema rejects would be a machine for writing unrunnable files."""
    from model_schema import validate_fork_model_config
    cfg = arm_config(with_mtp=True)
    cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm"]}
    cfg["model_config"]["srvq"]["commitment_weight"] = {"$uniform": [0.05, 0.5]}
    cfg["model_config"]["mtp"]["alpha"] = {"$uniform": [0.05, 0.4]}
    for seed in range(8):
        resolved, _ = wc.resolve(cfg, seed)
        validate_fork_model_config(resolved["model_config"], require_present=True)


# --- $ref ------------------------------------------------------------------------------------

def test_ref_resolves_after_its_target():
    """$ref is applied LAST, so it copies a drawn value rather than a spec -- which is what
    lets two keys that must agree be declared once."""
    cfg = {"model_config": {"srvq": {"rounds": {"$intuniform": [4, 12]}}},
           "mirror": {"$ref": "model_config.srvq.rounds"}}
    out, log = wc.resolve(cfg, 11)
    assert out["mirror"] == out["model_config"]["srvq"]["rounds"]
    assert isinstance(out["mirror"], int)
    # the log records the ref as its own entry, so the copy is discoverable and not implied.
    assert [r["pointer"] for r in log] == ["model_config.srvq.rounds", "mirror"]


def test_ref_may_point_at_a_literal_and_at_another_ref():
    cfg = {"a": 7, "b": {"$ref": "a"}, "c": {"$ref": "b"}}
    out, _ = wc.resolve(cfg, 1)
    assert out == {"a": 7, "b": 7, "c": 7}


def test_ref_copies_rather_than_aliases():
    """a shared list would make a later edit of one key silently edit the other."""
    cfg = {"a": [1, 2, 3], "b": {"$ref": "a"}}
    out, _ = wc.resolve(cfg, 1)
    out["b"].append(4)
    assert out["a"] == [1, 2, 3]


def test_a_ref_cycle_raises_instead_of_spinning():
    with pytest.raises(WildcardError, match="cycle"):
        wc.resolve({"a": {"$ref": "b"}, "b": {"$ref": "a"}}, 1)
    with pytest.raises(WildcardError, match="points at itself"):
        wc.validate_wildcard_declarations({"a": {"$ref": "a"}}, key_for_path=lambda p: None)


def test_a_ref_to_a_missing_path_names_the_path():
    with pytest.raises(WildcardError, match="model_config.srvq.roundz"):
        wc.validate_wildcard_declarations(
            {"model_config": {"srvq": {"rounds": 4}},
             "x": {"$ref": "model_config.srvq.roundz"}},
            key_for_path=lambda p: None)


def test_path_get_walks_lists_and_reports_where_it_stopped():
    cfg = {"a": {"b": [10, 20, {"c": 30}]}}
    assert wc.path_get(cfg, "a.b.2.c") == 30
    assert wc.path_get(cfg, "a.b.0") == 10
    with pytest.raises(WildcardError, match="is not an index into"):
        wc.path_get(cfg, "a.b.9")
    with pytest.raises(WildcardError, match="has no member"):
        wc.path_get(cfg, "a.b.0.c")


# --- persistence, and THE FIXED POINT ----------------------------------------------------------

def test_a_config_with_no_wildcards_is_passed_through_unchanged(tmp_path):
    """the property that lets this sit unconditionally in the loader's config path: every
    config shipped today has no wildcards and must be byte-identical through it."""
    cfg = arm_config(with_mtp=True)
    resolved, log = wc.resolve(cfg, 5)
    assert resolved == cfg and log == []
    assert json.dumps(resolved, sort_keys=True) == json.dumps(cfg, sort_keys=True)


def test_resolve_write_reload_resolve_is_a_fixed_point(tmp_path):
    """THE ACCEPTANCE CRITERION, stated by the design doc: resolved_config.json must be
    RUNNABLE AS IS. resolve -> write -> re-load -> resolve again must be identical, with no
    wildcards left. this is what catches a value that does not survive the json round trip
    (a float printed short, a tuple written as a list) as well as a resolver that left
    something undrawn."""
    cfg = arm_config(with_mtp=True)
    cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm", "l2norm"]}
    cfg["model_config"]["srvq"]["commitment_weight"] = {"$uniform": [0.05, 0.5]}
    cfg["model_config"]["srvq"]["rounds"] = {"$intuniform": [8, 12]}
    cfg["model_config"]["mtp"]["alpha"] = {"$loguniform": [0.01, 0.5]}
    cfg["num_iterations"] = {"$intuniform": [50, 150]}
    cfg["mirror_rounds"] = {"$ref": "model_config.srvq.rounds"}

    first = wc.resolve_config_file(cfg, 777, key_for_path=lambda p: None, source="memory")
    resolved_path, log_path = first.write(tmp_path / "run")

    reloaded = json.loads(open(resolved_path).read())
    assert not wc.has_wildcards(reloaded), "the persisted config still contains a wildcard"

    second, second_log = wc.resolve(reloaded, 777)
    assert second == reloaded == first.resolved_config, "resolution is not a fixed point"
    assert second_log == [], "a fixed point cannot have drawn anything"

    # the log is the post-facto discovery record the doc asks for.
    payload = json.loads(open(log_path).read())
    assert payload["group_seed"] == 777 and payload["source"] == "memory"
    records = payload["resolutions"]
    assert {r["pointer"] for r in records} == {
        "mirror_rounds", "model_config.mtp.alpha", "model_config.srvq.commitment_weight",
        "model_config.srvq.norm", "model_config.srvq.rounds", "num_iterations"}
    for r in records:
        assert set(r) == {"pointer", "spec", "value", "group_seed"}
        assert r["group_seed"] == 777
        assert wc.path_get(reloaded, r["pointer"]) == r["value"]
        assert wc.is_wildcard(r["spec"]), "the spec that produced the value is recorded"


def test_the_fixed_point_holds_for_a_float_drawn_near_a_bound(tmp_path):
    """the json round trip is where a fixed point usually dies. python's repr is shortest-
    round-trip, but this asserts it rather than assuming it, over many draws."""
    for seed in range(50):
        res = wc.resolve_config_file({"x": {"$uniform": [1e-8, 1.0]},
                                      "y": {"$loguniform": [1e-9, 1e-1]}},
                                     seed, key_for_path=lambda p: None)
        res.write(tmp_path / f"run{seed}")
        reloaded = json.loads((tmp_path / f"run{seed}" / wc.RESOLVED_CONFIG_NAME).read_text())
        assert reloaded == res.resolved_config


# --- the loader path ----------------------------------------------------------------------------

def write(tmp_path, name, cfg):
    path = tmp_path / name
    path.write_text(json.dumps(cfg, indent=4))
    return str(path)


def test_loader_resolves_wildcards_and_carries_the_resolution(tmp_path):
    import loader
    cfg = arm_config(with_mtp=True)
    cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm"]}
    path = write(tmp_path, "arm.json", cfg)

    args = loader.load_config(["--config_file", path])
    assert args.model_config["srvq"]["norm"] in ("rmsnorm", "layernorm")
    resolution = args.wildcard_resolution
    assert resolution.group_seed == cfg["wildcard_group_seed"]
    assert [r["pointer"] for r in resolution.log] == ["model_config.srvq.norm"]
    # the loader's merged model_config agrees with what was persisted, i.e. the run really
    # is the run the file describes.
    assert (resolution.resolved_config["model_config"]["srvq"]["norm"]
            == args.model_config["srvq"]["norm"])


def test_loader_group_seed_is_shared_by_a_pair_and_overridable(tmp_path):
    """the plumbing that makes an arm PAIR a block: both files state the same
    wildcard_group_seed, and --wildcard_group_seed moves the whole pair at once."""
    import loader
    paths = []
    for with_mtp in (False, True):
        cfg = arm_config(with_mtp=with_mtp)
        cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "layernorm", "l2norm"]}
        paths.append(write(tmp_path, f"arm{int(with_mtp)}.json", cfg))

    a, b = (loader.load_config(["--config_file", p]) for p in paths)
    assert a.model_config["srvq"]["norm"] == b.model_config["srvq"]["norm"]
    assert a.model_config.get("mtp") is None and b.model_config["mtp"]["depth"] == 4

    drawn = set()
    for seed in ("1", "2", "3", "4", "5", "6"):
        pair = [loader.load_config(["--config_file", p, "--wildcard_group_seed", seed])
                for p in paths]
        assert pair[0].model_config["srvq"]["norm"] == pair[1].model_config["srvq"]["norm"]
        drawn.add(pair[0].model_config["srvq"]["norm"])
    assert len(drawn) > 1, "the override never changed the draw"


def test_loader_rejects_an_out_of_schema_wildcard_before_anything_is_built(tmp_path):
    import loader
    cfg = arm_config()
    cfg["model_config"]["srvq"]["norm"] = {"$choice": ["rmsnorm", "banana"]}
    with pytest.raises(WildcardError, match="banana"):
        loader.load_config(["--config_file", write(tmp_path, "bad.json", cfg)])


def test_loader_leaves_a_wildcard_free_config_alone(tmp_path):
    """no resolution attribute, no files, no behaviour change: every config in configs/
    today takes this path."""
    import loader
    path = write(tmp_path, "plain.json", arm_config(with_mtp=True))
    args = loader.load_config(["--config_file", path])
    assert getattr(args, "wildcard_resolution", None) is None


@pytest.mark.parametrize("name", ["tinystories-img-srvq-base.json",
                                  "tinystories-img-srvq-mtp.json"])
def test_the_shipped_study_arms_are_unaffected(name):
    """the two arms this machinery was built for must be bit-identical through it until
    somebody deliberately wildcards something in them."""
    import pathlib
    import loader
    path = pathlib.Path(__file__).resolve().parent.parent / "configs" / name
    raw = json.loads(path.read_text())
    assert not wc.has_wildcards(raw)
    args = loader.load_config(["--config_file", str(path)])
    assert getattr(args, "wildcard_resolution", None) is None
    assert args.model_config["srvq"]["rounds"] == raw["model_config"]["srvq"]["rounds"]


def test_the_demo_arm_pair_is_legal_and_blocks():
    """configs/wildcard-demo/ is the end-to-end demonstration: the two shipped study arms
    with ONE inert field wildcarded (srvq.utilization_ema_decay, which srvq_schema declares
    an INSTRUMENT -- nothing in any forward path reads it). they live in a subdirectory
    because tests/test_config_schema.py globs `configs/*.json` and validates every file
    there by value, and a wildcard is not a legal by-value config. so they are validated
    HERE instead, and to the same standard: declarations legal, resolution legal, and the
    pair blocks."""
    import pathlib
    import loader
    from model_schema import validate_fork_model_config

    demo = pathlib.Path(__file__).resolve().parent.parent / "configs" / "wildcard-demo"
    paths = sorted(demo.glob("*.json"))
    assert len(paths) == 2, [p.name for p in paths]

    resolved = {}
    for path in paths:
        raw = json.loads(path.read_text())
        assert wc.has_wildcards(raw), f"{path.name} is the wildcard demo and has none"
        wc.validate_wildcard_declarations(raw, key_for_path=key_for_path)
        args = loader.load_config(["--config_file", str(path)])
        validate_fork_model_config(args.model_config, require_present=False)
        assert [r["pointer"] for r in args.wildcard_resolution.log] == \
            ["model_config.srvq.utilization_ema_decay"]
        resolved[path.name] = args.model_config["srvq"]["utilization_ema_decay"]

    (a, va), (b, vb) = resolved.items()
    assert va == vb, f"{a} drew {va} and {b} drew {vb}: the pair is not blocked"
    assert 0.90 <= va <= 0.99


# --- the check_value seam ------------------------------------------------------------------------

def test_check_value_is_the_same_check_the_validator_applies():
    """declaration-time validation must not be a SECOND implementation of the schema rules:
    two validators that agree today are two validators that disagree in six weeks."""
    key = Key("rounds", int, 10, lo=1, hi=16)
    assert cu.check_value(key, 4) == []
    assert cu.check_value(key, 0) and "must be >= 1" in cu.check_value(key, 0)[0]
    assert cu.check_value(key, 17) and "must be <= 16" in cu.check_value(key, 17)[0]
    assert cu.check_value(key, "4")
    assert cu.check_value(key, True), "bool is a subclass of int and must not pass"
    # and it agrees with validate_model_config on the same key/value.
    with pytest.raises(cu.ConfigError):
        cu.validate_model_config({"rounds": 0}, schema=(key,), where="x")


def test_deep_copies_mean_the_spec_cannot_be_edited_through_the_result():
    cfg = {"x": {"$choice": [[1, 2, 3]]}}
    original = copy.deepcopy(cfg)
    out, log = wc.resolve(cfg, 1)
    out["x"].append(4)
    log[0]["spec"]["$choice"].append("mutated")
    assert cfg == original
