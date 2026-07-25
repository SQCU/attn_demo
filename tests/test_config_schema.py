"""every file in configs/ validates against MODEL_CONFIG_SCHEMA and builds a model.

this is the test that closes the drift class, so it is worth saying what the class IS.

three forces were converging on configs/:
  * config_utils reads every key by VALUE and raises on missing/mistyped/out-of-range,
  * loader.merge_config was made strict -- an unknown key is an error, not a warning,
  * the model grew knobs (attn_gate, attention_deux_norm) that default to legacy.

each of those is individually correct and all three together are a trap: a shipped config
that omits a key now either gets REJECTED at load or silently inherits a default that
nobody chose. and the reason it is a *class* of bug rather than an incident is that no
diff shows it. two configs in the same directory that look like siblings can declare
different key sets, and the only place that difference becomes visible is eight hours into
a training run.

so: not "fix the six configs", but "assert, for every file in the directory, forever, that
its KEYS are the schema's keys". a new config that forgets attn_gate fails here, at import
speed, before it burns a GPU-hour.

this fork adds two things to the schema and one to this file: `z_loss_coefficient` (the
trunk keeps it a top-level Hyperparameter; here it is injected into the model config so the
weight lives next to its term in LossBundle.aux) and the nested `mtp` block, which is
validated with the same Key machinery one level down.

the model build uses a tiny SHAPE override -- a full-size 6-layer d=768 t5 build per config
is ~40x the wall clock for no extra coverage, and the shape keys are already range-checked
by the schema. every other key is used EXACTLY as shipped, which is the part that matters:
the question is whether the file's declarations are legal and coherent, not whether 768
still multiplies.
"""
import json
import pathlib

import pytest

import config_utils as cu
import model_schema as ms
import pgptlformer
from config_utils import ConfigError, Key
# this fork validates against ITS schema: upstream's table plus z_loss_coefficient and the
# nested mtp block. see model_schema.py -- config_utils.py is deliberately unedited.
from model_schema import (FORK_MODEL_CONFIG_SCHEMA as MODEL_CONFIG_SCHEMA, MTP_SCHEMA,
                          validate_fork_model_config as validate_model_config)

REPO = pathlib.Path(__file__).resolve().parent.parent
CONFIGS = sorted((REPO / "configs").glob("*.json"))
NAMES = [p.name for p in CONFIGS]

# shrink the build without touching a single semantic key.
TINY_SHAPE = {"num_layers": 1, "dim": 64, "dim_head": 16, "headcount": 4,
              "training_seqlen": 128}
# A*K must be a multiple of the flex tile size for the flex arm; 32*4 = 128.
TINY_MTP_ANCHORS = 32
# the srvq codec is a second network with its own shape keys, and the shipped one is 320
# codes of a 512-entry codebook -- 10.5M parameters of codebook alone, per config, for a
# test that is asking whether the FILE is coherent. shrunk on exactly the same terms as
# TINY_SHAPE: the geometric keys (page/tile) are used as shipped because they are the
# claim; the budget keys are not. code_count = 4*16 = 64 still leaves room for
# TINY_MTP_ANCHORS + depth, and prefix_depth_probabilities must have `rounds` entries.
TINY_SRVQ = {"rounds": 4, "slots": 16, "codebook_size": 32, "width": 64, "heads": 4,
             "encoder_layers": 1, "decoder_layers": 1,
             "prefix_depth_probabilities": [1, 1, 1, 1]}


def load(path):
    return json.loads(path.read_text())


def test_the_config_directory_is_not_empty():
    """a suite that iterates a directory and finds nothing passes vacuously."""
    assert len(CONFIGS) >= 6, NAMES


# --- the schema is the same table the model reads ------------------------------------------

def test_schema_choice_sets_match_pgptlformers_canonical_tuples():
    """config_utils must not import torch, so it restates these tuples. if they ever
    diverge, the schema accepts a value the model then rejects (or worse, the reverse)."""
    assert cu.NORM_KINDS == pgptlformer.NORM_KINDS
    assert cu.ATTN_GATE_KINDS == pgptlformer.ATTN_GATE_KINDS
    assert cu.ATTN_II_NORM_KINDS == pgptlformer.ATTN_II_NORM_KINDS


def test_schema_keys_are_exactly_the_loader_dataclass_model_config_keys():
    """merge_config rejects any model_config key the dataclass does not define, so a
    schema key the dataclass lacks is unreachable and a dataclass key the schema lacks is
    undocumented. they must be the same set."""
    import loader
    assert {k.name for k in MODEL_CONFIG_SCHEMA} == set(loader.Hyperparameters().model_config)


def test_schema_defaults_match_the_loader_dataclass_defaults():
    import loader
    defaults = loader.Hyperparameters().model_config
    for key in MODEL_CONFIG_SCHEMA:
        assert key.default == defaults[key.name], key.name


def test_the_mtp_fixture_is_a_legal_config():
    """tiny_mtp_config drives every mtp test in this suite; if it is not a legal shipped
    config the mtp half of the suite can be green while every mtp file is rejected."""
    from conftest import tiny_mtp_config
    validate_model_config(tiny_mtp_config("dense"))
    validate_model_config(tiny_mtp_config("flex"))


def test_the_shared_fixtures_are_themselves_legal_configs():
    """conftest's tiny_config/tiny_t5_config are what most of this suite builds from. if
    they are not schema-legal, the suite can be entirely green while every file in
    configs/ is rejected at load -- which is very nearly the situation this test exists to
    prevent."""
    from conftest import assert_schema_complete, tiny_config, tiny_t5_config
    assert_schema_complete(tiny_config())
    assert_schema_complete(tiny_t5_config())


def test_every_schema_key_is_documented():
    for key in MODEL_CONFIG_SCHEMA:
        assert len(key.doc) > 20, f"{key.name} has no usable doc"
    assert len(cu.schema_table(MODEL_CONFIG_SCHEMA)) == len(MODEL_CONFIG_SCHEMA)


# --- every shipped config, as shipped ------------------------------------------------------

@pytest.mark.parametrize("path", CONFIGS, ids=NAMES)
def test_shipped_config_model_section_validates_as_written(path):
    """require_present=True: the KEYS are checked against the file, not against the
    dataclass-merged result. this is the assertion that catches an omission."""
    validate_model_config(load(path)["model_config"], where=path.name)


@pytest.mark.parametrize("path", CONFIGS, ids=NAMES)
def test_shipped_config_top_level_keys_are_all_hyperparameters(path):
    import dataclasses
    import loader
    known = {f.name for f in dataclasses.fields(loader.Hyperparameters())} | {"model_config"}
    unknown = sorted(k for k in load(path) if k not in known and not cu.is_doc_key(k))
    assert not unknown, f"{path.name}: unknown top-level key(s) {unknown}"


@pytest.mark.parametrize("path", CONFIGS, ids=NAMES)
def test_shipped_config_training_seqlen_agrees_with_sequence_length(path):
    """merge_config OVERWRITES model_config['training_seqlen'] from the top-level
    sequence_length. a file where the two disagree is a file whose stated model shape is a
    lie -- it builds at the other number and says nothing."""
    raw = load(path)
    assert raw["model_config"]["training_seqlen"] == raw["sequence_length"], path.name


@pytest.mark.parametrize("path", CONFIGS, ids=NAMES)
def test_shipped_config_merges_and_survives_the_startup_validator(path):
    import loader
    merged = loader.merge_config(loader.Hyperparameters(), load(path))
    validate_model_config(merged.model_config, where=path.name, require_present=False)


@pytest.mark.parametrize("path", CONFIGS, ids=NAMES)
def test_shipped_config_builds_a_model_and_honors_its_switches(path):
    """construct for real, then assert the file's switches reached the block. a config
    that validates and then builds something other than what it says is the original
    incident in a new costume."""
    cfg = dict(load(path)["model_config"])
    cfg.update(TINY_SHAPE)
    if cfg.get("mtp"):
        # borrow_layers index real decoder blocks, so they must follow the shape override.
        # everything else about the mtp block is used exactly as shipped.
        cfg["mtp"] = dict(cfg["mtp"], borrow_layers=[0],
                          num_anchors=TINY_MTP_ANCHORS, own_window=8)
    if cfg.get("srvq"):
        cfg["srvq"] = dict(cfg["srvq"], **TINY_SRVQ)
    model = pgptlformer.PGPT_Lformer(cfg)
    blocks = model.encoder if cfg["is_t5"] else model.lambdaformer.blocks
    block = blocks[0]
    assert block.attention_II is cfg["attention_deux"], path.name
    assert block.attention_II_norm == cfg["attention_deux_norm"], path.name
    assert block.attn_gate_kind == cfg["attn_gate"], path.name
    assert block.rotbase == cfg["rotary_embedding_base"], path.name
    assert block.qknorm_kind == cfg["qknorm"], path.name
    if cfg["is_t5"]:
        assert len(model.encoder) == len(model.decoder) == cfg["num_layers"], path.name
        assert model.pad_token_id == cfg["pad_token_id"], path.name
    # the mtp head is built iff the file declares one, and never otherwise.
    assert (model.mtp_head is not None) == bool(cfg.get("mtp")), path.name
    if cfg.get("mtp"):
        assert model.mtp_head.attn_impl == cfg["mtp"]["attn_impl"], path.name
        assert model.mtp_head.depth == cfg["mtp"]["depth"], path.name
        assert model.mtp_head.alpha == cfg["mtp"]["alpha"], path.name
    # the srvq codec is built iff the file declares one, and never otherwise: a config
    # with no `srvq` block must be bit-identical to the trunk.
    assert (model.srvq_codec is not None) == bool(cfg.get("srvq")), path.name
    if cfg.get("srvq"):
        assert model.srvq_codec.code_count == cfg["srvq"]["slots"] * cfg["srvq"]["rounds"]
        assert model.srvq_codec.tile_h == cfg["srvq"]["tile_height"], path.name
        assert model.srvq_codec.tile_w == cfg["srvq"]["tile_width"], path.name
        assert model.srvq_codec.code_token_base == cfg["srvq"]["code_token_base"], path.name


@pytest.mark.parametrize("path", CONFIGS, ids=NAMES)
def test_shipped_config_special_ids_fit_the_vocabulary(path):
    """a pad/eos/sentinel id at or past vocab_size indexes off the end of the embedding.
    range-checkable per key, but only cross-checkable here."""
    cfg = load(path)["model_config"]
    v = cfg["vocab_size"]
    for name in ("pad_token_id", "eos_token_id", "mask_token_start_id"):
        value = cfg.get(name)
        if value is not None:
            assert 0 <= value < v, f"{path.name}: {name}={value} outside vocab_size={v}"


def test_the_two_void_ablation_configs_say_what_they_do():
    """ascii_eos_model.json and ascii_eos_model_rollouttest.json both declared
    attention_deux: false and both got attention-II anyway, because the key was read by
    presence. the value stays false -- that is what the file asked for and what makes the
    ablation an ablation -- and each file now carries a _note saying so, because anyone
    comparing against an old checkpoint of the same run_name needs to know it is not
    comparable."""
    for name in ("ascii_eos_model.json", "ascii_eos_model_rollouttest.json"):
        cfg = load(REPO / "configs" / name)["model_config"]
        assert cfg["attention_deux"] is False, name
        assert "_note" in cfg, f"{name} lost its void-ablation note"
        assert "attention-II ON" in cfg["_note"], name
        built = pgptlformer.vit22_tformer({**cfg, **TINY_SHAPE})
        assert built.attention_II is False, name


# --- the validator itself ------------------------------------------------------------------
# a validator that cannot fail passes every config in the world.

MINIMAL = {k.name: k.default for k in MODEL_CONFIG_SCHEMA if k.required}


def test_the_minimal_schema_defaults_are_themselves_valid():
    validate_model_config(dict(MINIMAL))


def test_validator_rejects_an_unknown_key():
    with pytest.raises(ConfigError, match="attenton_deux"):
        validate_model_config({**MINIMAL, "attenton_deux": True})


def test_validator_rejects_a_missing_required_key():
    cfg = dict(MINIMAL)
    del cfg["attn_gate"]
    with pytest.raises(ConfigError, match="'attn_gate' is required and missing"):
        validate_model_config(cfg)


def test_validator_rejects_a_bad_choice_and_a_bad_type_and_a_bad_range():
    with pytest.raises(ConfigError, match="must be one of"):
        validate_model_config({**MINIMAL, "qknorm": "dynamic_shape_rmsnrom"})
    with pytest.raises(ConfigError, match="must be int"):
        validate_model_config({**MINIMAL, "dim": "768"})
    with pytest.raises(ConfigError, match="must be >= 1"):
        validate_model_config({**MINIMAL, "num_layers": 0})


def test_validator_rejects_a_boolean_where_an_int_belongs():
    """bool is a subclass of int, so isinstance(True, int) is True and a plain type check
    lets `"num_layers": true` through as 1."""
    with pytest.raises(ConfigError, match="boolean"):
        validate_model_config({**MINIMAL, "num_layers": True})


def test_validator_rejects_a_stringly_typed_boolean():
    with pytest.raises(ConfigError, match="'attention_deux' must be bool"):
        validate_model_config({**MINIMAL, "attention_deux": "false"})


def test_validator_enforces_the_head_dimension_invariant():
    with pytest.raises(ConfigError, match=r"dim_head\*headcount"):
        validate_model_config({**MINIMAL, "headcount": 11})


def test_validator_requires_the_t5_ids_only_when_is_t5():
    validate_model_config({**MINIMAL, "is_t5": False})            # absent: fine
    with pytest.raises(ConfigError, match="required when is_t5 is true"):
        validate_model_config({**MINIMAL, "is_t5": True})
    with pytest.raises(ConfigError, match="must not be null when is_t5 is true"):
        validate_model_config({**MINIMAL, "is_t5": True, "pad_token_id": None,
                               "eos_token_id": 1, "mask_token_start_id": 2})
    validate_model_config({**MINIMAL, "is_t5": True, "pad_token_id": 0,
                           "eos_token_id": 1, "mask_token_start_id": 2})


def test_validator_reports_every_problem_at_once():
    """one exception per run, not one per fix. a half-migrated config is worse than an
    unmigrated one, because it looks done."""
    cfg = dict(MINIMAL)
    del cfg["attn_gate"]
    del cfg["is_t5"]
    cfg["qknorm"] = "nope"
    cfg["bogus"] = 1
    with pytest.raises(ConfigError) as e:
        validate_model_config(cfg)
    msg = str(e.value)
    for expected in ("attn_gate", "is_t5", "qknorm", "bogus"):
        assert expected in msg, msg


def test_doc_keys_are_ignored_by_the_validator_and_dropped_by_the_merge():
    import loader
    validate_model_config({**MINIMAL, "_note": "why this file is like this"})
    merged = loader.merge_config(loader.Hyperparameters(), {
        "_comment": "top level documentation",
        "model_config": {"_note": "nested documentation", "num_layers": 3},
    })
    assert merged.model_config["num_layers"] == 3
    assert not [k for k in merged.model_config if cu.is_doc_key(k)]
    assert not hasattr(merged, "_comment")


def test_extend_schema_adds_and_overrides_without_editing_the_base():
    """the mechanism a fork uses instead of editing MODEL_CONFIG_SCHEMA."""
    extended = cu.extend_schema(
        Key("extra_knob", int, 7, lo=0, required=True, doc="a downstream key"),
        Key("num_layers", int, 4, lo=2, required=True, doc="tightened downstream"),
        base=MODEL_CONFIG_SCHEMA)
    names = [k.name for k in extended]
    assert "extra_knob" in names
    assert len(names) == len(set(names)), "extend_schema must not duplicate a key"
    assert {k.name for k in MODEL_CONFIG_SCHEMA} == set(names) - {"extra_knob"}, \
        "the schema passed as base must be untouched"
    # validate against the extended tuple directly: validate_fork_model_config is bound
    # to this fork's schema, so the generic validator is the one under test here.
    with pytest.raises(ConfigError, match="extra_knob"):
        cu.validate_model_config(dict(MINIMAL), schema=extended)
    with pytest.raises(ConfigError, match="must be >= 2"):
        cu.validate_model_config({**MINIMAL, "extra_knob": 1, "num_layers": 1},
                                 schema=extended)
    cu.validate_model_config({**MINIMAL, "extra_knob": 1}, schema=extended)


# --- the mtp block ---------------------------------------------------------------------

MTP_MINIMAL = {k.name: (k.default if k.name != "borrow_layers" else [0, 1])
               for k in MTP_SCHEMA if k.required}
T5_MINIMAL = {**MINIMAL, "is_t5": True, "pad_token_id": 0, "eos_token_id": 1,
              "mask_token_start_id": 2, "num_layers": 4}


def test_the_minimal_mtp_block_is_valid():
    validate_model_config({**T5_MINIMAL, "mtp": dict(MTP_MINIMAL)})


def test_a_config_without_an_mtp_block_is_still_valid():
    """the trunk configs in this very directory have no mtp block and must not need one."""
    validate_model_config(dict(MINIMAL))
    validate_model_config({**MINIMAL, "mtp": None})


def test_mtp_is_rejected_on_a_non_t5_config():
    """the head is only wired for forward_t5. building it on an AR config used to be an
    assert three frames into __init__; it is a config error now."""
    with pytest.raises(ConfigError, match="only wired for the t5"):
        validate_model_config({**MINIMAL, "is_t5": False, "mtp": dict(MTP_MINIMAL)})


def test_mtp_nested_keys_are_type_and_choice_checked():
    with pytest.raises(ConfigError, match=r"(?s)model_config\.mtp.*'attn_impl' must be one of"):
        validate_model_config({**T5_MINIMAL,
                               "mtp": {**MTP_MINIMAL, "attn_impl": "decomposed"}})
    with pytest.raises(ConfigError, match=r"'depth' must be >= 1"):
        validate_model_config({**T5_MINIMAL, "mtp": {**MTP_MINIMAL, "depth": 0}})
    with pytest.raises(ConfigError, match=r"unknown key"):
        validate_model_config({**T5_MINIMAL, "mtp": {**MTP_MINIMAL, "atn_impl": "flex"}})


def test_mtp_required_keys_must_be_written_in_the_file():
    cfg = dict(MTP_MINIMAL)
    del cfg["attn_impl"]
    with pytest.raises(ConfigError, match="'attn_impl' is required and missing"):
        validate_model_config({**T5_MINIMAL, "mtp": cfg})


def test_the_deleted_flex_mask_keys_are_rejected_not_ignored():
    """`flex_mask_build` / `flex_mask_compile` configured an eager island that no longer
    exists. a config still carrying them is a config whose author believes something
    untrue about the run, so it fails rather than being silently ignored."""
    for dead in ms.DEAD_MTP_KEYS:
        with pytest.raises(ConfigError, match=f"mtp.{dead}"):
            validate_model_config({**T5_MINIMAL, "mtp": {**MTP_MINIMAL, dead: True}})


def test_borrow_layers_must_index_real_decoder_blocks():
    """zip(self.borrowed, borrowed_kvs) truncates to the shorter side without a word, so
    an out-of-range index used to silently delete a head layer -- never executed, never
    gradient-updated, no error. duplicates silently SWAPPED K/V between head layers."""
    for bad, why in (([1, 9], "not a valid decoder index"),
                     ([2, 2], "duplicates"),
                     ([], "empty")):
        with pytest.raises(ConfigError, match=why):
            validate_model_config({**T5_MINIMAL,
                                   "mtp": {**MTP_MINIMAL, "borrow_layers": bad}})


def test_every_mtp_schema_key_is_documented():
    for key in MTP_SCHEMA:
        assert len(key.doc) > 20, f"mtp.{key.name} has no usable doc"


def test_z_loss_coefficient_is_a_model_config_key_in_this_fork():
    """upstream keeps it top-level and weights z in the trainer. here it rides in the
    model config so LossBundle.aux['z'] carries its own weight -- which is the whole
    reason total() takes no arguments."""
    names = {k.name for k in MODEL_CONFIG_SCHEMA}
    assert "z_loss_coefficient" in names and "mtp" in names
    assert {k.name for k in cu.MODEL_CONFIG_SCHEMA} < names, \
        "the fork schema must EXTEND upstream's, not replace it"
    validate_model_config({**MINIMAL, "z_loss_coefficient": 5e-5})
    with pytest.raises(ConfigError, match="z_loss_coefficient"):
        validate_model_config({**MINIMAL, "z_loss_coefficient": -1})
