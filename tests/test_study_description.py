# tools/describe_study.py -- the static, training-free description of the study.
#
# the explicit ask was to see what these definitions look like WITHOUT a training run, so
# the thing being tested is that one forward pass on one synthetic batch says everything
# there is to say about the objective, the topology, the stream, the rate and the
# partition -- and that the counts it prints are 1 where they must be 1.
#
# these tests are also where "exactly one loss for the sequence model" stops being prose.

import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

sys.path.insert(0, os.path.join(ROOT, "tools"))
import describe_study as ds                                         # noqa: E402

BASE = os.path.join(ROOT, "configs/study-base.json")
MTP = os.path.join(ROOT, "configs/study-mtp.json")


@pytest.fixture(scope="module")
def described():
    return {"base": ds.describe(BASE, batch=2), "mtp": ds.describe(MTP, batch=2)}


# ---------------------------------------------------------------------------------
# THE COUNTS. this is the test the whole exercise exists for.
# ---------------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_there_is_exactly_one_loss_for_the_sequence_model(described, arm):
    d = described[arm]
    assert d["sequence_model_loss_terms"] == ["main"], d["loss_terms"].keys()
    assert d["loss_terms"]["main"]["shape"] == [], "the main loss is a scalar"
    assert d["loss_terms"]["main"]["finite"]


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_there_is_exactly_one_of_each_singular_thing(described, arm):
    d = described[arm]
    for k in ("codecs", "reconstruction_objectives", "attention_implementations",
              "anchor_samplers"):
        assert d[k] == 1, k


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_the_codec_contributes_exactly_three_named_terms_and_no_more(described, arm):
    """three, because a VQ codec has three: reconstruction, codebook, commitment. they are
    the CODEC's, they are separately named and separately weighted, and none of them is
    ever folded into the sequence model's one loss."""
    assert described[arm]["codec_loss_terms"] == \
        ["srvq_codebook", "srvq_commit", "srvq_recon"]


def test_the_only_extra_term_in_the_mtp_arm_is_the_ablation(described):
    base = set(described["base"]["loss_terms"])
    mtp = set(described["mtp"]["loss_terms"])
    assert mtp - base == {"mtp"}, mtp - base
    assert base - mtp == set()


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_every_term_carries_its_own_weight_and_nothing_is_pre_weighted(described, arm):
    for name, v in described[arm]["loss_terms"].items():
        assert isinstance(v["weight"], float)
        assert v["finite"], name


# ---------------------------------------------------------------------------------
# topology and the partition
# ---------------------------------------------------------------------------------

def test_the_mtp_arm_is_the_base_arm_plus_a_head(described):
    b, m = described["base"], described["mtp"]
    assert b["topology"]["mtp_head"] is None
    assert m["topology"]["mtp_head"] is not None
    for g in ("trunk_encoder", "trunk_decoder", "embedding", "unembed", "codec"):
        assert b["parameters"][g] == m["parameters"][g], g
    assert "mtp_head" not in b["parameters"]
    assert m["parameters"]["mtp_head"]["params"] > 0
    assert m["parameters_total"] > b["parameters_total"]


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_the_optimizer_partition_covers_every_parameter_exactly_once(described, arm):
    d = described[arm]
    counted = sum(c for _, c in d["optimizer_partition"]["groups"].values())
    assert counted == d["parameters_total"], d["optimizer_partition"]["groups"]


def test_the_reported_partition_matches_loader_build_optimizers():
    """describe_study mirrors loader.build_optimizers' partition rather than constructing
    an optimizer (bnb and the fused kernels need a gpu). two descriptions of one thing, so
    they are pinned against each other here."""
    import loader
    import pgptlformer
    cfg, mc = ds.load_study_config(MTP)
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(mc)
    reported = ds.optimizer_partition(model, cfg)["groups"]

    named = dict(model.named_parameters())
    special = {"what_the_embedder_doin.weight", "tokenpicker_head.weight"}
    codec = {n for n in named if n.startswith("srvq_codec.")}
    # loader.build_optimizers puts >=2-D trunk tensors in the matrix group and the rest in
    # the scalar group, with the codec split off at its own lr; see its comments.
    matrix = [n for n, p in named.items()
              if n not in special and n not in codec and p.ndim >= 2]
    scalar = [n for n, p in named.items()
              if n not in special and n not in codec and p.ndim < 2]
    assert reported[f"matrix ({cfg['optimizer']}, lr 0.02)"][0] == len(matrix)
    assert reported[f"scalar ({cfg['optimizer']}, lr 0.02)"][0] == len(scalar)
    assert reported["codec (Adam, srvq_lr)"][0] == len(codec)
    assert loader.SRVQ_DEFAULT_LR > 0


# ---------------------------------------------------------------------------------
# the stream and the rate
# ---------------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_one_vocabulary_one_embedding_and_disjoint_id_ranges(described, arm):
    s = described[arm]["token_stream"]
    assert s["embedding_tables"] == 1
    lo, hi = s["id_ranges"]["srvq_codes"]
    assert s["id_ranges"]["ascii"][1] <= lo, "the ascii and code ranges overlap"
    for special in ("pad", "eos", "sentinels_from"):
        assert not lo <= s["id_ranges"][special] < hi, special
    assert 0 < s["ids_used_of_vocab"] <= 1.0


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_the_decoder_row_holds_the_code_stream(described, arm):
    d = described[arm]
    cc = d["codec_rate"]["code_count"]
    assert cc + 2 <= d["topology"]["seq_len"], "1 pad + codes + 1 eos must fit"


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_the_rate_is_reported_and_the_q90_match_is_reported_as_UNVERIFIED(described, arm):
    """THE STANDING TERM IS 'SRVQ at matched rate to JPEG XL q90' AND IT IS NOT MET.

    the rate itself is arithmetic and is reported exactly. the MATCH is a comparison
    against the corpus's recorded per-document jxl_bytes, the corpus does not exist, and
    this test exists to make sure nobody closes that hole with an assumed q90 bitrate --
    `matched` must stay None until a measurement fills it."""
    r = described[arm]["codec_rate"]
    assert r["bits_per_page"] == r["code_count"] * 9.0        # log2(512)
    assert r["matched"] is None, \
        "the q90 rate match must not be asserted from a default; it needs the corpus"
    assert "corpus does not exist" in r["how_to_close_it"]


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_the_patch_tiling_covers_the_page_exactly(described, arm):
    r = described[arm]["codec_rate"]
    h, w, c = r["page"]
    assert h % r["patch"] == 0 and w % r["patch"] == 0
    assert r["patch_tokens"] == (h // r["patch"]) * (w // r["patch"])
    assert r["samples_per_patch"] == r["patch"] ** 2 * c


@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_the_prefix_curriculum_cuts_only_at_round_boundaries(described, arm):
    p = described[arm]["prefix_curriculum"]
    assert p["cut"] == "ROUND boundaries only"
    assert len(p["weights"]) == 10
    for depth in p["drawn_depths_this_batch"]:
        assert depth % 32 == 0 and depth >= 32, depth


# ---------------------------------------------------------------------------------
# it is a DESCRIPTION, not a training run
# ---------------------------------------------------------------------------------

def test_it_takes_no_optimizer_step_and_reads_no_data_file():
    src = open(os.path.join(ROOT, "tools/describe_study.py")).read()
    for banned in (".backward(", ".step()", "next_batch(", "np.load", "for step in"):
        assert banned not in src, f"describe_study.py must not {banned}"
    assert "torch.no_grad()" in src


def test_the_script_runs_and_prints_the_counts():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/describe_study.py")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert out.count("sequence-model terms: 1 ['main']") == 2, "one per arm"
    for line in ("codecs                       1",
                 "reconstruction_objectives    1",
                 "attention_implementations    1",
                 "anchor_samplers              1"):
        assert line in out, line
    assert "ABSENT (base arm)" in out
