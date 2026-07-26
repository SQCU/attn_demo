# tools/describe_study.py -- the static, training-free description of the study.
#
# the explicit ask was to see what these definitions look like WITHOUT a training run, and
# what survives here is only the part of that description a directive is attached to:
#
#   * exactly one loss for the sequence model, and exactly one of each singular thing
#     (one codec, one reconstruction objective, one attention implementation, one anchor
#     sampler) -- the consolidation directive, measured on the built model rather than on
#     the config text.
#   * the mtp arm is the base arm plus a head, and the only extra loss term is the
#     ablation -- the two arms differ only by the `mtp` block, and that difference is the
#     study.
#   * the q90 rate match is reported UNVERIFIED -- a constant that has not been measured
#     must not be asserted from a default.

import os
import sys

import pytest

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


def test_the_only_extra_term_in_the_mtp_arm_is_the_ablation(described):
    base = set(described["base"]["loss_terms"])
    mtp = set(described["mtp"]["loss_terms"])
    assert mtp - base == {"mtp"}, mtp - base
    assert base - mtp == set()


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
