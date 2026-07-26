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
#   * the LEARNED codec's place at q90's matched distortion is reported UNVERIFIED -- a
#     number that only a fit can produce must not be asserted from a default. what IS
#     reported there is measured on the batch: q90's own bits and RMSE, and the
#     top-k-by-magnitude null, which is parameter-free and therefore needs no fit.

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
def test_the_rate_is_reported_and_the_LEARNED_codec_is_reported_as_UNVERIFIED(described, arm):
    """THE STANDING TERM IS 'SRVQ at q90's DISTORTION, and the rate is the result'.

    the codec's rate arithmetic is exact and is asserted here, including the value bits --
    decision (a) retains unquantized ground-truth coefficients, so a rate quoted as the
    support alone would be a codec that cannot be decoded. q90's bits and the null's bits
    are measured on the batch. the one number a forward pass cannot produce is where the
    LEARNED sparsifier lands, and this test exists to make sure nobody closes that hole
    with a default."""
    m = described[arm]["matched_distortion"]
    s = described[arm]["codec_shape"]
    assert m["codec"]["support_bits_per_page"] == s["decoder_stream_length"] * 9.0
    assert m["codec"]["value_bits_per_page"] == s["decoder_stream_length"] * 32.0
    assert m["codec"]["bits_per_page"] == (m["codec"]["support_bits_per_page"]
                                           + m["codec"]["value_bits_per_page"])
    assert m["q90"]["bits_per_page"] > 0 and m["q90"]["rmse8"] > 0
    assert m["learned_codec_at_matched_distortion"] is None, \
        "where the learned codec lands at q90's distortion needs a fit, not a default"
    assert "a fit" in m["what_would_close_it"]
