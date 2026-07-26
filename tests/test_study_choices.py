# the study path has exactly one of everything, and a new choice-shaped key fails here.
#
# this is the tripwire the whole consolidation rests on. everything else was a deletion,
# and a deletion is only durable if reintroducing the thing is loud. the same discipline as
# tests/test_lints.py: a static pass over declared source, plus a PLANTED VIOLATION so the
# pass is proven to have teeth rather than merely to return an empty list.

import copy
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import lint_study_choices as lsc                                    # noqa: E402
import model_schema as ms                                           # noqa: E402
import srvq_schema as ss                                            # noqa: E402


def _errors(findings):
    return [f for f in findings if f[0] == "error"]


def test_the_shipped_study_is_clean():
    findings, report = lsc.scan()
    assert not _errors(findings), "\n".join(f"{k}: {m}" for _, k, m in _errors(findings))
    # and it actually looked at something
    assert report["keys_by_kind"]["pinned"], "no pinned keys were classified"
    assert report["keys_by_kind"]["fixed"], "no fixed keys were classified"


def test_there_are_exactly_two_study_configs_and_they_are_the_arms():
    assert len(lsc.STUDY_CONFIGS) == 2
    names = {json.load(open(os.path.join(ROOT, p)))["run_name"] for p in lsc.STUDY_CONFIGS}
    assert names == {"study-base", "study-mtp"}


def test_the_only_structural_difference_between_the_arms_is_the_mtp_block():
    a, b = [json.load(open(os.path.join(ROOT, p))) for p in lsc.STUDY_CONFIGS]
    fa, fb = lsc.flatten(a), lsc.flatten(b)
    diff = {k for k in set(fa) | set(fb)
            if fa.get(k, KeyError) != fb.get(k, KeyError)
            and not lsc._is_doc(k) and not k.startswith("model_config.mtp.")}
    # model_config and model_config.mtp are containers; run_name labels the arm.
    assert diff == {"model_config", "model_config.mtp", "run_name"}, sorted(diff)
    assert "mtp" not in a["model_config"] and "mtp" in b["model_config"]


# ---------------------------------------------------------------------------------
# the planted violations. one per rule.
# ---------------------------------------------------------------------------------

def _scan_with(tmp_path, mutate_base=None, mutate_mtp=None):
    """copy the two study configs into tmp_path, mutate, and scan THAT."""
    os.makedirs(tmp_path / "configs", exist_ok=True)
    out = []
    for rel, mut in zip(lsc.STUDY_CONFIGS, (mutate_base, mutate_mtp)):
        cfg = json.load(open(os.path.join(ROOT, rel)))
        if mut:
            mut(cfg)
        p = tmp_path / rel
        json.dump(cfg, open(p, "w"), indent=2)
        out.append(rel)
    return lsc.scan(root=str(tmp_path), configs=tuple(out))


def test_an_undeclared_choice_shaped_key_fails(tmp_path):
    """THE RULE THAT MATTERS. a key the schema declares with more than one legal value,
    appearing in a study config, and not accounted for in PINNED / SEARCH / ARM."""
    # `selection` is choice-shaped and IS declared (pinned). temporarily un-declare it and
    # the lint must object -- that is what would happen to a newly added alternative.
    saved = lsc.PINNED.pop("model_config.srvq.selection")
    try:
        findings, _ = lsc.scan()
        errs = _errors(findings)
        assert errs, "an undeclared choice-shaped key was not caught"
        assert any("choice-shaped" in m for _, _, m in errs), errs
    finally:
        lsc.PINNED["model_config.srvq.selection"] = saved


def test_a_pinned_trunk_capability_moved_off_its_pin_fails(tmp_path):
    findings, _ = _scan_with(
        tmp_path,
        mutate_base=lambda c: c["model_config"].__setitem__("attn_gate", "sigmoid"),
        mutate_mtp=lambda c: c["model_config"].__setitem__("attn_gate", "sigmoid"))
    errs = _errors(findings)
    assert any("attn_gate" in k and "pinned to 'none'" in m for _, k, m in errs), errs


def test_the_two_arms_differing_on_a_non_arm_key_fails(tmp_path):
    findings, _ = _scan_with(
        tmp_path, mutate_mtp=lambda c: c["model_config"].__setitem__("vocab_size", 2048))
    errs = _errors(findings)
    assert any("vocab_size" in k and "disagree" in m for _, k, m in errs), errs


def test_arms_may_differ_on_a_declared_search_dimension(tmp_path):
    """THE COROLLARY, and it is the reason the lint is a registry and not an inference:
    the study optimizes each arm for its OWN fastest loss descent, so the two arms landing
    on different optimizers -- or different batch sizes, or different model sizes -- is a
    RESULT, not a violation. a lint that forbade it would destroy the signal the design
    exists to capture."""
    findings, _ = _scan_with(
        tmp_path,
        mutate_base=lambda c: c.update(optimizer="adam8bit", batch_size=128),
        mutate_mtp=lambda c: c.update(optimizer="aurora", batch_size=256))
    assert not _errors(findings), _errors(findings)


def test_a_resurrected_dead_key_fails(tmp_path):
    findings, _ = _scan_with(
        tmp_path,
        mutate_base=lambda c: c["model_config"]["srvq"].__setitem__("simvq", "shared"),
        mutate_mtp=lambda c: c["model_config"]["srvq"].__setitem__("simvq", "shared"))
    errs = _errors(findings)
    assert any("simvq" in k for _, k, m in errs), errs


# ---------------------------------------------------------------------------------
# the dead keys are rejected by the SCHEMAS too, not only by the lint
# ---------------------------------------------------------------------------------

def test_every_deleted_key_is_rejected_by_its_schema():
    """the lint covers the study path; the schema covers every config anywhere. both,
    because the lint is the thing a new arm's author would forget to run."""
    from config_utils import ConfigError
    base = json.load(open(os.path.join(ROOT, "configs/study-mtp.json")))["model_config"]
    base = copy.deepcopy(base)
    base["training_seqlen"] = 384

    for dead in ms.DEAD_MTP_KEYS:
        cfg = copy.deepcopy(base)
        cfg["mtp"][dead] = "anything"
        with pytest.raises(ConfigError, match=dead):
            ms.validate_fork_model_config(cfg)

    for dead in ss.DEAD_SRVQ_KEYS:
        cfg = copy.deepcopy(base)
        cfg["srvq"][dead] = 1
        with pytest.raises(ConfigError, match=dead):
            ms.validate_fork_model_config(cfg)


def test_the_dead_key_lists_name_what_replaced_them():
    """a bare tuple of strings is a list of typos to a reader six months from now."""
    for mod, name in ((ms, "DEAD_MTP_KEYS"), (ss, "DEAD_SRVQ_KEYS")):
        src = open(os.path.join(ROOT, mod.__name__ + ".py")).read()
        for key in getattr(mod, name):
            # every dead key is named in a comment beside the tuple, not merely listed
            assert src.count(key) >= 2, f"{key} is listed but never explained"


def test_the_lint_runs_as_a_script():
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(ROOT, "lint_study_choices.py")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "exactly one of everything" in r.stdout
