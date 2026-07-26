"""tests for the MTP early-acceleration sweep tooling.

three things are worth a test here and they are not the obvious one ("does the driver
run"). they are the three places where a silent wrong answer is possible:

  1. THE GRID IS DIFF-MINIMAL. the whole study is "these two configs differ by the
     `mtp` block and nothing else". a generator that also perturbs, say, ff_mult at one
     capacity would produce a plausible-looking capacity trend that is measuring
     something else. asserted per capacity, key by key.

  2. THE SEED IS ACTUALLY THE SEED. tools/seeded_run.py's whole reason to exist is that
     loader.py pins none. two properties have to hold: the MTP head consumes no draws
     from the global RNG (so the SRVQ codec -- which GENERATES THE TARGETS -- inits
     identically in both arms at the same seed), and the data permutation moves with
     the seed (so the band is a band over data order too, not just init).

  3. THE STATISTIC MEANS WHAT IT SAYS. the step-equivalent speedup is defined by an
     inverse of a monotone envelope, and an off-by-one in the interpolation would shift
     every number in the report by a few percent without ever looking wrong. checked
     against a curve whose true speedup is known in closed form.
"""

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))

import analyze_mtp_sweep as A            # noqa: E402
import make_mtp_capacity_configs as M    # noqa: E402
import seeded_run as S                   # noqa: E402


# ------------------------------------------------------------------ 1. the grid


@pytest.mark.parametrize("dim", M.DIMS)
def test_arms_differ_only_by_the_mtp_block(dim):
    b = M.build(dim, "base")
    m = M.build(dim, "mtp")
    assert "mtp" not in b["model_config"]
    assert "mtp" in m["model_config"]
    b, m = copy.deepcopy(b), copy.deepcopy(m)
    for d in (b, m):
        d.pop("_note")
        d.pop("run_name")
        # prose keys inherited from the two study configs, which say which arm they are
        for k in [k for k in d if k.startswith("_")]:
            d.pop(k)
    m["model_config"].pop("mtp")
    assert b == m, f"d{dim} arms differ by more than the mtp block"


@pytest.mark.parametrize("dim", M.DIMS)
@pytest.mark.parametrize("arm", ["base", "mtp"])
def test_generated_config_passes_the_fork_schema(dim, arm):
    from model_schema import validate_fork_model_config
    cfg = M.build(dim, arm)
    validate_fork_model_config(cfg["model_config"], require_present=True)
    mc = cfg["model_config"]
    assert mc["dim_head"] * mc["headcount"] == mc["dim"]


def test_capacity_span_is_at_least_4x_and_only_dim_moves():
    """the sweep's one independent variable. everything the trunk shares with the codec
    -- above all the ENTIRE srvq block, which generates the targets -- must be byte
    identical across capacities, or 'bigger trunk' is confounded with 'easier stream'."""
    assert max(M.DIMS) / min(M.DIMS) >= 4
    ref = M.build(M.DIMS[0], "base")
    for dim in M.DIMS[1:]:
        c = M.build(dim, "base")
        assert c["model_config"]["srvq"] == ref["model_config"]["srvq"]
        moved = {k for k in c["model_config"]
                 if c["model_config"][k] != ref["model_config"].get(k)}
        assert moved == {"dim", "headcount"}, moved
        for k in ("batch_size", "device_batch_size", "sequence_length",
                  "num_iterations", "attack", "release", "z_loss_coefficient"):
            assert c[k] == ref[k]


def test_lr_release_leaves_the_analysis_window_at_flat_lr():
    """loader.get_ASR_env decays the lr over the LAST `release` steps of the run. the
    default analysis window must sit entirely inside the flat region, or an 800-step
    run and the 2000-step run that produced the finding are not comparable curves."""
    cfg = M.build(768, "base")
    flat_until = cfg["num_iterations"] - cfg["release"]
    assert flat_until >= 800, (cfg["num_iterations"], cfg["release"])
    assert cfg["attack"] < 200


def test_generator_writes_the_grid(tmp_path):
    rc = subprocess.call([sys.executable,
                          os.path.join(REPO, "tools", "make_mtp_capacity_configs.py"),
                          "--out-dir", str(tmp_path)])
    assert rc == 0
    for dim in M.DIMS:
        for arm in ("base", "mtp"):
            p = tmp_path / f"mtp-cap-d{dim}-{arm}.json"
            assert p.exists()
            with open(p) as f:
                assert json.load(f)["run_name"] == f"mtp-cap-d{dim}-{arm}"


# ------------------------------------------------------------------ 2. the seed


def test_mtp_head_construction_consumes_no_global_rng():
    """WITHOUT this patch the mtp arm's head advances the global generator between the
    trunk and the SRVQ codec, so at the same seed the two arms' codecs -- and therefore
    the decoder TARGETS -- start from different weights, and 'seed-matched' is false."""
    from tests.conftest import tiny_mtp_config
    from mtp_head import MTPBlockHead

    S._patch_mtp_head_rng_neutral()

    torch.manual_seed(7)
    before = torch.randn(4)
    torch.manual_seed(7)
    MTPBlockHead(tiny_mtp_config())
    after = torch.randn(4)
    assert torch.equal(before, after), \
        "MTPBlockHead.__init__ still advances the global RNG"


def test_mtp_head_init_is_itself_deterministic_under_the_patch():
    from tests.conftest import tiny_mtp_config
    from mtp_head import MTPBlockHead

    S._patch_mtp_head_rng_neutral()
    torch.manual_seed(11)
    a = [p.detach().clone() for p in MTPBlockHead(tiny_mtp_config()).parameters()]
    torch.manual_seed(11)
    b = [p.detach().clone() for p in MTPBlockHead(tiny_mtp_config()).parameters()]
    assert len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def test_loader_permutation_moves_with_the_seed():
    """paired_loader hardcodes default_rng(1234 + rank); without the patch every run of
    every config walks the shard in the SAME order, and a 'seed band' would hold the
    single largest stochastic input to a short run constant."""
    import paired_loader

    class Fake:
        """a stand-in with exactly the three attributes reseed_loader touches, so the
        test does not need the 200k-pair npz on disk."""
        split = "train"
        process_rank = 0
        N = 512

        def reset(self):
            self.perm = self.rng.permutation(self.N)
            self.pos = 0

    def perm(seed):
        return S.reseed_loader(Fake(), seed).perm

    p0, p0b, p1 = perm(0), perm(0), perm(1)
    assert np.array_equal(p0, p0b), "same seed must give the same data order"
    assert not np.array_equal(p0, p1), "different seeds must give different data order"

    # and seed 0 must not silently reproduce the hardcoded default, or seed 0 would be
    # a privileged member of the band.
    default = np.random.default_rng(1234).permutation(512)
    assert not np.array_equal(p0, default)

    # no (seed, rank, split) collisions in the family
    keys = {S.derive_order_seed(s, r, v)
            for s in range(8) for r in range(4) for v in (False, True)}
    assert len(keys) == 8 * 4 * 2

    # the real loader class carries the same reset()/split/process_rank contract the
    # patch relies on -- if that ever changes, this test is the thing that notices.
    for attr in ("reset", "split", "process_rank", "rng"):
        assert attr in paired_loader.PairedT5DataLoader.__init__.__code__.co_names \
            or hasattr(paired_loader.PairedT5DataLoader, attr), attr


# ------------------------------------------------------------------ 3. the statistic


def _exp_curve(steps, tau, floor=0.2, scale=4.0):
    return floor + scale * np.exp(-steps / tau)


def test_speedup_recovers_a_known_horizontal_shift():
    """if the mtp curve is exactly the base curve run at k times the step rate --
    L_mtp(t) = L_base(k*t) -- then base needs k*t steps to reach L_mtp(t), and the
    step-equivalent speedup is k at every t. recovered to within the smoother's
    edge effects."""
    steps = np.arange(1, 901, dtype=float)
    k = 1.35
    base = dict(step=steps, y=_exp_curve(steps, 300.0))
    mtp = dict(step=steps, y=_exp_curve(steps * k, 300.0))
    st = A.pair_stats(base, mtp, (200, 600), smooth_w=21)
    assert st["censored_frac"] == 0
    assert abs(st["speedup"] - k) < 0.02, st
    assert st["mean_gap"] > 0


def test_speedup_is_one_for_identical_curves():
    steps = np.arange(1, 901, dtype=float)
    y = _exp_curve(steps, 300.0)
    st = A.pair_stats(dict(step=steps, y=y), dict(step=steps, y=y.copy()),
                      (200, 600), smooth_w=21)
    assert abs(st["speedup"] - 1.0) < 1e-6
    assert abs(st["mean_gap"]) < 1e-9


def test_speedup_is_below_one_when_the_treatment_is_slower():
    steps = np.arange(1, 901, dtype=float)
    base = dict(step=steps, y=_exp_curve(steps, 300.0))
    mtp = dict(step=steps, y=_exp_curve(steps * 0.8, 300.0))
    st = A.pair_stats(base, mtp, (200, 600), smooth_w=21)
    assert st["speedup"] < 1.0
    assert st["mean_gap"] < 0


def test_envelope_is_monotone_and_censoring_is_flagged():
    steps = np.arange(1, 401, dtype=float)
    rng = np.random.default_rng(0)
    y = _exp_curve(steps, 200.0) + rng.normal(0, 0.3, steps.size)
    _, env = A.envelope(steps, y, 21)
    assert np.all(np.diff(env) <= 1e-12)
    tau, censored = A.invert_envelope(steps, env, env[-1] - 1.0)
    assert censored and tau == steps[-1]


def test_parse_logfile_reads_a_loader_style_line(tmp_path):
    p = tmp_path / "run.txt"
    p.write_text(
        "=" * 20 + "\nsome source code that mentions step:0/0 nothing\n" + "=" * 20 + "\n"
        "step:200/900 main_loss:4.6326 total_loss:6.2057 z_weighted:0.0166 "
        "srvq/batch_perplexity:14.2679 train_time:34544ms step_avg:181.81ms\n"
        "step:201/900 main_loss:4.5000 total_loss:6.0000 z_weighted:0.0100 "
        "srvq/batch_perplexity:14.0000 train_time:34700ms step_avg:181.90ms\n")
    d = A.parse_logfile(str(p))
    assert list(d["step"]) == [200, 201]
    assert d["main_loss"][0] == pytest.approx(4.6326)
    assert d["srvq/batch_perplexity"][1] == pytest.approx(14.0)
    assert d["step_avg"][0] == pytest.approx(181.81)


def test_marginal_entropy_is_the_mean_log_of_the_slot_perplexities(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    bp = np.full((3, 10, 32), np.e, dtype=np.float32)
    bp[1] = np.e ** 2
    np.savez(d / "srvq_telemetry.npz", step=np.array([0, 10, 20]),
             srvq_batch_perplexity_slot=bp)
    steps, h = A.marginal_entropy(str(d))
    assert list(steps) == [0, 10, 20]
    assert h == pytest.approx([1.0, 2.0, 1.0], abs=1e-5)
