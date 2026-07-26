# the benchmark harness itself, run at tiny cpu shapes. this does NOT measure anything
# meaningful about the arms -- it proves the harness produces the numbers it claims to,
# which is more than the readme's arm table previously had behind it.
#
# there are TWO arms, base and mtp, because MTP-on vs MTP-off is the study.

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_bench_script_runs_and_emits_every_field(tmp_path):
    out = str(tmp_path / "bench.json")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "bench_mtp_arms.py"),
                        "--preset", "tiny", "--device", "cpu", "--iters", "2",
                        "--warmup", "1", "--json", out],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CPU RUN" in r.stdout, "the cpu-results-mean-nothing warning must be printed"
    res = json.load(open(out))
    arms = {a["arm"]: a for a in res["arms"]}
    assert set(arms) == {"base", "mtp"}, \
        "the arms are the STUDY's arms. there is no attn_impl axis any more."
    for a in arms.values():
        assert a["step_ms_median"] > 0
        assert a["step_ms_min"] <= a["step_ms_median"] <= a["step_ms_max"]
    # DTYPE PARITY: every arm ran under the same autocast setting, which is the confound
    # that made the deleted decomposed arm's 1.8x number uninterpretable.
    assert len({a["amp_dtype"] for a in arms.values()}) == 1
    assert "mask_build" not in res, \
        "the mask-build benchmark existed to adjudicate dense-vs-flex; both are gone"
