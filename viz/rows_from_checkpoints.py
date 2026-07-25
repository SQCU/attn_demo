"""Recover the ROW FAMILY for a run that predates the row instrument, from its
own checkpoints.

WHY THIS EXISTS.  `row_acc` / `row_hist` were added to the emitter after the
tinystories-img-srvq pair had already been trained, so no run on disk carries
them -- and the treemap view's payload IS the row-norm distribution.  Rather than
validate that view on synthetic data only (synthetic data has never once failed
to flatter a view in this project), this script reconstructs the row family for
the `drift` stat from the artifact the run *does* have: two parameter
checkpoints.

    drift = theta(step_last) - theta(step_first)

which is exactly the quantity the instrument accumulates, measured over the whole
run instead of per recorded step.  It is one record, at the last step.

IT IS NOT A SECOND IMPLEMENTATION.  The reduction is `mtp_instrumentation._row_reduce`
itself, imported from the training module -- the same function
`evidence/aurora-neuron-death/verify_row_instrument.py` calls.  Nothing here
recomputes a histogram bin edge or an rms.

OUTPUT.  A derived run directory in the ORDINARY on-disk schema -- the original
`grad_groups.jsonl` header with a `row_*` block added to `header["arrays"]`, and
the original `_arrays.npz` with `row_acc`, `row_hist`, their `_step` companions,
and the `drift_sq` / `theta_sq` accumulator columns the checkpoints also settle.
`viz/loader.py` reads it through the same `load_run()` as any other run; there is
no bespoke reader for this file.

    python viz/rows_from_checkpoints.py <run_dir> <out_dir> [--instr PATH]

Requires torch, so it is never imported by the package: `viz/loader.py` only ever
sees the npz it writes.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np


def _load_instr(path):
    """Import mtp_instrumentation from an explicit path (the training box's copy)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mtp_instrumentation_for_rows", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "_row_reduce"), (
        f"{path} has no _row_reduce; this copy of mtp_instrumentation predates the "
        f"row family and cannot be used to reconstruct it")
    return mod


def _checkpoints(run_dir):
    paths = sorted(glob.glob(os.path.join(run_dir, "state_step*.pt")))
    assert len(paths) >= 2, f"{run_dir}: need two state_step*.pt checkpoints, found {paths}"
    def step_of(p):
        m = re.search(r"state_step0*(\d+)\.pt$", p)
        return int(m.group(1))
    paths.sort(key=step_of)
    return (paths[0], step_of(paths[0])), (paths[-1], step_of(paths[-1]))


def build(run_dir, out_dir, instr_path, device="cpu"):
    import torch

    instr = _load_instr(instr_path)
    jsonl = os.path.join(run_dir, "grad_groups.jsonl")
    with open(jsonl) as fh:
        header = json.loads(fh.readline())
    arrays = header["arrays"]
    names = list(arrays["tensor_names"])
    z = dict(np.load(os.path.join(run_dir, "grad_groups_arrays.npz")))

    (p0, s0), (p1, s1) = _checkpoints(run_dir)
    m0 = torch.load(p0, map_location="cpu", weights_only=False)["model"]
    m1 = torch.load(p1, map_location="cpu", weights_only=False)["model"]
    missing = [n for n in names if n not in m0 or n not in m1]
    assert not missing, f"{len(missing)} instrumented tensors absent from the checkpoints: {missing[:4]}"

    S = len(instr.ROW_STATS)
    di = instr.ROW_STATS.index("drift")
    row_acc = np.zeros((1, len(names), S, instr.N_ROW_ACC), np.float32)
    row_hist = np.zeros((1, len(names), S, instr.ROW_HIST_BINS), np.float32)
    drift_sq = np.zeros(len(names), np.float64)
    theta_sq = np.zeros(len(names), np.float64)

    for i, n in enumerate(names):
        a = m0[n].to(device=device, dtype=torch.float32)
        b = m1[n].to(device=device, dtype=torch.float32)
        d = b - a
        acc, hist = instr._row_reduce(d)
        row_acc[0, i, di] = acc.detach().cpu().numpy()
        row_hist[0, i, di] = hist.detach().cpu().numpy()
        drift_sq[i] = float((d.double() ** 2).sum())
        theta_sq[i] = float((b.double() ** 2).sum())

    # the two accumulator columns the checkpoints settle, on the LAST record only;
    # every other record keeps the zero the run recorded, and the mask in the loader
    # is what says which is a measurement.
    acc_cols = list(arrays["tensor_acc_columns"])
    ta = np.asarray(z["tensor_acc"]).copy()
    steps = np.asarray(z["step"])
    last = int(np.argmax(steps))
    ta[last, :, acc_cols.index("drift_sq")] = drift_sq
    ta[last, :, acc_cols.index("theta_sq")] = theta_sq
    z["tensor_acc"] = ta
    z["row_acc"] = row_acc
    z["row_hist"] = row_hist
    z["row_acc_step"] = np.array([s1], np.int64)
    z["row_hist_step"] = np.array([s1], np.int64)
    z["tensor_acc_step"] = steps.astype(np.int64)

    arrays.update({
        "row_stats": list(instr.ROW_STATS),
        "row_acc_columns": list(instr.ROW_ACC_COLUMNS),
        "row_acc_shape": ["n_records", len(names), S, instr.N_ROW_ACC],
        "row_hist_shape": ["n_records", len(names), S, instr.ROW_HIST_BINS],
        "row_hist_bins": instr.ROW_HIST_BINS,
        "row_hist_log2_lo": instr.ROW_HIST_LO,
        "row_hist_log2_hi": instr.ROW_HIST_HI,
        "row_hist_relative_to": "rms_row_norm",
        "row_starved_fraction": instr.ROW_STARVED_FRACTION,
    })
    header["derived_from_checkpoints"] = {
        "what": "row_acc/row_hist for the 'drift' stat, and the drift_sq/theta_sq "
                "accumulator columns, reconstructed as theta(last) - theta(first)",
        "reduction": "mtp_instrumentation._row_reduce",
        "checkpoints": [os.path.basename(p0), os.path.basename(p1)],
        "steps": [s0, s1],
        "stats_present": ["drift"],
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "grad_groups.jsonl"), "w") as fh:
        fh.write(json.dumps(header, sort_keys=True) + "\n")
    np.savez(os.path.join(out_dir, "grad_groups_arrays.npz"), **z)
    return out_dir


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    p.add_argument("out_dir")
    p.add_argument("--instr", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "mtp_instrumentation.py"))
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    print(build(a.run_dir, a.out_dir, a.instr, device=a.device))
    return 0


if __name__ == "__main__":
    sys.exit(main())
