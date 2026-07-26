#!/usr/bin/env python
"""run_mtp_sweep.py -- sequential driver for the MTP early-acceleration sweep.

Runs (config x seed) jobs one at a time on one GPU, each as a fresh subprocess via
tools/seeded_run.py, and records where every run landed.

WHY A DRIVER AND NOT A FOR-LOOP IN BASH
  * the box is SHARED. another user's job intermittently takes ~93 GiB of the 143 GiB
    H200. --min-free-mib makes each launch wait for headroom instead of OOMing an hour
    into a sweep, and --max-wait-s stops it waiting forever.
  * loader.py names its own logfile logs/<run_name>-<uuid4>.txt. the uuid is not
    knowable in advance, so the mapping from job to log has to be captured by
    differencing the logs/ directory around the run. done by hand it is a transcription
    error waiting to happen; done here it lands in a manifest json.
  * every run writes a final checkpoint (save_every 0 = last step only), which is
    ~2.7 GB at dim 768 and ~10 GB at dim 1536. 30-odd runs of that is a disk problem
    for numbers nobody will ever load. --keep-checkpoints defaults off.

Each run is `nohup setsid`-able as a whole (run THIS script detached); the individual
jobs are plain subprocesses of it, so a dropped ssh kills nothing.

usage (on the gpu box, detached):
    nohup setsid /path/to/.venv/bin/python -u tools/run_mtp_sweep.py \
        --stage 1 --out /tmp/mtp_sweep_stage1 > /tmp/mtp_sweep_stage1.log 2>&1 &
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CFG_DIR = os.path.join(REPO, "configs", "mtp-capacity")

STAGES = {
    # stage 1: the seed band at the capacity the finding was measured at.
    1: [("d768", s) for s in range(6)],
    # stage 2: the capacity arms. d768 is stage 1's data, reused -- rerunning it would
    # be a different seed band for the same cell. ordered cheap-first so a sweep that
    # has to be cut short still has complete capacities rather than a ragged grid.
    2: ([("d192", s) for s in range(4)]
        + [("d384", s) for s in range(4)]
        + [("d1536", s) for s in range(4)]),
    # stage 3: THE HARNESS CONTROL. same d768 configs, but run through loader.py
    # DIRECTLY -- no tools/seeded_run.py, so unseeded init and paired_loader's own
    # hardcoded default_rng(1234) data order, i.e. bit-for-bit the harness that produced
    # the n=1 finding. it exists to answer the one objection stage 1 cannot answer from
    # inside itself: if the seeded band disagrees with the original pair, is that because
    # the original pair was a lucky draw, or because the seeding wrapper changed
    # something? if these draws land inside the seeded band, it was the draw.
    # --unpatched is required for this stage; the seeds are labels only.
    3: [("d768", s) for s in range(3)],
}


def free_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def wait_for_gpu(min_free, max_wait, poll=60):
    t0 = time.time()
    while True:
        f = free_mib()
        if f >= min_free:
            return f
        if time.time() - t0 > max_wait:
            raise RuntimeError(
                f"gpu had {f} MiB free < {min_free} MiB for {max_wait}s; giving up "
                f"rather than launching into an OOM")
        print(f"[sweep] waiting for gpu: {f} MiB free < {min_free} MiB", flush=True)
        time.sleep(poll)


def snapshot_logs(logs_dir):
    try:
        return set(os.listdir(logs_dir))
    except FileNotFoundError:
        return set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=sorted(STAGES), required=True)
    ap.add_argument("--out", required=True, help="manifest/stdout directory")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--min-free-mib", type=int, default=30000)
    ap.add_argument("--max-wait-s", type=int, default=7200)
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated 'cap:seed' filter")
    ap.add_argument("--unpatched", action="store_true",
                    help="invoke loader.py directly instead of tools/seeded_run.py: "
                         "unseeded init and the hardcoded data order. required for "
                         "stage 3, the harness control.")
    args = ap.parse_args()
    if (args.stage == 3) != args.unpatched:
        ap.error("stage 3 is the unpatched harness control and must be run with "
                 "--unpatched; no other stage may be")

    os.makedirs(args.out, exist_ok=True)
    logs_dir = os.path.join(REPO, "logs")
    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = []
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    done = {(r["cap"], r["arm"], r["seed"]) for r in manifest if r["ok"]}

    only = set()
    if args.only:
        for tok in args.only.split(","):
            c, s = tok.split(":")
            only.add((c, int(s)))

    # arms interleaved within a (cap, seed) so a sweep killed halfway still has PAIRS,
    # which is the unit every statistic here is computed on.
    jobs = []
    for cap, seed in STAGES[args.stage]:
        if only and (cap, seed) not in only:
            continue
        for arm in ("base", "mtp"):
            if (cap, arm, seed) in done:
                continue
            jobs.append((cap, arm, seed))

    print(f"[sweep] stage {args.stage}: {len(jobs)} jobs", flush=True)

    for i, (cap, arm, seed) in enumerate(jobs, 1):
        cfg = os.path.join(CFG_DIR, f"mtp-cap-{cap}-{arm}.json")
        assert os.path.exists(cfg), cfg
        tag = f"{cap}-{arm}-s{seed}"
        stdout_path = os.path.join(args.out, f"{tag}.out")

        free = wait_for_gpu(args.min_free_mib, args.max_wait_s)
        before = snapshot_logs(logs_dir)
        print(f"[sweep] {i}/{len(jobs)} {tag} (gpu {free} MiB free)", flush=True)

        if args.unpatched:
            # the control: loader.py as it ships, no seeding, no run_name suffix.
            cmd = [args.python, "-u", os.path.join(REPO, "loader.py"),
                   "--config_file", cfg]
            prefix = f"mtp-cap-{cap}-{arm}-"
        else:
            cmd = [args.python, "-u", os.path.join(HERE, "seeded_run.py"),
                   "--config_file", cfg, "--seed", str(seed),
                   "--run_suffix", f"s{seed}"]
            prefix = f"mtp-cap-{cap}-{arm}-s{seed}-"

        t0 = time.time()
        with open(stdout_path, "w") as fh:
            rc = subprocess.call(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        elapsed = time.time() - t0

        new = sorted(snapshot_logs(logs_dir) - before)
        run_dir = next((n for n in new if n.startswith(prefix)
                        and not n.endswith(".txt")), None)
        # DERIVED, not matched. loader.py builds both names from one run_id --
        # logs/<run_id>/ and logs/<run_id>.txt -- so the directory determines the file.
        # the previous version took "the new .txt in logs/" instead, which on a SHARED
        # box silently attributed another user's concurrently-finishing run to this job:
        # a manifest that points a d768-base row at someone else's mtp log is worse than
        # a crash, because every number downstream still computes.
        logfile = (run_dir + ".txt") if run_dir else None
        if logfile and not os.path.exists(os.path.join(logs_dir, logfile)):
            logfile = None

        if run_dir and not args.keep_checkpoints:
            for f in os.listdir(os.path.join(logs_dir, run_dir)):
                if f.startswith("state_step") and f.endswith(".pt"):
                    os.remove(os.path.join(logs_dir, run_dir, f))

        manifest.append(dict(stage=args.stage, cap=cap, arm=arm, seed=seed,
                             config=os.path.relpath(cfg, REPO), rc=rc, ok=(rc == 0),
                             elapsed_s=round(elapsed, 1), run_dir=run_dir,
                             logfile=logfile, unpatched=bool(args.unpatched),
                             stdout=os.path.basename(stdout_path)))
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[sweep] {tag} rc={rc} {elapsed:.0f}s -> {logfile}", flush=True)
        if rc != 0:
            print(f"[sweep] FAILED, see {stdout_path}", flush=True)

    print(f"[sweep] done -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
