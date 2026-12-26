"""4x Apple M5 Ultra Cluster Sync, Native CCA3 Build & Multi-GPU Speedrun Launcher.

Workflow:
  1. Verifies the local git worktree is completely clean (`git status --porcelain` empty)
     honoring AGENTS.md ("COMMIT EVERYTHING" before remote execution).
  2. Rsyncs the committed repository + `data/multimodal_speedrun/<vocab>` shards in parallel
     to all 4 Apple M5 Ultra Mac Studios (`~/attn_demo_speedrun/`), and compiles the native
     C++20 `_enclosure` extension on each node via `/usr/bin/clang++`.
  3. Launches the configured JACCL RDMA ring or TCP ring and streams rank 0.
  4. Mirrors rank 0 artifacts throughout execution and collects a final copy on exit.
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
from typing import Any, NamedTuple


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "cca_nanogpt_speedrun_m5ultra.json"


class ClusterNode(NamedTuple):
    rank: int
    host: str
    ip: str


def _run_checked(cmd: list[str], cwd: Path | None = None, capture: bool = False) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=capture,
    )
    if res.returncode != 0:
        detail = ""
        if capture:
            detail = f"\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}{detail}")
    return res


def verify_clean_git_worktree(repo_root: Path) -> str:
    """Strictly verify git worktree has no uncommitted changes before remote execution."""
    status = _run_checked(["git", "status", "--porcelain"], cwd=repo_root, capture=True).stdout.strip()
    if status:
        raise RuntimeError(
            "Refusing to launch on remote M5 Ultra cluster with dirty git worktree "
            "(AGENTS.md: COMMIT EVERYTHING before executing repository source).\n"
            f"Dirty entries:\n{status}"
        )
    rev = _run_checked(["git", "rev-parse", "HEAD"], cwd=repo_root, capture=True).stdout.strip()
    return rev


def build_ring_hostfile(
    nodes: list[ClusterNode],
    base_port: int,
    connections_per_ip: int = 1,
) -> list[list[str]]:
    """Construct exact MLX ring hostfile: [[ip:port, ...], ...] ordered by rank."""
    ordered = sorted(nodes, key=lambda n: n.rank)
    port = int(base_port)
    ring_hosts: list[list[str]] = []
    for node in ordered:
        addrs: list[str] = []
        for _ in range(max(1, int(connections_per_ip))):
            addrs.append(f"{node.ip}:{port}")
            port += 1
        ring_hosts.append(addrs)
    return ring_hosts


def _ssh_base(host: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
        host,
    ]


def _sync_and_build_node(
    node: ClusterNode,
    remote_dir: str,
    remote_python: str,
    local_shard_dir: Path,
    vocab_name: str,
    hostfile_path: str,
    ring_hostfile_json: str,
    skip_shards: bool,
    backend: str,
    snapshot: Path,
) -> str:
    """Sync committed repo + shards, write MLX hostfile, and build native `_enclosure` on one M5 Ultra."""
    rdir = shlex.quote(remote_dir)
    rpy = shlex.quote(remote_python)

    # 1. Ensure remote directories exist and write exact MLX ring hostfile.
    prep_cmd = (
        f"mkdir -p {rdir}/data/multimodal_speedrun/{shlex.quote(vocab_name)} "
        f"{rdir}/data/multimodal_speedrun/vocabs "
        f"{rdir}/.native_lib && "
        f"cat > {shlex.quote(hostfile_path)} <<'EOF_MLX_HOSTS'\n"
        f"{ring_hostfile_json}\n"
        f"EOF_MLX_HOSTS"
    )
    _run_checked(_ssh_base(node.host) + [prep_cmd], capture=True)

    # 2. Rsync committed repository source (`src/`, `tools/`, `configs/`, `AGENTS.md`).
    rsync_repo = [
        "rsync",
        "-az",
        "--delete",
        "--exclude=__pycache__/",
        "--exclude=*.pyc",
        "--exclude=*.so",
        "--exclude=.DS_Store",
        str(snapshot / "src"),
        str(snapshot / "tools"),
        str(snapshot / "configs"),
        str(snapshot / "AGENTS.md"),
        f"{node.host}:{remote_dir}/",
    ]
    _run_checked(rsync_repo, capture=True)

    # 3. Rsync shared multimodal speedrun binary shards (+ vocabs/ directory for CCV1 dictionaries).
    if not skip_shards:
        if not local_shard_dir.exists():
            raise FileNotFoundError(f"Local shard directory missing: {local_shard_dir}")
        rsync_shards = [
            "rsync",
            "-az",
            "--delete",
            f"{local_shard_dir}/",
            f"{node.host}:{remote_dir}/data/multimodal_speedrun/{vocab_name}/",
        ]
        _run_checked(rsync_shards, capture=True)
        local_vocabs_dir = local_shard_dir.parent / "vocabs"
        if local_vocabs_dir.is_dir():
            rsync_vocabs = [
                "rsync",
                "-az",
                "--delete",
                f"{local_vocabs_dir}/",
                f"{node.host}:{remote_dir}/data/multimodal_speedrun/vocabs/",
            ]
            _run_checked(rsync_vocabs, capture=True)

    # 4. Compile native C++20 `_enclosure` extension on the remote M5 Ultra with /usr/bin/clang++.
    build_script = (
        f"set -euo pipefail; "
        f"cd {rdir}; "
        f"PY={rpy}; "
        f"INC=$($PY -c 'import sysconfig; print(sysconfig.get_path(\"include\"))'); "
        f"PB=$($PY -c 'import importlib.util as u, pathlib; "
        f"spec = u.find_spec(\"pybind11\") or u.find_spec(\"torch\"); "
        f"print(pathlib.Path(spec.origin).parent / \"include\")'); "
        f"SUF=$($PY -c 'import sysconfig; print(sysconfig.get_config_var(\"EXT_SUFFIX\"))'); "
        f"/usr/bin/clang++ -std=c++20 -O3 -fPIC -fvisibility=hidden -bundle -undefined dynamic_lookup "
        f"-I\"$PB\" -I\"$INC\" src/data/enclosure_module.cc -o .native_lib/_enclosure$SUF; "
        f"PYTHONPATH={rdir}/.native_lib:{rdir} $PY -c "
        f'\'import _enclosure, mlx.core as mx; print(mx.default_device()); '
        f'raise SystemExit(0 if mx.default_device() == mx.gpu and mx.distributed.is_available("{backend}") else 1)\''
    )
    verify = _run_checked(_ssh_base(node.host) + [build_script], capture=True)
    return f"rank {node.rank} ({node.host}): synced + built _enclosure ({verify.stdout.strip()})"


def _stream_pipe(pipe: Any, prefix: str, live: bool, sink: list[str]) -> None:
    try:
        for line in iter(pipe.readline, ""):
            sink.append(line)
            if live:
                sys.stdout.write(f"{prefix}{line}")
                sys.stdout.flush()
    finally:
        pipe.close()


def launch_all_ranks(
    nodes: list[ClusterNode],
    remote_dir: str,
    remote_python: str,
    hostfile_path: str,
    config_rel: str,
    run_name: str,
    extra_train_args: list[str],
    verbose_all_ranks: bool = False,
) -> None:
    """Launch all 4 ranks in parallel over SSH, streaming rank 0 live, exiting non-zero on any failure."""
    ordered = sorted(nodes, key=lambda n: n.rank)
    procs: dict[int, subprocess.Popen[str]] = {}
    logs: dict[int, list[str]] = {n.rank: [] for n in ordered}
    threads: list[threading.Thread] = []

    def _terminate_all() -> None:
        for proc in procs.values():
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        for proc in procs.values():
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"\n[launcher] Caught signal {signum}; terminating all ranks...\n")
        _terminate_all()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        rdir = shlex.quote(remote_dir)
        rpy = shlex.quote(remote_python)
        train_args_str = " ".join(shlex.quote(a) for a in extra_train_args)
        for node in ordered:
            remote_out = f"{remote_dir}/reports/speedrun_m5ultra/{run_name}"
            remote_cmd = (
                f"cd {rdir} && "
                f"PYTHONPATH={rdir}/.native_lib:{rdir} "
                f"MLX_RANK={node.rank} "
                f"MLX_HOSTFILE={shlex.quote(hostfile_path)} "
                f"{rpy} -u tools/train_cca_nanogpt_speedrun.py "
                f"--config {shlex.quote(config_rel)} "
                f"--run-name {shlex.quote(run_name)} "
                f"--output-dir {shlex.quote(remote_out)} "
                f"{train_args_str}"
            )
            proc = subprocess.Popen(
                _ssh_base(node.host) + [remote_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            procs[node.rank] = proc
            live = (node.rank == 0) or verbose_all_ranks
            prefix = "" if (node.rank == 0 and not verbose_all_ranks) else f"[rank {node.rank} {node.host}] "
            t = threading.Thread(
                target=_stream_pipe,
                args=(proc.stdout, prefix, live, logs[node.rank]),
                daemon=True,
            )
            t.start()
            threads.append(t)

        # Any worker can fail while rank zero is blocked inside a collective.
        with ThreadPoolExecutor(max_workers=len(procs)) as pool:
            for done in as_completed([pool.submit(p.wait) for p in procs.values()]):
                if done.result():
                    _terminate_all()
                    break

        for t in threads:
            t.join(timeout=5.0)

        # Re-check all exit codes after shutdown.
        failed = [
            (node.rank, node.host, procs[node.rank].returncode or 0)
            for node in ordered
            if (procs[node.rank].returncode or 0) != 0
        ]
        if failed:
            for r, h, rc in failed:
                tail = "".join(logs[r][-60:])
                sys.stderr.write(f"\n=== [rank {r} ({h}) FAILED rc={rc}] ===\n{tail}\n")
            raise RuntimeError(f"Distributed speedrun failed on ranks: {failed}")
    finally:
        _terminate_all()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def launch_jaccl_ring(
    jaccl_hostfile: Path,
    remote_dir: str,
    remote_python: str,
    config_rel: str,
    run_name: str,
    extra_train_args: list[str],
) -> None:
    """Launch all 4 ranks over native Thunderbolt 5 JACCL RDMA via mlx.launch."""
    mlx_launch = Path.home() / ".venv-mesh-uv" / "bin" / "mlx.launch"
    if not mlx_launch.is_file():
        raise FileNotFoundError(f"mlx.launch not found at {mlx_launch}")
    rdir = remote_dir
    rpy = remote_python
    remote_out = f"{rdir}/reports/speedrun_m5ultra/{run_name}"
    cmd = [
        str(mlx_launch),
        "--backend",
        "jaccl-ring",
        "--hostfile",
        str(jaccl_hostfile.resolve()),
        "--cwd",
        rdir,
        "--env",
        f"PYTHONPATH={rdir}/.native_lib:{rdir}",
        "--env",
        "PYTHONUNBUFFERED=1",
        "--python",
        rpy,
        "--",
        "tools/train_cca_nanogpt_speedrun.py",
        "--config",
        config_rel,
        "--run-name",
        run_name,
        "--output-dir",
        remote_out,
        *extra_train_args,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    rank_error = False
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
        if "Node with rank" in line and ("exited with code" in line or "was killed" in line):
            rank_error = True
        tail.append(line)
        if len(tail) > 80:
            tail.pop(0)
    rc = proc.wait()
    if rc != 0 or rank_error:
        raise RuntimeError(f"Thunderbolt 5 JACCL RDMA launch failed (rc={rc}, rank_error={rank_error}):\n{''.join(tail[-30:])}")


def collect_rank0_outputs(
    rank0: ClusterNode,
    remote_dir: str,
    run_name: str,
    local_out_dir: Path,
    *,
    finished: bool = False,
) -> None:
    """Rsync rank-0 metrics.jsonl, rollouts_*.json, summary.json, artifacts/, and checkpoints/ locally."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    remote_src = f"{rank0.host}:{remote_dir}/reports/speedrun_m5ultra/{run_name}/"
    cmd = ["rsync", "-az", "--timeout=60", "--exclude=*.partial.*"]
    if finished:
        # Remove only successfully transferred remote files after all ranks exit.
        cmd.extend(["--checksum", "--remove-source-files"])
    _run_checked([*cmd, remote_src, f"{local_out_dir}/"], capture=True)


@contextmanager
def mirror_run(rank0, remote_dir, run_name, local_out_dir):
    stop = threading.Event()

    def mirror():
        while not stop.wait(30):
            try:
                collect_rank0_outputs(rank0, remote_dir, run_name, local_out_dir)
            except RuntimeError as exc:
                print(f"[launcher] Retrying live artifact sync after {exc}", file=sys.stderr)

    worker = threading.Thread(target=mirror, daemon=True)
    worker.start()
    complete = False
    try:
        yield
        complete = True
    finally:
        stop.set()
        worker.join()
        try:
            collect_rank0_outputs(rank0, remote_dir, run_name, local_out_dir, finished=complete)
        except RuntimeError as exc:
            if complete:
                raise
            print(f"[launcher] Partial collection failed: {exc}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description="4x M5 Ultra multi-GPU CCA3 speedrun cluster launcher")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--vocab-name", type=str, default=None)
    ap.add_argument("--engram-mode", type=str, default=None, choices=("none", "serial", "dual", "dual_mixed"))
    ap.add_argument("--pretrain-steps", type=int, default=None)
    ap.add_argument("--sft-steps", type=int, default=None)
    ap.add_argument("--rlaif-steps", type=int, default=None)
    ap.add_argument("--skip-shards", action="store_true", help="Skip rsyncing data shards if already present")
    ap.add_argument("--sync-only", action="store_true", help="Only sync repo/shards and build _enclosure")
    ap.add_argument("--collect-only", action="store_true", help="Only rsync rank-0 outputs locally")
    ap.add_argument("--verbose-ranks", action="store_true", help="Stream stdout from all 4 ranks")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    run_name = args.run_name or str(cfg.get("run_name", "cca_nanogpt_speedrun"))
    vocab_name = args.vocab_name or str(cfg["data"]["vocab_name"])
    for name in (run_name, vocab_name):
        if not name or name in (".", "..") or any(not (c.isalnum() or c in "._-") for c in name):
            raise ValueError(f"Expected one safe path component, got {name!r}")
    shard_root = Path(cfg["data"]["shard_root"])
    local_shard_dir = (shard_root if shard_root.is_absolute() else REPO_ROOT / shard_root) / vocab_name

    cluster_cfg = cfg["cluster"]
    nodes = [
        ClusterNode(rank=int(n["rank"]), host=str(n["host"]), ip=str(n["ip"]))
        for n in cluster_cfg["nodes"]
    ]
    if len(nodes) < 2:
        raise RuntimeError(f"Multi-GPU cluster requires >= 2 nodes, got {len(nodes)}")

    remote_dir = str(Path(cluster_cfg["remote_dir"]).expanduser())
    remote_python = str(Path(cluster_cfg["python"]).expanduser())
    hostfile_path = str(cluster_cfg.get("hostfile_path", "/tmp/mlx_m5ultra_hosts.json"))
    ring_base_port = int(cluster_cfg.get("ring_base_port", 32323))
    conns_per_ip = int(cluster_cfg.get("connections_per_ip", 1))
    local_out_dir = REPO_ROOT / "reports" / "speedrun_m5ultra" / run_name
    rank0 = sorted(nodes, key=lambda n: n.rank)[0]

    if args.collect_only:
        print(f"[launcher] Collecting outputs from rank 0 ({rank0.host}) -> {local_out_dir}", flush=True)
        collect_rank0_outputs(rank0, remote_dir, run_name, local_out_dir)
        return

    # Step 1: Strictly verify clean committed git worktree.
    commit_sha = verify_clean_git_worktree(REPO_ROOT)
    print(f"[launcher] Verified clean git worktree at commit {commit_sha[:12]}", flush=True)

    backend = cluster_cfg["distributed_backend"]
    config_rel = str(args.config.resolve().relative_to(REPO_ROOT))
    if not config_rel.startswith("configs/"):
        raise ValueError("The selected config must be in the synchronized configs directory")
    ordered = sorted(nodes, key=lambda n: n.rank)
    if [n.rank for n in ordered] != list(range(cluster_cfg["expected_world_size"])):
        raise ValueError("Cluster ranks and expected world size disagree")
    if backend == "jaccl":
        jaccl_hf = REPO_ROOT / cluster_cfg["jaccl_hostfile"]
        ring = json.loads(jaccl_hf.read_text(encoding="utf-8"))
        if ring["backend"] != "jaccl-ring" or [
            (h["ssh"], h["ips"][0]) for h in ring["hosts"]
        ] != [(n.host, n.ip) for n in ordered]:
            raise ValueError("JACCL host order differs from the deployment and collection ranks")
    elif backend != "ring":
        raise ValueError(f"Unsupported cluster launcher backend {backend!r}")

    ring_hosts = build_ring_hostfile(nodes, base_port=ring_base_port, connections_per_ip=conns_per_ip)
    ring_json = json.dumps(ring_hosts, indent=2)

    # Step 2: Parallel sync + native C++20 `_enclosure` build across all 4 M5 Ultras.
    print(f"[launcher] Syncing repo + shards ({vocab_name}) and building _enclosure on {len(nodes)} M5 Ultras...", flush=True)
    # Export exactly the checked revision once, excluding ignored files and
    # concurrent worktree changes from every rank's source tree.
    with tempfile.TemporaryDirectory() as staging, ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        snapshot = Path(staging)
        archive = snapshot / "source.tar"
        _run_checked(["git", "archive", "--output", str(archive), commit_sha,
                      "src", "tools", "configs", "AGENTS.md"], cwd=REPO_ROOT)
        _run_checked(["tar", "-xf", str(archive), "-C", staging])

        futs = [
            pool.submit(
                _sync_and_build_node,
                node,
                remote_dir,
                remote_python,
                local_shard_dir,
                vocab_name,
                hostfile_path,
                ring_json,
                args.skip_shards,
                backend,
                snapshot,
            )
            for node in nodes
        ]
        for fut in as_completed(futs):
            print(f"  {fut.result()}", flush=True)

    if args.sync_only:
        print("[launcher] --sync-only complete.", flush=True)
        return

    # Step 3: Launch all 4 ranks in parallel.
    extra_train_args = ["--revision", commit_sha, "--shard-root", "data/multimodal_speedrun"]
    manifest = local_shard_dir / "meta.json"
    if manifest.is_file():
        extra_train_args.extend(["--metadata-sha256", hashlib.sha256(manifest.read_bytes()).hexdigest()])
    if args.vocab_name:
        extra_train_args.extend(["--vocab-name", args.vocab_name])
    if args.engram_mode:
        extra_train_args.extend(["--engram-mode", args.engram_mode])
    if args.pretrain_steps is not None:
        extra_train_args.extend(["--pretrain-steps", str(args.pretrain_steps)])
    if args.sft_steps is not None:
        extra_train_args.extend(["--sft-steps", str(args.sft_steps)])
    if args.rlaif_steps is not None:
        extra_train_args.extend(["--rlaif-steps", str(args.rlaif_steps)])

    with mirror_run(rank0, remote_dir, run_name, local_out_dir):
        if backend == "jaccl":
            print(
                f"[launcher] Launching {len(nodes)}x M5 Ultra speedrun '{run_name}' "
                f"(backend=jaccl-ring Thunderbolt 5 RDMA, hostfile={jaccl_hf})",
                flush=True,
            )
            launch_jaccl_ring(
                jaccl_hostfile=jaccl_hf,
                remote_dir=remote_dir,
                remote_python=remote_python,
                config_rel=config_rel,
                run_name=run_name,
                extra_train_args=extra_train_args,
            )
        else:
            print(
                f"[launcher] Launching {len(nodes)}x M5 Ultra speedrun '{run_name}' "
                f"(hostfile={hostfile_path}, ring={ring_hosts})",
                flush=True,
            )
            launch_all_ranks(
                nodes=nodes,
                remote_dir=remote_dir,
                remote_python=remote_python,
                hostfile_path=hostfile_path,
                config_rel=config_rel,
                run_name=run_name,
                extra_train_args=extra_train_args,
                verbose_all_ranks=args.verbose_ranks,
            )

    print(f"[launcher] Done. Local artifacts in {local_out_dir}", flush=True)


if __name__ == "__main__":
    main()
