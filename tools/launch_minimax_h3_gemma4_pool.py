"""Render, launch, and observe an H3 Gemma 4 labeling pool.

Each deployment replica owns its explicit ordered GPU tuple.  A launch first
classifies the configured port as our healthy server, our warming process, an
unrelated listener, or absent.  Only the absent state starts a process; this
program never sends a signal to an existing process and never truncates its
log.  Every action emits one JSON receipt containing the exact server argv and
the continuous and native batch API addresses.
"""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import shlex
import subprocess
import time
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOYMENT = (
    ROOT / "configs/deployment/minimax_h3_gemma4_pool.json"
)


class ApiPaths(NamedTuple):
    continuous: str
    batch: str
    health: str
    models: str


class Runtime(NamedTuple):
    executable: str
    model_path: str
    served_model_name: str
    media_root: str
    service_root: str
    environment: tuple[tuple[str, str], ...]
    server_arguments: tuple[tuple[str, ...], ...]
    api_paths: ApiPaths
    health_timeout_seconds: float
    health_poll_seconds: float
    ssh_arguments: tuple[str, ...]


class Replica(NamedTuple):
    name: str
    host: str
    gpus: tuple[int, ...]
    port: int


class Deployment(NamedTuple):
    runtime: Runtime
    replicas: tuple[Replica, ...]


class CommandReceipt(NamedTuple):
    returncode: int
    stdout: str
    stderr: str


class ReplicaPaths(NamedTuple):
    pid: str
    log: str
    cache: str


class Observation(NamedTuple):
    state: str
    pid: int | None
    health: str
    models: tuple[str, ...]
    detail: str


def load_deployment(path: Path) -> Deployment:
    """Read the single deployment authority into immutable products."""

    document = json.loads(path.read_text())
    configured = document["runtime"]
    runtime = Runtime(
        executable=str(configured["executable"]),
        model_path=str(configured["model_path"]),
        served_model_name=str(configured["served_model_name"]),
        media_root=str(configured["media_root"]),
        service_root=str(configured["service_root"]),
        environment=tuple(
            (str(name), str(value))
            for name, value in configured["environment"]
        ),
        server_arguments=tuple(
            tuple(str(value) for value in argument)
            for argument in configured["server_arguments"]
        ),
        api_paths=ApiPaths(
            continuous=str(configured["api_paths"]["continuous"]),
            batch=str(configured["api_paths"]["batch"]),
            health=str(configured["api_paths"]["health"]),
            models=str(configured["api_paths"]["models"]),
        ),
        health_timeout_seconds=float(
            configured["health_timeout_seconds"]
        ),
        health_poll_seconds=float(configured["health_poll_seconds"]),
        ssh_arguments=tuple(
            str(value) for value in configured["ssh_arguments"]
        ),
    )
    replicas = tuple(
        Replica(
            name=str(replica["name"]),
            host=str(replica["host"]),
            gpus=tuple(
                int(gpu)
                for gpu in replica.get("gpus", (replica.get("gpu"),))
            ),
            port=int(replica["port"]),
        )
        for replica in document["replicas"]
    )
    return Deployment(runtime=runtime, replicas=replicas)


def replica_paths(runtime: Runtime, replica: Replica) -> ReplicaPaths:
    stem = f"{runtime.service_root}/{replica.name}"
    return ReplicaPaths(
        pid=f"{stem}.pid",
        log=f"{stem}.log",
        cache=f"{runtime.service_root}/cache/{replica.name}",
    )


def flatten(arguments: tuple[tuple[str, ...], ...]) -> tuple[str, ...]:
    return tuple(value for argument in arguments for value in argument)


def server_command(runtime: Runtime, replica: Replica) -> tuple[str, ...]:
    """Return the complete vLLM argv; no shell text is command authority."""

    return (
        runtime.executable,
        "serve",
        runtime.model_path,
        "--served-model-name",
        runtime.served_model_name,
        "--port",
        str(replica.port),
        *flatten(runtime.server_arguments),
    )


def server_environment(
    runtime: Runtime,
    replica: Replica,
    paths: ReplicaPaths,
) -> tuple[tuple[str, str], ...]:
    return (
        ("CUDA_VISIBLE_DEVICES", ",".join(str(gpu) for gpu in replica.gpus)),
        ("VLLM_CACHE_ROOT", paths.cache),
        *runtime.environment,
    )


def ssh_command(
    runtime: Runtime,
    replica: Replica,
    remote_script: str,
) -> tuple[str, ...]:
    return (
        "ssh",
        *runtime.ssh_arguments,
        replica.host,
        remote_script,
    )


def capture_remote(
    runtime: Runtime,
    replica: Replica,
    remote_script: str,
) -> CommandReceipt:
    completed = subprocess.run(
        ssh_command(runtime, replica, remote_script),
        capture_output=True,
        text=True,
    )
    return CommandReceipt(
        returncode=completed.returncode,
        stdout=completed.stdout.strip(),
        stderr=completed.stderr.strip(),
    )


def endpoint(runtime: Runtime, replica: Replica, api: str) -> str:
    return f"http://{replica.host}:{replica.port}{getattr(runtime.api_paths, api)}"


def loopback_endpoint(
    runtime: Runtime,
    replica: Replica,
    api: str,
) -> str:
    return (
        f"http://127.0.0.1:{replica.port}"
        f"{getattr(runtime.api_paths, api)}"
    )


def curl_script(url: str) -> str:
    return shlex.join(
        (
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            "4",
            url,
        )
    )


def model_ids(document: str) -> tuple[str, ...]:
    try:
        payload = json.loads(document)
        return tuple(str(item["id"]) for item in payload["data"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return ()


def process_script(paths: ReplicaPaths, port: int) -> str:
    pid_path = shlex.quote(paths.pid)
    return (
        f"pid=$(sed -n '1p' {pid_path} 2>/dev/null); "
        "process=absent; "
        "if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null; "
        "then process=running; fi; "
        f"if ss -H -ltn 'sport = :{port}' 2>/dev/null | "
        "sed -n '1p' | grep -q .; then listener=listening; "
        "else listener=free; fi; "
        "printf '%s\\t%s\\t%s\\n' \"$process\" \"$listener\" \"$pid\""
    )


def observe(runtime: Runtime, replica: Replica) -> Observation:
    """Classify ownership without changing the remote machine."""

    paths = replica_paths(runtime, replica)
    health = capture_remote(
        runtime,
        replica,
        curl_script(loopback_endpoint(runtime, replica, "health")),
    )
    models = capture_remote(
        runtime,
        replica,
        curl_script(loopback_endpoint(runtime, replica, "models")),
    )
    process = capture_remote(
        runtime,
        replica,
        process_script(paths, replica.port),
    )
    process_fields = tuple(process.stdout.split("\t"))
    process_state = process_fields[0] if len(process_fields) >= 1 else "unknown"
    listener_state = process_fields[1] if len(process_fields) >= 2 else "unknown"
    pid_text = process_fields[2] if len(process_fields) >= 3 else ""
    pid = int(pid_text) if pid_text.isdigit() else None
    ids = model_ids(models.stdout)
    ours = runtime.served_model_name in ids
    state_candidates = (
        ("healthy", health.returncode == 0 and ours),
        ("occupied", health.returncode == 0),
        ("warming", process_state == "running"),
        ("occupied", listener_state == "listening"),
        ("absent", True),
    )
    state = next(
        candidate for candidate, selected in state_candidates if selected
    )
    detail = " | ".join(
        part
        for part in (
            health.stderr,
            models.stderr,
            process.stderr,
            "healthy endpoint served a different model"
            if health.returncode == 0 and not ours
            else "",
        )
        if part
    )
    return Observation(
        state=state,
        pid=pid,
        health=health.stdout,
        models=ids,
        detail=detail,
    )


def launch_script(runtime: Runtime, replica: Replica) -> str:
    """Build a detached, append-only launch with two race rechecks."""

    paths = replica_paths(runtime, replica)
    service_root = shlex.quote(runtime.service_root)
    media_root = shlex.quote(runtime.media_root)
    cache_root = shlex.quote(paths.cache)
    pid_path = shlex.quote(paths.pid)
    log_path = shlex.quote(paths.log)
    environment = tuple(
        f"{name}={value}"
        for name, value in server_environment(runtime, replica, paths)
    )
    invocation = shlex.join(
        ("env", *environment, *server_command(runtime, replica))
    )
    return (
        "set -eu; "
        f"mkdir -p {service_root} {media_root} {cache_root}; "
        f"pid=$(sed -n '1p' {pid_path} 2>/dev/null || true); "
        "if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null; "
        "then printf 'already-running\\t%s\\n' \"$pid\"; exit 73; fi; "
        f"if ss -H -ltn 'sport = :{replica.port}' 2>/dev/null | "
        "sed -n '1p' | grep -q .; "
        "then printf 'port-occupied\\n'; exit 74; fi; "
        f"printf '\\n[%s] launching {replica.name}\\n' \"$(date -u +%FT%TZ)\" >> {log_path}; "
        f"setsid nohup {invocation} >> {log_path} 2>&1 < /dev/null & "
        "pid=$!; "
        f"printf '%s\\n' \"$pid\" > {pid_path}; "
        "printf 'started\\t%s\\n' \"$pid\""
    )


def common_receipt(
    action: str,
    runtime: Runtime,
    replica: Replica,
    observation: Observation,
) -> dict[str, object]:
    paths = replica_paths(runtime, replica)
    return {
        "action": action,
        "replica": replica.name,
        "host": replica.host,
        "gpus": replica.gpus,
        "port": replica.port,
        "state": observation.state,
        "pid": observation.pid,
        "health": observation.health,
        "models": observation.models,
        "detail": observation.detail,
        "continuous_api": endpoint(runtime, replica, "continuous"),
        "batch_api": endpoint(runtime, replica, "batch"),
        "server_argv": server_command(runtime, replica),
        "pid_path": paths.pid,
        "log_path": paths.log,
    }


def render_one(runtime: Runtime, replica: Replica) -> dict[str, object]:
    paths = replica_paths(runtime, replica)
    environment = server_environment(runtime, replica, paths)
    return {
        "action": "render",
        "replica": replica.name,
        "host": replica.host,
        "gpus": replica.gpus,
        "port": replica.port,
        "continuous_api": endpoint(runtime, replica, "continuous"),
        "batch_api": endpoint(runtime, replica, "batch"),
        "environment": environment,
        "server_argv": server_command(runtime, replica),
        "ssh_argv": ssh_command(runtime, replica, launch_script(runtime, replica)),
        "pid_path": paths.pid,
        "log_path": paths.log,
    }


def health_one(runtime: Runtime, replica: Replica) -> dict[str, object]:
    return common_receipt("health", runtime, replica, observe(runtime, replica))


def wait_for_health(runtime: Runtime, replica: Replica) -> Observation:
    deadline = time.monotonic() + runtime.health_timeout_seconds
    observation = observe(runtime, replica)
    while observation.state == "warming" and time.monotonic() < deadline:
        time.sleep(runtime.health_poll_seconds)
        observation = observe(runtime, replica)
    return observation


def launch_absent(runtime: Runtime, replica: Replica) -> CommandReceipt:
    return capture_remote(runtime, replica, launch_script(runtime, replica))


def launch_unchanged(
    runtime: Runtime,
    replica: Replica,
) -> CommandReceipt:
    del runtime, replica
    return CommandReceipt(returncode=0, stdout="unchanged", stderr="")


def launch_one(runtime: Runtime, replica: Replica) -> dict[str, object]:
    before = observe(runtime, replica)
    transitions = {
        "absent": launch_absent,
        "warming": launch_unchanged,
        "healthy": launch_unchanged,
        "occupied": launch_unchanged,
    }
    command = transitions[before.state](runtime, replica)
    after = (
        wait_for_health(runtime, replica)
        if before.state in ("absent", "warming")
        else before
    )
    receipt = common_receipt("launch", runtime, replica, after)
    return {
        **receipt,
        "state_before": before.state,
        "launch_returncode": command.returncode,
        "launch_stdout": command.stdout,
        "launch_stderr": command.stderr,
    }


def select_replicas(
    replicas: tuple[Replica, ...],
    names: tuple[str, ...],
) -> tuple[Replica, ...]:
    by_name = {replica.name: replica for replica in replicas}
    return replicas if not names else tuple(by_name[name] for name in names)


def run_action(
    action: str,
    deployment: Deployment,
    replicas: tuple[Replica, ...],
) -> tuple[dict[str, object], ...]:
    operations = {
        "render": render_one,
        "health": health_one,
        "launch": launch_one,
    }
    operation = partial(operations[action], deployment.runtime)
    with ThreadPoolExecutor(max_workers=len(replicas)) as executor:
        return tuple(executor.map(operation, replicas))


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("render", "health", "launch"),
        nargs="?",
        default="render",
    )
    parser.add_argument("--deployment", type=Path, default=DEFAULT_DEPLOYMENT)
    parser.add_argument("--replica", action="append", default=[])
    arguments = parser.parse_args()
    deployment = load_deployment(arguments.deployment.expanduser().resolve())
    replicas = select_replicas(deployment.replicas, tuple(arguments.replica))
    report = {
        "deployment": str(arguments.deployment),
        "model": deployment.runtime.model_path,
        "served_model_name": deployment.runtime.served_model_name,
        "media_contract": {
            "payload": "two or three derived still images",
            "source_video_staging": False,
            "maximum_local_images": 30000,
        },
        "replicas": run_action(arguments.action, deployment, replicas),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
