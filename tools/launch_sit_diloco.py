"""Launch one local SIT learner island from an explicit DiLoCo deployment."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration  # noqa: E402


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--island", required=True)
    parser.add_argument("--resume", type=Path)
    arguments = parser.parse_args()

    deployment_path = arguments.deployment.expanduser().resolve()
    deployment = json.loads(deployment_path.read_text())
    island = deployment["islands"][arguments.island]
    configuration_path = _resolve(deployment["training_configuration"])
    load_configuration(configuration_path)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc-per-node={int(island['local_processes'])}",
        f"--master-addr={island['local_rendezvous_address']}",
        f"--master-port={int(island['local_rendezvous_port'])}",
    ]
    command.extend((
        str(ROOT / "tools/train_sit_sparse_multilod.py"),
        str(configuration_path),
        "--diloco-deployment",
        str(deployment_path),
        "--island-name",
        arguments.island,
    ))
    fold_index = deployment.get("fold_index")
    if fold_index is not None:
        command.extend(("--fold-index", str(int(fold_index))))
    if arguments.resume is not None:
        command.extend(("--resume", str(arguments.resume.resolve())))
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
