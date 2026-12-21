"""Replay helpers shared by the standalone source-program demonstrations."""
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(reader):
    return np.concatenate([r.render() for r in reader.releases])


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
