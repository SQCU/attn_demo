"""Package and load the Vine comparison object as one AOT artifact.

``pack`` collects everything the lowering campaign produces for one program
— the emitted Vine module, its lowering dump, the Python callgraph, the
pairing, the fusion-atomic annotations, and the transform roster — into a
single ``.tar.gz`` with a provenance index (git commits, per-file SHA-256,
and the SHA-256 of every annotated Python source file so later loads can
detect line drift instead of silently mis-addressing statements).

``load`` opens a bundle lazily and exposes the object for interpretation:

    bundle = load(path)
    bundle.provenance                     # commits, hashes, drift check
    bundle.surfaces()                     # leaf -> native boundary class
    bundle.annotations(defect=..., file=...)
    bundle.drifted_sources()              # files whose content changed

The bundle is plain JSON in a tarball: loadable by anything, no code
required to interpret it, this module is just the convenient reader.
"""

from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

from direct_style import attempt
from pair_analysis_common import ARTIFACT_FILENAMES, artifact_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "figures" / "vine_lowering" / "encoder_callgraph"

# Bundle members: every pair artifact kind except the bundle tarball
# itself; the filename layout is pair_analysis_common's, not re-spelled.
MEMBER_KINDS = (
    "vi",
    "manifest",
    "pygraph",
    "paired",
    "lowering",
    "fusion_annotations",
    "transform_roster",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(path: Path) -> tuple:
    """``(commit_or_None, error_or_None)`` for the repository at ``path``.

    Provenance must distinguish a real commit, "git absent / no such
    directory" (the OSError channel), and "git failed" (non-zero rc with
    stderr kept). The commit field stays None on failure so consumers
    checking ``is None`` never mistake an error string for a commit; the
    error travels in its own key.
    """

    result, error = attempt(
        subprocess.run,
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        capture_output=True,
        text=True,
    )
    if error is not None:
        return None, error
    if result.returncode != 0:
        return None, f"git rev-parse rc={result.returncode}: {result.stderr.strip()[:300]}"
    return result.stdout.strip(), None


def pack(directory: Path, name: str, out: Path | None) -> Path:
    files = []
    for kind in MEMBER_KINDS:
        path = artifact_path(directory, kind, name)
        if path.exists():
            files.append(path)
    roster_path = artifact_path(directory, "transform_roster", name)
    annotated_sources = {}
    if roster_path.exists():
        roster = json.loads(roster_path.read_text())
        for annotation in roster.get("annotations", []):
            file_name = annotation.get("py", "").rpartition(":")[0]
            if not file_name or file_name in annotated_sources:
                continue
            source = PROJECT_ROOT / file_name
            if source.exists():
                annotated_sources[file_name] = _sha256(source)
    repo_commit, repo_error = _git_commit(PROJECT_ROOT)
    vine_commit, vine_error = _git_commit(PROJECT_ROOT / "third_party" / "vine")
    index = {
        "name": name,
        "created_unix": int(time.time()),
        "repo_commit": repo_commit,
        "vine_commit": vine_commit,
        "commit_errors": {k: v for k, v in (("repo", repo_error), ("vine", vine_error)) if v},
        "members": {path.name: _sha256(path) for path in files},
        "annotated_source_sha256": annotated_sources,
    }
    out = out or artifact_path(directory, "bundle", name)
    with tarfile.open(out, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.name)
        index_bytes = json.dumps(index, indent=1).encode()
        info = tarfile.TarInfo("bundle_index.json")
        info.size = len(index_bytes)
        import io

        archive.addfile(info, io.BytesIO(index_bytes))
    return out


class Bundle:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._archive = tarfile.open(self.path, "r:gz")
        self._cache: dict[str, object] = {}
        self.provenance = self._json("bundle_index.json")
        self.name = self.provenance["name"]

    def _json(self, member: str):
        if member not in self._cache:
            handle = self._archive.extractfile(member)
            if handle is None:
                raise KeyError(member)
            self._cache[member] = json.loads(handle.read().decode())
        return self._cache[member]

    @property
    def pygraph(self):
        return self._json(ARTIFACT_FILENAMES["pygraph"].format(name=self.name))

    @property
    def paired(self):
        return self._json(ARTIFACT_FILENAMES["paired"].format(name=self.name))

    @property
    def roster(self):
        return self._json(ARTIFACT_FILENAMES["transform_roster"].format(name=self.name))

    @property
    def manifest(self):
        return self._json(ARTIFACT_FILENAMES["manifest"].format(name=self.name))

    def surfaces(self) -> dict[str, int]:
        return self.roster["leaf_surfaces"]

    def annotations(self, defect: str | None = None, file: str | None = None):
        for annotation in self.roster["annotations"]:
            if defect is not None and annotation["defect"] != defect:
                continue
            if file is not None and file not in annotation["py"]:
                continue
            yield annotation

    def drifted_sources(self) -> list[str]:
        drifted = []
        for file_name, digest in self.provenance.get(
            "annotated_source_sha256", {}
        ).items():
            source = PROJECT_ROOT / file_name
            if not source.exists() or _sha256(source) != digest:
                drifted.append(file_name)
        return drifted


def load(path: Path | str) -> Bundle:
    return Bundle(Path(path))


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--name", default="encoder_callgraph_flow")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--verify", type=Path, default=None, help="load this bundle and print a summary instead of packing")
    arguments = parser.parse_args()
    if arguments.verify is not None:
        bundle = load(arguments.verify)
        print(json.dumps({
            "name": bundle.name,
            "repo_commit": bundle.provenance["repo_commit"],
            "vine_commit": bundle.provenance["vine_commit"],
            "members": list(bundle.provenance["members"]),
            "surfaces": bundle.surfaces(),
            "roster_counts": bundle.roster["counts"],
            "drifted_sources": bundle.drifted_sources(),
        }, indent=1))
        return
    out = pack(arguments.dir, arguments.name, arguments.out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
