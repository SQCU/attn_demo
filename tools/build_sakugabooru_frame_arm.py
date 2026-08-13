"""Build the sakugabooru evaluation-only frame arm.

Queries the sakugabooru Moebooru API for the configured title tags,
uniformly samples posts from the union of draws, downloads the sampled
media politely, and extracts uniformly spaced frames per clip with
ffmpeg. Emits a provenance manifest. The arm is for evaluation only and
is never used as a training source.
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time
import urllib.parse
import urllib.request

USER_AGENT = "attn_demo-research/0.1 (eval dataset curation; contact: repo owner)"
API_ROOT = "https://www.sakugabooru.com"


def _api_json(path: str, query: dict[str, object]) -> object:
    url = f"{API_ROOT}{path}?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _list_posts(tag: str, politeness_seconds: float) -> list[dict]:
    posts: list[dict] = []
    page = 1
    while True:
        batch = _api_json(
            "/post.json", {"tags": tag, "limit": 100, "page": page}
        )
        if not batch:
            break
        posts.extend(batch)
        page += 1
        time.sleep(politeness_seconds)
    return posts


def _download(url: str, destination: Path, politeness_seconds: float) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())
    time.sleep(politeness_seconds)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _media_duration_seconds(path: Path) -> float:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(probe.stdout)["format"]["duration"])


def _extract_frames(
    media: Path, frame_directory: Path, post_id: int, frame_count: int
) -> list[dict]:
    duration = _media_duration_seconds(media)
    frames = []
    for index in range(frame_count):
        timestamp = duration * (index + 0.5) / frame_count
        output = frame_directory / f"post_{post_id}_frame_{index}.png"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-ss", f"{timestamp:.3f}",
                "-i", str(media), "-frames:v", "1", str(output),
            ],
            check=True,
        )
        frames.append({"path": str(output), "timestamp_seconds": timestamp})
    return frames


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tags", nargs="+",
        default=[
            "sarazanmai", "mawaru_penguindrum",
            "yuri_kuma_arashi", "kill_la_kill",
        ],
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/raw/sakugabooru")
    )
    parser.add_argument("--sample-posts", type=int, default=0,
                        help="0 samples every listed post")
    parser.add_argument("--frames-per-post", type=int, default=4)
    parser.add_argument("--sampling-seed", type=int, default=20260812)
    parser.add_argument("--politeness-seconds", type=float, default=1.5)
    arguments = parser.parse_args()

    media_root = arguments.output_root / "media"
    frame_root = arguments.output_root / "frames"
    media_root.mkdir(parents=True, exist_ok=True)
    frame_root.mkdir(parents=True, exist_ok=True)

    listed: dict[int, dict] = {}
    for tag in arguments.tags:
        for post in _list_posts(tag, arguments.politeness_seconds):
            entry = listed.setdefault(int(post["id"]), dict(post))
            entry.setdefault("arm_tags", []).append(tag)

    identifiers = sorted(listed)
    rng = random.Random(arguments.sampling_seed)
    if arguments.sample_posts and arguments.sample_posts < len(identifiers):
        identifiers = sorted(
            rng.sample(identifiers, arguments.sample_posts)
        )

    manifest_entries = []
    for post_id in identifiers:
        post = listed[post_id]
        extension = str(post["file_ext"])
        media_path = media_root / f"post_{post_id}.{extension}"
        if not media_path.exists() or (
            post.get("md5") and _md5(media_path) != post["md5"]
        ):
            try:
                _download(
                    str(post["file_url"]), media_path,
                    arguments.politeness_seconds,
                )
            except Exception as error:  # noqa: BLE001 - recorded, not fatal
                manifest_entries.append({
                    "post_id": post_id, "tags": post["arm_tags"],
                    "status": f"download_failed: {error}",
                })
                continue
        if extension in ("mp4", "webm", "gif"):
            try:
                frames = _extract_frames(
                    media_path, frame_root, post_id,
                    arguments.frames_per_post,
                )
            except Exception as error:  # noqa: BLE001
                manifest_entries.append({
                    "post_id": post_id, "tags": post["arm_tags"],
                    "status": f"extract_failed: {error}",
                })
                continue
        else:
            frames = [{"path": str(media_path), "timestamp_seconds": 0.0}]
        manifest_entries.append({
            "post_id": post_id,
            "tags": post["arm_tags"],
            "md5": post.get("md5"),
            "file_ext": extension,
            "source_url": post.get("file_url"),
            "width": post.get("width"),
            "height": post.get("height"),
            "status": "ok",
            "frames": frames,
        })

    manifest = {
        "format": "sakugabooru_frame_arm_v1",
        "purpose": "evaluation_only",
        "tags": arguments.tags,
        "sampling_seed": arguments.sampling_seed,
        "frames_per_post": arguments.frames_per_post,
        "entries": manifest_entries,
    }
    manifest_path = arguments.output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1))
    ok = sum(1 for e in manifest_entries if e.get("status") == "ok")
    print(manifest_path)
    print(f"posts listed {len(listed)} sampled {len(identifiers)} ok {ok}")


if __name__ == "__main__":
    main()
