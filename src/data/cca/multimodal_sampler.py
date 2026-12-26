"""O(1) Multimodal Speedrun Sampler emitting canonical CCA3 enclosures via src.data.header.

Balanced 50/50 Webtext (su_text, gamefaqs, wikipedia, reddit) and Multimodal Media
(su_media, ghost_media, animatrix_media, utena_media) with a one-time TSV offset index,
deterministic train/holdout partitioning, real 2D/1D integer Haar wavelet lifting,
and aligned conversational + cross-modal Bricken-beam coarse->fine continuation pairs.

Zero dataclasses: immutable NamedTuple records and structural pattern matching only.
"""
from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import threading
import tomllib
from typing import NamedTuple
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from .. import header as cca_header

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CURRICULUM_PATH = REPO_ROOT / "configs" / "data" / "multimodal_speedrun_curriculum.toml"

SOURCE_ORDER: tuple[str, ...] = (
    "su_text",
    "gamefaqs",
    "wikipedia",
    "reddit",
    "su_media",
    "ghost_media",
    "animatrix_media",
    "utena_media",
)
MODALITY_ORDER: tuple[str, ...] = ("text", "chat", "image", "motion", "audio")


def fourcc(tag: str) -> int:
    b = tag.encode("ascii")
    if len(b) != 4:
        raise ValueError(f"fourcc must be 4 ASCII bytes, got {tag!r}")
    return int.from_bytes(b, "little")


FOURCC_TEXT = fourcc("TEXT")
FOURCC_CHAT = fourcc("CHAT")
FOURCC_PRMT = fourcc("PRMT")
FOURCC_RESP = fourcc("RESP")
FOURCC_IMG2 = fourcc("IMG2")
FOURCC_MOT2 = fourcc("MOT2")
FOURCC_AUD1 = fourcc("AUD1")

_IMG_META_STRUCT = struct.Struct("<HHHHBB")   # H, W, C, levels, quant_shift, flags
_AUD_META_STRUCT = struct.Struct("<IHBBH")    # sample_rate, num_samples, channels, levels, quant_shift

_HEADING_UNDERLINE_RE = re.compile(r"^[\s=\-*~#_+]{4,}$")
_HEADING_PREFIX_RE = re.compile(
    r"^(?:[0-9IVX]+(?:\.[0-9a-zA-Z]+)*[\.\)\s]+|\[[^\]]{2,32}\]\s*|Section\s+\w+[:.\-\s]+)(.{3,70})$"
)
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WIKI_HTML_RE = re.compile(r"<[^>]+>")
_WIKI_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL)
_WIKI_SECTION_RE = re.compile(r"^={2,4}\s*([^=]+?)\s*={2,4}\s*$", re.MULTILINE)


class BinaryPaths(NamedTuple):
    ffmpeg: str
    ffprobe: str
    sevenzip: str


class SourceConfig(NamedTuple):
    src_id: int
    name: str
    arm: str
    kind: str
    weight: float
    modalities: tuple[str, ...]
    cache_jsonl: str = ""
    cache_index: str = ""
    target_fetch_docs: int = 300
    wikipedia_api: str = ""
    fandom_api: str = ""
    archive_api: str = ""
    index_tsv: str = ""
    jsonl_path: str = ""
    extracted_root: str = ""
    archive_dir: str = ""
    archive_pattern: str = ""
    video_globs: tuple[str, ...] = ()
    stills_globs: tuple[str, ...] = ()
    opus_donor_dir: str = ""
    stills_manifest: str = ""
    opus_media_names: tuple[str, ...] = ()


class CurriculumConfig(NamedTuple):
    name: str
    seed: int
    webtext_weight: float
    multimodal_weight: float
    default_train_tokens: int
    default_val_tokens: int
    default_chat_train_tokens: int
    default_chat_val_tokens: int
    holdout_mod: int
    max_doc_bytes: int
    min_doc_bytes: int
    media_image_size: int
    media_audio_sr: int
    media_audio_samples: int
    media_image_haar_levels: int
    media_audio_haar_levels: int
    media_image_quant_shift: int
    media_motion_quant_shift: int
    media_motion_deadzone: int
    media_audio_quant_shift: int
    media_audio_deadzone: int
    image_bitplane_prob: float
    coarse_stage_fraction: float
    binaries: BinaryPaths
    sources: tuple[SourceConfig, ...]
    vocab_raw: dict[str, object]
    webtext_chat_weight: float
    multimodal_beam_weight: float
    require_nonempty_media: bool

    def source_weights(self, is_chat: bool) -> dict[str, float]:
        arms = {
            "webtext": self.webtext_chat_weight if is_chat else self.webtext_weight,
            "multimodal": self.multimodal_beam_weight if is_chat else self.multimodal_weight,
        }
        totals = {arm: sum(s.weight for s in self.sources if s.arm == arm) for arm in arms}
        weights = {
            s.name: arms[s.arm] * s.weight / totals[s.arm]
            for s in self.sources if s.weight > 0 and arms[s.arm] > 0
        }
        total = sum(weights.values())
        return {name: weight / total for name, weight in weights.items()}


class SampledDocument(NamedTuple):
    doc_id: str
    external_doc_id: str
    src_id: int
    source: str
    modality: str
    split: str
    wire: bytes
    raw_bytes: int
    is_chat: bool
    prompt_byte_cut: int


class _OpusTileRef(NamedTuple):
    tile_id: int
    media_index: int
    byte_offset: int
    byte_length: int


def _resolve_repo_path(raw: str, repo_root: Path = REPO_ROOT) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (repo_root / p).resolve()


def _sha256_u64(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")


def _path_is_holdout(path_or_id: str, holdout_mod: int = 10) -> bool:
    return (int(hashlib.sha256(path_or_id.encode("utf-8")).hexdigest(), 16) % holdout_mod) == 0


def _derive_rng(seed: int, *parts: object) -> random.Random:
    h = hashlib.sha256("|".join(str(x) for x in (seed, *parts)).encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "little"))


def load_curriculum_config(path: str | Path = DEFAULT_CURRICULUM_PATH) -> CurriculumConfig:
    cfg_path = Path(path).expanduser().resolve()
    data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    cur = data["curriculum"]
    bins = data["binaries"]
    chat = data.get("chat_curriculum", {})
    sources: list[SourceConfig] = []
    for raw in data["sources"]:
        sources.append(
            SourceConfig(
                src_id=int(raw["src_id"]),
                name=str(raw["name"]),
                arm=str(raw["arm"]),
                kind=str(raw["kind"]),
                weight=float(raw["weight"]),
                modalities=tuple(str(m) for m in raw.get("modalities", ())),
                cache_jsonl=str(raw.get("cache_jsonl", "")),
                cache_index=str(raw.get("cache_index", "")),
                target_fetch_docs=int(raw.get("target_fetch_docs", 300)),
                wikipedia_api=str(raw.get("wikipedia_api", "")),
                fandom_api=str(raw.get("fandom_api", "")),
                archive_api=str(raw.get("archive_api", "")),
                index_tsv=str(raw.get("index_tsv", "")),
                jsonl_path=str(raw.get("jsonl_path", "")),
                extracted_root=str(raw.get("extracted_root", "")),
                archive_dir=str(raw.get("archive_dir", "")),
                archive_pattern=str(raw.get("archive_pattern", "")),
                video_globs=tuple(str(g) for g in raw.get("video_globs", ())),
                stills_globs=tuple(str(g) for g in raw.get("stills_globs", ())),
                opus_donor_dir=str(raw.get("opus_donor_dir", "")),
                stills_manifest=str(raw.get("stills_manifest", "")),
                opus_media_names=tuple(raw.get("opus_media_names", ())),
            )
        )
    sources.sort(key=lambda s: s.src_id)
    return CurriculumConfig(
        name=str(cur["name"]),
        seed=int(cur["seed"]),
        webtext_weight=float(cur["webtext_weight"]),
        multimodal_weight=float(cur["multimodal_weight"]),
        default_train_tokens=int(cur["default_train_tokens"]),
        default_val_tokens=int(cur["default_val_tokens"]),
        default_chat_train_tokens=int(cur["default_chat_train_tokens"]),
        default_chat_val_tokens=int(cur["default_chat_val_tokens"]),
        holdout_mod=int(cur.get("holdout_mod", 10)),
        max_doc_bytes=int(cur.get("max_doc_bytes", 12288)),
        min_doc_bytes=int(cur.get("min_doc_bytes", 256)),
        media_image_size=int(cur.get("media_image_size", 64)),
        media_audio_sr=int(cur.get("media_audio_sr", 16000)),
        media_audio_samples=int(cur.get("media_audio_samples", 4096)),
        media_image_haar_levels=int(cur.get("media_image_haar_levels", 3)),
        media_audio_haar_levels=int(cur.get("media_audio_haar_levels", 5)),
        media_image_quant_shift=int(cur.get("media_image_quant_shift", 2)),
        media_motion_quant_shift=int(cur.get("media_motion_quant_shift", 1)),
        media_motion_deadzone=int(cur.get("media_motion_deadzone", 2)),
        media_audio_quant_shift=int(cur.get("media_audio_quant_shift", 5)),
        media_audio_deadzone=int(cur.get("media_audio_deadzone", 1)),
        image_bitplane_prob=float(cur.get("image_bitplane_prob", 0.25)),
        coarse_stage_fraction=float(chat.get("coarse_stage_fraction", 0.5)),
        binaries=BinaryPaths(
            ffmpeg=str(bins["ffmpeg"]),
            ffprobe=str(bins["ffprobe"]),
            sevenzip=str(bins["sevenzip"]),
        ),
        sources=tuple(sources),
        vocab_raw=dict(data.get("vocab", {})),
        webtext_chat_weight=float(chat["webtext_chat_weight"]),
        multimodal_beam_weight=float(chat["multimodal_beam_weight"]),
        require_nonempty_media=bool(cur["require_nonempty_media"]),
    )


# ---------------------------------------------------------------------------
# 1. Integer Haar Wavelet Lifting (Exact Reversible S-Transform, 1D & 2D)
# ---------------------------------------------------------------------------

def _quant_deadzone_signed(arr: np.ndarray, shift: int, deadzone: int = 0) -> np.ndarray:
    """Signed arithmetic deadzone + right-shift toward zero for void-sparse detail shells."""
    out = arr
    if deadzone > 0:
        out = np.where(np.abs(out) <= deadzone, 0, out)
    if shift > 0:
        sgn = np.sign(out)
        mag = np.abs(out) >> shift
        out = sgn * mag
    return np.ascontiguousarray(out, dtype=np.int64)


def haar2d_int_lifting_stages(
    arr_hwc: np.ndarray,
    levels: int = 3,
    quant_shift: int = 2,
    deadzone: int = 0,
) -> list[np.ndarray]:
    """2D reversible integer Haar lifting returning coarse-to-fine 1D int64 stages."""
    cur = np.asarray(arr_hwc, dtype=np.int64)
    if cur.ndim != 3:
        raise ValueError(f"expected (H, W, C) array, got shape {cur.shape}")
    fine_to_coarse: list[np.ndarray] = []
    for lvl in range(levels):
        h, w, _c = cur.shape
        if h < 2 or w < 2:
            break
        if h & 1:
            cur = np.concatenate([cur, cur[-1:, :, :]], axis=0)
        if w & 1:
            cur = np.concatenate([cur, cur[:, -1:, :]], axis=1)
        # Horizontal S-transform
        h_even = cur[:, 0::2, :]
        h_odd = cur[:, 1::2, :]
        h_diff = h_odd - h_even
        h_avg = h_even + (h_diff >> 1)
        # Vertical S-transform on both horizontal bands
        ll_even, ll_odd = h_avg[0::2, :, :], h_avg[1::2, :, :]
        hl = ll_odd - ll_even
        ll = ll_even + (hl >> 1)
        lh_even, lh_odd = h_diff[0::2, :, :], h_diff[1::2, :, :]
        hh = lh_odd - lh_even
        lh = lh_even + (hh >> 1)
        # Stack detail subbands (LH, HL, HH) for this scale; quantize finer scales gently
        lvl_shift = max(0, quant_shift - (levels - 1 - lvl)) if quant_shift > 0 else 0
        det = np.stack([lh, hl, hh], axis=2).reshape(-1)
        fine_to_coarse.append(_quant_deadzone_signed(det, shift=lvl_shift, deadzone=deadzone))
        cur = ll
    stages = [np.ascontiguousarray(cur.reshape(-1), dtype=np.int64)]
    stages.extend(reversed(fine_to_coarse))
    return stages


def haar1d_int_lifting_stages(
    arr_tc: np.ndarray,
    levels: int = 5,
    quant_shift: int = 5,
    deadzone: int = 1,
) -> list[np.ndarray]:
    """1D reversible integer Haar lifting returning coarse-to-fine 1D int64 stages."""
    cur = np.asarray(arr_tc, dtype=np.int64)
    if cur.ndim == 1:
        cur = cur[:, None]
    if quant_shift > 0:
        cur = _quant_deadzone_signed(cur, shift=quant_shift, deadzone=0)
    fine_to_coarse: list[np.ndarray] = []
    for _lvl in range(levels):
        n = cur.shape[0]
        if n < 2:
            break
        if n & 1:
            cur = np.concatenate([cur, cur[-1:, :]], axis=0)
        even = cur[0::2, :]
        odd = cur[1::2, :]
        diff = odd - even
        avg = even + (diff >> 1)
        fine_to_coarse.append(_quant_deadzone_signed(diff.reshape(-1), shift=0, deadzone=deadzone))
        cur = avg
    stages = [np.ascontiguousarray(cur.reshape(-1), dtype=np.int64)]
    stages.extend(reversed(fine_to_coarse))
    return stages


# ---------------------------------------------------------------------------
# 2. Public Ungated API Fetcher for Steven Universe Text Corpus (`su_text`)
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: float = 15.0) -> dict | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "attn_demo-multimodal-speedrun/1.0 (local research cache)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _clean_wikitext(raw: str) -> str:
    txt = _WIKI_REF_RE.sub(" ", raw)
    # Iteratively strip simple nested templates up to 3 passes
    for _ in range(3):
        nxt = _WIKI_TEMPLATE_RE.sub(" ", txt)
        if nxt == txt:
            break
        txt = nxt
    txt = _WIKI_LINK_RE.sub(r"\1", txt)
    txt = _WIKI_HTML_RE.sub(" ", txt)
    txt = re.sub(r"\[\[File:[^\]]+\]\]|\[\[Image:[^\]]+\]\]|\[\[Category:[^\]]+\]\]", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"'{2,5}", "", txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def _extract_wiki_sections(text: str) -> list[list[str]]:
    matches = list(_WIKI_SECTION_RE.finditer(text))
    if not matches:
        return []
    sections: list[list[str]] = []
    for idx, m in enumerate(matches):
        heading = m.group(1).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if len(heading) >= 2 and len(body) >= 120:
            sections.append([heading, body[:6000]])
    return sections


def _fetch_su_wikipedia(api_url: str, limit: int = 120) -> list[dict]:
    docs: list[dict] = []
    seen_ids: set[int] = set()
    queries = (
        "Steven Universe",
        "Steven Universe episodes",
        "Crystal Gems Steven Universe",
        "Steven Universe Future",
    )
    page_ids: list[int] = []
    for q in queries:
        if len(page_ids) >= limit:
            break
        params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": q,
            "srlimit": min(50, limit - len(page_ids)),
            "format": "json",
        })
        payload = _http_get_json(f"{api_url}?{params}")
        if not payload:
            continue
        for hit in payload.get("query", {}).get("search", []):
            pid = int(hit["pageid"])
            if pid not in seen_ids:
                seen_ids.add(pid)
                page_ids.append(pid)

    for i in range(0, len(page_ids), 20):
        batch = page_ids[i : i + 20]
        params = urllib.parse.urlencode({
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "pageids": "|".join(str(x) for x in batch),
            "format": "json",
        })
        payload = _http_get_json(f"{api_url}?{params}")
        if not payload:
            continue
        for pid_s, page in payload.get("query", {}).get("pages", {}).items():
            title = str(page.get("title") or "").strip()
            text = str(page.get("extract") or "").strip()
            if len(text) < 250:
                continue
            sections = _extract_wiki_sections(text)
            docs.append({
                "doc_id": f"su_wp_{pid_s}",
                "source_api": "wikipedia",
                "title": title,
                "text": text,
                "sections": sections,
            })
    return docs


def _fetch_su_fandom(api_url: str, limit: int = 160) -> list[dict]:
    docs: list[dict] = []
    page_ids: list[int] = []
    apcontinue: str | None = None
    while len(page_ids) < limit:
        query_params: dict[str, str | int] = {
            "action": "query",
            "list": "allpages",
            "aplimit": min(100, limit - len(page_ids)),
            "apfilterredir": "nonredirects",
            "format": "json",
        }
        if apcontinue:
            query_params["apcontinue"] = apcontinue
        payload = _http_get_json(f"{api_url}?{urllib.parse.urlencode(query_params)}")
        if not payload:
            break
        pages = payload.get("query", {}).get("allpages", [])
        if not pages:
            break
        for p in pages:
            title = str(p.get("title") or "")
            if "/Gallery" in title or "/Credits" in title:
                continue
            page_ids.append(int(p["pageid"]))
            if len(page_ids) >= limit:
                break
        apcontinue = payload.get("continue", {}).get("apcontinue")
        if not apcontinue:
            break

    for i in range(0, len(page_ids), 20):
        batch = page_ids[i : i + 20]
        params = urllib.parse.urlencode({
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "pageids": "|".join(str(x) for x in batch),
            "format": "json",
        })
        payload = _http_get_json(f"{api_url}?{params}")
        if not payload:
            continue
        for pid_s, page in payload.get("query", {}).get("pages", {}).items():
            title = str(page.get("title") or "").strip()
            revs = page.get("revisions") or []
            if not revs:
                continue
            slots = revs[0].get("slots", {})
            raw_wt = str(slots.get("main", {}).get("*") or revs[0].get("*") or "")
            cleaned = _clean_wikitext(raw_wt)
            if len(cleaned) < 250:
                continue
            sections = _extract_wiki_sections(cleaned)
            docs.append({
                "doc_id": f"su_fandom_{pid_s}",
                "source_api": "fandom",
                "title": title,
                "text": cleaned,
                "sections": sections,
            })
    return docs


def _fetch_su_archive(api_url: str, limit: int = 80) -> list[dict]:
    # Archive.org expects repeated fl[] params
    url = (
        f"{api_url}?q=Steven+Universe+mediatype:texts"
        f"&fl[]=identifier&fl[]=title&fl[]=description&fl[]=subject"
        f"&rows={limit}&output=json"
    )
    payload = _http_get_json(url)
    if not payload:
        return []
    docs: list[dict] = []
    for item in payload.get("response", {}).get("docs", []):
        ident = str(item.get("identifier") or "").strip()
        title = item.get("title") or ident
        if isinstance(title, list):
            title = " — ".join(str(x) for x in title)
        desc = item.get("description") or ""
        if isinstance(desc, list):
            desc = "\n\n".join(str(x) for x in desc)
        subj = item.get("subject") or []
        if isinstance(subj, str):
            subj = [subj]
        desc_clean = _WIKI_HTML_RE.sub(" ", str(desc)).strip()
        subj_str = ", ".join(str(s) for s in subj[:16])
        body = f"Title: {title}\nIdentifier: {ident}\n"
        if subj_str:
            body += f"Subjects: {subj_str}\n"
        body += f"\n{desc_clean}\n"
        if len(body) < 180:
            continue
        docs.append({
            "doc_id": f"su_ia_{ident}",
            "source_api": "archive_org",
            "title": str(title),
            "text": body,
            "sections": [["Archive Description", desc_clean]] if len(desc_clean) >= 120 else [],
        })
    return docs


def _cache_has_both_splits(index_path: Path) -> bool:
    if not index_path.is_file() or index_path.stat().st_size == 0:
        return False
    seen: set[str] = set()
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            sp = line.split("\t", 1)[0]
            if sp in ("train", "holdout"):
                seen.add(sp)
                if len(seen) == 2:
                    return True
    return False


def ensure_su_text_cache(
    cfg: SourceConfig,
    *,
    repo_root: Path = REPO_ROOT,
    holdout_mod: int = 10,
    force: bool = False,
) -> tuple[Path, Path]:
    """Fetch & cache Steven Universe documents from ungated public APIs into JSONL + byte-offset TSV."""
    jsonl_path = _resolve_repo_path(cfg.cache_jsonl, repo_root)
    index_path = _resolve_repo_path(cfg.cache_index, repo_root)
    if not force and jsonl_path.is_file() and _cache_has_both_splits(index_path):
        return jsonl_path, index_path

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    target = max(60, cfg.target_fetch_docs)
    wp_limit = max(30, target // 3)
    fandom_limit = max(40, target // 2)
    ia_limit = max(20, target // 4)

    docs: list[dict] = []
    if cfg.wikipedia_api:
        docs.extend(_fetch_su_wikipedia(cfg.wikipedia_api, limit=wp_limit))
    if cfg.fandom_api:
        docs.extend(_fetch_su_fandom(cfg.fandom_api, limit=fandom_limit))
    if cfg.archive_api:
        docs.extend(_fetch_su_archive(cfg.archive_api, limit=ia_limit))

    # Deduplicate by doc_id and guarantee deterministic train/holdout partition
    dedup: dict[str, dict] = {}
    for d in docs:
        dedup[d["doc_id"]] = d
    ordered = sorted(dedup.values(), key=lambda x: x["doc_id"])
    if not ordered:
        raise RuntimeError("Failed to fetch any Steven Universe text documents from public APIs")

    splits = {d["doc_id"]: ("holdout" if _path_is_holdout(d["doc_id"], holdout_mod) else "train") for d in ordered}
    if len(ordered) >= 2 and "holdout" not in splits.values():
        min_id = min(ordered, key=lambda d: hashlib.sha256(d["doc_id"].encode("utf-8")).digest())["doc_id"]
        splits[min_id] = "holdout"

    tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
    tmp_index = index_path.with_suffix(".tsv.tmp")
    with tmp_jsonl.open("wb") as jf, tmp_index.open("w", encoding="utf-8") as tf:
        for d in ordered:
            raw_line = (json.dumps(d, ensure_ascii=False) + "\n").encode("utf-8")
            off = jf.tell()
            jf.write(raw_line)
            sp = splits[d["doc_id"]]
            tf.write(f"{sp}\t{d['doc_id']}\t{d['source_api']}\t{len(d['text'])}\t{off}\t{len(raw_line)}\n")
    tmp_jsonl.replace(jsonl_path)
    tmp_index.replace(index_path)
    return jsonl_path, index_path


# ---------------------------------------------------------------------------
# 3. O(1) Index-Seek Helpers (Zero Exhaustive Corpus Enumeration!)
# ---------------------------------------------------------------------------

def _index_offsets(path: Path) -> dict[str, array]:
    """Read only the TSV once. Every member in a split gets one uint64 seek offset."""
    offsets = {"train": array("Q"), "holdout": array("Q")}
    pos = 0
    with path.open("rb") as f:
        for line in f:
            split = line.partition(b"\t")[0].decode("ascii")
            if split in offsets:
                offsets[split].append(pos)
            pos += len(line)
    return offsets


def _read_jsonl_record_o1(jsonl_path: Path, byte_offset: int, byte_len: int) -> dict:
    with jsonl_path.open("rb") as f:
        f.seek(byte_offset)
        raw = f.read(byte_len)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _pretty_game(slug: str) -> str:
    parts = slug.strip("-").split("-", 1)
    raw = parts[1] if len(parts) == 2 and parts[0].isdigit() else slug
    return " ".join(w.capitalize() for w in raw.replace("-", " ").split()).strip() or slug


def _extract_guide_headings(text: str) -> list[tuple[int, str]]:
    lines = text.splitlines(keepends=True)
    headings: list[tuple[int, str]] = []
    pos = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        prev_blank = (i == 0) or (lines[i - 1].strip() == "") or bool(_HEADING_UNDERLINE_RE.match(lines[i - 1].strip()))
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        cand = None
        if prev_blank and 4 <= len(stripped) <= 56 and "..." not in stripped and "|" not in stripped:
            if _HEADING_UNDERLINE_RE.match(nxt) and any(c.isalpha() for c in stripped):
                cand = stripped.strip("=-*~#_+| ")
            elif _HEADING_PREFIX_RE.match(stripped):
                cand = stripped
        if cand:
            headings.append((pos, re.sub(r"\s+", " ", cand).strip()))
        pos += len(line)
    return headings


def _slice_text_window(text: str, rng: random.Random, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return text
    max_start = len(text) - max(256, max_bytes // 2)
    start = rng.randrange(0, max(1, max_start))
    nl = text.find("\n\n", start, start + 1024)
    if nl >= 0:
        start = nl + 2
    chunk = text[start : start + max_bytes]
    # Trim cleanly to UTF-8 byte limit
    chunk = chunk.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    end_nl = chunk.rfind("\n\n")
    if end_nl > len(chunk) // 2:
        chunk = chunk[:end_nl]
    return chunk.strip() or raw[:max_bytes].decode("utf-8", errors="ignore")


def _encode_chat_pair_cca3(prompt_text: str, response_text: str) -> tuple[bytes, int, int]:
    """Encode (prompt, response) as a 2-child nested CCA3 CHAT span tree with exact prompt_byte_cut."""
    p_bytes = prompt_text.encode("utf-8", errors="replace")
    r_bytes = response_text.encode("utf-8", errors="replace")
    if not p_bytes:
        p_bytes = b"User:\n"
    if not r_bytes:
        r_bytes = b"\n"
    # The prompt must be identical for every response, including its root header.
    writer = cca_header.stream_writer()
    writer.begin_enclosure(bit_width=8, meta=b"CHAT")
    writer.write_bytes(p_bytes)
    cut = writer.size
    writer.write_bytes(r_bytes)
    writer.end_enclosure()
    return writer.bytes(), len(p_bytes) + len(r_bytes), cut


def _encode_stages_with_beam_cut(
    kind_tag: int,
    meta: bytes,
    stages: list[np.ndarray],
    *,
    is_chat: bool,
    coarse_stage_fraction: float,
) -> tuple[bytes, int]:
    """Encode coarse-to-fine stages into sibling CCA3 enclosures and compute exact Bricken-beam prompt_byte_cut."""
    wire = cca_header.tokenize_stages(kind_tag, meta, stages)
    if not is_chat:
        return wire, 0
    forest = cca_header.detokenize(wire)
    # Enclosures: 0=root container, 1..S = sibling stage enclosures (stage 0..S-1)
    n_stages = len(stages)
    enclosures = forest.enclosures
    if len(enclosures) <= 2 or n_stages < 2:
        return wire, 0
    coarse_stages = max(1, min(n_stages - 1, int(round(n_stages * coarse_stage_fraction))))
    fine_enc_idx = 1 + coarse_stages
    if fine_enc_idx < len(enclosures):
        return wire, int(enclosures[fine_enc_idx].wire_lo)
    return wire, 0


# ---------------------------------------------------------------------------
# 4. MultimodalSpeedrunSampler
# ---------------------------------------------------------------------------

class MultimodalSpeedrunSampler:
    """Thread-safe O(1) sampler over all 8 real local Webtext + Multimodal Media sources."""

    def __init__(
        self,
        cfg: CurriculumConfig,
        *,
        repo_root: Path = REPO_ROOT,
        fetch_su_if_missing: bool = True,
    ) -> None:
        self.cfg = cfg
        self.repo_root = repo_root
        self._sources_by_name: dict[str, SourceConfig] = {s.name: s for s in cfg.sources}
        self._weights = {chat: cfg.source_weights(chat) for chat in (False, True)}
        self._offsets: dict[Path, dict[str, array]] = {}
        self._duration_cache: dict[str, float] = {}
        self._duration_lock = threading.Lock()

        # Partition media file lists deterministically by sha256(path) % holdout_mod == 0
        self._media_videos: dict[str, dict[str, tuple[str, ...]]] = {}
        self._still_origins: dict[str, str] = {}
        self._media_stills: dict[str, dict[str, tuple[str, ...]]] = {}
        self._opus_tiles: dict[str, dict[str, tuple[_OpusTileRef, ...]]] = {}
        self._opus_blob_paths: dict[str, Path] = {}

        for src in cfg.sources:
            match src.kind:
                case "su_text":
                    if fetch_su_if_missing:
                        ensure_su_text_cache(src, repo_root=repo_root, holdout_mod=cfg.holdout_mod)
                    path = _resolve_repo_path(src.cache_index, repo_root)
                case "media":
                    self._init_media_partitions(src)
                    continue
                case _:
                    path = Path(src.index_tsv).expanduser()
            self._offsets[path] = _index_offsets(path)

    def _sample_tsv_line_o1(self, path: Path, split: str, rng: random.Random) -> list[str]:
        offset = rng.choice(self._offsets[path][split])
        with path.open("rb") as f:
            f.seek(offset)
            return f.readline().decode("utf-8").rstrip("\r\n").split("\t")

    def _partition_paths(self, paths: list[str]) -> dict[str, tuple[str, ...]]:
        unique = sorted(set(p for p in paths if os.path.isfile(p)))
        train: list[str] = []
        holdout: list[str] = []
        for p in unique:
            if _path_is_holdout(p, self.cfg.holdout_mod):
                holdout.append(p)
            else:
                train.append(p)
        if len(unique) >= 2 and not holdout:
            pick = min(unique, key=lambda s: hashlib.sha256(s.encode("utf-8")).digest())
            holdout.append(pick)
            train.remove(pick)
        elif len(unique) >= 2 and not train:
            pick = max(unique, key=lambda s: hashlib.sha256(s.encode("utf-8")).digest())
            train.append(pick)
            holdout.remove(pick)
        return {"train": tuple(train), "holdout": tuple(holdout)}

    def _init_media_partitions(self, src: SourceConfig) -> None:
        vids: list[str] = []
        for pat in src.video_globs:
            vids.extend(glob.glob(os.path.expanduser(pat)))
        self._media_videos[src.name] = self._partition_paths(vids)

        stills: list[str] = []
        for pat in src.stills_globs:
            stills.extend(glob.glob(os.path.expanduser(pat)))
        # A still or audio tile has the split of its source episode, including
        # the deterministic small-catalog correction made by _partition_paths.
        by_name = {
            Path(path).name: split
            for split, paths in self._media_videos[src.name].items() for path in paths
        }
        if src.stills_manifest:
            manifest_path = _resolve_repo_path(src.stills_manifest, self.repo_root)
            members = json.loads(manifest_path.read_text(encoding="utf-8"))["members"]
            origins = {str(manifest_path.parent / m["path"]): m["provenance"]["media_name"] for m in members}
            self._still_origins.update(origins)
            self._media_stills[src.name] = {
                split: tuple(p for p in sorted(set(stills)) if by_name[origins[p]] == split)
                for split in ("train", "holdout")
            }
        else:
            self._media_stills[src.name] = self._partition_paths(stills)

        if src.opus_donor_dir:
            odir = Path(src.opus_donor_dir).expanduser()
            manifest_p = odir / "opus_donor_manifest.json"
            blob_p = odir / "opus_donor_packets.bin"
            if manifest_p.is_file() and blob_p.is_file():
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                t_train: list[_OpusTileRef] = []
                t_holdout: list[_OpusTileRef] = []
                for t in manifest.get("tiles", []):
                    ref = _OpusTileRef(
                        tile_id=int(t["tile_identity"]),
                        media_index=int(t["source_media_index"]),
                        byte_offset=int(t["container_byte_offset"]),
                        byte_length=int(t["container_byte_length"]),
                    )
                    media_name = src.opus_media_names[ref.media_index]
                    (t_holdout if by_name[media_name] == "holdout" else t_train).append(ref)
                self._opus_tiles[src.name] = {"train": tuple(t_train), "holdout": tuple(t_holdout)}
                self._opus_blob_paths[src.name] = blob_p

    def _get_video_duration(self, path: str) -> float:
        with self._duration_lock:
            cached = self._duration_cache.get(path)
        if cached is not None:
            return cached
        dur = 600.0
        try:
            proc = subprocess.run(
                [
                    self.cfg.binaries.ffprobe,
                    "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=nw=1:nk=1",
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip().splitlines()[0])
                if val > 5.0:
                    dur = val
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        with self._duration_lock:
            self._duration_cache[path] = dur
        return dur

    # --- Webtext Source Samplers (all strictly O(1)) ---

    def _sample_su_text(self, src: SourceConfig, split: str, rng: random.Random, is_chat: bool) -> SampledDocument:
        jsonl_path = _resolve_repo_path(src.cache_jsonl, self.repo_root)
        index_path = _resolve_repo_path(src.cache_index, self.repo_root)
        parts = self._sample_tsv_line_o1(index_path, split, rng)
        doc_id, _api, _clen, off_s, blen_s = parts[1], parts[2], parts[3], parts[4], parts[5]
        rec = _read_jsonl_record_o1(jsonl_path, int(off_s), int(blen_s))
        title = str(rec.get("title") or doc_id)
        text = str(rec.get("text") or "")
        sections = rec.get("sections") or []

        if is_chat:
            if sections:
                heading, body = rng.choice(sections)
                prompt = f"User: In Steven Universe, explain the section '{heading}' of the article '{title}'.\nAssistant: "
                response = _slice_text_window(str(body), rng, self.cfg.max_doc_bytes // 2)
            else:
                excerpt = _slice_text_window(text, rng, self.cfg.max_doc_bytes // 2)
                prompt = f"User: Summarize the Steven Universe lore and facts for '{title}'.\nAssistant: "
                response = excerpt
            wire, raw_n, cut = _encode_chat_pair_cca3(prompt, response)
            return SampledDocument(
                doc_id=f"{doc_id}:chat:{rng.randrange(1 << 24):06x}",
                external_doc_id=doc_id,
                src_id=src.src_id,
                source=src.name,
                modality="chat",
                split=split,
                wire=wire,
                raw_bytes=raw_n,
                is_chat=True,
                prompt_byte_cut=cut,
            )

        body = _slice_text_window(f"# {title}\n\n{text}", rng, self.cfg.max_doc_bytes)
        raw_b = body.encode("utf-8", errors="replace")
        wire = cca_header.tokenize(raw_b, kind_tag=FOURCC_TEXT)
        return SampledDocument(
            doc_id=f"{doc_id}:{rng.randrange(1 << 24):06x}",
            external_doc_id=doc_id,
            src_id=src.src_id,
            source=src.name,
            modality="text",
            split=split,
            wire=wire,
            raw_bytes=len(raw_b),
            is_chat=False,
            prompt_byte_cut=0,
        )

    def _read_gamefaqs_member(self, src: SourceConfig, gen: str, member_path: str) -> bytes:
        extracted_file = Path(src.extracted_root).expanduser() / member_path
        if extracted_file.is_file():
            return extracted_file.read_bytes()
        # Fallback: O(1) targeted single-member extraction from the matching .7z archive via 7zz
        gen_num = re.sub(r"[^0-9]", "", gen) or "1"
        archive_path = Path(src.archive_dir).expanduser() / src.archive_pattern.format(gen=gen_num)
        proc = subprocess.run(
            [self.cfg.binaries.sevenzip, "e", "-so", str(archive_path), member_path],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
        raise RuntimeError(f"Failed to read GameFAQs member {member_path} from {extracted_file} or {archive_path}")

    def _sample_gamefaqs(self, src: SourceConfig, split: str, rng: random.Random, is_chat: bool) -> SampledDocument:
        index_path = Path(src.index_tsv).expanduser()
        parts = self._sample_tsv_line_o1(index_path, split, rng)
        gen, plat, game_slug, _sz, rel = parts[1], parts[2], parts[3], parts[4], parts[5]
        raw_text = self._read_gamefaqs_member(src, gen, rel).decode("utf-8", errors="ignore")
        raw_text = re.sub(r"\r\n?", "\n", raw_text)
        raw_text = re.sub(r"\n{4,}", "\n\n\n", raw_text).strip()
        game_title = _pretty_game(game_slug)
        plat_label = plat.upper() if len(plat) <= 4 else plat.replace("-", " ").title()
        faq_stem = Path(rel).stem

        if is_chat:
            headings = _extract_guide_headings(raw_text)
            valid = [(pos, h) for pos, h in headings if pos + 200 < len(raw_text)]
            if valid:
                pos, heading = rng.choice(valid)
                after = raw_text[pos : pos + self.cfg.max_doc_bytes // 2].strip()
                prompt = f"User: For the game {game_title} ({plat_label}), walk me through the '{heading}' section.\nAssistant: "
                response = _slice_text_window(after, rng, self.cfg.max_doc_bytes // 2)
            else:
                window = _slice_text_window(raw_text, rng, self.cfg.max_doc_bytes)
                cut_pt = min(max(1, len(window) // 3), len(window) - 1)
                prompt = f"User: Continue this {game_title} ({plat_label}) GameFAQs guide:\n\n{window[:cut_pt]}\nAssistant: "
                response = window[cut_pt:].strip() or window[cut_pt:]
            wire, raw_n, cut = _encode_chat_pair_cca3(prompt, response)
            return SampledDocument(
                doc_id=f"gfaqs:{plat}:{faq_stem}:chat:{rng.randrange(1 << 24):06x}",
                external_doc_id=rel,
                src_id=src.src_id,
                source=src.name,
                modality="chat",
                split=split,
                wire=wire,
                raw_bytes=raw_n,
                is_chat=True,
                prompt_byte_cut=cut,
            )

        body = _slice_text_window(f"=== {game_title} ({plat_label}) ===\n\n{raw_text}", rng, self.cfg.max_doc_bytes)
        raw_b = body.encode("utf-8", errors="replace")
        wire = cca_header.tokenize(raw_b, kind_tag=FOURCC_TEXT)
        return SampledDocument(
            doc_id=f"gfaqs:{plat}:{faq_stem}:{rng.randrange(1 << 24):06x}",
            external_doc_id=rel,
            src_id=src.src_id,
            source=src.name,
            modality="text",
            split=split,
            wire=wire,
            raw_bytes=len(raw_b),
            is_chat=False,
            prompt_byte_cut=0,
        )

    def _sample_wikipedia(self, src: SourceConfig, split: str, rng: random.Random, is_chat: bool) -> SampledDocument:
        index_path = Path(src.index_tsv).expanduser()
        jsonl_path = Path(src.jsonl_path).expanduser()
        parts = self._sample_tsv_line_o1(index_path, split, rng)
        cid, _nu, _clen, off_s, blen_s = parts[1], parts[2], parts[3], parts[4], parts[5]
        rec = _read_jsonl_record_o1(jsonl_path, int(off_s), int(blen_s))
        title = str(rec.get("article_title") or f"AfD #{cid}")
        utts = rec.get("utterances") or []

        formatted: list[str] = []
        spk_map: dict[str, str] = {}
        for i, u in enumerate(utts[:32]):
            raw_spk = str(u.get("speaker") or f"anon_{i}")
            if raw_spk not in spk_map:
                spk_map[raw_spk] = f"Editor-{len(spk_map) + 1}"
            role = (u.get("type") or "comment").title()
            body = re.sub(r"\s+", " ", str(u.get("text") or "").strip())
            if body:
                formatted.append(f"[{i + 1}] {spk_map[raw_spk]} ({role}): {body[:1400]}")

        if is_chat:
            outcome = str(rec.get("outcome_label") or "").strip()
            rationale = str(rec.get("outcome_rationale") or "").strip()
            if len(formatted) >= 2:
                split_idx = max(1, min(len(formatted) - 1, len(formatted) // 2))
                prompt_lines = "\n\n".join(formatted[:split_idx])
                resp_lines = "\n\n".join(formatted[split_idx:])
                verdict = f"\n\nClosing verdict: {outcome}." if outcome else ""
                if outcome and rationale:
                    verdict += f" {rationale[:600]}"
                instruction = "Provide the deliberation and closing verdict." if outcome else "Continue the deliberation."
                excerpt = _slice_text_window(prompt_lines, rng, self.cfg.max_doc_bytes // 2)
                prompt = f"User: Wikipedia Articles for Deletion nomination for '{title}':\n\n{excerpt}\n\n{instruction}\nAssistant: "
                budget = self.cfg.max_doc_bytes // 2 - len(verdict.encode())
                response = _slice_text_window(resp_lines, rng, max(1, budget)) + verdict
            else:
                doc_text = f"=== Wikipedia AfD: {title} ===\n\n" + "\n\n".join(formatted)
                if outcome:
                    doc_text += f"\n\nClosing verdict: {outcome}."
                    if rationale:
                        doc_text += f" {rationale[:600]}"
                window = _slice_text_window(doc_text, rng, self.cfg.max_doc_bytes)
                if len(window) > 1:
                    cut_pt = min(max(1, len(window) // 3), len(window) - 1)
                    prompt = f"User: Continue this Wikipedia Articles for Deletion discussion for '{title}':\n\n{window[:cut_pt]}\nAssistant: "
                    response = window[cut_pt:].strip() or window[cut_pt:]
                else:
                    prompt = f"User: Discuss the Wikipedia Articles for Deletion nomination for '{title}'.\nAssistant: "
                    response = window or title
            wire, raw_n, cut = _encode_chat_pair_cca3(prompt, response)
            return SampledDocument(
                doc_id=f"wp_afd:{cid}:chat:{rng.randrange(1 << 24):06x}",
                external_doc_id=cid,
                src_id=src.src_id,
                source=src.name,
                modality="chat",
                split=split,
                wire=wire,
                raw_bytes=raw_n,
                is_chat=True,
                prompt_byte_cut=cut,
            )

        doc_text = f"=== Wikipedia AfD: {title} ===\n\n" + "\n\n".join(formatted)
        body = _slice_text_window(doc_text, rng, self.cfg.max_doc_bytes)
        raw_b = body.encode("utf-8", errors="replace")
        wire = cca_header.tokenize(raw_b, kind_tag=FOURCC_TEXT)
        return SampledDocument(
            doc_id=f"wp_afd:{cid}:{rng.randrange(1 << 24):06x}",
            external_doc_id=cid,
            src_id=src.src_id,
            source=src.name,
            modality="text",
            split=split,
            wire=wire,
            raw_bytes=len(raw_b),
            is_chat=False,
            prompt_byte_cut=0,
        )

    def _sample_reddit(self, src: SourceConfig, split: str, rng: random.Random, is_chat: bool) -> SampledDocument:
        index_path = Path(src.index_tsv).expanduser()
        jsonl_path = Path(src.jsonl_path).expanduser()
        parts = self._sample_tsv_line_o1(index_path, split, rng)
        sr, lid, off_s, blen_s = parts[1], parts[2], parts[6], parts[7]
        rec = _read_jsonl_record_o1(jsonl_path, int(off_s), int(blen_s))
        sub = rec.get("submission") or {}
        comms = rec.get("comments") or []
        title = str(sub.get("title") or f"(submission {lid})")
        selftext = str(sub.get("selftext") or "").strip()
        if selftext in ("[deleted]", "[removed]"):
            selftext = ""

        by_full_id: dict[str, dict] = {f"t1_{c['id']}": c for c in comms if c.get("id")}
        valid_comms = [
            c for c in comms
            if str(c.get("body") or "").strip() not in ("", "[deleted]", "[removed]")
        ]

        if is_chat:
            if valid_comms:
                reply_c = rng.choice(valid_comms)
                parent_id = str(reply_c.get("parent_id") or "")
                parent_c = by_full_id.get(parent_id)
                prompt_parts = [f"User: r/{sr} | Post: {title}"]
                if selftext:
                    prompt_parts.append(selftext[:2400])
                if parent_c is not None:
                    pbody = str(parent_c.get("body") or "").strip()[:1600]
                    prompt_parts.append(f"Parent comment (u/{parent_c.get('author') or 'anon'}): {pbody}")
                prompt = "\n\n".join(prompt_parts) + "\nAssistant: "
                response = str(reply_c.get("body") or "").strip()[: self.cfg.max_doc_bytes // 2]
            else:
                window = _slice_text_window(selftext or title, rng, self.cfg.max_doc_bytes)
                subject = f" '{title}'" if selftext else ""
                if len(window) > 1:
                    cut_pt = min(max(1, len(window) // 3), len(window) - 1)
                    prompt = f"User: Continue this r/{sr} post{subject}:\n\n{window[:cut_pt]}\nAssistant: "
                    response = window[cut_pt:].strip() or window[cut_pt:]
                else:
                    prompt = f"User: Discuss this r/{sr} post titled '{title}'.\nAssistant: "
                    response = window or title
            wire, raw_n, cut = _encode_chat_pair_cca3(prompt, response)
            return SampledDocument(
                doc_id=f"reddit:{sr}:{lid}:chat:{rng.randrange(1 << 24):06x}",
                external_doc_id=lid,
                src_id=src.src_id,
                source=src.name,
                modality="chat",
                split=split,
                wire=wire,
                raw_bytes=raw_n,
                is_chat=True,
                prompt_byte_cut=cut,
            )

        lines = [f"=== r/{sr} | {title} ==="]
        if selftext:
            lines.append(selftext[:3000])
        for i, c in enumerate(valid_comms[:24]):
            body = re.sub(r"\s+", " ", str(c.get("body") or "").strip())
            lines.append(f"[c{i + 1}] u/{c.get('author') or 'anon'} (score {c.get('score', 0)}): {body[:1000]}")
        body = _slice_text_window("\n".join(lines), rng, self.cfg.max_doc_bytes)
        raw_b = body.encode("utf-8", errors="replace")
        wire = cca_header.tokenize(raw_b, kind_tag=FOURCC_TEXT)
        return SampledDocument(
            doc_id=f"reddit:{sr}:{lid}:{rng.randrange(1 << 24):06x}",
            external_doc_id=lid,
            src_id=src.src_id,
            source=src.name,
            modality="text",
            split=split,
            wire=wire,
            raw_bytes=len(raw_b),
            is_chat=False,
            prompt_byte_cut=0,
        )

    # --- Multimodal Media Samplers (Real ffmpeg O(1) seek + Haar lifting + CCA3) ---

    def _ffmpeg_extract_rgb_frames(self, video_path: str, ts_sec: float, n_frames: int) -> np.ndarray | None:
        sz = self.cfg.media_image_size
        cmd = [
            self.cfg.binaries.ffmpeg,
            "-nostdin",
            "-loglevel", "error",
            "-threads", "1",
            "-ss", f"{ts_sec:.3f}",
            "-i", video_path,
            "-an", "-sn",
            "-vframes", str(n_frames),
            "-fps_mode", "passthrough",
            "-vf", f"scale={sz}:{sz}:flags=bilinear",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        need = n_frames * sz * sz * 3
        if proc.returncode != 0 or len(proc.stdout) < need:
            return None
        return np.frombuffer(proc.stdout[:need], dtype=np.uint8).reshape(n_frames, sz, sz, 3)

    def _ffmpeg_extract_audio_pcm(self, video_path: str, ts_sec: float) -> np.ndarray | None:
        sr = self.cfg.media_audio_sr
        n_samp = self.cfg.media_audio_samples
        dur_sec = (n_samp / sr) + 0.08
        cmd = [
            self.cfg.binaries.ffmpeg,
            "-nostdin",
            "-loglevel", "error",
            "-threads", "1",
            "-ss", f"{ts_sec:.3f}",
            "-i", video_path,
            "-vn", "-sn",
            "-t", f"{dur_sec:.4f}",
            "-ac", "1",
            "-ar", str(sr),
            "-f", "s16le",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        need = n_samp * 2
        if proc.returncode != 0 or len(proc.stdout) < need:
            return None
        return np.frombuffer(proc.stdout[:need], dtype=np.int16)

    def _decode_opus_tile_pcm(self, blob_path: Path, ref: _OpusTileRef, rng: random.Random) -> np.ndarray | None:
        sr = self.cfg.media_audio_sr
        n_samp = self.cfg.media_audio_samples
        with blob_path.open("rb") as f:
            f.seek(ref.byte_offset)
            ogg_bytes = f.read(ref.byte_length)
        cmd = [
            self.cfg.binaries.ffmpeg,
            "-nostdin",
            "-loglevel", "error",
            "-threads", "1",
            "-i", "pipe:0",
            "-ac", "1",
            "-ar", str(sr),
            "-f", "s16le",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, input=ogg_bytes, capture_output=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        need = n_samp * 2
        if proc.returncode != 0 or len(proc.stdout) < need:
            return None
        pcm = np.frombuffer(proc.stdout, dtype=np.int16)
        if len(pcm) > n_samp:
            off = rng.randrange(len(pcm) - n_samp + 1)
            pcm = pcm[off : off + n_samp]
        return pcm[:n_samp]

    def _load_still_rgb(self, still_path: str) -> np.ndarray | None:
        sz = self.cfg.media_image_size
        try:
            from PIL import Image
            with Image.open(still_path) as im:
                rgb = im.convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR)
                return np.asarray(rgb, dtype=np.uint8)
        except Exception:
            frames = self._ffmpeg_extract_rgb_frames(still_path, 0.0, 1)
            return frames[0] if frames is not None else None

    def _sample_media(
        self,
        src: SourceConfig,
        split: str,
        rng: random.Random,
        is_chat: bool,
        forced_modality: str | None = None,
    ) -> SampledDocument:
        vids = self._media_videos.get(src.name, {}).get(split, ())
        stills = self._media_stills.get(src.name, {}).get(split, ())
        opus_tiles = self._opus_tiles.get(src.name, {}).get(split, ())
        if not vids and not stills and not opus_tiles:
            raise RuntimeError(f"No media files found for source={src.name} split={split}")

        modality = forced_modality or rng.choice(src.modalities or ("image", "motion", "audio"))
        sz = self.cfg.media_image_size

        for _ in range(32):
            match modality:
                case "image":
                    rgb: np.ndarray | None = None
                    origin_tag = ""
                    if stills and (not vids or rng.random() < 0.35):
                        sp = rng.choice(stills)
                        rgb = self._load_still_rgb(sp)
                        origin_tag = Path(sp).stem
                        origin = self._still_origins.get(sp, Path(sp).name)
                    elif vids:
                        vp = rng.choice(vids)
                        dur = self._get_video_duration(vp)
                        ts = rng.uniform(0.05 * dur, max(0.06 * dur, 0.92 * dur))
                        frames = self._ffmpeg_extract_rgb_frames(vp, ts, 1)
                        if frames is not None:
                            rgb = frames[0]
                            origin_tag = f"{Path(vp).stem}@{ts:.1f}s"
                            origin = Path(vp).name
                    if rgb is None:
                        continue
                    stages = haar2d_int_lifting_stages(
                        rgb,
                        levels=self.cfg.media_image_haar_levels,
                        quant_shift=self.cfg.media_image_quant_shift,
                        deadzone=0,
                    )
                    if self.cfg.require_nonempty_media and not any(stage.any() for stage in stages):
                        continue
                    use_bp = (not is_chat) and (rng.random() < self.cfg.image_bitplane_prob)
                    meta = _IMG_META_STRUCT.pack(
                        sz, sz, 3, len(stages) - 1, self.cfg.media_image_quant_shift, 1 if use_bp else 0
                    )
                    if use_bp:
                        wire = cca_header.tokenize_stages(
                            FOURCC_IMG2, meta, stages, progressive_bitplanes=True,
                        )
                        cut = 0
                    else:
                        wire, cut = _encode_stages_with_beam_cut(
                            FOURCC_IMG2,
                            meta,
                            stages,
                            is_chat=is_chat,
                            coarse_stage_fraction=self.cfg.coarse_stage_fraction,
                        )
                    return SampledDocument(
                        doc_id=f"{src.name}:img:{origin_tag}:{rng.randrange(1 << 20):05x}",
                        external_doc_id=origin,
                        src_id=src.src_id,
                        source=src.name,
                        modality="image",
                        split=split,
                        wire=wire,
                        raw_bytes=int(rgb.nbytes),
                        is_chat=is_chat,
                        prompt_byte_cut=cut,
                    )

                case "motion":
                    if not vids:
                        raise RuntimeError(f"No videos for motion in {src.name} {split}")
                    vp = rng.choice(vids)
                    dur = self._get_video_duration(vp)
                    ts = rng.uniform(0.05 * dur, max(0.06 * dur, 0.92 * dur))
                    frames = self._ffmpeg_extract_rgb_frames(vp, ts, 2)
                    if frames is None:
                        continue
                    delta = frames[1].astype(np.int64) - frames[0].astype(np.int64)
                    stages = haar2d_int_lifting_stages(
                        delta,
                        levels=self.cfg.media_image_haar_levels,
                        quant_shift=self.cfg.media_motion_quant_shift,
                        deadzone=self.cfg.media_motion_deadzone,
                    )
                    if self.cfg.require_nonempty_media and not any(stage.any() for stage in stages):
                        continue
                    meta = _IMG_META_STRUCT.pack(
                        sz, sz, 3, len(stages) - 1, self.cfg.media_motion_quant_shift, 2
                    )
                    wire, cut = _encode_stages_with_beam_cut(
                        FOURCC_MOT2,
                        meta,
                        stages,
                        is_chat=is_chat,
                        coarse_stage_fraction=self.cfg.coarse_stage_fraction,
                    )
                    return SampledDocument(
                        doc_id=f"{src.name}:mot:{Path(vp).stem}@{ts:.1f}s:{rng.randrange(1 << 20):05x}",
                        external_doc_id=Path(vp).name,
                        src_id=src.src_id,
                        source=src.name,
                        modality="motion",
                        split=split,
                        wire=wire,
                        # Rate denominator is one RGB24 target frame. The first
                        # frame is acquisition context for a difference only.
                        raw_bytes=int(frames[1].nbytes),
                        is_chat=is_chat,
                        prompt_byte_cut=cut,
                    )

                case "audio":
                    pcm: np.ndarray | None = None
                    origin_tag = ""
                    if opus_tiles and (not vids or rng.random() < 0.45):
                        ref = rng.choice(opus_tiles)
                        pcm = self._decode_opus_tile_pcm(self._opus_blob_paths[src.name], ref, rng)
                        origin_tag = f"opus_tile_{ref.tile_id}"
                        origin = src.opus_media_names[ref.media_index]
                    elif vids:
                        vp = rng.choice(vids)
                        dur = self._get_video_duration(vp)
                        ts = rng.uniform(0.05 * dur, max(0.06 * dur, 0.92 * dur))
                        pcm = self._ffmpeg_extract_audio_pcm(vp, ts)
                        origin_tag = f"{Path(vp).stem}@{ts:.1f}s"
                        origin = Path(vp).name
                    if pcm is None:
                        continue
                    stages = haar1d_int_lifting_stages(
                        pcm,
                        levels=self.cfg.media_audio_haar_levels,
                        quant_shift=self.cfg.media_audio_quant_shift,
                        deadzone=self.cfg.media_audio_deadzone,
                    )
                    if self.cfg.require_nonempty_media and not any(stage.any() for stage in stages):
                        continue
                    meta = _AUD_META_STRUCT.pack(
                        self.cfg.media_audio_sr,
                        int(pcm.shape[0]),
                        1,
                        len(stages) - 1,
                        self.cfg.media_audio_quant_shift,
                    )
                    wire, cut = _encode_stages_with_beam_cut(
                        FOURCC_AUD1,
                        meta,
                        stages,
                        is_chat=is_chat,
                        coarse_stage_fraction=self.cfg.coarse_stage_fraction,
                    )
                    return SampledDocument(
                        doc_id=f"{src.name}:aud:{origin_tag}:{rng.randrange(1 << 20):05x}",
                        external_doc_id=origin,
                        src_id=src.src_id,
                        source=src.name,
                        modality="audio",
                        split=split,
                        wire=wire,
                        raw_bytes=int(pcm.nbytes),
                        is_chat=is_chat,
                        prompt_byte_cut=cut,
                    )

                case other:
                    raise ValueError(f"Unsupported media modality: {other!r}")

        raise RuntimeError(f"Failed to sample media modality={modality} from {src.name} split={split} after retries")

    def _pick_source(self, rng: random.Random, is_chat: bool) -> SourceConfig:
        weights = self._weights[is_chat]
        name = rng.choices(tuple(weights), weights=tuple(weights.values()))[0]
        return self._sources_by_name[name]

    def sample_one(
        self,
        split: str,
        *,
        seed: int | None = None,
        index: int = 0,
        is_chat: bool = False,
        source_name: str | None = None,
        forced_modality: str | None = None,
    ) -> SampledDocument:
        """Draw one heterogeneous document in O(1) time from the 8-source curriculum."""
        if split not in ("train", "holdout"):
            raise ValueError(f"split must be 'train' or 'holdout', got {split!r}")
        base_seed = self.cfg.seed if seed is None else seed
        rng = _derive_rng(base_seed, split, int(is_chat), index, source_name or "mix", forced_modality or "any")
        src = self._sources_by_name[source_name] if source_name is not None else self._pick_source(rng, is_chat)

        if src.kind == "media":
            return self._sample_media(src, split, rng, is_chat, forced_modality=forced_modality)
        for _ in range(32):
            match src.kind:
                case "su_text":
                    doc = self._sample_su_text(src, split, rng, is_chat)
                case "gamefaqs":
                    doc = self._sample_gamefaqs(src, split, rng, is_chat)
                case "wikipedia":
                    doc = self._sample_wikipedia(src, split, rng, is_chat)
                case "reddit":
                    doc = self._sample_reddit(src, split, rng, is_chat)
                case other:
                    raise ValueError(f"Unsupported source kind: {other!r}")
            if self.cfg.min_doc_bytes <= doc.raw_bytes <= self.cfg.max_doc_bytes:
                return doc
        raise RuntimeError(f"No document within configured byte limits for {src.name} {split}")

    def sample_batch(
        self,
        split: str,
        count: int,
        *,
        seed: int | None = None,
        start_index: int = 0,
        is_chat: bool = False,
        source_name: str | None = None,
        workers: int = 4,
    ) -> list[SampledDocument]:
        """Sample `count` heterogeneous documents in parallel via ThreadPoolExecutor."""
        if workers <= 1 or count <= 1:
            return [
                self.sample_one(split, seed=seed, index=start_index + i, is_chat=is_chat, source_name=source_name)
                for i in range(count)
            ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    self.sample_one,
                    split,
                    seed=seed,
                    index=start_index + i,
                    is_chat=is_chat,
                    source_name=source_name,
                )
                for i in range(count)
            ]
            return [f.result() for f in futs]


__all__ = (
    "BinaryPaths",
    "CurriculumConfig",
    "DEFAULT_CURRICULUM_PATH",
    "FOURCC_AUD1",
    "FOURCC_CHAT",
    "FOURCC_IMG2",
    "FOURCC_MOT2",
    "FOURCC_PRMT",
    "FOURCC_RESP",
    "FOURCC_TEXT",
    "MODALITY_ORDER",
    "MultimodalSpeedrunSampler",
    "SOURCE_ORDER",
    "SampledDocument",
    "SourceConfig",
    "ensure_su_text_cache",
    "fourcc",
    "haar1d_int_lifting_stages",
    "haar2d_int_lifting_stages",
    "load_curriculum_config",
)
