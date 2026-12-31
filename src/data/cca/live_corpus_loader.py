"""Stateless ordinal curriculum draws, unified-memory SlabDB views, and async rank-strided CCA3 training batches."""
from __future__ import annotations

from array import array
from bisect import bisect_right
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from functools import cached_property
import glob
from itertools import accumulate, count, islice
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from threading import Lock
import tomllib
from typing import NamedTuple
import weakref

import torch

from src.artifact_publication import bytes_sha256, canonical_json_dumps
from src.literal_json import literal_json_loads

from ..audio_opus_donor import transcode_opus_perceptual_reference_pcm
from ..ccctok import (
    ByteRoot,
    CCA3_MAGIC,
    DeclaredClosure,
    FieldRoot,
    build_closure_prologue,
    encode_closure,
    tokenize,
)
from ..header import clodtok
from ..source_sampling import SPLITMIX64_GAMMA, mix_uint64_scalar
from .corpus_stores import (
    FileSlice,
    FolderSource,
    IndexedCorpusSource,
    MemoryDBSource,
    OctetRecord,
    ParquetSource,
    SourceSpec,
    collect_source_records,
    encode_parquet_columns,
    iter_uhc_pack_slices,
    iter_zip_stream_slices,
    load_uhc_story_index,
    load_uhc_views_and_assets,
    opus_manifest_rows,
    raster_manifest_rows,
    resolve_store_path,
    retokenize_asset_pack,
    retokenize_homestuck_mspa,
    retokenize_muxed_slice_stream,
    retokenize_slice_stream,
    retokenize_zip_stream,
    run_retokenize_cli,
    source_records,
)
from .fused_views import encode_wires_batch_fused
from .slab_db import (
    AsyncIteratorPrefetcher,
    CorpusSlab,
    ROW_TOKENS_READY,
    TokenizedSpan,
    _cached_ro_fd,
    fast_closure_prefix_budget_bytes,
    fast_closure_prompt_byte_cut,
    iter_packed_tensor_windows,
    tensor_u16_as_array,
)
from .source_codecs import (
    FOURCC_TEXT,
    MuxReencodeConfig,
    REPO_ROOT,
    mux_reencode_octets,
    opus_reference_transcode_pcm,
    pcm_to_chirplet_roots,
)

DEFAULT_CURRICULUM_PATH = REPO_ROOT / "configs/data/multimodal_speedrun_curriculum.toml"
DEFAULT_VOCAB_DIR = REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/ccctok-clodtok"
MODALITY_ORDER: tuple[str, ...] = ("text", "chat", "image", "motion", "audio")
_MASK = (1 << 64) - 1
_HEADING_UNDERLINE_RE = re.compile(r"^[\s=\-*~#_+]{4,}$")
_HEADING_PREFIX_RE = re.compile(r"^(?:[0-9IVX]+(?:\.[0-9a-zA-Z]+)*[\.\)\s]+|\[[^\]]{2,32}\]\s*|Section\s+\w+[:.\-\s]+)(.{3,70})$")


def _u16_array(raw: bytes) -> array:
    arr = array("H")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def splitmix64(counter: int) -> int:
    return mix_uint64_scalar(counter)


def choose(counter: int, extent: int) -> int:
    if not 0 < extent <= 1 << 64:
        raise ValueError("Expected a nonempty uint64 range")
    threshold = (1 << 64) % extent
    while True:
        product = splitmix64(counter) * extent
        if (product & _MASK) >= threshold:
            return product >> 64
        counter += SPLITMIX64_GAMMA


def _parent_split(name: str, modulus: int) -> str:
    key = int.from_bytes(bytes.fromhex(bytes_sha256(name.encode())[:16]), "little")
    return "holdout" if splitmix64(key) % modulus == 0 else "train"


class BinaryPaths(NamedTuple):
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    sevenzip: str = "7zz"


class CorpusConfig(NamedTuple):
    title: str
    sources: tuple[SourceSpec, ...]
    base_dir: Path
    vocab_raw: dict[str, object]
    input_sha256: str
    binaries: BinaryPaths = BinaryPaths()
    name: str = "open"
    seed: int = 0
    webtext_weight: float = 1.0
    multimodal_weight: float = 1.0
    webtext_chat_weight: float = 1.0
    multimodal_beam_weight: float = 1.0
    holdout_mod: int = 10
    max_doc_bytes: int = 12288
    min_doc_bytes: int = 1
    media_image_size: int = 64
    media_audio_sr: int = 16000
    media_audio_samples: int = 4096
    media_image_quant_shift: int = 2
    media_motion_quant_shift: int = 1
    media_motion_deadzone: int = 2
    media_audio_quant_shift: int = 5
    media_audio_deadzone: int = 1
    coarse_stage_fraction: float = 0.5
    require_nonempty_media: bool = False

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
    parent_id: str
    src_id: int
    source: str
    modality: str
    wire: bytes
    raw_bytes: int
    is_chat: bool
    prompt_byte_cut: int


class LiveDocument(NamedTuple):
    ordinal: int
    source: str
    modality: str
    parent_id: str
    ids_u16: array
    scopes_u16: array
    loss_mask_u8: array
    src_id: int
    raw_bytes: int
    prompt_tok_len: int
    is_chat: bool


class PackedBatch(NamedTuple):
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    scopes: torch.Tensor
    doc_ids: torch.Tensor | None
    loss_mask: torch.Tensor
    valid_tokens: int
    raw_bytes: float


def _spec(values: dict) -> SourceSpec:
    fields = values.copy()
    for key in ("modalities", "select", "paths", "ingest_sources", "video_globs", "opus_media_names"):
        if key in fields and isinstance(fields[key], (str, list)):
            fields[key] = (fields[key],) if isinstance(fields[key], str) else tuple(fields[key])
    match fields["kind"]:
        case "folder":
            return FolderSource(**fields)
        case "parquet":
            return ParquetSource(**fields)
        case "memory_db":
            return MemoryDBSource(**fields)
        case "sectioned_articles" | "archived_guides" | "deletion_debates" | "threaded_posts" | "media" | "homestuck_pages" as kind:
            is_med = kind in ("media", "homestuck_pages")
            fields.setdefault("src_id", -1)
            fields.setdefault("arm", "multimodal" if is_med else "webtext")
            default_mods = (
                ("page_ocr", "chat", "image", "text")
                if kind == "homestuck_pages"
                else (("image", "motion", "audio") if is_med else ("text", "chat"))
            )
            fields.setdefault("modalities", default_mods)
            fields.setdefault("weight", 1.0)
            return IndexedCorpusSource(**fields)
        case other:
            raise ValueError(f"Unsupported source kind {other!r}")


def bind_sources(specs, base_dir: Path) -> tuple[SourceSpec, ...]:
    used = {s.src_id for s in specs if s.src_id >= 0}
    if len(used) != sum(s.src_id >= 0 for s in specs) or len({s.name for s in specs}) != len(specs):
        raise ValueError("Corpus source names and IDs must be unique")
    available = (i for i in range(len(specs)) if i not in used)
    result = []
    for src in specs:
        if src.src_id < 0:
            src = src._replace(src_id=next(available))
        if isinstance(src, IndexedCorpusSource):
            paths = {
                k: str(resolve_store_path(base_dir, v))
                for k, v in src._asdict().items()
                if k in ("index_tsv", "jsonl_path", "archive_dir", "opus_donor_dir", "stills_manifest") and v
            }
            src = src._replace(**paths, video_globs=tuple(str(base_dir / Path(p).expanduser()) for p in src.video_globs))
        result.append(src)
    return tuple(result)


def load_corpus_config(path_or_text, *, is_text=False, base_dir=None) -> CorpusConfig:
    path = None if is_text else Path(path_or_text).expanduser().resolve()
    raw = path_or_text.encode() if is_text else path.read_bytes()
    data = tomllib.loads(raw.decode())
    base = Path(base_dir or (path.parent if path else Path.cwd())).expanduser().resolve()
    sources = bind_sources(tuple(map(_spec, data.get("sources", ()))), base)
    digest_input = raw + str(base).encode() if (is_text or base_dir is not None) else raw
    curr_kw = {k: v for k, v in {**data.get("curriculum", {}), **data.get("chat_curriculum", {})}.items() if k in CorpusConfig._fields}
    return CorpusConfig(
        data.get("title", path.stem if path else "toml"), sources, base,
        clodtok.VocabTrainConfig(**data.get("vocab", {}))._asdict(),
        bytes_sha256(digest_input), BinaryPaths(**data.get("binaries", {})), **curr_kw,
    )


def extend_config(cfg, extra_sources):
    if not extra_sources:
        return cfg
    extras = tuple(_spec(dict(s)) if isinstance(s, Mapping) else s for s in extra_sources)
    sources = bind_sources(cfg.sources + extras, cfg.base_dir)
    ser = tuple(tuple(str(v) if isinstance(v, Path) else v for v in s) for s in sources)
    digest = bytes_sha256(bytes.fromhex(cfg.input_sha256) + canonical_json_dumps((str(cfg.base_dir), ser)).encode())
    return cfg._replace(sources=sources, input_sha256=digest)


def _sample_tsv_line_o1(path: Path, split: str | None, counter: int) -> list[str]:
    fd = _cached_ro_fd(path)
    st_sz = os.fstat(fd).st_size
    slots = (st_sz + 7) // 8
    prefix_tag = (split.encode() + b"\t") if split is not None else None
    for attempt in range(65536):
        start = 8 * choose(counter + attempt, slots)
        if start:
            prefix = os.pread(fd, 8, start - 1)
            nl_i = prefix.find(b"\n")
            if nl_i < 0:
                continue
            start += nl_i
        buf = os.pread(fd, min(4096, max(0, st_sz - start)), start)
        if not buf:
            continue
        end_nl = buf.find(b"\n")
        line = buf[:end_nl] if end_nl >= 0 else buf
        if line and (prefix_tag is None or line.startswith(prefix_tag)):
            return line.decode(errors="replace").rstrip("\r\n").split("\t")
    raise ValueError(f"No {split} row found in {path}")


def _read_jsonl_record_o1(jsonl_path: Path, byte_offset: int, byte_len: int) -> dict:
    fd = _cached_ro_fd(jsonl_path)
    return literal_json_loads(os.pread(fd, byte_len, byte_offset).decode("utf-8", errors="replace"))


def _pretty_game(slug: str) -> str:
    parts = slug.strip("-").split("-", 1)
    raw = parts[1] if len(parts) == 2 and parts[0].isdigit() else slug
    return " ".join(w.capitalize() for w in raw.replace("-", " ").split()).strip() or slug


def _extract_guide_headings(text: str) -> list[tuple[int, str]]:
    lines, headings, pos = text.splitlines(keepends=True), [], 0
    for i, line in enumerate(lines):
        s = line.strip()
        prev_blank = i == 0 or not lines[i - 1].strip() or bool(_HEADING_UNDERLINE_RE.match(lines[i - 1].strip()))
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if prev_blank and 4 <= len(s) <= 56 and "..." not in s and "|" not in s:
            if _HEADING_UNDERLINE_RE.match(nxt) and any(c.isalpha() for c in s):
                headings.append((pos, re.sub(r"\s+", " ", s.strip("=-*~#_+| ")).strip()))
            elif _HEADING_PREFIX_RE.match(s):
                headings.append((pos, re.sub(r"\s+", " ", s).strip()))
        pos += len(line)
    return headings


def _slice_text_window(text: str, counter: int, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return text
    start = choose(counter, max(1, len(text) - max(256, max_bytes // 2)))
    if (nl := text.find("\n\n", start, start + 1024)) >= 0:
        start = nl + 2
    chunk = text[start:start + max_bytes].encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    end_nl = chunk.rfind("\n\n")
    return (chunk[:end_nl] if end_nl > len(chunk) // 2 else chunk).strip() or raw[:max_bytes].decode("utf-8", errors="ignore")


def _text(src: IndexedCorpusSource, parent: str, body: str) -> SampledDocument:
    raw = body.encode("utf-8", errors="replace")
    return SampledDocument(parent, src.src_id, src.name, "text", tokenize(raw, kind_tag=FOURCC_TEXT), len(raw), False, 0)


def _chat_bytes(src, parent: str, p_bytes: bytes, r_bytes: bytes) -> SampledDocument:
    wire, cut = encode_closure(DeclaredClosure(b"CHAT", b"", (ByteRoot(b"CHAT", b"", p_bytes), ByteRoot(b"CHAT", b"", r_bytes, requires=(0,)))))
    return SampledDocument(parent, src.src_id, src.name, "chat", wire, len(p_bytes) + len(r_bytes), True, cut)


def _chat(src, parent: str, prompt_text: str, response_text: str) -> SampledDocument:
    return _chat_bytes(
        src, parent, prompt_text.encode("utf-8", errors="replace") or b"User:\n",
        response_text.encode("utf-8", errors="replace") or b"\n",
    )


def _sample_sectioned_articles(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    parts = _sample_tsv_line_o1(Path(src.index_tsv), split, splitmix64(counter))
    doc_id, off_s, blen_s = parts[1], parts[4], parts[5]
    rec = _read_jsonl_record_o1(Path(src.jsonl_path), int(off_s), int(blen_s))
    title, text, sections = str(rec.get("title") or doc_id), str(rec.get("text") or ""), rec.get("sections") or []
    if is_chat:
        if sections:
            heading, body = sections[choose(counter + 1, len(sections))]
            return _chat(
                src, doc_id, f"User: In {src.subject}, explain the section '{heading}' of the article '{title}'.\nAssistant: ",
                _slice_text_window(str(body), counter + 2, cfg.max_doc_bytes // 2),
            )
        return _chat(
            src, doc_id, f"User: Summarize the {src.subject} lore and facts for '{title}'.\nAssistant: ",
            _slice_text_window(text, counter + 2, cfg.max_doc_bytes // 2),
        )
    return _text(src, doc_id, _slice_text_window(f"# {title}\n\n{text}", counter + 2, cfg.max_doc_bytes))


def _sample_archived_guides(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    parts = _sample_tsv_line_o1(Path(src.index_tsv).expanduser(), split, splitmix64(counter))
    gen, plat, game_slug, rel = parts[1], parts[2], parts[3], parts[5]
    archive = Path(src.archive_dir).expanduser() / src.archive_pattern.format(gen=re.sub(r"[^0-9]", "", gen) or "1")
    proc = subprocess.run([cfg.binaries.sevenzip, "e", "-so", "-spd", str(archive), rel], capture_output=True, timeout=180, check=True)
    if not proc.stdout:
        raise RuntimeError(f"Failed to read {src.subject} member {rel} from {archive}")
    raw_text = re.sub(r"\n{4,}", "\n\n\n", re.sub(r"\r\n?", "\n", proc.stdout.decode("utf-8", errors="ignore"))).strip()
    game_title = _pretty_game(game_slug)
    plat_label = plat.upper() if len(plat) <= 4 else plat.replace("-", " ").title()
    if is_chat:
        valid = [(pos, h) for pos, h in _extract_guide_headings(raw_text) if pos + 200 < len(raw_text)]
        if valid:
            pos, heading = valid[choose(counter + 1, len(valid))]
            return _chat(
                src, rel, f"User: For the game {game_title} ({plat_label}), walk me through the '{heading}' section.\nAssistant: ",
                _slice_text_window(raw_text[pos:pos + cfg.max_doc_bytes // 2].strip(), counter + 2, cfg.max_doc_bytes // 2),
            )
        window = _slice_text_window(raw_text, counter + 2, cfg.max_doc_bytes)
        cut = min(max(1, len(window) // 3), len(window) - 1)
        return _chat(
            src, rel, f"User: Continue this {game_title} ({plat_label}) {src.subject} guide:\n\n{window[:cut]}\nAssistant: ",
            window[cut:].strip() or window[cut:],
        )
    return _text(src, rel, _slice_text_window(f"=== {game_title} ({plat_label}) ===\n\n{raw_text}", counter + 2, cfg.max_doc_bytes))


def _sample_deletion_debates(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    index_path, jsonl_path = Path(src.index_tsv).expanduser(), Path(src.jsonl_path).expanduser()
    for attempt in range(512):
        parts = _sample_tsv_line_o1(index_path, None, splitmix64(counter + 10 + attempt))
        rec = _read_jsonl_record_o1(jsonl_path, int(parts[4]), int(parts[5]))
        title = str(rec.get("article_title") or f"AfD #{parts[1]}")
        article = " ".join(title.replace("_", " ").casefold().split())
        if _parent_split(article, cfg.holdout_mod) == split:
            break
    else:
        raise ValueError(f"No {split} article found in {index_path}")
    formatted, spk_map = [], {}
    for i, u in enumerate((rec.get("utterances") or [])[:32]):
        spk = spk_map.setdefault(str(u.get("speaker") or f"anon_{i}"), f"Editor-{len(spk_map) + 1}")
        body = re.sub(r"\s+", " ", str(u.get("text") or "").strip())
        if body:
            formatted.append(f"[{i + 1}] {spk} ({(u.get('type') or 'comment').title()}): {body[:1400]}")
    if is_chat:
        outcome, rationale = str(rec.get("outcome_label") or "").strip(), str(rec.get("outcome_rationale") or "").strip()
        if len(formatted) >= 2:
            si = max(1, min(len(formatted) - 1, len(formatted) // 2))
            verdict = (f"\n\nClosing verdict: {outcome}." + (f" {rationale[:600]}" if rationale else "")) if outcome else ""
            inst = "Provide the deliberation and closing verdict." if outcome else "Continue the deliberation."
            prompt = f"User: {src.subject} Articles for Deletion nomination for '{title}':\n\n{_slice_text_window('\n\n'.join(formatted[:si]), counter + 2, cfg.max_doc_bytes // 2)}\n\n{inst}\nAssistant: "
            return _chat(src, article, prompt, _slice_text_window("\n\n".join(formatted[si:]), counter + 3, max(1, cfg.max_doc_bytes // 2 - len(verdict.encode()))) + verdict)
        doc_text = f"=== {src.subject} AfD: {title} ===\n\n" + "\n\n".join(formatted)
        if outcome:
            doc_text += f"\n\nClosing verdict: {outcome}." + (f" {rationale[:600]}" if rationale else "")
        window = _slice_text_window(doc_text, counter + 2, cfg.max_doc_bytes)
        if len(window) > 1:
            cut = min(max(1, len(window) // 3), len(window) - 1)
            return _chat(
                src, article, f"User: Continue this {src.subject} Articles for Deletion discussion for '{title}':\n\n{window[:cut]}\nAssistant: ",
                window[cut:].strip() or window[cut:],
            )
        return _chat(src, article, f"User: Discuss the {src.subject} Articles for Deletion nomination for '{title}'.\nAssistant: ", window or title)
    return _text(src, article, _slice_text_window(f"=== {src.subject} AfD: {title} ===\n\n" + "\n\n".join(formatted), counter + 2, cfg.max_doc_bytes))


def _sample_threaded_posts(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool) -> SampledDocument:
    parts = _sample_tsv_line_o1(Path(src.index_tsv).expanduser(), split, splitmix64(counter))
    sr, lid, off_s, blen_s = parts[1], parts[2], parts[6], parts[7]
    rec = _read_jsonl_record_o1(Path(src.jsonl_path).expanduser(), int(off_s), int(blen_s))
    sub, comms = rec.get("submission") or {}, rec.get("comments") or []
    title = str(sub.get("title") or f"(submission {lid})")
    selftext = str(sub.get("selftext") or "").strip()
    if selftext in ("[deleted]", "[removed]"):
        selftext = ""
    by_id = {f"t1_{c['id']}": c for c in comms if c.get("id")}
    valid = [c for c in comms if str(c.get("body") or "").strip() not in ("", "[deleted]", "[removed]")]
    if is_chat:
        if valid:
            reply = valid[choose(counter + 1, len(valid))]
            pp = [f"User: r/{sr} | Post: {title}"] + ([selftext[:2400]] if selftext else [])
            if (parent := by_id.get(str(reply.get("parent_id") or ""))) is not None:
                pp.append(f"Parent comment (u/{parent.get('author') or 'anon'}): {str(parent.get('body') or '').strip()[:1600]}")
            return _chat(src, lid, "\n\n".join(pp) + "\nAssistant: ", str(reply.get("body") or "").strip()[:cfg.max_doc_bytes // 2])
        window = _slice_text_window(selftext or title, counter + 2, cfg.max_doc_bytes)
        if len(window) > 1:
            cut = min(max(1, len(window) // 3), len(window) - 1)
            return _chat(
                src, lid, f"User: Continue this r/{sr} post{f' {title!r}' if selftext else ''}:\n\n{window[:cut]}\nAssistant: ",
                window[cut:].strip() or window[cut:],
            )
        return _chat(src, lid, f"User: Discuss this r/{sr} post titled '{title}'.\nAssistant: ", window or title)
    lines = [f"=== r/{sr} | {title} ==="] + ([selftext[:3000]] if selftext else []) + [
        f"[c{i + 1}] u/{c.get('author') or 'anon'} (score {c.get('score', 0)}): {re.sub(r'\s+', ' ', str(c.get('body') or '').strip())[:1000]}"
        for i, c in enumerate(valid[:24])
    ]
    return _text(src, lid, _slice_text_window("\n".join(lines), counter + 2, cfg.max_doc_bytes))


def _get_video_duration(cfg, state, path: str) -> float:
    if (cached := state.get(("duration", path))) is not None:
        return cached
    proc = subprocess.run(
        [cfg.binaries.ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, timeout=10, check=True,
    )
    dur = float(proc.stdout.strip().splitlines()[0])
    state[("duration", path)] = dur
    return dur


def _video_seek(cfg, state, videos: list[str], draw: int) -> tuple[str, float]:
    path = videos[choose(draw + 1, len(videos))]
    return path, _get_video_duration(cfg, state, path) * (0.05 + 0.87 * choose(draw + 2, 1 << 53) / (1 << 53))


def _videos(src) -> list[str]:
    return sorted({p for pat in src.video_globs for p in glob.iglob(pat) if os.path.isfile(p)})


def _media_partitions(cfg, src):
    parts = {k: ([], [], []) for k in ("train", "holdout")}
    videos = _videos(src)
    parents = {Path(p).name: _parent_split(Path(p).name, cfg.holdout_mod) for p in videos}
    if len(parents) > 1 and len(set(parents.values())) == 1:
        only = next(iter(parents.values()))
        pick = (min if only == "train" else max)(parents, key=lambda n: bytes_sha256(n.encode()))
        parents[pick] = "holdout" if only == "train" else "train"
    for v in videos:
        parts[parents[Path(v).name]][0].append(v)
    derivs = []
    if src.stills_manifest:
        derivs.append((1, raster_manifest_rows(src.stills_manifest, cfg.base_dir)))
    if src.opus_donor_dir:
        derivs.append((2, opus_manifest_rows(src.opus_donor_dir, src.opus_media_names, cfg.base_dir)))
    for slot, rows in derivs:
        for i, row in enumerate(rows):
            rec = OctetRecord(f"{src.name}:{slot}:{i:04d}", src.name, *row)
            parts[parents.get(rec.parent_id) or _parent_split(rec.parent_id, cfg.holdout_mod)][slot].append(rec)
    return parts


def _media_inputs(cfg, src, split, state):
    key = ("media", src.name)
    if key not in state:
        with state.get("meta_lock", nullcontext()):
            if key not in state:
                state[key] = _media_partitions(cfg, src)
    videos, stills, tiles = state[key][split]
    avail = src.modalities if videos else tuple(m for m in src.modalities if (m == "image" and stills) or (m == "audio" and tiles))
    return videos, stills, tiles, avail


def _ffmpeg(cfg, path, seek, args, *, packet=None) -> bytes:
    cmd = [cfg.binaries.ffmpeg, "-nostdin", "-loglevel", "-8" if False else "error", "-threads", "1"]
    if seek:
        cmd.extend(["-ss", f"{seek:.3f}"])
    return subprocess.run([*cmd, "-i", path, *args, "pipe:1"], input=packet, capture_output=True, check=True, timeout=20).stdout


def _rgb(cfg, path, seek, count, height, width, *, curriculum=False, packet=None) -> torch.Tensor | None:
    scale = f"scale={width}:{height}" + (":flags=bilinear" if curriculum else "")
    raw = _ffmpeg(
        cfg, path, seek,
        ["-an", "-sn", "-vframes", str(count), *(["-fps_mode", "passthrough"] if curriculum else []), "-vf", scale, "-f", "rawvideo", "-pix_fmt", "rgb24"],
        packet=packet,
    )
    size = count * height * width * 3
    return torch.frombuffer(bytearray(raw[:size]), dtype=torch.uint8).view(count, height, width, 3) if len(raw) >= size else None


def _pcm(cfg, path, seek, count, *, packet=None, counter=0) -> torch.Tensor | None:
    sr = cfg.media_audio_sr
    args = ["-vn", "-sn", "-ac", "1", "-ar", str(sr), "-f", "s16le"]
    if packet is None:
        args.extend(["-t", f"{count / sr + 0.08:.4f}"])
    raw = _ffmpeg(cfg, path, seek, args, packet=packet)
    usable = (len(raw) // 2) * 2
    if usable < count * 2:
        return None
    pcm = torch.frombuffer(bytearray(raw[:usable]), dtype=torch.int16)
    offset = choose(counter, pcm.numel() - count + 1) if packet else 0
    return pcm[offset:offset + count]


def extract_media_clip(cfg, src, *, n_frames=8, height=54, width=96, aud_frames=8, aud_samples=512, seek_s=30.0, video_index=0) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    videos = _videos(src)
    if not 0 <= video_index < len(videos):
        return None, None
    path, motion, audio = videos[video_index], None, None
    try:
        if (rgb := _rgb(cfg, path, seek_s, n_frames, height, width)) is not None:
            motion = rgb.to(torch.float64) / 255.0
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        need = aud_frames * aud_samples
        tr = transcode_opus_perceptual_reference_pcm(
            Path(path), executable=cfg.binaries.ffmpeg, sample_rate=cfg.media_audio_sr,
            channel_count=2, bitrate_bps=32000, seek_s=seek_s,
            max_duration_s=max(0.5, need / float(cfg.media_audio_sr) + 0.2),
        )
        if tr is not None and int(tr[0].shape[0]) >= need:
            audio = (tr[0][:need].to(torch.float64) / 32768.0).reshape(aud_frames, aud_samples, 2)
    except (OSError, subprocess.SubprocessError):
        pass
    return motion, audio


def _sample_media(cfg, src, split, counter, is_chat, modality, state) -> SampledDocument:
    videos, stills, tiles, available = _media_inputs(cfg, src, split, state)
    modality = modality or available[choose(counter, len(available))]
    size = cfg.media_image_size
    rf = cfg.coarse_stage_fraction if is_chat else -1.0
    for attempt in range(32):
        draw = splitmix64(counter + 1 + attempt)
        match modality:
            case "image" | "motion":
                motion = modality == "motion"
                if not motion and stills and (not videos or choose(draw, 100) < 35):
                    still = stills[choose(draw + 1, len(stills))]
                    parent, frames = still.parent_id, _rgb(cfg, "pipe:0", 0, 1, size, size, curriculum=True, packet=still.read_bytes())
                elif videos:
                    path, seek = _video_seek(cfg, state, videos, draw)
                    parent, frames = Path(path).name, _rgb(cfg, path, seek, 8 if motion else 1, size, size, curriculum=True)
                else:
                    break
                if frames is None:
                    continue
                shift = cfg.media_motion_quant_shift if motion else cfg.media_image_quant_shift
                deadzone = cfg.media_motion_deadzone if motion else 0
                tag4 = b"MOT1" if motion else b"IMG1"
                cl = DeclaredClosure(tag4, b"", (FieldRoot(tag4, frames, b"", 2, (1, 12 if motion else 1), 8 if motion else 1, shift, deadzone, True, motion, 1, False),), rf)
                raw_bytes = frames.numel()
            case "audio":
                mux_a = MuxReencodeConfig(
                    audio_opus_bitrate_bps=24000, audio_sample_rate=cfg.media_audio_sr, audio_channels=1,
                    audio_window=32, audio_arrival_windows=64, audio_chirp_rate_idx=1,
                    audio_quant_shift=max(0, min(3, cfg.media_audio_quant_shift - 4)),
                    audio_deadzone=cfg.media_audio_deadzone, ffmpeg_bin=cfg.binaries.ffmpeg,
                )
                if tiles and (not videos or choose(draw, 100) < 45):
                    tile = tiles[choose(draw + 1, len(tiles))]
                    parent, pcm = tile.parent_id, _pcm(cfg, "pipe:0", 0, cfg.media_audio_samples, packet=tile.read_bytes(), counter=draw + 2)
                elif videos:
                    path, seek = _video_seek(cfg, state, videos, draw)
                    tr = opus_reference_transcode_pcm(Path(path), "", mux_a, max_duration_s=max(0.5, cfg.media_audio_samples / float(cfg.media_audio_sr) + 0.1), seek_s=seek)
                    parent, pcm = Path(path).name, (tr[0][:cfg.media_audio_samples, 0] if (tr is not None and int(tr[0].shape[0]) >= cfg.media_audio_samples) else None)
                else:
                    break
                if pcm is None:
                    continue
                roots, _, seg_cap = pcm_to_chirplet_roots(pcm, mux_a)
                cl = DeclaredClosure(b"AUD1", struct.pack("<IIIHH", int(pcm.numel()), seg_cap, cfg.media_audio_sr, 1, 32), roots, rf)
                raw_bytes = pcm.numel() * pcm.element_size()
            case _:
                raise ValueError(f"Unknown modality {modality}")
        wire, cut = encode_closure(cl)
        pro, _, _, _ = build_closure_prologue(cl, raw_gif=False)
        if cfg.require_nonempty_media and len(wire) <= len(pro) + 2:
            continue
        return SampledDocument(parent, src.src_id, src.name, modality, wire, raw_bytes, is_chat, cut)
    raise RuntimeError(f"No {modality} observation for {src.name} {split}")


def _homestuck_page_partitions(cfg, src: IndexedCorpusSource, state):
    key = ("hs_pages", src.name)
    if key not in state:
        with state.get("meta_lock", nullcontext()):
            if key not in state:
                pack_root, mspa_path, idx_m, pages = load_uhc_story_index(Path(src.archive_dir or src.jsonl_path))
                parts: dict[str, list[str]] = {"train": [], "holdout": []}
                for pid in pages:
                    parts[_parent_split(pid, cfg.holdout_mod)].append(pid)
                state[key] = (pack_root, mspa_path, idx_m, {k: tuple(v) for k, v in parts.items()})
    return state[key]


def _sample_homestuck_page(cfg, src: IndexedCorpusSource, split: str, counter: int, is_chat: bool, modality: str | None, state) -> SampledDocument:
    from .page_renderer import DEEP_MILD_OCR_PAGE_CONFIG, encode_homestuck_page_wire

    pack_root, mspa_path, idx_m, parts = _homestuck_page_partitions(cfg, src, state)
    pids = parts[split]
    if not pids:
        raise ValueError(f"No {split} Homestuck pages in {mspa_path}")
    pid = pids[choose(counter, len(pids))]
    lo, hi = idx_m[pid]
    pslice = os.pread(_cached_ro_fd(mspa_path), hi - lo, lo)
    story_one = literal_json_loads(b"{" + pslice + b"}")
    if modality == "image" and not is_chat:
        order = "visual_only"
    elif is_chat or choose(counter + 1, 2) == 0:
        order = "visual_first"
    else:
        order = "markup_first"
    wire, cut, rendered = encode_homestuck_page_wire(pid, story_one, pack_root=pack_root, cfg=DEEP_MILD_OCR_PAGE_CONFIG, order=order)
    raw_sz = len(rendered.raw_markup) + int(rendered.rgb_u8.numel())
    mod_out = modality or ("chat" if is_chat else "page_ocr")
    return SampledDocument(pid, src.src_id, src.name, mod_out, wire, raw_sz, is_chat, cut if is_chat else 0)


def has_split(cfg, src, split, state, modality=None) -> bool:
    match src:
        case IndexedCorpusSource(kind="media"):
            available = _media_inputs(cfg, src, split, state)[3]
            return bool(available) if modality is None else modality in available
        case IndexedCorpusSource(kind="homestuck_pages"):
            return bool(_homestuck_page_partitions(cfg, src, state)[3][split])
        case IndexedCorpusSource():
            return True
        case _:
            return bool(_split_records(cfg, src, split, state))


def _split_records(cfg, src, split, state):
    key = ("split", src.name)
    if key not in state:
        with state.get("meta_lock", nullcontext()):
            if key not in state:
                rows = {"train": [], "holdout": []}
                for rec in source_records(cfg.sources, cfg.base_dir, src.name, state):
                    rows[_parent_split(rec.parent_id, cfg.holdout_mod)].append(rec)
                state[key] = {s: tuple(r) for s, r in rows.items()}
    return state[key][split]


def source_record(cfg, src, counter, state, split=None) -> OctetRecord:
    if split is None:
        with state.get("meta_lock", nullcontext()):
            records = source_records(cfg.sources, cfg.base_dir, src.name, state)
    else:
        records = _split_records(cfg, src, split, state)
    if not records:
        raise ValueError(f"No finite records for {src.name} with split={split}")
    return records[choose(counter, len(records))]


def sample_source_document(cfg, src, split, counter, is_chat, modality, state_cache) -> SampledDocument:
    match src:
        case IndexedCorpusSource(kind="media"):
            return _sample_media(cfg, src, split, counter, is_chat, modality, state_cache)
        case IndexedCorpusSource(kind="homestuck_pages"):
            return _sample_homestuck_page(cfg, src, split, counter, is_chat, modality, state_cache)
        case IndexedCorpusSource():
            for attempt in range(32):
                draw = splitmix64(counter + attempt)
                match src.kind:
                    case "sectioned_articles":
                        doc = _sample_sectioned_articles(cfg, src, split, draw, is_chat)
                    case "archived_guides":
                        doc = _sample_archived_guides(cfg, src, split, draw, is_chat)
                    case "deletion_debates":
                        doc = _sample_deletion_debates(cfg, src, split, draw, is_chat)
                    case "threaded_posts":
                        doc = _sample_threaded_posts(cfg, src, split, draw, is_chat)
                    case _:
                        raise ValueError(f"Unknown indexed source {src.kind}")
                if cfg.min_doc_bytes <= doc.raw_bytes <= cfg.max_doc_bytes:
                    return doc
            raise RuntimeError(f"No document within configured byte limits for {src.name} {split}")
        case _:
            rec = source_record(cfg, src, counter, state_cache, split)
    raw = rec.read_bytes()
    orig_raw_bytes = rec.raw_bytes or len(raw)
    if len(raw) >= 4 and raw[:4] == CCA3_MAGIC:
        wire, det_mod = mux_reencode_octets(raw, rec.name)
        alias_mod = {"page_ocr": "image", "computer_use": "motion", "swf_mux": "motion"}.get(det_mod, det_mod)
        non_chat_mods = [m for m in src.modalities if m != "chat"] or list(src.modalities)
        mod_out = (
            modality if (modality is not None and modality != "chat")
            else (alias_mod if alias_mod in non_chat_mods else non_chat_mods[0])
        )
        cut_b = fast_closure_prompt_byte_cut(wire, cfg.coarse_stage_fraction) if is_chat else 0
        return SampledDocument(rec.parent_id, src.src_id, src.name, mod_out, wire, orig_raw_bytes, is_chat, cut_b)
    wire, det_mod = mux_reencode_octets(raw, rec.name, release_fraction=cfg.coarse_stage_fraction if is_chat else -1.0)
    if det_mod == "text":
        txt_win = _slice_text_window(raw.decode("utf-8", errors="replace"), counter + 2, cfg.max_doc_bytes)
        win_b = txt_win.encode("utf-8", errors="replace") or b"\n"
        if is_chat:
            if choose(counter + 3, 4) == 0:
                p_b = b"User: Continue the next Homestuck story command and pesterlog.\nAssistant: "
                r_b = win_b[:max(64, cfg.max_doc_bytes // 2)]
                return _chat_bytes(src, rec.parent_id, p_b, r_b)
            nl = win_b.find(b"\n\n")
            if 4 <= nl <= min(256, len(win_b) - 16):
                hdr_s = win_b[:nl].decode("utf-8", errors="replace").lstrip("# ").strip()
                p_b = f"User: Write the Homestuck page for command '{hdr_s}'.\nAssistant: ".encode("utf-8", errors="replace")
                r_b = win_b[nl + 2:].strip() or win_b[nl + 2:]
                return _chat_bytes(src, rec.parent_id, p_b, r_b)
            cut = min(max(1, len(win_b) // 3), max(1, len(win_b) - 1))
            return _chat_bytes(src, rec.parent_id, win_b[:cut], win_b[cut:] or b"\n")
        return SampledDocument(rec.parent_id, src.src_id, src.name, "text", tokenize(win_b, kind_tag=FOURCC_TEXT), len(win_b), False, 0)
    cut_b = fast_closure_prompt_byte_cut(wire, cfg.coarse_stage_fraction) if is_chat else 0
    return SampledDocument(
        rec.parent_id, src.src_id, src.name,
        modality or (det_mod if det_mod in src.modalities else src.modalities[0]),
        wire, orig_raw_bytes, is_chat, cut_b,
    )


class LiveCorpusLoader:
    def __init__(
        self,
        curriculum=DEFAULT_CURRICULUM_PATH,
        *,
        seed=None,
        prefetch=8,
        vocab_dir=DEFAULT_VOCAB_DIR,
        vocab_name="clodtok",
        toml_text=None,
        base_dir=None,
        extra_sources=(),
    ):
        self.curriculum = None if toml_text is not None or curriculum is None else REPO_ROOT / Path(curriculum).expanduser()
        cfg = load_corpus_config(self.curriculum or toml_text or "", is_text=self.curriculum is None, base_dir=base_dir)
        self.cfg = extend_config(cfg, extra_sources)
        self.specs, self.title = self.cfg.sources, cfg.title
        self.seed, self.prefetch = cfg.seed if seed is None else seed, max(1, int(prefetch))
        self.sources = {src.name: src for src in self.specs}
        self.source_names = tuple(self.sources)
        self.weights = {chat: self.cfg.source_weights(chat) for chat in (False, True)}
        self.vocab_name = vocab_name
        filename = f"{vocab_name}-{cfg.vocab_raw['vocab_size']}.ccv"
        self.book = REPO_ROOT / Path(vocab_dir).expanduser() / filename if vocab_dir else None
        self._state: dict[object, object] = {"meta_lock": Lock()}
        self._pool: ThreadPoolExecutor | None = None
        self._pool_lock = Lock()
        self._finalizer = None

    def _get_pool(self) -> ThreadPoolExecutor:
        pool = self._pool
        if pool is not None:
            return pool
        with self._pool_lock:
            if self._pool is None:
                p = ThreadPoolExecutor(max_workers=max(2, self.prefetch))
                self._pool = p
                self._finalizer = weakref.finalize(self, p.shutdown, wait=False, cancel_futures=True)
            return self._pool

    def close(self) -> None:
        with self._pool_lock:
            p, self._pool = self._pool, None
        if p is not None:
            p.shutdown(wait=False, cancel_futures=True)

    @classmethod
    def from_toml(cls, path, **kwargs) -> "LiveCorpusLoader":
        return cls(Path(path).expanduser().resolve(), **kwargs)

    @classmethod
    def from_toml_text(cls, text: str, base_dir: Path | None = None, **kwargs) -> "LiveCorpusLoader":
        return cls(toml_text=text, base_dir=base_dir, **kwargs)

    @cached_property
    def records(self) -> tuple[OctetRecord, ...]:
        with self._state["meta_lock"]:
            return collect_source_records(self.specs, self.cfg.base_dir, state_cache=self._state)

    @cached_property
    def slab(self) -> CorpusSlab:
        """Unified-memory `MAP_SHARED` columnar CSR slab over all finite sources in this curriculum."""
        recs = self.records
        sid_map = {s.name: s.src_id for s in self.specs}
        return CorpusSlab(
            recs,
            src_id_by_name=sid_map,
            split_fn=lambda pid: _parent_split(pid, self.cfg.holdout_mod),
            coarse_stage_fraction=self.cfg.coarse_stage_fraction,
        )

    @cached_property
    def _item_id_to_slab_row(self) -> dict[str, int]:
        return {r.item_id: idx for idx, r in enumerate(self.slab.records)}

    def by_source(self, name: str) -> tuple[OctetRecord, ...]:
        with self._state["meta_lock"]:
            return source_records(self.specs, self.cfg.base_dir, name, self._state) if name in self.sources else ()

    def get(self, item_id: str) -> OctetRecord:
        name, _, index = item_id.rpartition(":")
        rows = self.by_source(name)
        if len(index) <= 19 and index.isdecimal() and (i := int(index)) < len(rows) and rows[i].item_id == item_id:
            return rows[i]
        raise KeyError(item_id)

    def sample_record(self, ordinal: int, *, source: str | None = None) -> OctetRecord:
        counter = splitmix64(self.seed) ^ ordinal
        if source is None:
            return self.records[choose(counter, len(self.records))]
        return source_record(self.cfg, self.sources[source], counter, self._state)

    def extract_media_clip(
        self, source: str, *, n_frames: int = 8, height: int = 54, width: int = 96,
        aud_frames: int = 8, aud_samples: int = 512, seek_s: float = 30.0, video_index: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return extract_media_clip(
            self.cfg, self.sources[source], n_frames=n_frames, height=height, width=width,
            aud_frames=aud_frames, aud_samples=aud_samples, seek_s=seek_s, video_index=video_index,
        )

    @cached_property
    def _book_bytes(self):
        if self.book is None:
            raise ValueError("ID encoding requires a vocabulary directory")
        return self.book.read_bytes()

    @cached_property
    def vocab(self):
        book = clodtok.vocab(self._book_bytes)
        if book.method != clodtok.VOCAB_METHODS[self.vocab_name] or book.size != self.cfg.vocab_raw["vocab_size"]:
            raise ValueError(f"Incorrect dictionary method or size in {self.book}")
        return book

    def provenance(self) -> dict:
        return {
            "vocab_name": self.vocab_name,
            "seed": self.seed,
            "curriculum_sha256": self.cfg.input_sha256,
            "vocab_sha256": bytes_sha256(self._book_bytes) if self.book else None,
        }

    def input_digest(self) -> bytes:
        return bytes.fromhex(bytes_sha256(canonical_json_dumps(self.provenance()).encode()))

    def _selection(
        self, ordinal: int, *, split: str = "train", is_chat: bool = False,
        source: str | None = None, modality: str | None = None,
    ):
        if split not in ("train", "holdout") or ordinal < 0:
            raise ValueError((split, ordinal))
        is_chat = is_chat or modality == "chat"
        domain = 2 * int(is_chat) + int(split == "holdout")
        counter = splitmix64(splitmix64(splitmix64(self.seed) ^ domain) ^ ordinal)
        weights = self.weights[is_chat]
        names = [
            n for n in weights
            if (source is None or n == source) and (modality is None or modality in self.sources[n].modalities)
        ]
        while names:
            ends = list(accumulate(round(weights[n] * (1 << 53)) for n in names))
            src = self.sources[names[bisect_right(ends, choose(counter, ends[-1]))]]
            if has_split(self.cfg, src, split, self._state, modality):
                draw = splitmix64(counter + 1 + src.src_id)
                return self.cfg, src, split, draw, is_chat, modality, self._state
            names.remove(src.name)
            counter = splitmix64(counter)
        raise ValueError(f"No {split} source for {source=}, {modality=}")

    def sample(self, ordinal: int, **selection) -> SampledDocument:
        return sample_source_document(*self._selection(ordinal, **selection))

    def encode(self, ordinal: int, sample: SampledDocument) -> LiveDocument:
        """Encode one `SampledDocument` without global RLock serialization."""
        ids, scopes, prompt = clodtok.encode_to_ids_with_scopes(
            sample.wire, self.vocab, release_byte=sample.prompt_byte_cut if sample.is_chat else 0,
        )
        return self._live(
            ordinal, sample.source, sample.modality, sample.parent_id, ids, scopes,
            sample.src_id, sample.raw_bytes, prompt, sample.is_chat,
        )

    def encode_batch(self, items: list[tuple[int, SampledDocument]]) -> list[LiveDocument]:
        """Fused single-dispatch GPU/ANE Viterbi batch encoding for multiple `SampledDocument`s."""
        if not items:
            return []
        wires = [s.wire for _, s in items]
        cuts = [s.prompt_byte_cut if s.is_chat else 0 for _, s in items]
        ids_all, sc_all, ib, _ = encode_wires_batch_fused(wires, self.vocab, cuts)
        ib_list = ib.tolist()
        out: list[LiveDocument] = []
        for (ord_i, samp), (st_t, ln_t, p_tok) in zip(items, ib_list, strict=True):
            n_tok = int(ln_t)
            p_len = int(p_tok) if samp.is_chat else 0
            mask = array("B", b"\x01" * n_tok)
            if p_len:
                mask[:min(p_len, n_tok)] = array("B", b"\x00" * min(p_len, n_tok))
            ids_arr = tensor_u16_as_array(ids_all[st_t:st_t + n_tok])
            sc_arr = tensor_u16_as_array(sc_all[st_t:st_t + n_tok])
            out.append(LiveDocument(
                ord_i, samp.source, samp.modality, samp.parent_id,
                ids_arr, sc_arr, mask, samp.src_id, samp.raw_bytes, p_len, samp.is_chat,
            ))
        return out

    def _encode_batch_spans(self, samples: list[SampledDocument]) -> list[TokenizedSpan]:
        if not samples:
            return []
        wires = [s.wire for s in samples]
        cuts = [s.prompt_byte_cut if s.is_chat else 0 for s in samples]
        ids_all, sc_all, ib, _ = encode_wires_batch_fused(wires, self.vocab, cuts)
        ids_c = ids_all.clone()
        sc_c = sc_all.clone()
        out: list[TokenizedSpan] = []
        for samp, (st_t, ln_t, p_tok) in zip(samples, ib.tolist(), strict=True):
            out.append(TokenizedSpan(
                ids_c[st_t:st_t + ln_t],
                sc_c[st_t:st_t + ln_t],
                int(p_tok) if samp.is_chat else 0,
                int(samp.raw_bytes),
            ))
        return out

    @staticmethod
    def _live(ordinal, source, modality, parent, ids, scopes, src_id, size, prompt, is_chat):
        n_tok = len(ids) // 2
        mask = array("B", b"\x01" * n_tok)
        if prompt:
            mask[:prompt] = array("B", b"\x00" * min(prompt, n_tok))
        return LiveDocument(
            ordinal, source, modality, parent, _u16_array(ids),
            _u16_array(scopes), mask, src_id, size, prompt, is_chat,
        )

    def draw(self, ordinal: int, **selection) -> LiveDocument:
        return self.encode(ordinal, self.sample(ordinal, **selection))

    def sample_wire_spans_budgeted(
        self,
        *,
        split: str = "train",
        max_bytes_per_source: int = 3_145_728,
        max_docs_per_source: int = 512,
        max_single_wire: int = 262_144,
    ) -> dict[str, list[bytes]]:
        """Lazily gather byte-budgeted wire spans per source without heap blowup or build-time corpus truncation."""
        out: dict[str, list[bytes]] = {s: [] for s in self.source_names}
        used_b: dict[str, int] = {s: 0 for s in self.source_names}
        active = [s for s in self.source_names if has_split(self.cfg, self.sources[s], split, self._state)]
        pool = self._get_pool()

        def _fetch_src(s_name: str) -> tuple[str, list[bytes]]:
            spans_s: list[bytes] = []
            tot_b = 0
            cap_b = max(1, int(max_bytes_per_source))
            for k in range(max(1, int(max_docs_per_source))):
                if tot_b >= cap_b:
                    break
                samp = self.sample(k, split=split, is_chat=False, source=s_name)
                rem = cap_b - tot_b
                lim_w = min(rem, int(max_single_wire)) if max_single_wire > 0 else rem
                w_b = fast_closure_prefix_budget_bytes(samp.wire, lim_w) if len(samp.wire) > lim_w else samp.wire
                if w_b:
                    spans_s.append(w_b)
                    tot_b += len(w_b)
            return s_name, spans_s

        futs = {pool.submit(_fetch_src, s_name): s_name for s_name in active}
        pending = set(futs.keys())
        while pending:
            done_set, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done_set:
                s_name, spans_s = f.result()
                out[s_name] = spans_s
                used_b[s_name] = sum(len(x) for x in spans_s)
        return out

    def iter_documents(self, start_ordinal=0, rank=0, world_size=1, *, stop=None, raw=False, **selection):
        return self._iter(start_ordinal, rank, world_size, stop, raw, False, selection)

    def _iter(self, start_ordinal, rank, world_size, stop, raw, as_spans, selection):
        """Out-of-order concurrent I/O + fused batched GPU Viterbi encoding in exact deterministic ordinal sequence."""
        if not 0 <= rank < world_size or self.prefetch < 1:
            raise ValueError((rank, world_size, self.prefetch))
        start = start_ordinal + rank
        indices = count(start, world_size) if stop is None else iter(range(start, stop, world_size))
        pool = self._get_pool()
        max_flight = max(4, self.prefetch * 3)
        in_flight: dict[Future, tuple[int, int]] = {}
        ready: dict[int, tuple[int, SampledDocument]] = {}
        sub_seq = 0
        emit_seq = 0
        exhausted = False

        def _top_up() -> None:
            nonlocal sub_seq, exhausted
            while not exhausted and len(in_flight) + len(ready) < max_flight:
                ord_i = next(indices, None)
                if ord_i is None:
                    exhausted = True
                    break
                fut = pool.submit(self.sample, ord_i, **selection)
                in_flight[fut] = (sub_seq, ord_i)
                sub_seq += 1

        try:
            _top_up()
            while in_flight or ready:
                while emit_seq not in ready and in_flight:
                    done_set, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    for fut in done_set:
                        seq_k, ord_k = in_flight.pop(fut)
                        ready[seq_k] = (ord_k, fut.result())
                    _top_up()
                # Harvest all already-completed futures without blocking so batch size is maximized
                for fut in [f for f in list(in_flight.keys()) if f.done()]:
                    seq_k, ord_k = in_flight.pop(fut)
                    ready[seq_k] = (ord_k, fut.result())
                _top_up()

                batch_items: list[tuple[int, SampledDocument]] = []
                batch_wire_b = 0
                while emit_seq in ready and len(batch_items) < 32:
                    item = ready[emit_seq]
                    if batch_items and batch_wire_b + len(item[1].wire) > 8_388_608:
                        break
                    del ready[emit_seq]
                    batch_items.append(item)
                    batch_wire_b += len(item[1].wire)
                    emit_seq += 1
                _top_up()

                if raw:
                    for _, samp in batch_items:
                        yield samp
                elif as_spans:
                    for sp in self._encode_batch_spans([s for _, s in batch_items]):
                        yield sp
                else:
                    for doc in self.encode_batch(batch_items):
                        yield doc
        finally:
            for fut in list(in_flight.keys()):
                fut.cancel()

    def iter_slab_windows(
        self, batch_size: int, seq_len: int, *, split: str = "train", is_chat: bool = False,
        start_step: int = 0, preload_rows: int = 0, async_ahead: int = 4,
    ):
        """Pure `SlabDB` O(log M) `torch.searchsorted` vectorized unified-memory `(B, L)` batch stream."""
        slab = self.slab
        want_sp = 1 if split == "holdout" else 0
        cand = (slab.split_u8 == want_sp).nonzero(as_tuple=True)[0]
        if preload_rows > 0:
            cand = cand[:preload_rows]
        slab.ensure_tokenized_rows(cand, self.vocab, mux_fn=mux_reencode_octets, pool=self._get_pool())
        idx_v = slab.query_index(split=split)

        def _gen():
            for step_i in count(start_step):
                yield slab.sample_packed_windows(
                    idx_v, seed=self.seed, step_ordinal=step_i,
                    batch_size=batch_size, seq_len=seq_len, is_chat=is_chat, batch_cls=PackedBatch,
                )

        return AsyncIteratorPrefetcher(_gen, max_ahead=async_ahead) if async_ahead > 0 else _gen()

    def iter_windows(self, start_ordinal, rank, world_size, batch_size, seq_len, **selection):
        """Async ring-buffered `(B, L)` window packer over batched GPU-tokenized curriculum spans."""
        if min(batch_size, seq_len) < 1:
            raise ValueError((batch_size, seq_len))

        def _make_stream():
            spans = self._iter(start_ordinal, rank, world_size, None, False, True, selection)
            return iter_packed_tensor_windows(spans, batch_size, seq_len, PackedBatch)

        return AsyncIteratorPrefetcher(_make_stream, max_ahead=max(2, min(8, self.prefetch)))
