# prepare_tinystories_latex.py -- tinystories text -> latex-rendered raster pairs
#
# the task: encoder reads a story snippet as raw ascii tokens, decoder must EMIT THE
# PICTURE of that text -- 128x30 px, 1-bit, rendered by actual pdflatex like civilized
# people. each row of 128 px packs into 16 bytes; 30 rows = 480 image tokens per page,
# each token a byte value 0..255 offset by +256 into the shared vocab (ascii 0-255,
# image patches 256-511, pad 1024, eos 1025 -- mk2 special ids untouched).
#
# pipeline: download TinyStories-train.txt (hf hub) -> snippet + latex-escape ->
# batched pdflatex (one page per snippet, ~1000 pages/doc) -> pdftoppm -mono -> P4 PBM
# parse (pure numpy) -> pairs.npz {enc_tokens [N,96] int16, img_tokens [N,481] int16}.
#
# needs on the render box: texlive-latex-base texlive-latex-extra poppler-utils.
# usage: uv run python data/prepare_tinystories_latex.py --num_stories 200000 --workers 14

import argparse
import os
import re
import subprocess
import tempfile

import numpy as np

# ---- geometry / token space ------------------------------------------------------
PAGE_W, PAGE_H = 128, 30          # px at 72dpi == pt
ROW_BYTES = PAGE_W // 8           # 16
IMG_TOKENS = ROW_BYTES * PAGE_H   # 480
IMG_TOKEN_BASE = 256
ENC_LEN = 96
SNIPPET_CHARS = 80
PAD_ID = 1024
EOS_ID = 1025
BATCH_PAGES = 1000

LATEX_HEAD = r"""\documentclass{article}
\usepackage[paperwidth=%dpt,paperheight=%dpt,margin=1pt]{geometry}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
\ttfamily\fontsize{6}{7}\selectfont\raggedright
""" % (PAGE_W, PAGE_H)
LATEX_TAIL = "\n\\end{document}\n"

_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def sanitize(text):
    """unicode-quote fixes + printable-ascii clamp; the ENCODER sees this string."""
    text = (text.replace("“", '"').replace("”", '"')
                .replace("‘", "'").replace("’", "'")
                .replace("—", "-").replace("–", "-"))
    text = "".join(c if 32 <= ord(c) < 127 else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def snippet_of(story):
    s = sanitize(story)[:SNIPPET_CHARS]
    cut = s.rfind(" ")
    if cut > SNIPPET_CHARS // 2:  # word-boundary truncate unless it costs half the text
        s = s[:cut]
    return s.strip()


def latex_escape(s):
    return "".join(_ESCAPES.get(c, c) for c in s)


def parse_pbm(path):
    """P4 pbm -> [PAGE_H, ROW_BYTES] uint8 (1-bit packed rows, 1 = ink)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    # header: b'P4' <ws> width <ws> height <ws> then packed bits
    m = re.match(rb"P4\s+(?:#[^\n]*\n\s*)?(\d+)\s+(\d+)\s", raw)
    assert m, f"not a P4 pbm: {path}"
    w, h = int(m.group(1)), int(m.group(2))
    bits = np.frombuffer(raw[m.end():], dtype=np.uint8)
    rb = (w + 7) // 8
    bits = bits[: h * rb].reshape(h, rb)
    # crop/pad to exactly PAGE_H x ROW_BYTES (pdftoppm rounding drift)
    out = np.zeros((PAGE_H, ROW_BYTES), dtype=np.uint8)
    out[: min(h, PAGE_H), : min(rb, ROW_BYTES)] = bits[:PAGE_H, :ROW_BYTES]
    return out


def _render_pages(snippets, td, tag):
    """snippets -> [n, IMG_TOKENS] uint8. raises on any failure; callers decide policy."""
    tex = os.path.join(td, "b.tex")
    with open(tex, "w") as fh:
        fh.write(LATEX_HEAD)
        fh.write("\n\\clearpage\n".join(latex_escape(s) if s else "~" for s in snippets))
        fh.write(LATEX_TAIL)
    r = subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error",
                        "-output-directory", td, tex],
                       capture_output=True, timeout=600)
    pdf = os.path.join(td, "b.pdf")
    if r.returncode != 0 or not os.path.exists(pdf):
        raise RuntimeError(f"pdflatex failed for {tag}: "
                           f"{r.stdout[-500:].decode(errors='replace')}")
    subprocess.run(["pdftoppm", "-mono", "-r", "72", pdf, os.path.join(td, "p")],
                   check=True, timeout=600)
    pages = sorted(f for f in os.listdir(td) if f.startswith("p") and f.endswith(".pbm"))
    if len(pages) != len(snippets):
        # THE likely failure: one snippet's typesetting overflows onto a second page and
        # every page after it is off by one. previously an assert, which propagated out
        # of imap_unordered and destroyed the whole run.
        raise RuntimeError(f"{tag}: {len(pages)} pages != {len(snippets)} snippets "
                           f"(a snippet overflowed to a second page)")
    return np.stack([parse_pbm(os.path.join(td, p)).reshape(-1) for p in pages])


def render_batch(job):
    """one worker: snippets -> pdflatex -> pdftoppm -> [n, IMG_TOKENS] uint8 bytes,
    plus a per-row ok mask.

    FAULT TOLERANCE: a single bad snippet anywhere in 200 batches used to raise out of
    imap_unordered and destroy hours of rendering with no checkpoint and no retry -- and
    the strict page-count assert made that a LIKELY path, since any snippet that
    overflows to a second page trips it. now a failed batch is bisected down to the
    offending rows: halves are retried independently, and only the individual snippets
    that genuinely cannot render are dropped (marked not-ok and excluded from the npz).
    the caller checkpoints, so a killed run resumes instead of restarting."""
    batch_idx, snippets = job
    n = len(snippets)
    img = np.zeros((n, IMG_TOKENS), dtype=np.uint8)
    ok = np.zeros(n, dtype=bool)

    def attempt(lo, hi, depth=0):
        chunk = snippets[lo:hi]
        if not chunk:
            return
        try:
            with tempfile.TemporaryDirectory(prefix=f"tsimg_{batch_idx}_{lo}_") as td:
                img[lo:hi] = _render_pages(chunk, td, f"batch {batch_idx}[{lo}:{hi}]")
            ok[lo:hi] = True
            return
        except Exception as exc:
            if hi - lo == 1:
                # one irreducible bad snippet. drop it, keep the other 999.
                print(f"  [batch {batch_idx}] dropping snippet {lo}: {exc}", flush=True)
                return
            mid = (lo + hi) // 2
            attempt(lo, mid, depth + 1)
            attempt(mid, hi, depth + 1)

    attempt(0, n)
    return batch_idx, img, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_stories", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=str, default="data/tinystories_img/pairs.npz")
    ap.add_argument("--seed", type=int, default=20260724,
                    help="recorded in the npz; drives the held-out split")
    ap.add_argument("--val_fraction", type=float, default=0.02,
                    help="held out and recorded in the npz as 'split' (0=train, 1=val)")
    ap.add_argument("--checkpoint_dir", type=str, default=None,
                    help="default <out>.parts; completed batches land here and are "
                         "reused, so a killed run resumes instead of restarting")
    ap.add_argument("--restart", action="store_true", help="ignore existing checkpoints")
    args = ap.parse_args()
    ckpt_dir = args.checkpoint_dir or (args.out + ".parts")
    os.makedirs(ckpt_dir, exist_ok=True)

    from huggingface_hub import hf_hub_download
    print("downloading TinyStories-train.txt ...")
    path = hf_hub_download(repo_id="roneneldan/TinyStories", repo_type="dataset",
                           filename="TinyStories-train.txt")
    print("parsing stories ...")
    stories = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        buf = []
        for line in fh:
            if "<|endoftext|>" in line:
                snip = snippet_of(" ".join(buf))
                if len(snip) >= 20:
                    stories.append(snip)
                buf = []
                if len(stories) >= args.num_stories:
                    break
            else:
                buf.append(line.strip())
    print(f"{len(stories)} snippets, e.g.: {stories[0]!r}")

    n_batches = (len(stories) + BATCH_PAGES - 1) // BATCH_PAGES
    img = np.zeros((len(stories), IMG_TOKENS), dtype=np.uint8)
    ok = np.zeros(len(stories), dtype=bool)

    # RESUMABILITY: each completed batch is checkpointed to its own .npz. a killed run
    # (or a crashed worker, or a machine reboot four hours in) re-reads them and only
    # renders what is missing. previously there was no checkpoint at all.
    todo = []
    for bi in range(n_batches):
        part = os.path.join(ckpt_dir, f"part_{bi:05d}.npz")
        if not args.restart and os.path.exists(part):
            try:
                d = np.load(part)
                lo = bi * BATCH_PAGES
                img[lo:lo + d['img'].shape[0]] = d['img']
                ok[lo:lo + d['ok'].shape[0]] = d['ok']
                continue
            except Exception as exc:
                print(f"checkpoint {part} unreadable ({exc}); re-rendering batch {bi}")
        todo.append((bi, stories[bi * BATCH_PAGES:(bi + 1) * BATCH_PAGES]))
    print(f"{n_batches - len(todo)}/{n_batches} batches restored from {ckpt_dir}, "
          f"{len(todo)} to render")

    from multiprocessing import Pool
    if todo:
        with Pool(args.workers) as pool:
            done = 0
            for bi, arr, bok in pool.imap_unordered(render_batch, todo):
                lo = bi * BATCH_PAGES
                img[lo:lo + len(arr)] = arr
                ok[lo:lo + len(bok)] = bok
                np.savez_compressed(os.path.join(ckpt_dir, f"part_{bi:05d}.npz"),
                                    img=arr, ok=bok)
                done += 1
                if done % 10 == 0 or done == len(todo):
                    print(f"rendered {done}/{len(todo)} batches "
                          f"({int(ok.sum())} good rows so far)")

    dropped = int((~ok).sum())
    print(f"dropped {dropped} of {len(stories)} snippets that would not render "
          f"({dropped / max(len(stories), 1):.3%})")
    assert ok.sum() > 0.9 * len(stories), \
        f"only {int(ok.sum())}/{len(stories)} snippets rendered; something is broken"
    keep = np.nonzero(ok)[0]
    img = img[keep]
    stories = [stories[i] for i in keep]

    ink = (np.unpackbits(img, axis=1).mean())
    print(f"mean ink fraction: {ink:.4f}")
    assert 0.005 < ink < 0.5, "renders look wrong (all-white or all-black?)"
    blank = (img.sum(axis=1) == 0).sum()
    print(f"blank pages: {blank} ({blank / len(img):.2%})")

    enc = np.full((len(stories), ENC_LEN), PAD_ID, dtype=np.int16)
    for i, s in enumerate(stories):
        ids = [ord(c) for c in s[:ENC_LEN]]
        enc[i, : len(ids)] = ids
    img_tok = np.concatenate([img.astype(np.int16) + IMG_TOKEN_BASE,
                              np.full((len(stories), 1), EOS_ID, dtype=np.int16)], axis=1)

    # HELD-OUT SPLIT, recorded here rather than re-derived by every consumer: the
    # trainer used to alias val_loader = train_loader and "validate" on training data.
    # 0 = train, 1 = val. the seed is recorded so the split is reproducible from the
    # file alone.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(stories))
    split = np.zeros(len(stories), dtype=np.int8)
    split[perm[:int(round(len(stories) * args.val_fraction))]] = 1
    print(f"split: {int((split == 0).sum())} train / {int((split == 1).sum())} val "
          f"(seed {args.seed}, val_fraction {args.val_fraction})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, enc_tokens=enc, img_tokens=img_tok, split=split,
                        seed=np.int64(args.seed),
                        val_fraction=np.float64(args.val_fraction),
                        num_dropped=np.int64(dropped))
    print(f"wrote {args.out}: enc {enc.shape} img {img_tok.shape} split {split.shape}")
    print(f"checkpoints kept in {ckpt_dir} -- delete when you are happy with the npz")


if __name__ == "__main__":
    main()
