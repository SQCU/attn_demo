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


def render_batch(job):
    """one worker: snippets -> pdflatex -> pdftoppm -> [n, IMG_TOKENS] uint8 bytes."""
    batch_idx, snippets = job
    with tempfile.TemporaryDirectory(prefix=f"tsimg_{batch_idx}_") as td:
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
            raise RuntimeError(f"pdflatex failed for batch {batch_idx}: "
                               f"{r.stdout[-500:].decode(errors='replace')}")
        subprocess.run(["pdftoppm", "-mono", "-r", "72", pdf, os.path.join(td, "p")],
                       check=True, timeout=600)
        pages = sorted(f for f in os.listdir(td) if f.startswith("p") and f.endswith(".pbm"))
        assert len(pages) == len(snippets), \
            f"batch {batch_idx}: {len(pages)} pages != {len(snippets)} snippets (overflow?)"
        return batch_idx, np.stack([parse_pbm(os.path.join(td, p)).reshape(-1) for p in pages])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_stories", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=str, default="data/tinystories_img/pairs.npz")
    args = ap.parse_args()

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

    jobs = [(i, stories[i * BATCH_PAGES:(i + 1) * BATCH_PAGES])
            for i in range((len(stories) + BATCH_PAGES - 1) // BATCH_PAGES)]
    img = np.zeros((len(stories), IMG_TOKENS), dtype=np.uint8)
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        done = 0
        for bi, arr in pool.imap_unordered(render_batch, jobs):
            img[bi * BATCH_PAGES: bi * BATCH_PAGES + len(arr)] = arr
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"rendered {done}/{len(jobs)} batches")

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

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, enc_tokens=enc, img_tokens=img_tok)
    print(f"wrote {args.out}: enc {enc.shape} img {img_tok.shape}")


if __name__ == "__main__":
    main()
