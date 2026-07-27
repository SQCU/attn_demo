"""Fetch TinyStories train corpus. urllib only; no datasets/transformers."""
import urllib.request, os, sys, time

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
OUT = "/Users/mdot/attn_demo/data/raw/TinyStories-train.txt"

def main():
    if os.path.exists(OUT) and os.path.getsize(OUT) > 1_000_000_000:
        print("already present", os.path.getsize(OUT)); return
    req = urllib.request.Request(URL, headers={"User-Agent": "attn-demo/1.0"})
    t0 = time.time()
    with urllib.request.urlopen(req) as r, open(OUT, "wb") as f:
        total = 0
        while True:
            chunk = r.read(1 << 22)
            if not chunk: break
            f.write(chunk); total += len(chunk)
            if total % (1 << 26) < (1 << 22):
                print(f"{total/1e6:.0f} MB  {total/1e6/(time.time()-t0):.1f} MB/s", flush=True)
    print("done", total, f"{time.time()-t0:.0f}s")

main()
