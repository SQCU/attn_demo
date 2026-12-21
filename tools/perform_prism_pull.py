"""Continue a real performance through the same player and compare it to its prompt."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from live_predictions import Decoder, public_values, proof, score_trace
from src.data.header import LiveReader
from src.artifact_publication import file_sha256, write_bytes_atomic, write_json_atomic
from src.data.live_guest import av_stage as av
from src.data.live_guest import prism
from render_prism import wav24, mux_command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("prompt", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=2070)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--cut", type=int)
    p.add_argument("--free", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    decoder = Decoder(args.model)
    original = LiveReader("prism").read(args.prompt.read_bytes())
    cut = args.cut or next(c.octets for c in original.cuts if c.kind == "arrival")
    launch = time.perf_counter()
    draw = decoder.draw(original, args.seed, cut=cut, temperature=args.temperature,
                        lengths=not args.free, ceiling=original.ticks)
    elapsed = time.perf_counter()-launch
    reader = draw.reader
    write_bytes_atomic(args.out/"draw.bin", reader.wire)
    print(f"{len(draw.chosen_bits)} predictions, {reader.ticks} ticks in {elapsed:.2f}s", flush=True)
    lib = av.library()
    rec, media = proof(lib, reader)
    journal = public_values(reader)
    reference = public_values(original)
    scores = score_trace(decoder.predict(reader), reader)
    errors = [abs(bits-scores[i][0]) for i,bits in draw.chosen_bits.items()]
    wav = args.out/"draw.wav"
    movie = args.out/"draw.mp4"
    wav24(wav, media.pcm)
    write_json_atomic(args.out/"predictions.json", dict(ids=reader.tokens[1:],
                     supplied=draw.supplied, inherited=draw.inherited, raw_sample_bits=draw.chosen_bits,
                     sampling_probabilities=draw.sampled_mass, rescored=scores, labels=reader.labels))
    before = time.perf_counter()
    with prism.Artist() as artist:
        encoder = subprocess.Popen(mux_command(movie, wav, prism.WIDTH, prism.HEIGHT), stdin=subprocess.PIPE)
        sheet = Image.new("RGB", (4*400,3*225))
        tick_list = np.linspace(0, reader.ticks-1, 12, dtype=int).tolist()
        for t in range(reader.ticks):
            rgb = np.ascontiguousarray(artist.draw(media.frames[t],media.bands[t]))
            encoder.stdin.write(rgb.tobytes())
            if t in tick_list:
                i = tick_list.index(t)
                sheet.paste(Image.fromarray(rgb).resize((400,225), Image.Resampling.LANCZOS), (400*(i%4),225*(i//4)))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("video export failed")
        sheet.save(args.out/"draw.jpg", quality=94, subsampling=0)
    report = dict(model=decoder.report["name"], checkpoint=file_sha256(args.model/"model.safetensors"),
                  seed=args.seed, temperature=args.temperature, profile="prism",
                  wire=len(reader.wire), ids=len(reader.tokens)-1, ticks=reader.ticks,
                  lengths_supplied=not args.free, received_bytes=cut,
                  prefix_equal=reader.wire[:cut]==original.wire[:cut],
                  inherited_ids=draw.inherited, clock_ids=len(draw.supplied), sampled_ids=len(draw.sampled_mass),
                  observed_end=reader.pending is None, replay=rec,
                  duration=reader.ticks/prism.FPS, sampling_seconds=elapsed,
                  export_seconds=time.perf_counter()-before,
                  source_events=np.count_nonzero(reference,axis=0).tolist(),
                  generated_events=np.count_nonzero(journal,axis=0).tolist(), fields=prism.FIELDS,
                  conditional_bits=-sum(math.log2(v) for v in draw.sampled_mass.values()),
                  raw_bits=sum(draw.chosen_bits.values()), mean_rescore_delta=np.mean(errors),
                  max_rescore_delta=max(errors), movie_sha256=file_sha256(movie))
    print(json.dumps(report, indent=1))
    write_json_atomic(args.out/"performance.json", report)


if __name__ == "__main__":
    main()
