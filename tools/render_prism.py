"""Perform and re-decode Prism. Render actual stereo masters and full RGB frames."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import time
import wave

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.live_guest import av_stage as av
from src.data.live_guest import prism
from src.artifact_publication import write_bytes_atomic, write_json_atomic, file_sha256
from tools.live_source import publish, replay, revision, split_at
from tools.enclosure_releases import groups


def performance(seed):
    rng = Random(seed)
    shape = (16, 16, 16, 4)
    recipe = av.Recipe(av.sample_rules(shape, rng), rng.randbytes(shape[0]*shape[1]))
    n = 24*prism.FPS
    schedules = {k:list(groups(n,seed,k)) for k in ("aot","low","high")}
    lib, guest = av.library(), recipe.rules.guest
    source = prism.Conductor(lib, recipe).advance(n)
    reference = prism.Recorder(guest).capture(source)
    readings = {}
    for name, lengths in schedules.items():
        conductor = prism.Conductor(lib, recipe)
        recorder = prism.Recorder(guest)
        wire,ids,cuts = publish(guest,(recorder.capture(conductor.advance(n)) for n in lengths))
        decoded,spans = replay(wire=wire)
        generated,boundaries = replay(ids=ids)
        trace,received = generated.execute()
        rebuilt,tokens,_ = publish(generated.guest,split_at(received,boundaries))
        readings[name] = dict(wire=wire,tokens=ids,spans=spans,cuts=cuts,
                             byte_exact=rebuilt==wire and decoded==generated,
                             id_exact=tokens==ids and spans==boundaries==lengths,
                             different_commands=int(np.count_nonzero(reference!=received)),
                             different_states=int(np.count_nonzero(source.guest!=trace)))
    return readings, guest, source, reference, trace, received


def wav24(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setparams((2,3,prism.SAMPLE_RATE,0,"NONE",""))
        f.writeframes(pcm.astype("<i4", copy=False).view(np.uint8).reshape(-1, 4)[:,:3].tobytes())


def mux_command(file, pcm, width, height):
    return ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-framerate", str(prism.FPS), "-i", "pipe:0", "-i", str(pcm),
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(file)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=816)
    p.add_argument("--stills", action="store_true")
    p.add_argument("--score-only", action="store_true",help="stop after replaying every command and state")
    args = p.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=False)
    readings, guest, original, reference, trace, received = performance(args.seed)
    print("seed",args.seed,"guest",guest,"ticks",len(trace),"revision",revision(ROOT))
    with (folder/"score.tsv").open("w") as log:
        print("mode","ticks","endID","endByte",sep="\t",file=log)
        for mode,r in readings.items():
            write_bytes_atomic(folder/(mode+".wire"),r["wire"])
            write_bytes_atomic(folder/(mode+".u16"),r["tokens"].tobytes())
            for cut in r["cuts"]:
                print(mode,*cut,sep="\t",file=log)
            print(mode,"releases",len(r["spans"]),"digits",len(r["tokens"])-1,
                  "bytes",len(r["wire"]),"IDs",r["id_exact"],"wire",r["byte_exact"],
                  "command differences",r["different_commands"],"state differences",r["different_states"])
    if args.score_only:
        return
    with prism.Player(guest) as player, prism.Player(guest) as ref:
        show = player.play(received, trace)
        source = ref.play(reference, original.guest)
    pcm_path = folder/"prism.wav"
    wav24(pcm_path, show.pcm)
    pcm = show.pcm.reshape(-1, 2).astype(np.float64)/2**23
    notes = dict(seed=args.seed, data=revision(ROOT), host=revision(Path(av.__file__).parent),
                 raster=[prism.WIDTH,prism.HEIGHT,prism.FPS], frames=len(trace), sample_rate=prism.SAMPLE_RATE,
                 channels=2, depth=24, wav=file_sha256(pcm_path), samples=len(pcm),
                 peak_dbfs=float(20*np.log10(np.abs(pcm).max())),
                 rms_dbfs=(20*np.log10(np.sqrt(np.mean(pcm*pcm, axis=0)))).tolist(),
                 stereo_correlation=float(np.corrcoef(pcm.T)[0,1]), guest=guest,
                 differences={k:int(np.count_nonzero(x != y)) for k,x,y in
                              zip(prism.Performance._fields, source, show)},
                 releases={k:dict(octets=len(v["wire"]), ids=len(v["tokens"])-1,
                                  count=len(v["spans"]), exact_ids=v["id_exact"], exact_bytes=v["byte_exact"],
                                  errors=v["different_commands"]) for k,v in readings.items()})
    selected = [i*480+j for i in range(3) for j in (26, 133, 277, 409)]
    frames, colors, mismatched = [], [], 0
    digest = hashlib.sha256()
    started = time.perf_counter()
    with prism.Artist() as stage:
        notes["graphics"] = stage.device
        print(stage.device, guest, flush=True)
        movie = folder/"prism.mp4"
        if not args.stills:
            encoder = subprocess.Popen(mux_command(movie, pcm_path, prism.WIDTH, prism.HEIGHT), stdin=subprocess.PIPE)
        for i in (selected if args.stills else range(len(trace))):
            color = np.ascontiguousarray(stage.draw(show.frames[i], show.bands[i]))
            data = color.tobytes()
            digest.update(data)
            if not args.stills:
                encoder.stdin.write(data)
            other = stage.draw(source.frames[i], source.bands[i])
            mismatched += int(np.count_nonzero(color != other))
            if i in selected:
                img = Image.fromarray(color)
                img.save(folder/f"frame-{i:04d}.png", compress_level=2)
                frames.append(img.resize((496,279), Image.Resampling.LANCZOS))
                ints = color.astype(np.int32)
                values = ints[...,0]*65536+ints[...,1]*256+ints[...,2]
                colors.append(int(len(np.unique(values))))
            if i%120==0:
                print(f"{i+1} frames  {time.perf_counter()-started:.2f}s", flush=True)
        if not args.stills:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("movie export failed")
            notes["mp4"] = file_sha256(movie)
    board = Image.new("RGB", (4*496,3*279))
    for i, img in enumerate(frames):
        board.paste(img, (i%4*496, i//4*279))
    board.save(folder/"scenes.jpg", quality=95, subsampling=0)
    notes.update(render_seconds=time.perf_counter()-started, rgb_frames=(len(selected) if args.stills else len(trace)),
                 rgb_sha256=digest.hexdigest(), palette_ticks=selected, distinct_colors=colors,
                 mismatched_rgb_components=mismatched)
    print(json.dumps(notes, indent=1))
    write_json_atomic(folder/"performance.json", notes)


if __name__ == "__main__":
    main()
