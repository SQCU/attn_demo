"""Publish the training material, sampled target coverage and progressive error."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import math
import wave

from PIL import Image, ImageChops, ImageDraw, ImageFont

from src.artifact_publication import write_json_atomic, atomic_binary_publication
from src.data.live_guest.pal import CLOCK, PERIOD, WIDTH, HEIGHT, RATE
from src.data.pal_render import movie
from src.literal_json import literal_json_loads


def load(path):
    return literal_json_loads(path.read_text())


def panel(docs, root, stem):
    size = WIDTH*HEIGHT*3
    for doc in docs:
        path = root/str(doc["episode"])
        with (path/(stem+".rgb")).open("rb") as f:
            for _ in range(doc["clock_samples"]):
                yield Image.frombytes("RGB",(WIDTH,HEIGHT),f.read(size))


def comparison(docs,root):
    styles = [ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf",n) for n in (16,23,30)]
    native,decoded = (panel(docs,root,k) for k in ("reference","decoded"))
    for doc in docs:
        ep = doc["episode"]
        fixed = Image.frombytes("RGB",(WIDTH,HEIGHT),(root/str(ep)/"static.rgb").read_bytes())
        labels = ("01    Native colour field","02    Decoded I + M","03    Appearance alone",
                  "04    4× signed change from appearance")
        for i in range(doc["clock_samples"]):
            rgb,inv = next(native),next(decoded)
            delta = ImageChops.subtract(inv,fixed,scale=0.25,offset=128)
            tile = Image.new("RGB",(1280,940),"#0c1726")
            p = ImageDraw.Draw(tile)
            p.text((28,17),"Training material    /    42 independent PAL programs",font=styles[2],fill="#f1f5f7")
            p.text((1252,32),f"Episode {ep:02d}     •     tick {i+1} of {doc['clock_samples']}",
                   fill="#59e4bd",font=styles[1],anchor="rm")
            for j,(frame,label) in enumerate(zip((rgb,inv,fixed,delta),labels)):
                x,y = 28+622*(j%2),66+424*(j//2)
                p.text((x,y),label,font=styles[1],fill="#b8cadd")
                tile.paste(frame.resize((600,375),Image.Resampling.NEAREST),(x,y+32))
            p.text((28,909),"Audio from decoded chirplets    /    Chronological within each clip    /    All fields are data, before generation.",
                   font=styles[0],fill="#b8cadd")
            yield tile


def exposure(folder, all_docs, fit):
    indexes = defaultdict(list)
    observed = [Counter() for _ in fit["updates"]]
    before,after = [],[]
    for path in sorted(folder.glob("exposure-*.json")):
        r = load(path)
        before.append(r["before"]["bits"])
        after.append(r["after"]["bits"])
        if r["feature"]:
            continue
        for step in r["steps"]:
            observed[step["step"]-1].update(step["counts"])
        for step,cover,slot,row,episode,start,n in r["spans"]:
            indexes[episode].append((start,start+n))
    gaps = []
    total = 0
    for d in all_docs:
        if d["episode"] not in fit["train_episodes"]:
            continue
        left = 0
        for a,b in sorted(indexes[d["episode"]]):
            gaps.append(max(a-left,0))
            left = max(left,b)
        gaps.append(sum(v["ids"] for v in d["rates"].values())-left)
        total += sum(v["ids"] for v in d["rates"].values())
    diff = Counter()
    aggregate = Counter()
    for counts,record in zip(observed,fit["updates"],strict=True):
        data = record["train"]
        aggregate.update(counts)
        for name,n in counts.items():
            row = data[name] if name in ("metadata","values") else data["regions"][name]
            diff[name] += abs(n-row["count"])
    missing = sum(gaps)
    return dict(total=total,unique=total-missing,unseen=missing,coverage=(total-missing)/total,
                appearances=aggregate["metadata"]+aggregate["values"],counts=aggregate,
                max_gap=max(gaps),count_distance=diff,archived_first=fit["updates"][0]["train"]["bits"],
                before=[min(before),max(before)],after=[min(after),max(after)])


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("root","out","ffmpeg"):
        cli.add_argument(name,type=Path)
    a = cli.parse_args()
    root = a.root/"fields"
    out = a.out
    out.mkdir(exist_ok=True,parents=True)
    fit = load(a.root/"unit24"/"train-0.json")
    all_docs = sorted((load(p) for p in root.glob("*/fields.json")),key=lambda x:x["episode"])
    docs = [d for d in all_docs if d["episode"] in fit["train_episodes"]]
    frames = sum(d["clock_samples"] for d in all_docs)
    video = {}
    for name in all_docs[0]["video"]:
        rows = [d["video"][name] for d in all_docs]
        bits = sum(r["bits"] for r in rows)
        n = frames*WIDTH*HEIGHT
        mse = sum(r["sse"] for r in rows)/(3*n)
        dmse = sum(r["delta_sse"] for r in rows)/(3*(frames-len(rows))*WIDTH*HEIGHT)
        video[name] = dict(ids=sum(r["ids"] for r in rows),bits=bits,bpp=bits/n,mse=mse,
                           temporal_delta_mse=dmse,psnr=10*math.log10(255**2/mse))
    audio = {}
    for name in all_docs[0]["audio"]:
        bits = sum(d["audio"][name]["bits"] for d in all_docs)
        energy = sum(d["pcm_energy"] for d in all_docs)
        sse = sum(d["audio"][name]["sse"] for d in all_docs)
        audio[name] = dict(bits=bits,snr=10*math.log10(energy/sse))
    exposure_summary = exposure(a.root/"conditional"/"training_windows",all_docs,fit)
    wrong = Counter()
    events = []
    for doc in docs:
        episode = doc["episode"]
        rows = load(root/str(episode)/"events.json")
        events.extend([[episode,*row] for row in rows])
        wrong.update(doc["discrepancies"])
    fields = defaultdict(Counter)
    for *_,name,address,num,p,q in events:
        fields[name]["value" if address is not None else "other"] += 1
    summary = dict(coverage=exposure_summary,frames=frames,training_frames=sum(d["clock_samples"] for d in docs),
                   first_ids=len(events),fields=fields,distance=wrong,video=video,audio=audio)
    write_json_atomic(out/"case.json",summary)
    write_json_atomic(out/"decisions.json",dict(columns=["episode","partition","cover","slot","local_row","offset",
                      "input","target","field","coordinate","integer","initial_bits","trained_bits"],
                      rows=sorted(events,key=lambda r:r[1:5])),indent=None)
    print(exposure_summary,len(events),wrong,flush=True)
    fps = f"{CLOCK}/{PERIOD}"
    for name in ("reference","decoded"):
        path = out/(name+".wav")
        with atomic_binary_publication(path) as f,wave.open(f,"wb") as w:
            w.setparams((1,2,RATE,0,"NONE",""))
            for d in docs:
                w.writeframesraw((root/str(d["episode"])/(name+".s16")).read_bytes())
        movie(a.ffmpeg,out/(name+".mp4"),panel(docs,root,name),fps,(WIDTH,HEIGHT),path)
    movie(a.ffmpeg,out/"fields.mp4",comparison(docs,root),fps,(1280,940),out/"decoded.wav")


if __name__=="__main__":
    main()
