"""Publish a scorecard and compact metrics from the complete grid receipts."""
from __future__ import annotations

import argparse
from functools import cache
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

from codec.repository_paths import ROOT
from src.artifact_publication import atomic_binary_publication, write_json_atomic, write_text_atomic
from src.literal_json import literal_json_loads


def load(folder, mode):
    return [literal_json_loads(p.read_text()) for p in sorted(folder.glob(mode+"-*.json"))]


def summarize(train, profile, prefixes, draws):
    fit = next(r for r in train if r["rank"]==0)
    updates,curve = fit["updates"],fit["curve"]
    pre,post = curve[0],curve[-1]
    timings = profile["timings"]
    initial,final = pre["held"],post["held"]
    sphere = [fit["initial_sphere"],*(u["sphere"] for u in updates)]
    checks = [r["other_suffix"] for r in prefixes]
    unique = [r for r in prefixes if not r["feature"]]
    samples = [s for r in draws if not r["feature"] for s in r["samples"]]
    errors = [r[k]["nonfinite"] for r in prefixes for k in ("original","repeat","other_suffix")]
    seconds = sum(u["seconds"] for u in updates)
    ids = sum(u["train"]["count"] for u in updates)
    return dict(training_revision=fit["code"],evaluation_revision=profile["code"],source=fit["source"],
        ranks=len(train),params=fit["inventory"]["total"]+fit["inventory"]["vocabulary"],
        updates=len(updates),train_ids=ids,step_seconds=seconds,ids_s=ids/seconds,
        median_seconds=median(u["seconds"] for u in updates),
        useful_training_tflops=sum(u["seconds"]*u["useful_tflops"] for u in updates)/seconds,
        peak_mlx=max(r["memory"]["mlx_peak"] for r in train),
        norm_errors={k:max(p[k] for p in sphere) for k in sphere[0]},
        initial=initial["bits"],final=final,context_initial=pre["context"]["bits"],
        context_final=post["context"]["bits"],restored=unique[0]["restored"]["bits"],
        prefix_ranks=len(prefixes),changed_ids=sum(sum(r["changed_inputs"]) for r in unique),
        prefix_logits=sum(r["other_suffix"]["prefix_logits"]["elements"] for r in unique),
        nonfinite=sum(sum(m.values()) for m in errors),
        max_abs={k:max(r[k]["max_abs"] for r in checks)
                 for k,v in checks[0].items() if isinstance(v,dict) and "max_abs" in v},
        max_suffix_cotangent=max(r["suffix_cotangent_max"] for r in checks),
        drawn_ids=sum(len(s["events"]) for s in samples),
        partial_cuts=sum(s["partial_cuts"] for s in samples),
        byte_prefix_disagreements=sum(s["byte_prefix_disagreements"] for s in samples),
        draws={s["section"]:{k:s[k] for k in ("episode","equal_tokens","equal_bindings","equal_wire")}
               for s in samples},
        rates={k:r["aggregate_tflops"] for k,r in timings.items()},
        latency_ms={k:1000*r["seconds"] for k,r in timings.items()})


@cache
def font(size, bold):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype(str(Path("/System/Library/Fonts/Supplemental")/name),size*2)


def scorecard(fit, data, target):
    ink,muted,line = "#112d3f","#456070","#cedbdc"
    blue,teal,coral = "#295eaa","#087267","#bd501b"
    im = Image.new("RGB",(2880,1900),"#fafaf6")
    draw = ImageDraw.Draw(im)
    def label(x,y,s,size=18,color=ink,bold=False,anchor="lm"):
        draw.text((round(2*x),round(2*y)),s,fill=color,font=font(size,bold),anchor=anchor)
    def stroke(points,color=line,width=1):
        draw.line([(round(2*x),round(2*y)) for x,y in points],fill=color,width=width*2,joint="curve")
    label(56,43,"ATTN_DEMO    /    PAL STREAMS                                          12 APPLE M6    ·    4 FEATURE SHARDS    ×    3 SEQUENCE PARTITIONS",17,teal,True)
    label(54,104,"Next-token learning on sparse audiovisual programs",43,ink,True)
    label(56,157,f"{data['params']:,} parameters     /     {data['train_ids']:,} targets     /     {data['updates']} updates     /     {data['ids_s']:,.0f} targets per training second",23,muted)
    stroke([(56,194),(1384,194)])
    curve = fit["curve"]
    label(56,235,"Held-out bits per ID",25,ink,True)
    label(56,273,"Full vocabulary",18,blue,True)
    label(234,273,"Legal IDs only",18,teal,True)
    x = lambda step:96+step/data["updates"]*535
    y = lambda value:594-value*24
    for v in range(0,13,3):
        stroke([(96,y(v)),(631,y(v))])
        label(78,y(v),str(v),16,muted,anchor="rm")
    for step in range(0,data["updates"]+1,max(1,data["updates"]//6)):
        label(x(step),619,str(step),16,muted,anchor="mm")
    label(363,653,"Optimizer update",17,muted,anchor="mm")
    for legal,color in [(False,blue),(True,teal)]:
        def value(p):
            return (p["held"]["legal"] if legal else p["held"])["bits"]
        points = [(x(p["step"]),y(value(p))) for p in curve]
        stroke(points,color,3)
        for a,b in points:
            draw.ellipse((2*a-7,2*b-7,2*a+7,2*b+7),fill=color)
        label(644,points[-1][1],f"{value(curve[-1]):.2f}",17,color,True)
    label(753,235,"Useful grid throughput",25,ink,True)
    label(753,273,"Aggregate TFLOP/s     ·     4,096 input rows per partition",18,muted)
    rates = data["rates"]
    bars = [("Local SwiGLU",rates["local_swiglu"],teal),
            ("Queued FFN pair",rates["queued_pair"],teal),
            ("Serial FFN pair",rates["serial_pair"],teal),
            ("Long forward",rates["forward_1"],blue),
            ("Ragged forward",rates["forward_4"],blue),
            ("Training update",data["useful_training_tflops"],coral)]
    span = max(v for _,v,_ in bars)
    for i,(name,val,c) in enumerate(bars):
        top = 327+53*i
        label(753,top,name,18,ink)
        end = 937+340*val/span
        stroke([(937,top),(end,top)],c,19)
        label(end+12,top,f"{val:.2f}",18,c,True)
    label(753,653,"Training includes rematerialization, communication and Adam.",17,muted)
    stroke([(56,692),(1384,692)])
    label(56,735,"Frozen-checkpoint replay",25,ink,True)
    label(56,777,f"Changed {data['changed_ids']:,} suffix IDs across all three partitions.",19,muted)
    label(56,812,f"Maximum change over {data['prefix_logits']:,} prefix logits",18,ink)
    label(663,812,f"{data['max_abs']['prefix_logits']:.3g}",21,teal,True,"rm")
    grads = max(v for k,v in data["max_abs"].items() if k.startswith("gradient_"))
    label(56,845,"Maximum change in the prefix-loss gradients",18,ink)
    label(663,845,f"{grads:.3g}",21,teal,True,"rm")
    label(753,735,"Maximum row norm error",25,ink,True)
    for i,(key,title) in enumerate([("master","FP32 masters"),("raw_nvfp4","After NVFP4 rounding"),
                                    ("corrected_nvfp4","After the weight-only correction")]):
        peak = data["norm_errors"]["max_"+key+"_norm_error"]
        label(753,777+34*i,title,18)
        label(1384,777+34*i,f"{peak:.2e}",19,teal,True,"rm")
    label(56,908,"Six held-out programs. Full-vocabulary loss drives training. Legal-ID scores renormalize the same logits inside the current reader obligation.",16,muted)
    with atomic_binary_publication(target) as handle:
        im.resize((1800,1188),Image.Resampling.LANCZOS).save(handle,format="PNG")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("train","profile","prefix","draw","output"):
        cli.add_argument(flag,type=Path)
    args = cli.parse_args()
    training = load(args.train,"train")
    profile = next(p for p in load(args.profile,"profile") if p["rank"]==0)
    draws = load(args.draw,"draw")
    result = summarize(training,profile,load(args.prefix,"prefix"),draws)
    write_json_atomic(args.output/"summary.json",result)
    scorecard(next(t for t in training if t["rank"]==0),result,args.output/"grid.png")
    samples = {s["section"]:s for rank in draws if not rank["feature"] for s in rank["samples"]}
    template = (ROOT/"viewer"/"live"/"pal.html").read_text()
    payload = json.dumps(samples,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    write_text_atomic(args.output/"inspect.html",template.replace("__TRACES__",payload))


if __name__ == "__main__":
    main()
