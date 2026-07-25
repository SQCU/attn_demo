import json, os
R="/mnt/dash-crystal-fs/attn_demo-gpu/aurora_probe/repo/logs/"
runs={}
for arm in ("muon","aurora"):
    d=[p for p in os.listdir(R) if p.startswith(f"aurora-probe-{arm}-") and os.path.isdir(R+p)]
    runs[arm]=R+d[0]+"/"
print("both arms are on the SAME (eager) instrumentation path, so these are comparable.")
print("encoder group; ratio = exp_avg_abs_p99 / exp_avg_abs_p50 (the elementwise spread")
print("that is the only thing in the jsonl that a dead-row population could move)")
print(f"{chr(32)*7}" + "".join(f"{a:>14}" for a in ("muon","aurora")) + "   ratio muon/aurora")
S={a:[json.loads(l) for l in open(p+"grad_groups.jsonl")][1:] for a,p in runs.items()}
for i in range(len(S["muon"])):
    st=S["muon"][i]["step"]
    vals=[]
    for a in ("muon","aurora"):
        g=S[a][i]["groups"]["encoder"]
        vals.append(g["exp_avg_abs_p99"]/max(g["exp_avg_abs_p50"],1e-30))
    print(f"  {st:4d} " + "".join(f"{v:14.1f}" for v in vals) + f"      {(vals[0]/vals[1]) if vals[1] else float(chr(110)+chr(97)+chr(110)):6.2f}")
