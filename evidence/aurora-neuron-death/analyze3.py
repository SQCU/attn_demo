import json, os
R="/mnt/dash-crystal-fs/attn_demo-gpu/aurora_probe/repo/logs/"
runs={}
for arm in ("adam","muon","aurora"):
    d=[p for p in os.listdir(R) if p.startswith(f"aurora-probe-{arm}-") and os.path.isdir(R+p)]
    runs[arm]=R+d[0]+"/"
for arm,p in runs.items():
    lines=[json.loads(l) for l in open(p+"grad_groups.jsonl")]
    h=lines[0]; steps=lines[1:]
    print("="*70); print(arm.upper(), "fused=",h.get("fused"), "npz=", os.path.exists(p+"grad_groups_arrays.npz"))
    last=steps[-1]
    g=last["groups"]["encoder"]
    print("  step",last["step"],"encoder group keys:",sorted(g))
    for k in sorted(g): print(f"     {k:22s} {g[k]:.6g}")
