import json, os, torch, glob
R="/mnt/dash-crystal-fs/attn_demo-gpu/aurora_probe/repo/logs/"
runs={}
for arm in ("adam","muon","aurora"):
    d=[p for p in os.listdir(R) if p.startswith(f"aurora-probe-{arm}-") and os.path.isdir(R+p)]
    runs[arm]=R+d[0]+"/"
print("== per-row DRIFT ||W_400 - W_0|| on TALL matrices (neuron = row) ==")
hdr=f"{chr(39)}{chr(39)}"
rows={}
for arm,p in runs.items():
    a=torch.load(p+"state_step000000.pt",map_location="cpu",weights_only=False)["model"]
    b=torch.load(p+"state_step000400.pt",map_location="cpu",weights_only=False)["model"]
    rows[arm]={}
    for k in a:
        if "fused_denseproj_in.weight" not in k: continue
        W0,W1=a[k].float(),b[k].float()
        rows[arm][k]=(W1-W0).norm(dim=-1)
keys=sorted(rows["adam"])
print(f"{chr(32)*44}" + "".join(f"{arm:>26}" for arm in ("adam","muon","aurora")))
for k in keys:
    line=f"  {k.replace(chr(95)+chr(111)+chr(114)+chr(105)+chr(103)+chr(95)+chr(109)+chr(111)+chr(100)+chr(46),chr(39)+chr(39)):42s}"
    for arm in ("adam","muon","aurora"):
        r=rows[arm][k]
        line+=f"  max/min={float(r.max()/r.min()):7.1f} p1/med={float(torch.quantile(r,0.01)/r.median()):5.3f}"
    print(line)
print()
print("== fraction of rows whose drift is below 20% of the median (a starved population) ==")
for arm in ("adam","muon","aurora"):
    fr=[float((rows[arm][k] < 0.2*rows[arm][k].median()).float().mean()) for k in keys]
    print(f"  {arm:8s} " + " ".join(f"{f:.4f}" for f in fr))
