import json, torch, math
R="/mnt/dash-crystal-fs/attn_demo-gpu/aurora_probe/repo/logs/"
runs={"adam":"aurora-probe-adam-d429dac4-bff1-4628-8473-8173be82e1e0",
      "aurora":"aurora-probe-aurora-515f70ac-fce0-4c84-a711-263ced8db804"}
for name,d in runs.items():
    a=torch.load(R+d+"/state_step000000.pt",map_location="cpu",weights_only=False)["model"]
    b=torch.load(R+d+"/state_step000400.pt",map_location="cpu",weights_only=False)["model"]
    print("="*76); print(name.upper())
    for k in a:
        if not k.endswith(".weight"): continue
        W0,W1=a[k].float(),b[k].float()
        if W0.ndim!=2: continue
        m,n=W0.shape
        if m<=n: continue          # tall matrices only -- where the claim lives
        r=(W1-W0).norm(dim=-1)
        med=r.median()
        frac_dead=(r < 0.1*med).float().mean().item()
        print(f"  {k.replace(chr(39),chr(39)):58s} [{m},{n}] "
              f"rowdrift min/med/max = {r.min():.3e}/{med:.3e}/{r.max():.3e} "
              f"max/min={float(r.max()/r.min().clamp(min=1e-30)):9.1f} "
              f"frac<0.1*med={frac_dead:.4f}")
