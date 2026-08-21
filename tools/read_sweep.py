"""Per-variant, budget-bucketed sweep reader (post-run-review compliant)."""
import json, glob, os, sys, statistics

base = os.path.expanduser("~/attn_demo-edm/figures/evidence_sweep")
for tag in sorted(os.listdir(base)):
    d = os.path.join(base, tag)
    matrices = glob.glob(d + "/final_*_live_route_matrix.json")
    if not matrices:
        print(f"{tag}: NO MATRIX"); continue
    m = json.load(open(matrices[0]))
    md, rd = m["measure_distribution"], m["route_distribution"]
    line = [tag]
    for mode in ("ground_truth", "a_only", "b_only", "public"):
        c = md[mode].get("spatial_correlation", {})
        line.append(f"{mode}={c.get('mean', float('nan')):.4f}±{c.get('standard_deviation', 0) or 0:.4f}")
    print(" | ".join(line))
    # per-draw bucketing by rate for b_only/public
    for mode in ("b_only", "public"):
        pairs = []
        for path in sorted(glob.glob(d + f"/{mode}_draw*.json")):
            e = json.load(open(path))
            r = e.get("routing", {}).get("decoded_to_target_row_ratio")
            corr = None
            scales = e.get("image_statistics_by_complete_content_scales") or {}
            if isinstance(scales, dict) and scales:
                deepest = max(scales, key=lambda k: int(k))
                corr = scales[deepest].get("spatial_correlation")
            pairs.append((r, corr))
        lo = [c for r, c in pairs if r is not None and c is not None and r < 0.6]
        hi = [c for r, c in pairs if r is not None and c is not None and r >= 0.6]
        def st(v):
            if not v: return "n=0"
            mu = statistics.mean(v)
            sd = statistics.pstdev(v) if len(v) > 1 else 0.0
            return f"{mu:.4f}±{sd:.4f} n={len(v)}"
        print(f"    {mode}: rate<0.6 {st(lo)} | rate>=0.6 {st(hi)} | raw={[(None if r is None else round(r,2), None if c is None else round(c,3)) for r,c in pairs]}")
