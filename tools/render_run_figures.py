import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = os.path.expanduser("~/attn_demo-edm/runs/sit_sparse_multilod_rvq_overfit_2min")
ev = os.path.expanduser("~/attn_demo-edm/figures/training_evidence/sit_sparse_multilod_rvq_overfit_2min")
out = os.path.expanduser("~/attn_demo-edm/figures/gpt_task_run_20260821")
os.makedirs(out, exist_ok=True)

rows = [json.loads(x) for x in open(run + "/training.jsonl") if x.strip()]
steps = [r.get("step") for r in rows]

def series(key):
    return [r.get(key) for r in rows]

# 1. Fit curves (log scale)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for key, label in (
    ("a_epsilon_ztc_field_fit_loss", "A field fit"),
    ("b_epsilon_ztc_field_fit_loss", "B field fit"),
    ("epsilon_ztc_field_rvq_fit_loss", "total rvq fit"),
):
    ys = series(key)
    pts = [(s, y) for s, y in zip(steps, ys) if y is not None and s is not None]
    if pts:
        ax[0].plot([p[0] for p in pts], [p[1] for p in pts], label=label)
ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_title("Field-program fit (GPT task engaged)")
ax[0].legend(); ax[0].grid(alpha=0.3)
for key, label in (
    ("a_epsilon_ztc_latent_fit_loss", "A latent fit"),
    ("b_epsilon_ztc_latent_fit_loss", "B latent fit"),
):
    ys = series(key)
    pts = [(s, y) for s, y in zip(steps, ys) if y is not None and s is not None]
    if pts:
        ax[1].plot([p[0] for p in pts], [p[1] for p in pts], label=label)
ax[1].set_yscale("log"); ax[1].set_xlabel("step"); ax[1].set_title("Latent transport fit (prefix dropout active)")
ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out + "/fit_curves.png", dpi=110); plt.close(fig)

# 2. NLL / accuracy curves
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for key, label in (("b_epsilon_ztc_target_nll", "B target NLL (bits proxy)"),
                   ("a_epsilon_ztc_distillation_nll", "A distillation NLL")):
    ys = series(key)
    pts = [(s, y) for s, y in zip(steps, ys) if y is not None and s is not None]
    if pts:
        ax[0].plot([p[0] for p in pts], [p[1] for p in pts], label=label)
ax[0].set_xlabel("step"); ax[0].set_title("Successor NLL"); ax[0].legend(); ax[0].grid(alpha=0.3)
for key, label in (("b_epsilon_ztc_target_accuracy", "B accuracy"),
                   ("a_epsilon_ztc_target_accuracy", "A accuracy")):
    ys = series(key)
    pts = [(s, y) for s, y in zip(steps, ys) if y is not None and s is not None]
    if pts:
        ax[1].plot([p[0] for p in pts], [p[1] for p in pts], label=label)
ax[1].set_xlabel("step"); ax[1].set_title("Successor accuracy"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out + "/nll_curves.png", dpi=110); plt.close(fig)

# 3. Route-mode bars with std + row-ratio (rate) from final matrix
matrix = sorted(glob.glob(ev + "/final_*_live_route_matrix.json"), key=os.path.getmtime)[-1]
d = json.load(open(matrix))
modes = ["ground_truth", "a_only", "b_only", "public"]
corr_m, corr_s, rate_m, rate_s = [], [], [], []
for mode in modes:
    md = d["measure_distribution"][mode].get("spatial_correlation", {})
    corr_m.append(md.get("mean", 0.0) or 0.0); corr_s.append(md.get("standard_deviation", 0.0) or 0.0)
    rd = d["route_distribution"][mode]["decoded_to_target_row_ratio"]
    rate_m.append(rd.get("mean", 0.0) or 0.0); rate_s.append(rd.get("standard_deviation", 0.0) or 0.0)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(modes, corr_m, yerr=corr_s, capsize=4, color=["#444", "#2a6", "#a52", "#26a"])
ax[0].set_title("Spatial correlation by route mode (8 draws, mean±std)"); ax[0].grid(alpha=0.3, axis="y")
ax[1].bar(modes, rate_m, yerr=rate_s, capsize=4, color=["#444", "#2a6", "#a52", "#26a"])
ax[1].set_title("Decoded/target row ratio (rate)"); ax[1].grid(alpha=0.3, axis="y")
for a in ax: a.tick_params(axis="x", rotation=15)
fig.tight_layout(); fig.savefig(out + "/route_modes.png", dpi=110); plt.close(fig)

# 4. Rate curve: per-scale occupancy GT vs A vs B from the eval log lines
import re
occ = {"scale": [], "GT": [], "A": [], "B": []}
for line in open(run.replace("runs/sit_sparse_multilod_rvq_overfit_2min", "runs/overfit.log")):
    m = re.search(r"scale (\d+) is not GT-commensurate: GT_occupancy=([\d.]+) A_occupancy=([\d.]+) B_occupancy=([\d.]+)", line)
    if m:
        occ["scale"].append(int(m.group(1))); occ["GT"].append(float(m.group(2)))
        occ["A"].append(float(m.group(3))); occ["B"].append(float(m.group(4)))
if occ["scale"]:
    tail = min(len(occ["scale"]), 12)
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, color in (("GT", "#444"), ("A", "#2a6"), ("B", "#a52")):
        ax.plot(occ["scale"][-tail:], occ[key][-tail:], "o-", label=key, color=color, alpha=0.8)
    ax.set_xlabel("scale"); ax.set_ylabel("occupancy"); ax.set_title("Occupancy rate curve by scale (final evals)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out + "/rate_by_scale.png", dpi=110); plt.close(fig)
print("FIGURES:", sorted(os.listdir(out)))
