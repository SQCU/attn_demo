"""Render the sweep's trunk figures from the per-variant route matrices."""
import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = os.path.expanduser("~/attn_demo-edm/figures/evidence_sweep")
out = os.path.expanduser("~/attn_demo-edm/figures/evidence_sweep/trunk_figures")
os.makedirs(out, exist_ok=True)
tags = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and d != "trunk_figures")
modes = ["ground_truth", "a_only", "b_only", "public"]
colors = {"ground_truth": "#444", "a_only": "#2a6", "b_only": "#a52", "public": "#26a"}
stats = {}
for tag in tags:
    ms = glob.glob(f"{base}/{tag}/final_*_route_matrix.json")
    if not ms:
        continue
    d = json.load(open(ms[0]))
    stats[tag] = {}
    for mode in modes:
        md = d["measure_distribution"].get(mode, {}).get("spatial_correlation", {})
        stats[tag][mode] = (md.get("mean"), md.get("standard_deviation"))
fig, ax = plt.subplots(figsize=(10, 4.5))
width = 0.2
xs = range(len(tags))
for k, mode in enumerate(modes):
    means = [stats[t][mode][0] or 0 for t in tags]
    stds = [stats[t][mode][1] or 0 for t in tags]
    ax.bar([x + (k - 1.5) * width for x in xs], means, width, yerr=stds,
           capsize=3, label=mode, color=colors[mode])
ax.set_xticks(list(xs)); ax.set_xticklabels(tags)
ax.set_ylabel("spatial correlation"); ax.set_ylim(0, 1.05)
ax.set_title("Post-purge sweep: route-mode correlation by variant (8 draws, mean±std)")
ax.legend(ncol=4); ax.grid(alpha=0.3, axis="y")
for k, t in enumerate(tags):
    gt = stats[t]["ground_truth"][0]
    if gt:
        ax.annotate(f"{gt:.4f}", (k - 1.5 * width, gt), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=7)
fig.tight_layout(); fig.savefig(out + "/sweep_trunk_modes.png", dpi=110); plt.close(fig)

# GT/a_only zoom to show 'best-ever trunk' claim honestly
fig, ax = plt.subplots(figsize=(8, 4))
for mode in ("ground_truth", "a_only"):
    means = [stats[t][mode][0] or 0 for t in tags]
    stds = [stats[t][mode][1] or 0 for t in tags]
    ax.errorbar(tags, means, yerr=stds, fmt="o-", capsize=4, label=mode, color=colors[mode])
ax.axhline(0.9881, ls="--", lw=0.8, color="#999")
ax.annotate("pre-purge best GT (0.9881, run 937)", (0.02, 0.9881),
            xycoords=("axes fraction", "data"), fontsize=8,
            textcoords="offset points", xytext=(0, 4), color="#666")
ax.set_ylim(0.9, 1.0); ax.set_ylabel("spatial correlation")
ax.set_title("Trunk detail: GT and a_only across variants")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out + "/sweep_trunk_detail.png", dpi=110); plt.close(fig)
print("rendered:", sorted(os.listdir(out)))
for t in tags:
    print(t, {m: stats[t][m] for m in modes})
