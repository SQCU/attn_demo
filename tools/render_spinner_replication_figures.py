import json, glob, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

base = os.path.expanduser("~/attn_demo-edm/figures/spinner_replication")
out = base + "/figures"
os.makedirs(out, exist_ok=True)
agg = json.load(open(base + "/sweep_aggregate.json"))
anchors = ["0.0001","0.0003","0.001","0.003","0.01","0.03","0.1","0.3","1.0"]

# F1: IoU per anchor, shared vs perscale, with per-seed scatter (P1)
fig, ax = plt.subplots(figsize=(8, 4.5))
xs = range(len(anchors))
for form, color in (("shared", "#2a6"), ("perscale", "#a52")):
    means = [agg[form]["iou_per_anchor_mean"][a] for a in anchors]
    ax.plot(xs, means, "o-", color=color, label=f"{form} (mean of 4 seeds)")
control = json.load(open(base + "/control/receipt.json"))
ax.plot(xs, [control["support_overlap_iou_per_anchor"][a] for a in anchors],
        "k--", lw=0.8, label="baseline seed 0 (2026-08-20)")
ax.axhspan(0.55, 0.65, color="#a52", alpha=0.08, label="P1 registered range")
ax.set_xticks(list(xs)); ax.set_xticklabels(anchors, rotation=30)
ax.set_ylabel("support IoU vs GT"); ax.set_ylim(0.35, 0.7)
ax.set_title("P1: sandwich support IoU per anchor — shared vs per-scale banks")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(out + "/p1_iou.png", dpi=110); plt.close(fig)

# F2: bytes ratio per seed (P2)
fig, ax = plt.subplots(figsize=(7, 4))
width = 0.35
seeds = ["s0", "s1", "s2", "s3"]
for k, (form, color) in enumerate((("shared", "#2a6"), ("perscale", "#a52"))):
    ratios = agg[form]["bytes_ratio_per_seed"]
    ax.bar([x + (k - 0.5) * width for x in range(4)], ratios, width,
           color=color, label=form)
ax.axhline(1.12, ls="--", color="#c33", lw=1, label="P2 bound (1.12x)")
ax.axhline(1.246, ls=":", color="#666", lw=1, label="registered baseline (1.246x)")
ax.set_xticks(range(4)); ax.set_xticklabels(seeds)
ax.set_ylabel("nonsense bytes / gt bytes")
ax.set_title("P2: nonsense video size ratio by seed")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(out + "/p2_bytes.png", dpi=110); plt.close(fig)

# F3: spectra comparison (P4)
transformer = json.load(open(base + "/transformer_arm/report.json"))
sandwich = {"pose24": {"period_4px":0.39,"period_8px":0.24,"period_16px":0.37,"period_32px":0.75,"period_64px":1.51,"period_128px":10.76},
            "pose80": {"period_4px":1.48,"period_8px":1.78,"period_16px":7.01,"period_32px":8.67,"period_64px":1.25,"period_128px":15.83}}
periods = ["period_4px","period_8px","period_16px","period_32px","period_64px","period_128px"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, pose_key, frame in ((axes[0], "pose24", 24), (axes[1], "pose80", 80)):
    pose = next(p for p in transformer["poses"] if p["frame"] == frame)
    tvals = [pose["lattice_spectrum"][k]["peak_to_median"] for k in periods]
    svals = [sandwich[pose_key][k] for k in periods]
    x = range(len(periods))
    ax.bar([i - 0.2 for i in x], tvals, 0.4, color="#26a", label="random transformer")
    ax.bar([i + 0.2 for i in x], svals, 0.4, color="#2a6", label="plain sandwich")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_yscale("log"); ax.set_xticks(list(x))
    ax.set_xticklabels([k.replace("period_","") for k in periods], rotation=30)
    ax.set_title(f"axis-aligned peak/annulus, θ={pose['theta_degrees']:.0f}°")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
fig.suptitle("P4: brick-period axis-aligned spectral peaks (content rotated off-axis)")
fig.tight_layout(); fig.savefig(out + "/p4_spectra.png", dpi=110); plt.close(fig)

# F3b: transformer output images
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, frame in zip(axes, (0, 24, 80)):
    img = torch.load(base + f"/transformer_arm/output_image_pose{frame}.pt")
    img = (img - img.min()) / (img.max() - img.min())
    ax.imshow(img.numpy(), cmap="gray"); ax.set_title(f"pose {frame}")
    ax.axis("off")
fig.suptitle("Random-init transformer output images (normalized)")
fig.tight_layout(); fig.savefig(out + "/p4_outputs.png", dpi=110); plt.close(fig)

# F4: iso exclusive support + cosine summary (P5, P4b)
iso = json.load(open(base + "/iso/receipt_iso.json"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
norm_only = [iso["exclusive_support_per_anchor"]["norm_only"][a] for a in anchors]
both = [iso["exclusive_support_per_anchor"]["both"][a] for a in anchors]
axes[0].bar(range(len(anchors)), both, color="#888", label="kept by both")
axes[0].bar(range(len(anchors)), norm_only, bottom=both, color="#a52", label="norm-only")
axes[0].set_xticks(range(len(anchors))); axes[0].set_xticklabels(anchors, rotation=30)
axes[0].set_title("P5: isoluminant support by statistic (amax-only = 0 at every anchor)")
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis="y")
poses = transformer["poses"]
labels = [f"θ={p['theta_degrees']:.0f}°" for p in poses]
same = [p["identical_patch_cosine"]["mean"] for p in poses]
rand = [p["random_pair_cosine"]["mean"] for p in poses]
x = range(len(poses))
axes[1].bar([i - 0.2 for i in x], same, 0.4, color="#26a", label="identical patches")
axes[1].bar([i + 0.2 for i in x], rand, 0.4, color="#999", label="random pairs")
axes[1].set_ylim(0.9, 1.0); axes[1].set_xticks(list(x)); axes[1].set_xticklabels(labels)
axes[1].set_title("P4: cross-position output cosine")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(out + "/p5_p4_support_cosine.png", dpi=110); plt.close(fig)
print(sorted(os.listdir(out)))
