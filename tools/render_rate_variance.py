import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ev = os.path.expanduser("~/attn_demo-edm/figures/training_evidence/sit_sparse_multilod_rvq_overfit_2min")
out = os.path.expanduser("~/attn_demo-edm/figures/breadth_decode_run_20260821")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
colors = {"a_only": "#2a6", "b_only": "#a52", "public": "#26a"}
for mode, color in colors.items():
    ratios, rows_per_doc = [], []
    for path in sorted(glob.glob(ev + f"/final_evaluation_step_000945_live_{mode}_draw_0*/eval.json")):
        d = json.load(open(path))
        routing = d.get("routing", {})
        r = routing.get("decoded_to_target_row_ratio")
        if r is not None:
            ratios.append(float(r))
        for doc_rows in routing.get("decoded_rows_by_document_and_scale", []):
            rows_per_doc.append(sum(doc_rows))
    if ratios:
        ax[0].plot(range(len(ratios)), ratios, "o-", color=color, label=f"{mode} (std {torch_std(ratios):.3f})" if False else mode, alpha=0.8)
    if rows_per_doc:
        ax[1].scatter([mode] * len(rows_per_doc), rows_per_doc, color=color, alpha=0.6, s=18)
ax[0].set_xlabel("draw"); ax[0].set_ylabel("decoded/target row ratio")
ax[0].set_title("Rate per draw (the rate measure and its variation)")
ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].set_ylabel("decoded rows per document")
ax[1].set_title("Per-document decoded rows across draws"); ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(out + "/rate_variance.png", dpi=110)
print("wrote", out + "/rate_variance.png")
