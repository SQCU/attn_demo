"""Decode a miniature empty-where map of each eval image from its RVQ tokens alone."""
import json, glob, os, sys
import torch
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from src.dnn.modules.epsilon_ztc_field_rvq import EpsilonZTCFieldRVQ

ckpt = os.path.expanduser("~/attn_demo-edm/runs/sit_sparse_multilod_rvq_overfit_2min/final.pt")
sd = torch.load(ckpt, map_location="cuda", weights_only=False)
state = sd["model_state"]
m = EpsilonZTCFieldRVQ(
    12, 256, 128, 63, "finite_scalar_residual", None,
    projection=IndependentProjectionConfig(backend="torch_bf16", bias=True),
    device="cuda", dtype=torch.bfloat16,
).cuda()
prefix = "b_epsilon_ztc_estimator.rvq."
sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
missing, unexpected = m.load_state_dict(sub, strict=False)
print("missing:", [x for x in missing][:4], "unexpected:", [x for x in unexpected][:4])

base = os.path.expanduser("~/attn_demo-edm/figures/training_evidence/sit_sparse_multilod_rvq_overfit_2min")
evals = sorted(glob.glob(base + "/final_*_live_b_only_draw_00/eval.json"))
d = json.load(open(evals[-1]))
transport = d["compact_route_transport"]
tokens = transport.get("rvq_token_ids_by_document")
if tokens is None:
    sys.exit("no token ids in transport — eval predates the dump")
eps = d["sampled_log_relative_epsilon_by_document"]
print("documents:", len(tokens), "tokens per doc:", [len(t) for t in tokens])

SCALE = 3  # deepest trained scale; ordinals are Morton codes
side = 16  # 16x16 Morton cells at scale 3 covers ordinals 0..255
for doc, ids in enumerate(tokens):
    token_ids = torch.tensor(ids, dtype=torch.int64, device="cuda")
    offsets = torch.tensor([0, len(ids)], dtype=torch.int64, device="cuda")
    counts = torch.tensor([len(ids)], dtype=torch.int32, device="cuda")
    n = side * side
    ordinals = torch.arange(n, dtype=torch.int64, device="cuda")
    scales = torch.full((n,), SCALE, dtype=torch.int64, device="cuda")
    document_offsets = torch.tensor([0, n], dtype=torch.int64, device="cuda")
    field = m.decode(
        token_ids, offsets, counts, document_offsets,
        torch.stack([scales, ordinals], dim=1),
    )
    tau = field.log_critical_epsilon.float()      # [n, 4]
    precision = field.precision.float()           # [n, 4]
    log_eps = float(eps[doc] if isinstance(eps, list) else 0.0)
    occupancy = torch.sigmoid((tau - log_eps) * precision)  # [n, 4]
    # Morton placement: deinterleave ordinal bits to (x, y); each cell's
    # 4 successor channels are its 2x2 children (slot bit0 = dx, bit1 = dy).
    ordinal_values = ordinals.cpu()
    xs = torch.zeros(n, dtype=torch.int64)
    ys = torch.zeros(n, dtype=torch.int64)
    for bit in range(8):
        xs |= ((ordinal_values >> (2 * bit)) & 1) << bit
        ys |= ((ordinal_values >> (2 * bit + 1)) & 1) << bit
    grid = torch.zeros(2 * side, 2 * side)
    occ = occupancy.cpu()
    for i in range(n):
        x, y = int(xs[i]), int(ys[i])
        if x < side and y < side:
            for slot in range(4):
                grid[2 * y + (slot >> 1), 2 * x + (slot & 1)] = occ[i, slot]
    img = (grid.clamp(0, 1) * 255).byte().cpu().numpy()
    try:
        from PIL import Image
        out = os.path.expanduser(f"~/attn_demo-edm/figures/rvq_thumbnail_doc{doc}.png")
        Image.fromarray(img, mode="L").resize((256, 256), 0).save(out)
        print("wrote", out)
    except ImportError:
        pass
    q = torch.quantile(grid.flatten(), torch.tensor([0.05, 0.5, 0.95]))
    print(f"doc {doc}: occupancy map {tuple(grid.shape)} p05={q[0]:.3f} p50={q[1]:.3f} p95={q[2]:.3f} spatial_std={grid.std():.4f}")
print("THUMBNAIL_PROBE_DONE")
