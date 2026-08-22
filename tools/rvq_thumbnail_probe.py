"""Decode the eps-threshold family of each eval image from its RVQ tokens alone.

The information content of the field program is the FAMILY of threshold
maps across the relative-epsilon ladder (~0.03 -> 3.0 RMS), plus the
raw tau (critical-epsilon) surface -- never a single-epsilon grayscale
slice. Structure should persist longest where the image has content.
"""
import json, glob, os, sys
import torch
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from src.dnn.modules.epsilon_ztc_field_rvq import EpsilonZTCFieldRVQ

ckpt = os.path.expanduser(os.environ.get("RVQ_PROBE_CKPT", "~/attn_demo-edm/runs/sit_sparse_multilod_rvq_overfit_2min/final.pt"))
sd = torch.load(ckpt, map_location="cuda", weights_only=False)
state = sd["model_state"]
prefix = "b_epsilon_ztc_estimator.rvq."
sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
stage_count, latent_dim = sub["fsq_down"].shape[0], sub["fsq_down"].shape[1]
m = EpsilonZTCFieldRVQ(
    stage_count, 256, latent_dim, 63, "finite_scalar_residual", None,
    projection=IndependentProjectionConfig(backend="torch_bf16", bias=True),
    device="cuda", dtype=torch.bfloat16,
).cuda()
missing, unexpected = m.load_state_dict(sub, strict=False)
print("missing:", [x for x in missing][:4], "unexpected:", [x for x in unexpected][:4])

base = os.path.expanduser(os.environ.get("PROBE_EVIDENCE", "~/attn_demo-edm/figures/training_evidence/sit_sparse_multilod_rvq_overfit_2min"))
evals = sorted(glob.glob(os.environ.get("RVQ_PROBE_EVAL", base + "/final_*_live_b_only_draw_00/eval.json")))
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
    import math
    ladder = [0.03, 0.1, 0.3, 1.0, 3.0]  # relative epsilons, RMS units
    maps = [torch.sigmoid((tau - math.log(rel)) * precision) for rel in ladder]
    tau_map = (tau - tau.min()) / (tau.max() - tau.min()).clamp_min(1e-6)
    occupancy = maps[2]  # 0.3 RMS panel doubles as the legacy single map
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
    def morton_grid(values):
        g = torch.zeros(2 * side, 2 * side)
        v = values.cpu()
        for i in range(n):
            x, y = int(xs[i]), int(ys[i])
            if x < side and y < side:
                for slot in range(4):
                    g[2 * y + (slot >> 1), 2 * x + (slot & 1)] = v[i, slot]
        return g
    panels = [morton_grid(m) for m in maps] + [morton_grid(tau_map)]
    try:
        from PIL import Image
        tiles = []
        for p in panels:
            arr = (p.clamp(0, 1) * 255).byte().numpy()
            tiles.append(Image.fromarray(arr, mode="L").resize((192, 192), 0))
        strip = Image.new("L", (192 * len(tiles) + 4 * (len(tiles) - 1), 192), 255)
        for i, t in enumerate(tiles):
            strip.paste(t, (i * 196, 0))
        out = os.path.expanduser(os.environ.get("RVQ_PROBE_OUT", "~/attn_demo-edm/figures")) + f"/rvq_threshold_family_doc{doc}.png"
        strip.save(out)
        print("wrote", out, "(panels: eps=0.03,0.1,0.3,1.0,3.0 RMS, then tau surface)")
    except ImportError:
        pass
    q = torch.quantile(grid.flatten(), torch.tensor([0.05, 0.5, 0.95]))
    print(f"doc {doc}: occupancy map {tuple(grid.shape)} p05={q[0]:.3f} p50={q[1]:.3f} p95={q[2]:.3f} spatial_std={grid.std():.4f}")
print("THUMBNAIL_PROBE_DONE")
