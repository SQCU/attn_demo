import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dragonviews                                                       # noqa: E402
import serializer                                                        # noqa: E402
from codec.codec import Codec                                            # noqa: E402
from codec.spec import load                                              # noqa: E402
from codec.train import make_cache                                       # noqa: E402
from codec.masks import pad_to                                           # noqa: E402


def entropy_bits(counts):
    p = counts / counts.sum().clamp(min=1)
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--config", default="configs/dragon_views.json")
    ap.add_argument("--views", type=int, default=256)
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--renders", type=int, default=8)
    ap.add_argument("--defpoints", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="eval_out")
    a = ap.parse_args()
    dev = torch.device(a.device)
    spec = load(a.config)
    B = spec.mask.block
    T = spec.codebook.tokens
    S = spec.codebook.stages

    torch.manual_seed(0)
    model = Codec(spec, k=3).to(dev)
    if a.ckpt:
        state = torch.load(a.ckpt, map_location=dev, weights_only=True)
        state = {k.replace("._orig_mod.", "."): v for k, v in state.items()}
        model.load_state_dict(state)
    model.eval()
    sheets = dragonviews.sheet_pool(6, a.seed, dev)
    os.makedirs(a.out, exist_ok=True)
    report = {"ckpt": a.ckpt, "views": a.views}

    ids_all, feat_q, feat_z, params_all = [], [], [], []
    def_err, ras_err = [], []
    bud_err = {}
    per_view = 0
    with torch.no_grad():
        for lo in range(0, a.views, 16):
            imgs, params = dragonviews.views(sheets, 16, a.side, a.side,
                                             a.seed * 1000 + lo, dev)
            coef = serializer.useful_serializer(imgs, spec.field.levels)
            per_view = coef.shape[1]
            x_lengths = [per_view] * 16
            cache = make_cache(x_lengths, spec, dev)
            bricks = coef.reshape(-1, coef.shape[-1])
            ords = torch.arange(per_view, device=dev).repeat(16)
            query = model.encoder(bricks, ords, cache["m_x"], cache["readout"],
                                  cache["n_x"])
            ids, zst, _ = model.book.residual(query, S)
            ids_all.append(ids.reshape(16, T, S).cpu())
            v = model.book.synthesis(ids)                       # [16*T, S, dim]
            feat_z.append(v.reshape(16, T, S, -1).mean(dim=1).reshape(16, -1).cpu())
            feat_q.append(query.reshape(16, T, -1).mean(dim=1).cpu())
            params_all.append(params)

            # reconstruction at the BUDGET TRIPLET plus full: same source image. Under
            # the level-Morton serializer a brick prefix IS a resolution truncation, so
            # the first b tokens read genuinely coarse-first prefixes -- the property
            # the spatial-Morton path only claimed. Dead tokens are zeroed and
            # mask-isolated exactly as in training; quantized sums, no straight-through.
            tokens_full = v.sum(dim=1)
            n_z = cache["n_z"]
            off = torch.arange(T, device=dev)[None, :]
            docids = torch.arange(16, device=dev)[:, None].expand(16, T)
            zstart = torch.tensor(cache["z_starts"], dtype=torch.int64,
                                  device=dev)[:, None]
            budget_recs = {}
            for bud in (7, 17, 27, T):
                live2d = (off < bud).expand(16, T)
                cache["zdoc_buf"][:n_z].copy_(
                    torch.where(live2d, docids, -(2 + zstart + off)).reshape(-1))
                tk = tokens_full * live2d.reshape(-1, 1)
                mu = model.decoder(pad_to(tk, B)[0], cache["m_z"],
                                   pad_to(ords, B)[0], cache["m_cross"], cache["n_x"])
                budget_recs[bud] = serializer.useful_deserializer(
                    mu.reshape(16, per_view, -1), (3, a.side, a.side),
                    spec.field.levels)
            rec_imgs = budget_recs[T]

            # error against THE DEFINITION at fresh continuous points, plus the raster
            # discretisation floor measured the same way
            K = a.defpoints
            g = torch.Generator().manual_seed(a.seed + lo)
            xy = (torch.rand(16, K, 2, generator=g) * 2 - 1).to(dev)
            truth = dragonviews.sample_at(sheets, params, xy, dev)      # [16,3,K]
            grid = xy.reshape(16, 1, K, 2)
            r_at = torch.nn.functional.grid_sample(
                rec_imgs, grid, mode="bilinear", align_corners=True).reshape(16, 3, K)
            i_at = torch.nn.functional.grid_sample(
                imgs, grid, mode="bilinear", align_corners=True).reshape(16, 3, K)
            def_err.append((r_at - truth).pow(2).mean(dim=(1, 2)).cpu())
            ras_err.append((i_at - truth).pow(2).mean(dim=(1, 2)).cpu())
            for bud, ri in budget_recs.items():
                b_at = torch.nn.functional.grid_sample(
                    ri, grid, mode="bilinear", align_corners=True).reshape(16, 3, K)
                bud_err.setdefault(bud, []).append(
                    (b_at - truth).pow(2).mean(dim=(1, 2)).cpu())

            if lo == 0:
                try:
                    from PIL import Image
                    import numpy as np
                    for i in range(min(a.renders, 16)):
                        strip = torch.cat([imgs[i]] + [budget_recs[b_][i] for b_ in
                                          (7, 17, 27, T)], dim=2).clamp(0, 1)
                        arr = (strip.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                        Image.fromarray(arr).save(os.path.join(
                            a.out, f"view{i:02d}_in_7_17_27_full.png"))
                except Exception as exc:                          # noqa: BLE001
                    report["render_note"] = f"PNG write failed: {exc}"

    ids = torch.cat(ids_all)                                     # [E, T, S]
    E = ids.shape[0]
    report["tokens"] = {}
    for st in range(S):
        c = torch.bincount(ids[:, :, st].reshape(-1), minlength=spec.codebook.entries).float()
        top = torch.topk(c, 10).values.sum() / c.sum()
        report["tokens"][f"stage{st}"] = {
            "unigram_bits": round(entropy_bits(c), 3),
            "types": int((c > 0).sum()),
            "top10_mass": round(float(top), 3)}
    s0 = ids[:, :, 0]
    pair = s0[:, :-1] * spec.codebook.entries + s0[:, 1:]
    cj = torch.bincount(pair.reshape(-1),
                        minlength=spec.codebook.entries ** 2).float()
    c0 = torch.bincount(s0[:, :-1].reshape(-1), minlength=spec.codebook.entries).float()
    report["tokens"]["stage0_bigram_cond_bits"] = round(
        entropy_bits(cj) - entropy_bits(c0), 3)
    report["tokens"]["log2_vocab"] = round(math.log2(spec.codebook.entries), 1)

    de = torch.cat(def_err)
    ra = torch.cat(ras_err)
    report["definition_space_by_budget"] = {
        str(b_): {"rmse": round(float(torch.cat(v_).mean().sqrt()), 5),
                  "psnr_db": round(float(10 * torch.log10(1.0 / torch.cat(v_).mean())), 2)}
        for b_, v_ in sorted(bud_err.items())}
    report["definition_space"] = {
        "recon_rmse": round(float(de.mean().sqrt()), 5),
        "recon_psnr_db": round(float(10 * torch.log10(1.0 / de.mean())), 2),
        "raster_floor_rmse": round(float(ra.mean().sqrt()), 5),
        "raster_floor_psnr_db": round(float(10 * torch.log10(1.0 / ra.mean())), 2)}

    X = torch.cat(feat_z)
    Xq = torch.cat(feat_q)
    Y = torch.cat(params_all).cpu()[:, 1:]                       # drop sheet id (categorical)
    names = dragonviews.PARAM_NAMES[1:]
    n_tr = int(0.8 * E)
    report["latent_probe_r2"] = {}
    for tag, F in (("quantized", X), ("continuous", Xq)):
        Fz = (F - F[:n_tr].mean(0)) / F[:n_tr].std(0).clamp(min=1e-6)
        Yz = (Y - Y[:n_tr].mean(0)) / Y[:n_tr].std(0).clamp(min=1e-6)
        A = Fz[:n_tr]
        W = torch.linalg.solve(A.T @ A + 1e-2 * torch.eye(A.shape[1]), A.T @ Yz[:n_tr])
        P = Fz[n_tr:] @ W
        r2 = 1 - (P - Yz[n_tr:]).pow(2).mean(0) / Yz[n_tr:].pow(2).mean(0).clamp(min=1e-9)
        report["latent_probe_r2"][tag] = {
            nm: round(float(v), 3) for nm, v in zip(names, r2)}

    with open(os.path.join(a.out, "eval.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "latent_probe_r2"}, indent=1))
    for tag in report["latent_probe_r2"]:
        r = report["latent_probe_r2"][tag]
        best = sorted(r.items(), key=lambda kv: -kv[1])[:6]
        print(f"  probe[{tag}] best-recovered:",
              "  ".join(f"{k}={v:+.2f}" for k, v in best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
