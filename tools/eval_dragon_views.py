import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dragonviews                                                       # noqa: E402
import mortcoder                                                         # noqa: E402
import sparsefield                                                       # noqa: E402
from codec.codec import Codec                                            # noqa: E402
from codec.spec import load                                              # noqa: E402
from codec.train import make_cache, step                                 # noqa: E402
from codec.masks import PAD_DOC, cross_from_lengths, layout, pad_to      # noqa: E402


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
    brick = (3, 8, 8)
    B = spec.mask.block
    T = spec.codebook.tokens
    S = spec.codebook.stages

    torch.manual_seed(0)
    model = Codec(spec, k=3).to(dev)
    if a.ckpt:
        model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
    model.eval()
    sheets = dragonviews.sheet_pool(6, a.seed, dev)
    os.makedirs(a.out, exist_ok=True)
    report = {"ckpt": a.ckpt, "views": a.views}

    ids_all, feat_q, feat_z, params_all = [], [], [], []
    def_err, ras_err = [], []
    per_view = 0
    with torch.no_grad():
        for lo in range(0, a.views, 16):
            imgs, params = dragonviews.views(sheets, 16, a.side, a.side,
                                             a.seed * 1000 + lo, dev)
            blocks = torch.stack([mortcoder.tile(imgs[i], brick)[0] for i in range(16)])
            coef = sparsefield.dwtn(blocks.reshape(-1, *brick), spec.field.levels, 3)
            coef = coef.reshape(16, -1, *brick)
            per_view = coef.shape[1]
            x_lengths = [per_view] * 16
            cache = make_cache(x_lengths, spec, dev)
            bricks = coef.reshape(-1, coef.shape[-3] * coef.shape[-2] * coef.shape[-1])
            ords = torch.arange(per_view, device=dev).repeat(16)
            x_emb = model.embed_x(bricks, ords)
            h = model.encode(pad_to(x_emb, B)[0], cache["m_x"])[:cache["n_x"]]
            slot_q = model.slots.repeat(16, 1)
            query = model.read_tokens(pad_to(h, B)[0], pad_to(slot_q, B)[0],
                                      cache["m_read"])[:cache["n_s"]]
            ids, zq, _ = model.book.residual(query, S)
            ids_all.append(ids.reshape(16, T, S).cpu())
            v = model.book.synthesis(ids)                       # [16*T, S, dim]
            feat_z.append(v.reshape(16, T, S, -1).mean(dim=1).reshape(16, -1).cpu())
            feat_q.append(query.reshape(16, T, -1).mean(dim=1).cpu())
            params_all.append(params)

            # render reconstruction at FULL budget, all stages
            z_vec = model.z_up(v.reshape(-1, v.shape[-1]))
            z_lengths = [T * S] * 16
            doc_z, z_starts, _ = layout(z_lengths, dev)
            doc_z_p, _ = pad_to(doc_z, B, value=PAD_DOC)
            m_render = cross_from_lengths(cache["doc_x_p"], x_lengths, doc_z_p,
                                          z_starts, z_lengths, spec)
            q_r = model.pos(ords)
            mu = model.render_mu(pad_to(q_r, B)[0], pad_to(z_vec, B)[0],
                                 m_render)[:cache["n_x"]]
            mu_b = mu.reshape(16, per_view, *brick)
            rec = sparsefield.idwtn(mu_b.reshape(-1, *brick), spec.field.levels, 3)
            rec_imgs = torch.stack([
                mortcoder.untile(rec.reshape(16, per_view, *brick)[i],
                                 (1, a.side // 8, a.side // 8), brick)
                for i in range(16)])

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

            if lo == 0:
                try:
                    from PIL import Image
                    import numpy as np
                    for i in range(min(a.renders, 16)):
                        pair = torch.cat([imgs[i], rec_imgs[i]], dim=2).clamp(0, 1)
                        arr = (pair.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                        Image.fromarray(arr).save(
                            os.path.join(a.out, f"view{i:02d}_in_vs_recon.png"))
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
