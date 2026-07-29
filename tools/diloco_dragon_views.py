import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def flat_params(model):
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])


def load_flat(model, vec):
    at = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[at:at + n].view_as(p).to(p.device))
            at += n


def flat_grads(model):
    out = []
    for p in model.parameters():
        out.append((p.grad if p.grad is not None else torch.zeros_like(p))
                   .detach().reshape(-1).cpu())
    return torch.cat(out)


def main():
    raise RuntimeError(
        "tools/diloco_dragon_views.py is an archived pre-contract codec "
        "trainer and is deliberately unable to emit new training statistics. "
        "Port its raw distributed checkpoints through the transactional "
        "strict-evidence coordinator before re-enabling it; use "
        "tools/train_codex_codecs.py, tools/train_codex_iii.py, or "
        "tools/train_codex_iv.py for evidence-bound training now."
    )

    import dragonviews
    from codec.codec import Codec
    from codec.spec import load
    from codec.train import RECON, step
    from de_fault_transformer.telemetry import Telemetry

    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--master", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--inner", type=int, default=100)
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--config", default="configs/dragon_views.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--optim", choices=("adamw", "aurora"), default="adamw")
    ap.add_argument("--seed", type=int, default=0,
                    help="data-stream offset so parallel world=1 runs differ")
    ap.add_argument("--warmup", type=int, default=0,
                    help="linear lr warmup steps; 0 = the cold-start control")
    ap.add_argument("--commit", type=float, default=RECON["commit"])
    ap.add_argument("--cbw", type=float, default=RECON["cb"])
    ap.add_argument("--outer_lr", type=float, default=0.7)
    ap.add_argument("--outer_mom", type=float, default=0.9)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--render_only", action="store_true",
                    help="the pure definition: loss reaches x' only through the tokens "
                         "(render MSE + codebook term); no [z;x] decoder, no bypass "
                         "question, the tokens are a cut vertex")
    a = ap.parse_args()

    dist.init_process_group("gloo", init_method=f"tcp://{a.master}",
                            rank=a.rank, world_size=a.world)
    dev = torch.device(a.device)
    spec = load(a.config)

    torch.manual_seed(0)                      # identical init on every rank
    model = Codec(spec, k=3).to(dev)
    if a.optim == "aurora":
        from aurora import Aurora
        mats = [p for p in model.parameters() if p.ndim == 2]
        rest = [p for p in model.parameters() if p.ndim != 2]
        # Aurora's direction stays EAGER: compiled with dynamic=False it re-traces
        # per distinct matrix shape (62 here) and blows the dynamo cache limit.
        # 27 ms/step measured eager -- not the wall.
        opts = [Aurora(mats, lr=a.lr),
                torch.optim.AdamW(rest, lr=3e-4, fused=torch.cuda.is_available())]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=a.lr,
                                  fused=torch.cuda.is_available())]
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    sheets = dragonviews.sheet_pool(6, 500 + a.seed + a.rank, dev)

    cache = None
    if a.compile:
        import dragonviews as _dv
        _dv.encode_views = torch.compile(_dv.encode_views)
        torch.set_float32_matmul_precision("high")
        model.encoder = torch.compile(model.encoder)
        model.decoder = torch.compile(model.decoder)
    outer = flat_params(model)
    vel = torch.zeros_like(outer)
    tele = Telemetry(a.out, ["loss", "L_E", "L_D", "render", "cb", "commit",
                             "relQ", "types", "kept", "stages"])
    log = open(a.out + ".outer", "w")
    t0 = time.time()
    it = 0
    rounds = 0
    while time.time() - t0 < a.minutes * 60.0:
        for h in range(a.inner):
            fs = dragonviews.fields(sheets, a.views, a.side, a.side,
                                    spec.field.levels, seed=(a.seed + a.rank) * 10 ** 7 + it * 100,
                                    device=dev)
            if a.warmup:
                s_ = min(1.0, (it + 1) / a.warmup)
                for o in opts:
                    for g in o.param_groups:
                        g["lr"] = g["base_lr"] * s_
            weights = dict(RECON)
            weights["commit"], weights["cb"] = a.commit, a.cbw
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                loss, cols, cache = step(model, None, fs, spec, weights=weights,
                                         cache=cache)
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            # gradient-noise probe: measured at 3s+ per 86MB x world CPU gather --
            # profiled as the dominant wall cost at every-round cadence. Every 8th
            # round keeps the measurement and retires the tax.
            if h == 0 and rounds % 8 == 0:
                g = flat_grads(model)
                gs = [torch.zeros_like(g) for _ in range(a.world)]
                dist.all_gather(gs, g)
                if a.rank == 0:
                    gm = torch.stack(gs).mean(0)
                    var = float(torch.stack([(x - gm).pow(2).sum() for x in gs]).mean())
                    cols["gnoise_var"] = var
                    cols["gnorm2"] = float(gm.pow(2).sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            vals = torch.stack([cols[k] if torch.is_tensor(cols[k])
                                else torch.tensor(cols[k], device=dev)
                                for k in tele.keys])
            meta = {"it": it, "round": rounds, "t": round(time.time() - t0, 2)}
            if "gnoise_var" in cols:
                meta.update(gnoise_var=cols["gnoise_var"], gnorm2=cols["gnorm2"])
            tele.log(meta, vals)
            it += 1
            if time.time() - t0 >= a.minutes * 60.0:
                break

        delta = outer - flat_params(model)
        ds = [torch.zeros_like(delta) for _ in range(a.world)]
        dist.all_gather(ds, delta)
        mean_d = torch.stack(ds).mean(0)
        if a.rank == 0:
            cos = [[round(float(torch.nn.functional.cosine_similarity(
                ds[i], ds[j], dim=0)), 4) for j in range(a.world)]
                for i in range(a.world)]
            log.write(json.dumps({"outer": rounds, "t": round(time.time() - t0, 2),
                                  "delta_cos": cos,
                                  "delta_norms": [round(float(d.norm()), 4) for d in ds],
                                  "mean_delta_norm": round(float(mean_d.norm()), 4)})
                      + "\n")
            log.flush()
        vel = a.outer_mom * vel + mean_d
        outer = outer - a.outer_lr * (a.outer_mom * vel + mean_d)   # nesterov
        load_flat(model, outer)
        rounds += 1
        if a.ckpt and a.rank == 0 and rounds % 8 == 0:
            # every 8th round (86MB per save was a per-round wall tax), plus the
            # final save at exit; snapshots keep the episode-proof history.
            torch.save(model.state_dict(), a.ckpt)
            torch.save(model.state_dict(), f"{a.ckpt}.r{rounds}")

    if a.ckpt and a.rank == 0:
        torch.save(model.state_dict(), a.ckpt)
    tele.close()
    log.write(json.dumps({"done": True, "iters": it, "rounds": rounds,
                          "seconds": round(time.time() - t0, 1)}) + "\n")
    log.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
