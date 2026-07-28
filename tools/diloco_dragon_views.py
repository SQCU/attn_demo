import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dragonviews                                                       # noqa: E402
from codec.codec import Codec                                            # noqa: E402
from codec.spec import load                                              # noqa: E402
from codec.train import RECON, step                                      # noqa: E402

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--master", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--inner", type=int, default=25)
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--config", default="configs/dragon_views.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--outer_lr", type=float, default=0.7)
    ap.add_argument("--outer_mom", type=float, default=0.9)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--ckpt", default="")
    a = ap.parse_args()

    dist.init_process_group("gloo", init_method=f"tcp://{a.master}",
                            rank=a.rank, world_size=a.world)
    dev = torch.device(a.device)
    spec = load(a.config)
    brick = (3, 8, 8)

    torch.manual_seed(0)                      # identical init on every rank
    model = Codec(spec, k=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    gen = torch.Generator().manual_seed(1000 + a.rank)      # draws differ per rank
    sheets = dragonviews.sheet_pool(6, 500 + a.rank, dev)

    sheets = sheets
    cache = None
    outer = flat_params(model)
    vel = torch.zeros_like(outer)
    log = open(a.out, "w")
    t0 = time.time()
    it = 0
    rounds = 0
    while time.time() - t0 < a.minutes * 60.0:
        for h in range(a.inner):
            fs = dragonviews.fields(sheets, a.views, a.side, a.side, brick,
                                    spec.field.levels, seed=a.rank * 10 ** 7 + it * 100,
                                    device=dev)
            tele = (it % 10 == 0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                loss, cols, cache = step(model, None, fs, spec, gen, weights=RECON,
                                         cache=cache, telemetry=tele)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if h == 0:                        # gradient-noise probe, once per round
                g = flat_grads(model)
                gs = [torch.zeros_like(g) for _ in range(a.world)]
                dist.all_gather(gs, g)
                if a.rank == 0:
                    gm = torch.stack(gs).mean(0)
                    var = float(torch.stack([(x - gm).pow(2).sum() for x in gs]).mean())
                    cols["gnoise_var"] = var
                    cols["gnorm2"] = float(gm.pow(2).sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            cols.update(t=round(time.time() - t0, 2), it=it, round=rounds,
                        loss=float(loss))
            log.write(json.dumps(cols) + "\n")
            log.flush()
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

    if a.ckpt and a.rank == 0:
        torch.save(model.state_dict(), a.ckpt)
    log.write(json.dumps({"done": True, "iters": it, "rounds": rounds,
                          "seconds": round(time.time() - t0, 1)}) + "\n")
    log.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
