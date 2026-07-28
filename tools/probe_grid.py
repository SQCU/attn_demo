import glob
import json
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


def main():
    dev = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cuda:0")
    spec = load("configs/dragon_views.json")
    T, S, B = spec.codebook.tokens, spec.codebook.stages, spec.mask.block
    sheets = dragonviews.sheet_pool(6, 4242, dev)
    imgs, _ = dragonviews.views(sheets, 32, 128, 128, 999, dev)
    coef = serializer.useful_serializer(imgs, spec.field.levels)
    floor_mean = float((coef - coef.mean(0, keepdim=True)).pow(2).mean())
    per_view = coef.shape[1]
    out = {}
    for ck in sorted(glob.glob(os.path.join(sys.argv[1], "*.ckpt"))):
        name = os.path.basename(ck)[:-5]
        torch.manual_seed(0)
        model = Codec(spec, k=3).to(dev)
        state = torch.load(ck, map_location=dev, weights_only=True)
        state = {k.replace("._orig_mod.", "."): v for k, v in state.items()}
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            row = {}
            cache = make_cache([per_view] * 16, spec, dev)
            sp, pats, r1, r32 = [], [], [], []
            for lo in (0, 16):
                bricks = coef[lo:lo + 16].reshape(-1, coef.shape[-1])
                ords = torch.arange(per_view, device=dev).repeat(16)
                q = model.encoder(pad_to(bricks, B)[0], pad_to(ords, B)[0],
                                  cache["m_x"], cache["readout"], cache["n_x"])
                qv = q.reshape(16, T, -1)
                d = (qv.mean(1)[None] - qv.mean(1)[:, None]).norm(dim=-1)
                sp.append(float(d.sum() / (16 * 15)))
                ids, zst, _, _ = model.book.residual(q, S)
                pats.append(int(torch.unique(ids.reshape(16 * T, S), dim=0).shape[0]))
                est = model.decoder(pad_to(zst, B)[0], cache["m_z"],
                                    cache["n_z"]).reshape(16, T, -1)
                x = bricks.reshape(16, 1, -1)
                r1.append(float((est[:, :1] - x).pow(2).mean()))
                r32.append(float((est[:, -1:] - x).pow(2).mean()))
            row["qspread"] = round(sum(sp) / 2, 4)
            row["id_patterns"] = sum(pats)
            row["mse_t1"] = round(sum(r1) / 2, 5)
            row["mse_t32"] = round(sum(r32) / 2, 5)
            row["below_mean_floor"] = bool(sum(r32) / 2 < floor_mean)
            out[name] = row
    out["_floor_mean"] = round(floor_mean, 5)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
