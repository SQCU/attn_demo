import math

import torch

from .codec import gaussian_bits
from .masks import PAD_DOC, doc_causal, doc_cross, pad_to


def draw_budget(t, gen):
    u = float(torch.rand((), generator=gen))
    return max(1, min(t, int(round(math.exp(u * math.log(t))))))


def draw_stages(total, gen, keep_all):
    if float(torch.rand((), generator=gen)) < keep_all:
        return total
    return int(torch.randint(1, total + 1, (1,), generator=gen))


def step(model, prior, fields, spec, gen, weights=None):
    """one training step over a ragged batch of SparseFields. Returns the loss and the
    per-loss columns, all in bits per coefficient (or per symbol for L_R). `weights` maps
    loss names to scalars; a zero weight skips that branch's compute entirely, so a
    reconstruction-only run never builds the prior or the innovation head's graph."""
    w = {"L_E": 1.0, "L_R": 1.0, "L_D": 1.0, "render": 1.0, "cb": 1.0}
    if weights:
        w.update(weights)
    B = spec.mask.block
    dev = next(model.parameters()).device
    T = spec.codebook.tokens

    bricks = torch.cat([f.bricks.reshape(f.bricks.shape[0], -1) for f in fields]).to(dev)
    ordinals = torch.cat([f.ordinals for f in fields]).to(dev)
    doc_x = torch.cat([torch.full((f.bricks.shape[0],), d, dtype=torch.int64)
                       for d, f in enumerate(fields)]).to(dev)
    n_x = int(doc_x.shape[0])

    x_emb = model.embed_x(bricks, ordinals)
    x_emb_p, _ = pad_to(x_emb, B)
    doc_x_p, _ = pad_to(doc_x, B, value=PAD_DOC)
    h = model.encode(x_emb_p, doc_causal(doc_x_p, spec))[:n_x]

    # L_E: innovation head, next brick within the same document
    if w["L_E"]:
        succ = (doc_x[1:] == doc_x[:-1])
        le = gaussian_bits(model.innovation(h[:-1][succ]), bricks[1:][succ]).mean()
    else:
        le = bricks.new_zeros(())

    # read-out: T slots per document cross-attend that document's trunk
    slot_q = model.slots.repeat(len(fields), 1)
    doc_s = torch.arange(len(fields), device=dev).repeat_interleave(T)
    slot_q_p, _ = pad_to(slot_q, B)
    doc_s_p, _ = pad_to(doc_s, B, value=PAD_DOC)
    query = model.read_tokens(pad_to(h, B)[0], slot_q_p,
                              doc_cross(doc_s_p, doc_x_p, spec))[:len(doc_s)]

    # budget truncation per document, then residual quantization at the drawn stage count
    s = draw_stages(spec.codebook.stages, gen, spec.dropout.keep_all)
    keep = torch.zeros(len(doc_s), dtype=torch.bool, device=dev)
    for d in range(len(fields)):
        keep[d * T: d * T + draw_budget(T, gen)] = True
    ids, zq, cb = model.book.residual(query[keep], s)

    # L_R: the prior prices every transmitted symbol -- all stages of all kept tokens
    v = model.book.synthesis(ids)                              # [K, s, dim]
    v_flat = v.reshape(-1, v.shape[-1])
    ids_flat = ids.reshape(-1)
    doc_z = doc_s[keep].repeat_interleave(s)
    doc_z_p, _ = pad_to(doc_z, B, value=PAD_DOC)
    if w["L_R"]:
        v_p, _ = pad_to(v_flat, B)
        ids_p, _ = pad_to(ids_flat, B)
        lr, n_sym = prior(v_p, ids_p, doc_causal(doc_z_p, spec), doc_z_p)
    else:
        lr, n_sym = bricks.new_zeros(()), ids_flat.numel()

    # L_D: decoder-only GPT over [z ; x] per document, loss on x positions
    z_vec = model.z_up(v_flat)
    seq, doc_seq, tgt = [], [], []
    zi = 0
    xi = 0
    for d, f in enumerate(fields):
        nz = int((doc_z == d).sum())
        nd = f.bricks.shape[0]
        seq.append(z_vec[zi:zi + nz])
        seq.append(x_emb[xi:xi + nd])
        doc_seq.append(torch.full((nz + nd,), d, dtype=torch.int64, device=dev))
        t = torch.full((nz + nd,), -1, dtype=torch.int64, device=dev)
        # position p predicts input p+1; the last z position predicts x_0
        t[nz - 1: nz - 1 + nd] = torch.arange(xi, xi + nd, device=dev)
        tgt.append(t)
        zi += nz
        xi += nd
    seq = torch.cat(seq)
    doc_seq = torch.cat(doc_seq)
    tgt = torch.cat(tgt)
    seq_p, _ = pad_to(seq, B)
    doc_seq_p, _ = pad_to(doc_seq, B, value=PAD_DOC)
    pred = model.decode_bits(seq_p, doc_causal(doc_seq_p, spec))[:seq.shape[0]]
    live = tgt >= 0
    ld = gaussian_bits(pred[live], bricks[tgt[live]]).mean()

    # render: z-only conditional mean at every ordinal query
    q_r = model.pos(ordinals)
    q_r_p, _ = pad_to(q_r, B)
    mu = model.render_mu(q_r_p, pad_to(z_vec, B)[0],
                         doc_cross(doc_x_p, doc_z_p, spec))[:n_x]
    render = torch.nn.functional.mse_loss(mu, bricks)

    loss = (w["L_E"] * le + w["L_R"] * lr + w["L_D"] * ld
            + w["render"] * render + w["cb"] * cb)
    with torch.no_grad():
        rel_q = float((query[keep] - zq).norm() / query[keep].norm().clamp(min=1e-9))
        usage = int(torch.unique(ids_flat).numel())
    return loss, {"L_E": float(le), "L_R": float(lr), "L_D": float(ld),
                  "render": float(render), "cb": float(cb), "stages": s,
                  "kept": int(keep.sum()), "symbols": int(n_sym),
                  "relQ": rel_q, "usage": usage}


def main():
    import sys
    sys.path.insert(0, ".")
    import dragonsdf
    import sparsefield
    from .rate import Prior
    from .codec import Codec
    from .spec import load
    spec = load("configs/codec.json")
    side, brick, lev = 32, (8, 8, 8), 2
    samp = dragonsdf.block_sampler(dragonsdf.DragonSheet(turns=2.0, amp=0.10), side)
    grid = (side,) * 3
    full = sparsefield.fullcoeffs(samp, grid, brick, lev)
    crms = float(full.bricks.pow(2).mean().sqrt())
    fields = [full,
              sparsefield.lowfloornoise(samp, grid, brick, lev, floor=0.01 * crms, seed=0),
              sparsefield.budgetpresparsified(samp, grid, brick, lev, keep_ratio=0.10)]
    model = Codec(spec, k=3)
    prior = Prior(spec)
    opt = torch.optim.AdamW(list(model.parameters()) + list(prior.parameters()), lr=3e-4)
    gen = torch.Generator().manual_seed(0)
    print(f"model {sum(p.numel() for p in model.parameters()):,} + "
          f"prior {sum(p.numel() for p in prior.parameters()):,} params; "
          f"{len(fields)} imagespaces of one dragon")
    for it in range(3):
        loss, cols = step(model, prior, fields, spec, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        print(f"  step {it}: " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float)
                                           else f"{k}={v}" for k, v in cols.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
