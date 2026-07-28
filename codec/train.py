import math

import torch

from .encoder_ii import readout_positions
from .masks import PAD_DOC, causal_from_lengths, cross_from_lengths, layout, pad_to

RECON = {"L_R": 0.0, "render": 1.0, "cb": 1.0}


def draw_budget(t, gen):
    u = float(torch.rand((), generator=gen))
    return max(1, min(t, int(round(math.exp(u * math.log(t))))))


def draw_stages(total, gen, keep_all):
    if float(torch.rand((), generator=gen)) < keep_all:
        return total
    return int(torch.randint(1, total + 1, (1,), generator=gen))


def make_cache(x_lengths, spec, device):
    """static across steps for a fixed batch shape: layouts, masks from superset
    occupancy whose mask_mod reads a persistent doc buffer, and the readout index."""
    B = spec.mask.block
    T = spec.codebook.tokens
    D = len(x_lengths)
    doc_x, x_starts, n_x = layout(x_lengths, device)
    doc_x_p, _ = pad_to(doc_x, B, value=PAD_DOC)
    doc_z, z_starts, n_z = layout([T] * D, device)
    doc_z_p, _ = pad_to(doc_z, B, value=PAD_DOC)
    zdoc_buf = doc_z_p.clone()
    return {
        "x_lengths": x_lengths, "D": D, "T": T, "B": B,
        "doc_x_p": doc_x_p, "x_starts": x_starts, "n_x": n_x,
        "z_starts": z_starts, "n_z": n_z, "zdoc_buf": zdoc_buf,
        "readout": readout_positions(x_starts, x_lengths, T).to(device),
        "m_x": causal_from_lengths(doc_x_p, x_starts, x_lengths, spec),
        "m_z": causal_from_lengths(zdoc_buf, z_starts, [T] * D, spec, mutable=True),
        "m_cross": cross_from_lengths(doc_x_p, x_lengths, zdoc_buf, z_starts,
                                      [T] * D, spec, mutable=True),
    }


def step(model, prior, fields, spec, gen, weights=None, cache=None):
    """loss = ||x - D(Q_ST(E(x)))||^2 + codebook term (+ optional rate on the ids).
    Telemetry stays on device; nothing here forces a host-device sync."""
    w = dict(RECON) if weights is None else dict(weights)
    dev = next(model.parameters()).device
    x_lengths = [int(f.bricks.shape[0]) for f in fields]
    if cache is None or cache["x_lengths"] != x_lengths:
        cache = make_cache(x_lengths, spec, dev)
    c = cache
    B, T, D = c["B"], c["T"], c["D"]
    S = spec.codebook.stages

    bricks = torch.cat([f.bricks.reshape(f.bricks.shape[0], -1) for f in fields])
    ordinals = torch.cat([f.ordinals for f in fields])
    query = model.encoder(pad_to(bricks, B)[0], pad_to(ordinals, B)[0], c["m_x"],
                          c["readout"], c["n_x"])

    s = draw_stages(S, gen, spec.dropout.keep_all)
    budgets = [draw_budget(T, gen) for _ in range(D)]
    bud = torch.tensor(budgets, dtype=torch.int64, device=dev)
    off = torch.arange(T, device=dev)[None, :]
    live2d = off < bud[:, None]
    live = live2d.reshape(-1)
    ids, zst, cb = model.book.residual(query[live], s)

    docids = torch.arange(D, device=dev)[:, None].expand(D, T)
    zstart = torch.tensor(c["z_starts"], dtype=torch.int64, device=dev)[:, None]
    c["zdoc_buf"][:c["n_z"]].copy_(
        torch.where(live2d, docids, -(2 + zstart + off)).reshape(-1))

    tokens = query.new_zeros(c["n_z"], query.shape[-1])
    tokens[live] = zst                                # the straight-through tokens
    mu = model.decoder(pad_to(tokens, B)[0], c["m_z"], pad_to(ordinals, B)[0],
                       c["m_cross"], c["n_x"])
    render = torch.nn.functional.mse_loss(mu, bricks)

    if w["L_R"]:
        ids_flat = ids.reshape(-1)
        z_lengths = [int(b) * s for b in budgets]
        doc_r, r_starts, _ = layout(z_lengths, dev)
        doc_r_p, _ = pad_to(doc_r, B, value=PAD_DOC)
        # detached: the prior models the ids; letting it push the table through
        # synthesis would break "cb is the only gradient into reparam"
        v_p, _ = pad_to(model.book.synthesis(ids).detach().reshape(-1, query.shape[-1]),
                        B)
        ids_p, _ = pad_to(ids_flat, B)
        m_r = causal_from_lengths(doc_r_p, r_starts, z_lengths, spec)
        lr, n_sym = prior(v_p, ids_p, m_r, doc_r_p)
    else:
        lr, n_sym = bricks.new_zeros(()), ids.numel()

    loss = w["render"] * render + w["cb"] * cb + w["L_R"] * lr
    counts = torch.bincount(ids.reshape(-1), minlength=spec.codebook.entries)
    tele = {"loss": loss.detach(), "L_E": bricks.new_zeros(()), "L_D": bricks.new_zeros(()),
            "render": render.detach(), "cb": cb.detach(),
            "relQ": ((query[live] - zst).norm()
                     / query[live].norm().clamp(min=1e-9)).detach(),
            "types": (counts > 0).sum().detach().float(),
            "kept": float(sum(budgets)), "stages": float(s)}
    if w["L_R"]:
        tele["L_R"] = lr.detach()
    return loss, tele, cache
