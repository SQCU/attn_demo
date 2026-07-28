import math

import torch

from .codec import gaussian_bits
from .masks import PAD_DOC, causal_from_lengths, cross_from_lengths, layout, pad_to

RECON = {"L_E": 0.0, "L_R": 0.0, "L_D": 1.0, "render": 1.0, "cb": 1.0}


def draw_budget(t, gen):
    u = float(torch.rand((), generator=gen))
    return max(1, min(t, int(round(math.exp(u * math.log(t))))))


def draw_stages(total, gen, keep_all):
    if float(torch.rand((), generator=gen)) < keep_all:
        return total
    return int(torch.randint(1, total + 1, (1,), generator=gen))


def make_cache(x_lengths, spec, device):
    """everything is STATIC: the z segment is always T*S symbols per document, dead
    symbols are isolated by per-position doc ids in a persistent buffer, and every mask
    is built ONCE from superset occupancy whose mask_mod reads that buffer. A step
    updates the buffer with one in-place async copy; no shape ever changes, so a
    compiled graph is compiled once."""
    B = spec.mask.block
    T = spec.codebook.tokens
    S = spec.codebook.stages
    D = len(x_lengths)
    ZL = T * S

    doc_x, x_starts, n_x = layout(x_lengths, device)
    doc_x_p, _ = pad_to(doc_x, B, value=PAD_DOC)
    doc_s, _, n_s = layout([T] * D, device)
    doc_s_p, _ = pad_to(doc_s, B, value=PAD_DOC)
    doc_z, z_starts, n_z = layout([ZL] * D, device)
    doc_z_p, _ = pad_to(doc_z, B, value=PAD_DOC)
    zx_lengths = [ZL + n for n in x_lengths]
    doc_zx, zx_starts, n_zx = layout(zx_lengths, device)
    doc_zx_p, _ = pad_to(doc_zx, B, value=PAD_DOC)

    zdoc_buf = doc_z_p.clone()
    zxdoc_buf = doc_zx_p.clone()

    # where each doc's z and x segments land inside the concatenated [z ; x] stream
    idx_z = torch.cat([torch.arange(zx_starts[d], zx_starts[d] + ZL, device=device)
                       for d in range(D)])
    idx_x = torch.cat([torch.arange(zx_starts[d] + ZL, zx_starts[d] + ZL + x_lengths[d],
                                    device=device) for d in range(D)])

    tgt_base = torch.full((n_zx,), -1, dtype=torch.int64, device=device)
    for d in range(D):
        tgt_base[zx_starts[d] + ZL: zx_starts[d] + ZL + x_lengths[d] - 1] = \
            torch.arange(x_starts[d] + 1, x_starts[d] + x_lengths[d], device=device)
    return {
        "x_lengths": x_lengths, "D": D, "T": T, "S": S, "ZL": ZL, "B": B,
        "tgt_base": tgt_base,
        "doc_x": doc_x, "doc_x_p": doc_x_p, "x_starts": x_starts, "n_x": n_x,
        "n_s": n_s, "n_z": n_z, "n_zx": n_zx,
        "z_starts": z_starts, "zx_starts": zx_starts,
        "zdoc_buf": zdoc_buf, "zxdoc_buf": zxdoc_buf,
        "idx_z": idx_z, "idx_x": idx_x,
        "m_x": causal_from_lengths(doc_x_p, x_starts, x_lengths, spec),
        "m_read": cross_from_lengths(doc_s_p, [T] * D, doc_x_p, x_starts,
                                     x_lengths, spec),
        "m_z": causal_from_lengths(zdoc_buf, z_starts, [ZL] * D, spec),
        "m_zx": causal_from_lengths(zxdoc_buf, zx_starts, zx_lengths, spec),
        "m_render": cross_from_lengths(doc_x_p, x_lengths, zdoc_buf, z_starts,
                                       [ZL] * D, spec),
    }


def step(model, prior, fields, spec, gen, weights=None, cache=None):
    """returns (loss, device-scalar telemetry dict, cache). NOTHING here forces a
    host-device sync: telemetry values stay on device for Telemetry.log."""
    w = dict(RECON) if weights is None else dict(weights)
    dev = next(model.parameters()).device
    x_lengths = [int(f.bricks.shape[0]) for f in fields]
    if cache is None or cache["x_lengths"] != x_lengths:
        cache = make_cache(x_lengths, spec, dev)
    c = cache
    B, T, S, ZL, D = c["B"], c["T"], c["S"], c["ZL"], c["D"]

    bricks = torch.cat([f.bricks.reshape(f.bricks.shape[0], -1) for f in fields])
    ordinals = torch.cat([f.ordinals for f in fields])
    x_emb = model.embed_x(bricks, ordinals)
    h = model.encode(pad_to(x_emb, B)[0], c["m_x"])[:c["n_x"]]

    if w["L_E"]:
        succ = (c["doc_x"][1:] == c["doc_x"][:-1])
        le = gaussian_bits(model.innovation(h[:-1][succ]), bricks[1:][succ]).mean()
    else:
        le = bricks.new_zeros(())

    slot_q = model.slots.repeat(D, 1)
    query = model.read_tokens(pad_to(h, B)[0], pad_to(slot_q, B)[0],
                              c["m_read"])[:c["n_s"]]

    # draws, then the LIVE pattern as host arithmetic: token-major z layout, symbol
    # (t, st) live iff t < budget and st < stages, permuted live-first per doc so the
    # teacher-forcing boundary position is always the last live symbol
    s = draw_stages(S, gen, spec.dropout.keep_all)
    budgets = [draw_budget(T, gen) for _ in range(D)]
    keep = torch.zeros(c["n_s"], dtype=torch.bool, device=dev)
    for d, b in enumerate(budgets):
        keep[d * T: d * T + b] = True
    ids, zq, cb = model.book.residual(query[keep], s)
    v = model.book.synthesis(ids)                       # [K_live, s, dim]
    z_vec_live = model.z_up(v.reshape(-1, v.shape[-1]))

    bud = torch.tensor(budgets, dtype=torch.int64, device=dev)
    nlive = bud * s                                            # [D]
    off = torch.arange(ZL, device=dev)[None, :]                # [1, ZL]
    live2d = off < nlive[:, None]                              # [D, ZL]
    docids = torch.arange(D, device=dev)[:, None].expand(D, ZL)
    zstart = torch.tensor(c["z_starts"], dtype=torch.int64, device=dev)[:, None]
    dead_id = -(2 + zstart + off)
    zdoc = torch.where(live2d, docids, dead_id).reshape(-1)
    c["zdoc_buf"][:c["n_z"]].copy_(zdoc)
    zx = torch.cat([torch.where(live2d, docids, dead_id),
                    torch.full((D, max(c["x_lengths"])), 0, dtype=torch.int64,
                               device=dev)], dim=1)
    # x segments are constant doc ids; write them once at cache build, z part per step
    for d in range(D):
        c["zxdoc_buf"][c["zx_starts"][d]: c["zx_starts"][d] + ZL].copy_(
            zdoc[d * ZL: (d + 1) * ZL])

    live_pos = (zstart + off).reshape(-1)[live2d.reshape(-1)]
    z_buf = x_emb.new_zeros(c["n_z"], x_emb.shape[-1])
    z_buf[live_pos] = z_vec_live

    if w["L_R"]:
        ids_buf = torch.zeros(pad_to(torch.zeros(c["n_z"], dtype=torch.int64), B)[0].shape[0],
                              dtype=torch.int64, device=dev)
        ids_buf[live_pos] = ids.reshape(-1)
        v_buf = pad_to(z_buf, B)[0]
        lr, n_sym = prior(v_buf, ids_buf, c["m_z"], c["zdoc_buf"])
    else:
        lr, n_sym = bricks.new_zeros(()), ids.numel()

    seq = x_emb.new_zeros(c["n_zx"], x_emb.shape[-1])
    seq[c["idx_z"]] = z_buf
    seq[c["idx_x"]] = x_emb
    tgt = c["tgt_base"].clone()
    zxs = torch.tensor(c["zx_starts"], dtype=torch.int64, device=dev)
    xs = torch.tensor(c["x_starts"], dtype=torch.int64, device=dev)
    tgt[zxs + nlive - 1] = xs
    pred = model.decode_bits(pad_to(seq, B)[0], c["m_zx"])[:c["n_zx"]]
    live = tgt >= 0
    ld = gaussian_bits(pred[live], bricks[tgt[live]]).mean()

    mu = model.render_mu(pad_to(model.pos(ordinals), B)[0], pad_to(z_buf, B)[0],
                         c["m_render"])[:c["n_x"]]
    render = torch.nn.functional.mse_loss(mu, bricks)

    loss = (w["L_E"] * le + w["L_R"] * lr + w["L_D"] * ld
            + w["render"] * render + w["cb"] * cb)
    counts = torch.bincount(ids.reshape(-1), minlength=spec.codebook.entries)
    tele = {"loss": loss.detach(), "L_E": le.detach(), "L_D": ld.detach(),
            "render": render.detach(), "cb": cb.detach(),
            "relQ": ((query[keep] - zq).norm()
                     / query[keep].norm().clamp(min=1e-9)).detach(),
            "types": (counts > 0).sum().detach().float(),
            "kept": float(sum(budgets)), "stages": float(s)}
    if w["L_R"]:
        tele["L_R"] = lr.detach()
    return loss, tele, cache
