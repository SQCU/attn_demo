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


def _pad_len(n, block):
    return n + (-n) % block


def make_cache(x_lengths, spec, device):
    """everything constant across steps for a fixed batch shape: the x-side layout and
    masks, and the slot-side layout and read-out mask. Zero device syncs."""
    B = spec.mask.block
    T = spec.codebook.tokens
    D = len(x_lengths)
    doc_x, x_starts, n_x = layout(x_lengths, device)
    doc_x_p, _ = pad_to(doc_x, B, value=PAD_DOC)
    doc_s, s_starts, n_s = layout([T] * D, device)
    doc_s_p, _ = pad_to(doc_s, B, value=PAD_DOC)
    return {
        "x_lengths": x_lengths, "doc_x": doc_x, "doc_x_p": doc_x_p,
        "x_starts": x_starts, "n_x": n_x,
        "doc_s_p": doc_s_p, "n_s": n_s,
        "m_x": causal_from_lengths(doc_x_p, x_starts, x_lengths, spec),
        "m_read": cross_from_lengths(doc_s_p, [T] * D, doc_x_p, x_starts, x_lengths, spec),
    }


def step(model, prior, fields, spec, gen, weights=None, cache=None, telemetry=False):
    w = dict(RECON) if weights is None else dict(weights)
    B = spec.mask.block
    dev = next(model.parameters()).device
    T = spec.codebook.tokens
    D = len(fields)
    x_lengths = [int(f.bricks.shape[0]) for f in fields]
    if cache is None or cache["x_lengths"] != x_lengths:
        cache = make_cache(x_lengths, spec, dev)
    c = cache

    bricks = torch.cat([f.bricks.reshape(f.bricks.shape[0], -1) for f in fields])
    ordinals = torch.cat([f.ordinals for f in fields])
    x_emb = model.embed_x(bricks, ordinals)
    x_emb_p, _ = pad_to(x_emb, B)
    h = model.encode(x_emb_p, c["m_x"])[:c["n_x"]]

    if w["L_E"]:
        succ = (c["doc_x"][1:] == c["doc_x"][:-1])
        le = gaussian_bits(model.innovation(h[:-1][succ]), bricks[1:][succ]).mean()
    else:
        le = bricks.new_zeros(())

    slot_q = model.slots.repeat(D, 1)
    slot_q_p, _ = pad_to(slot_q, B)
    query = model.read_tokens(pad_to(h, B)[0], slot_q_p, c["m_read"])[:c["n_s"]]

    s = draw_stages(spec.codebook.stages, gen, spec.dropout.keep_all)
    budgets = [draw_budget(T, gen) for _ in range(D)]
    keep = torch.zeros(c["n_s"], dtype=torch.bool, device=dev)
    for d, b in enumerate(budgets):
        keep[d * T: d * T + b] = True
    ids, zq, cb = model.book.residual(query[keep], s)

    v = model.book.synthesis(ids)
    v_flat = v.reshape(-1, v.shape[-1])
    z_lengths = [b * s for b in budgets]
    doc_z, z_starts, n_z = layout(z_lengths, dev)
    doc_z_p, _ = pad_to(doc_z, B, value=PAD_DOC)

    if w["L_R"]:
        v_p, _ = pad_to(v_flat, B)
        ids_p, _ = pad_to(ids.reshape(-1), B)
        m_z = causal_from_lengths(doc_z_p, z_starts, z_lengths, spec)
        lr, n_sym = prior(v_p, ids_p, m_z, doc_z_p)
    else:
        lr, n_sym = bricks.new_zeros(()), ids.numel()

    z_vec = model.z_up(v_flat)
    zx_lengths = [z + x for z, x in zip(z_lengths, x_lengths)]
    doc_zx, zx_starts, n_zx = layout(zx_lengths, dev)
    doc_zx_p, _ = pad_to(doc_zx, B, value=PAD_DOC)
    seq, tgt = [], []
    for d in range(D):
        nz, nd, xs = z_lengths[d], x_lengths[d], c["x_starts"][d]
        seq.append(z_vec[z_starts[d]:z_starts[d] + nz])
        seq.append(x_emb[xs:xs + nd])
        t = torch.full((nz + nd,), -1, dtype=torch.int64, device=dev)
        t[nz - 1: nz - 1 + nd] = torch.arange(xs, xs + nd, device=dev)
        tgt.append(t)
    seq_p, _ = pad_to(torch.cat(seq), B)
    tgt = torch.cat(tgt)
    m_zx = causal_from_lengths(doc_zx_p, zx_starts, zx_lengths, spec)
    pred = model.decode_bits(seq_p, m_zx)[:n_zx]
    live = tgt >= 0
    ld = gaussian_bits(pred[live], bricks[tgt[live]]).mean()

    q_r_p, _ = pad_to(model.pos(ordinals), B)
    m_render = cross_from_lengths(c["doc_x_p"], x_lengths, doc_z_p, z_starts,
                                 z_lengths, spec)
    mu = model.render_mu(q_r_p, pad_to(z_vec, B)[0], m_render)[:c["n_x"]]
    render = torch.nn.functional.mse_loss(mu, bricks)

    loss = (w["L_E"] * le + w["L_R"] * lr + w["L_D"] * ld
            + w["render"] * render + w["cb"] * cb)
    cols = {"stages": s, "kept": sum(budgets), "symbols": int(n_sym)}
    if telemetry:
        with torch.no_grad():
            cols.update(L_E=float(le), L_R=float(lr), L_D=float(ld),
                        render=float(render), cb=float(cb),
                        relQ=float((query[keep] - zq).norm()
                                   / query[keep].norm().clamp(min=1e-9)),
                        usage=int(torch.unique(ids).numel()))
    return loss, cols, cache
