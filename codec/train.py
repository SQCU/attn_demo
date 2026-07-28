import torch

from .encoder_ii import readout_positions
from .masks import PAD_DOC, causal_from_lengths, cross_from_lengths, layout, pad_to

RECON = {"L_R": 0.0, "render": 1.0, "cb": 1.0}


def make_cache(x_lengths, spec, device):
    """static across steps for a fixed batch shape: layouts, masks from superset
    occupancy whose mask_mod reads a persistent doc buffer, and the readout index.
    Training never rewrites zdoc_buf; the eval's budget demonstration does, which is
    why the z-side masks stay demoted-full (mutable=True)."""
    B = spec.mask.block
    T = spec.codebook.tokens
    D = len(x_lengths)
    doc_x, x_starts, n_x = layout(x_lengths, device)
    doc_x_p, _ = pad_to(doc_x, B, value=PAD_DOC)
    doc_z, z_starts, n_z = layout([T] * D, device)
    doc_z_p, _ = pad_to(doc_z, B, value=PAD_DOC)
    zdoc_buf = doc_z_p.clone()
    # within-doc token offset; pad positions get T so no kv_limit ever admits them
    kv_off, _ = pad_to(torch.arange(T, device=device).repeat(D), B, value=T)
    return {
        "x_lengths": x_lengths, "D": D, "T": T, "B": B,
        "doc_x_p": doc_x_p, "x_starts": x_starts, "n_x": n_x,
        "z_starts": z_starts, "n_z": n_z, "zdoc_buf": zdoc_buf,
        "readout": readout_positions(x_starts, x_lengths, T).to(device),
        "m_x": causal_from_lengths(doc_x_p, x_starts, x_lengths, spec),
        "m_z": causal_from_lengths(zdoc_buf, z_starts, [T] * D, spec, mutable=True),
        "m_cross": cross_from_lengths(doc_x_p, x_lengths, zdoc_buf, z_starts,
                                      [T] * D, spec, mutable=True),
        # the token-axis CAUSAL read family: mask j admits tokens with offset < j.
        # One trunk pass + these reads = a prediction after every prefix.
        "m_read": [cross_from_lengths(doc_x_p, x_lengths, zdoc_buf, z_starts,
                                      [T] * D, spec, kv_off=kv_off, kv_limit=j)
                   for j in range(1, T + 1)],
    }


def step(model, prior, fields, spec, weights=None, cache=None):
    """loss = mean_j ||x - D_j(Q_ST(E(x)))||^2 + codebook term (+ optional rate),
    where D_j reads the SAME causal trunk states through the token-causal mask
    admitting offsets < j: the decoder-side per-position-so-far loss, in the manner
    of the GPT loss -- every prefix supervised, every step, from one trunk pass.

    Every token live, every stage applied, always. This is NOT the excised
    truncation dropout: nothing is deleted or isolated; the j-th term is the same
    computation read through a stricter mask, so the full-budget gradient (the last
    term, telemetry `render`) is always present at full strength. Telemetry stays
    on device; nothing here forces a host sync."""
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
    ids, zst, cb = model.book.residual(query, S)
    # one causal trunk pass computes every prefix state; the causal read family
    # materializes the prediction after EVERY token, and the loss supervises each --
    # the decoder-side per-position-so-far loss, in the manner of the GPT loss:
    # k predictions, k losses, one pass. No ablation anywhere; the full-budget term
    # is the last member and is what telemetry reports as `render`.
    h = model.decoder.states(pad_to(zst, B)[0], c["m_z"])
    ords_p = pad_to(ordinals, B)[0]
    per = torch.stack([
        torch.nn.functional.mse_loss(
            model.decoder.read_out(h, ords_p, m, c["n_x"]), bricks)
        for m in c["m_read"]])
    render = per[-1]
    recon = per.mean()

    if w["L_R"]:
        z_lengths = [T * S] * D
        doc_r, r_starts, _ = layout(z_lengths, dev)
        doc_r_p, _ = pad_to(doc_r, B, value=PAD_DOC)
        # detached: the prior models the ids; letting it push the table through
        # synthesis would break "cb is the only gradient into reparam"
        v_p, _ = pad_to(model.book.synthesis(ids).detach().reshape(-1, query.shape[-1]),
                        B)
        ids_p, _ = pad_to(ids.reshape(-1), B)
        m_r = causal_from_lengths(doc_r_p, r_starts, z_lengths, spec)
        lr, n_sym = prior(v_p, ids_p, m_r, doc_r_p)
    else:
        lr, n_sym = bricks.new_zeros(()), ids.numel()

    loss = w["render"] * recon + w["cb"] * cb + w["L_R"] * lr
    counts = torch.bincount(ids.reshape(-1), minlength=spec.codebook.entries)
    tele = {"loss": loss.detach(), "L_E": bricks.new_zeros(()), "L_D": bricks.new_zeros(()),
            "render": render.detach(), "cb": cb.detach(),
            "relQ": ((query - zst).norm() / query.norm().clamp(min=1e-9)).detach(),
            "types": (counts > 0).sum().detach().float(),
            "kept": float(D * T), "stages": float(S)}
    if w["L_R"]:
        tele["L_R"] = lr.detach()
    return loss, tele, cache
