import torch

from .encoder_ii import readout_positions
from .masks import PAD_DOC, causal_from_lengths, layout, pad_to

RECON = {"L_R": 0.0, "render": 1.0, "cb": 1.0, "commit": 0.25}


def make_cache(x_lengths, spec, device):
    """static across steps for a fixed batch shape: layouts, the two causal masks,
    and the readout index. Nothing any mask closes over is ever rewritten.

    Uniform lengths are a REQUIREMENT of the whole-field unembedding, asserted here
    at construction (reviewed: lengths [255, 257] pass the loss reshape and silently
    hand one document's bricks to another's estimates). How the unembedding meets
    ragged documents is an open design question, stated, not guessed."""
    if any(n != spec.field.bricks for n in x_lengths):
        raise AssertionError(
            f"whole-field unembedding requires every document to have exactly "
            f"spec.field.bricks={spec.field.bricks} bricks; got {sorted(set(x_lengths))}")
    B = spec.mask.block
    T = spec.codebook.tokens
    D = len(x_lengths)
    doc_x, x_starts, n_x = layout(x_lengths, device)
    doc_x_p, _ = pad_to(doc_x, B, value=PAD_DOC)
    doc_z, z_starts, n_z = layout([T] * D, device)
    doc_z_p, _ = pad_to(doc_z, B, value=PAD_DOC)
    return {
        "x_lengths": x_lengths, "D": D, "T": T, "B": B,
        "doc_x_p": doc_x_p, "x_starts": x_starts, "n_x": n_x,
        "z_starts": z_starts, "n_z": n_z,
        "readout": readout_positions(x_starts, x_lengths, T).to(device),
        "m_x": causal_from_lengths(doc_x_p, x_starts, x_lengths, spec),
        "m_z": causal_from_lengths(doc_z_p, z_starts, [T] * D, spec),
    }


def step(model, prior, fields, spec, weights=None, cache=None):
    """loss = mean_t ||x - U g_t||^2 + codebook term (+ optional rate), where
    g_t = D-trunk(z_{<=t}) by the causal mask and U is the unembedding: one trunk
    pass, ONE matmul, and every prefix's whole-field estimate is a row -- the
    decoder-side per-position-so-far loss in the manner of the GPT loss, as a
    tensor operation rather than a loop of masked reads.

    Every token live, every stage applied, always. Each prefix row carries weight
    1/T -- the full-budget row included (`render` is telemetry, not a privileged
    term); token j's structural exposure is (T-j+1)/T, the mean-over-prefixes
    weighting. Telemetry stays on device; nothing forces a host sync."""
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
    ids, zst, cb, commit = model.book.residual(query, S)
    est = model.decoder(pad_to(zst, B)[0], c["m_z"], c["n_z"])       # [D*T, F]
    per = (est.reshape(D, T, -1)
           - bricks.reshape(D, 1, -1)).pow(2).mean(dim=(0, 2))       # [T]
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

    loss = w["render"] * recon + w["cb"] * cb + w["commit"] * commit + w["L_R"] * lr
    counts = torch.bincount(ids.reshape(-1), minlength=spec.codebook.entries)
    tele = {"loss": loss.detach(), "L_E": bricks.new_zeros(()), "L_D": bricks.new_zeros(()),
            "render": render.detach(), "cb": cb.detach(), "commit": commit.detach(),
            "relQ": ((query - zst).norm() / query.norm().clamp(min=1e-9)).detach(),
            "types": (counts > 0).sum().detach().float(),
            "kept": float(D * T), "stages": float(S)}
    if w["L_R"]:
        tele["L_R"] = lr.detach()
    return loss, tele, cache
