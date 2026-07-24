# sample_image_t5.py -- render what the model thinks text looks like.
#
# loads a tinystories-img checkpoint, encodes a text snippet as ascii tokens, decodes
# 480 image-patch tokens autoregressively, unpacks them into a 128x30 1-bit raster and
# writes PNGs. the payoff question: did a transformer learn typography from pdflatex.
#
# usage: uv run python sample_image_t5.py --ckpt logs/<run>/state_step002000.pt \
#            --text "once upon a time there was a little girl named lucy" --out sample.png

import argparse

import numpy as np
import torch

import pgptlformer

PAGE_W, PAGE_H = 128, 30
ROW_BYTES = PAGE_W // 8
IMG_TOKENS = ROW_BYTES * PAGE_H     # 480
IMG_TOKEN_BASE = 256
ENC_LEN = 96


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["model_args"]
    model = pgptlformer.PGPT_Lformer(cfg).to(device)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    model.eval()
    return model, cfg


@torch.no_grad()
def generate_image_tokens(model, cfg, text, device, temperature=0.0):
    pad = cfg["pad_token_id"]
    enc = torch.full((1, ENC_LEN), pad, dtype=torch.long, device=device)
    ids = [ord(c) for c in text[:ENC_LEN] if 0 <= ord(c) < 256]
    enc[0, : len(ids)] = torch.tensor(ids, device=device)
    enc_mask = enc != pad

    memory = model.encode(enc, enc_mask)
    dec = torch.full((1, 1), pad, dtype=torch.long, device=device)  # rolled-in pad start
    out = []
    for step in range(IMG_TOKENS):
        logits = model.decode_step(dec, memory, enc_mask)[0, -1]
        if step == 0:
            # THE FIRST STEP IS A FULLY-MASKED ATTENTION ROW. dec is [[pad]], so
            # decoder_padding_mask is [[False]] and every decoder block's self-attention
            # row 0 has zero live keys. training has the same property (position 0 is
            # always the rolled-in pad), and mtp_head refuses to anchor position 0 for
            # exactly this reason -- but what SDPA RETURNS for that row is backend- and
            # device-dependent: torch 2.5.1 returns zeros on the cpu and flash paths and
            # NaN on the math backend. a NaN here makes argmax return 0, and 0 - 256 in
            # tokens_to_png underflows a uint8 into 65280 -> a silently garbage png
            # instead of an error. checked ONCE, on the step that can produce it.
            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "decode step 0 produced non-finite logits. the decoder's first "
                    "self-attention row is fully masked (dec=[[pad]] is the training "
                    "convention) and this SDPA backend returns NaN for that row rather "
                    "than zeros. select a backend that does not, e.g. "
                    "torch.nn.attention.sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION).")
        # keep the decode on the image alphabet -- everything else is a wasted pixel
        logits[:IMG_TOKEN_BASE] = float("-inf")
        logits[IMG_TOKEN_BASE + 256:] = float("-inf")
        if temperature > 0:
            tok = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
        else:
            tok = logits.argmax()[None]
        out.append(tok.item())
        dec = torch.cat([dec, tok.view(1, 1)], dim=1)
    return out


def tokens_to_png(tokens, out_path):
    # `t - IMG_TOKEN_BASE` used to be computed straight into a uint8 array: any token
    # below 256 (which is what argmax returns from an all-NaN logit row) wrapped around
    # into a valid-looking byte and produced a garbage image with no complaint. range
    # check first, in python, once per image -- this is a sampler, not a training step.
    bad = [t for t in tokens if not (IMG_TOKEN_BASE <= t < IMG_TOKEN_BASE + 256)]
    if bad:
        raise ValueError(
            f"{len(bad)} of {len(tokens)} decoded tokens are outside the image alphabet "
            f"[{IMG_TOKEN_BASE}, {IMG_TOKEN_BASE + 256}) -- e.g. {bad[:8]}. these would "
            f"have wrapped a uint8 and written a silently corrupt png.")
    bytes_ = np.array([t - IMG_TOKEN_BASE for t in tokens], dtype=np.uint8)
    bits = np.unpackbits(bytes_.reshape(PAGE_H, ROW_BYTES), axis=1)   # 1 = ink
    img = ((1 - bits) * 255).astype(np.uint8)                          # ink -> black
    from torchvision.io import write_png
    write_png(torch.from_numpy(img)[None], out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", default="once upon a time there was a little girl named lucy")
    ap.add_argument("--out", default="sample.png")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, cfg = load_model(args.ckpt, args.device)
    toks = generate_image_tokens(model, cfg, args.text, args.device, args.temperature)
    tokens_to_png(toks, args.out)
