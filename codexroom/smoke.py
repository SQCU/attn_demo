import json

import torch

import dragonsdf
import sparsefield

from .layouts import build_layout, pack_fields
from .masks import MaskPolicy, build_codec_masks
from .model import CodexRoomCodec
from .randomizers import draw_training
from .spec import load


def dragon_field(spec):
    side = 32
    brick = (8, 8, 8)
    levels = 2
    sheet = dragonsdf.DragonSheet(turns=2.0, amp=0.10)
    sampler = dragonsdf.block_sampler(sheet, side)
    return sparsefield.fullcoeffs(
        sampler,
        grid=(side, side, side),
        brick=brick,
        levels=levels,
    )


def main():
    torch.manual_seed(0)
    spec = load()
    field = dragon_field(spec)
    packed = pack_fields([field], spec)
    draws = draw_training(
        num_documents=1,
        max_tokens=spec.codebook.tokens,
        max_stages=spec.codebook.stages,
        seed=0,
        keep_all=spec.dropout.keep_all,
    )
    layout = build_layout(packed, draws, spec)
    masks = build_codec_masks(
        layout, packed, spec, MaskPolicy(window=None))
    model = CodexRoomCodec(spec, k=3).eval()
    with torch.no_grad():
        output = model(packed, layout, masks)
    print(json.dumps({
        "torch": torch.__version__,
        "bricks": packed.real_count,
        "brick_width": int(packed.x.shape[-1]),
        "budget": int(draws.budgets[0]),
        "stages": int(draws.stages[0]),
        "priced_z_symbols": output.z_symbol_count,
        "L_E_bits": float(output.losses.encoder_bits),
        "L_R_bits": float(output.losses.rate_bits),
        "L_D_bits": float(output.losses.decoder_bits),
        "transmitted_bits": float(output.losses.transmitted_bits),
        "render_mse": float(output.losses.render_mse),
        "simvq_codebook_loss": float(output.losses.simvq_codebook_loss),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
