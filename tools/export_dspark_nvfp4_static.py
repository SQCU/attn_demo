#!/usr/bin/env python3
"""Static NVFP4 exporter for the Gemma4 DSpark draft.

This is an intentionally calibration-free fallback.  It uses the NVIDIA/vLLM
NVFP4 convention: signed E2M1 values packed two per byte, per-row groups of
16, FP8 E4M3 block scales, and BF16 KV/cache at runtime.  It is not a claim of
accuracy parity with ModelOpt PTQ; ModelOpt remains preferred when installed.
"""
import argparse, json, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.compressors.nvfp4.helpers import pack_fp4_to_uint8

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--scope", choices=("mlp", "all"), default="mlp",
                    help="Quantize only MLP projections (recommended) or every linear.")
    ap.add_argument("--activation-mode", choices=("native", "nvfp4"), default="native",
                    help="Keep native activations (W4A16) or emit NVFP4 input scales (W4A4).")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    with safe_open(os.path.join(args.source, "model.safetensors"), framework="pt", device="cpu") as src:
        out = {}
        for name in src.keys():
            w = src.get_tensor(name)
            linear = (w.ndim == 2 and w.shape[1] % 16 == 0
                      and not any(x in name for x in ("embed_tokens", "lm_head", "embedding_projection"))
                      and (args.scope == "all" or ".mlp." in name or ".feed_forward." in name))
            if not linear:
                out[name] = w
                continue
            m, n = w.shape
            blocks = w.float().reshape(m, n // 16, 16)
            scale = blocks.abs().amax(-1).clamp_min(1e-12) / 6.0
            q = (blocks / scale.unsqueeze(-1)).reshape(m, n)
            module = name[:-len(".weight")] if name.endswith(".weight") else name
            out[module + ".weight_packed"] = pack_fp4_to_uint8(q)
            out[module + ".weight_scale"] = scale.to(torch.float8_e4m3fn)
            out[module + ".weight_global_scale"] = torch.ones(1, dtype=torch.float32)
            if args.activation_mode == "nvfp4":
                out[module + ".input_global_scale"] = torch.ones(1, dtype=torch.float32)
    save_file(out, os.path.join(args.output, "model.safetensors"), metadata={"format":"pt"})
    cfg = json.load(open(os.path.join(args.source, "config.json")))
    group = {"format":"nvfp4-pack-quantized", "targets":["Linear"],
             "weights":{"num_bits":4,"type":"float","strategy":"tensor_group",
                         "group_size":16,"symmetric":True,
                         "scale_dtype":"torch.float8_e4m3fn","dynamic":False,
                         "observer":"memoryless_minmax","actorder":"static"}}
    if args.activation_mode == "nvfp4":
        group["input_activations"] = {"num_bits":4,"type":"float",
            "strategy":"tensor_group","group_size":16,"symmetric":True,
            "scale_dtype":"torch.float8_e4m3fn","dynamic":"local"}
    cfg["quantization_config"] = {"quant_method":"compressed-tensors",
        "format":"nvfp4-pack-quantized","quantization_status":"compressed",
        "ignore":["embed_tokens","lm_head","embedding_projection"],
        "config_groups":{"group_0":group}}
    with open(os.path.join(args.output, "config.json"), "w") as f: json.dump(cfg, f, indent=2, sort_keys=True); f.write("\n")
    shutil.copy2(os.path.join(args.source, "tokenizer.json"), os.path.join(args.output, "tokenizer.json")) if os.path.exists(os.path.join(args.source,"tokenizer.json")) else None

if __name__ == "__main__": main()
