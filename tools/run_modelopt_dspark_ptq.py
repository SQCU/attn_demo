#!/usr/bin/env python3
"""ModelOpt NVFP4 PTQ for a DSpark checkpoint.

This intentionally requires NVIDIA ModelOpt; it never silently substitutes a
home-grown weight cast.  The calibration callback must run representative
teacher-distribution inputs before export.
"""
import argparse, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calibration-jsonl", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--samples", type=int, default=512)
    args = ap.parse_args()
    try:
        import torch
        import transformers
        import modelopt.torch.quantization as mtq
        from modelopt.torch.export import export_hf_checkpoint
    except ImportError as e:
        raise SystemExit("NVIDIA ModelOpt PTQ is required; install nvidia-modelopt in the serving environment before running this tool: " + str(e))
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    rows = [json.loads(x) for x in Path(args.calibration_jsonl).read_text().splitlines()[:args.samples]]
    batches = []
    for row in rows:
        text = row.get("prompt") or row.get("text") or row.get("input")
        if text: batches.append(tokenizer(text, return_tensors="pt", truncation=True, max_length=32768).to(model.device))
    def forward_loop(m):
        for batch in batches:
            with torch.no_grad(): m(**batch)
    # NVIDIA recommends MLP-only NVFP4 for preserving sensitive attention paths.
    mtq.quantize(model, mtq.NVFP4_MLP_ONLY_CFG, forward_loop)
    export_hf_checkpoint(model, args.output)

if __name__ == "__main__": main()
