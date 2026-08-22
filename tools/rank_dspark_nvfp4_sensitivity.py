#!/usr/bin/env python3
"""Rank DSpark weight groups for mixed BF16/NVFP4 retention.

This is a one-sample-free sensitivity screen: it computes the first-order
output perturbation proxy ``||W-Q(W)||`` with row/column energy weighting,
then estimates group covariance under randomized group dropouts.  It is not
a substitute for teacher logits; the resulting ranking is intended to choose
the small set of BF16 holdouts for a subsequent fixed-prompt logit canary.
"""
import argparse
import json
import os

import torch
from safetensors import safe_open
from compressed_tensors.compressors.nvfp4.helpers import pack_fp4_to_uint8


def quant_error(weight):
    m, n = weight.shape
    blocks = weight.float().reshape(m, n // 16, 16)
    scale = blocks.abs().amax(-1).clamp_min(1e-12) / 6.0
    q = (blocks / scale.unsqueeze(-1)).round().clamp(-6, 6) * scale.unsqueeze(-1)
    q = q.reshape(m, n)
    row_energy = weight.float().pow(2).mean(1).sqrt().clamp_min(1e-8)
    col_energy = weight.float().pow(2).mean(0).sqrt().clamp_min(1e-8)
    err = (weight.float() - q).pow(2)
    weighted = err * row_energy[:, None] * col_energy[None, :]
    return float(weighted.mean()), err.mean(1).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dropout-runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260821)
    ap.add_argument("--retain-fraction", type=float, default=0.30)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    groups = []
    with safe_open(os.path.join(args.source, "model.safetensors"), framework="pt", device="cpu") as src:
        for name in src.keys():
            if not name.endswith(".weight") or src.get_tensor(name).ndim != 2:
                continue
            if ".mlp." not in name and ".feed_forward." not in name:
                continue
            w = src.get_tensor(name)
            if w.shape[1] % 16:
                continue
            score, rows = quant_error(w)
            groups.append({"name": name[:-7], "score": score, "rows": rows})
    if not groups:
        raise RuntimeError("no DSpark linear groups found")
    base = torch.tensor([g["score"] for g in groups], dtype=torch.float64)
    samples = []
    for _ in range(max(1, args.dropout_runs)):
        keep = torch.rand(len(groups)) < args.retain_fraction
        samples.append((base * keep.double()).tolist())
    sample_matrix = torch.tensor(samples, dtype=torch.float64)
    covariance = torch.cov(sample_matrix.T) if sample_matrix.shape[0] > 1 else torch.zeros((len(groups), len(groups)))
    for i, g in enumerate(groups):
        g["dropout_mean"] = float(sample_matrix[:, i].mean())
        g["dropout_variance"] = float(sample_matrix[:, i].var(unbiased=False))
        g["covariance_mass"] = float(covariance[i].abs().sum())
        rows = g.pop("rows")
        order = torch.argsort(rows, descending=True)
        g["sensitive_rows"] = [int(x) for x in order[: max(1, int(len(rows) * 0.20))].tolist()]
        selected = order[: max(1, int(len(rows) * 0.20))]
        g["sensitive_row_fraction"] = float(rows[selected].sum() / rows.sum().clamp_min(1e-12))
    groups.sort(key=lambda g: (g["score"], g["covariance_mass"]), reverse=True)
    payload = {"method": "weighted-first-order-nvfp4-error", "dropout_runs": args.dropout_runs,
               "retain_fraction": args.retain_fraction, "seed": args.seed,
               "warning": "proxy ranking; validate selected retention masks with fixed-prompt teacher logits",
               "groups": groups}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
