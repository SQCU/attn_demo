#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON_BIN:-python3}"
device="${DEVICE:-cuda:0}"
learning_rate="${LEARNING_RATE:-0.0003}"
run_name="${RUN_NAME:-codex_ii_morton_xl_lr3e4_5min}"
run_dir="${RUN_DIR:-runs/codex_codecs}"
checkpoint_dir="${CHECKPOINT_DIR:-checkpoints}"
figure_dir="${FIGURE_DIR:-figures/dragon_views_${run_name}_best}"
config="${CONFIG:-configs/dragon_views_codex_ii_morton_xl.json}"

"${python_bin}" tools/train_codex_codecs.py \
  --scheme codex_ii_morton \
  --config "${config}" \
  --out "${run_dir}/${run_name}.jsonl" \
  --ckpt "${checkpoint_dir}/${run_name}.pt" \
  --device "${device}" \
  --minutes 5 \
  --lr "${learning_rate}" \
  --batch 4 \
  --bf16 \
  --all-budgets \
  --monotonic-weight 1.0 \
  --monotonic-margin 0.0001 \
  --lr-decay-start 150 \
  --lr-final-ratio 0.1 \
  --centered-weight 0.1 \
  --basis-orthogonality-weight 1.0 \
  --subspace-weight 0.1 \
  --centered-subspace-weight 7.5 \
  --dc-subspace-weight 2.0 \
  --sparse-pursuit-weight 7.5 \
  --router-balance-weight 0.01 \
  --commitment-weight 0.05 \
  --codebook-weight 0 \
  --basis-lr-ratio 0.5 \
  --log-every 10

"${python_bin}" tools/eval_codex_codecs.py \
  --scheme codex_ii_morton \
  --config "${config}" \
  --ckpt "${checkpoint_dir}/${run_name}.pt.best" \
  --views 256 \
  --side 128 \
  --batch 16 \
  --renders 8 \
  --defpoints 4096 \
  --seed 900 \
  --device "${device}" \
  --out "${figure_dir}" \
  --image-statistics
