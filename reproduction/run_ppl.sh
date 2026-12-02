#!/usr/bin/env bash
set -euo pipefail
cd /workspace/QuaRot
exec python fake_quant/main.py \
  --model meta-llama/Llama-2-7b-hf \
  --rotate --fp32_had --w_bits 4 --w_clip \
  --a_bits 4 --a_clip_ratio 0.9 \
  --k_bits 4 --k_groupsize 128 --k_asym --k_clip_ratio 0.95 \
  --v_bits 4 --v_groupsize 128 --v_asym --v_clip_ratio 0.95 \
  --cal_dataset wikitext2 --eval_dataset wikitext2 \
  --nsamples 128 --bsz 1 --seed 0 --save_name quarot_w4a4kv4 "$@"
