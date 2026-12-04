#!/usr/bin/env bash
set -euo pipefail
cd /workspace/QuaRot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export QUAROT_WIKITEXT2_DIR="$PWD/reproduction/data/wikitext2"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec bash reproduction/run_ppl.sh --model huggyllama/llama-7b --save_name llama1_7b_w4a4kv4 "$@"
