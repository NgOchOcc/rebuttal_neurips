#!/usr/bin/env bash
# Qwen3-4B: chạy tuần tự AIME24 -> AIME25 -> AIME26 trên 1 GPU, log real-time ra file.
# Dùng: GPU=0 bash scripts/run_qwen3_4b.sh
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
N=${N:-32}
MAX_TOKENS=${MAX_TOKENS:-4096}
THINKING=${THINKING:-off}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.45}   # chừa chỗ cho PRM đồng trú (best-of-N)
MODEL=Qwen/Qwen3-4B

mkdir -p out/logs
LOG=out/logs/qwen3-4b_think-${THINKING}_n${N}.log

echo "[$(date)] start $MODEL on GPU $GPU -> $LOG"
CUDA_VISIBLE_DEVICES="$GPU" python -u run.py \
  --model "$MODEL" \
  --dataset all \
  --n "$N" \
  --max-tokens "$MAX_TOKENS" \
  --thinking "$THINKING" \
  --gpu-mem-util "$GPU_MEM_UTIL" \
  --out-dir out \
  --log-file "$LOG"
