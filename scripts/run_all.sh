#!/usr/bin/env bash
# Run test-time scaling eval for both Qwen3 models across AIME24/25/26.
set -euo pipefail
cd "$(dirname "$0")/.."

N=${N:-16}
THINKING=${THINKING:-on}

for MODEL in Qwen/Qwen3-4B Qwen/Qwen3-8B; do
  python run.py \
    --model "$MODEL" \
    --dataset all \
    --n "$N" \
    --thinking "$THINKING" \
    --out-dir out
done
