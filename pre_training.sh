#!/usr/bin/env bash
# Static pre-training on the rendered spiral -> out/synthetic/<scene>/pretrain/
# (splats.pt, metrics.json with the score from cam3's poses). Needs ./render.sh first.
# Runs on the first visible GPU.
# Usage: ./pre_training.sh [scene ...]        (default: room mannequin street)
# STEPS=30000                                 training steps (default)
# EXTRA="--scale 0.5" ./pre_training.sh       extra options for synthetic.py; --scale must
#                                             match the live runs' --scale
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

STEPS=${STEPS:-30000}
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=(room mannequin street)

for s in "${scenes[@]}"; do
  if [ ! -d "out/synthetic/$s/render_dynamic/cam4" ]; then
    echo "missing out/synthetic/$s/render_dynamic/cam4 - run ./render.sh $s first" >&2
    exit 1
  fi
  echo "=== pre-train: $s ==="
  python -m realtime_training.synthetic --scene "$s" --steps "$STEPS" --skip-render ${EXTRA:-}
done
