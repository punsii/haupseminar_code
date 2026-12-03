#!/usr/bin/env bash
# Render, convert and pre-train the synthetic scenes -> out/synthetic/<scene>/
# Usage: ./pre_training.sh [scene ...]        (default: room mannequin street)
# Extra options for synthetic.py via EXTRA, e.g. EXTRA="--skip-render" ./pre_training.sh room
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

STEPS=${STEPS:-30000}
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=(room mannequin street)

for s in "${scenes[@]}"; do
  echo "=== pre-train: $s ==="
  python -m realtime_training.synthetic --scene "$s" --steps "$STEPS" ${EXTRA:-}
done
