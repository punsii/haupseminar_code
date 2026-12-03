#!/usr/bin/env bash
# Where a live training step's time goes: render / loss / backward / optimizer / MCMC,
# for full and crop images, at scale 1 and 0.5, with and without SSIM. One scene, one
# mid-sequence timestep, no live run. Prints a table; writes out/<scene>/live/profile/profile.json
# Needs ./pre_training.sh first. Runs on the first visible GPU, e.g.
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./profile_step.sh street
# Usage: ./profile_step.sh [scene]          (default: street)
# STEPS=50 ./profile_step.sh                timed steps per configuration (default 20)
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

s=${1:-street}
ckpt=out/synthetic/$s/pretrain/splats.pt
if [ ! -f "$ckpt" ]; then
  echo "missing $ckpt - run ./pre_training.sh $s first" >&2
  exit 1
fi
python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
  --init-from "$ckpt" --profile "${STEPS:-20}" ${EXTRA:-}
