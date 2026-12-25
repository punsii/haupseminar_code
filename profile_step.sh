#!/usr/bin/env bash
# Where a live training step's time and GPU memory go: render / loss / backward /
# optimizer / MCMC, plus one held-out render, for full and crop images at each training
# size, with plain L1, with SSIM and with the depth term. One scene, one mid-sequence
# timestep, no live run. Prints a table; writes out/<scene>/live/profile/profile.json
# Needs ./pre_training.sh first (any checkpoint of the scene will do: the step cost
# depends on the Gaussian count and the image size, not on the training quality).
# Usage: ./profile_step.sh [scene]          (default: room)
# STEPS=50 ./profile_step.sh                timed steps per configuration (default 20)
# SIZES=480x270,960x540 ./profile_step.sh   training sizes (default 480x270 ... 1920x1080)
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

s=${1:-room}
ckpt=out/synthetic/$s/pretrain/splats.pt
if [ ! -f "$ckpt" ]; then
  echo "missing $ckpt - run ./pre_training.sh $s first" >&2
  exit 1
fi
python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
  --init-from "$ckpt" --profile "${STEPS:-20}" \
  --profile-sizes "${SIZES:-480x270,960x540,1280x720,1920x1080}" ${EXTRA:-}
