#!/usr/bin/env bash
# Held-out comparison videos: one live run per scene and variant with --save-renders, then
# a WebM with ground truth on the left and the live render on the right.
# Output: out/<scene>/live/<variant>-video/{heldout/*.png,heldout.webm}
# Needs ./pre_training.sh first. Runs on the first visible GPU, e.g.
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./render_comparison.sh
# Usage: ./render_comparison.sh [scene ...]   (default: room mannequin street)
# CRF=20 ./render_comparison.sh                sharper, larger video (default 30)
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

CRF=${CRF:-30}
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=(room mannequin street)

for s in "${scenes[@]}"; do
  ckpt=out/synthetic/$s/pretrain/splats.pt
  if [ ! -f "$ckpt" ]; then
    echo "missing $ckpt - run ./pre_training.sh $s first" >&2
    exit 1
  fi
  for v in full crop; do
    d=out/$s/live/$v-video
    echo "=== comparison: $s $v ==="
    rm -rf "$d/heldout"  # stale frames from a longer earlier run would end up in the video
    python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
      --init-from "$ckpt" --variant "$v" --save-renders --out "$d"
    ffmpeg -y -loglevel error -stats -framerate 30 -i "$d/heldout/%06d.png" \
      -c:v libvpx-vp9 -crf "$CRF" -b:v 0 -row-mt 1 -pix_fmt yuv420p "$d/heldout.webm"
    echo "wrote $d/heldout.webm"
  done
done
