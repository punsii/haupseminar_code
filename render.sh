#!/usr/bin/env bash
# Render the synthetic scenes on the CPU (no GPU needed) and convert the static spiral
# -> out/synthetic/<scene>/{render_static,render_dynamic,static}/
# Defaults: 1920x1080, 72 spiral views, 240 frames at 30 fps; cameras cam0-2 (training),
# cam3 (held-out, reported), cam4 (tuning only). Progress lines show the time left.
# Usage: ./render.sh [scene ...]                   (default: room mannequin street)
# EXTRA="--width 1280 --height 720" ./render.sh     extra options for synthetic.py
set -euo pipefail
cd "$(dirname "$0")"

scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=(room mannequin street)

for s in "${scenes[@]}"; do
  echo "=== render: $s ==="
  python -m realtime_training.synthetic --scene "$s" --skip-train ${EXTRA:-}
done
