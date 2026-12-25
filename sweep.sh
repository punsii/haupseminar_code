#!/usr/bin/env bash
# Supporting sweeps on one scene, both variants, 1 repetition per point:
#   Gaussian count at the final scale:  CAPS   (default 100000 200000 400000)
#   training scale at 200k Gaussians:   SCALES (default 0.25 0.5 1.0 of 1920x1080)
# Each point gets its own static checkpoint (pre-trained here unless it exists):
#   out/synthetic/<scene>/pretrain-c<cap>-s<scale>/
# Live runs -> out/<scene>/sweep/c<cap>-s<scale>/<variant>/, then a summary table.
# Usage: ./sweep.sh [scene]                        (default: room)
# SCALE=0.5      the final training scale, used by the Gaussian sweep
# EXTRA="--fps 15 --lr-mult 0.3 --lambda-depth 0.1" ./sweep.sh   the final live settings (not --scale)
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

s=${1:-room}
SCALE=${SCALE:-0.5}
STEPS=${STEPS:-30000}
points=()
for c in ${CAPS:-100000 200000 400000}; do points+=("$c:$SCALE"); done
for sc in ${SCALES:-0.25 0.5 1.0}; do points+=("200000:$sc"); done

declare -A seen
for p in "${points[@]}"; do
  [ -n "${seen[$p]:-}" ] && continue
  seen[$p]=1
  c=${p%%:*}; sc=${p##*:}
  tag=c$c-s$sc
  ckpt=out/synthetic/$s/pretrain-$tag/splats.pt
  if [ ! -f "$ckpt" ]; then
    echo "=== sweep pre-train: $s $tag ==="
    python -m realtime_training.synthetic --scene "$s" --skip-render --steps "$STEPS" \
      --cap-max "$c" --scale "$sc" --pretrain-dir "pretrain-$tag"
  fi
  for v in full crop; do
    echo "=== sweep live: $s $tag $v ==="
    python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
      --init-from "$ckpt" --scale "$sc" --variant "$v" --out "out/$s/sweep/$tag/$v" ${EXTRA:-}
  done
done
python -m realtime_training.summarize "out/$s/sweep" | tee "out/$s/sweep/summary.md"
