#!/usr/bin/env bash
# Live training: every scene x variant x repetition -> out/<scene>/live/<variant>-rep<N>/
# plus one static reference per scene (the checkpoint without live updates, scored the
# same way) -> out/<scene>/live/static-reference/. Needs ./pre_training.sh first.
# Usage: ./live_training.sh [scene ...]            (default: room mannequin street)
# REPS=1 ./live_training.sh room                   fewer repetitions
# EXTRA="--fps 15" ./live_training.sh              extra options for stream.py
# Tables afterwards: python -m realtime_training.summarize out/*/live
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

REPS=${REPS:-3}
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=(room mannequin street)

for s in "${scenes[@]}"; do
  ckpt=out/synthetic/$s/pretrain/splats.pt
  if [ ! -f "$ckpt" ]; then
    echo "missing $ckpt - run ./pre_training.sh $s first" >&2
    exit 1
  fi
  data=out/synthetic/$s/render_dynamic
  echo "=== static reference: $s ==="
  python -m realtime_training.stream --data "$data" --init-from "$ckpt" \
    --static-reference ${EXTRA:-}
  for v in full crop; do
    for ((r = 0; r < REPS; r++)); do
      echo "=== live: $s $v rep $r ==="
      python -m realtime_training.stream --data "$data" --init-from "$ckpt" \
        --variant "$v" --rep "$r" ${EXTRA:-}
    done
  done
done
dirs=()
for s in "${scenes[@]}"; do dirs+=("out/$s/live"); done
python -m realtime_training.summarize "${dirs[@]}"
