#!/usr/bin/env bash
# Test run: short live runs to fix the frame rate per training size.
# room, both variants, 1 repetition each, with the depth term (default weight).
# Pre-trains the 480x270 and 1280x720 checkpoints first, under the names sweep.sh uses,
# so the sweep reuses them later. 960x540 uses the existing out/synthetic/room/pretrain/.
# Run on the desktop from the repo root:  bash test_scripts/candidates.sh
# Result: a table at the end and in out/room/candidates/summary.md
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

data=out/synthetic/room/render_dynamic

# scale : checkpoint dir
declare -A ckpt=(
  [0.25]=out/synthetic/room/pretrain-c200000-s0.25
  [0.5]=out/synthetic/room/pretrain
  [0.6666667]=out/synthetic/room/pretrain-c200000-s0.6666667
)
for sc in 0.25 0.6666667; do
  if [ ! -f "${ckpt[$sc]}/splats.pt" ]; then
    echo "=== pre-train room at scale $sc ==="
    python -m realtime_training.synthetic --scene room --skip-render --steps 30000 \
      --scale "$sc" --pretrain-dir "$(basename "${ckpt[$sc]}")"
  fi
done

# size label : scale : frame rates to try
runs=(
  "480x270:0.25:24"
  "960x540:0.5:20 24"
  "1280x720:0.6666667:15 20"
)
for r in "${runs[@]}"; do
  IFS=: read -r size sc fpss <<< "$r"
  for fps in $fpss; do
    for v in full crop; do
      echo "=== candidate: $size at $fps fps, $v ==="
      python -m realtime_training.stream --data "$data" --init-from "${ckpt[$sc]}/splats.pt" \
        --scale "$sc" --fps "$fps" --variant "$v" \
        --out "out/room/candidates/$size-${fps}fps/$v"
    done
  done
done
python -m realtime_training.summarize out/room/candidates | tee out/room/candidates/summary.md
