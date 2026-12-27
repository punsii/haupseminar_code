#!/usr/bin/env bash
# Test run: can the live training learn the moving object at all
# when time is no limit? Fixed steps per timestep (--steps-per-frame, no clock), at lower
# learning rates. room, 960x540, 24 fps timesteps, scored from cam4 (tuning camera).
# Run on the desktop from the repo root:  bash test_scripts/steps.sh      (about 30-40 min)
# Result: out/room/steps/summary.md. Please copy back the whole out/room/steps folder.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

o=out/room/steps
run() {  # name, options...
  local name=$1; shift
  echo "=== $name ==="
  python -m realtime_training.stream --data out/synthetic/room/render_dynamic \
    --init-from out/synthetic/room/pretrain/splats.pt --scale 0.5 --fps 24 \
    --heldout tuning --out "$o/$name" "$@"
}

for n in 20 100; do
  for lr in 0.1 0.03 0.01; do
    extra=()
    [ "$n" = 100 ] && [ "$lr" = 0.03 ] && extra=(--save-renders)
    run "crop-s$n-lr$lr" --variant crop --steps-per-frame "$n" --lr-mult "$lr" "${extra[@]}"
  done
  for lr in 0.1 0.03; do
    extra=()
    [ "$n" = 100 ] && [ "$lr" = 0.03 ] && extra=(--save-renders)
    run "full-s$n-lr$lr" --variant full --steps-per-frame "$n" --lr-mult "$lr" "${extra[@]}"
  done
done

python -m realtime_training.summarize "$o" | tee "$o/summary.md"
