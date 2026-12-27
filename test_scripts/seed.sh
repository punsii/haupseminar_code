#!/usr/bin/env bash
# Test run: first GPU test of depth seeding (--seed-points) and trail
# clearing (--carve). room, 960x540, 24 fps, scored from cam4 (tuning camera).
# Run on the desktop from the repo root, after test_scripts/steps.sh:  bash test_scripts/seed.sh  (~15 min)
# Result: out/room/seed/summary.md. Please copy back the whole out/room/seed folder.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

o=out/room/seed
run() {  # name, options...
  local name=$1; shift
  echo "=== $name ==="
  python -m realtime_training.stream --data out/synthetic/room/render_dynamic \
    --init-from out/synthetic/room/pretrain/splats.pt --scale 0.5 --fps 24 \
    --heldout tuning --out "$o/$name" "$@"
}

# real time
run crop-seed3000-carve-lr0.1  --variant crop --seed-points 3000 --carve --lr-mult 0.1 --save-renders
run full-seed3000-carve-lr0.1  --variant full --seed-points 3000 --carve --lr-mult 0.1 --save-renders
run crop-seed3000-carve-lr0.03 --variant crop --seed-points 3000 --carve --lr-mult 0.03
run crop-seed3000-carve-lr1    --variant crop --seed-points 3000 --carve
run crop-seed3000-lr0.1        --variant crop --seed-points 3000 --lr-mult 0.1
run crop-carve-lr0.1           --variant crop --carve --lr-mult 0.1
run crop-seed1000-carve-lr0.1  --variant crop --seed-points 1000 --carve --lr-mult 0.1
run crop-seed10000-carve-lr0.1 --variant crop --seed-points 10000 --carve --lr-mult 0.1
# not real time: what seeding reaches with 20 steps per timestep
run crop-seed3000-carve-lr0.1-s20 --variant crop --seed-points 3000 --carve --lr-mult 0.1 \
  --steps-per-frame 20 --save-renders

python -m realtime_training.summarize "$o" | tee "$o/summary.md"
