#!/usr/bin/env bash
# Test run: how much of the result is Gaussian splatting, and how much is just seeding?
# Three panels side by side, from the tuning camera cam4, room, 960x540:
#   left    ground truth
#   middle  seeding + clearing only: no optimization at all (learning rate 0, no
#           relocation, no noise); the Gaussians are only placed and switched off
#   right   seeding + clearing + Gaussian splatting training (lr x 0.1)
# Both runs are real time at 10 fps (more steps per timestep instead of more timesteps),
# masked variant, 3000 seeds per timestep.
# Run on the desktop from the repo root:  bash test_scripts/video_seed.sh   (~5 min)
# Result: out/room/video_seed/side_by_side.webm, plus summary.md. Please copy back the
# whole out/room/video_seed folder without splats.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

o=out/room/video_seed
run() {  # name, options...
  local name=$1; shift
  echo "=== $name ==="
  rm -rf "$o/$name/heldout"  # stale frames would end up in the video
  python -m realtime_training.stream --data out/synthetic/room/render_dynamic \
    --init-from out/synthetic/room/pretrain/splats.pt --scale 0.5 --fps 10 \
    --heldout tuning --variant crop --seed-points 3000 --carve --save-renders \
    --out "$o/$name" "$@"
}

# lr 0: the optimizer changes nothing and the position noise (scaled by the lr) is 0;
# refine-every 0: no MCMC relocation. The steps still render, which seeding needs.
run seed-only --lr-mult 0 --refine-every 0
run seed-gs   --lr-mult 0.1

# each PNG is ground truth | render; take the ground truth from the first run
ffmpeg -y -loglevel error -stats -framerate 30 \
  -i "$o/seed-only/heldout/%06d.png" -i "$o/seed-gs/heldout/%06d.png" \
  -filter_complex "[0:v]split=2[a0][a1];[a0]crop=iw/2:ih:0:0[gt];[a1]crop=iw/2:ih:iw/2:0[s];[1:v]crop=iw/2:ih:iw/2:0[g];[gt][s][g]hstack=inputs=3" \
  -c:v libvpx-vp9 -crf 24 -b:v 0 -row-mt 1 -pix_fmt yuv420p "$o/side_by_side.webm"
echo "wrote $o/side_by_side.webm  (ground truth | seeding only | seeding + splatting)"

python -m realtime_training.summarize "$o" | tee "$o/summary.md"
