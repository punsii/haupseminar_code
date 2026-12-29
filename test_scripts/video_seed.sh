#!/usr/bin/env bash
# Test run: how much of the result is Gaussian splatting, and how much is just seeding?
# Per scene, three panels side by side, from the tuning camera cam4, 960x540:
#   left    ground truth
#   middle  seeding + clearing only: no optimization at all (learning rate 0, no
#           relocation, no noise); the Gaussians are only placed and switched off
#   right   seeding + clearing + Gaussian splatting training (lr x 0.1)
# Both runs are real time at 10 fps, masked variant, with large seeds: half as many
# (1500 per timestep) at 8x the radius, so they form solid surfaces the training can
# work on.
# Run on the desktop from the repo root:  bash test_scripts/video_seed.sh [scene ...]
#   (default: room mannequin street; ~5 min per scene, plus a pre-training for
#   any scene without out/synthetic/<scene>/pretrain/splats.pt)
# Result: out/<scene>/video_seed/side_by_side.webm per scene, and
# out/video_seed_summary.md. Please copy back the out/<scene>/video_seed folders without
# splats.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

SEED_POINTS=${SEED_POINTS:-1500}
SEED_SIZE=${SEED_SIZE:-8}  # not SIZE: nix shells export SIZE=size (binutils)
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=(room mannequin street)

for s in "${scenes[@]}"; do
  if [ ! -d "out/synthetic/$s/render_dynamic/cam4" ]; then
    echo "missing out/synthetic/$s/render_dynamic/cam4 - run ./render.sh $s first" >&2
    exit 1
  fi
  if [ ! -f "out/synthetic/$s/pretrain/splats.pt" ]; then
    echo "=== pre-train: $s ==="
    python -m realtime_training.synthetic --scene "$s" --steps 30000 --skip-render --scale 0.5
  fi
done

dirs=()
for s in "${scenes[@]}"; do
  o=out/$s/video_seed
  dirs+=("$o")
  run() {  # name, options...
    local name=$1; shift
    echo "=== $s: $name ==="
    rm -rf "$o/$name/heldout"  # stale frames would end up in the video
    python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
      --init-from "out/synthetic/$s/pretrain/splats.pt" --scale 0.5 --fps 10 \
      --heldout tuning --variant crop --seed-points "$SEED_POINTS" --seed-size "$SEED_SIZE" --carve \
      --save-renders --out "$o/$name" "$@"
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
done

python -m realtime_training.summarize "${dirs[@]}" | tee out/video_seed_summary.md
