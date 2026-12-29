#!/usr/bin/env bash
# Test run: what does Gaussian splatting add on top of depth seeding?
# Per scene, four panels side by side, from the tuning camera cam4, 960x540:
#   1  ground truth
#   2  seeding + clearing only: no optimization at all (learning rate 0, no relocation,
#      no noise); the Gaussians are only placed and switched off
#   3  + splatting training, constant learning rate x 0.3
#   4  + splatting training, learning rate x 1 on each timestep's first step, decaying
#      exponentially to x 0.1 at its last expected step (--lr-decay 0.1)
# All real time at 10 fps, masked variant, 1500 seeds per timestep with radii 2-20 px
# from a power law with alpha 2 (results/README.md).
# Run on the desktop from the repo root:  bash test_scripts/video_seed.sh [scene ...]
#   (default: room mannequin street; ~7 min per scene)
# SEED_POINTS=3000 SEED_MAX_PX=30 SEED_ALPHA=1 bash test_scripts/video_seed.sh room
# Result: out/<scene>/video_seed/side_by_side.webm per scene, and
# out/video_seed_summary.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

SEED_POINTS=${SEED_POINTS:-1500}
SEED_MIN_PX=${SEED_MIN_PX:-2}
SEED_MAX_PX=${SEED_MAX_PX:-20}
SEED_ALPHA=${SEED_ALPHA:-2}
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
  rm -rf "$o"  # last round's runs would end up in the summary
  run() {  # name, options...
    local name=$1; shift
    echo "=== $s: $name ==="
    python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
      --init-from "out/synthetic/$s/pretrain/splats.pt" --scale 0.5 --fps 10 \
      --heldout tuning --variant crop --seed-points "$SEED_POINTS" \
      --seed-min-px "$SEED_MIN_PX" --seed-max-px "$SEED_MAX_PX" --seed-alpha "$SEED_ALPHA" \
      --carve --save-renders --out "$o/$name" "$@"
  }
  # lr 0: the optimizer changes nothing and the position noise (scaled by the lr) is 0;
  # refine-every 0: no MCMC relocation. The steps still render, which seeding needs.
  run seed-only     --lr-mult 0 --refine-every 0
  run gs-lr0.3      --lr-mult 0.3
  run gs-lr1-decay  --lr-mult 1 --lr-decay 0.1

  # each PNG is ground truth | render; take the ground truth from the first run
  ffmpeg -y -loglevel error -stats -framerate 30 \
    -i "$o/seed-only/heldout/%06d.png" -i "$o/gs-lr0.3/heldout/%06d.png" \
    -i "$o/gs-lr1-decay/heldout/%06d.png" \
    -filter_complex "[0:v]split=2[a0][a1];[a0]crop=iw/2:ih:0:0[gt];[a1]crop=iw/2:ih:iw/2:0[p1];[1:v]crop=iw/2:ih:iw/2:0[p2];[2:v]crop=iw/2:ih:iw/2:0[p3];[gt][p1][p2][p3]hstack=inputs=4" \
    -c:v libvpx-vp9 -crf 24 -b:v 0 -row-mt 1 -pix_fmt yuv420p "$o/side_by_side.webm"
  echo "wrote $o/side_by_side.webm  (ground truth | seeding only | lr 0.3 | lr 1 decaying)"
done

python -m realtime_training.summarize "${dirs[@]}" | tee out/video_seed_summary.md
