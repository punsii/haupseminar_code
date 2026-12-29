#!/usr/bin/env bash
# Parameter sweep for live training with depth seeding + clearing, all three scenes,
# scored from the tuning camera cam4. One new process per run. Settings and their meaning:
# results/README.md.
#
# Baseline: lr x 0.3 constant (decay 1), 1500 seeds per timestep with radii 2-20 px drawn
# from a power law with alpha 2, 960x540, 10 fps, depth weight 0.1, position lr x 1,
# masked variant (crop), clearing on.
# Priorities (each block runs for all scenes before the next block starts):
#   1  baseline, 3 repetitions (how much runs scatter)
#   2  learning rate 0.1 / 0.3 / 1 / 3  x  decay within a timestep 1 / 0.3 / 0.1 / 0.01
#   3  seed radius distribution alpha 1 / 2 / 3  x  seed count 400 / 1500 / 4000
#   4  resolution x fps: 480x270 at 10/15/20/24, 960x540 at 5/7.5/10/15/20,
#      1280x720 at 5/7.5/10/15. Seed radii scale with the image width, so seeds keep
#      their physical size. Pre-trains the 480x270 and 1280x720 checkpoints first where
#      missing (~10 min each).
#   5  depth weight 0 / 0.3
#   6  position learning rate x 0.3
#   7  full image instead of masked
# Everything else stays at the baseline. About 126 runs, roughly 2.5-3.5 h.
#
# Run on the desktop from the repo root:  bash test_scripts/sweep_seed.sh [scene ...]
# A run whose run.json exists is skipped: the script can be stopped and restarted.
# Output: out/sweep/<scene>/<run>/ (run.json, live.csv; splats.pt is deleted after each
# run), out/sweep/summary.md. Copy back with tmp_copy.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=(room mannequin street)
O=out/sweep
t_start=$(date +%s)
n_done=0

for s in "${scenes[@]}"; do
  if [ ! -f "out/synthetic/$s/pretrain/splats.pt" ]; then
    echo "missing out/synthetic/$s/pretrain/splats.pt - run ./pre_training.sh $s first" >&2
    exit 1
  fi
done

# training size -> scale at load, checkpoint, seed radius factor (relative to 960 px wide)
scale_of() { case $1 in 480x270) echo 0.25;; 960x540) echo 0.5;; 1280x720) echo 0.6666667;; esac; }
px_factor() { case $1 in 480x270) echo 0.5;; 960x540) echo 1;; 1280x720) echo 1.3333333;; esac; }
ckpt_of() {  # scene, size
  case $2 in
    960x540) echo "out/synthetic/$1/pretrain" ;;
    *) echo "out/synthetic/$1/pretrain-c200000-s$(scale_of "$2")" ;;
  esac
}

# run <scene> [key=value ...]: one live run, baseline values unless overridden
run() {
  local s=$1; shift
  local lr=0.3 decay=1 n=1500 a=2 res=960x540 fps=10 depth=0.1 mm=1 variant=crop rep=0
  local kv
  for kv in "$@"; do local "$kv"; done
  local tag="lr$lr-d$decay-n$n-a$a-$res-f$fps-dep$depth-m$mm-$variant-rep$rep"
  local dir=$O/$s/$tag
  if [ -f "$dir/run.json" ]; then
    return
  fi
  local f; f=$(px_factor "$res")
  local minpx maxpx
  minpx=$(awk -v f="$f" 'BEGIN { printf "%.4g", 2 * f }')
  maxpx=$(awk -v f="$f" 'BEGIN { printf "%.4g", 20 * f }')
  local el=$(( $(date +%s) - t_start ))
  echo "=== [$((el / 60)) min, $n_done runs] $s: $tag ==="
  python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
    --init-from "$(ckpt_of "$s" "$res")/splats.pt" --scale "$(scale_of "$res")" \
    --fps "$fps" --heldout tuning --variant "$variant" \
    --lr-mult "$lr" --lr-decay "$decay" --means-lr-mult "$mm" --lambda-depth "$depth" \
    --seed-points "$n" --seed-min-px "$minpx" --seed-max-px "$maxpx" --seed-alpha "$a" \
    --carve --out "$dir" || { echo "!!! run failed: $s $tag (continuing)" >&2; return 0; }
  rm -f "$dir/splats.pt"
  n_done=$((n_done + 1))
}

# 1: baseline, 3 repetitions
for s in "${scenes[@]}"; do
  for rep in 0 1 2; do run "$s" rep=$rep; done
done

# 2: learning rate x decay
for s in "${scenes[@]}"; do
  for lr in 0.1 0.3 1 3; do
    for decay in 1 0.3 0.1 0.01; do run "$s" lr=$lr decay=$decay; done
  done
done

# 3: seed radius distribution x seed count
for s in "${scenes[@]}"; do
  for a in 1 2 3; do
    for n in 400 1500 4000; do run "$s" a=$a n=$n; done
  done
done

# 4: resolution x fps (pre-training first where needed)
for s in "${scenes[@]}"; do
  for res in 480x270 1280x720; do
    ck=$(ckpt_of "$s" "$res")
    if [ ! -f "$ck/splats.pt" ]; then
      echo "=== pre-train $s at $res ==="
      python -m realtime_training.synthetic --scene "$s" --skip-render --steps 30000 \
        --scale "$(scale_of "$res")" --pretrain-dir "$(basename "$ck")"
    fi
  done
done
for s in "${scenes[@]}"; do
  for fps in 10 15 20 24; do run "$s" res=480x270 fps=$fps; done
  for fps in 5 7.5 10 15 20; do run "$s" res=960x540 fps=$fps; done
  for fps in 5 7.5 10 15; do run "$s" res=1280x720 fps=$fps; done
done

# 5-7: depth weight, position learning rate, full image
for s in "${scenes[@]}"; do
  for depth in 0 0.3; do run "$s" depth=$depth; done
  run "$s" mm=0.3
  run "$s" variant=full
done

el=$(( $(date +%s) - t_start ))
echo "=== sweep done: $n_done new runs in $((el / 60)) min ==="
dirs=()
for s in "${scenes[@]}"; do dirs+=("$O/$s"); done
python -m realtime_training.summarize "${dirs[@]}" | tee "$O/summary.md"
