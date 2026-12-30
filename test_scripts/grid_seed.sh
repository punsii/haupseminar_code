#!/usr/bin/env bash
# Phase 1, the last hyperparameter tuning: full grid over the settings that mattered in
# the 2026-12-29 sweep (results/2026-12-29_sweep/NOTES.md), all three scenes, scored from
# the tuning camera cam4. One new process per run. Settings: results/README.md.
#
# Fixed: 960x540, 10 fps, masked (crop), constant learning rate (decay 1), position lr
# x 1, seed radii 2-20 px, clearing on.
# Grid (36 settings x 3 scenes = 108 runs, ~45 min):
#   learning rate   1 / 1.7 / 3
#   seed alpha      2 / 3 / 4      (radius distribution p(r) ~ r^-alpha)
#   seeds           800 / 1500     (per timestep)
#   depth weight    0 / 0.1
# Then the 3 best settings get 2 more repetitions each (18 runs, ~7 min). Score of a
# setting: mean_ssim_fg, averaged over its repetitions, then over the scenes; one common
# setting for all scenes. The best goes to out/grid/best.env, which
# test_scripts/resfps.sh (phase 2) reads.
#
# Run on the desktop from the repo root:  bash test_scripts/grid_seed.sh
# Restartable: runs whose run.json exists are skipped.
# Output: out/grid/<scene>/lr<lr>-n<seeds>-a<alpha>-dep<depth>-rep<k>/ (run.json,
# live.csv), out/grid/ranking.md, out/grid/best.env. Copy back with tmp_copy.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"
source test_scripts/live_common.sh

scenes=(room mannequin street)
O=out/grid
ensure_inputs 960x540

run() {  # scene, lr, seeds, alpha, depth, rep
  local s=$1 lr=$2 n=$3 a=$4 depth=$5 rep=$6
  live "$s" 960x540 "$O/$s/lr$lr-n$n-a$a-dep$depth-rep$rep" \
    --fps 10 --heldout tuning --variant crop --lr-mult "$lr" --lr-decay 1 \
    --lambda-depth "$depth" --seed-points "$n" --seed-min-px 2 --seed-max-px 20 \
    --seed-alpha "$a" --carve
}

# the grid, one repetition
for s in "${scenes[@]}"; do
  for lr in 1 1.7 3; do
    for a in 2 3 4; do
      for n in 800 1500; do
        for depth in 0 0.1; do run "$s" $lr $n $a $depth 0; done
      done
    done
  done
done

# 2 more repetitions of the 3 best settings
for setting in $(python test_scripts/rank.py "$O" --top 3); do
  lr=${setting#lr}; lr=${lr%%-*}
  n=${setting#*-n}; n=${n%%-*}
  a=${setting#*-a}; a=${a%%-*}
  depth=${setting#*-dep}
  for s in "${scenes[@]}"; do
    for rep in 1 2; do run "$s" "$lr" "$n" "$a" "$depth" $rep; done
  done
done

python test_scripts/rank.py "$O" --table > "$O/ranking.md"
python test_scripts/rank.py "$O" --env "$O/best.env"
el=$(( $(date +%s) - t_start ))
echo "=== grid done: $n_done new runs in $((el / 60)) min; ranking in $O/ranking.md ==="
cat "$O/best.env"
