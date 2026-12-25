#!/usr/bin/env bash
# Hyperparameter tuning on the tuning camera cam4 (never reported): a grid over the live
# learning rates and the depth weight, both variants, 1 repetition each, on one scene.
# -> out/<scene>/tune/lr<L>-means<M>-depth<D>/<variant>/, then a summary table.
# Needs ./pre_training.sh first. Pass the chosen resolution and fps through EXTRA.
# Usage: ./tune.sh [scene]                         (default: room)
# LR_MULTS="1 0.3 0.1"       --lr-mult values (all learning rates)
# MEANS_MULTS="1 0.1"        --means-lr-mult values (positions, on top of --lr-mult)
# DEPTHS="0 0.03 0.1 0.3"    --lambda-depth values
# EXTRA="--scale 0.5 --fps 15" ./tune.sh   (the chosen resolution and fps; not the grid flags)
# Selection rule (agreed): highest whole-image PSNR over the final tenth, as long as
# neither foreground nor background gets worse.
set -euo pipefail
cd "$(dirname "$0")"
# gsplat warns about TORCH_CUDA_ARCH_LIST on every kernel load; harmless
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

s=${1:-room}
ckpt=out/synthetic/$s/pretrain/splats.pt
if [ ! -f "$ckpt" ]; then
  echo "missing $ckpt - run ./pre_training.sh $s first" >&2
  exit 1
fi
for lr in ${LR_MULTS:-1 0.3 0.1}; do
  for m in ${MEANS_MULTS:-1 0.1}; do
    for d in ${DEPTHS:-0 0.03 0.1 0.3}; do
      for v in full crop; do
        out=out/$s/tune/lr$lr-means$m-depth$d/$v
        echo "=== tune: $s lr x$lr means x$m depth $d $v ==="
        python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
          --init-from "$ckpt" --heldout tuning --variant "$v" --out "$out" \
          --lr-mult "$lr" --means-lr-mult "$m" --lambda-depth "$d" ${EXTRA:-}
      done
    done
  done
done
python -m realtime_training.summarize "out/$s/tune" | tee "out/$s/tune/summary.md"
