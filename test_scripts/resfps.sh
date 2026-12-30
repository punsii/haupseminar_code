#!/usr/bin/env bash
# Phase 2, the reported runs: resolution x fps with the setting phase 1 chose
# (test_scripts/grid_seed.sh -> out/grid/best.env), all three scenes, scored from the
# held-out camera cam3 (the camera the paper reports). One new process per run.
# Settings: results/README.md.
#
# Points (13): 480x270 at 10 / 15 / 20 / 24 fps, 960x540 at 5 / 7.5 / 10 / 15 / 20,
#              1280x720 at 5 / 7.5 / 10 / 15.
# Per scene and point:
#   crop-rep0..2   masked variant, 3 repetitions
#   full-rep0..2   full-image variant, 3 repetitions
#   seed-only      seeding + clearing without optimization (learning rate 0, no
#                  relocation): what splatting adds on top
#   static         the pre-trained model without any update (reference, no object)
# 13 x 3 x 8 = 312 runs, roughly 2 h. Order: repetition 0 of every point and the
# controls first, then repetitions 1 and 2, so a stopped run still covers every point.
# Seed radii 2-20 px at 960 px wide, scaled with the width (same physical size).
# Videos: at the points in VIDEO_POINTS (default 960x540@10) repetition 0 and the
# seeding-only control save their renders, and each scene gets
#   out/resfps/<scene>/<size>-f<fps>/side_by_side.webm
#   (ground truth | seeding only | masked | full).
#
# Run on the desktop from the repo root:  bash test_scripts/resfps.sh
#   VIDEO_POINTS="960x540@10 1280x720@5" bash test_scripts/resfps.sh
# Restartable: runs whose run.json exists are skipped.
# Output: out/resfps/<scene>/<size>-f<fps>/<run>/ (run.json, live.csv),
# out/resfps/summary.md, out/resfps/setting.env (copy of the setting used).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"
source test_scripts/live_common.sh

BEST=out/grid/best.env
if [ ! -f "$BEST" ]; then
  echo "missing $BEST - run test_scripts/grid_seed.sh first" >&2
  exit 1
fi
source "$BEST"  # LR, N, A, DEPTH
echo "setting: lr x $LR, $N seeds, alpha $A, depth weight $DEPTH"
VIDEO_POINTS=${VIDEO_POINTS:-960x540@10}

scenes=(room mannequin street)
points=(480x270@10 480x270@15 480x270@20 480x270@24
        960x540@5 960x540@7.5 960x540@10 960x540@15 960x540@20
        1280x720@5 1280x720@7.5 1280x720@10 1280x720@15)
O=out/resfps
mkdir -p "$O"
cp "$BEST" "$O/setting.env"
ensure_inputs 480x270 960x540 1280x720

is_video() { [[ " $VIDEO_POINTS " == *" $1 "* ]]; }

run() {  # scene, point, name, options...
  local s=$1 p=$2 name=$3; shift 3
  local res=${p%@*} fps=${p#*@}
  live "$s" "$res" "$O/$s/$res-f$fps/$name" --fps "$fps" --heldout heldout "$@"
}
seeding() {  # size
  echo --seed-points "$N" --seed-min-px "$(seed_px "$1" 2)" \
    --seed-max-px "$(seed_px "$1" 20)" --seed-alpha "$A" --carve
}
trained() {  # scene, point, variant, rep
  local s=$1 p=$2 v=$3 rep=$4 extra=()
  [ "$rep" = 0 ] && is_video "$p" && extra=(--save-renders)
  # shellcheck disable=SC2046
  run "$s" "$p" "$v-rep$rep" --variant "$v" --lr-mult "$LR" --lr-decay 1 \
    --lambda-depth "$DEPTH" $(seeding "${p%@*}") "${extra[@]}"
}

# repetition 0 and the controls
for s in "${scenes[@]}"; do
  for p in "${points[@]}"; do
    trained "$s" "$p" crop 0
    trained "$s" "$p" full 0
    extra=()
    is_video "$p" && extra=(--save-renders)
    # shellcheck disable=SC2046
    run "$s" "$p" seed-only --variant crop --lr-mult 0 --refine-every 0 \
      --lambda-depth "$DEPTH" $(seeding "${p%@*}") "${extra[@]}"
    run "$s" "$p" static --static-reference
  done
done

# side-by-side videos (each PNG is ground truth | render)
for s in "${scenes[@]}"; do
  for p in $VIDEO_POINTS; do
    d=$O/$s/${p%@*}-f${p#*@}
    if [ -f "$d/crop-rep0/heldout/000000.png" ] && [ -f "$d/full-rep0/heldout/000000.png" ] \
       && [ -f "$d/seed-only/heldout/000000.png" ]; then
      ffmpeg -y -loglevel error -framerate 30 \
        -i "$d/seed-only/heldout/%06d.png" -i "$d/crop-rep0/heldout/%06d.png" \
        -i "$d/full-rep0/heldout/%06d.png" \
        -filter_complex "[0:v]split=2[a0][a1];[a0]crop=iw/2:ih:0:0[gt];[a1]crop=iw/2:ih:iw/2:0[p1];[1:v]crop=iw/2:ih:iw/2:0[p2];[2:v]crop=iw/2:ih:iw/2:0[p3];[gt][p1][p2][p3]hstack=inputs=4" \
        -c:v libvpx-vp9 -crf 24 -b:v 0 -row-mt 1 -pix_fmt yuv420p "$d/side_by_side.webm" \
        && echo "wrote $d/side_by_side.webm (ground truth | seeding only | masked | full)"
    else
      echo "!!! no renders for a video in $d" >&2
    fi
  done
done

# repetitions 1 and 2
for rep in 1 2; do
  for s in "${scenes[@]}"; do
    for p in "${points[@]}"; do
      trained "$s" "$p" crop $rep
      trained "$s" "$p" full $rep
    done
  done
done

el=$(( $(date +%s) - t_start ))
echo "=== resfps done: $n_done new runs in $((el / 60)) min ==="
dirs=()
for s in "${scenes[@]}"; do dirs+=("$O/$s"); done
python -m realtime_training.summarize "${dirs[@]}" | tee "$O/summary.md"
