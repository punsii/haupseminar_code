# Shared helpers for the live-training test scripts (sourced, not run).
# Training sizes: 480x270, 960x540, 1280x720 (downscaled at load from the 1920x1080 renders).

# training size -> scale at load
scale_of() { case $1 in 480x270) echo 0.25;; 960x540) echo 0.5;; 1280x720) echo 0.6666667;; esac; }
# seed radii are given for 960 px wide images and scaled with the width, so seeds keep
# their physical size at every training size
px_factor() { case $1 in 480x270) echo 0.5;; 960x540) echo 1;; 1280x720) echo 1.3333333;; esac; }
seed_px() {  # size, radius at 960 px
  awk -v f="$(px_factor "$1")" -v r="$2" 'BEGIN { printf "%.4g", r * f }'
}
# pre-trained static model for a scene at a training size
ckpt_of() {  # scene, size
  case $2 in
    960x540) echo "out/synthetic/$1/pretrain" ;;
    *) echo "out/synthetic/$1/pretrain-c200000-s$(scale_of "$2")" ;;
  esac
}

# check the renders exist and pre-train missing checkpoints (~10 min each)
ensure_inputs() {  # sizes..., uses $scenes
  local s res ck
  for s in "${scenes[@]}"; do
    if [ ! -d "out/synthetic/$s/render_dynamic" ]; then
      echo "missing out/synthetic/$s/render_dynamic - run ./render.sh $s first" >&2
      exit 1
    fi
    for res in "$@"; do
      ck=$(ckpt_of "$s" "$res")
      if [ ! -f "$ck/splats.pt" ]; then
        echo "=== pre-train $s at $res ==="
        python -m realtime_training.synthetic --scene "$s" --skip-render --steps 30000 \
          --scale "$(scale_of "$res")" --pretrain-dir "$(basename "$ck")"
      fi
    done
  done
}

t_start=$(date +%s)
n_done=0
# live <scene> <size> <out dir> [stream options...]: one run in a new process; skipped if
# <out dir>/run.json exists, so a script can be stopped and restarted. A failed run is
# reported and the script goes on. splats.pt is deleted afterwards.
live() {
  local s=$1 res=$2 dir=$3; shift 3
  if [ -f "$dir/run.json" ]; then
    return 0
  fi
  local el=$(( $(date +%s) - t_start ))
  echo "=== [$((el / 60)) min, $n_done runs] $s: ${dir#out/} ==="
  python -m realtime_training.stream --data "out/synthetic/$s/render_dynamic" \
    --init-from "$(ckpt_of "$s" "$res")/splats.pt" --scale "$(scale_of "$res")" \
    --out "$dir" "$@" || { echo "!!! run failed: $dir (continuing)" >&2; return 0; }
  rm -f "$dir/splats.pt"
  n_done=$((n_done + 1))
}
