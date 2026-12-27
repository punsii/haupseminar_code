#!/usr/bin/env bash
# Test run: why does the crop variant lose the background?
# room, 960x540, 24 fps, 1 repetition each. Changes one setting at a time against the
# crop baseline. Scored from cam4 (the tuning camera), so cam3 stays clean for the paper.
# Also writes the static references (no live updates) for cam3 at the candidate sizes, to
# read the candidates table against.
# Run on the desktop from the repo root:  bash test_scripts/diagnose.sh
# Result: out/room/diagnose/summary.md. Please copy back the whole out/room/diagnose and
# out/room/candidates folders (CSVs and a few hundred comparison PNGs).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore:TORCH_CUDA_ARCH_LIST}"

data=out/synthetic/room/render_dynamic
o=out/room/diagnose
live() {  # name, options...
  local name=$1; shift
  echo "=== $name ==="
  python -m realtime_training.stream --data "$data" \
    --init-from out/synthetic/room/pretrain/splats.pt --scale 0.5 --fps 24 \
    --heldout tuning --out "$o/$name" "$@"
}

# static references, cam3, at each candidate size
for r in "480x270:0.25:out/synthetic/room/pretrain-c200000-s0.25" \
         "960x540:0.5:out/synthetic/room/pretrain" \
         "1280x720:0.6666667:out/synthetic/room/pretrain-c200000-s0.6666667"; do
  IFS=: read -r size sc ck <<< "$r"
  echo "=== static reference cam3 $size ==="
  python -m realtime_training.stream --data "$data" --init-from "$ck/splats.pt" \
    --scale "$sc" --static-reference --out "$o/static-cam3-$size"
done

# cam4, 960x540, 24 fps
live static-cam4         --static-reference
live crop                --variant crop --save-renders
live crop-depth0         --variant crop --lambda-depth 0
live crop-norelocate     --variant crop --refine-every 0
live crop-lr0.3          --variant crop --lr-mult 0.3
live crop-lr0.1          --variant crop --lr-mult 0.1
live full                --variant full --save-renders
live full-depth0         --variant full --lambda-depth 0

python -m realtime_training.summarize "$o" | tee "$o/summary.md"
