# rt3dgs

Gaussian Splatting training experiments: keeping a pre-trained scene model up to date, in
real time, while something moves through the scene in front of three fixed RGB-D cameras.

[gsplat](https://github.com/nerfstudio-project/gsplat) rasterizes the Gaussians and provides
the densification building blocks. The training loops are this repo's. Data is synthetic,
from a stdlib ray caster with exact poses, depth and foreground masks. COLMAP is supported
for photographed scenes.

Two trainers over one model:

| | |
|---|---|
| `realtime_training.train` | Offline. One random view per step, standard recipe. Static pre-training, and a check of the quality a scene supports. |
| `realtime_training.stream` | Live. Starts from a pre-trained checkpoint; trains on each synchronized 3-camera RGB-D timestep within a 1/fps budget, then renders a held-out panning camera. The research question. |

## Requirements

CUDA. gsplat compiles its kernels on first use and has no CPU backend, so training runs on
a server with two A100 gpus (one per run). Without CUDA only COLMAP, data generation and
ffmpeg are supported.

```bash
nix develop        # CUDA shell: torch + gsplat + nvcc
nix develop .#cpu  # if CUDA is not available; no gsplat
```

Both shells sync dependencies and put `src/` on `PYTHONPATH`.

```bash
python src/poc/smoke.py   # gsplat check: expects "device: cuda", non-zero grad norm
```

## Layout

```
src/realtime_training/   trainers
  colmap.py              COLMAP text-model reader, holdout split
  dataset.py             on-demand image loading, bounded cache (offline trainer)
  live_data.py           dynamic synthetic sequence -> host buffers (live trainer)
  model.py               Gaussian parameters, optimizers, the gsplat render call
  strategies.py          densification: gsplat's strategies, and LiveMCMC for live runs
  metrics.py             PSNR, SSIM, photometric loss
  train.py               offline training
  stream.py              live training
  depth_seed.py          live training: depth seeding and clearing of the moving object
  summarize.py           tables over live runs: median [min-max] over repetitions
  collect.py             every run under results/ -> results/runs.csv
  synthetic.py           synthetic experiment: generate, render, pre-train
  synth_to_colmap.py     synthetic render -> COLMAP text layout, points from depth
src/data_generator/      synthetic multi-view generator with exact ground truth
  rgbd_synth.py          renderer, camera rig, CLI
  scenes.py              primitives, textures, the three scenes
src/poc/                 original from-scratch rasterizer, superseded; smoke test lives here
colmap.sh                COLMAP pipeline
render.sh                render all scenes (CPU)
pre_training.sh          static pre-training (GPU)
profile_step.sh          step cost per training size
tune.sh                  hyperparameter grid on the tuning camera
sweep.sh                 Gaussian-count and resolution sweeps
live_training.sh         final live runs + static references
render_comparison.sh     held-out comparison videos
test_scripts/            test rounds, the parameter sweep (sweep_seed.sh), the last tuning
                         grid (grid_seed.sh) and the reported resolution x fps runs (resfps.sh)
results/                 kept live-training results; results/README.md explains them
```

All gsplat calls are confined to `model.py` and `strategies.py`.

## Usage

The synthetic experiment, in order (each script takes scene names, default all three):

```bash
./render.sh              # CPU: 1920x1080 renders of all scenes, converted
./pre_training.sh        # GPU: static checkpoints, scored from cam3's poses
./profile_step.sh room   # step cost and memory per training size -> choose size and fps
./tune.sh room           # learning rates and depth weight, scored on cam4
./sweep.sh room          # Gaussian count and resolution
./live_training.sh       # final runs: 3 scenes x 2 variants x 3 reps + static references
python -m realtime_training.summarize out/*/live
```

Or by hand, per scene (`room`, `mannequin`, `street`):

```bash
# render (static spiral + dynamic sequence), convert, pre-train -> out/synthetic/room/
python -m realtime_training.synthetic --scene room --steps 30000

# live training from the checkpoint, both variants
python -m realtime_training.stream --data out/synthetic/room/render_dynamic \
  --init-from out/synthetic/room/pretrain/splats.pt --variant full --rep 0
python -m realtime_training.stream --data out/synthetic/room/render_dynamic \
  --init-from out/synthetic/room/pretrain/splats.pt --variant crop --rep 0
```

Live output defaults to `out/<scene>/live/<variant>-rep<N>/`: `live.csv` (one row per
processed timestep: upload/step/render times, steps, crop size, held-out PSNR/SSIM for the
whole image, foreground and background, foreground pixel count, Gaussian count, held-out
azimuth), `run.json` (settings, GPU, driver, CUDA/torch/gsplat versions, peak GPU memory,
summary), `splats.pt`. `--save-renders` adds held-out ground-truth/render comparisons.
`--static-reference` writes the same files for the checkpoint without updates, to
`out/<scene>/live/static-reference/`.

Photographed scenes: poses and point cloud from `../data/<scene>/images/*.jpg`, then the
offline trainer:

```bash
./colmap.sh ../data/<scene>              # USE_GPU=1 on an NVIDIA machine
python -m realtime_training.train --data ../data/<scene>/undistorted --steps 30000
```

`colmap.sh` writes `<scene>/undistorted/{images,sparse}`, with `sparse/` converted to
text. Check the registered-image count that `model_analyzer` prints against the input
count; a large shortfall means the reconstruction fragmented. Offline output defaults to
`out/<scene>/offline/`.

## Options

Offline trainer (`train`):

| Option | Default | |
|---|---|---|
| `--steps` | `30000` | |
| `--holdout` | `8` | every Nth view excluded from training and scored (synthetic: `0`) |
| `--eval-pan` | off | also score from a panning camera's poses in this dynamic render, against its object-free frames (synthetic: cam3) |
| `--scale` | `1.0` | image downscale; only compare runs at equal scale |
| `--strategy` | `default` | densification strategy; see below |
| `--cap-max` | `1000000` | Gaussian ceiling, `mcmc` only |
| `--lambda-dssim` | `0.2` | weight of the SSIM term; `0` leaves plain L1 |
| `--sh-degree` | `3` | spherical-harmonic degree for view-dependent colour |

Live trainer (`stream`):

| Option | Default | |
|---|---|---|
| `--variant` | `full` | `full`: whole images; `crop`: mask-box crops |
| `--lambda-depth` | `0.1` | weight of the depth L1 term (metres); `0` = colour only, depth not loaded unless seeding or carving. Placeholder until tuning |
| `--heldout` | `heldout` | panning camera to render and score: `heldout` (cam3, reported) or `tuning` (cam4) |
| `--static-reference` | off | no training: score the checkpoint as it is, same metrics |
| `--seed-points` | `0` | per timestep, place up to N Gaussians on foreground pixels the render does not explain yet, back-projected from the measured depth; reuses the lowest-opacity Gaussians (`depth_seed.py`) |
| `--lr-decay` | `1` | lr schedule within each timestep: full rate on the first step, exponential decay to this factor at the last expected step (from the budget, or `--steps-per-frame`) |
| `--seed-min-px` | `2` | smallest seed radius (Gaussian standard deviation), pixels of the training image |
| `--seed-max-px` | `20` | largest seed radius, pixels of the training image |
| `--seed-alpha` | `2` | seed radii follow p(r) ∝ r^-alpha between min and max: 0 uniform, 1 log-uniform, larger = more small seeds |
| `--carve` | off | per timestep, switch off Gaussians clearly in front of the measured depth near the current and recent foreground masks (trails, floaters) |
| `--steps-per-frame` | `0` | diagnostic, not real time: exactly N steps per timestep, no clock or budget |
| `--fps` | `24` | capture/output rate, budget = 1/fps; below the render's 30 fps each capture takes the nearest rendered frame |
| `--scale` | `0.5` | image downscale at load (960×540 of the 1920×1080 renders), held-out scoring included; must match pre-training |
| `--lambda-dssim` | `0` | SSIM weight in the live loss; off by default (it dominated the step time) |
| `--crop-window` | `3` | previous trained timesteps whose masks widen the crop |
| `--crop-pad` | `16` | pixels around the crop box |
| `--cap-max` | checkpoint's count | Gaussian ceiling; at the default there is no adding, only relocation |
| `--refine-every` | `10` | steps between relocation/adding |
| `--lr-mult`, `--means-lr-mult` | `1.0` | multipliers on the reference learning rates |
| `--min-steps` | `1` | steps per timestep even when over budget |
| `--rep` | `0` | repetition number (output path only; seed stays 0) |
| `--profile N` | off | no live run: time each phase of N steps and record peak memory (full/crop × `--profile-sizes` × L1 / L1+SSIM / L1+depth), write `profile.json`; see `profile_step.sh` |

## Densification strategies

| | |
|---|---|
| `default` | Original 3DGS adaptive density control: gradient-driven split/clone, opacity pruning, periodic opacity reset. Unbounded Gaussian count. |
| `mcmc` | 3DGS-MCMC: fixed Gaussian budget, relocating faded Gaussians instead of adding new ones. Used for synthetic pre-training, capped at 200k Gaussians (initial points: 100k): the default strategy grew those scenes to 0.8–1.0 M, and a live step's cost is mostly per Gaussian. |
| `LiveMCMC` | Live trainer only. The MCMC scheme on a fixed refine interval with no stop, with penalties, relocation, adding and position noise restricted to the Gaussians visible in the step. Noise skips Gaussians above opacity 0.15, where its gate is < 1e-6. |

## Live training

- **Clock.** Timestep t arrives t/fps after the start. Each iteration takes the newest
  timestep: upload (host → GPU), as many steps as fit, held-out render. All three count
  against 1/fps. Overruns skip the timesteps that arrived meanwhile; nothing is replayed.
- **Steps.** One step renders all 3 training views (colour and expected depth) in one
  gsplat call, averages the loss and makes one update. Loss: L1 on colour plus
  `--lambda-depth` × L1 on depth in metres, over pixels with a ground-truth surface. The loop stops when the elapsed time plus conservative estimates
  of one more step and the held-out render would exceed the budget. Every step is
  followed by a CUDA sync, so the timing is real GPU time.
- **Buffers.** All frames (colour, 16-bit depth, masks) are decoded into pinned host
  memory before the run, standing in for a camera driver's buffers; only the upload is
  timed. Downscaling at load: colour by area, depth and masks nearest-neighbour.
- **Crop variant.** Per view: bounding box of the masks of the current and the 3 previous
  trained timesteps, +16 px, clipped. One crop size for the 3 views (the largest),
  each centred on its own box. Loss over the whole crop.
- **Both variants.** Only Gaussians visible in a step are updated (gsplat
  `SelectiveAdam`) and densified (`LiveMCMC`). Optimizer state starts fresh, the scene
  extent comes from the checkpoint, all SH bands are on, learning rates are constant.
- **Speed settings.** No SSIM in the live loss, no adding, SH degree 1 (from
  pre-training; the generator's Lambert shading has no view-dependent colour). The
  training size and fps are chosen on the RTX 3070 from `profile_step.sh`.
- **Scoring.** Held-out renders are kept and scored after the run, at processed
  timesteps only: PSNR and SSIM on the whole image, inside the held-out camera's exact
  foreground mask and outside it (SSIM map averaged over the region). Summaries: mean over
  the final tenth of the sequence, and over all processed timesteps. Foreground means
  skip timesteps where the object is out of view.
- **Tuning camera.** Hyperparameters are chosen on cam4 (`--heldout tuning`, `tune.sh`),
  never on the reported cam3.

## Conventions

Shared by COLMAP, gsplat and `src/data_generator/rgbd_synth.py`.

- view matrices are world-to-camera
- camera looks along `+z`, `+y` down (OpenCV)
- quaternions ordered `(w, x, y, z)`
- pixel centres at `+0.5`
- black background
- scales stored logarithmically, opacities as logits

## Notes

- **Gaussian count must grow** past the initial point count in pre-training. A flat count
  means densification is not receiving gradients.
- Offline holdout PSNR below ~25 dB means something is wrong; published 3DGS reaches
  27–31 dB.
- `.envrc` selects the CUDA shell when an NVIDIA device is present, `.#cpu` otherwise. If
  the CPU shell is ever used on a CUDA machine, the trainers refuse to start rather than
  training slowly; `src/poc` does not.
- Out of memory: lower `--scale` first. It does not bound the Gaussian count — use
  `--strategy mcmc --cap-max` for that.
- `rgbd_synth.py` is stdlib-only ray casting, so its cost scales with
  resolution × view count. The panning cameras move, so each of their frames is a full
  ray-cast; they dominate a dynamic render.

## Synthetic data

The controlled counterpart to a photographed scene: poses, geometry and the moving
parts' pixels are all known exactly, so a poor result is a training problem rather than
a reconstruction problem.

| `--scene` | Background | Dynamic part |
|---|---|---|
| `room` | 8×8×3 m room, crate, cabinet, bench, beach ball | tumbling cube, three orbiting pulsing balls |
| `mannequin` | the room furnished: rug, table and chairs, bookshelf, sofa, lamp, plant | ~1.4 m figure walking a 0.7 m circle, swinging arms, turning head, waving twice |
| `street` | street corner at ~1:5: crossing roads with markings and crosswalks, sidewalks, building blocks, lamp posts, bench, bin, trees | four cars on fixed lanes, one pedestrian on the crosswalk |

One rig for all scenes: training cameras at azimuth 0/120/240°, 2.6 m from the centre,
1.6 m high, 70° horizontal field of view, looking at (0, 0, 1). Two panning cameras that
are never trained on, at constant speed over the sequence, 2.6 m from the centre:
- `cam3`, held-out (reported): 30° → 150°, 2.0 m high.
- `cam4`, tuning only: 270° → 150°, 1.2 m high.

Defaults (`synthetic.py`): 1920×1080, 30 fps, 240 frames (8 s). No shadows; backgrounds
perfectly static. In street, the moving objects leave both panning cameras' view for the
last ~47 frames.

`synthetic.py` runs three stages:

1. **Static background** from a spiral of `--orbit-views` (72) viewpoints
   (`rgbd_synth.py --mode static --rig orbit`). Height swings through two cycles — a flat
   ring has almost no vertical parallax and reconstructs badly.
2. **Dynamic sequence** (`--mode full --rig fixed`): per training camera
   `cam{i}/rgb/`, `depth/`, `mask/` per timestep and the object-free `static_rgb.png`;
   `cam3/` and `cam4/` the same for the panning cameras, plus `poses.json` and the
   object-free frame per pose, `static_rgb/`.
3. **Static pre-training** on all stage-1 views, through the offline trainer: `mcmc`
   with 200k Gaussians (`--cap-max`), SH degree 1, images at `--scale` 0.5 (960×540).
   Scored from cam3's 240 poses against `cam3/static_rgb/` (`metrics.json` next to the
   checkpoint); those poses never enter training or the initial point cloud.

Stage 1 is converted to the COLMAP text layout, so synthetic and photographed scenes share
one code path. Poses come from exact `c2w` inversion, initial points from back-projected
16-bit depth.

`--skip-render` reuses existing renders; `--skip-train` stops after conversion and needs
no CUDA. Output under `out/synthetic/<scene>/` (or `--root`): `render_static/`,
`render_dynamic/`, `static/` (converted scene), `pretrain/` (checkpoint, `metrics.json`;
`--pretrain-dir` for sweep checkpoints).

## Status

Final round (paper due 2027-01-08), on an RTX 3070 (8 GB); plan in
`~/agentboard/2026-12-23_final-round-plan.md` and `2026-12-25_implementation-reply.md`.
Implemented: depth supervision, cam4 tuning camera, object-free cam3 frames, scoring
from cam3's poses for pre-training, fg/bg held-out metrics, static reference, profile
per training size with peak memory, summary tables, and the scripts above. Not yet run
on the GPU. Training size, fps, learning rates and depth weight are still to be chosen
(profile, then `tune.sh`); the current defaults are placeholders. Earlier A100 numbers
had no depth supervision and are obsolete.
