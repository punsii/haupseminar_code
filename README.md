# rt3dgs

Gaussian Splatting training experiments: keeping a pre-trained scene model up to date, in
real time, while something moves through the scene in front of three fixed cameras.

[gsplat](https://github.com/nerfstudio-project/gsplat) rasterizes the Gaussians and provides
the densification building blocks. The training loops are this repo's. Data is synthetic,
from a stdlib ray caster with exact poses, depth and foreground masks. COLMAP is supported
for photographed scenes.

Two trainers over one model:

| | |
|---|---|
| `realtime_training.train` | Offline. One random view per step, standard recipe. Static pre-training, and a check of the quality a scene supports. |
| `realtime_training.stream` | Live. Starts from a pre-trained checkpoint; trains on each synchronized 3-camera timestep within a 1/fps budget, then renders a held-out panning camera. The research question. |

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
  synthetic.py           synthetic experiment: generate, render, pre-train
  synth_to_colmap.py     synthetic render -> COLMAP text layout, points from depth
src/data_generator/      synthetic multi-view generator with exact ground truth
  rgbd_synth.py          renderer, camera rig, CLI
  scenes.py              primitives, textures, the three scenes
src/poc/                 original from-scratch rasterizer, superseded; smoke test lives here
colmap.sh                COLMAP pipeline
```

All gsplat calls are confined to `model.py` and `strategies.py`.

## Usage

The synthetic experiment, per scene (`room`, `mannequin`, `street`):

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
processed timestep: upload/step/render times, steps, crop size, held-out PSNR/SSIM,
Gaussian count, held-out azimuth), `run.json` (settings, versions, summary), `splats.pt`.
`--save-renders` adds held-out ground-truth/render comparisons.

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
| `--holdout` | `8` | every Nth view excluded from training and scored |
| `--scale` | `1.0` | image downscale; only compare runs at equal scale |
| `--strategy` | `default` | densification strategy; see below |
| `--cap-max` | `1000000` | Gaussian ceiling, `mcmc` only |
| `--lambda-dssim` | `0.2` | weight of the SSIM term; `0` leaves plain L1 |
| `--sh-degree` | `3` | spherical-harmonic degree for view-dependent colour |

Live trainer (`stream`):

| Option | Default | |
|---|---|---|
| `--variant` | `full` | `full`: whole images; `crop`: mask-box crops |
| `--fps` | `24` | capture/output rate, budget = 1/fps; below the render's 30 fps each capture takes the nearest rendered frame |
| `--scale` | `0.5` | image downscale at load (480×270), held-out scoring included; must match pre-training |
| `--lambda-dssim` | `0` | SSIM weight in the live loss; plain L1 by default (SSIM cost 88 of 111 ms per full step) |
| `--crop-window` | `3` | previous trained timesteps whose masks widen the crop |
| `--crop-pad` | `16` | pixels around the crop box |
| `--cap-max` | checkpoint's count | Gaussian ceiling; at the default there is no adding, only relocation |
| `--refine-every` | `10` | steps between relocation/adding |
| `--lr-mult`, `--means-lr-mult` | `1.0` | multipliers on the reference learning rates |
| `--min-steps` | `1` | steps per timestep even when over budget |
| `--rep` | `0` | repetition number (output path only; seed stays 0) |
| `--profile N` | off | no live run: time each phase of N steps (full/crop × loaded/half resolution × SSIM 0.2/off), write `profile.json`; see `profile_step.sh` |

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
- **Steps.** One step renders all 3 training views in one gsplat call, averages the loss
  and makes one update. The loop stops when the elapsed time plus conservative estimates
  of one more step and the held-out render would exceed the budget. Every step is
  followed by a CUDA sync, so the timing is real GPU time.
- **Buffers.** All frames are decoded into pinned host memory before the run, standing
  in for a camera driver's buffers; only the upload is timed.
- **Crop variant.** Per view: bounding box of the masks of the current and the 3 previous
  trained timesteps, +16 px, clipped. One crop size for the 3 views (the largest),
  each centred on its own box. Loss over the whole crop.
- **Both variants.** Only Gaussians visible in a step are updated (gsplat
  `SelectiveAdam`) and densified (`LiveMCMC`). Optimizer state starts fresh, the scene
  extent comes from the checkpoint, all SH bands are on, learning rates are constant.
- **Speed settings.** 480×270, 24 fps, plain L1 loss, no adding, SH degree 1 (from
  pre-training; the generator's Lambert shading has no view-dependent colour). Chosen
  from `--profile` on an A100 to get several steps per timestep.
- **Scoring.** Held-out renders are kept and scored after the run, on the whole image.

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
  resolution × view count. The held-out camera moves, so each of its frames is a full
  ray-cast; it dominates a dynamic render.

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
1.6 m high, 70° horizontal field of view, looking at (0, 0, 1). Held-out camera `cam3`:
pans 30° → 150° at constant speed over the sequence, 2.6 m, 2.0 m high. Defaults:
960×540, 30 fps, 240 frames (8 s). No shadows; backgrounds perfectly static.

`synthetic.py` runs three stages:

1. **Static background** from a spiral of `--orbit-views` (72) viewpoints
   (`rgbd_synth.py --mode static --rig orbit`). Height swings through two cycles — a flat
   ring has almost no vertical parallax and reconstructs badly.
2. **Dynamic sequence** (`--mode full --rig fixed`): per training camera
   `cam{i}/rgb/`, `depth/`, `mask/` per timestep and the object-free `static_rgb.png`;
   `cam3/` the same for the held-out camera plus `poses.json`.
3. **Static pre-training** on stage 1, through the offline trainer: `mcmc` with 200k
   Gaussians, SH degree 1, images at `--scale` 0.5 (480×270).

Stage 1 is converted to the COLMAP text layout, so synthetic and photographed scenes share
one code path. Poses come from exact `c2w` inversion, initial points from back-projected
16-bit depth.

`--skip-render` reuses existing renders; `--skip-train` stops after conversion and needs
no CUDA. Output under `out/synthetic/<scene>/` (or `--root`): `render_static/`,
`render_dynamic/`, `static/` (converted scene), `pretrain/` (checkpoint).

## Status

gsplat 1.5.3 with torch 2.7.1 builds and trains on the GPU server (offline trainer,
photographed test scene). All three synthetic scenes have been rendered, pre-trained
(default strategy, 0.8–1.0 M Gaussians, holdout 35–37 dB) and run through both live
variants on an RTX 3070. A step took 67–80 ms (full) and 32–40 ms (crop), over the 33 ms
budget, hence the switch to 500k-Gaussian MCMC pre-training. On an A100 that still gave
one step per timestep (full 111 ms, crop 15 ms); `--profile` showed SSIM taking 88 ms of
the full step and a ~12 ms per-Gaussian floor. Current settings (200k Gaussians, SH 1,
480×270, 24 fps, plain L1, no live adding) are for the preliminary results; not yet run.
Held-out PSNR still lacks a no-update baseline.
