"""Live trainer: keep a pre-trained model up to date with a scene that moves, in real time.

Three fixed RGB-D training cameras deliver one synchronized timestep every 1/fps seconds.
The loop starts from a static pre-trained checkpoint (train.py on the scene's object-free
spiral) and, for each timestep:

  1. copies the timestep's 3 images, depth maps and masks host -> GPU
  2. takes as many optimization steps on that timestep as fit into the budget; each step
     renders all 3 training views (colour and depth) in one gsplat call, averages the
     loss, and makes one update
  3. renders the held-out camera (cam3, never trained on) at its pose for the timestep

Steps 1-3 together must fit into 1/fps seconds (41.7 ms at the default 24 fps). The
number of steps that fit is the main result. Timesteps are simulated on the wall clock:
timestep t arrives t/fps seconds after the start. If an iteration overruns, the timesteps
that arrived meanwhile are skipped for good and the loop continues with the newest one.
There is no replay of earlier timesteps: they show the moving parts where they no longer
are.

The loss is L1 on colour plus --lambda-depth times L1 on depth (metres, pixels with a
surface only); --lambda-dssim adds an SSIM term, off by default for speed.

Two variants, differing only in the crop (--variant):

  full  whole images, every pixel in the loss
  crop  each training view is cropped to the bounding box of the foreground masks of the
        current and the --crop-window previous trained timesteps, plus --crop-pad pixels.
        Only that crop is rendered and contributes to the loss. Including the previous
        timesteps clears the area the object has just left, so no trail of stale copies
        is left outside the crop.

In both, only Gaussians visible in a step's render are updated (SelectiveAdam) and touched
by densification (strategies.LiveMCMC), so the crop really is the only difference.

The held-out renders are kept and scored after the run, so scoring is not part of the
timed loop: PSNR and SSIM on the whole image, inside the held-out camera's exact
foreground mask (fg) and outside it (bg). Only processed timesteps are scored.

--heldout tuning renders and scores cam4 instead, a second panning camera used only to
choose hyperparameters, so the reported camera never influences them.

--seed-points N and --carve use the measured depth to add the moving object directly
and to clear its trails (see depth_seed.py). Both are off by default.

--steps-per-frame N is a diagnostic, not a live run: every timestep gets exactly N steps,
with no clock and no budget. It shows what the training can reach when time is no limit.

--static-reference scores the pre-trained model without any updates, from the same poses
and against the same dynamic ground truth: the reference the live numbers are read
against.

    python -m realtime_training.stream \\
        --data out/synthetic/room/render_dynamic \\
        --init-from out/synthetic/room/pretrain/splats.pt --variant crop --rep 0

Writes <out>/live.csv (one row per processed timestep), <out>/run.json (settings and
summary) and <out>/splats.pt; with --save-renders also the held-out comparisons.
"""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import time
from collections import deque

import torch
import torch.nn.functional as F

from .common import require_cuda, save_comparison
from . import depth_seed
from .live_data import LiveSequence, depth_to_metres, read_meta
from .metrics import depth_l1, photometric_loss, region_scores
from .model import LRS, Splats, visible_mask
from .strategies import LiveMCMC

SCORES = ("psnr", "ssim", "psnr_fg", "ssim_fg", "psnr_bg", "ssim_bg")
CSV_COLUMNS = ["timestep", "upload_ms", "n_steps", "step_ms", "optim_ms", "render_ms",
               "total_ms", "crop_px", "heldout_psnr_db", "heldout_ssim",
               "heldout_psnr_fg_db", "heldout_ssim_fg", "heldout_psnr_bg_db",
               "heldout_ssim_bg", "heldout_fg_px", "n_gaussians", "heldout_azimuth_deg",
               "carved", "seeded", "seed_ms", "expected_steps"]
# CSV column of each score
SCORE_COLUMN = {"psnr": "heldout_psnr_db", "ssim": "heldout_ssim",
                "psnr_fg": "heldout_psnr_fg_db", "ssim_fg": "heldout_ssim_fg",
                "psnr_bg": "heldout_psnr_bg_db", "ssim_bg": "heldout_ssim_bg"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True,
                   help="rgbd_synth.py --mode full --rig fixed output (render_dynamic)")
    p.add_argument("--init-from", required=True, help="pre-trained splats.pt")
    p.add_argument("--variant", choices=("full", "crop"), default="full")
    p.add_argument("--rep", type=int, default=0, help="repetition number, for the output path")
    p.add_argument("--out", default=None,
                   help="output dir; defaults to out/<scene>/live/<variant>-rep<rep> "
                        "(+ -<camera> for --heldout other than cam3)")
    p.add_argument("--heldout", default="heldout",
                   help="panning camera to render and score: heldout (cam3, reported), "
                        "tuning (cam4, hyperparameter choice only) or a camera name")
    p.add_argument("--fps", type=float, default=24,
                   help="capture and output rate; 0 = the render's own (30). Below the "
                        "render's rate each capture takes the nearest rendered frame")
    p.add_argument("--crop-window", type=int, default=3,
                   help="previous trained timesteps whose masks widen the crop")
    p.add_argument("--crop-pad", type=int, default=16, help="pixels added around the box")
    p.add_argument("--cap-max", type=int, default=0,
                   help="Gaussian ceiling; 0 = the checkpoint's count (relocation only, "
                        "no adding: adding reallocates every parameter)")
    p.add_argument("--refine-every", type=int, default=10,
                   help="relocate/add Gaussians every N steps, from the first step on")
    p.add_argument("--lr-mult", type=float, default=1.0,
                   help="multiplier on every reference learning rate")
    p.add_argument("--means-lr-mult", type=float, default=1.0,
                   help="extra multiplier on the position learning rate (also scales the "
                        "MCMC position noise)")
    p.add_argument("--lr-decay", type=float, default=1.0,
                   help="learning-rate schedule within each timestep: the first step uses "
                        "the full rate (--lr-mult), later steps decay exponentially to this "
                        "factor of it at the last expected step (1 = constant)")
    p.add_argument("--noise-lr", type=float, default=5e5, help="MCMC position noise factor")
    p.add_argument("--lambda-depth", type=float, default=0.1,
                   help="weight of the depth L1 term (metres) in the live loss; 0 = colour "
                        "only (depth is then not loaded)")
    p.add_argument("--seed-points", type=int, default=0, metavar="N",
                   help="per timestep, place up to N Gaussians on foreground pixels the "
                        "render does not explain yet, from the measured depth (0 = off)")
    p.add_argument("--seed-min-px", type=float, default=2.0,
                   help="smallest seed radius, in pixels of the training image")
    p.add_argument("--seed-max-px", type=float, default=20.0,
                   help="largest seed radius, in pixels of the training image")
    p.add_argument("--seed-alpha", type=float, default=2.0,
                   help="seed radii follow p(r) ~ r^-alpha between min and max: 0 uniform, "
                        "1 log-uniform, larger = more small seeds")
    p.add_argument("--carve", action="store_true",
                   help="per timestep, switch off Gaussians in front of the measured "
                        "depth near the foreground (trails, floaters)")
    p.add_argument("--lambda-dssim", type=float, default=0.0,
                   help="SSIM weight in the live loss; 0 = plain L1 (SSIM dominated the "
                        "step time in the earlier profile)")
    p.add_argument("--scale", type=float, default=0.5,
                   help="image downscale at load, held-out scoring included; must match "
                        "the pre-training run (synthetic.py --scale)")
    p.add_argument("--steps-per-frame", type=int, default=0, metavar="N",
                   help="diagnostic, not real time: exactly N steps on every timestep, "
                        "no clock, no budget, nothing skipped (0 = live run)")
    p.add_argument("--min-steps", type=int, default=1,
                   help="steps per timestep even when over budget (overruns get logged)")
    p.add_argument("--margin", type=float, default=1.15,
                   help="safety factor on the step/render time estimates")
    p.add_argument("--warmup", type=int, default=5,
                   help="untimed passes before the run, without data, to compile kernels "
                        "and seed the time estimates")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all timesteps")
    p.add_argument("--save-renders", action="store_true",
                   help="write held-out ground truth | render, one PNG per timestep, after the run")
    p.add_argument("--static-reference", action="store_true",
                   help="no training: score the checkpoint as it is at every capture "
                        "timestep, with the same metrics as a live run")
    p.add_argument("--workers", type=int, default=16, help="PNG decoding threads")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", type=int, default=0, metavar="N",
                   help="instead of a live run: time each phase of N training steps for "
                        "full and crop images at each --profile-sizes, with plain L1, "
                        "with SSIM (0.2) and with the depth term; print a table, write "
                        "profile.json, exit")
    p.add_argument("--profile-sizes", default="480x270,960x540,1280x720,1920x1080",
                   help="training image sizes for --profile, WxH, comma-separated; the "
                        "data is loaded at full render size and downscaled")
    args = p.parse_args(argv)
    return args


class Estimate:
    """Conservative duration estimate: max of the last few samples times a margin.
    Steps are timed with a CUDA sync, so the samples are real GPU time."""

    def __init__(self, margin, keep=8, initial=0.0):
        self.samples = deque(maxlen=keep)
        self.margin = margin
        self.initial = initial

    def add(self, dt):
        self.samples.append(dt)

    def value(self):
        return (max(self.samples) if self.samples else self.initial) * self.margin


def clock():
    return time.perf_counter()


def sync():
    torch.cuda.synchronize()


def environment():
    """GPU, driver and library versions for run.json (reproducibility)."""
    import gsplat
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.split("\n")[0].strip()
    except (OSError, subprocess.SubprocessError):
        driver = ""
    root = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", root, "status", "--porcelain", "--",
                                     "../../src"], capture_output=True, text=True,
                                    timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "", False
    return {"git_commit": commit or "unknown", "git_dirty": dirty,
            "gpu": torch.cuda.get_device_name(), "driver": driver or "unknown",
            "cuda": torch.version.cuda, "torch": torch.__version__,
            "gsplat": getattr(gsplat, "__version__", "unknown")}


def peak_memory():
    """Peak GPU memory since the last reset, in MiB: allocated by tensors, and reserved by
    PyTorch's caching allocator (what nvidia-smi shows, minus the CUDA context)."""
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


# ----------------------------------------------------------------------------- crop
def mask_boxes(mask):
    """Foreground boxes of a [C, H, W] uint8 mask on the GPU -> per view
    (x0, y0, x1, y1) with exclusive ends, or None where the mask is empty."""
    H, W = mask.shape[1:]
    m = mask > 0
    rows, cols = m.any(2), m.any(1)
    ar_h = torch.arange(H, device=mask.device)
    ar_w = torch.arange(W, device=mask.device)
    y0 = torch.where(rows, ar_h, H).amin(1)
    y1 = torch.where(rows, ar_h, -1).amax(1) + 1
    x0 = torch.where(cols, ar_w, W).amin(1)
    x1 = torch.where(cols, ar_w, -1).amax(1) + 1
    out = torch.stack([x0, y0, x1, y1, rows.any(1).long()], 1).tolist()  # one sync
    return [tuple(b[:4]) if b[4] else None for b in out]


def plan_crop(current, window, pad, W, H):
    """Union of the current and previous boxes per view, padded and clipped, then one
    common crop size for all views (the 3 views share one gsplat call), each crop centred
    on its own box and shifted to stay inside the image.

    Returns (views, offsets [(x0, y0)], w, h); views is empty if no view has a box."""
    boxes = []
    for c in range(len(current)):
        bs = [b[c] for b in [current, *window] if b[c] is not None]
        if not bs:
            boxes.append(None)
            continue
        x0 = max(0, min(b[0] for b in bs) - pad)
        y0 = max(0, min(b[1] for b in bs) - pad)
        x1 = min(W, max(b[2] for b in bs) + pad)
        y1 = min(H, max(b[3] for b in bs) + pad)
        boxes.append((x0, y0, x1, y1))
    views = [c for c, b in enumerate(boxes) if b is not None]
    if not views:
        return [], [], 0, 0
    w = max(boxes[c][2] - boxes[c][0] for c in views)
    h = max(boxes[c][3] - boxes[c][1] for c in views)
    offsets = []
    for c in views:
        x0, y0, x1, y1 = boxes[c]
        ox = min(max((x0 + x1) // 2 - w // 2, 0), W - w)
        oy = min(max((y0 + y1) // 2 - h // 2, 0), H - h)
        offsets.append((ox, oy))
    return views, offsets, w, h


def crop_views(views, offsets, w, h, vm_all, K_all, *images):
    """Cut each view's crop out of per-view images [C, H, W(, 3)] and shift the
    intrinsics to match. Returns (viewmats, Ks, *cropped images)."""
    vms = vm_all[views]
    Ks = K_all[views].clone()
    off = torch.tensor(offsets, dtype=Ks.dtype, device=Ks.device)
    Ks[:, 0, 2] -= off[:, 0]
    Ks[:, 1, 2] -= off[:, 1]
    cropped = [torch.stack([img[c, oy:oy + h, ox:ox + w]
                            for c, (ox, oy) in zip(views, offsets)]) for img in images]
    return (vms, Ks, *cropped)


# ----------------------------------------------------------------------------- loss
def live_loss(splats, live, vms, Ks, w, h, gts, gdepth, lambda_dssim, lambda_depth,
              want_depth=False):
    """Render the training views and compute the live loss. Returns (loss, vis, aux);
    aux is (depth, alpha) of the render, detached, if want_depth, else None."""
    aux = None
    if lambda_depth > 0 or want_depth:
        pred, pdepth, alpha, info = splats.render_batch(vms, Ks, w, h, depth=True)
        if want_depth:
            aux = (pdepth.detach(), alpha.detach())
    else:
        pred, _, info = splats.render_batch(vms, Ks, w, h)
    vis = visible_mask(info, splats.n)
    loss, _, _ = photometric_loss(pred, gts, lambda_dssim)
    if lambda_depth > 0:
        loss = loss + lambda_depth * depth_l1(pdepth, gdepth)
    return loss + live.regularizer(splats, vis), vis, aux


# ----------------------------------------------------------------------------- profile
PHASES = ("render", "loss", "backward", "optimizer", "noise", "refine")
PROFILE_SSIM = 0.2  # the SSIM setting --profile compares against plain L1
PROFILE_DEPTH = 0.1  # depth weight for --profile when --lambda-depth is 0


def parse_sizes(text):
    sizes = []
    for item in text.split(","):
        w, h = item.lower().split("x")
        sizes.append((int(w), int(h)))
    return sizes


def profile(args, seq, dev, lr_mult):
    """Where a live step's time and memory go. Not a live run: no clock, no budget, no
    scoring.

    The data is loaded at full render size around one mid-sequence timestep. For each
    training size, variant and loss, a fresh model from the checkpoint takes 3 untimed
    steps and then args.profile timed ones, with a CUDA sync after every phase. `refine`
    is MCMC relocation + adding, timed only on refine steps (every --refine-every);
    `noise` is the position noise every step gets. Ground truth is downscaled on the GPU
    (colour by area, depth nearest). `heldout` is one held-out render at that size; `mem`
    the peak GPU memory of the configuration (model, optimizer, one step), without the
    held-out renders a live run keeps until scoring.
    """
    T, W, H = seq.T, seq.width, seq.height
    t = T - 1  # the window was loaded so that the profiled timestep is its last
    gt_full = seq.train_rgb[t].to(dev).float() / 255.0
    depth_full = depth_to_metres(seq.train_depth[t].to(dev), seq.depth_scale)
    boxes = [mask_boxes(seq.train_mask[i].to(dev)) for i in range(t, -1, -1)]
    views, offsets, cw, ch = plan_crop(boxes[0], boxes[1:], args.crop_pad, W, H)
    if not views:
        raise SystemExit("the profiled timestep has no foreground in any view; nothing to crop")
    lam_depth = args.lambda_depth or PROFILE_DEPTH
    losses = (("L1", 0.0, 0.0), ("L1+SSIM", PROFILE_SSIM, 0.0), ("L1+depth", 0.0, lam_depth))

    def setup(variant, size):
        gts, dps, vms, Ks = gt_full, depth_full, seq.viewmats, seq.Ks.clone()
        w, h = W, H
        if variant == "crop":
            vms, Ks, gts, dps = crop_views(views, offsets, cw, ch, seq.viewmats, seq.Ks,
                                           gt_full, depth_full)
            w, h = cw, ch
        sx, sy = size[0] / W, size[1] / H
        if (sx, sy) != (1.0, 1.0):
            w, h = max(1, round(w * sx)), max(1, round(h * sy))
            gts = F.interpolate(gts.permute(0, 3, 1, 2), size=(h, w), mode="area")
            gts = gts.permute(0, 2, 3, 1).contiguous()
            dps = F.interpolate(dps[:, None], size=(h, w), mode="nearest")[:, 0]
            Ks[:, 0] *= sx
            Ks[:, 1] *= sy
        return gts, dps, vms, Ks, w, h

    results = []
    print(f"profile: crop {cw}x{ch} on {len(views)} views at {W}x{H}, "
          f"{args.profile} timed steps per configuration", flush=True)
    for size in parse_sizes(args.profile_sizes):
        held_K = seq.heldout_K.clone()
        held_K[0] *= size[0] / W
        held_K[1] *= size[1] / H
        for variant in ("full", "crop"):
            for loss_name, lam_ssim, lam_d in losses:
                gts, dps, vms, Ks, w, h = setup(variant, size)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                splats = Splats.from_checkpoint(args.init_from, dev, lr_mult=lr_mult,
                                                selective=True)
                cap = args.cap_max or splats.n
                live = LiveMCMC(cap, refine_every=args.refine_every,
                                noise_lr=args.noise_lr, device=dev)
                times = {k: [] for k in PHASES}
                totals, held = [], []
                for step in range(3 + args.profile):
                    timed = step >= 3
                    sync()
                    t0 = clock()
                    if lam_d > 0:
                        pred, pdepth, _, info = splats.render_batch(vms, Ks, w, h, depth=True)
                    else:
                        pred, _, info = splats.render_batch(vms, Ks, w, h)
                    sync(); t1 = clock()
                    vis = visible_mask(info, splats.n)
                    loss, _, _ = photometric_loss(pred, gts, lam_ssim)
                    if lam_d > 0:
                        loss = loss + lam_d * depth_l1(pdepth, dps)
                    loss = loss + live.regularizer(splats, vis)
                    sync(); t2 = clock()
                    loss.backward()
                    sync(); t3 = clock()
                    splats.step(vis)
                    splats.zero_grad()
                    sync(); t4 = clock()
                    refine = live.is_refine_step(step)
                    with torch.no_grad():
                        if refine:
                            live._relocate(splats, vis)
                            live._add(splats, vis)
                        sync(); t5 = clock()
                        live._noise(splats, vis, splats.means_lr() * live.noise_lr)
                        sync(); t6 = clock()
                        splats.render(seq.heldout_viewmats[t], held_K, size[0], size[1])
                        sync(); t7 = clock()
                    if not timed:
                        continue
                    for k, dt in zip(("render", "loss", "backward", "optimizer"),
                                     (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                        times[k].append(dt)
                    times["noise"].append(t6 - t5)
                    held.append(t7 - t6)
                    if refine:
                        times["refine"].append(t5 - t4)
                    else:
                        totals.append(t6 - t0)
                med = {k: (statistics.median(v) * 1e3 if v else float("nan"))
                       for k, v in times.items()}
                res = {"variant": variant, "train_size": f"{size[0]}x{size[1]}",
                       "loss": loss_name, "lambda_dssim": lam_ssim, "lambda_depth": lam_d,
                       "size": f"{w}x{h}", "views": len(vms), "n_gaussians": splats.n,
                       "step_ms": statistics.median(totals) * 1e3 if totals else float("nan"),
                       **{f"{k}_ms": v for k, v in med.items()},
                       "heldout_ms": statistics.median(held) * 1e3,
                       **peak_memory()}
                results.append(res)
                print(f"  {res['train_size']:>9} {variant:4} {loss_name:8} "
                      f"step {res['step_ms']:6.2f} ms", flush=True)
                del splats, live

    head = (f"{'size':>9} {'variant':7} {'loss':8} {'pixels':>9} {'step':>7} "
            + " ".join(f"{k:>9}" for k in PHASES) + f" {'heldout':>8} {'mem MiB':>8}")
    print(head)
    for r in results:
        print(f"{r['train_size']:>9} {r['variant']:7} {r['loss']:8} {r['size']:>9} "
              f"{r['step_ms']:7.2f} " + " ".join(f"{r[k + '_ms']:9.2f}" for k in PHASES)
              + f" {r['heldout_ms']:8.2f} {r['peak_reserved_mib']:8.0f}")
    print("ms, medians. step = one non-refine step; refine adds on every "
          f"{args.refine_every}th step. mem = peak reserved GPU memory.")
    path = os.path.join(args.out, "profile.json")
    with open(path, "w") as fh:
        json.dump({"checkpoint": args.init_from, "data": args.data,
                   "render_size": f"{W}x{H}", **environment(), "results": results},
                  fh, indent=2)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- scoring
def score_rows(rows, renders, seq, dev):
    """Held-out scores per processed timestep, outside the timed loop."""
    for r in rows:
        t = r["timestep"]
        pred = renders[t].float() / 255.0
        gt = seq.heldout_rgb[t].to(dev).float() / 255.0
        mask = seq.heldout_mask[t].to(dev) > 0
        for k, v in region_scores(pred, gt, mask).items():
            r[SCORE_COLUMN[k]] = v
        r["heldout_fg_px"] = int(mask.sum().item())


def nanmean(vals):
    vals = [v for v in vals if not math.isnan(v)]
    return statistics.fmean(vals) if vals else float("nan")


def summarize(rows, T, budget):
    """T = number of capture timesteps."""
    def med(key, only_trained=False):
        vals = [r[key] for r in rows if r["n_steps"] > 0 or not only_trained]
        return statistics.median(vals) if vals else float("nan")

    totals = sorted(r["total_ms"] for r in rows)
    p99 = totals[min(len(totals) - 1, math.ceil(0.99 * len(totals)) - 1)] if totals else float("nan")
    tail_from = T - max(1, math.ceil(T / 10))
    tail = [r for r in rows if r["capture"] >= tail_from]
    trained = sum(1 for r in rows if r["n_steps"] > 0)
    out = {
        "median_steps": med("n_steps"),
        "median_step_ms": med("step_ms", only_trained=True),
        "median_render_ms": med("render_ms"),
        "median_upload_ms": med("upload_ms"),
        "p99_total_ms": p99,
        "overruns": sum(1 for r in rows if r["total_ms"] > budget * 1e3),
        "share_processed": len(rows) / T,
        "share_trained": trained / T,
    }
    # Quality: mean over the final tenth of the sequence, and over all processed
    # timesteps. Foreground means skip timesteps where the object is out of view (NaN).
    for k in SCORES:
        col = SCORE_COLUMN[k]
        out[f"final_decile_{k}"] = nanmean([r[col] for r in tail])
        out[f"mean_{k}"] = nanmean([r[col] for r in rows])
    out["final_decile_fg_timesteps"] = sum(1 for r in tail if r["heldout_fg_px"] > 0)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def print_summary(summary):
    print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                     for k, v in summary.items()))


# ----------------------------------------------------------------------------- run
def main(argv=None):
    args = parse_args(argv)
    dev = require_cuda()
    torch.manual_seed(args.seed)

    print(f"loading {args.data} into host memory ...", flush=True)
    t_load = clock()
    if args.profile:
        # Full render size, only the profiled timestep and the crop window before it.
        T_all = read_meta(args.data)["num_frames"]
        n = args.crop_window + 1
        seq = LiveSequence(args.data, dev, 1.0, n, args.workers, args.heldout, depth=True,
                           first=max(0, T_all // 2 - n + 1))
    else:
        seq = LiveSequence(args.data, dev, args.scale, args.max_frames, args.workers,
                           args.heldout,
                           depth=args.lambda_depth > 0 or args.seed_points > 0 or args.carve)
    fps = args.fps or seq.fps
    budget = 1.0 / fps
    T, W, H = seq.T, seq.width, seq.height
    # Capture index k arrives at k/fps. At the render's own rate it is frame k; at a lower
    # --fps the cameras capture less often, so k maps to the render frame at that time.
    ratio = seq.fps / fps
    n_capture = int((T - 1) / ratio + 1e-9) + 1
    if args.out is None:
        run = ("profile" if args.profile else
               "static-reference" if args.static_reference else
               f"{args.variant}-rep{args.rep}")
        if seq.heldout_role != "heldout":
            run += f"-{seq.heldout_name}"
        args.out = os.path.join("out", seq.scene, "live", run)
    os.makedirs(args.out, exist_ok=True)

    lr_mult = {k: args.lr_mult for k in LRS}
    lr_mult["means"] *= args.means_lr_mult
    splats = Splats.from_checkpoint(args.init_from, dev, lr_mult=lr_mult, selective=True)
    n_init = splats.n
    cap_max = args.cap_max or n_init
    live = LiveMCMC(cap_max, refine_every=args.refine_every, noise_lr=args.noise_lr,
                    device=dev)
    print(f"{T} timesteps x {seq.n_cams} cameras at {W}x{H}, {fps:g} fps "
          f"(budget {budget * 1e3:.1f} ms) | held-out {seq.heldout_name} "
          f"({seq.heldout_role}) | host buffers {seq.nbytes() / 2**30:.2f} GB, "
          f"loaded in {clock() - t_load:.0f}s | {n_init} Gaussians from {args.init_from} "
          f"(extent {splats.extent:.3f}, cap {cap_max}) | variant {args.variant}", flush=True)

    vm_all, K_all = seq.viewmats, seq.Ks
    held_K = seq.heldout_K
    lam_depth = args.lambda_depth

    if args.profile:
        del splats, live
        profile(args, seq, dev, lr_mult)
        return

    def render_heldout(t):
        with torch.no_grad():
            out, _, _ = splats.render(seq.heldout_viewmats[t], held_K, W, H)
            return (out.clamp(0, 1) * 255).round().to(torch.uint8)

    if args.static_reference:
        static_reference(args, seq, dev, splats, render_heldout, n_capture, ratio, fps,
                         budget)
        return

    base_lr = {k: o.param_groups[0]["lr"] for k, o in splats.opts.items()}

    def train_step(step, gts, gdepth, vms, Ks, w, h, want_depth=False):
        loss, vis, aux = live_loss(splats, live, vms, Ks, w, h, gts, gdepth,
                                   args.lambda_dssim, lam_depth, want_depth)
        loss.backward()
        splats.step(vis)
        splats.zero_grad()
        live.post_backward(splats, step, vis, splats.means_lr())
        return aux

    # --- warm-up: compile kernels and seed the estimates. No data is used and nothing is
    # updated: the loss compares the render with itself and the gradients are discarded.
    torch.cuda.reset_peak_memory_stats()
    est_step = Estimate(args.margin)
    est_render = Estimate(args.margin)
    for _ in range(max(1, args.warmup)):
        s0 = clock()
        if lam_depth > 0:
            pred, pdepth, _, _ = splats.render_batch(vm_all, K_all, W, H, depth=True)
            loss = depth_l1(pdepth, pdepth.detach())
        else:
            pred, _, _ = splats.render_batch(vm_all, K_all, W, H)
            loss = 0.0
        loss = loss + photometric_loss(pred, pred.detach(), args.lambda_dssim)[0]
        (loss * 0).backward()
        splats.zero_grad()
        sync()
        est_step.add(clock() - s0)
        s0 = clock()
        render_heldout(0)
        sync()
        est_render.add(clock() - s0)
    # The warm-up has no optimizer step or densification, so it underestimates a real
    # step. Use it only as a padded starting value until the first real step is timed.
    # The first warm-up iteration also loads the CUDA kernels, so it is left out.
    warm = max(list(est_step.samples)[1:] or est_step.samples)
    render_warm = list(est_render.samples)[1:] or list(est_render.samples)
    est_render = Estimate(args.margin)
    for dt in render_warm:
        est_render.add(dt)
    est_step = Estimate(args.margin, initial=1.5 * warm)
    est_refine = Estimate(args.margin, initial=3.0 * warm)
    print(f"warm-up: step ~{est_step.value() * 1e3:.1f} ms, held-out render "
          f"~{est_render.value() * 1e3:.1f} ms (with margin)", flush=True)

    renders = {}
    rows = []
    window = deque(maxlen=max(0, args.crop_window))  # boxes of previous trained timesteps
    step = 0
    last = -1
    start = clock()
    fixed = args.steps_per_frame
    while True:
        k = last + 1 if fixed else int((clock() - start) * fps)
        if k >= n_capture:
            break
        if k <= last:  # this timestep is done; wait for the next one to arrive
            wait = start + (last + 1) / fps - clock()
            if wait > 0:
                time.sleep(wait)
            continue
        t = min(T - 1, round(k * ratio))  # render frame of this capture

        # --- 1. upload: the newest timestep's images, depth and masks host -> GPU
        it0 = clock()
        rgb = seq.train_rgb[t].to(dev, non_blocking=True)
        mask = seq.train_mask[t].to(dev, non_blocking=True)
        raw_depth = (seq.train_depth[t].to(dev, non_blocking=True)
                     if seq.train_depth is not None else None)
        sync()
        upload = clock() - it0

        # --- 2. train on it for as long as the budget allows
        o0 = clock()
        gt = rgb.float() / 255.0  # [C, H, W, 3]
        gdepth = (depth_to_metres(raw_depth, seq.depth_scale)
                  if raw_depth is not None else gt[..., 0])  # [C, H, W]
        boxes = None
        views, w, h = list(range(seq.n_cams)), W, H
        gts, gds, gms, vms, Ks = gt, gdepth, mask, vm_all, K_all
        if args.variant == "crop" or args.carve:
            boxes = mask_boxes(mask)
        carved = seeded = 0
        seed_s = 0.0
        if args.carve:
            s0 = clock()
            rects = depth_seed.region_rects(boxes, list(window), args.crop_pad, W, H)
            carved = depth_seed.carve(splats, gdepth, vm_all, K_all, rects, live.min_opacity)
            seed_s += clock() - s0
        if args.variant == "crop":
            views, offsets, w, h = plan_crop(boxes, list(window), args.crop_pad, W, H)
            if views:
                vms, Ks, gts, gds, gms = crop_views(views, offsets, w, h, vm_all, K_all,
                                                    gt, gdepth, mask)

        step_times = []
        # Steps this timestep is expected to get, for the within-timestep lr schedule: the
        # fixed count, or what the budget left after upload and held-out render buys at
        # the current step estimate (the loop's own stopping rule).
        if fixed:
            n_exp = fixed
        else:
            n_exp = max(1, int((budget - (clock() - it0) - est_render.value())
                               / est_step.value()))
        if views:
            while True:
                refine = live.is_refine_step(step)
                est = (est_refine if refine else est_step).value()
                if fixed:
                    if len(step_times) >= fixed:
                        break
                elif (len(step_times) >= args.min_steps
                        and clock() - it0 + est + est_render.value() > budget):
                    break
                first_seed = args.seed_points > 0 and not step_times
                if args.lr_decay != 1.0:
                    i = min(len(step_times), n_exp - 1)
                    f = args.lr_decay ** (i / (n_exp - 1)) if n_exp > 1 else 1.0
                    for name, o in splats.opts.items():
                        o.param_groups[0]["lr"] = base_lr[name] * f
                s0 = clock()
                aux = train_step(step, gts, gds, vms, Ks, w, h, want_depth=first_seed)
                sync()
                dt = clock() - s0
                (est_refine if refine else est_step).add(dt)
                step_times.append(dt)
                step += 1
                if first_seed:  # after the first step, from that step's render
                    s0 = clock()
                    seeded = len(depth_seed.seed(splats, args.seed_points, gts, gds, gms,
                                                 aux[0], aux[1], vms, Ks,
                                                 min_px=args.seed_min_px,
                                                 max_px=args.seed_max_px,
                                                 alpha=args.seed_alpha))
                    sync()
                    seed_s += clock() - s0
        optim = clock() - o0

        # --- 3. held-out render at this timestep's pose (scored after the run)
        r0 = clock()
        renders[t] = render_heldout(t)
        sync()
        render = clock() - r0
        est_render.add(render)
        total = clock() - it0

        if step_times and boxes is not None:
            window.append(boxes)
        last = k
        rows.append({
            "timestep": t,
            "capture": k,  # = timestep at the render's own fps; not written to the CSV
            "upload_ms": upload * 1e3,
            "n_steps": len(step_times),
            "step_ms": statistics.median(step_times) * 1e3 if step_times else 0.0,
            "optim_ms": optim * 1e3,
            "render_ms": render * 1e3,
            "total_ms": total * 1e3,
            "crop_px": w * h if (views and args.variant == "crop") else (W * H if views else 0),
            "n_gaussians": splats.n,
            "heldout_azimuth_deg": seq.heldout_azimuth[t],
            "carved": carved, "seeded": seeded, "seed_ms": seed_s * 1e3,
            "expected_steps": n_exp,
        })
    wall = clock() - start
    memory = peak_memory()  # training loop incl. the held-out renders kept for scoring

    # --- scoring, outside the timed loop
    score_rows(rows, renders, seq, dev)

    if args.save_renders:
        # One image per timestep up to the last processed one, ground truth | render. A
        # skipped timestep shows the latest render, as a live viewer would see it, against
        # that timestep's ground truth. Numbered by timestep: a 30 fps video of the
        # directory runs in real time.
        latest = None
        for t in range(rows[-1]["timestep"] + 1 if rows else 0):
            latest = renders.get(t, latest)
            if latest is None:
                continue
            gt = seq.heldout_rgb[t].to(dev).float() / 255.0
            save_comparison(os.path.join(args.out, "heldout", f"{t:06d}.png"), gt,
                            latest.float() / 255.0)

    csv_path = os.path.join(args.out, "live.csv")
    write_csv(csv_path, rows)
    summary = summarize(rows, n_capture, budget)
    print_summary(summary)
    torch.save(splats.state_dict(), os.path.join(args.out, "splats.pt"))

    run = {
        "scene": seq.scene, "variant": args.variant, "rep": args.rep, "seed": args.seed,
        "data": args.data, "init_from": args.init_from,
        "heldout_camera": seq.heldout_name, "heldout_role": seq.heldout_role,
        "fps": fps, "render_fps": seq.fps, "budget_ms": budget * 1e3,
        "timesteps": n_capture, "render_frames": T,
        "width": W, "height": H, "scale": args.scale, "training_cameras": seq.names,
        "mask_mechanism": (
            f"crop to bounding box of the foreground masks of the current and "
            f"{args.crop_window} previous trained timesteps, +{args.crop_pad} px"
            if args.variant == "crop" else "none (whole image)"),
        "init_gaussians": n_init, "final_gaussians": splats.n, "cap_max": cap_max,
        "extent": splats.extent,
        "learning_rates": base_lr,
        "lr_mult": args.lr_mult, "means_lr_mult": args.means_lr_mult,
        "lr_decay": args.lr_decay,
        "optimizer": "gsplat SelectiveAdam (visible Gaussians only), state reset at load",
        "densification": {"kind": "LiveMCMC (visible Gaussians only)",
                          "refine_every": args.refine_every, "noise_lr": args.noise_lr,
                          "grow_rate": live.grow_rate, "min_opacity": live.min_opacity,
                          "opacity_reg": live.opacity_reg, "scale_reg": live.scale_reg},
        "loss": "L1 colour + lambda_depth * L1 depth (m, valid pixels)"
                + (" + SSIM" if args.lambda_dssim > 0 else ""),
        "lambda_depth": lam_depth, "lambda_dssim": args.lambda_dssim,
        "min_steps": args.min_steps, "steps_per_frame": fixed,
        "seed_points": args.seed_points, "seed_min_px": args.seed_min_px,
        "seed_max_px": args.seed_max_px, "seed_alpha": args.seed_alpha, "carve": args.carve,
        "depth_seed": {k: getattr(depth_seed, k) for k in (
            "SEED_OPACITY", "DEPTH_TOL", "ALPHA_MIN", "CARVE_REL", "CARVE_ABS",
            "CARVE_WINDOW")},
        "total_carved": sum(r["carved"] for r in rows),
        "total_seeded": sum(r["seeded"] for r in rows),
        "timing": ("not real time: fixed steps per timestep, no budget" if fixed
                   else "real time, lockstep budget"),
        "margin": args.margin, "total_steps": step, "wall_s": wall,
        **environment(), **memory,
        "summary": summary,
    }
    with open(os.path.join(args.out, "run.json"), "w") as fh:
        json.dump(run, fh, indent=2)
    print(f"wrote {csv_path}, run.json and splats.pt to {args.out}")


def static_reference(args, seq, dev, splats, render_heldout, n_capture, ratio, fps, budget):
    """The pre-trained model without any live update, rendered at every capture
    timestep's held-out pose and scored like a live run. Not timed."""
    renders, rows = {}, []
    for k in range(n_capture):
        t = min(seq.T - 1, round(k * ratio))
        renders[t] = render_heldout(t)
        rows.append({"timestep": t, "capture": k, "upload_ms": 0.0, "n_steps": 0,
                     "step_ms": 0.0, "optim_ms": 0.0, "render_ms": 0.0, "total_ms": 0.0,
                     "crop_px": 0, "n_gaussians": splats.n,
                     "heldout_azimuth_deg": seq.heldout_azimuth[t]})
    score_rows(rows, renders, seq, dev)
    if args.save_renders:
        for t, img in renders.items():
            gt = seq.heldout_rgb[t].to(dev).float() / 255.0
            save_comparison(os.path.join(args.out, "heldout", f"{t:06d}.png"), gt,
                            img.float() / 255.0)
    csv_path = os.path.join(args.out, "live.csv")
    write_csv(csv_path, rows)
    summary = summarize(rows, n_capture, budget)
    summary = {k: v for k, v in summary.items()
               if k.startswith(("final_decile", "mean_")) or k == "share_processed"}
    print_summary(summary)
    run = {"scene": seq.scene, "variant": "static-reference", "data": args.data,
           "init_from": args.init_from, "heldout_camera": seq.heldout_name,
           "heldout_role": seq.heldout_role, "fps": fps, "render_fps": seq.fps,
           "timesteps": n_capture, "width": seq.width, "height": seq.height,
           "scale": args.scale, "n_gaussians": splats.n, **environment(),
           "summary": summary}
    with open(os.path.join(args.out, "run.json"), "w") as fh:
        json.dump(run, fh, indent=2)
    print(f"wrote {csv_path} and run.json to {args.out}")


if __name__ == "__main__":
    main()
