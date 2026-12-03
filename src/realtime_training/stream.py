"""Live trainer: keep a pre-trained model up to date with a scene that moves, in real time.

Three fixed training cameras deliver one synchronized timestep every 1/fps seconds. The
loop starts from a static pre-trained checkpoint (train.py on the scene's object-free
spiral) and, for each timestep:

  1. copies the timestep's 3 images (and masks) host -> GPU
  2. takes as many optimization steps on that timestep as fit into the budget; each step
     renders all 3 training views in one gsplat call, averages the loss, and makes one
     update
  3. renders the held-out camera (cam3, never trained on) at its pose for the timestep

Steps 1-3 together must fit into 1/fps seconds (41.7 ms at the default 24 fps). The
number of steps that fit is the main result. Timesteps are simulated on the wall clock: timestep t
arrives t/fps seconds after the start. If an iteration overruns, the timesteps that
arrived meanwhile are skipped for good and the loop continues with the newest one. There
is no replay of earlier timesteps: they show the moving parts where they no longer are.

Two variants, differing only in the crop (--variant):

  full  whole images, every pixel in the loss
  crop  each training view is cropped to the bounding box of the foreground masks of the
        current and the --crop-window previous trained timesteps, plus --crop-pad pixels.
        Only that crop is rendered and contributes to the loss. Including the previous
        timesteps clears the area the object has just left, so no trail of stale copies
        is left outside the crop.

In both, only Gaussians visible in a step's render are updated (SelectiveAdam) and touched
by densification (strategies.LiveMCMC), so the crop really is the only difference.

The held-out renders are kept and scored (PSNR, SSIM, whole image) after the run, so
scoring is not part of the timed loop.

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
import time
from collections import deque

import torch

from .common import require_cuda, save_comparison
from .live_data import LiveSequence
from .metrics import photometric_loss, psnr, ssim
from .model import LRS, Splats, visible_mask
from .strategies import LiveMCMC

CSV_COLUMNS = ["timestep", "upload_ms", "n_steps", "step_ms", "optim_ms", "render_ms",
               "total_ms", "crop_px", "heldout_psnr_db", "heldout_ssim", "n_gaussians",
               "heldout_azimuth_deg"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True,
                   help="rgbd_synth.py --mode full --rig fixed output (render_dynamic)")
    p.add_argument("--init-from", required=True, help="pre-trained splats.pt")
    p.add_argument("--variant", choices=("full", "crop"), default="full")
    p.add_argument("--rep", type=int, default=0, help="repetition number, for the output path")
    p.add_argument("--out", default=None,
                   help="output dir; defaults to out/<scene>/live/<variant>-rep<rep>")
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
    p.add_argument("--noise-lr", type=float, default=5e5, help="MCMC position noise factor")
    p.add_argument("--lambda-dssim", type=float, default=0.0,
                   help="SSIM weight in the live loss; 0 = plain L1. SSIM at 0.2 cost 88 ms "
                        "of a 111 ms full-image step (A100, 960x540)")
    p.add_argument("--scale", type=float, default=0.5,
                   help="image downscale at load, held-out scoring included; must match "
                        "the pre-training run (synthetic.py --scale)")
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
    p.add_argument("--workers", type=int, default=16, help="PNG decoding threads")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", type=int, default=0, metavar="N",
                   help="instead of a live run: time each phase of N training steps for "
                        "full and crop images, at the loaded resolution and half of it, with "
                        "SSIM (0.2) and without; print a table, write profile.json, exit")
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


# ----------------------------------------------------------------------------- profile
PHASES = ("render", "loss", "backward", "optimizer", "noise", "refine")
PROFILE_SSIM = 0.2  # the "on" setting --profile compares against plain L1


def profile(args, seq, dev, lr_mult):
    """Where a live step's time goes. Not a live run: no clock, no budget, no scoring.

    For each configuration, a fresh model from the checkpoint takes 3 untimed steps and
    then args.profile timed ones on one mid-sequence timestep, with a CUDA sync after
    every phase. `refine` is MCMC relocation + adding, timed only on refine steps (every
    --refine-every); `noise` is the position noise every step gets. Scale 0.5 renders
    the training views at half the loaded size (--scale) against ground truth
    downscaled on the GPU.
    """
    import torch.nn.functional as F

    T, W, H = seq.T, seq.width, seq.height
    t = T // 2
    gt_full = seq.train_rgb[t].to(dev).float() / 255.0
    boxes = [mask_boxes(seq.train_mask[i].to(dev)) for i in range(t, max(-1, t - 4), -1)]
    views, offsets, cw, ch = plan_crop(boxes[0], boxes[1:], args.crop_pad, W, H)
    if not views:
        raise SystemExit(f"timestep {t} has no foreground in any view; nothing to crop")

    def setup(variant, scale):
        gts, vms, Ks = gt_full, seq.viewmats, seq.Ks.clone()
        w, h = W, H
        if variant == "crop":
            gts = torch.stack([gt_full[c, oy:oy + ch, ox:ox + cw]
                               for c, (ox, oy) in zip(views, offsets)])
            vms, Ks = seq.viewmats[views], seq.Ks[views].clone()
            off = torch.tensor(offsets, dtype=Ks.dtype, device=dev)
            Ks[:, 0, 2] -= off[:, 0]
            Ks[:, 1, 2] -= off[:, 1]
            w, h = cw, ch
        if scale != 1.0:
            w, h = round(w * scale), round(h * scale)
            gts = F.interpolate(gts.permute(0, 3, 1, 2), size=(h, w), mode="area")
            gts = gts.permute(0, 2, 3, 1).contiguous()
            Ks[:, :2] *= scale
        return gts, vms, Ks, w, h

    results = []
    print(f"profile: timestep {t}, crop {cw}x{ch} on {len(views)} views, "
          f"{args.profile} timed steps per configuration", flush=True)
    for variant in ("full", "crop"):
        for scale in (1.0, 0.5):
            for lam in (PROFILE_SSIM, 0.0):
                gts, vms, Ks, w, h = setup(variant, scale)
                splats = Splats.from_checkpoint(args.init_from, dev, lr_mult=lr_mult,
                                                selective=True)
                cap = args.cap_max or splats.n
                live = LiveMCMC(cap, refine_every=args.refine_every,
                                noise_lr=args.noise_lr, device=dev)
                times = {k: [] for k in PHASES}
                totals = []
                for step in range(3 + args.profile):
                    timed = step >= 3
                    sync()
                    t0 = clock()
                    pred, _, info = splats.render_batch(vms, Ks, w, h)
                    sync(); t1 = clock()
                    vis = visible_mask(info, splats.n)
                    loss, _, _ = photometric_loss(pred, gts, lam)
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
                    if not timed:
                        continue
                    for k, dt in zip(("render", "loss", "backward", "optimizer"),
                                     (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                        times[k].append(dt)
                    times["noise"].append(t6 - t5)
                    if refine:
                        times["refine"].append(t5 - t4)
                    else:
                        totals.append(t6 - t0)
                med = {k: (statistics.median(v) * 1e3 if v else float("nan"))
                       for k, v in times.items()}
                res = {"variant": variant, "scale": scale, "lambda_dssim": lam,
                       "size": f"{w}x{h}", "views": len(vms), "n_gaussians": splats.n,
                       "step_ms": statistics.median(totals) * 1e3 if totals else float("nan"),
                       **{f"{k}_ms": v for k, v in med.items()}}
                results.append(res)
                del splats, live
                torch.cuda.empty_cache()

    head = f"{'variant':7} {'scale':>5} {'ssim':>4} {'size':>9} {'step':>7} " + \
        " ".join(f"{k:>9}" for k in PHASES)
    print(head)
    for r in results:
        print(f"{r['variant']:7} {r['scale']:5.2f} {'on' if r['lambda_dssim'] > 0 else 'off':>4} "
              f"{r['size']:>9} {r['step_ms']:7.2f} "
              + " ".join(f"{r[k + '_ms']:9.2f}" for k in PHASES))
    print("ms, medians. step = one non-refine step; refine adds on every "
          f"{args.refine_every}th step.")
    path = os.path.join(args.out, "profile.json")
    with open(path, "w") as fh:
        json.dump({"checkpoint": args.init_from, "data": args.data, "timestep": t,
                   "gpu": torch.cuda.get_device_name(dev), "results": results}, fh, indent=2)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- run
def main(argv=None):
    args = parse_args(argv)
    dev = require_cuda()
    torch.manual_seed(args.seed)

    print(f"loading {args.data} into host memory ...", flush=True)
    t_load = clock()
    seq = LiveSequence(args.data, dev, args.scale, args.max_frames, args.workers)
    fps = args.fps or seq.fps
    budget = 1.0 / fps
    T, W, H = seq.T, seq.width, seq.height
    # Capture index k arrives at k/fps. At the render's own rate it is frame k; at a lower
    # --fps the cameras capture less often, so k maps to the render frame at that time.
    ratio = seq.fps / fps
    n_capture = int((T - 1) / ratio + 1e-9) + 1
    if args.out is None:
        run = "profile" if args.profile else f"{args.variant}-rep{args.rep}"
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
          f"(budget {budget * 1e3:.1f} ms) | host buffers {seq.nbytes() / 2**30:.2f} GB, "
          f"loaded in {clock() - t_load:.0f}s | {n_init} Gaussians from {args.init_from} "
          f"(extent {splats.extent:.3f}, cap {cap_max}) | variant {args.variant}", flush=True)

    vm_all, K_all = seq.viewmats, seq.Ks
    held_K = seq.heldout_K

    if args.profile:
        del splats, live
        profile(args, seq, dev, lr_mult)
        return

    def train_step(step, gts, vms, Ks, w, h):
        pred, _, info = splats.render_batch(vms, Ks, w, h)
        vis = visible_mask(info, splats.n)
        loss, _, _ = photometric_loss(pred, gts, args.lambda_dssim)
        loss = loss + live.regularizer(splats, vis)
        loss.backward()
        splats.step(vis)
        splats.zero_grad()
        live.post_backward(splats, step, vis, splats.means_lr())

    def render_heldout(t):
        with torch.no_grad():
            out, _, _ = splats.render(seq.heldout_viewmats[t], held_K, W, H)
            return (out.clamp(0, 1) * 255).round().to(torch.uint8)

    # --- warm-up: compile kernels and seed the estimates. No data is used and nothing is
    # updated: the loss compares the render with itself and the gradients are discarded.
    est_step = Estimate(args.margin)
    est_render = Estimate(args.margin)
    for _ in range(max(1, args.warmup)):
        s0 = clock()
        pred, _, _ = splats.render_batch(vm_all, K_all, W, H)
        loss, _, _ = photometric_loss(pred, pred.detach(), args.lambda_dssim)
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
    while True:
        k = int((clock() - start) * fps)
        if k >= n_capture:
            break
        if k <= last:  # this timestep is done; wait for the next one to arrive
            wait = start + (last + 1) / fps - clock()
            if wait > 0:
                time.sleep(wait)
            continue
        t = min(T - 1, round(k * ratio))  # render frame of this capture

        # --- 1. upload: the newest timestep's images (and masks) host -> GPU
        it0 = clock()
        rgb = seq.train_rgb[t].to(dev, non_blocking=True)
        mask = seq.train_mask[t].to(dev, non_blocking=True)
        sync()
        upload = clock() - it0

        # --- 2. train on it for as long as the budget allows
        o0 = clock()
        gt = rgb.float() / 255.0  # [C, H, W, 3]
        boxes = None
        views, w, h = list(range(seq.n_cams)), W, H
        gts, vms, Ks = gt, vm_all, K_all
        if args.variant == "crop":
            boxes = mask_boxes(mask)
            views, offsets, w, h = plan_crop(boxes, list(window), args.crop_pad, W, H)
            if views:
                gts = torch.stack([gt[c, oy:oy + h, ox:ox + w]
                                   for c, (ox, oy) in zip(views, offsets)])
                vms = vm_all[views]
                Ks = K_all[views].clone()
                off = torch.tensor(offsets, dtype=Ks.dtype, device=dev)
                Ks[:, 0, 2] -= off[:, 0]
                Ks[:, 1, 2] -= off[:, 1]

        step_times = []
        if views:
            while True:
                refine = live.is_refine_step(step)
                est = (est_refine if refine else est_step).value()
                if (len(step_times) >= args.min_steps
                        and clock() - it0 + est + est_render.value() > budget):
                    break
                s0 = clock()
                train_step(step, gts, vms, Ks, w, h)
                sync()
                dt = clock() - s0
                (est_refine if refine else est_step).add(dt)
                step_times.append(dt)
                step += 1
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
        })
    wall = clock() - start

    # --- scoring, outside the timed loop
    for r in rows:
        t = r["timestep"]
        pred = renders[t].float() / 255.0
        gt = seq.heldout_rgb[t].to(dev).float() / 255.0
        r["heldout_psnr_db"] = psnr(pred, gt)
        r["heldout_ssim"] = ssim(pred, gt).item()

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
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    summary = summarize(rows, n_capture, budget)
    print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                     for k, v in summary.items()))
    torch.save(splats.state_dict(), os.path.join(args.out, "splats.pt"))

    import gsplat
    run = {
        "scene": seq.scene, "variant": args.variant, "rep": args.rep, "seed": args.seed,
        "data": args.data, "init_from": args.init_from,
        "fps": fps, "render_fps": seq.fps, "budget_ms": budget * 1e3,
        "timesteps": n_capture, "render_frames": T,
        "width": W, "height": H, "scale": args.scale, "training_cameras": seq.names,
        "mask_mechanism": (
            f"crop to bounding box of the foreground masks of the current and "
            f"{args.crop_window} previous trained timesteps, +{args.crop_pad} px"
            if args.variant == "crop" else "none (whole image)"),
        "init_gaussians": n_init, "final_gaussians": splats.n, "cap_max": cap_max,
        "extent": splats.extent,
        "learning_rates": {k: o.param_groups[0]["lr"] for k, o in splats.opts.items()},
        "optimizer": "gsplat SelectiveAdam (visible Gaussians only), state reset at load",
        "densification": {"kind": "LiveMCMC (visible Gaussians only)",
                          "refine_every": args.refine_every, "noise_lr": args.noise_lr,
                          "grow_rate": live.grow_rate, "min_opacity": live.min_opacity,
                          "opacity_reg": live.opacity_reg, "scale_reg": live.scale_reg},
        "lambda_dssim": args.lambda_dssim, "min_steps": args.min_steps,
        "margin": args.margin, "total_steps": step, "wall_s": wall,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "gsplat": getattr(gsplat, "__version__", "unknown"),
        "summary": summary,
    }
    with open(os.path.join(args.out, "run.json"), "w") as fh:
        json.dump(run, fh, indent=2)
    print(f"wrote {csv_path}, run.json and splats.pt to {args.out}")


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
    return {
        "median_steps": med("n_steps"),
        "median_step_ms": med("step_ms", only_trained=True),
        "median_render_ms": med("render_ms"),
        "median_upload_ms": med("upload_ms"),
        "p99_total_ms": p99,
        "overruns": sum(1 for r in rows if r["total_ms"] > budget * 1e3),
        "share_processed": len(rows) / T,
        "share_trained": trained / T,
        "final_decile_psnr_db": (statistics.fmean(r["heldout_psnr_db"] for r in tail)
                                 if tail else float("nan")),
        "final_decile_ssim": (statistics.fmean(r["heldout_ssim"] for r in tail)
                              if tail else float("nan")),
    }


if __name__ == "__main__":
    main()
