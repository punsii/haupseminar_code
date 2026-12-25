"""Helpers shared by both trainers."""
import os

import imageio.v3 as iio
import torch

from .metrics import psnr, ssim


def require_cuda():
    """Stop immediately if there is no graphics card to train on.

    gsplat builds its code for the GPU the first time it runs and has no version that
    works on a plain processor, so there is nothing to fall back to. Worth failing loudly:
    the trap is that the nix shell chosen by `.envrc` may be the CPU one even on a machine
    with a graphics card, in which case training would quietly run thousands of times
    slower instead of complaining.
    """
    if not torch.cuda.is_available():
        raise SystemExit(
            "No graphics card available, and gsplat cannot run without one.\n"
            "On hmgpu use the default dev shell (`nix develop`), not `.#cpu`."
        )
    return "cuda"


def save_comparison(path, gt, pred):
    """Write the photo and the model's render of it next to each other, in one image.

    Same layout as src/poc/loop.py produced: real photo on the left, render on the right.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img = torch.cat([gt, pred.clamp(0, 1)], dim=1)
    iio.imwrite(path, (img * 255).byte().cpu().numpy())


@torch.no_grad()
def evaluate(splats, images, idxs, out_dir=None, tag=""):
    """Average PSNR and SSIM over the given photos. Optionally writes comparison images."""
    if not idxs:
        return float("nan"), float("nan")
    ps, ss = [], []
    for k, i in enumerate(idxs):
        gt = images[i]
        pred, _, _ = splats.render(images.viewmat(i), images.K, images.width, images.height)
        pred = pred.clamp(0, 1)
        ps.append(psnr(pred, gt))
        ss.append(ssim(pred, gt).item())
        if out_dir:
            save_comparison(os.path.join(out_dir, f"{tag}{k:05d}.png"), gt, pred)
    return sum(ps) / len(ps), sum(ss) / len(ss)


@torch.no_grad()
def evaluate_pan(splats, root, which, width, height, device):
    """Score a model from every pose of a panning camera (rgbd_synth.py --mode full)
    against that camera's frames without the dynamic part (static_rgb/). The poses never
    enter training or the initial point cloud, so this is an unbiased static score.
    Returns a dict with mean PSNR/SSIM and the per-frame values."""
    from .live_data import read_meta, read_pan
    meta = read_meta(root)
    scale = width / meta["width"]
    pan = read_pan(root, which, scale, kinds=("static_rgb",))
    if (pan["width"], pan["height"]) != (width, height):
        raise ValueError(f"{root}: renders at {meta['width']}x{meta['height']} do not "
                         f"scale to the training size {width}x{height}")
    K = pan["K"].to(device)
    ps, ss = [], []
    for i in range(len(pan["azimuth"])):
        pred, _, _ = splats.render(pan["viewmats"][i].to(device), K, width, height)
        gt = pan["static_rgb"][i].to(device).float() / 255.0
        pred = pred.clamp(0, 1)
        ps.append(psnr(pred, gt))
        ss.append(ssim(pred, gt).item())
    return {"camera": pan["name"], "role": pan["role"], "frames": len(ps),
            "psnr_db": sum(ps) / len(ps), "ssim": sum(ss) / len(ss),
            "per_frame_psnr_db": ps, "per_frame_ssim": ss}
