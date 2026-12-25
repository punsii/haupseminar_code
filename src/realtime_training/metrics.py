"""Two ways of scoring a rendered image against the photo it should match.

PSNR (peak signal-to-noise ratio) is average pixel error expressed in decibels, where
higher is better. It is the number everyone quotes, so it is what comparisons use, but it
is a crude measure of how an image actually looks. As a rough feel, on colours scaled to
0..1: 9 dB is noise, 20 dB is recognizable but blurry, 27-31 dB is published Gaussian
Splatting quality.

SSIM (structural similarity) instead compares local patches - brightness, contrast and
pattern - and returns 1.0 for identical images. It tracks perceived sharpness much better
than PSNR, which is why the training loss blends the two: pixel error alone is happy with
a blurry answer.

SSIM is written out here rather than taken from a library to avoid another dependency.
The patch weighting follows the usual choice, an 11-pixel Gaussian window.
"""
import torch
import torch.nn.functional as F

_C1, _C2 = 0.01**2, 0.03**2


def psnr(pred, gt):
    """Both [H, W, 3] (or any equal shape) in [0, 1]."""
    return (-10 * torch.log10(F.mse_loss(pred, gt))).item()


def _gaussian_window(size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    x = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]  # [1, 1, size, size]


_window_cache = {}


def ssim(pred, gt, size=11, sigma=1.5):
    """Mean SSIM over channels (and views). Both [H, W, 3] or [C, H, W, 3] in [0, 1].
    Differentiable."""
    return ssim_map(pred, gt, size, sigma).mean()


def ssim_map(pred, gt, size=11, sigma=1.5):
    """Per-pixel SSIM [N, 3, H, W] for inputs [H, W, 3] (N = 1) or [N, H, W, 3]."""
    if pred.dim() == 3:
        pred, gt = pred[None], gt[None]
    x = pred.permute(0, 3, 1, 2)
    y = gt.permute(0, 3, 1, 2)
    c = x.shape[1]

    key = (size, sigma, x.device, x.dtype, c)
    if key not in _window_cache:
        _window_cache[key] = _gaussian_window(size, sigma, x.device, x.dtype).expand(c, 1, size, size).contiguous()
    w = _window_cache[key]

    pad = size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x2
    sigma_y2 = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y2
    sigma_xy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_xy

    num = (2 * mu_xy + _C1) * (2 * sigma_xy + _C2)
    den = (mu_x2 + mu_y2 + _C1) * (sigma_x2 + sigma_y2 + _C2)
    return num / den


def region_scores(pred, gt, mask):
    """Held-out scores for one image, [H, W, 3] in [0, 1], split by a foreground mask
    [H, W] (bool): PSNR and SSIM of the whole image, inside the mask (fg) and outside it
    (bg). Region PSNR uses the mean squared error over the region's pixels; region SSIM
    averages the SSIM map over them (its 11-pixel windows still see across the border).
    A region with no pixels scores NaN."""
    se = ((pred - gt) ** 2).mean(-1)  # [H, W]
    sm = ssim_map(pred, gt)[0].mean(0)  # [H, W]
    out = {}
    for name, m in (("", None), ("_fg", mask), ("_bg", ~mask)):
        if m is None:
            mse, s = se.mean(), sm.mean()
        elif m.any():
            mse, s = se[m].mean(), sm[m].mean()
        else:
            out[f"psnr{name}"] = out[f"ssim{name}"] = float("nan")
            continue
        out[f"psnr{name}"] = (-10 * torch.log10(mse)).item()
        out[f"ssim{name}"] = s.item()
    return out


def depth_l1(pred, gt):
    """Mean absolute depth error in metres over pixels with ground-truth depth (gt > 0).
    pred, gt: equal shapes, e.g. [C, H, W]."""
    valid = gt > 0
    if not valid.any():
        return pred.sum() * 0.0
    return (pred - gt).abs()[valid].mean()


def photometric_loss(pred, gt, lambda_dssim=0.2):
    """The quantity training minimizes: average pixel error blended with 1 - SSIM.

    `lambda_dssim` is how much weight the structural term gets; 0 leaves plain pixel
    error. Dropping it is worth roughly 0.5-1 dB of final PSNR. Accepts single views
    [H, W, 3] or batches [C, H, W, 3]; a batch gives the mean over its views.
    """
    l1 = (pred - gt).abs().mean()
    if lambda_dssim <= 0:
        return l1, l1, None
    s = ssim(pred, gt)
    return (1 - lambda_dssim) * l1 + lambda_dssim * (1 - s), l1, s
