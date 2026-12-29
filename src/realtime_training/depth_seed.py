"""Depth-based seeding and clearing for live training (--seed-points, --carve).

Gradient steps alone cannot build a moving object quickly: new Gaussians only appear as
copies of existing ones, which then have to travel to the object. The cameras give depth
and exact foreground masks, so both directions can be done geometrically instead:

seed   Foreground pixels that the current render does not explain yet (too transparent,
       or at the wrong depth) are back-projected to 3D with their measured depth. Gaussians
       are placed there with the pixel's colour and a radius drawn from a power law (a few
       large, many small; see seed). They reuse the lowest-opacity Gaussians, so the
       count stays constant.
carve  A Gaussian whose centre lies clearly in front of the measured surface in a training
       view sits in space the camera sees through: a trail where the object used to be, or
       a floater. Its opacity is set below the relocation threshold, so its slot is reused
       by the next seeding or relocation. Only Gaussians that project into the region
       around the current and recent foreground masks are tested, to protect the static
       scene from depth noise elsewhere.

Neither needs a render of its own: seeding uses the depth and alpha of a training step's
render, carving only projects Gaussian centres. Both run without gradients.
"""
import torch
import torch.nn.functional as F

from .model import rgb_to_sh
from .strategies import _row_state

SEED_OPACITY = 0.7
DEPTH_TOL = 0.05     # relative depth mismatch that counts as "not explained" (seed)
ALPHA_MIN = 0.5      # rendered alpha below this counts as "not explained" (seed)
CARVE_REL = 0.05     # carve if in front of the surface by more than this share of its depth
CARVE_ABS = 0.03     # ... and by more than this many metres
CARVE_WINDOW = 5     # surface depth = minimum over this pixel window (silhouette safety)


def _reset_rows(splats, idx):
    for k, p in splats.params.items():
        for v in _row_state(splats.opts[k], p):
            v[idx] = 0


def power_law(n, lo, hi, a, device=None):
    """n samples from p(s) ~ s^-a on [lo, hi] by inverting the CDF. a = 0: uniform,
    a = 1: log-uniform (every factor of 2 in size equally likely), larger a: more small
    values. lo == hi gives a fixed value."""
    u = torch.rand(n, device=device)
    if hi <= lo:
        return torch.full((n,), float(lo), device=device)
    if abs(a - 1.0) < 1e-9:
        return lo * (hi / lo) ** u
    e = 1.0 - a
    return (lo ** e + u * (hi ** e - lo ** e)) ** (1.0 / e)


@torch.no_grad()
def seed(splats, n, gt_rgb, gt_depth, mask, pred_depth, pred_alpha, viewmats, Ks,
         protect=None, min_px=2.0, max_px=20.0, alpha=2.0):
    """Place up to n Gaussians on foreground pixels the render does not explain.

    gt_rgb [C, H, W, 3] in 0..1, gt_depth [C, H, W] metres (0 = no surface), mask
    [C, H, W] (non-zero = foreground), pred_depth [C, H, W], pred_alpha [C, H, W(, 1)]:
    all for the same views and crop, matching viewmats [C, 4, 4] (world to camera) and
    Ks [C, 3, 3]. protect: bool [N] of Gaussians that must not be reused.

    Seed size: each seed's radius (the Gaussian's standard deviation, isotropic) is drawn
    in pixels of the training image from a power law on [min_px, max_px] with exponent
    alpha (see power_law), then converted to metres at the seed's depth. A few large seeds
    close the surface so every pixel gets a gradient; many small ones give the optimizer
    pieces for fine detail. Returns the indices written."""
    dev = gt_depth.device
    rendered_alpha = pred_alpha.reshape(gt_depth.shape)
    wrong = (rendered_alpha < ALPHA_MIN) | ((pred_depth - gt_depth).abs() > DEPTH_TOL * gt_depth)
    cand = (mask > 0) & (gt_depth > 0) & wrong
    pix = cand.nonzero()  # [M, 3] (view, y, x)
    m = len(pix)
    if m == 0 or n <= 0:
        return torch.empty(0, dtype=torch.long, device=dev)
    n = min(n, m)
    pick = pix[torch.randperm(m, device=dev)[:n]]
    c, y, x = pick.unbind(1)
    z = gt_depth[c, y, x]
    K = Ks[c]
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    # gsplat puts pixel (x, y)'s centre at (x + 0.5, y + 0.5)
    pc = torch.stack([(x + 0.5 - cx) / fx * z, (y + 0.5 - cy) / fy * z, z,
                      torch.ones_like(z)], 1)
    pw = (torch.linalg.inv(viewmats)[c] @ pc[:, :, None])[:, :3, 0]
    sigma_px = power_law(n, min_px, max_px, alpha, device=dev)
    sigma = (sigma_px * z / fx).clamp_min(1e-5)

    op = splats.params["opacities"].sigmoid()
    if protect is not None:
        op = op.masked_fill(protect, 2.0)
    idx = op.topk(n, largest=False).indices
    p = splats.params
    p["means"].data[idx] = pw
    p["scales"].data[idx] = sigma.log()[:, None].expand(-1, 3)
    q = torch.zeros(n, 4, device=dev)
    q[:, 0] = 1.0
    p["quats"].data[idx] = q
    p["opacities"].data[idx] = torch.logit(torch.tensor(SEED_OPACITY, device=dev))
    p["sh0"].data[idx] = rgb_to_sh(gt_rgb[c, y, x])[:, None, :]
    p["shN"].data[idx] = 0
    _reset_rows(splats, idx)
    return idx


@torch.no_grad()
def carve(splats, gt_depth, viewmats, Ks, rects, min_opacity):
    """Switch off Gaussians in seen-through space. gt_depth [C, H, W] metres, full images;
    rects: per view (x0, y0, x1, y1) with exclusive ends, or None to skip the view.
    Returns the number of Gaussians switched off."""
    C = gt_depth.shape[0]
    dev = gt_depth.device
    means = splats.params["means"]
    # Surface depth for the test: the nearest surface within a small window, so a Gaussian
    # just outside a silhouette is compared with the object, not the wall behind it. A
    # pixel with no surface (0) anywhere in the window makes the window 0: not tested.
    big = 1e6
    d = torch.where(gt_depth > 0, gt_depth, torch.full_like(gt_depth, -big))
    d = -F.max_pool2d(-d[:, None], CARVE_WINDOW, 1, CARVE_WINDOW // 2)[:, 0]
    d = torch.where(d > 0, d, torch.zeros_like(d))
    free = torch.zeros(len(means), dtype=torch.bool, device=dev)
    hom = torch.cat([means, torch.ones_like(means[:, :1])], 1)
    for v in range(C):
        if rects[v] is None:
            continue
        x0, y0, x1, y1 = rects[v]
        pc = hom @ viewmats[v].T
        z = pc[:, 2]
        ok = z > 1e-3
        zs = z.clamp_min(1e-3)
        u = (Ks[v, 0, 0] * pc[:, 0] / zs + Ks[v, 0, 2]).floor().long()
        w = (Ks[v, 1, 1] * pc[:, 1] / zs + Ks[v, 1, 2]).floor().long()
        ok &= (u >= x0) & (u < x1) & (w >= y0) & (w < y1)
        i = ok.nonzero(as_tuple=True)[0]
        if len(i) == 0:
            continue
        s = d[v, w[i], u[i]]
        gap = s - z[i]
        hit = (s > 0) & (gap > CARVE_REL * s) & (gap > CARVE_ABS)
        free[i[hit]] = True
    op = splats.params["opacities"]
    free &= op.sigmoid() > min_opacity
    idx = free.nonzero(as_tuple=True)[0]
    if len(idx):
        op.data[idx] = torch.logit(torch.tensor(0.5 * min_opacity, device=dev))
        _reset_rows(splats, idx)
    return len(idx)


def region_rects(boxes, window, pad, W, H):
    """Per view: the union of the current and the window's foreground boxes, padded and
    clipped to the image; None where none of them has a box."""
    out = []
    for v in range(len(boxes)):
        bs = [b[v] for b in [boxes, *window] if b[v] is not None]
        if not bs:
            out.append(None)
            continue
        out.append((max(0, min(b[0] for b in bs) - pad), max(0, min(b[1] for b in bs) - pad),
                    min(W, max(b[2] for b in bs) + pad), min(H, max(b[3] for b in bs) + pad)))
    return out
