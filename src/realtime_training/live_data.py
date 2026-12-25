"""The dynamic sequence of a synthetic scene, as the live trainer consumes it.

Reads an rgbd_synth.py `--mode full --rig fixed` render directly (no COLMAP conversion):

    <dir>/cameras.json             intrinsics, c2w and role ("train" / "heldout" / "tuning")
    <dir>/cam{i}/rgb/NNNNNN.png    training cameras: RGB per timestep
    <dir>/cam{i}/mask/NNNNNN.png   training cameras: foreground mask per timestep
    <dir>/cam{i}/depth/NNNNNN.png  training cameras: 16-bit depth per timestep (RGB-D)
    <dir>/cam3/rgb, mask/          held-out camera: ground truth and mask, scoring only
    <dir>/cam3/poses.json          held-out camera pose per timestep
    <dir>/cam4/...                 tuning camera, same layout; used instead of cam3 only
                                   when choosing hyperparameters

Everything is decoded into host memory before the run. That stands in for the camera
driver's buffers: a camera delivers raw pixels in memory, not PNG files, so reading and
decoding PNGs is not part of what live training has to pay for. Training images and
masks (and depth) go into pinned memory, so the per-timestep copy to the GPU (which *is* paid for, in
the live loop's budget) is a plain fast DMA transfer. Nothing is put on the GPU here:
frames that have not "arrived" yet must not be there.

Camera poses and intrinsics are calibration, known before the run, so they are on the
GPU from the start. The held-out ground truth is measurement data, never input; it stays
on the host and is only used for scoring after the run.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F


def c2w_to_viewmat(c2w):
    """Camera-to-world 4x4 -> world-to-camera 4x4 (gsplat's viewmat), exactly."""
    c2w = torch.as_tensor(c2w, dtype=torch.float64)
    R, t = c2w[:3, :3], c2w[:3, 3]
    w2c = torch.eye(4, dtype=torch.float64)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -R.T @ t
    return w2c.float()


def _read_stack(paths, workers, channels):
    """Decode PNGs in parallel into one array [N, H, W(, C)]: uint8, or uint16 for the
    16-bit depth PNGs."""
    def read(path):
        img = iio.imread(path)
        if channels == 3:
            return img[..., :3]
        return img if img.ndim == 2 else img[..., 0]
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(read, paths)))


def _resize_area(stack, size):
    """uint8 [N, H, W, C] -> area-averaged to size (h, w), on the host. For colour."""
    x = torch.from_numpy(stack).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=size, mode="area")
    return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


def _resize_nearest(stack, size):
    """[N, H, W(, C)] of any dtype -> nearest-neighbour to size (h, w), exactly as torch's
    "nearest" picks pixels (floor(dst * src / dst_size)). For masks and depth: averaging
    would invent mask values and depths between foreground and background."""
    h, w = size
    iy = (np.arange(h) * stack.shape[1] / h).astype(np.int64)
    ix = (np.arange(w) * stack.shape[2] / w).astype(np.int64)
    return np.ascontiguousarray(stack[:, iy][:, :, ix])


def depth_to_metres(raw, depth_scale):
    """Depth as stored by LiveSequence (int16 holding the PNG's uint16 bits) -> float
    metres, 0 where there is no surface."""
    return (raw.to(torch.int32) & 0xFFFF).float() / depth_scale


def read_meta(root):
    return json.load(open(os.path.join(root, "cameras.json")))


def find_pan(meta, which):
    """The panning camera named `which` (e.g. "cam4") or with role `which` ("heldout",
    "tuning")."""
    cams = [c for c in meta["cameras"]
            if c["name"] == which or (c.get("role") == which and c.get("poses"))]
    if len(cams) != 1:
        raise ValueError(f"expected one panning camera {which!r}, found {len(cams)}; "
                         "render with rgbd_synth.py --mode full --rig fixed")
    return cams[0]


def scaled_K(c, sx, sy):
    return torch.tensor([[c["fx"] * sx, 0.0, c["cx"] * sx],
                         [0.0, c["fy"] * sy, c["cy"] * sy],
                         [0.0, 0.0, 1.0]])


def scaled_size(meta, scale):
    return round(meta["width"] * scale), round(meta["height"] * scale)


def read_pan(root, which, scale=1.0, frames=None, kinds=("rgb",), workers=16):
    """A panning camera's frames, resized like the training views: dict with
    viewmats [T, 4, 4] and K [3, 3] (host), azimuth (list), name, role, and one uint8
    array per kind ("rgb" / "static_rgb" [T, H, W, 3], "mask" [T, H, W])."""
    meta = read_meta(root)
    cam = find_pan(meta, which)
    W, H = scaled_size(meta, scale)
    sx, sy = W / meta["width"], H / meta["height"]
    poses = json.load(open(os.path.join(root, cam["poses"])))["frames"]
    frames = list(range(meta["num_frames"])) if frames is None else list(frames)
    out = {"name": cam["name"], "role": cam.get("role"), "width": W, "height": H,
           "viewmats": torch.stack([c2w_to_viewmat(poses[f]["c2w"]) for f in frames]),
           "K": scaled_K(cam, sx, sy),
           "azimuth": [float(poses[f]["azimuth_deg"]) for f in frames]}
    resize = (W, H) != (meta["width"], meta["height"])
    for kind in kinds:
        ch = 1 if kind == "mask" else 3
        x = _read_stack([os.path.join(root, cam["name"], kind, f"{f:06d}.png") for f in frames],
                        workers, ch)
        if resize:
            x = _resize_nearest(x, (H, W)) if kind == "mask" else _resize_area(x, (H, W))
        out[kind] = torch.from_numpy(x)
    return out


class LiveSequence:
    """All timesteps of one dynamic render.

    train_rgb    uint8 [T, C, H, W, 3], pinned host memory
    train_mask   uint8 [T, C, H, W], pinned host memory (255 = foreground)
    train_depth  int16 [T, C, H, W], pinned host memory, the depth PNGs' uint16 bits
                 (depth_to_metres converts); only with depth=True, else None
    heldout_rgb  uint8 [T, H, W, 3], host memory
    heldout_mask uint8 [T, H, W], host memory (255 = foreground), for fg/bg scoring
    viewmats     float [C, 4, 4] on device (training cameras)
    Ks           float [C, 3, 3] on device
    heldout_viewmats  float [T, 4, 4] on device
    heldout_K    float [3, 3] on device
    heldout_azimuth   list of T floats (degrees)

    `heldout` picks the panning camera that is rendered and scored: "heldout" (cam3, the
    reported one) or "tuning" (cam4, hyperparameter choice only), or a camera name.
    `first` and `max_frames` load a window of the sequence (the profile needs only a few
    timesteps); index 0 is then frame `first`.
    """

    def __init__(self, root, device="cuda", scale=1.0, max_frames=0, workers=16,
                 heldout="heldout", depth=False, first=0):
        meta = read_meta(root)
        train = [c for c in meta["cameras"] if c.get("role", "train") == "train"]
        if not train:
            raise ValueError(f"{root}: no training cameras")

        T = meta["num_frames"] - first
        if max_frames:
            T = min(T, max_frames)
        self.T = T
        self.fps = float(meta["fps"])
        self.scene = meta.get("scene", "room")
        self.names = [c["name"] for c in train]
        self.depth_scale = float(meta["depth_scale"])
        src_w, src_h = meta["width"], meta["height"]
        self.width, self.height = scaled_size(meta, scale)
        sx, sy = self.width / src_w, self.height / src_h

        self.viewmats = torch.stack([c2w_to_viewmat(c["c2w"]) for c in train]).to(device)
        self.Ks = torch.stack([scaled_K(c, sx, sy) for c in train]).to(device)

        frames = range(first, first + T)
        pan = read_pan(root, heldout, scale, frames, ("rgb", "mask"), workers)
        self.heldout_name, self.heldout_role = pan["name"], pan["role"]
        self.heldout_viewmats = pan["viewmats"].to(device)
        self.heldout_K = pan["K"].to(device)
        self.heldout_azimuth = pan["azimuth"]
        self.heldout_rgb = pan["rgb"]
        self.heldout_mask = pan["mask"]

        names = [f"{t:06d}.png" for t in frames]
        size = (self.height, self.width)
        resize = (self.width, self.height) != (src_w, src_h)

        rgbs, masks, depths = [], [], []
        for c in train:
            def stack(kind, ch):
                return _read_stack([os.path.join(root, c["name"], kind, n) for n in names],
                                   workers, ch)
            rgb, mask = stack("rgb", 3), stack("mask", 1)
            if resize:
                rgb, mask = _resize_area(rgb, size), _resize_nearest(mask, size)
            rgbs.append(rgb)
            masks.append(mask)
            if depth:
                d = stack("depth", 1)
                if d.dtype != np.uint16:
                    raise ValueError(f"{root}/{c['name']}/depth: expected 16-bit PNGs")
                if resize:
                    d = _resize_nearest(d, size)
                depths.append(d.view(np.int16))  # torch has no general uint16 support
        # [T, C, H, W, 3] / [T, C, H, W]: one timestep is one contiguous block to copy
        pin = str(device).startswith("cuda")  # pinning needs CUDA; it only helps uploads there

        def host(arrays):
            x = torch.from_numpy(np.ascontiguousarray(np.stack(arrays, 1)))
            return x.pin_memory() if pin else x
        self.train_rgb = host(rgbs)
        self.train_mask = host(masks)
        self.train_depth = host(depths) if depth else None

    @property
    def n_cams(self):
        return len(self.names)

    def nbytes(self):
        n = self.train_rgb.nbytes + self.train_mask.nbytes
        n += self.heldout_rgb.nbytes + self.heldout_mask.nbytes
        return n + (self.train_depth.nbytes if self.train_depth is not None else 0)
