"""The dynamic sequence of a synthetic scene, as the live trainer consumes it.

Reads an rgbd_synth.py `--mode full --rig fixed` render directly (no COLMAP conversion):

    <dir>/cameras.json             intrinsics, c2w and role ("train" / "heldout") per camera
    <dir>/cam{i}/rgb/NNNNNN.png    training cameras: RGB per timestep
    <dir>/cam{i}/mask/NNNNNN.png   training cameras: foreground mask per timestep
    <dir>/cam3/rgb/NNNNNN.png      held-out camera: ground truth, scoring only
    <dir>/cam3/poses.json          held-out camera pose per timestep

Everything is decoded into host memory before the run. That stands in for the camera
driver's buffers: a camera delivers raw pixels in memory, not PNG files, so reading and
decoding PNGs is not part of what live training has to pay for. Training images and
masks go into pinned memory, so the per-timestep copy to the GPU (which *is* paid for, in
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
    """Decode PNGs in parallel into one uint8 array [N, H, W(, C)]."""
    def read(path):
        img = iio.imread(path)
        if channels == 3:
            return img[..., :3]
        return img if img.ndim == 2 else img[..., 0]
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(read, paths)))


def _resize(stack, size, mode):
    """uint8 [N, H, W(, C)] -> resized, on the host."""
    x = torch.from_numpy(stack)
    if x.dim() == 3:
        x = x[..., None]
    x = x.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=size, mode=mode)
    x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    return x[..., 0] if stack.ndim == 3 else x


class LiveSequence:
    """All timesteps of one dynamic render.

    train_rgb    uint8 [T, C, H, W, 3], pinned host memory
    train_mask   uint8 [T, C, H, W], pinned host memory (255 = foreground)
    heldout_rgb  uint8 [T, H, W, 3], host memory
    viewmats     float [C, 4, 4] on device (training cameras)
    Ks           float [C, 3, 3] on device
    heldout_viewmats  float [T, 4, 4] on device
    heldout_K    float [3, 3] on device
    heldout_azimuth   list of T floats (degrees)
    """

    def __init__(self, root, device="cuda", scale=1.0, max_frames=0, workers=16):
        meta = json.load(open(os.path.join(root, "cameras.json")))
        cams = meta["cameras"]
        train = [c for c in cams if c.get("role", "train") == "train"]
        held = [c for c in cams if c.get("role") == "heldout"]
        if len(held) != 1:
            raise ValueError(f"{root}: expected exactly one held-out camera, found {len(held)}; "
                             "render with rgbd_synth.py --mode full --rig fixed")
        held = held[0]
        if not train:
            raise ValueError(f"{root}: no training cameras")

        T = meta["num_frames"]
        if max_frames:
            T = min(T, max_frames)
        self.T = T
        self.fps = float(meta["fps"])
        self.scene = meta.get("scene", "room")
        self.names = [c["name"] for c in train]
        src_w, src_h = meta["width"], meta["height"]
        self.width, self.height = round(src_w * scale), round(src_h * scale)
        sx, sy = self.width / src_w, self.height / src_h

        def K_of(c):
            return torch.tensor([[c["fx"] * sx, 0.0, c["cx"] * sx],
                                 [0.0, c["fy"] * sy, c["cy"] * sy],
                                 [0.0, 0.0, 1.0]])

        self.viewmats = torch.stack([c2w_to_viewmat(c["c2w"]) for c in train]).to(device)
        self.Ks = torch.stack([K_of(c) for c in train]).to(device)
        poses = json.load(open(os.path.join(root, held["poses"])))["frames"][:T]
        self.heldout_viewmats = torch.stack([c2w_to_viewmat(p["c2w"]) for p in poses]).to(device)
        self.heldout_K = K_of(held).to(device)
        self.heldout_azimuth = [float(p["azimuth_deg"]) for p in poses]

        names = [f"{t:06d}.png" for t in range(T)]
        size = (self.height, self.width)
        resize = (self.width, self.height) != (src_w, src_h)

        rgbs, masks = [], []
        for c in train:
            rgb = _read_stack([os.path.join(root, c["name"], "rgb", n) for n in names], workers, 3)
            mask = _read_stack([os.path.join(root, c["name"], "mask", n) for n in names], workers, 1)
            if resize:
                rgb = _resize(rgb, size, "area").numpy()
                mask = _resize(mask, size, "nearest").numpy()
            rgbs.append(rgb)
            masks.append(mask)
        # [T, C, H, W, 3] / [T, C, H, W]: one timestep is one contiguous block to copy
        pin = str(device).startswith("cuda")  # pinning needs CUDA; it only helps uploads there
        self.train_rgb = torch.from_numpy(np.ascontiguousarray(np.stack(rgbs, 1)))
        self.train_mask = torch.from_numpy(np.ascontiguousarray(np.stack(masks, 1)))
        if pin:
            self.train_rgb = self.train_rgb.pin_memory()
            self.train_mask = self.train_mask.pin_memory()

        held_rgb = _read_stack([os.path.join(root, held["name"], "rgb", n) for n in names], workers, 3)
        if resize:
            held_rgb = _resize(held_rgb, size, "area").numpy()
        self.heldout_rgb = torch.from_numpy(held_rgb)

    @property
    def n_cams(self):
        return len(self.names)

    def nbytes(self):
        return self.train_rgb.numel() + self.train_mask.numel() + self.heldout_rgb.numel()
