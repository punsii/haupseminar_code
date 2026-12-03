"""Convert a rgbd_synth.py render into the COLMAP text layout the trainers read.

Writing a COLMAP-shaped directory rather than teaching the trainers a second input format
means synthetic and photographed scenes travel the exact same code path through
colmap.load_scene(), so a result difference between them is never a loader difference.

Two things come out better than COLMAP could manage, because the generator knows the truth:

  poses   taken from cameras.json's `c2w` and inverted exactly, so there is no pose error
          to confuse with a reconstruction error.
  points  back-projected from the 16-bit depth plates instead of sparse triangulation.
          Dense and exact, so Gaussian initialization is not the bottleneck.

Output (<out> is what the trainers take as --data):

    <out>/images/<name>.png
    <out>/sparse/{cameras,images,points3D}.txt
"""
import json
import os

import imageio.v3 as iio
import numpy as np


def rotmat_to_quat(R):
    """Rotation matrix -> quaternion (w, x, y, z), COLMAP's order.

    Uses the largest-diagonal branch rather than the naive w-first formula, which loses
    precision or divides by zero when the trace approaches -1.
    """
    m = np.asarray(R, dtype=np.float64)
    t = m.trace()
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                         (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                         (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1.0 - m[0, 0] + m[1, 1] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                         0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = np.sqrt(1.0 - m[0, 0] - m[1, 1] + m[2, 2]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                     (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def backproject(depth_mm, rgb, K, c2w, depth_scale, stride=1, max_depth=None):
    """Depth plate -> world-space points and colours.

    `depth_mm` is uint16 with 0 meaning no surface. Pixel centres sit at +0.5, matching
    the generator and gsplat.
    """
    h, w = depth_mm.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_mm[::stride, ::stride].astype(np.float64) / depth_scale

    valid = z > 0
    if max_depth is not None:
        valid &= z < max_depth
    if not valid.any():
        return np.zeros((0, 3)), np.zeros((0, 3))

    xs, ys, z = xs[valid], ys[valid], z[valid]
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    cam = np.stack([(xs + 0.5 - cx) / fx * z, (ys + 0.5 - cy) / fy * z, z], axis=1)

    c2w = np.asarray(c2w, dtype=np.float64)
    world = cam @ c2w[:3, :3].T + c2w[:3, 3]
    colors = rgb[::stride, ::stride][valid][:, :3].astype(np.float64) / 255
    return world, colors


def export(src, out, image_name="static_rgb.png", depth_name="static_depth.png",
           point_stride=8, max_points=400_000, max_depth=None, link=True, seed=0):
    """Write <out> as a COLMAP text model built from the render in <src>.

    `image_name`/`depth_name` select which plate per camera to use. Defaults take the
    object-free background, which is what static pre-training wants.
    """
    meta = json.load(open(os.path.join(src, "cameras.json")))
    # Only training cameras: a held-out camera must never reach a trainer.
    cams = [c for c in meta["cameras"] if c.get("role", "train") == "train"]
    W, H = meta["width"], meta["height"]
    depth_scale = meta["depth_scale"]

    img_dir = os.path.join(out, "images")
    sparse = os.path.join(out, "sparse")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(sparse, exist_ok=True)

    # Intrinsics are identical for every camera in a given render, so one PINHOLE entry.
    K = cams[0]["K"]
    with open(os.path.join(sparse, "cameras.txt"), "w") as fh:
        fh.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[fx,fy,cx,cy]\n")
        fh.write(f"1 PINHOLE {W} {H} {K[0][0]} {K[1][1]} {K[0][2]} {K[1][2]}\n")

    pts, cols = [], []
    lines = []
    for i, cam in enumerate(cams):
        src_img = os.path.join(src, cam["name"], image_name)
        if not os.path.exists(src_img):
            raise FileNotFoundError(f"{src_img} missing; was rgbd_synth run with this mode?")

        # Names must sort into capture order, which the trainers rely on.
        name = f"{i:05d}.png"
        dst = os.path.join(img_dir, name)
        if os.path.lexists(dst):
            os.remove(dst)
        if link:
            os.symlink(os.path.abspath(src_img), dst)
        else:
            iio.imwrite(dst, iio.imread(src_img))

        # cameras.json stores camera-to-world; COLMAP wants world-to-camera.
        c2w = np.array(cam["c2w"], dtype=np.float64)
        R_w2c = c2w[:3, :3].T
        t_w2c = -R_w2c @ c2w[:3, 3]
        qw, qx, qy, qz = rotmat_to_quat(R_w2c)
        lines.append(f"{i + 1} {qw} {qx} {qy} {qz} "
                     f"{t_w2c[0]} {t_w2c[1]} {t_w2c[2]} 1 {name}")

        depth_path = os.path.join(src, cam["name"], depth_name)
        if os.path.exists(depth_path):
            p, c = backproject(iio.imread(depth_path), iio.imread(src_img),
                               cam["K"], c2w, depth_scale, point_stride, max_depth)
            pts.append(p)
            cols.append(c)

    with open(os.path.join(sparse, "images.txt"), "w") as fh:
        fh.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for line in lines:
            # Second line per image is the 2D keypoint list, which we have none of.
            # colmap.load_scene strides past it, but it must be present.
            fh.write(line + "\n\n")

    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    cols = np.concatenate(cols) if cols else np.zeros((0, 3))
    if len(pts) > max_points:
        keep = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
        pts, cols = pts[keep], cols[keep]

    with open(os.path.join(sparse, "points3D.txt"), "w") as fh:
        fh.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        rgb255 = np.clip(cols * 255, 0, 255).astype(int)
        for j, (p, c) in enumerate(zip(pts, rgb255)):
            fh.write(f"{j + 1} {p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]} 0\n")

    return {"views": len(cams), "points": len(pts), "width": W, "height": H}
