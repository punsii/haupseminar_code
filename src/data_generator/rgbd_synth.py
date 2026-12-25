#!/usr/bin/env python3
"""
rgbd_synth.py - synthetic multi-view RGB-D sequence generator (Python stdlib only).

Scenes live in scenes.py (--scene room | mannequin | street). All scenes share one rig:
three fixed training cameras at azimuth 0/120/240 deg, 2.6 m from the centre, 1.6 m
high, plus (in full/object mode) two panning cameras that are never trained on: `cam3`
(held-out, reported) pans 30 -> 150 deg at 2.6 m, 2.0 m high, and `cam4` (tuning only)
pans 270 -> 150 deg at 2.6 m, 1.2 m high, over the sequence. Every camera renders the
same timestamp t = frame / fps.

Output (per camera i):
    out/cam{i}/rgb/000000.png      8-bit RGB
    out/cam{i}/depth/000000.png    16-bit z-depth in mm (0 = no surface)
    out/cam{i}/mask/000000.png     8-bit, 255 where the dynamic part is visible
    out/cam{i}/static_*.png        background plate without the dynamic part (fixed cameras)
    out/cam{3,4}/static_rgb/000000.png  panning cameras: background without the dynamic part
    out/cam{3,4}/poses.json        panning camera pose per frame
    out/cameras.json               intrinsics K, camera-to-world c2w, roles, fps, conventions

Conventions: world z-up, metres, floor at z = 0. Cameras use OpenCV axes
(x right, y down, z forward). Pixel (u, v) is sampled at (u + 0.5, v + 0.5).

Usage:
    python rgbd_synth.py                                  # room, 240 frames @ 30 fps, 960x540
    python rgbd_synth.py --scene street                   # another scene
    python rgbd_synth.py --mode object                    # dynamic part only (black bg, depth 0)
    python rgbd_synth.py --mode static --rig orbit        # background only, seen from a spiral
    python rgbd_synth.py --width 320 --height 180 --frames 15   # quick preview
    python rgbd_synth.py --video                          # also encode videos (needs ffmpeg on PATH)

For the fixed cameras, the static part is ray-cast once per camera; per frame only the
pixels covered by the dynamic part's projected bounding boxes are ray-cast and
z-composited on top. There are no shadows, so the cached background stays exact. The
panning cameras move, so they have no cached background: every one of their frames is a full
ray-cast, which makes them the most expensive part of a render.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import CENTER, EPS, INF, SCENES, cross, dot, norm, sub  # noqa: E402

# ----------------------------------------------------------------------------- config
# Shared by every scene.
# Training cameras: (azimuth [deg], horizontal distance to CENTER [m], height [m])
CAMERAS = [(0.0, 2.6, 1.6), (120.0, 2.6, 1.6), (240.0, 2.6, 1.6)]
# Panning cameras that are never trained on. Each pans at constant speed from az0 to az1
# over the sequence. Neither shares a height with the training cameras (1.6 m), so
# neither ever coincides with one, and both stay inside the static spiral's height range
# (0.96-2.24 m).
#   cam3  role "heldout": the reported evaluation camera.
#   cam4  role "tuning": only for choosing hyperparameters, never reported. It runs the
#         other way, lower, over the other side of the rig, so tuning never sees cam3's
#         views.
HELDOUT = [
    {"role": "heldout", "az0": 30.0, "az1": 150.0, "dist": 2.6, "height": 2.0},
    {"role": "tuning", "az0": 270.0, "az1": 150.0, "dist": 2.6, "height": 1.2},
]
HFOV_DEG = 70.0
AMBIENT, DIFFUSE = 0.35, 1.0
DEPTH_SCALE = 1000.0  # depth png value per metre (-> mm)
BAND = 16  # image rows per task for the static render


# ----------------------------------------------------------------------------- cameras
def camera_specs(rig, orbit_views):
    """(azimuth, horizontal distance, height) per camera.

    fixed  the three training viewpoints in CAMERAS; the setup the dynamic sequence uses.
    orbit  `orbit_views` azimuths around the centre at CAMERAS[0]'s distance, with the
           height swung sinusoidally through two cycles. A flat ring gives almost no
           vertical parallax, which reconstructs badly; the swing makes it a spiral.
    """
    if rig == "fixed":
        return list(CAMERAS)
    if rig != "orbit":
        raise ValueError(f"unknown rig {rig!r}")
    _, dist, height = CAMERAS[0]
    return [(360.0 * i / orbit_views, dist,
             height * (1.0 + 0.4 * math.sin(4.0 * math.pi * i / orbit_views)))
            for i in range(orbit_views)]


def heldout_azimuth(h, frame, frames):
    """azimuth(t) = az0 + (az1 - az0) * t / (frames - 1), in degrees."""
    return h["az0"] + (h["az1"] - h["az0"]) * frame / max(1, frames - 1)


def make_camera(W, H, az, dist, height):
    f = 0.5 * W / math.tan(math.radians(HFOV_DEG) / 2.0)
    a = math.radians(az)
    C = (CENTER[0] + dist * math.cos(a), CENTER[1] + dist * math.sin(a), height)
    fwd = norm(sub(CENTER, C))
    right = norm(cross(fwd, (0.0, 0.0, 1.0)))
    down = cross(fwd, right)
    return {"C": C, "right": right, "down": down, "fwd": fwd, "az": az,
            "fx": f, "fy": f, "cx": W / 2.0, "cy": H / 2.0}


def make_cameras(W, H, rig="fixed", orbit_views=72):
    return [make_camera(W, H, az, dist, height) for az, dist, height in camera_specs(rig, orbit_views)]


def make_heldout(W, H, frames):
    """Per panning camera in HELDOUT: its camera at every frame."""
    return [[make_camera(W, H, heldout_azimuth(h, f, frames), h["dist"], h["height"])
             for f in range(frames)] for h in HELDOUT]


def c2w(cam):
    r, d, f, C = cam["right"], cam["down"], cam["fwd"], cam["C"]
    return [[r[0], d[0], f[0], C[0]], [r[1], d[1], f[1], C[1]],
            [r[2], d[2], f[2], C[2]], [0.0, 0.0, 0.0, 1.0]]


def intrinsics(cam):
    return [[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]]


def screen_bbox(cam, lo, hi, W, H):
    """Pixel range (u0, u1, v0, v1) an AABB can cover, None if not visible."""
    C, r, dn, f = cam["C"], cam["right"], cam["down"], cam["fwd"]
    us, vs, behind = [], [], 0
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                q = (x - C[0], y - C[1], z - C[2])
                zc = dot(q, f)
                if zc <= EPS:
                    behind += 1
                    continue
                us.append(cam["fx"] * dot(q, r) / zc + cam["cx"])
                vs.append(cam["fy"] * dot(q, dn) / zc + cam["cy"])
    if behind == 8:
        return None
    if behind:
        return (0, W, 0, H)  # straddles the camera plane: no culling
    u0, u1 = max(0, int(min(us)) - 1), min(W, int(max(us)) + 2)
    v0, v1 = max(0, int(min(vs)) - 1), min(H, int(max(vs)) + 2)
    return (u0, u1, v0, v1) if u0 < u1 and v0 < v1 else None


def cull(prims, cam, W, H):
    out = []
    for pr in prims:
        box = screen_bbox(cam, *pr.bounds(), W, H)
        if box:
            out.append((pr,) + box)
    return out


# ----------------------------------------------------------------------------- rendering
def row_hits(cam, culled, v):
    """Ray-cast image row v -> [(u, t, prim, ray)]; t is z-depth in metres because the
    ray's camera-z component is 1."""
    active = [(pr, u0, u1) for pr, u0, u1, v0, v1 in culled if v0 <= v < v1]
    if not active:
        return []
    C, r, f, dn = cam["C"], cam["right"], cam["fwd"], cam["down"]
    yc = (v + 0.5 - cam["cy"]) / cam["fy"]
    bx, by, bz = f[0] + dn[0] * yc, f[1] + dn[1] * yc, f[2] + dn[2] * yc
    fx, cx = cam["fx"], cam["cx"]
    hits = []
    for u in range(min(a[1] for a in active), max(a[2] for a in active)):
        xc = (u + 0.5 - cx) / fx
        ray = (bx + r[0] * xc, by + r[1] * xc, bz + r[2] * xc)
        tb, pb = INF, None
        for pr, u0, u1 in active:
            if u0 <= u < u1:
                t = pr.hit(C, ray)
                if t < tb:
                    tb, pb = t, pr
        if pb is not None:
            hits.append((u, tb, pb, ray))
    return hits


def shade(prim, C, ray, t, light):
    """Lambert + ambient, single point light, no shadows -> (r, g, b) bytes."""
    p = (C[0] + ray[0] * t, C[1] + ray[1] * t, C[2] + ray[2] * t)
    n, (r, g, b) = prim.surface(p)
    lx, ly, lz = light[0] - p[0], light[1] - p[1], light[2] - p[2]
    d2 = lx * lx + ly * ly + lz * lz
    ndl = (n[0] * lx + n[1] * ly + n[2] * lz) / math.sqrt(d2)
    k = 255.0 * (AMBIENT + (DIFFUSE * ndl / (1.0 + 0.08 * d2) if ndl > 0.0 else 0.0))
    return (min(255, int(r * k)), min(255, int(g * k)), min(255, int(b * k)))


def to_mm(t):
    return min(65535, int(t * DEPTH_SCALE + 0.5))


# Per-worker state, set by init_worker. It holds the scene *name*, so every worker
# process builds the same scene as the parent, whatever the start method.
G = {}


def init_worker(cfg, static):
    G.update(cfg)
    G["static"] = static


def cast_static(cam, scene, W, H, v0, v1):
    """Static part for rows v0..v1 -> (rgb bytearray, depth array)."""
    culled = cull(scene.static(), cam, W, H)
    rgb = bytearray(3 * W * (v1 - v0))
    dep = array("H", bytes(2 * W * (v1 - v0)))
    for v in range(v0, v1):
        row = (v - v0) * W
        for u, t, pr, ray in row_hits(cam, culled, v):
            i = row + u
            rgb[3 * i:3 * i + 3] = shade(pr, cam["C"], ray, t, scene.light)
            dep[i] = to_mm(t)
    return rgb, dep


def render_static_band(task):
    ci, v0, v1 = task
    rgb, dep = cast_static(G["cams"][ci], SCENES[G["scene"]], G["W"], G["H"], v0, v1)
    return ci, v0, bytes(rgb), dep.tobytes()


def render_frame(task):
    """One camera at one frame. ci < len(cams): a fixed training camera; ci >= len(cams):
    panning camera ci - len(cams) at its pose for this frame. In full mode a panning
    camera also writes its background without the dynamic part, static_rgb/NNNNNN.png,
    for scoring the static model from the same poses."""
    f, ci = task
    W, H = G["W"], G["H"]
    scene = SCENES[G["scene"]]
    if ci < len(G["cams"]):
        cam = G["cams"][ci]
        if G["full"]:  # start from the cached background
            rgb = bytearray(G["static"][ci][0])
            dep = array("H", G["static"][ci][1])
        else:  # object mode: black background, invalid depth
            rgb = bytearray(3 * W * H)
            dep = array("H", bytes(2 * W * H))
    else:
        cam = G["heldout"][ci - len(G["cams"])][f]
        if G["full"]:  # moving camera: no cached background, cast it for this pose
            rgb, dep = cast_static(cam, scene, W, H, 0, H)
            write_png(os.path.join(G["out"], f"cam{ci}", "static_rgb", f"{f:06d}.png"),
                      rgb, W, H, 3)
        else:
            rgb = bytearray(3 * W * H)
            dep = array("H", bytes(2 * W * H))

    mask = bytearray(W * H)
    culled = cull(scene.dynamic(f / G["fps"]), cam, W, H)
    if culled:
        for v in range(min(c[3] for c in culled), max(c[4] for c in culled)):
            for u, t, pr, ray in row_hits(cam, culled, v):
                i = v * W + u
                mm = to_mm(t)
                if dep[i] and dep[i] <= mm:  # static geometry in front
                    continue
                rgb[3 * i:3 * i + 3] = shade(pr, cam["C"], ray, t, scene.light)
                dep[i] = mm
                mask[i] = 255
    d, name = os.path.join(G["out"], f"cam{ci}"), f"{f:06d}.png"
    write_png(os.path.join(d, "rgb", name), rgb, W, H, 3)
    write_depth_png(os.path.join(d, "depth", name), dep, W, H)
    write_png(os.path.join(d, "mask", name), mask, W, H, 1)
    return f, ci


# ----------------------------------------------------------------------------- output
def write_png(path, data, w, h, channels, bit_depth=8):
    stride = w * channels * bit_depth // 8
    mv = memoryview(data)
    raw = b"".join(b"\x00" + mv[y * stride:(y + 1) * stride] for y in range(h))

    def chunk(tag, body):
        crc = zlib.crc32(body, zlib.crc32(tag))
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    colour_type = {1: 0, 3: 2}[channels]
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n"
                 + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bit_depth, colour_type, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6))
                 + chunk(b"IEND", b""))


def write_depth_png(path, dep, w, h):
    if sys.byteorder == "little":  # PNG stores 16-bit samples big-endian
        dep = array("H", dep.tobytes())
        dep.byteswap()
    write_png(path, dep.tobytes(), w, h, 1, 16)


def write_meta(out, cams, heldout, args):
    W, H = args.width, args.height
    meta = {
        "scene": args.scene,
        "width": W, "height": H, "fps": args.fps, "mode": args.mode,
        "num_frames": 0 if args.mode == "static" else args.frames,
        "rig": args.rig, "orbit_views": args.orbit_views,
        "depth_scale": DEPTH_SCALE,
        "depth": "uint16 png, z-depth along the optical axis, metres = value / depth_scale, 0 = invalid",
        "world": "right-handed, z-up, metres, floor at z=0",
        "camera_convention": "OpenCV (x right, y down, z forward); c2w = camera-to-world",
        "pixel_center_offset": 0.5,
        "object_center": CENTER,
        "cameras": [],
    }
    for i, c in enumerate(cams):
        meta["cameras"].append({
            "name": f"cam{i}", "role": "train",
            "fx": c["fx"], "fy": c["fy"], "cx": c["cx"], "cy": c["cy"],
            "K": intrinsics(c), "c2w": c2w(c),
        })
    for k, (spec, frames) in enumerate(zip(HELDOUT, heldout)):
        c = frames[0]
        name = f"cam{len(cams) + k}"
        meta["cameras"].append({
            "name": name, "role": spec["role"], "pan": dict(spec),
            "fx": c["fx"], "fy": c["fy"], "cx": c["cx"], "cy": c["cy"],
            "K": intrinsics(c), "c2w": c2w(c),  # frame 0; per-frame poses in poses.json
            "poses": f"{name}/poses.json",
        })
        with open(os.path.join(out, name, "poses.json"), "w") as fh:
            json.dump({"frames": [{"frame": f, "azimuth_deg": hc["az"], "c2w": c2w(hc)}
                                  for f, hc in enumerate(frames)]}, fh, indent=1)
    with open(os.path.join(out, "cameras.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


def encode_videos(out, n_cams, fps):
    ff = shutil.which("ffmpeg")
    if not ff:
        print("ffmpeg not found on PATH, skipping videos", file=sys.stderr)
        return
    jobs = (("rgb", "mp4", ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]),
            ("depth", "mkv", ["-c:v", "ffv1"]),  # lossless, keeps 16 bit
            ("mask", "mkv", ["-c:v", "ffv1"]))
    for ci in range(n_cams):
        for kind, ext, codec in jobs:
            src = os.path.join(out, f"cam{ci}", kind, "%06d.png")
            dst = os.path.join(out, f"cam{ci}_{kind}.{ext}")
            subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", src,
                            *codec, dst], check=True)


def progress(label, k, n, t0):
    el = time.time() - t0
    print(f"\r{label}: {k}/{n}  {el:.0f}s elapsed, ~{el / k * (n - k):.0f}s left   ",
          end="\n" if k == n else "", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=sorted(SCENES), default="room")
    ap.add_argument("--mode", choices=("full", "object", "static"), default="full",
                    help="full: scene with the dynamic part; object: only the dynamic "
                         "part on black; static: only the background plates, no frames")
    ap.add_argument("--rig", choices=("fixed", "orbit"), default="fixed",
                    help="fixed: the three training cameras (+ the held-out camera unless "
                         "--mode static); orbit: a spiral around the centre")
    ap.add_argument("--orbit-views", type=int, default=72, help="camera count for --rig orbit")
    ap.add_argument("--no-heldout", action="store_true",
                    help="skip the panning cameras (cam3 held-out, cam4 tuning)")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--out", default="rgbd_out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--video", action="store_true", help="also encode videos with ffmpeg")
    args = ap.parse_args()

    W, H = args.width, args.height
    cams = make_cameras(W, H, args.rig, args.orbit_views)
    with_heldout = args.rig == "fixed" and args.mode != "static" and not args.no_heldout
    heldout = make_heldout(W, H, args.frames) if with_heldout else []
    n_out = len(cams) + len(heldout)
    for ci in range(n_out):
        os.makedirs(os.path.join(args.out, f"cam{ci}"), exist_ok=True)
        if args.mode != "static":
            kinds = ["rgb", "depth", "mask"]
            if ci >= len(cams) and args.mode == "full":
                kinds.append("static_rgb")
            for kind in kinds:
                os.makedirs(os.path.join(args.out, f"cam{ci}", kind), exist_ok=True)
    write_meta(args.out, cams, heldout, args)
    cfg = {"W": W, "H": H, "fps": args.fps, "out": args.out, "cams": cams,
           "heldout": heldout, "scene": args.scene, "full": args.mode == "full"}
    t0 = time.time()

    static = None
    if args.mode in ("full", "static"):
        rgbs = [bytearray(3 * W * H) for _ in cams]
        deps = [bytearray(2 * W * H) for _ in cams]
        tasks = [(ci, v, min(v + BAND, H)) for ci in range(len(cams)) for v in range(0, H, BAND)]
        with mp.Pool(args.workers, init_worker, (cfg, None)) as pool:
            for k, (ci, v0, rgb, dep) in enumerate(pool.imap_unordered(render_static_band, tasks), 1):
                rgbs[ci][3 * W * v0:3 * W * v0 + len(rgb)] = rgb
                deps[ci][2 * W * v0:2 * W * v0 + len(dep)] = dep
                progress("static background", k, len(tasks), t0)
        static = [(bytes(r), bytes(d)) for r, d in zip(rgbs, deps)]
        for ci, (r, d) in enumerate(static):
            write_png(os.path.join(args.out, f"cam{ci}", "static_rgb.png"), r, W, H, 3)
            write_depth_png(os.path.join(args.out, f"cam{ci}", "static_depth.png"), array("H", d), W, H)

    if args.mode != "static":
        t1 = time.time()
        # Held-out frames first: each is a full ray-cast, so starting them early keeps
        # the pool busy to the end instead of finishing on a few long tasks.
        tasks = [(f, len(cams) + k) for k in range(len(heldout)) for f in range(args.frames)]
        tasks += [(f, ci) for f in range(args.frames) for ci in range(len(cams))]
        with mp.Pool(args.workers, init_worker, (cfg, static)) as pool:
            for k, _ in enumerate(pool.imap_unordered(render_frame, tasks), 1):
                progress("frames", k, len(tasks), t1)

    if args.video and args.mode != "static":
        encode_videos(args.out, n_out, args.fps)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
