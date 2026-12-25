"""End-to-end synthetic experiment setup: generate, render both variants, pre-train.

This is the controlled counterpart to a photographed scene. Everything is known exactly -
camera poses, geometry, and which pixels belong to the moving object - so a bad result is
a problem with our training, not with a reconstruction.

Three stages, matching the experiment design:

  1. Static background from a spiral of viewpoints (--mode static --rig orbit). Many views
     of the unchanging scene, which is what pre-training a Gaussian model needs.
  2. The three fixed training cameras, rendered *with* the dynamic part over time and
     *without* it, plus the panning held-out camera cam3. rgbd_synth emits all of it from
     one pass: cam{i}/rgb/NNNNNN.png has the dynamic part, cam{i}/static_rgb.png is the
     same viewpoint with it removed, cam{i}/mask/ marks its pixels.
  3. Static pre-training on all stage-1 views, via the ordinary offline trainer, scored
     from the held-out camera cam3's 240 poses on the object-free scene (stage 2's
     cam3/static_rgb/). Those poses never enter training or the initial point cloud.

    python -m realtime_training.synthetic --scene room --steps 30000

Output goes to out/synthetic/<scene>/ unless --root is given. Stage 3 writes the
checkpoint live training starts from:

    python -m realtime_training.stream --data out/synthetic/room/render_dynamic \
        --init-from out/synthetic/room/pretrain/splats.pt --variant crop
"""
import argparse
import os
import subprocess
import sys
import time

from . import synth_to_colmap

# Gaussian count of the pre-trained model. The default (gradient-driven) densification
# grew the synthetic scenes to 0.8-1.0 M Gaussians, more than a live step can afford;
# MCMC keeps the model at this fixed budget instead. A live step's cost is mostly per
# Gaussian (profiled on an A100), and 200k still depicts the scenes well.
PRETRAIN_CAP = 200_000
# The generator shades Lambert + ambient, so colour does not depend on the viewing
# direction: degree-1 spherical harmonics lose nothing against 3 and are 4x cheaper.
# (Degree 0 would leave shN an empty tensor, untested with gsplat's optimizers.)
PRETRAIN_SH_DEGREE = 1

GENERATOR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_generator", "rgbd_synth.py",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", choices=("room", "mannequin", "street"), default="room")
    p.add_argument("--root", default=None,
                   help="where every stage writes; defaults to out/synthetic/<scene>")
    p.add_argument("--width", type=int, default=1920,
                   help="render width; training sizes are downscaled from it (--scale)")
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--orbit-views", type=int, default=72,
                   help="static background viewpoints; cost scales with this x resolution")
    p.add_argument("--frames", type=int, default=240, help="timesteps for the dynamic pass")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=0, help="0 = rgbd_synth's default")
    p.add_argument("--point-stride", type=int, default=8,
                   help="depth pixel stride when back-projecting the initial point cloud")
    p.add_argument("--cap-max", type=int, default=PRETRAIN_CAP,
                   help="Gaussian count of the pre-trained model (MCMC cap)")
    p.add_argument("--max-points", type=int, default=0,
                   help="initial point cloud size (random subset); 0 = half of --cap-max. "
                        "Must stay below the cap: MCMC never removes Gaussians")
    p.add_argument("--steps", type=int, default=30_000, help="pre-training steps")
    p.add_argument("--scale", type=float, default=0.5,
                   help="pre-training image downscale (renders stay at --width x --height); "
                        "must match stream.py --scale. 0.5 of 1920x1080 = 960x540")
    p.add_argument("--strategy", choices=("default", "mcmc"), default="mcmc",
                   help="densification; mcmc keeps the model at --cap-max Gaussians")
    p.add_argument("--holdout", type=int, default=0,
                   help="every Nth spiral view excluded from training; 0 = train on all. "
                        "The score that counts comes from cam3's poses instead")
    p.add_argument("--pretrain-dir", default="pretrain",
                   help="checkpoint directory under --root (sweeps use one per setting)")
    p.add_argument("--skip-render", action="store_true", help="reuse renders already in --root")
    p.add_argument("--skip-train", action="store_true", help="generate and convert only")
    args = p.parse_args(argv)
    if args.root is None:
        args.root = os.path.join("out", "synthetic", args.scene)
    if not args.max_points:
        args.max_points = args.cap_max // 2
    return args


def run_generator(out, mode, rig, args, frames=None, orbit_views=None):
    cmd = [
        sys.executable, GENERATOR,
        "--out", out, "--scene", args.scene, "--mode", mode, "--rig", rig,
        "--width", str(args.width), "--height", str(args.height),
        "--fps", str(args.fps),
    ]
    if frames is not None:
        cmd += ["--frames", str(frames)]
    if orbit_views is not None:
        cmd += ["--orbit-views", str(orbit_views)]
    if args.workers:
        cmd += ["--workers", str(args.workers)]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main(argv=None):
    args = parse_args(argv)

    # Fail before ray-casting rather than after: the render can take a long time and
    # training needs a graphics card that the renderer does not.
    if not args.skip_train:
        from .common import require_cuda
        require_cuda()

    static_render = os.path.join(args.root, "render_static")
    dynamic_render = os.path.join(args.root, "render_dynamic")
    static_scene = os.path.join(args.root, "static")
    t0 = time.time()

    # --- 1. static background, many viewpoints
    if not args.skip_render:
        run_generator(static_render, "static", "orbit", args, orbit_views=args.orbit_views)

        # --- 2. the three fixed cameras, with and without the dynamic part, + held-out
        run_generator(dynamic_render, "full", "fixed", args, frames=args.frames)
    else:
        print("--skip-render: reusing existing renders")

    # --- convert the static pass into the layout the trainers already read
    info = synth_to_colmap.export(
        static_render, static_scene,
        point_stride=args.point_stride, max_points=args.max_points,
    )
    print(f"\nstatic scene -> {static_scene}: {info['views']} views at "
          f"{info['width']}x{info['height']}, {info['points']} init points "
          f"| {time.time() - t0:.0f}s elapsed")

    if args.skip_train:
        print("--skip-train: stopping before pre-training")
        return

    # --- 3. static pre-training
    from . import train
    pretrain = os.path.join(args.root, args.pretrain_dir)
    train.main([
        "--data", static_scene,
        "--out", pretrain,
        "--steps", str(args.steps),
        "--scale", str(args.scale),
        "--strategy", args.strategy,
        "--cap-max", str(args.cap_max),
        "--sh-degree", str(PRETRAIN_SH_DEGREE),
        "--holdout", str(args.holdout),
        "--eval-pan", dynamic_render,
    ])

    print(f"\npre-trained checkpoint: {os.path.join(pretrain, 'splats.pt')}")
    print(f"dynamic sequence ready for live training: {dynamic_render}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
