"""One table of every live run under results/: results/runs.csv.

Walks results/<experiment>/<scene>/<run>/run.json and writes one row per run: where it
is, its settings and its summary numbers. Never edit runs.csv by hand; rerun this after
adding results. Settings a run predates (older code) stay empty. results/README.md
explains every column.

    python -m realtime_training.collect                 # results/ -> results/runs.csv
    python -m realtime_training.collect results --out results/runs.csv
"""
import argparse
import csv
import glob
import json
import os

# (column, key in run.json); looked up in run["summary"] first, then the top level
SETTINGS = [
    ("variant", "variant"), ("heldout_camera", "heldout_camera"),
    ("width", "width"), ("height", "height"), ("fps", "fps"),
    ("steps_per_frame", "steps_per_frame"),
    ("lr_mult", "lr_mult"), ("lr_decay", "lr_decay"), ("means_lr_mult", "means_lr_mult"),
    ("refine_every", None), ("lambda_depth", "lambda_depth"),
    ("lambda_dssim", "lambda_dssim"),
    ("seed_points", "seed_points"), ("seed_min_px", "seed_min_px"),
    ("seed_max_px", "seed_max_px"), ("seed_alpha", "seed_alpha"),
    ("seed_size_old", "seed_size"), ("carve", "carve"),
    ("init_gaussians", "init_gaussians"), ("git_commit", "git_commit"),
    ("git_dirty", "git_dirty"), ("gpu", "gpu"),
]
RESULTS = [
    "mean_ssim_fg", "mean_psnr_fg", "mean_ssim_bg", "mean_psnr_bg", "mean_ssim",
    "mean_psnr", "final_decile_ssim_fg", "final_decile_psnr_fg", "final_decile_ssim_bg",
    "final_decile_psnr_bg", "final_decile_ssim", "final_decile_psnr",
    "final_decile_fg_timesteps", "median_steps", "median_step_ms", "share_processed",
    "overruns", "p99_total_ms",
]
EXTRA = [("total_seeded", "total_seeded"), ("total_carved", "total_carved"),
         ("peak_reserved_mib", "peak_reserved_mib")]


def get(run, key):
    if key is None:
        return ""
    v = run.get("summary", {}).get(key, run.get(key, ""))
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", nargs="?", default="results")
    p.add_argument("--out", default=None, help="default: <root>/runs.csv")
    args = p.parse_args(argv)
    out = args.out or os.path.join(args.root, "runs.csv")

    rows = []
    for f in sorted(glob.glob(os.path.join(args.root, "**", "run.json"), recursive=True)):
        run = json.load(open(f))
        rel = os.path.relpath(os.path.dirname(f), args.root).split(os.sep)
        experiment = rel[0]
        scene = rel[1] if len(rel) > 2 else ""
        name = "/".join(rel[2:]) if len(rel) > 2 else rel[-1]
        row = {"experiment": experiment, "scene": run.get("scene", scene), "run": name}
        for col, key in SETTINGS:
            if col == "refine_every":
                row[col] = run.get("densification", {}).get("refine_every", "")
            else:
                row[col] = get(run, key)
        for key in RESULTS:
            row[key] = get(run, key)
        for col, key in EXTRA:
            row[col] = get(run, key)
        rows.append(row)
    cols = (["experiment", "scene", "run"] + [c for c, _ in SETTINGS] + RESULTS
            + [c for c, _ in EXTRA])
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} runs to {out}")


if __name__ == "__main__":
    main()
