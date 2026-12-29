"""Tables from live runs: median and min-max over repetitions, per run group.

Reads the run.json of every run directory given (or found below the given directories)
and groups repetitions: `full-rep0`, `full-rep1`, ... form the group `full`. Prints one
table row per group, as markdown, and writes the same numbers to JSON with --json.

    python -m realtime_training.summarize out/*/live
    python -m realtime_training.summarize out/room/live --json out/summary.json

Cells are `median [min-max]` over the group's repetitions; a group of one shows just the
value. Quality is the held-out camera's mean over the final tenth of the sequence (whole
image, foreground, background). `fg all` is the foreground mean over every processed
timestep where the object is in view, for scenes where it leaves the view before the
final tenth. `SSIM fg all` is the lead measure for tuning (results/README.md). Static references have no timing and leave those cells empty.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics

# (column title, key in run.json, format); summary keys are looked up in run["summary"]
COLUMNS = [
    ("steps", "median_steps", "{:.1f}"),
    ("step ms", "median_step_ms", "{:.2f}"),
    ("processed", "share_processed", "{:.1%}"),
    ("overruns", "overruns", "{:.0f}"),
    ("p99 ms", "p99_total_ms", "{:.1f}"),
    ("PSNR", "final_decile_psnr", "{:.2f}"),
    ("SSIM", "final_decile_ssim", "{:.3f}"),
    ("PSNR fg", "final_decile_psnr_fg", "{:.2f}"),
    ("PSNR bg", "final_decile_psnr_bg", "{:.2f}"),
    ("SSIM fg", "final_decile_ssim_fg", "{:.3f}"),
    ("SSIM bg", "final_decile_ssim_bg", "{:.3f}"),
    ("SSIM fg all", "mean_ssim_fg", "{:.3f}"),
    ("PSNR fg all", "mean_psnr_fg", "{:.2f}"),
    ("mem MiB", "peak_reserved_mib", "{:.0f}"),
]


def find_runs(paths):
    runs = []
    for p in paths:
        if os.path.isfile(os.path.join(p, "run.json")):
            runs.append(p)
        else:
            runs += sorted(os.path.dirname(f) for f in
                           glob.glob(os.path.join(p, "**", "run.json"), recursive=True))
    return runs


def group_name(run_dir):
    parent, name = os.path.split(os.path.normpath(run_dir))
    return os.path.join(parent, re.sub(r"-rep\d+", "", name))


def value(run, key):
    v = run.get("summary", {}).get(key, run.get(key))
    return float(v) if isinstance(v, (int, float)) else float("nan")


def cell(vals, fmt):
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return ""
    if len(vals) == 1:
        return fmt.format(vals[0])
    lo, hi = min(vals), max(vals)
    med = fmt.format(statistics.median(vals))
    return med if fmt.format(lo) == fmt.format(hi) else f"{med} [{fmt.format(lo)}-{fmt.format(hi)}]"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="run directories, or directories to search")
    p.add_argument("--json", default=None, help="also write the numbers to this file")
    args = p.parse_args(argv)

    groups = {}
    for d in find_runs(args.paths):
        if os.path.basename(os.path.normpath(d)) == "profile":
            continue
        groups.setdefault(group_name(d), []).append(json.load(open(os.path.join(d, "run.json"))))
    if not groups:
        raise SystemExit("no run.json found")

    print("| run | reps | " + " | ".join(c[0] for c in COLUMNS) + " |")
    print("|---|---|" + "---|" * len(COLUMNS))
    out = {}
    for name, runs in sorted(groups.items()):
        vals = {key: [value(r, key) for r in runs] for _, key, _ in COLUMNS}
        print(f"| {name} | {len(runs)} | "
              + " | ".join(cell(vals[key], fmt) for _, key, fmt in COLUMNS) + " |")
        out[name] = {"reps": len(runs), **{
            key: {"median": statistics.median(v), "min": min(v), "max": max(v)}
            for key, v in ((k, [x for x in vs if not math.isnan(x)]) for k, vs in vals.items())
            if v}}
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
