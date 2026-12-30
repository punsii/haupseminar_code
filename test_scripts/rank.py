"""Rank settings of a tuning grid by mean foreground SSIM over all scenes.

Reads <root>/<scene>/<setting>-rep<k>/run.json. A setting counts only if every scene has
at least one run. Score of a setting = mean over scenes of (mean over its repetitions of
mean_ssim_fg). Used by test_scripts/grid_seed.sh.

    python test_scripts/rank.py out/grid --top 3          # print the 3 best settings
    python test_scripts/rank.py out/grid --env best.env   # write the best one as KEY=value
    python test_scripts/rank.py out/grid --table          # markdown table of all settings
"""
import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict


def load(root):
    runs = defaultdict(lambda: defaultdict(list))  # setting -> scene -> [summary]
    for f in glob.glob(os.path.join(root, "*", "*", "run.json")):
        d = os.path.dirname(f)
        name, scene = os.path.basename(d), os.path.basename(os.path.dirname(d))
        m = re.fullmatch(r"(.*)-rep\d+", name)
        if not m:
            continue
        s = json.load(open(f)).get("summary", {})
        if s.get("mean_ssim_fg") is not None:
            runs[m.group(1)][scene].append(s)
    scenes = sorted({sc for per in runs.values() for sc in per})
    return runs, scenes


def mean_of(rs, key):
    vals = [r[key] for r in rs if r.get(key) is not None]
    return statistics.mean(vals) if vals else float("nan")


def ranking(runs, scenes):
    rows = []
    for setting, per in runs.items():
        if any(sc not in per for sc in scenes):
            continue
        score = statistics.mean(mean_of(per[sc], "mean_ssim_fg") for sc in scenes)
        rows.append((score, setting, per))
    rows.sort(key=lambda r: -r[0])
    return rows


def parse(setting):  # "lr1-n1500-a3-dep0" -> {"LR": "1", ...}
    keys = {"lr": "LR", "n": "N", "a": "A", "dep": "DEPTH"}
    out = {}
    for part in setting.split("-"):
        m = re.fullmatch(r"([a-z]+)(.*)", part)
        if m and m.group(1) in keys:
            out[keys[m.group(1)]] = m.group(2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--top", type=int, default=0)
    p.add_argument("--env", default=None)
    p.add_argument("--table", action="store_true")
    a = p.parse_args()
    runs, scenes = load(a.root)
    rows = ranking(runs, scenes)
    if not rows:
        raise SystemExit(f"no complete settings under {a.root}")
    if a.top:
        for _, setting, _ in rows[:a.top]:
            print(setting)
    if a.env:
        score, setting, per = rows[0]
        with open(a.env, "w") as fh:
            fh.write(f"# best setting of {a.root}: mean SSIM fg {score:.4f} over "
                     f"{', '.join(scenes)}\n")
            fh.write(f"SETTING={setting}\n")
            for k, v in parse(setting).items():
                fh.write(f"{k}={v}\n")
        print(f"best: {setting} (mean SSIM fg {score:.4f}) -> {a.env}")
    if a.table:
        head = "| rank | setting | score | " + " | ".join(
            f"{sc}: reps, SSIM fg, PSNR fg, PSNR bg, steps" for sc in scenes) + " |"
        print(head)
        print("|" + "---|" * (3 + len(scenes)))
        for i, (score, setting, per) in enumerate(rows, 1):
            cells = []
            for sc in scenes:
                rs = per[sc]
                cells.append(f"{len(rs)}, {mean_of(rs, 'mean_ssim_fg'):.3f}, "
                             f"{mean_of(rs, 'mean_psnr_fg'):.1f}, "
                             f"{mean_of(rs, 'mean_psnr_bg'):.1f}, "
                             f"{mean_of(rs, 'median_steps'):.1f}")
            print(f"| {i} | {setting} | {score:.4f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
