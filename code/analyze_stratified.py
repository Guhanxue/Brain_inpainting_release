"""Paired, void-size-stratified comparison of the seg arms against control.

The arms share initialization, seed and case order, so the correct test is
PAIRED per case. An unpaired comparison on n=250 with per-case SSIM std ~0.12
cannot resolve differences of a few thousandths; the paired difference can.

Reports, per stratum:
  - mean paired difference (seg - control)
  - Wilcoxon signed-rank p (no normality assumption)
  - win rate (fraction of cases where seg beats control)
No claim is made where the stratum is too small; n is always printed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from scipy.stats import wilcoxon
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

# Strata on healthy-void voxel count. The 45k boundary is the training gate,
# so it is the stratum the seg term was actually applied to.
STRATA = [
    ("all", 0, np.inf),
    ("small <10k", 0, 10_000),
    ("mid 10k-45k", 10_000, 45_000),
    ("LARGE >=45k (gated)", 45_000, np.inf),
    ("  of which 45k-90k", 45_000, 90_000),
    ("  of which >=90k", 90_000, np.inf),
]


def load(path):
    with open(path) as handle:
        payload = json.load(handle)
    return {row["case"]: row for row in payload["cases"]}, payload


def compare(control_path, treat_path, metric="ssim"):
    control, cmeta = load(control_path)
    treat, tmeta = load(treat_path)
    shared = sorted(set(control) & set(treat))
    if len(shared) != len(control) or len(shared) != len(treat):
        print(f"  [warn] case sets differ: control={len(control)} treat={len(treat)} shared={len(shared)}")

    voids = np.array([control[c]["healthy_voxels"] for c in shared], dtype=float)
    a = np.array([control[c][metric] for c in shared], dtype=float)
    b = np.array([treat[c][metric] for c in shared], dtype=float)
    diff = b - a

    higher_is_better = metric in ("ssim", "psnr_01")
    print(f"\n  {metric.upper()}  ({tmeta['label']} vs {cmeta['label']}, "
          f"{'higher' if higher_is_better else 'lower'} is better)")
    print(f"  {'stratum':<22} {'n':>4} {'control':>9} {'treat':>9} {'diff':>10} {'win%':>6} {'p':>9}")
    for name, lo, hi in STRATA:
        sel = (voids >= lo) & (voids < hi)
        n = int(sel.sum())
        if n == 0:
            print(f"  {name:<22} {n:>4}    (empty)")
            continue
        d = diff[sel]
        wins = float((d > 0).mean()) if higher_is_better else float((d < 0).mean())
        if HAVE_SCIPY and n >= 6 and np.any(d != 0):
            try:
                p = float(wilcoxon(d).pvalue)
                ptext = f"{p:.2e}"
            except Exception:
                ptext = "n/a"
        else:
            ptext = "n/a"
        print(f"  {name:<22} {n:>4} {a[sel].mean():>9.5f} {b[sel].mean():>9.5f} "
              f"{d.mean():>+10.5f} {100*wins:>5.1f}% {ptext:>9}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--pairs", nargs="+", required=True,
                        help="control_label:treat_label")
    args = parser.parse_args()
    root = Path(args.dir)

    for pair in args.pairs:
        control_label, _, treat_label = pair.partition(":")
        cpath = root / f"percase_{control_label}.json"
        tpath = root / f"percase_{treat_label}.json"
        if not cpath.is_file() or not tpath.is_file():
            print(f"SKIP {pair}: missing {'control' if not cpath.is_file() else 'treat'} file")
            continue
        print("=" * 78)
        print(f"PAIRED COMPARISON: {treat_label} vs {control_label}")
        print("=" * 78)
        for metric in ("ssim", "mse", "psnr_01"):
            compare(cpath, tpath, metric)
        print()


if __name__ == "__main__":
    main()
