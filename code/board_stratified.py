"""Where did the training-duration gain come from, on OFFICIAL board data?

Paired per-case comparison of two Synapse-scored submissions over the same 219
validation cases, stratified by fill-mask size.

  e34   -> submission 9773431, board SSIM 0.79055
  e124  -> submission 9774020, board SSIM 0.81092

Caveat stated explicitly: validation cases ship only `-t1n-voided` and `-mask`.
`mask-healthy` is withheld ground truth, so we stratify by the FULL fill mask
(healthy union tumour), not by the healthy void the metric is computed on. The
two are correlated but not identical, and the axis is labelled accordingly.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import nibabel as nib

try:
    from scipy.stats import wilcoxon
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

VAL = Path("/path/to/brats_eval/data_recovery/"
           "ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Validation")
BOARD = Path("/path/to/brats_eval/board_breakdown")
OUT = Path("/path/to/brats_eval/board_breakdown/stratified_report.json")

RUNS = {"e34": "e34_9773431", "e124": "ctrl_e124_9774020"}


def load_scores(folder):
    rows = {}
    with open(BOARD / folder / "all_scores.csv") as handle:
        for row in csv.DictReader(handle):
            cid = (row.get("") or "").strip()
            if not cid.startswith("BraTS-GLI-"):
                continue
            try:
                rows[cid] = {k: float(row[k]) for k in ("ssim", "mse", "psnr_01")}
            except (TypeError, ValueError):
                continue
    return rows


def main():
    scores = {k: load_scores(v) for k, v in RUNS.items()}
    shared = sorted(set(scores["e34"]) & set(scores["e124"]))
    print(f"cases: e34={len(scores['e34'])} e124={len(scores['e124'])} shared={len(shared)}")
    if not shared:
        raise RuntimeError("no shared cases; check CSV parsing")

    mask_voxels = {}
    for cid in shared:
        path = VAL / cid / f"{cid}-mask.nii.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        mask_voxels[cid] = int((nib.load(str(path)).get_fdata() > 0).sum())

    sizes = np.array([mask_voxels[c] for c in shared], dtype=float)
    a = np.array([scores["e34"][c]["ssim"] for c in shared])
    b = np.array([scores["e124"][c]["ssim"] for c in shared])
    diff = b - a

    print(f"\nfill-mask voxels: median={np.median(sizes):.0f} "
          f"p25={np.percentile(sizes,25):.0f} p75={np.percentile(sizes,75):.0f} "
          f"min={sizes.min():.0f} max={sizes.max():.0f}")
    print(f"board SSIM: e34={a.mean():.5f}  e124={b.mean():.5f}  gain={diff.mean():+.5f}")

    # quartiles of fill-mask size, so strata are balanced on official data
    edges = [sizes.min() - 1] + [np.percentile(sizes, q) for q in (25, 50, 75)] + [sizes.max() + 1]
    labels = ["Q1 smallest", "Q2", "Q3", "Q4 largest"]

    report = {
        "n_cases": len(shared),
        "board_ssim_e34": float(a.mean()),
        "board_ssim_e124": float(b.mean()),
        "board_gain": float(diff.mean()),
        "strata": [],
    }
    print(f"\n{'stratum':<14} {'n':>4} {'mask vox range':>22} {'e34':>9} {'e124':>9} {'gain':>10} {'win%':>6} {'p':>9}")
    for i, label in enumerate(labels):
        sel = (sizes > edges[i]) & (sizes <= edges[i + 1])
        n = int(sel.sum())
        if n == 0:
            continue
        d = diff[sel]
        wins = float((d > 0).mean())
        if HAVE_SCIPY and n >= 6 and np.any(d != 0):
            try:
                p = f"{float(wilcoxon(d).pvalue):.2e}"
            except Exception:
                p = "n/a"
        else:
            p = "n/a"
        rng = f"{int(edges[i]+1):,}-{int(edges[i+1]):,}"
        print(f"{label:<14} {n:>4} {rng:>22} {a[sel].mean():>9.5f} {b[sel].mean():>9.5f} "
              f"{d.mean():>+10.5f} {100*wins:>5.1f}% {p:>9}")
        report["strata"].append({
            "label": label, "n": n, "mask_voxels_lo": float(edges[i] + 1),
            "mask_voxels_hi": float(edges[i + 1]), "ssim_e34": float(a[sel].mean()),
            "ssim_e124": float(b[sel].mean()), "gain": float(d.mean()),
            "win_rate": wins, "p": p,
        })

    # correlation between difficulty and gain
    if HAVE_SCIPY:
        from scipy.stats import spearmanr
        rho_diff, p_diff = spearmanr(sizes, diff)
        rho_hard, p_hard = spearmanr(sizes, a)
        print(f"\nSpearman(mask size, e34 SSIM)  = {rho_hard:+.3f} (p={p_hard:.2e})  "
              f"-> larger masks are harder")
        print(f"Spearman(mask size, gain)      = {rho_diff:+.3f} (p={p_diff:.2e})  "
              f"-> where the gain concentrates")
        report["spearman_size_vs_difficulty"] = [float(rho_hard), float(p_hard)]
        report["spearman_size_vs_gain"] = [float(rho_diff), float(p_diff)]

    OUT.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
