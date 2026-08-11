"""How large a sub-crop does the seg loss need to cover the gated voids?

The seg term is applied only to voids >= --min-void voxels. If the sub-crop
truncates those voids we would be supervising a fraction of exactly the region
we care about, so measure the bounding-box extents before choosing the size.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import winner_repro_data as D

DATA = "/path/to/brats_inpaint/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Training"
MASKS = "/path/to/brats_inpaint/winner_masks_v3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-void", type=int, default=45000)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--out", default="/path/to/runs/void_bbox_stats.json")
    args = parser.parse_args()

    cases = D.list_cases(DATA)
    folds = D.patient_grouped_folds(cases, folds=5, seed=2026)
    train_cases = [c for i, f in enumerate(folds) if i != args.fold for c in f]

    extents = []
    voxels = []
    for case in train_cases:
        archive = D.mask_archive_path(MASKS, case)
        if not archive.is_file():
            continue
        for index in range(D.MASKS_PER_CASE):
            mask = D.load_mask_archive(archive, index)
            count = int(mask.sum())
            if count < args.min_void:
                continue
            points = np.where(mask > 0)
            extents.append([int(points[a].max() - points[a].min() + 1) for a in range(3)])
            voxels.append(count)

    extents = np.asarray(extents, dtype=np.int64)
    report = {
        "min_void": args.min_void,
        "n_gated_samples": int(extents.shape[0]),
        "n_train_samples": len(train_cases) * D.MASKS_PER_CASE,
        "gated_fraction": float(extents.shape[0] / (len(train_cases) * D.MASKS_PER_CASE)),
        "voxels": {
            "median": float(np.median(voxels)), "p90": float(np.percentile(voxels, 90)),
            "max": float(np.max(voxels)),
        },
    }
    for axis, name in enumerate(("x", "y", "z")):
        column = extents[:, axis]
        report[f"extent_{name}"] = {
            "median": float(np.median(column)), "p90": float(np.percentile(column, 90)),
            "p99": float(np.percentile(column, 99)), "max": int(column.max()),
        }
    # coverage a candidate fixed crop would achieve, by bbox containment
    for crop in ((128, 128, 96), (160, 160, 112), (192, 192, 128), (208, 208, 144)):
        fits = np.all(extents <= np.asarray(crop), axis=1)
        report[f"bbox_fits_{crop[0]}x{crop[1]}x{crop[2]}"] = float(fits.mean())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
