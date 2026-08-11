#!/usr/bin/env python
"""Paired analysis for inpainted-region segmentation Dice JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


METRICS = (
    "seg_dice_void_32_macro_fg",
    "seg_dice_void_4_macro_fg",
    "seg_accuracy_void_32",
)
STRATA = (
    ("all", lambda size: True),
    ("<10k", lambda size: size < 10_000),
    ("10k--45k", lambda size: 10_000 <= size < 45_000),
    (">=45k", lambda size: size >= 45_000),
    ("45k--90k", lambda size: 45_000 <= size < 90_000),
    (">=90k", lambda size: size >= 90_000),
)


def load_rows(path: Path) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    with path.open() as handle:
        payload = json.load(handle)
    rows = {str(row["case"]): row for row in payload["cases"]}
    if len(rows) != int(payload["n_cases"]):
        raise ValueError(f"{path}: duplicate or missing case rows")
    return payload, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    reference_payload, reference = load_rows(args.reference)
    candidate_payload, candidate = load_rows(args.candidate)
    if set(reference) != set(candidate):
        raise ValueError("reference and candidate case IDs differ")
    case_ids = sorted(reference)
    for case_id in case_ids:
        if int(reference[case_id]["healthy_voxels"]) != int(
            candidate[case_id]["healthy_voxels"]
        ):
            raise ValueError(f"{case_id}: healthy-void sizes differ")

    comparisons: dict[str, object] = {}
    for metric in METRICS:
        metric_rows: dict[str, object] = {}
        for stratum, predicate in STRATA:
            selected = [
                case_id
                for case_id in case_ids
                if predicate(int(reference[case_id]["healthy_voxels"]))
            ]
            if not selected:
                continue
            reference_values = np.asarray(
                [float(reference[case_id][metric]) for case_id in selected],
                dtype=np.float64,
            )
            candidate_values = np.asarray(
                [float(candidate[case_id][metric]) for case_id in selected],
                dtype=np.float64,
            )
            differences = candidate_values - reference_values
            if not (
                np.all(np.isfinite(reference_values))
                and np.all(np.isfinite(candidate_values))
            ):
                raise ValueError(f"{metric}/{stratum}: non-finite value")
            test = wilcoxon(differences, alternative="two-sided")
            metric_rows[stratum] = {
                "n": len(selected),
                "reference_mean": float(reference_values.mean()),
                "candidate_mean": float(candidate_values.mean()),
                "mean_delta": float(differences.mean()),
                "candidate_win_percent": float(100.0 * np.mean(differences > 0)),
                "ties": int(np.sum(differences == 0)),
                "wilcoxon_two_sided_p": float(test.pvalue),
            }
        comparisons[metric] = metric_rows

    output = {
        "schema": "brats_inpainted_region_seg_dice_paired_analysis_v1",
        "reference": {
            "label": reference_payload["label"],
            "path": str(args.reference),
            "checkpoint_sha256": reference_payload["checkpoint_sha256"],
        },
        "candidate": {
            "label": candidate_payload["label"],
            "path": str(args.candidate),
            "checkpoint_sha256": candidate_payload["checkpoint_sha256"],
        },
        "comparisons": comparisons,
    }
    rendered = json.dumps(output, indent=2, sort_keys=True)
    print(rendered)
    if args.out:
        if args.out.exists():
            raise FileExistsError(f"refusing to overwrite {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
