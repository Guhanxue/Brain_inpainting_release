#!/usr/bin/env python3
"""Verify a provenance-bound inference directory and create a flat Synapse ZIP."""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np

import winner_inference_provenance as P
import winner_repro_data as D


def validation_cases(root: str) -> dict[str, tuple[str, str]]:
    cases: dict[str, tuple[str, str]] = {}
    pattern = os.path.join(os.path.realpath(root), "**", "*-t1n-voided.nii.gz")
    for raw_voided in sorted(glob.glob(pattern, recursive=True)):
        voided = os.path.realpath(raw_voided)
        case_id = Path(voided).name.removesuffix("-t1n-voided.nii.gz")
        mask = os.path.realpath(str(Path(voided).with_name(f"{case_id}-mask.nii.gz")))
        if not os.path.isfile(mask):
            raise FileNotFoundError(mask)
        if case_id in cases:
            raise ValueError(f"duplicate validation case: {case_id}")
        cases[case_id] = (voided, mask)
    if len(cases) != P.EXPECTED_CASES:
        raise ValueError(f"expected {P.EXPECTED_CASES} validation cases, found {len(cases)}")
    return cases


def prediction_cases(root: Path) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for raw_path in sorted(root.glob("*-t1n-inference.nii.gz")):
        path = os.path.realpath(raw_path)
        case_id = Path(path).name.removesuffix("-t1n-inference.nii.gz")
        if case_id in predictions:
            raise ValueError(f"duplicate prediction case: {case_id}")
        predictions[case_id] = path
    if len(predictions) != P.EXPECTED_CASES:
        raise ValueError(f"expected {P.EXPECTED_CASES} predictions, found {len(predictions)}")
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    predictions_root = Path(args.predictions).resolve(strict=True)
    archive = Path(args.output).resolve()
    package_manifest = archive.with_suffix(archive.suffix + ".json")
    if archive.exists() or package_manifest.exists():
        raise FileExistsError("refusing to overwrite an existing archive or package manifest")
    run_marker = predictions_root / P.RUN_MARKER
    if run_marker.exists():
        raise RuntimeError(f"inference run marker is still present: {run_marker}")

    supplied = validation_cases(args.data)
    expected_ids = P.require_unique_case_ids(supplied, "validation inputs")
    predictions = prediction_cases(predictions_root)
    if set(predictions) != set(supplied):
        raise ValueError("prediction case IDs differ from validation inputs")
    case_files = {
        case_id: {
            "voided_path": supplied[case_id][0],
            "mask_path": supplied[case_id][1],
            "output_path": predictions[case_id],
        }
        for case_id in expected_ids
    }

    inference_manifest_path = predictions_root / "inference_manifest.json"
    if not inference_manifest_path.is_file():
        raise FileNotFoundError(inference_manifest_path)
    inference_manifest_sha256 = P.streamed_sha256(inference_manifest_path)
    with open(inference_manifest_path, encoding="ascii") as handle:
        inference_manifest = json.load(handle)
    contract = inference_manifest.get("contract") if isinstance(inference_manifest, dict) else None
    if not isinstance(contract, dict) or not contract:
        raise ValueError("inference manifest has no contract")
    checkpoint_records = P.validate_manifest(
        inference_manifest,
        contract,
        D.SCHEMA,
        expected_ids,
        case_files,
        verify_case_files=True,
        verify_checkpoint_files=True,
    )

    coverage: list[int] = []
    for index, case_id in enumerate(expected_ids, 1):
        voided_path, mask_path = supplied[case_id]
        output_path = predictions[case_id]
        prediction_image = nib.load(output_path)
        voided_image = nib.load(voided_path)
        prediction = prediction_image.get_fdata(dtype=np.float32)
        voided = voided_image.get_fdata(dtype=np.float32)
        mask = nib.load(mask_path).get_fdata() > 0
        if prediction.shape != D.VOLUME_SHAPE or voided.shape != D.VOLUME_SHAPE or mask.shape != D.VOLUME_SHAPE:
            raise ValueError(f"{case_id}: unexpected NIfTI shape")
        if not np.isfinite(prediction).all():
            raise ValueError(f"{case_id}: prediction contains non-finite values")
        np.testing.assert_allclose(prediction_image.affine, voided_image.affine, atol=1e-5, rtol=0)
        if not np.array_equal(prediction[~mask], voided[~mask]):
            raise ValueError(f"{case_id}: prediction changed voxels outside supplied mask")
        coverage.append(int(mask.sum()))
        if index % 25 == 0 or index == len(expected_ids):
            print(f"[validate] {index}/{len(expected_ids)}", flush=True)

    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_name(f".{archive.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_STORED) as bundle:
            for case_id in expected_ids:
                path = Path(predictions[case_id])
                bundle.write(path, arcname=path.name)
        with zipfile.ZipFile(temporary, "r") as bundle:
            expected_names = [Path(predictions[case_id]).name for case_id in expected_ids]
            if bundle.namelist() != expected_names or bundle.testzip() is not None:
                raise RuntimeError("temporary submission ZIP failed member or integrity validation")
        os.link(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)

    try:
        P.verify_zip_case_outputs(archive, inference_manifest["cases"])
        if P.streamed_sha256(inference_manifest_path) != inference_manifest_sha256:
            raise RuntimeError("inference manifest changed during packaging")
    except Exception:
        archive.unlink(missing_ok=True)
        raise

    P.write_json_atomic(
        package_manifest,
        {
            "schema": "brats_manifest_bound_submission_package_v1",
            "archive": str(archive),
            "sha256": P.streamed_sha256(archive),
            "cases": len(expected_ids),
            "case_ids_sha256": P.case_ids_sha256(expected_ids),
            "inference_manifest": str(inference_manifest_path),
            "inference_manifest_sha256": inference_manifest_sha256,
            "checkpoint_count": len(checkpoint_records),
            "checkpoint_sha256": [str(record["sha256"]) for record in checkpoint_records],
            "mask_voxels_min": min(coverage),
            "mask_voxels_max": max(coverage),
        },
    )
    print(f"PACKAGE_READY archive={archive} manifest={package_manifest}", flush=True)


if __name__ == "__main__":
    main()
