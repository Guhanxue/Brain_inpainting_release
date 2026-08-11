"""Shared data contract for the BraTS winner reproduction."""

from __future__ import annotations

import glob
import math
import os
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np


SCHEMA = "brats_winner_repro_v1"
VOLUME_SHAPE = (240, 240, 155)
DEFAULT_CROP = (208, 208, 144)
MASKS_PER_CASE = 5
MASK_AUDIT_SIZE_RATIO_LIMITS = (0.75, 1.25)
MASK_AUDIT_MAX_CONDITIONING_DELTA = 0.20
MASK_AUDIT_MIN_CROP_COVERAGE = 0.99
MASK_AUDIT_REQUIRED_VIOLATIONS = (
    "provided_mismatch",
    "overlap",
    "distance",
    "brain_fraction",
    "archive_count",
)


def case_id(case_dir: str | Path) -> str:
    return Path(case_dir).name


def patient_id(case_dir: str | Path) -> str:
    return case_id(case_dir).rsplit("-", 1)[0]


def list_cases(root: str | Path) -> list[str]:
    cases = []
    for directory in sorted(glob.glob(os.path.join(str(root), "**", "BraTS-GLI-*-*"), recursive=True)):
        cid = os.path.basename(directory)
        if os.path.isfile(os.path.join(directory, f"{cid}-t1n.nii.gz")):
            cases.append(directory)
    return cases


def case_path(case_dir: str | Path, suffix: str) -> str:
    cid = case_id(case_dir)
    path = os.path.join(str(case_dir), f"{cid}-{suffix}.nii.gz")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def load_volume(case_dir: str | Path, suffix: str, dtype=np.float32) -> np.ndarray:
    return nib.load(case_path(case_dir, suffix)).get_fdata().astype(dtype, copy=False)


def max_normalize(raw: np.ndarray, scale: float | None = None) -> tuple[np.ndarray, float]:
    """Winner normalization: clip negatives, divide by max, then map to [-1, 1]."""
    clipped = np.maximum(raw, 0).astype(np.float32, copy=False)
    if scale is None:
        scale = float(clipped.max())
    scale = max(float(scale), 1e-6)
    return np.clip(clipped / scale, 0.0, 1.0) * 2.0 - 1.0, scale


def max_denormalize(pm1: np.ndarray, scale: float) -> np.ndarray:
    return np.clip((pm1 + 1.0) * 0.5, 0.0, 1.0) * float(scale)


def centered_crop_slices(mask: np.ndarray, crop: Iterable[int] = DEFAULT_CROP) -> tuple[slice, slice, slice]:
    """Return the fixed crop centered on the full healthy|unhealthy mask."""
    crop = tuple(int(v) for v in crop)
    if mask.shape != VOLUME_SHAPE:
        raise ValueError(f"expected {VOLUME_SHAPE}, got {mask.shape}")
    points = np.where(mask > 0)
    if not len(points[0]):
        raise ValueError("cannot center a crop on an empty mask")
    result = []
    for axis, size in enumerate(crop):
        lo = int(points[axis].min())
        hi = int(points[axis].max()) + 1
        start = lo - (size - (hi - lo)) // 2
        start = max(0, min(start, mask.shape[axis] - size))
        result.append(slice(start, start + size))
    return tuple(result)


def slices_to_array(slices: tuple[slice, slice, slice]) -> np.ndarray:
    return np.asarray([[s.start, s.stop] for s in slices], dtype=np.int64)


def array_to_slices(bounds: np.ndarray) -> tuple[slice, slice, slice]:
    return tuple(slice(int(start), int(stop)) for start, stop in np.asarray(bounds))


def mask_archive_path(mask_root: str | Path, case_dir: str | Path) -> Path:
    return Path(mask_root) / f"{case_id(case_dir)}.npz"


def save_mask_archive(path: str | Path, masks: list[np.ndarray]) -> None:
    if not masks:
        raise ValueError("at least one mask is required")
    for mask in masks:
        if mask.shape != VOLUME_SHAPE:
            raise ValueError(f"expected {VOLUME_SHAPE}, got {mask.shape}")
    packed = np.stack([np.packbits(mask.astype(bool).reshape(-1)) for mask in masks])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, packed=packed, shape=np.asarray(VOLUME_SHAPE, dtype=np.int16))


def load_mask_archive(path: str | Path, index: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        packed = archive["packed"]
        shape = tuple(int(v) for v in archive["shape"])
        if index < 0 or index >= len(packed):
            raise IndexError(index)
        count = int(np.prod(shape))
        return np.unpackbits(packed[index])[:count].reshape(shape).astype(bool)


def load_mask_archive_all(path: str | Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        packed = archive["packed"]
        shape = tuple(int(v) for v in archive["shape"])
        count = int(np.prod(shape))
        unpacked = np.unpackbits(packed, axis=1)[:, :count]
        return unpacked.reshape((len(packed), *shape)).astype(bool)


def mask_archive_count(path: str | Path) -> int:
    with np.load(path, allow_pickle=False) as archive:
        return int(len(archive["packed"]))


def patient_grouped_folds(cases: list[str], folds: int = 5, seed: int = 2026) -> list[list[str]]:
    if folds < 2:
        raise ValueError("folds must be at least 2")
    groups: dict[str, list[str]] = {}
    for case in cases:
        groups.setdefault(patient_id(case), []).append(case)
    keys = np.asarray(sorted(groups), dtype=object)
    np.random.default_rng(seed).shuffle(keys)
    result = [[] for _ in range(folds)]
    sizes = [0] * folds
    for key in keys:
        target = int(np.argmin(sizes))
        scans = sorted(groups[str(key)])
        result[target].extend(scans)
        sizes[target] += len(scans)
    return result


def assert_training_pair(healthy: np.ndarray, unhealthy: np.ndarray, fill: np.ndarray) -> None:
    healthy = healthy.astype(bool)
    unhealthy = unhealthy.astype(bool)
    fill = fill.astype(bool)
    if not healthy.any() or not unhealthy.any():
        raise ValueError("healthy and unhealthy masks must both be non-empty")
    if np.any(healthy & unhealthy):
        raise ValueError("healthy and unhealthy masks overlap")
    if not np.array_equal(fill, healthy | unhealthy):
        raise ValueError("fill must equal healthy | unhealthy")


def mask_audit_gate(
    report: dict[str, object],
    expected_metadata_sha256: str | None = None,
) -> dict[str, object]:
    """Apply coarse, explicit gates that reject the known v1/v2 mask failures."""
    failures: list[str] = []
    if report.get("schema") != SCHEMA:
        failures.append(f"unexpected schema: {report.get('schema')!r}")

    violations = report.get("violations", {})
    if not isinstance(violations, dict):
        failures.append("missing violations mapping")
    else:
        missing = sorted(set(MASK_AUDIT_REQUIRED_VIOLATIONS) - set(violations))
        if missing:
            failures.append(f"missing violation counters: {missing}")
        try:
            nonzero = {
                key: int(violations[key])
                for key in MASK_AUDIT_REQUIRED_VIOLATIONS
                if key in violations and int(violations[key]) != 0
            }
            if nonzero:
                failures.append(f"constraint violations: {nonzero}")
        except (TypeError, ValueError) as error:
            failures.append(f"malformed violation counters: {error}")

    try:
        case_count = int(report.get("cases", 0))
        provided_count = int(report.get("provided_masks", 0))
        generated_count = int(report.get("generated_masks", 0))
        if case_count <= 0 or provided_count != case_count or generated_count != case_count * (MASKS_PER_CASE - 1):
            failures.append(
                f"mask counts are inconsistent: cases={case_count} "
                f"provided={provided_count} generated={generated_count}"
            )
    except (TypeError, ValueError) as error:
        failures.append(f"malformed mask counts: {error}")

    provenance = report.get("provenance", {})
    required_hashes = ("case_ids_sha256", "archives_sha256", "metadata_sha256", "generator_sha256")
    if not isinstance(provenance, dict):
        failures.append("missing provenance mapping")
    else:
        for key in required_hashes:
            value = provenance.get(key)
            try:
                valid_hash = isinstance(value, str) and len(value) == 64 and len(bytes.fromhex(value)) == 32
            except ValueError:
                valid_hash = False
            if not valid_hash:
                failures.append(f"invalid provenance hash: {key}")
        if expected_metadata_sha256 is not None and provenance.get("metadata_sha256") != expected_metadata_sha256:
            failures.append("audit metadata hash does not match current mask metadata")

    try:
        distributions = report["distributions"]
        provided = distributions["provided"]
        generated = distributions["generated"]
        low, high = MASK_AUDIT_SIZE_RATIO_LIMITS
        size_ratios = {}
        for statistic in ("p10", "median", "mean", "p90"):
            denominator = float(provided["voxels"][statistic])
            ratio = float(generated["voxels"][statistic]) / denominator
            size_ratios[statistic] = ratio
            if not math.isfinite(denominator) or denominator <= 0 or not math.isfinite(ratio):
                failures.append(f"non-finite voxel {statistic} statistic")
            elif not low <= ratio <= high:
                failures.append(
                    f"generated/provided voxel {statistic} ratio {ratio:.4f} outside [{low}, {high}]"
                )

        crop_min = min(
            float(provided["crop_coverage"]["min"]),
            float(generated["crop_coverage"]["min"]),
        )
        if not math.isfinite(crop_min):
            failures.append("non-finite minimum crop coverage")
        elif crop_min < MASK_AUDIT_MIN_CROP_COVERAGE:
            failures.append(
                f"minimum crop coverage {crop_min:.6f} below {MASK_AUDIT_MIN_CROP_COVERAGE}"
            )

        conditioning = report["conditioning"]
        provided_spearman = float(conditioning["provided"]["spearman"])
        generated_spearman = float(conditioning["generated"]["spearman"])
        conditioning_delta = abs(generated_spearman - provided_spearman)
        if not all(math.isfinite(value) for value in (provided_spearman, generated_spearman, conditioning_delta)):
            failures.append("non-finite conditioning correlation")
        elif conditioning_delta > MASK_AUDIT_MAX_CONDITIONING_DELTA:
            failures.append(
                f"conditioning Spearman delta {conditioning_delta:.4f} exceeds "
                f"{MASK_AUDIT_MAX_CONDITIONING_DELTA}"
            )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        failures.append(f"malformed distribution report: {error}")
        size_ratios = {}
        crop_min = float("nan")
        provided_spearman = float("nan")
        generated_spearman = float("nan")
        conditioning_delta = float("nan")

    return {
        "pass": not failures,
        "failures": failures,
        "thresholds": {
            "generated_provided_voxel_ratio": list(MASK_AUDIT_SIZE_RATIO_LIMITS),
            "max_conditioning_spearman_delta": MASK_AUDIT_MAX_CONDITIONING_DELTA,
            "min_crop_coverage": MASK_AUDIT_MIN_CROP_COVERAGE,
        },
        "observed": {
            "size_ratios": size_ratios,
            "crop_coverage_min": crop_min,
            "provided_spearman": provided_spearman,
            "generated_spearman": generated_spearman,
            "conditioning_spearman_delta": conditioning_delta,
        },
    }
