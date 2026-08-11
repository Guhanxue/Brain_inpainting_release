"""Fold-clean masks, strict SynthSeg targets, and frozen size quartiles."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import nibabel as nib
import numpy as np

import coarse_synthseg_tissue as S
import void_local_structure_training_contract as C
import winner_repro_data as D


SYNTHSEG_AUDIT_SCHEMA = "brats_coarse_tissue_corpus_audit_v1"


def streamed_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def affine_sha256(affine: np.ndarray) -> str:
    array = np.asarray(affine, dtype="<f8")
    if array.shape != (4, 4) or not np.all(np.isfinite(array)):
        raise ValueError("NIfTI affine must be a finite 4x4 matrix")
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    leaf = Path(path)
    if leaf.is_symlink() or not leaf.is_file():
        raise FileNotFoundError(f"{label} must be a regular non-symlink file: {leaf}")
    return leaf.resolve(strict=True)


def _stable_json(path: str | Path, label: str) -> tuple[dict[str, object], str]:
    leaf = _regular_file(path, label)
    before = streamed_sha256(leaf)
    try:
        value = json.loads(leaf.read_text(encoding="ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid ASCII JSON") from error
    after = streamed_sha256(leaf)
    if before != after:
        raise RuntimeError(f"{label} changed while it was read")
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value, before


def reconstruct_exact_split(data_root: str | Path) -> dict[str, object]:
    root = Path(data_root).resolve(strict=True)
    cases = D.list_cases(root)
    if len(cases) != C.EXPECTED_ALL_CASES:
        raise ValueError(f"expected 1,251 cases, found {len(cases)}")
    folds = D.patient_grouped_folds(cases, folds=C.FOLDS, seed=C.SPLIT_SEED)
    validation = list(folds[C.FOLD])
    training = [
        case
        for fold_index, fold_cases in enumerate(folds)
        if fold_index != C.FOLD
        for case in fold_cases
    ]
    if len(training) != C.EXPECTED_TRAIN_CASES or len(validation) != C.EXPECTED_VALIDATION_CASES:
        raise ValueError("patient-grouped fold does not contain the frozen 1,001/250 split")
    train_patients = {D.patient_id(case) for case in training}
    validation_patients = {D.patient_id(case) for case in validation}
    if train_patients & validation_patients:
        raise RuntimeError("patient leakage between the reconstructed train and validation folds")
    return {
        "root": str(root),
        "all": list(cases),
        "training": training,
        "validation": validation,
        "all_case_ids": [D.case_id(case) for case in cases],
        "train_case_ids": [D.case_id(case) for case in training],
        "validation_case_ids": [D.case_id(case) for case in validation],
    }


def validate_aligned_tissue_image(
    t1_image: nib.spatialimages.SpatialImage,
    tissue_image: nib.spatialimages.SpatialImage,
    case_id: str,
    *,
    expected_shape: Sequence[int] = D.VOLUME_SHAPE,
) -> tuple[np.ndarray, list[int]]:
    shape = tuple(int(value) for value in expected_shape)
    if tuple(t1_image.shape) != shape or tuple(tissue_image.shape) != shape:
        raise ValueError(
            f"{case_id}: T1/SynthSeg shape mismatch: {t1_image.shape} versus {tissue_image.shape}"
        )
    t1_affine = np.asarray(t1_image.affine, dtype=np.float64)
    tissue_affine = np.asarray(tissue_image.affine, dtype=np.float64)
    if not np.array_equal(t1_affine, tissue_affine):
        raise ValueError(f"{case_id}: SynthSeg affine is not exactly equal to the T1 affine")
    raw = np.asanyarray(tissue_image.dataobj)
    coarse = S.synthseg_to_coarse_tissue(raw)
    labels = sorted(int(value) for value in np.unique(raw.astype(np.int64, copy=False)))
    return coarse, labels


def build_synthseg_manifest(
    all_cases: Sequence[str], structure_root: str | Path
) -> list[dict[str, object]]:
    if len(all_cases) != C.EXPECTED_ALL_CASES:
        raise ValueError("SynthSeg preflight requires exactly 1,251 reconstructed cases")
    root = Path(structure_root).resolve(strict=True)
    expected_ids = [D.case_id(case) for case in all_cases]
    catalog = {
        path.name.removesuffix("-synthseg.nii.gz"): path
        for path in sorted(root.glob("*-synthseg.nii.gz"))
    }
    if set(catalog) != set(expected_ids) or len(catalog) != C.EXPECTED_ALL_CASES:
        missing = sorted(set(expected_ids) - set(catalog))
        extras = sorted(set(catalog) - set(expected_ids))
        raise ValueError(f"SynthSeg catalog mismatch: missing={missing[:5]} extras={extras[:5]}")

    records: list[dict[str, object]] = []
    for case in all_cases:
        case_id = D.case_id(case)
        t1_path = _regular_file(D.case_path(case, "t1n"), f"{case_id} T1")
        structure_path = _regular_file(catalog[case_id], f"{case_id} SynthSeg")
        before = streamed_sha256(structure_path)
        t1_image = nib.load(t1_path)
        structure_image = nib.load(structure_path)
        _, labels = validate_aligned_tissue_image(t1_image, structure_image, case_id)
        after = streamed_sha256(structure_path)
        if before != after:
            raise RuntimeError(f"{case_id}: SynthSeg bytes changed during preflight")
        records.append(
            {
                "case_id": case_id,
                "path": str(structure_path),
                "sha256": before,
                "shape": [int(value) for value in structure_image.shape],
                "affine_sha256": affine_sha256(structure_image.affine),
                "allowed_labels": labels,
            }
        )
    if [record["case_id"] for record in records] != expected_ids:
        raise RuntimeError("SynthSeg manifest order differs from reconstructed all-case order")
    return records


def validate_synthseg_audit(
    audit_path: str | Path,
    expected_file_sha256: str,
    data_root: str | Path,
    structure_root: str | Path,
    synthseg_manifest: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    if not isinstance(expected_file_sha256, str) or len(expected_file_sha256) != 64:
        raise ValueError("expected SynthSeg audit SHA256 must contain 64 hexadecimal digits")
    try:
        bytes.fromhex(expected_file_sha256)
    except ValueError as error:
        raise ValueError("expected SynthSeg audit SHA256 is not hexadecimal") from error
    audit, file_sha256 = _stable_json(audit_path, "frozen SynthSeg corpus audit")
    if file_sha256 != expected_file_sha256:
        raise ValueError("frozen SynthSeg corpus audit file SHA256 differs from the launch gate")
    if audit.get("schema") != SYNTHSEG_AUDIT_SCHEMA:
        raise ValueError("unexpected frozen SynthSeg corpus audit schema")
    semantic = dict(audit)
    declared_semantic_sha256 = semantic.pop("semantic_sha256", None)
    if C.canonical_sha256(semantic) != declared_semantic_sha256:
        raise ValueError("frozen SynthSeg corpus audit semantic SHA256 is invalid")
    expected_fields = {
        "expected_cases": C.EXPECTED_ALL_CASES,
        "cases": C.EXPECTED_ALL_CASES,
        "training_cases": C.EXPECTED_TRAIN_CASES,
        "validation_cases": C.EXPECTED_VALIDATION_CASES,
        "fold": C.FOLD,
        "folds": C.FOLDS,
        "split_seed": C.SPLIT_SEED,
        "allowed_aseg_labels": sorted(S.ALLOWED_ASEG_LABELS),
        "all_inputs_stable": True,
        "training_launched": False,
        "evaluation_launched": False,
        "submission_authorized": False,
    }
    for key, expected in expected_fields.items():
        if audit.get(key) != expected:
            raise ValueError(f"frozen SynthSeg corpus audit field differs: {key}")
    if os.path.realpath(str(audit.get("data_root"))) != os.path.realpath(data_root):
        raise ValueError("frozen SynthSeg corpus audit data root differs")
    if os.path.realpath(str(audit.get("structure_root"))) != os.path.realpath(
        structure_root
    ):
        raise ValueError("frozen SynthSeg corpus audit structure root differs")
    rows = audit.get("rows")
    if not isinstance(rows, list) or len(rows) != C.EXPECTED_ALL_CASES:
        raise ValueError("frozen SynthSeg corpus audit must contain 1,251 rows")
    by_case: dict[str, Mapping[str, object]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("frozen SynthSeg corpus audit row must be a mapping")
        case_id = str(row.get("case_id"))
        if case_id in by_case:
            raise ValueError(f"duplicate frozen SynthSeg audit row: {case_id}")
        by_case[case_id] = row
    if set(by_case) != {str(record["case_id"]) for record in synthseg_manifest}:
        raise ValueError("frozen SynthSeg audit cases differ from the exact file manifest")
    for record in synthseg_manifest:
        case_id = str(record["case_id"])
        structure = by_case[case_id].get("structure")
        if not isinstance(structure, Mapping):
            raise ValueError(f"{case_id}: frozen SynthSeg audit lacks a structure binding")
        if structure.get("sha256") != record["sha256"]:
            raise ValueError(f"{case_id}: frozen SynthSeg audit SHA256 differs")
        if structure.get("labels") != record["allowed_labels"]:
            raise ValueError(f"{case_id}: frozen SynthSeg audit labels differ")
    return {
        "path": str(Path(audit_path).resolve(strict=True)),
        "file_sha256": file_sha256,
        "semantic_sha256": declared_semantic_sha256,
        "audit": audit,
    }


def build_training_input_manifest(
    training_cases: Sequence[str], synthseg_audit: Mapping[str, object]
) -> list[dict[str, object]]:
    """Bind every T1 and unhealthy mask byte actually read by training."""

    if len(training_cases) != C.EXPECTED_TRAIN_CASES:
        raise ValueError("training-input preflight requires exactly 1,001 cases")
    rows = synthseg_audit.get("rows")
    audit_root = synthseg_audit.get("data_root")
    if not isinstance(rows, list) or not isinstance(audit_root, str):
        raise ValueError("frozen SynthSeg audit lacks rows or data root")
    audit_by_case = {
        str(row.get("case_id")): row for row in rows if isinstance(row, Mapping)
    }
    records: list[dict[str, object]] = []
    for case in training_cases:
        case_id = D.case_id(case)
        audit_row = audit_by_case.get(case_id)
        if not isinstance(audit_row, Mapping):
            raise ValueError(f"{case_id}: frozen audit lacks the training T1")
        audit_t1 = audit_row.get("t1n")
        if not isinstance(audit_t1, Mapping):
            raise ValueError(f"{case_id}: frozen audit T1 binding is malformed")
        t1_path = _regular_file(D.case_path(case, "t1n"), f"{case_id} T1")
        unhealthy_path = _regular_file(
            D.case_path(case, "mask-unhealthy"), f"{case_id} unhealthy mask"
        )
        audit_t1_path = (Path(audit_root) / str(audit_t1.get("path", ""))).resolve(
            strict=True
        )
        if audit_t1_path != t1_path:
            raise ValueError(f"{case_id}: training T1 path differs from the frozen audit")
        t1_before = streamed_sha256(t1_path)
        unhealthy_before = streamed_sha256(unhealthy_path)
        if t1_before != audit_t1.get("sha256"):
            raise ValueError(f"{case_id}: training T1 bytes differ from the frozen audit")

        t1_image = nib.load(t1_path)
        unhealthy_image = nib.load(unhealthy_path)
        if tuple(t1_image.shape) != D.VOLUME_SHAPE or tuple(unhealthy_image.shape) != D.VOLUME_SHAPE:
            raise ValueError(f"{case_id}: training T1/unhealthy shape differs from {D.VOLUME_SHAPE}")
        if not np.array_equal(
            np.asarray(t1_image.affine, dtype=np.float64),
            np.asarray(unhealthy_image.affine, dtype=np.float64),
        ):
            raise ValueError(f"{case_id}: unhealthy-mask affine differs from T1")
        raw_t1 = np.asanyarray(t1_image.dataobj)
        raw_unhealthy = np.asanyarray(unhealthy_image.dataobj)
        if not np.issubdtype(raw_t1.dtype, np.number) or not np.all(np.isfinite(raw_t1)):
            raise ValueError(f"{case_id}: training T1 is not finite numeric data")
        if not np.issubdtype(raw_unhealthy.dtype, np.number) or not np.all(
            np.isfinite(raw_unhealthy)
        ):
            raise ValueError(f"{case_id}: unhealthy mask is not finite numeric data")
        unhealthy_values = set(np.unique(raw_unhealthy).tolist())
        if not unhealthy_values <= {0, 1}:
            raise ValueError(f"{case_id}: unhealthy mask is not binary")
        if not np.any(raw_unhealthy == 1):
            raise ValueError(f"{case_id}: unhealthy mask is empty")

        if streamed_sha256(t1_path) != t1_before:
            raise RuntimeError(f"{case_id}: T1 changed during training-input preflight")
        if streamed_sha256(unhealthy_path) != unhealthy_before:
            raise RuntimeError(f"{case_id}: unhealthy mask changed during preflight")
        records.append(
            {
                "case_id": case_id,
                "t1n_path": str(t1_path),
                "t1n_sha256": t1_before,
                "mask_unhealthy_path": str(unhealthy_path),
                "mask_unhealthy_sha256": unhealthy_before,
                "shape": list(D.VOLUME_SHAPE),
                "affine_sha256": affine_sha256(t1_image.affine),
            }
        )
    expected_ids = [D.case_id(case) for case in training_cases]
    if [record["case_id"] for record in records] != expected_ids:
        raise RuntimeError("training-input manifest order differs from the frozen split")
    return records


def validate_fold_clean_mask_bundle(
    mask_root: str | Path,
    manifest_path: str | Path,
    train_case_ids: Sequence[str],
    validation_case_ids: Sequence[str],
) -> dict[str, object]:
    root = Path(mask_root).resolve(strict=True)
    manifest, manifest_sha256 = _stable_json(manifest_path, "fold-clean mask manifest")
    if manifest_sha256 != C.FOLD_CLEAN_MANIFEST_SHA256:
        raise ValueError("fold-clean mask manifest is not the exact audited component-role bundle")
    if manifest.get("schema") != C.FOLD_CLEAN_MANIFEST_SCHEMA:
        raise ValueError("unexpected fold-clean mask manifest schema")
    if manifest.get("archives_sha256") != C.FOLD_CLEAN_ARCHIVES_SHA256:
        raise ValueError("fold-clean aggregate archive SHA256 differs from the audited bundle")
    if manifest.get("archive_rows_sha256") != C.FOLD_CLEAN_ARCHIVE_ROWS_SHA256:
        raise ValueError("fold-clean archive-row SHA256 differs from the audited bundle")
    if manifest.get("archive_count") != C.EXPECTED_TRAIN_CASES:
        raise ValueError("fold-clean mask manifest must contain 1,001 archives")
    split = manifest.get("split")
    if not isinstance(split, Mapping):
        raise ValueError("fold-clean mask manifest lacks a split binding")
    expected_split = {"fold": C.FOLD, "folds": C.FOLDS, "split_seed": C.SPLIT_SEED}
    for key, expected in expected_split.items():
        if split.get(key) != expected:
            raise ValueError(f"fold-clean mask split field differs: {key}")
    training_binding = split.get("training_case_ids_ordered")
    validation_binding = split.get("validation_case_ids_ordered")
    if not isinstance(training_binding, Mapping) or training_binding.get("values") != list(
        train_case_ids
    ):
        raise ValueError("fold-clean masks do not bind the exact ordered training cases")
    if not isinstance(validation_binding, Mapping) or validation_binding.get("values") != list(
        validation_case_ids
    ):
        raise ValueError("fold-clean masks do not bind the exact ordered validation cases")

    archives = manifest.get("archives")
    if not isinstance(archives, list) or len(archives) != C.EXPECTED_TRAIN_CASES:
        raise ValueError("fold-clean manifest archive rows are incomplete")
    if [row.get("case_id") for row in archives if isinstance(row, Mapping)] != list(
        train_case_ids
    ):
        raise ValueError("fold-clean archive order differs from the exact training split")
    archive_records: list[dict[str, object]] = []
    for row in archives:
        if not isinstance(row, Mapping):
            raise ValueError("fold-clean archive row must be a mapping")
        case_id = str(row.get("case_id"))
        expected_name = f"{case_id}.npz"
        if row.get("name") != expected_name:
            raise ValueError(f"{case_id}: noncanonical fold-clean archive name")
        archive = _regular_file(root / expected_name, f"{case_id} mask archive")
        digest = streamed_sha256(archive)
        if digest != row.get("sha256"):
            raise ValueError(f"{case_id}: fold-clean archive SHA256 mismatch")
        if D.mask_archive_count(archive) != C.MASKS_PER_CASE:
            raise ValueError(f"{case_id}: fold-clean archive does not contain five masks")
        archive_records.append({"case_id": case_id, "path": str(archive), "sha256": digest})
    return {
        "root": str(root),
        "manifest": manifest,
        "manifest_path": str(Path(manifest_path).resolve(strict=True)),
        "manifest_sha256": manifest_sha256,
        "archives": archive_records,
    }


_BYTE_POPCOUNT = np.asarray([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def archive_mask_voxel_counts(path: str | Path) -> tuple[int, ...]:
    with np.load(path, allow_pickle=False) as archive:
        packed = np.asarray(archive["packed"])
        shape = tuple(int(value) for value in archive["shape"])
        if shape != D.VOLUME_SHAPE or packed.ndim != 2 or len(packed) != C.MASKS_PER_CASE:
            raise ValueError(f"malformed fold-clean archive: {path}")
        counts = _BYTE_POPCOUNT[packed].sum(axis=1, dtype=np.int64)
    return tuple(int(value) for value in counts)


def assign_training_quartiles(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    if len(records) != C.EXPECTED_UPDATES:
        raise ValueError("quartile assignment requires exactly 5,005 training records")
    normalized: list[dict[str, object]] = []
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "dataset_index",
            "case_id",
            "mask_index",
            "healthy_voxels",
        }:
            raise ValueError("quartile source record has a malformed schema")
        mask_index = int(record["mask_index"])
        healthy_voxels = int(record["healthy_voxels"])
        if not 0 <= mask_index < C.MASKS_PER_CASE:
            raise ValueError("quartile source mask index must be in [0, 4]")
        if healthy_voxels <= 0:
            raise ValueError("quartile source healthy-voxel count must be positive")
        normalized.append(
            {
                "dataset_index": int(record["dataset_index"]),
                "case_id": str(record["case_id"]),
                "mask_index": mask_index,
                "healthy_voxels": healthy_voxels,
            }
        )
    if sorted(record["dataset_index"] for record in normalized) != list(
        range(C.EXPECTED_UPDATES)
    ):
        raise ValueError("quartile source records do not cover every dataset index")
    ranked = sorted(
        normalized,
        key=lambda record: (
            record["healthy_voxels"],
            record["case_id"],
            record["mask_index"],
        ),
    )
    assignment: dict[int, int] = {}
    for quartile_index, chunk in enumerate(
        np.array_split(np.arange(C.EXPECTED_UPDATES, dtype=np.int64), 4)
    ):
        for rank in chunk.tolist():
            assignment[int(ranked[int(rank)]["dataset_index"])] = quartile_index
    frozen = []
    for record in normalized:
        quartile_index = assignment[int(record["dataset_index"])]
        frozen.append(
            {
                **record,
                "quartile_index": quartile_index,
                "quartile": f"Q{quartile_index + 1}",
            }
        )
    counts = Counter(record["quartile"] for record in frozen)
    if dict(counts) != {"Q1": 1252, "Q2": 1251, "Q3": 1251, "Q4": 1251}:
        raise RuntimeError("numpy.array_split produced unexpected quartile sizes")
    return frozen


def freeze_training_quartiles(
    train_case_ids: Sequence[str], mask_root: str | Path
) -> list[dict[str, object]]:
    if len(train_case_ids) != C.EXPECTED_TRAIN_CASES:
        raise ValueError("training quartiles require exactly 1,001 cases")
    records: list[dict[str, object]] = []
    for case_index, case_id in enumerate(train_case_ids):
        counts = archive_mask_voxel_counts(Path(mask_root) / f"{case_id}.npz")
        for mask_index, healthy_voxels in enumerate(counts):
            records.append(
                {
                    "dataset_index": case_index * C.MASKS_PER_CASE + mask_index,
                    "case_id": str(case_id),
                    "mask_index": mask_index,
                    "healthy_voxels": healthy_voxels,
                }
            )
    return assign_training_quartiles(records)


class VoidLocalStructureDataset:
    """One deterministic record per case and frozen fold-clean healthy mask."""

    def __init__(
        self,
        cases: Sequence[str],
        mask_root: str | Path,
        structure_root: str | Path,
        quartile_records: Sequence[Mapping[str, object]],
    ) -> None:
        if len(cases) != C.EXPECTED_TRAIN_CASES:
            raise ValueError("training dataset requires exactly 1,001 cases")
        if len(quartile_records) != C.EXPECTED_UPDATES:
            raise ValueError("training dataset requires 5,005 frozen quartile records")
        self.cases = list(cases)
        self.mask_root = str(Path(mask_root).resolve(strict=True))
        self.structure_root = str(Path(structure_root).resolve(strict=True))
        self.quartile_by_index = {
            int(record["dataset_index"]): int(record["quartile_index"])
            for record in quartile_records
        }

    def __len__(self) -> int:
        return C.EXPECTED_UPDATES

    def __getitem__(self, index: int) -> dict[str, object]:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch is required to materialize training samples") from error
        if isinstance(index, bool) or not 0 <= int(index) < len(self):
            raise IndexError(index)
        dataset_index = int(index)
        case_index, mask_index = divmod(dataset_index, C.MASKS_PER_CASE)
        case = self.cases[case_index]
        case_id = D.case_id(case)
        gt_raw = D.load_volume(case, "t1n")
        unhealthy = D.load_volume(case, "mask-unhealthy") > 0
        healthy = D.load_mask_archive(
            Path(self.mask_root) / f"{case_id}.npz", mask_index
        )
        fill = healthy | unhealthy
        D.assert_training_pair(healthy, unhealthy, fill)
        voided_raw = gt_raw.copy()
        voided_raw[fill] = 0.0
        voided_pm1, scale = D.max_normalize(voided_raw)
        gt_pm1, _ = D.max_normalize(gt_raw, scale=scale)
        slices = D.centered_crop_slices(fill)

        tissue_path = Path(self.structure_root) / f"{case_id}-synthseg.nii.gz"
        tissue_image = nib.load(_regular_file(tissue_path, f"{case_id} SynthSeg"))
        t1_image = nib.load(D.case_path(case, "t1n"))
        coarse, _ = validate_aligned_tissue_image(t1_image, tissue_image, case_id)

        def float_tensor(array: np.ndarray):
            return torch.from_numpy(np.ascontiguousarray(array)).float()

        return {
            "voided": float_tensor(voided_pm1[slices])[None],
            "gt": float_tensor(gt_pm1[slices])[None],
            "fill": float_tensor(fill[slices].astype(np.float32))[None],
            "healthy": torch.from_numpy(np.ascontiguousarray(healthy[slices]))[None],
            "tissue": torch.from_numpy(
                np.ascontiguousarray(coarse[slices].astype(np.int64, copy=False))
            ).long(),
            "quartile_index": self.quartile_by_index[dataset_index],
            "dataset_index": dataset_index,
            "case_id": case_id,
            "mask_index": mask_index,
        }


class FixedScheduleSampler:
    def __init__(self, indices: Sequence[int]) -> None:
        self.indices = tuple(int(index) for index in indices)
        if len(self.indices) != C.EXPECTED_UPDATES or sorted(self.indices) != list(
            range(C.EXPECTED_UPDATES)
        ):
            raise ValueError("fixed sampler must be a permutation of all 5,005 indices")

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


__all__ = [
    "streamed_sha256",
    "affine_sha256",
    "reconstruct_exact_split",
    "validate_aligned_tissue_image",
    "build_synthseg_manifest",
    "validate_synthseg_audit",
    "build_training_input_manifest",
    "validate_fold_clean_mask_bundle",
    "archive_mask_voxel_counts",
    "assign_training_quartiles",
    "freeze_training_quartiles",
    "VoidLocalStructureDataset",
    "FixedScheduleSampler",
]
