#!/usr/bin/env python3
"""One-shot fold-0 evaluation for the void-local structure A/B/C screen.

The evaluator accepts one endpoint containing all three frozen arms. It has no
checkpoint, subset, threshold, seed, packaging, or submission selection path.
Any integrity failure produces an invalid, failed-screen report.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import platform
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

import coarse_synthseg_tissue as T
import void_local_structure_training_contract as C
import winner_inference_provenance as P
import winner_repro_data as D


SCHEMA = "brats_void_local_structure_abc_official_eval_v1"
GATE_SCHEMA = "brats_void_local_structure_abc_preoutcome_gate_v1"
ENDPOINT_SCHEMA = "brats_void_local_structure_abc_endpoint_v1"
ENDPOINT_STATUS = "screen_endpoint_only_not_submittable"

IMAGE_ONLY = "image_only"
AUX_ONLY = "aux_only"
AUX_FEEDBACK = "aux_feedback"
ARMS = (IMAGE_ONLY, AUX_ONLY, AUX_FEEDBACK)
COMPARISONS = (
    (AUX_ONLY, IMAGE_ONLY),
    (AUX_FEEDBACK, IMAGE_ONLY),
    (AUX_FEEDBACK, AUX_ONLY),
)
COMPARISON_KEYS = {
    (candidate, reference): f"{candidate}_minus_{reference}"
    for candidate, reference in COMPARISONS
}

EXPECTED_CASES = 250
EXPECTED_PATIENTS = 236
EXPECTED_TRAINING_CASES = 1001
EXPECTED_TRAINING_PATIENTS = 897
EXPECTED_ALL_CASES = 1251
EXPECTED_UPDATES = 5005
EXPECTED_FOLD = 0
EXPECTED_FOLDS = 5
EXPECTED_SPLIT_SEED = 2026
EXPECTED_FORWARDS_PER_ARM = EXPECTED_CASES
EXPECTED_TOTAL_FORWARDS = EXPECTED_CASES * len(ARMS)
EXPECTED_BOOTSTRAP_REPLICATES = 10_000
EXPECTED_BOOTSTRAP_SEED = 20_260_713
EXPECTED_SOURCE_CHECKPOINT_SHA256 = (
    "ca407e62d9bb498bbd0e0302b77bee5c806b4f071f857c1ba9a6399e409b3d63"
)
EXPECTED_VALIDATION_MANIFEST_SHA256 = (
    "dfb8c6f97ad41adb87a6079b054f3fa9d69494e353f6289d84a7edec5605bfaf"
)
EXPECTED_VALIDATION_CASES_SHA256 = (
    "1cae15855d663a69d69d7d1842e1afc71a0725be948cabbd0e9e6b549f51a7e4"
)
EXPECTED_VALIDATION_CASE_IDS_SHA256 = (
    "85b20b00c4fa5a6a2fe2b1f53d71298d039f90ade859e0a1ea647a08d5ea5107"
)
EXPECTED_QUARTILES_SHA256 = (
    "0c140f3927af9032e81c16cf39ad7d2053da7ea6d14792827166d16e57604ecd"
)
EXPECTED_SYNTHSEG_AUDIT_SHA256 = (
    "6d48fc2b6e095a457c9d9f19ea8389229316f0670097fde966656c10ec4881c8"
)
EXPECTED_SYNTHSEG_AUDIT_SEMANTIC_SHA256 = (
    "52506ae26e00e1890dd88ccdffffb1e5233c03fd5336ac8a58f108ab1054e8a7"
)
EXPECTED_SYNTHSEG_AUDIT_ROWS_SHA256 = (
    "8963437f719f02db49c51eb156de6bbf70589b918a6c3c35adefcdf6ff75dbf5"
)
EXPECTED_PRELAUNCH_MATERIALIZATION_SHA256 = (
    "66265bd2f5d03e6a1a9768edfd66a0249d07e77a294de1de79c48d0ff9f4b12d"
)
EXPECTED_SOURCE_LOADER_RNG_STATE_RAW_SHA256 = (
    "ce026cb440bb9b05441f71780e940ee9bed2017e10cf24efe6018ecd2dac744f"
)
EXPECTED_SCORER_SHA256 = (
    "f67007da804badb9e71087237a28d64dfebe39e3d6c9f49d79d7f2fd65e0494f"
)
EXPECTED_MODEL_PARAMETERS = 4_426_361
EXPECTED_CROP = (208, 208, 144)
INPUT_SUFFIXES = ("t1n", "t1n-voided", "mask", "mask-healthy", "mask-unhealthy")
IMAGE_METRICS = ("ssim", "mse", "psnr_01", "mae")
HIGHER_IS_BETTER = {"ssim": True, "mse": False, "psnr_01": True, "mae": False}
QUARTILES = ("Q1", "Q2", "Q3", "Q4")
TISSUE_CLASS_NAMES = T.CLASS_NAMES
TISSUE_SMOOTH = 1e-6

GATE_THRESHOLDS = {
    "mean_delta_ssim_minimum": 0.003,
    "patient_bootstrap_ssim_lower_strictly_above": 0.0,
    "mean_delta_mse_maximum": 0.0,
    "q4_mean_delta_ssim_minimum": 0.003,
    "q1_q3_each_mean_delta_ssim_minimum": -0.005,
    "mean_tissue_macro_soft_dice_minimum": 0.55,
    "mean_tissue_macro_soft_dice_delta_minimum": 0.10,
}
C_VS_B_TIE_BREAK = {
    "mean_delta_ssim_minimum": 0.0,
    "q4_mean_delta_ssim_minimum": 0.0,
}

EXPECTED_GATE_KEYS = {
    "schema",
    "created_utc",
    "frozen_before_endpoint_outcomes_observed",
    "scope",
    "arms",
    "endpoint",
    "data",
    "evaluation",
    "bootstrap",
    "promotion_gate",
    "selection_policy",
    "integrity",
    "implementation",
}
EXPECTED_ENDPOINT_KEYS = {
    "schema",
    "status",
    "source_checkpoint_sha256",
    "split",
    "schedule",
    "quartiles",
    "execution",
    "optimizer_updates",
    "arms",
    "rng",
    "provenance",
}
EXPECTED_ENDPOINT_SPLIT_KEYS = {
    "fold",
    "folds",
    "split_seed",
    "train_count",
    "validation_count",
    "train_case_ids",
    "validation_case_ids",
    "no_patient_overlap",
}
EXPECTED_ENDPOINT_ARM_KEYS = {
    "model",
    "base_optimizer",
    "aux_optimizer",
    "training_totals",
}
EXPECTED_ENDPOINT_PROVENANCE_KEYS = {
    "source_checkpoint_path",
    "mask_root",
    "mask_manifest_path",
    "mask_manifest_sha256",
    "synthseg_root",
    "synthseg_audit_path",
    "synthseg_audit_sha256",
    "synthseg_audit_semantic_sha256",
    "synthseg_manifest",
    "synthseg_manifest_semantic_sha256",
    "training_input_manifest",
    "training_input_manifest_semantic_sha256",
    "code_sha256",
}
EXPECTED_SYNTHSEG_RECORD_KEYS = {
    "case_id",
    "path",
    "sha256",
    "shape",
    "affine_sha256",
    "allowed_labels",
}
EXPECTED_TRAINING_INPUT_RECORD_KEYS = {
    "case_id",
    "t1n_path",
    "t1n_sha256",
    "mask_unhealthy_path",
    "mask_unhealthy_sha256",
    "shape",
    "affine_sha256",
}
EXPECTED_ENDPOINT_CODE_FILES = (
    "coarse_synthseg_tissue.py",
    "coarse_tissue_feedback_contract.py",
    "coarse_tissue_feedback_loss.py",
    "models_coarse_tissue_feedback.py",
    "models_winner.py",
    "void_local_structure_training_contract.py",
    "void_local_structure_training_data.py",
    "void_local_structure_deterministic_reflection_pad.py",
    "train_void_local_structure_abc.py",
    "winner_repro_data.py",
)


def _require_mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _require_sequence(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array")
    return value


def _require_int(value: object, label: str, expected: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if expected is not None and value != expected:
        raise ValueError(f"{label} mismatch: expected {expected}, got {value}")
    return value


def _require_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or value != value.lower():
        raise ValueError(f"{label} is not a lowercase SHA256 digest")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{label} is not a lowercase SHA256 digest") from error
    if len(decoded) != 32:
        raise ValueError(f"{label} is not a lowercase SHA256 digest")
    return value


def _require_finite(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _expect(observed: object, expected: object, label: str) -> None:
    if observed != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, got {observed!r}")


def canonical_json_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    for field in (
        value.dtype.str.encode("ascii"),
        json.dumps(value.shape, separators=(",", ":")).encode("ascii"),
        value.tobytes(order="C"),
    ):
        hasher.update(len(field).to_bytes(8, "big"))
        hasher.update(field)
    return hasher.hexdigest()


def stable_json_load(path: str | Path, label: str) -> tuple[dict[str, object], str]:
    resolved = Path(path).resolve()
    before = P.streamed_sha256(resolved)
    with resolved.open(encoding="ascii") as handle:
        payload = json.load(handle)
    after = P.streamed_sha256(resolved)
    if after != before:
        raise RuntimeError(f"{label} changed while being read: {resolved}")
    return _require_mapping(payload, label), before


def _exact_mapping(value: object, expected: Mapping[str, object], label: str) -> dict[str, object]:
    result = _require_mapping(value, label)
    _expect(result, dict(expected), label)
    return result


def validate_preoutcome_gate(gate: object) -> dict[str, object]:
    """Validate every frozen analysis choice without importing PyTorch."""

    value = _require_mapping(gate, "pre-outcome gate")
    if set(value) != EXPECTED_GATE_KEYS:
        raise ValueError(
            f"pre-outcome gate keys mismatch: {sorted(set(value) ^ EXPECTED_GATE_KEYS)}"
        )
    _expect(value.get("schema"), GATE_SCHEMA, "gate schema")
    _expect(
        value.get("frozen_before_endpoint_outcomes_observed"),
        True,
        "pre-outcome freeze assertion",
    )
    created = value.get("created_utc")
    if not isinstance(created, str) or not created.endswith("Z"):
        raise ValueError("gate created_utc must be a fixed UTC timestamp")

    _exact_mapping(
        value.get("scope"),
        {
            "question": "healthy_void_local_coarse_tissue_supervision_and_feedback",
            "paired_mechanism_screen_only": True,
            "single_endpoint_only": True,
            "screen_endpoint_submittable": False,
            "leaderboard_submission_authorized": False,
            "packaging_authorized": False,
        },
        "gate scope",
    )
    arms = _require_mapping(value.get("arms"), "gate arms")
    if tuple(arms) != ARMS or set(arms) != set(ARMS):
        raise ValueError(f"gate arms must be exactly {ARMS} in order")
    _exact_mapping(
        arms[IMAGE_ONLY],
        {"tissue_loss_weight": 0.0, "feedback_coefficient": 0},
        IMAGE_ONLY,
    )
    _exact_mapping(
        arms[AUX_ONLY],
        {"tissue_loss_weight": 0.03, "feedback_coefficient": 0},
        AUX_ONLY,
    )
    _exact_mapping(
        arms[AUX_FEEDBACK],
        {"tissue_loss_weight": 0.03, "feedback_coefficient": 1},
        AUX_FEEDBACK,
    )
    _exact_mapping(
        value.get("endpoint"),
        {
            "schema": ENDPOINT_SCHEMA,
            "status": ENDPOINT_STATUS,
            "source_checkpoint_sha256": EXPECTED_SOURCE_CHECKPOINT_SHA256,
            "optimizer_updates": EXPECTED_UPDATES,
            "arm_key_order": list(ARMS),
            "complete_wrapper_state_per_arm": True,
            "model_parameter_count_per_arm": EXPECTED_MODEL_PARAMETERS,
            "selection_before_evaluation": False,
        },
        "gate endpoint",
    )
    _exact_mapping(
        value.get("data"),
        {
            "fold": EXPECTED_FOLD,
            "folds": EXPECTED_FOLDS,
            "split_seed": EXPECTED_SPLIT_SEED,
            "all_cases": EXPECTED_ALL_CASES,
            "training_cases": EXPECTED_TRAINING_CASES,
            "training_patients": EXPECTED_TRAINING_PATIENTS,
            "validation_cases": EXPECTED_CASES,
            "validation_patients": EXPECTED_PATIENTS,
            "patient_clean": True,
            "validation_manifest_relative_path": "../component_role_proxy_fold0_2026-07-12/validation_input_manifest.json",
            "validation_manifest_sha256": EXPECTED_VALIDATION_MANIFEST_SHA256,
            "validation_cases_sha256": EXPECTED_VALIDATION_CASES_SHA256,
            "validation_case_ids_sha256": EXPECTED_VALIDATION_CASE_IDS_SHA256,
            "validation_quartiles_relative_path": "../component_role_proxy_fold0_2026-07-12/healthy_volume_quartiles.tsv",
            "validation_quartiles_sha256": EXPECTED_QUARTILES_SHA256,
            "prelaunch_materialization_relative_path": "prelaunch_schedule_quartiles.json",
            "prelaunch_materialization_sha256": EXPECTED_PRELAUNCH_MATERIALIZATION_SHA256,
            "synthseg_manifest_source": "endpoint_full_1251_case_manifest",
            "synthseg_audit_source": "endpoint_bound_full_1251_case_audit",
            "synthseg_audit_relative_path": "coarse_tissue_corpus_audit.json",
            "synthseg_audit_sha256": EXPECTED_SYNTHSEG_AUDIT_SHA256,
            "synthseg_audit_semantic_sha256": EXPECTED_SYNTHSEG_AUDIT_SEMANTIC_SHA256,
            "synthseg_audit_rows_sha256": EXPECTED_SYNTHSEG_AUDIT_ROWS_SHA256,
            "synthseg_filename": "{case_id}-synthseg.nii.gz",
        },
        "gate data",
    )
    _exact_mapping(
        value.get("evaluation"),
        {
            "cases": EXPECTED_CASES,
            "arms": list(ARMS),
            "forward_count_per_arm": EXPECTED_FORWARDS_PER_ARM,
            "total_forward_count": EXPECTED_TOTAL_FORWARDS,
            "mode": "eval",
            "parameter_input_and_output_dtype": "float32",
            "autocast": False,
            "tf32": False,
            "normalization": "voided_raw_max_clip_nonnegative_then_map_to_minus1_plus1",
            "crop": list(EXPECTED_CROP),
            "crop_center": "full_provided_union_mask",
            "paste": "hard_only_inside_full_provided_union_mask",
            "image_metric_mask": "mask-healthy",
            "image_metrics": list(IMAGE_METRICS),
            "official_scorer_sha256": EXPECTED_SCORER_SHA256,
            "tissue_metric": "four_class_macro_soft_dice",
            "tissue_metric_mask": "mask-healthy",
            "tissue_classes": list(TISSUE_CLASS_NAMES),
            "tissue_smoothing": TISSUE_SMOOTH,
            "quartile_source": "frozen_provided_healthy_mask_volume_assignment",
        },
        "gate evaluation",
    )
    _exact_mapping(
        value.get("bootstrap"),
        {
            "replicates": EXPECTED_BOOTSTRAP_REPLICATES,
            "seed": EXPECTED_BOOTSTRAP_SEED,
            "generator": "numpy.random.default_rng_PCG64",
            "sampling_unit": "patient",
            "patient_order": "ASCII_sorted_unique_patient_ids",
            "estimand": "case_weighted_mean_paired_delta",
            "interval": "percentile_95_linear",
        },
        "gate bootstrap",
    )
    _exact_mapping(value.get("promotion_gate"), GATE_THRESHOLDS, "promotion thresholds")
    _exact_mapping(
        value.get("selection_policy"),
        {
            "c_vs_b_tie_break": C_VS_B_TIE_BREAK,
            "c_preferred_only_if_c_passes_vs_a_and_both_c_vs_b_ssim_checks_pass": True,
            "otherwise_b_preferred_only_if_b_passes_vs_a": True,
            "neither_passes_result": "reject_method",
            "pass_authorizes": "design_fresh_fold_clean_long_run_only",
            "pass_does_not_authorize_submission": True,
            "rerun_or_alternate_endpoint_on_failure": False,
        },
        "gate selection policy",
    )
    _exact_mapping(
        value.get("integrity"),
        {
            "failure_result": "invalid_failed_screen",
            "all_artifacts_stable_during_read": True,
            "exact_endpoint_schema_required": True,
            "all_three_arms_required": True,
            "one_forward_per_arm_per_case_required": True,
            "no_partial_metrics_on_failure": True,
        },
        "gate integrity",
    )
    implementation = _require_mapping(value.get("implementation"), "gate implementation")
    expected_implementation_keys = {
        "evaluator",
        "evaluator_sha256",
        "tests",
        "tests_sha256",
        "no_packaging_or_submission_module",
    }
    if set(implementation) != expected_implementation_keys:
        raise ValueError("gate implementation keys mismatch")
    _expect(
        implementation.get("evaluator"),
        "scripts/eval_void_local_structure_abc.py",
        "gate evaluator path",
    )
    _expect(
        implementation.get("tests"),
        "scripts/test_eval_void_local_structure_abc.py",
        "gate test path",
    )
    _expect(
        implementation.get("no_packaging_or_submission_module"),
        True,
        "gate no-submission implementation assertion",
    )
    root = Path(__file__).resolve().parents[1]
    _expect(
        _require_sha256(implementation.get("evaluator_sha256"), "gate evaluator SHA256"),
        P.streamed_sha256(root / str(implementation["evaluator"])),
        "current evaluator SHA256",
    )
    _expect(
        _require_sha256(implementation.get("tests_sha256"), "gate test SHA256"),
        P.streamed_sha256(root / str(implementation["tests"])),
        "current evaluator-test SHA256",
    )
    return value


def _patient_id(case_id: str) -> str:
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("case IDs must be non-empty strings")
    patient = case_id.rsplit("-", 1)[0]
    if patient == case_id or not patient:
        raise ValueError(f"case ID does not contain a scan suffix: {case_id!r}")
    return patient


def _validate_case_ids(values: object, label: str, expected_count: int) -> list[str]:
    raw = _require_sequence(values, label)
    if len(raw) != expected_count:
        raise ValueError(f"{label} requires {expected_count} entries, got {len(raw)}")
    if any(not isinstance(value, str) or not value for value in raw):
        raise ValueError(f"{label} must contain non-empty strings")
    result = [str(value) for value in raw]
    if len(set(result)) != len(result):
        raise ValueError(f"{label} contains duplicate case IDs")
    return result


def _validate_synthseg_manifest(records: object) -> dict[str, dict[str, object]]:
    raw_records = _require_sequence(records, "endpoint SynthSeg manifest")
    if len(raw_records) != EXPECTED_ALL_CASES:
        raise ValueError(
            f"endpoint SynthSeg manifest requires {EXPECTED_ALL_CASES} records"
        )
    by_id: dict[str, dict[str, object]] = {}
    for index, raw in enumerate(raw_records):
        record = _require_mapping(raw, f"SynthSeg record {index}")
        if set(record) != EXPECTED_SYNTHSEG_RECORD_KEYS:
            raise ValueError(f"SynthSeg record {index} keys mismatch")
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"SynthSeg record {index} has invalid case_id")
        if case_id in by_id:
            raise ValueError(f"duplicate SynthSeg record: {case_id}")
        path = record.get("path")
        if not isinstance(path, str) or not os.path.isabs(path):
            raise ValueError(f"{case_id}: SynthSeg path must be absolute")
        _require_sha256(record.get("sha256"), f"{case_id} SynthSeg SHA256")
        _expect(record.get("shape"), list(D.VOLUME_SHAPE), f"{case_id} SynthSeg shape")
        _require_sha256(record.get("affine_sha256"), f"{case_id} affine SHA256")
        labels = _require_sequence(record.get("allowed_labels"), f"{case_id} allowed labels")
        if any(isinstance(label, bool) or not isinstance(label, int) for label in labels):
            raise ValueError(f"{case_id}: allowed labels must be integers")
        if labels != sorted(set(labels)):
            raise ValueError(f"{case_id}: allowed labels must be sorted and unique")
        if not set(labels).issubset(T.ALLOWED_ASEG_LABELS):
            raise ValueError(f"{case_id}: endpoint manifest contains unknown SynthSeg labels")
        by_id[case_id] = record
    return by_id


def validate_endpoint_metadata(
    endpoint: object,
    *,
    expected_train_case_ids: Sequence[str] | None = None,
    expected_validation_case_ids: Sequence[str] | None = None,
    expected_all_case_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """Validate the exact single-endpoint metadata and all three arm roles."""

    value = _require_mapping(endpoint, "A/B/C endpoint")
    C.validate_endpoint_schema(value)
    if set(value) != EXPECTED_ENDPOINT_KEYS:
        raise ValueError(
            f"endpoint top-level keys mismatch: {sorted(set(value) ^ EXPECTED_ENDPOINT_KEYS)}"
        )
    _expect(value.get("schema"), ENDPOINT_SCHEMA, "endpoint schema")
    _expect(value.get("status"), ENDPOINT_STATUS, "endpoint status")
    _expect(
        value.get("source_checkpoint_sha256"),
        EXPECTED_SOURCE_CHECKPOINT_SHA256,
        "endpoint source checkpoint",
    )
    _require_int(value.get("optimizer_updates"), "endpoint updates", EXPECTED_UPDATES)

    split = _require_mapping(value.get("split"), "endpoint split")
    if set(split) != EXPECTED_ENDPOINT_SPLIT_KEYS:
        raise ValueError("endpoint split keys mismatch")
    _require_int(split.get("fold"), "endpoint fold", EXPECTED_FOLD)
    _require_int(split.get("folds"), "endpoint folds", EXPECTED_FOLDS)
    _require_int(split.get("split_seed"), "endpoint split seed", EXPECTED_SPLIT_SEED)
    _require_int(split.get("train_count"), "endpoint train count", EXPECTED_TRAINING_CASES)
    _require_int(split.get("validation_count"), "endpoint validation count", EXPECTED_CASES)
    train_ids = _validate_case_ids(
        split.get("train_case_ids"), "endpoint train IDs", EXPECTED_TRAINING_CASES
    )
    validation_ids = _validate_case_ids(
        split.get("validation_case_ids"), "endpoint validation IDs", EXPECTED_CASES
    )
    _expect(split.get("no_patient_overlap"), True, "endpoint patient isolation")
    if set(train_ids) & set(validation_ids):
        raise ValueError("endpoint train and validation case IDs overlap")
    if {_patient_id(value) for value in train_ids} & {
        _patient_id(value) for value in validation_ids
    }:
        raise ValueError("endpoint train and validation patient IDs overlap")
    if len({_patient_id(value) for value in train_ids}) != EXPECTED_TRAINING_PATIENTS:
        raise ValueError("endpoint training patient count mismatch")
    if len({_patient_id(value) for value in validation_ids}) != EXPECTED_PATIENTS:
        raise ValueError("endpoint validation patient count mismatch")
    if expected_train_case_ids is not None:
        _expect(train_ids, list(expected_train_case_ids), "endpoint ordered training IDs")
    if expected_validation_case_ids is not None:
        _expect(
            validation_ids,
            list(expected_validation_case_ids),
            "endpoint ordered validation IDs",
        )

    for name in ("schedule", "quartiles", "execution", "rng"):
        if not _require_mapping(value.get(name), f"endpoint {name}"):
            raise ValueError(f"endpoint {name} must not be empty")

    arms = _require_mapping(value.get("arms"), "endpoint arms")
    if tuple(arms) != ARMS or set(arms) != set(ARMS):
        raise ValueError(f"endpoint arms must be exactly {ARMS} in order")
    for arm in ARMS:
        record = _require_mapping(arms[arm], f"endpoint arm {arm}")
        if set(record) != EXPECTED_ENDPOINT_ARM_KEYS:
            raise ValueError(f"endpoint arm {arm} keys mismatch")
        if not _require_mapping(record.get("model"), f"endpoint {arm} model"):
            raise ValueError(f"endpoint {arm} model state must not be empty")
        if not _require_mapping(record.get("base_optimizer"), f"endpoint {arm} base optimizer"):
            raise ValueError(f"endpoint {arm} base optimizer must not be empty")
        if not _require_mapping(record.get("aux_optimizer"), f"endpoint {arm} aux optimizer"):
            raise ValueError(f"endpoint {arm} auxiliary optimizer must not be empty")
        if not _require_mapping(record.get("training_totals"), f"endpoint {arm} totals"):
            raise ValueError(f"endpoint {arm} training totals must not be empty")

    provenance = _require_mapping(value.get("provenance"), "endpoint provenance")
    if set(provenance) != EXPECTED_ENDPOINT_PROVENANCE_KEYS:
        raise ValueError("endpoint provenance keys mismatch")
    for path_key in (
        "source_checkpoint_path",
        "mask_root",
        "mask_manifest_path",
        "synthseg_root",
        "synthseg_audit_path",
    ):
        path = provenance.get(path_key)
        if not isinstance(path, str) or not os.path.isabs(path):
            raise ValueError(f"endpoint provenance {path_key} must be absolute")
    _require_sha256(provenance.get("mask_manifest_sha256"), "mask manifest SHA256")
    _expect(
        _require_sha256(provenance.get("synthseg_audit_sha256"), "SynthSeg audit SHA256"),
        EXPECTED_SYNTHSEG_AUDIT_SHA256,
        "frozen SynthSeg audit SHA256",
    )
    _expect(
        _require_sha256(
        provenance.get("synthseg_audit_semantic_sha256"),
        "SynthSeg audit semantic SHA256",
        ),
        EXPECTED_SYNTHSEG_AUDIT_SEMANTIC_SHA256,
        "frozen SynthSeg audit semantic SHA256",
    )
    synthseg_by_id = _validate_synthseg_manifest(provenance.get("synthseg_manifest"))
    _expect(
        canonical_json_sha256(provenance["synthseg_manifest"]),
        provenance.get("synthseg_manifest_semantic_sha256"),
        "SynthSeg manifest semantic SHA256",
    )
    _require_sha256(
        provenance.get("synthseg_manifest_semantic_sha256"),
        "SynthSeg manifest semantic SHA256",
    )
    training_inputs = _require_sequence(
        provenance.get("training_input_manifest"),
        "endpoint training-input manifest",
    )
    if len(training_inputs) != EXPECTED_TRAINING_CASES:
        raise ValueError("endpoint training-input manifest must contain 1,001 cases")
    seen_training_paths: set[str] = set()
    for index, raw in enumerate(training_inputs):
        record = _require_mapping(raw, f"endpoint training input {index}")
        if set(record) != EXPECTED_TRAINING_INPUT_RECORD_KEYS:
            raise ValueError(f"endpoint training input {index} keys mismatch")
        _expect(record.get("case_id"), train_ids[index], "ordered training-input case ID")
        _expect(record.get("shape"), list(D.VOLUME_SHAPE), "training-input shape")
        for path_key in ("t1n_path", "mask_unhealthy_path"):
            path = record.get(path_key)
            if (
                not isinstance(path, str)
                or not os.path.isabs(path)
                or path in seen_training_paths
            ):
                raise ValueError(f"endpoint training input {index} has an invalid path")
            seen_training_paths.add(path)
        for hash_key in ("t1n_sha256", "mask_unhealthy_sha256", "affine_sha256"):
            _require_sha256(record.get(hash_key), f"endpoint training input {index} {hash_key}")
    training_input_semantic = _require_sha256(
        provenance.get("training_input_manifest_semantic_sha256"),
        "training-input manifest semantic SHA256",
    )
    _expect(
        canonical_json_sha256(training_inputs),
        training_input_semantic,
        "training-input manifest semantic SHA256",
    )
    code = _require_mapping(provenance.get("code_sha256"), "endpoint code SHA256")
    if not code:
        raise ValueError("endpoint code SHA256 mapping must not be empty")
    for name, digest in code.items():
        if not isinstance(name, str) or not name:
            raise ValueError("endpoint code names must be non-empty strings")
        _require_sha256(digest, f"endpoint code {name}")

    expected_ids = (
        list(expected_all_case_ids)
        if expected_all_case_ids is not None
        else [*train_ids, *validation_ids]
    )
    if expected_all_case_ids is not None:
        _expect(list(synthseg_by_id), expected_ids, "ordered endpoint SynthSeg case IDs")
    else:
        _expect(set(synthseg_by_id), set(expected_ids), "endpoint SynthSeg case IDs")
    return value


def validate_endpoint_code_hashes(
    endpoint: Mapping[str, object]
) -> tuple[dict[str, str], dict[str, str]]:
    provenance = _require_mapping(endpoint.get("provenance"), "endpoint provenance")
    expected = _require_mapping(provenance.get("code_sha256"), "endpoint code SHA256")
    if set(expected) != set(EXPECTED_ENDPOINT_CODE_FILES):
        raise ValueError("endpoint code SHA256 file set differs from the frozen trainer")
    scripts = Path(__file__).resolve().parent
    paths = {name: str((scripts / name).resolve()) for name in EXPECTED_ENDPOINT_CODE_FILES}
    observed = {name: P.streamed_sha256(path) for name, path in paths.items()}
    _expect(observed, expected, "endpoint-bound training code SHA256")
    return paths, observed


def assign_validation_quartiles(
    case_ids: Sequence[str], healthy_voxels: Sequence[int]
) -> dict[str, str]:
    """Apply the frozen stable rank and numpy.array_split quartile rule."""

    if not case_ids or len(case_ids) != len(healthy_voxels):
        raise ValueError("quartile inputs must be equal and non-empty")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("quartile case IDs must be unique")
    volumes = []
    for value in healthy_voxels:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
            raise ValueError("healthy voxel counts must be positive integers")
        volumes.append(int(value))
    order = sorted(range(len(case_ids)), key=lambda index: (volumes[index], case_ids[index]))
    result: dict[str, str] = {}
    for index, selected in enumerate(np.array_split(np.asarray(order, dtype=np.int64), 4), 1):
        for raw_case_index in selected:
            result[str(case_ids[int(raw_case_index)])] = f"Q{index}"
    return result


def patient_cluster_bootstrap_interval(
    deltas: Sequence[float],
    patient_ids: Sequence[str],
    *,
    replicates: int = EXPECTED_BOOTSTRAP_REPLICATES,
    seed: int = EXPECTED_BOOTSTRAP_SEED,
) -> list[float]:
    """Resample patients while retaining the case-weighted paired estimand."""

    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(patient_ids) or not len(values):
        raise ValueError("bootstrap inputs must be equal, non-empty one-dimensional sequences")
    if not np.all(np.isfinite(values)):
        raise ValueError("bootstrap deltas must be finite")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates <= 0:
        raise ValueError("bootstrap replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("bootstrap seed must be a nonnegative integer")
    groups: dict[str, list[float]] = {}
    for delta, patient in zip(values, patient_ids):
        if not isinstance(patient, str) or not patient:
            raise ValueError("bootstrap patient IDs must be non-empty strings")
        groups.setdefault(patient, []).append(float(delta))
    ordered = sorted(groups)
    sums = np.asarray([sum(groups[patient]) for patient in ordered], dtype=np.float64)
    counts = np.asarray([len(groups[patient]) for patient in ordered], dtype=np.float64)
    rng = np.random.default_rng(seed)
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("numpy.default_rng is not using PCG64")
    chunks = []
    remaining = replicates
    while remaining:
        size = min(remaining, 1000)
        sampled = rng.integers(0, len(ordered), size=(size, len(ordered)), endpoint=False)
        chunks.append(sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1))
        remaining -= size
    lower, upper = np.quantile(
        np.concatenate(chunks), [0.025, 0.975], method="linear"
    )
    return [float(lower), float(upper)]


def _metric_record(comparison: Mapping[str, object], metric: str) -> dict[str, object]:
    image = _require_mapping(comparison.get("image"), "comparison image metrics")
    return _require_mapping(image.get(metric), f"comparison image metric {metric}")


def apply_candidate_gate(
    comparison_vs_image_only: Mapping[str, object],
    quartile_comparisons_vs_image_only: Mapping[str, Mapping[str, object]],
    candidate: str,
) -> dict[str, object]:
    """Apply all seven frozen checks for B or C versus A."""

    if candidate not in (AUX_ONLY, AUX_FEEDBACK):
        raise ValueError("candidate gate is defined only for aux_only or aux_feedback")
    if set(quartile_comparisons_vs_image_only) != set(QUARTILES):
        raise ValueError("candidate gate requires exactly Q1-Q4 comparisons")
    ssim = _metric_record(comparison_vs_image_only, "ssim")
    mse = _metric_record(comparison_vs_image_only, "mse")
    interval = ssim.get("patient_cluster_bootstrap_95")
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("candidate gate requires a two-sided SSIM bootstrap interval")
    tissue = _require_mapping(
        comparison_vs_image_only.get("tissue_macro_soft_dice"),
        "comparison tissue metric",
    )
    mean_ssim = _require_finite(ssim.get("mean_delta"), "mean SSIM delta")
    ssim_lower = _require_finite(interval[0], "SSIM bootstrap lower bound")
    mean_mse = _require_finite(mse.get("mean_delta"), "mean MSE delta")
    tissue_mean = _require_finite(tissue.get("candidate_mean"), "candidate tissue mean")
    tissue_delta = _require_finite(tissue.get("mean_delta"), "tissue mean delta")
    quartile_ssim = {
        quartile: _require_finite(
            _metric_record(quartile_comparisons_vs_image_only[quartile], "ssim").get(
                "mean_delta"
            ),
            f"{quartile} mean SSIM delta",
        )
        for quartile in QUARTILES
    }
    checks = {
        "mean_delta_ssim": mean_ssim >= GATE_THRESHOLDS["mean_delta_ssim_minimum"],
        "patient_bootstrap_ssim_lower": (
            ssim_lower
            > GATE_THRESHOLDS["patient_bootstrap_ssim_lower_strictly_above"]
        ),
        "mean_delta_mse": mean_mse <= GATE_THRESHOLDS["mean_delta_mse_maximum"],
        "q4_mean_delta_ssim": (
            quartile_ssim["Q4"] >= GATE_THRESHOLDS["q4_mean_delta_ssim_minimum"]
        ),
        "q1_mean_delta_ssim": (
            quartile_ssim["Q1"]
            >= GATE_THRESHOLDS["q1_q3_each_mean_delta_ssim_minimum"]
        ),
        "q2_mean_delta_ssim": (
            quartile_ssim["Q2"]
            >= GATE_THRESHOLDS["q1_q3_each_mean_delta_ssim_minimum"]
        ),
        "q3_mean_delta_ssim": (
            quartile_ssim["Q3"]
            >= GATE_THRESHOLDS["q1_q3_each_mean_delta_ssim_minimum"]
        ),
        "mean_tissue_macro_soft_dice": (
            tissue_mean
            >= GATE_THRESHOLDS["mean_tissue_macro_soft_dice_minimum"]
        ),
        "mean_tissue_macro_soft_dice_delta": (
            tissue_delta
            >= GATE_THRESHOLDS["mean_tissue_macro_soft_dice_delta_minimum"]
        ),
    }
    return {
        "candidate": candidate,
        "reference": IMAGE_ONLY,
        "predeclared": dict(GATE_THRESHOLDS),
        "observed": {
            "mean_delta_ssim": mean_ssim,
            "patient_bootstrap_ssim_lower": ssim_lower,
            "mean_delta_mse": mean_mse,
            "quartile_mean_delta_ssim": quartile_ssim,
            "mean_tissue_macro_soft_dice": tissue_mean,
            "mean_tissue_macro_soft_dice_delta": tissue_delta,
        },
        "checks": checks,
        "all_checks_required": True,
        "pass": all(checks.values()),
    }


def apply_screen_selection(
    b_gate: Mapping[str, object],
    c_gate: Mapping[str, object],
    c_minus_b: Mapping[str, object],
    c_minus_b_q4: Mapping[str, object],
) -> dict[str, object]:
    """Apply the frozen C-vs-B tie-break and return a non-submission decision."""

    _expect(b_gate.get("candidate"), AUX_ONLY, "B gate candidate")
    _expect(c_gate.get("candidate"), AUX_FEEDBACK, "C gate candidate")
    c_vs_b_mean = _require_finite(
        _metric_record(c_minus_b, "ssim").get("mean_delta"), "C-vs-B mean SSIM"
    )
    c_vs_b_q4_value = _require_finite(
        _metric_record(c_minus_b_q4, "ssim").get("mean_delta"),
        "C-vs-B Q4 mean SSIM",
    )
    tie_checks = {
        "mean_delta_ssim": c_vs_b_mean >= C_VS_B_TIE_BREAK["mean_delta_ssim_minimum"],
        "q4_mean_delta_ssim": (
            c_vs_b_q4_value >= C_VS_B_TIE_BREAK["q4_mean_delta_ssim_minimum"]
        ),
    }
    c_preferred = bool(c_gate.get("pass")) and all(tie_checks.values())
    b_preferred = not c_preferred and bool(b_gate.get("pass"))
    if c_preferred:
        selected: str | None = AUX_FEEDBACK
    elif b_preferred:
        selected = AUX_ONLY
    else:
        selected = None
    return {
        "c_vs_b_tie_break": {
            "predeclared": dict(C_VS_B_TIE_BREAK),
            "observed": {
                "mean_delta_ssim": c_vs_b_mean,
                "q4_mean_delta_ssim": c_vs_b_q4_value,
            },
            "checks": tie_checks,
            "pass": all(tie_checks.values()),
        },
        "selected_arm": selected,
        "result": "pass" if selected is not None else "reject_method",
        "authorizes": (
            "design_fresh_fold_clean_long_run_only" if selected is not None else "nothing"
        ),
        "leaderboard_submission_authorized": False,
        "packaging_authorized": False,
        "screen_endpoint_submittable": False,
    }


def integrity_failure_report(error: Exception) -> dict[str, object]:
    """Return the only permitted outcome after an integrity failure."""

    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "invalid",
        "screen": {
            "result": "invalid_failed_screen",
            "selected_arm": None,
            "leaderboard_submission_authorized": False,
            "packaging_authorized": False,
            "screen_endpoint_submittable": False,
        },
        "failure": {"type": type(error).__name__, "message": str(error)},
    }


def load_validation_manifest(
    gate_path: str | Path, gate: Mapping[str, object]
) -> tuple[dict[str, dict[str, object]], str, str]:
    data = _require_mapping(gate.get("data"), "gate data")
    path = (
        Path(gate_path).resolve().parent
        / str(data["validation_manifest_relative_path"])
    ).resolve()
    payload, file_hash = stable_json_load(path, "frozen validation manifest")
    _expect(file_hash, EXPECTED_VALIDATION_MANIFEST_SHA256, "validation manifest SHA256")
    _expect(payload.get("schema"), "brats_component_role_validation_inputs_v1", "manifest schema")
    _require_int(payload.get("case_count"), "manifest cases", EXPECTED_CASES)
    _require_int(payload.get("patient_count"), "manifest patients", EXPECTED_PATIENTS)
    _require_int(payload.get("file_count"), "manifest files", EXPECTED_CASES * len(INPUT_SUFFIXES))
    _expect(payload.get("roles"), list(INPUT_SUFFIXES), "manifest input roles")
    _expect(
        payload.get("validation_case_ids_sha256"),
        EXPECTED_VALIDATION_CASE_IDS_SHA256,
        "manifest case-ID SHA256",
    )
    _expect(
        payload.get("cases_sha256"),
        EXPECTED_VALIDATION_CASES_SHA256,
        "manifest cases SHA256",
    )
    cases = _require_sequence(payload.get("cases"), "manifest cases")
    _expect(canonical_json_sha256(cases), EXPECTED_VALIDATION_CASES_SHA256, "manifest cases digest")
    by_id: dict[str, dict[str, object]] = {}
    for index, raw in enumerate(cases):
        row = _require_mapping(raw, f"manifest case {index}")
        if set(row) != {"case_id", "patient_id", "sha256"}:
            raise ValueError(f"manifest case {index} keys mismatch")
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in by_id:
            raise ValueError(f"manifest case {index} has invalid or duplicate case_id")
        _expect(row.get("patient_id"), _patient_id(case_id), f"{case_id} patient ID")
        hashes = _require_mapping(row.get("sha256"), f"{case_id} input hashes")
        if set(hashes) != set(INPUT_SUFFIXES):
            raise ValueError(f"{case_id} manifest input roles mismatch")
        for suffix in INPUT_SUFFIXES:
            _require_sha256(hashes[suffix], f"{case_id} {suffix} SHA256")
        by_id[case_id] = row
    _expect(len(by_id), EXPECTED_CASES, "manifest unique cases")
    return by_id, str(path), file_hash


def load_prelaunch_materialization(
    gate_path: str | Path, gate: Mapping[str, object]
) -> tuple[dict[str, object], str, str]:
    """Validate the source-derived schedule/quartiles frozen before outcomes."""

    data = _require_mapping(gate.get("data"), "gate data")
    path = (
        Path(gate_path).resolve().parent
        / str(data["prelaunch_materialization_relative_path"])
    ).resolve()
    payload, file_hash = stable_json_load(path, "prelaunch schedule/quartile materialization")
    _expect(
        file_hash,
        EXPECTED_PRELAUNCH_MATERIALIZATION_SHA256,
        "prelaunch materialization SHA256",
    )
    _expect(
        file_hash,
        data.get("prelaunch_materialization_sha256"),
        "gate-bound prelaunch materialization SHA256",
    )
    expected_keys = {
        "schema",
        "status",
        "source_checkpoint_path",
        "source_checkpoint_sha256",
        "source_loader_rng_state_raw_sha256",
        "mask_manifest_path",
        "mask_manifest_sha256",
        "optimizer_updates",
        "schedule_construction",
        "schedule_records_semantic_sha256",
        "schedule_first_10_dataset_indices",
        "schedule_generator_final_raw_sha256",
        "quartile_construction",
        "quartile_records_semantic_sha256",
        "quartile_counts",
        "code_sha256",
        "training_launched",
        "evaluation_launched",
        "submission_authorized",
    }
    if set(payload) != expected_keys:
        raise ValueError("prelaunch materialization keys mismatch")
    _expect(
        payload.get("schema"),
        "brats_void_local_structure_prelaunch_materialization_v1",
        "prelaunch materialization schema",
    )
    _expect(payload.get("status"), "preoutcome_contract_only", "prelaunch status")
    _expect(
        payload.get("source_checkpoint_sha256"),
        EXPECTED_SOURCE_CHECKPOINT_SHA256,
        "prelaunch source checkpoint",
    )
    _expect(
        payload.get("source_loader_rng_state_raw_sha256"),
        EXPECTED_SOURCE_LOADER_RNG_STATE_RAW_SHA256,
        "prelaunch source loader RNG",
    )
    _expect(
        payload.get("mask_manifest_sha256"),
        C.FOLD_CLEAN_MANIFEST_SHA256,
        "prelaunch mask manifest",
    )
    _require_int(payload.get("optimizer_updates"), "prelaunch updates", EXPECTED_UPDATES)
    _expect(payload.get("schedule_construction"), C.SCHEDULE_CONSTRUCTION, "prelaunch schedule")
    _expect(
        payload.get("schedule_records_semantic_sha256"),
        C.EXPECTED_SCHEDULE_SEMANTIC_SHA256,
        "prelaunch schedule semantic SHA256",
    )
    _expect(
        payload.get("schedule_first_10_dataset_indices"),
        [323, 3452, 4983, 818, 3048, 249, 857, 3386, 1839, 3073],
        "prelaunch schedule prefix",
    )
    _expect(
        payload.get("schedule_generator_final_raw_sha256"),
        C.EXPECTED_SCHEDULE_GENERATOR_FINAL_STATE_SHA256,
        "prelaunch schedule-generator final state",
    )
    _expect(
        payload.get("quartile_construction"),
        C.QUARTILE_CONSTRUCTION,
        "prelaunch quartile construction",
    )
    _expect(
        payload.get("quartile_records_semantic_sha256"),
        C.EXPECTED_QUARTILES_SEMANTIC_SHA256,
        "prelaunch quartile semantic SHA256",
    )
    _expect(
        payload.get("quartile_counts"),
        {"Q1": 1252, "Q2": 1251, "Q3": 1251, "Q4": 1251},
        "prelaunch quartile counts",
    )
    for path_key in ("source_checkpoint_path", "mask_manifest_path"):
        if not isinstance(payload.get(path_key), str) or not os.path.isabs(payload[path_key]):
            raise ValueError(f"prelaunch {path_key} must be absolute")
    code = _require_mapping(payload.get("code_sha256"), "prelaunch code SHA256")
    if not code:
        raise ValueError("prelaunch code SHA256 mapping must not be empty")
    for name, digest in code.items():
        if not isinstance(name, str) or not name:
            raise ValueError("prelaunch code names must be non-empty strings")
        _require_sha256(digest, f"prelaunch code {name}")
    for field in ("training_launched", "evaluation_launched", "submission_authorized"):
        _expect(payload.get(field), False, f"prelaunch {field}")
    if P.streamed_sha256(path) != file_hash:
        raise RuntimeError("prelaunch materialization changed while being validated")
    return payload, str(path), file_hash


def load_endpoint_synthseg_audit(
    endpoint: Mapping[str, object], expected_all_case_ids: Sequence[str]
) -> tuple[dict[str, object], str, str]:
    """Bind the endpoint manifest to the frozen full-corpus tissue audit."""

    provenance = _require_mapping(endpoint.get("provenance"), "endpoint provenance")
    audit_path = os.path.realpath(str(provenance["synthseg_audit_path"]))
    audit, file_hash = stable_json_load(audit_path, "frozen SynthSeg corpus audit")
    _expect(file_hash, provenance["synthseg_audit_sha256"], "SynthSeg audit file SHA256")
    _expect(file_hash, EXPECTED_SYNTHSEG_AUDIT_SHA256, "frozen SynthSeg audit SHA256")
    _expect(audit.get("schema"), "brats_coarse_tissue_corpus_audit_v1", "SynthSeg audit schema")
    semantic = _require_sha256(audit.get("semantic_sha256"), "SynthSeg audit semantic SHA256")
    semantic_payload = dict(audit)
    del semantic_payload["semantic_sha256"]
    _expect(
        canonical_json_sha256(semantic_payload),
        semantic,
        "recomputed SynthSeg audit semantic SHA256",
    )
    _expect(
        semantic,
        provenance["synthseg_audit_semantic_sha256"],
        "endpoint-bound SynthSeg audit semantic SHA256",
    )
    _expect(
        semantic,
        EXPECTED_SYNTHSEG_AUDIT_SEMANTIC_SHA256,
        "frozen SynthSeg audit semantic SHA256",
    )
    _require_int(audit.get("cases"), "SynthSeg audit cases", EXPECTED_ALL_CASES)
    _require_int(audit.get("expected_cases"), "SynthSeg audit expected cases", EXPECTED_ALL_CASES)
    _require_int(audit.get("training_cases"), "SynthSeg audit training cases", EXPECTED_TRAINING_CASES)
    _require_int(audit.get("validation_cases"), "SynthSeg audit validation cases", EXPECTED_CASES)
    _require_int(audit.get("fold"), "SynthSeg audit fold", EXPECTED_FOLD)
    _require_int(audit.get("folds"), "SynthSeg audit folds", EXPECTED_FOLDS)
    _require_int(audit.get("split_seed"), "SynthSeg audit split seed", EXPECTED_SPLIT_SEED)
    _expect(audit.get("all_inputs_stable"), True, "SynthSeg audit stable inputs")
    _expect(audit.get("training_launched"), False, "SynthSeg audit training state")
    _expect(audit.get("evaluation_launched"), False, "SynthSeg audit evaluation state")
    _expect(audit.get("submission_authorized"), False, "SynthSeg audit submission state")
    _expect(
        audit.get("allowed_aseg_labels"),
        sorted(T.ALLOWED_ASEG_LABELS),
        "SynthSeg audit allowed labels",
    )
    rows = _require_sequence(audit.get("rows"), "SynthSeg audit rows")
    if len(rows) != EXPECTED_ALL_CASES:
        raise ValueError("SynthSeg audit must contain exactly 1,251 rows")
    _expect(
        canonical_json_sha256(rows),
        audit.get("rows_sha256"),
        "recomputed SynthSeg audit rows SHA256",
    )
    _expect(
        audit.get("rows_sha256"),
        EXPECTED_SYNTHSEG_AUDIT_ROWS_SHA256,
        "frozen SynthSeg audit rows SHA256",
    )
    structure_root = audit.get("structure_root")
    if not isinstance(structure_root, str) or not os.path.isabs(structure_root):
        raise ValueError("SynthSeg audit structure_root must be absolute")
    data_root = audit.get("data_root")
    if not isinstance(data_root, str) or not os.path.isabs(data_root):
        raise ValueError("SynthSeg audit data_root must be absolute")
    manifest = {
        str(record["case_id"]): record
        for record in _require_sequence(
            provenance.get("synthseg_manifest"), "endpoint SynthSeg manifest"
        )
    }
    training_input_records = _require_sequence(
        provenance.get("training_input_manifest"),
        "endpoint training-input manifest",
    )
    training_inputs = {
        str(record.get("case_id")): record
        for record in training_input_records
        if isinstance(record, Mapping)
    }
    if len(training_inputs) != EXPECTED_TRAINING_CASES:
        raise ValueError("endpoint training-input manifest case count differs")
    endpoint_train_ids = _validate_case_ids(
        _require_mapping(endpoint.get("split"), "endpoint split").get("train_case_ids"),
        "endpoint train IDs",
        EXPECTED_TRAINING_CASES,
    )
    _expect(
        [str(record.get("case_id")) for record in training_input_records],
        endpoint_train_ids,
        "ordered endpoint training-input case IDs",
    )
    observed_ids = []
    audited_training_ids = []
    for index, raw in enumerate(rows):
        row = _require_mapping(raw, f"SynthSeg audit row {index}")
        if set(row) != {"case_id", "role", "t1n", "mask_healthy", "structure"}:
            raise ValueError(f"SynthSeg audit row {index} keys mismatch")
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or case_id not in manifest:
            raise ValueError(f"SynthSeg audit row {index} has an unknown case ID")
        observed_ids.append(case_id)
        role = row.get("role")
        if role not in ("training", "validation"):
            raise ValueError(f"{case_id}: SynthSeg audit role must be training or validation")
        _require_mapping(row.get("t1n"), f"{case_id} audited T1")
        _require_mapping(row.get("mask_healthy"), f"{case_id} audited healthy mask")
        structure = _require_mapping(row.get("structure"), f"{case_id} audited structure")
        if set(structure) != {"path", "bytes", "sha256", "labels"}:
            raise ValueError(f"{case_id}: SynthSeg audit structure keys mismatch")
        if (
            isinstance(structure.get("bytes"), bool)
            or not isinstance(structure.get("bytes"), int)
            or int(structure["bytes"]) <= 0
        ):
            raise ValueError(f"{case_id}: invalid audited SynthSeg byte count")
        endpoint_record = manifest[case_id]
        _expect(
            os.path.realpath(os.path.join(structure_root, str(structure.get("path")))),
            os.path.realpath(str(endpoint_record["path"])),
            f"{case_id} audited SynthSeg path",
        )
        _expect(
            structure.get("sha256"), endpoint_record["sha256"], f"{case_id} audited SHA256"
        )
        _expect(
            structure.get("labels"),
            endpoint_record["allowed_labels"],
            f"{case_id} audited labels",
        )
        if role == "training":
            audited_training_ids.append(case_id)
            if case_id not in training_inputs:
                raise ValueError(f"{case_id}: audited training case lacks an input binding")
            t1n = _require_mapping(row.get("t1n"), f"{case_id} audited T1")
            if set(t1n) != {"path", "bytes", "sha256"}:
                raise ValueError(f"{case_id}: audited T1 keys mismatch")
            training_input = training_inputs[case_id]
            _expect(
                os.path.realpath(os.path.join(data_root, str(t1n.get("path")))),
                os.path.realpath(str(training_input["t1n_path"])),
                f"{case_id} audited training T1 path",
            )
            _expect(
                t1n.get("sha256"),
                training_input["t1n_sha256"],
                f"{case_id} audited training T1 SHA256",
            )
            _expect(
                os.path.realpath(str(training_input["mask_unhealthy_path"])),
                os.path.realpath(
                    os.path.join(
                        data_root,
                        case_id,
                        f"{case_id}-mask-unhealthy.nii.gz",
                    )
                ),
                f"{case_id} training unhealthy-mask path",
            )
        elif case_id in training_inputs:
            raise ValueError(f"{case_id}: validation case appears in training inputs")
    _expect(observed_ids, list(expected_all_case_ids), "ordered SynthSeg audit case IDs")
    _expect(set(audited_training_ids), set(endpoint_train_ids), "audited training case IDs")
    if P.streamed_sha256(audit_path) != file_hash:
        raise RuntimeError("SynthSeg audit changed while being validated")
    return audit, audit_path, file_hash


def rehash_endpoint_training_inputs(
    endpoint: Mapping[str, object],
) -> dict[str, dict[str, str]]:
    """Rehash every training image byte bound into the endpoint."""

    provenance = _require_mapping(endpoint.get("provenance"), "endpoint provenance")
    records = _require_sequence(
        provenance.get("training_input_manifest"),
        "endpoint training-input manifest",
    )
    observed: dict[str, dict[str, str]] = {}
    for index, raw in enumerate(records):
        record = _require_mapping(raw, f"endpoint training input {index}")
        case_id = str(record.get("case_id"))
        if case_id in observed:
            raise ValueError(f"duplicate endpoint training input: {case_id}")
        hashes: dict[str, str] = {}
        for path_key, hash_key, label in (
            ("t1n_path", "t1n_sha256", "T1"),
            ("mask_unhealthy_path", "mask_unhealthy_sha256", "unhealthy mask"),
        ):
            declared_path = str(record.get(path_key))
            path = Path(declared_path)
            if (
                path.is_symlink()
                or not path.is_file()
                or os.path.realpath(declared_path) != declared_path
            ):
                raise FileNotFoundError(
                    f"{case_id}: endpoint-bound {label} is not a canonical regular file"
                )
            digest = P.streamed_sha256(path)
            _expect(digest, record.get(hash_key), f"{case_id} endpoint-bound {label} SHA256")
            hashes[hash_key] = digest
        observed[case_id] = hashes
    if len(observed) != EXPECTED_TRAINING_CASES:
        raise ValueError("endpoint training-input rehash did not cover 1,001 cases")
    return observed


def load_frozen_quartiles(
    gate_path: str | Path, gate: Mapping[str, object]
) -> tuple[dict[str, dict[str, object]], str, str]:
    data = _require_mapping(gate.get("data"), "gate data")
    path = (
        Path(gate_path).resolve().parent
        / str(data["validation_quartiles_relative_path"])
    ).resolve()
    file_hash = P.streamed_sha256(path)
    _expect(file_hash, EXPECTED_QUARTILES_SHA256, "frozen quartile SHA256")
    rows: dict[str, dict[str, object]] = {}
    raw_lines = path.read_text(encoding="ascii").splitlines()
    if len(raw_lines) != EXPECTED_CASES:
        raise ValueError("frozen quartile file must contain exactly 250 rows")
    ordered_case_ids = []
    volumes = []
    for index, line in enumerate(raw_lines):
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"quartile row {index} must have three tab-separated fields")
        quartile, case_id, volume_text = fields
        if quartile not in QUARTILES or not case_id or case_id in rows:
            raise ValueError(f"invalid or duplicate quartile row {index}")
        try:
            volume = int(volume_text)
        except ValueError as error:
            raise ValueError(f"quartile row {index} has invalid volume") from error
        if volume <= 0 or str(volume) != volume_text:
            raise ValueError(f"quartile row {index} has noncanonical volume")
        rows[case_id] = {"quartile": quartile, "healthy_voxels": volume}
        ordered_case_ids.append(case_id)
        volumes.append(volume)
    _expect(
        {case_id: row["quartile"] for case_id, row in rows.items()},
        assign_validation_quartiles(ordered_case_ids, volumes),
        "frozen quartile assignments",
    )
    expected_sizes = {
        f"Q{index}": len(indices)
        for index, indices in enumerate(np.array_split(np.arange(EXPECTED_CASES), 4), 1)
    }
    observed_sizes = {
        quartile: sum(row["quartile"] == quartile for row in rows.values())
        for quartile in QUARTILES
    }
    _expect(observed_sizes, expected_sizes, "frozen quartile sizes")
    if P.streamed_sha256(path) != file_hash:
        raise RuntimeError("frozen quartile file changed while being read")
    return rows, str(path), file_hash


def reconstruct_split(data_root: str | Path) -> dict[str, object]:
    root = os.path.realpath(data_root)
    cases = D.list_cases(root)
    if len(cases) != EXPECTED_ALL_CASES:
        raise ValueError(f"expected {EXPECTED_ALL_CASES} cases, found {len(cases)}")
    folds = D.patient_grouped_folds(cases, folds=EXPECTED_FOLDS, seed=EXPECTED_SPLIT_SEED)
    validation = list(folds[EXPECTED_FOLD])
    training = [case for index, fold in enumerate(folds) if index != EXPECTED_FOLD for case in fold]
    if len(training) != EXPECTED_TRAINING_CASES or len(validation) != EXPECTED_CASES:
        raise ValueError("reconstructed fold-0 case counts changed")
    train_ids = [D.case_id(case) for case in training]
    validation_ids = [D.case_id(case) for case in validation]
    train_patients = {D.patient_id(case) for case in training}
    validation_patients = {D.patient_id(case) for case in validation}
    if train_patients & validation_patients:
        raise ValueError("reconstructed fold has patient leakage")
    _expect(len(train_patients), EXPECTED_TRAINING_PATIENTS, "training patients")
    _expect(len(validation_patients), EXPECTED_PATIENTS, "validation patients")
    return {
        "root": root,
        "all": cases,
        "training": training,
        "validation": validation,
        "all_case_ids": [D.case_id(case) for case in cases],
        "training_case_ids": train_ids,
        "validation_case_ids": validation_ids,
    }


def require_exact_crop_coverage(
    full_mask: np.ndarray,
    crop_slices: tuple[slice, slice, slice],
    label: str,
) -> np.ndarray:
    crop_mask = full_mask[crop_slices]
    covered = int(crop_mask.sum())
    total = int(full_mask.sum())
    if total <= 0 or covered != total:
        raise ValueError(f"{label}: fixed crop coverage is {covered}/{total}")
    if tuple(crop_mask.shape) != EXPECTED_CROP:
        raise ValueError(f"{label}: crop shape changed: {crop_mask.shape}")
    return crop_mask


def compose_hard_paste(
    raw_voided: np.ndarray,
    prediction_crop: np.ndarray,
    full_mask: np.ndarray,
    crop_slices: tuple[slice, slice, slice],
) -> np.ndarray:
    output = np.asarray(raw_voided, dtype=np.float32).copy()
    crop_mask = require_exact_crop_coverage(full_mask, crop_slices, "hard paste")
    if prediction_crop.shape != crop_mask.shape:
        raise ValueError("hard-paste prediction and crop shapes differ")
    view = output[crop_slices]
    view[crop_mask] = prediction_crop[crop_mask]
    output[crop_slices] = view
    if not np.array_equal(output[~full_mask], raw_voided[~full_mask]):
        raise RuntimeError("hard paste changed voxels outside the supplied union mask")
    return output


def _score_official(
    prediction: np.ndarray,
    target: np.ndarray,
    raw_voided: np.ndarray,
    healthy: np.ndarray,
    torch: Any,
    generate_metrics: Any,
) -> dict[str, float]:
    arguments = {
        "prediction": torch.from_numpy(np.ascontiguousarray(prediction[None])).float(),
        "target": torch.from_numpy(np.ascontiguousarray(target[None])).float(),
        "normalization_tensor": torch.from_numpy(
            np.ascontiguousarray(raw_voided[None])
        ).float(),
        "mask": torch.from_numpy(np.ascontiguousarray(healthy[None])),
    }
    with contextlib.redirect_stdout(io.StringIO()):
        raw_metrics = generate_metrics(**arguments)
    result = {key: float(raw_metrics[key]) for key in IMAGE_METRICS}
    if not all(math.isfinite(metric) for metric in result.values()):
        raise RuntimeError(f"official scorer returned non-finite metrics: {result}")
    return result


def tissue_soft_dice_from_logits(
    logits: Any,
    target: Any,
    healthy: Any,
    torch: Any,
) -> dict[str, object]:
    """Compute all-class soft Dice only on selected healthy-void voxels."""

    if not isinstance(logits, torch.Tensor) or logits.ndim != 5:
        raise ValueError("tissue logits must be a rank-5 tensor")
    if tuple(logits.shape[:2]) != (1, len(TISSUE_CLASS_NAMES)):
        raise ValueError("tissue logits must have shape [1,4,D,H,W]")
    if not isinstance(target, torch.Tensor) or target.ndim != 3:
        raise ValueError("tissue target must have shape [D,H,W]")
    if not isinstance(healthy, torch.Tensor) or healthy.ndim != 3:
        raise ValueError("healthy mask must have shape [D,H,W]")
    if tuple(target.shape) != tuple(logits.shape[2:]) or target.shape != healthy.shape:
        raise ValueError("tissue logits, target, and healthy mask shapes differ")
    selected = healthy > 0
    if not bool(torch.any(selected).item()):
        raise ValueError("healthy mask is empty")
    probabilities = torch.softmax(logits[0].movedim(0, -1)[selected].float(), dim=1)
    labels = target[selected].long()
    if bool(torch.any((labels < 0) | (labels >= len(TISSUE_CLASS_NAMES))).item()):
        raise ValueError("selected tissue target is outside [0,3]")
    one_hot = torch.nn.functional.one_hot(
        labels, num_classes=len(TISSUE_CLASS_NAMES)
    ).float()
    intersection = (probabilities * one_hot).sum(dim=0)
    denominator = probabilities.sum(dim=0) + one_hot.sum(dim=0)
    per_class = (2.0 * intersection + TISSUE_SMOOTH) / (
        denominator + TISSUE_SMOOTH
    )
    if per_class.dtype != torch.float32:
        raise RuntimeError("tissue Dice did not execute in float32")
    values = [float(value) for value in per_class.detach().cpu().tolist()]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("tissue Dice is non-finite")
    return {
        "macro_soft_dice": float(per_class.mean().item()),
        "per_class_soft_dice": dict(zip(TISSUE_CLASS_NAMES, values)),
        "selected_healthy_voxels": int(selected.sum().item()),
    }


def forward_all_arms_once(
    models: Mapping[str, Any],
    image: Any,
    torch: Any,
    forward_counts: dict[str, int],
) -> dict[str, tuple[Any, Any]]:
    """Run one and only one float32 eval forward for every declared arm."""

    if tuple(models) != ARMS or set(models) != set(ARMS):
        raise ValueError(f"models must contain exactly {ARMS} in order")
    if set(forward_counts) != set(ARMS):
        raise ValueError("forward counters must contain exactly all three arms")
    if not isinstance(image, torch.Tensor) or image.dtype != torch.float32:
        raise ValueError("evaluation image must be a float32 tensor")
    if image.ndim != 5 or image.shape[0] != 1 or image.shape[1] != 2:
        raise ValueError("evaluation image must have shape [1,2,D,H,W]")
    results: dict[str, tuple[Any, Any]] = {}
    with torch.inference_mode(), torch.autocast(device_type=image.device.type, enabled=False):
        for arm in ARMS:
            model = models[arm]
            if bool(model.training):
                raise RuntimeError(f"{arm} is not in eval mode")
            output = model.forward_arm(image, arm)
            forward_counts[arm] += 1
            image_prediction = getattr(output, "image", None)
            tissue_logits = getattr(output, "tissue_logits", None)
            if not isinstance(image_prediction, torch.Tensor) or not isinstance(
                tissue_logits, torch.Tensor
            ):
                raise RuntimeError(f"{arm} returned an invalid output contract")
            if image_prediction.dtype != torch.float32 or tissue_logits.dtype != torch.float32:
                raise RuntimeError(f"{arm} did not return float32 outputs")
            expected_image_shape = (1, 1, *image.shape[2:])
            expected_tissue_shape = (1, len(TISSUE_CLASS_NAMES), *image.shape[2:])
            if tuple(image_prediction.shape) != expected_image_shape:
                raise RuntimeError(f"{arm} image output shape mismatch")
            if tuple(tissue_logits.shape) != expected_tissue_shape:
                raise RuntimeError(f"{arm} tissue output shape mismatch")
            if not bool(torch.isfinite(image_prediction).all().item()) or not bool(
                torch.isfinite(tissue_logits).all().item()
            ):
                raise RuntimeError(f"{arm} returned non-finite outputs")
            results[arm] = (image_prediction, tissue_logits)
    return results


def _state_sha256(state: Mapping[str, Any], torch: Any) -> str:
    hasher = hashlib.sha256()
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("model state must map string names to tensors")
        value = tensor.detach().cpu().contiguous()
        for field in (
            name.encode("utf-8"),
            str(value.dtype).encode("ascii"),
            json.dumps(tuple(value.shape), separators=(",", ":")).encode("ascii"),
            value.numpy().tobytes(order="C"),
        ):
            hasher.update(len(field).to_bytes(8, "big"))
            hasher.update(field)
    return hasher.hexdigest()


def _validate_independent_endpoint_arm_storage(
    endpoint: Mapping[str, object], torch: Any
) -> None:
    storage_owners: dict[int, tuple[str, str]] = {}
    arms = _require_mapping(endpoint.get("arms"), "endpoint arms")
    for arm in ARMS:
        state = _require_mapping(
            _require_mapping(arms[arm], f"endpoint {arm}").get("model"),
            f"endpoint {arm} model",
        )
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"endpoint {arm} model entry {name!r} is not a tensor")
            if tensor.numel() == 0:
                continue
            pointer = int(tensor.untyped_storage().data_ptr())
            owner = storage_owners.get(pointer)
            if owner is not None and owner[0] != arm:
                raise ValueError(
                    f"endpoint model storage is shared across arms: {owner} and {(arm, name)}"
                )
            storage_owners[pointer] = (arm, str(name))


def load_endpoint_models(
    endpoint: Mapping[str, object], torch: Any, model_module: Any, device: Any
) -> tuple[dict[str, Any], dict[str, str]]:
    _validate_independent_endpoint_arm_storage(endpoint, torch)
    arm_records = _require_mapping(endpoint.get("arms"), "endpoint arms")
    models: dict[str, Any] = {}
    state_hashes: dict[str, str] = {}
    for arm in ARMS:
        state = _require_mapping(
            _require_mapping(arm_records[arm], f"endpoint arm {arm}").get("model"),
            f"endpoint {arm} model",
        )
        model = model_module.build_model()
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(f"strict endpoint load failed for {arm}: {incompatible}")
        if sum(parameter.numel() for parameter in model.parameters()) != EXPECTED_MODEL_PARAMETERS:
            raise ValueError(f"{arm} model parameter count changed")
        for name, parameter in model.named_parameters():
            if parameter.dtype != torch.float32 or not bool(torch.isfinite(parameter).all().item()):
                raise ValueError(f"{arm} parameter {name} is not finite float32")
        model.to(device=device, dtype=torch.float32).eval()
        if model.training:
            raise RuntimeError(f"{arm} failed to enter eval mode")
        models[arm] = model
        state_hashes[arm] = _state_sha256(model.state_dict(), torch)
    return models, state_hashes


def prepare_case_specs(
    split: Mapping[str, object],
    manifest_by_id: Mapping[str, Mapping[str, object]],
    quartiles_by_id: Mapping[str, Mapping[str, object]],
    endpoint: Mapping[str, object],
) -> list[dict[str, object]]:
    validation = list(split["validation"])
    validation_ids = [D.case_id(case) for case in validation]
    _expect(set(manifest_by_id), set(validation_ids), "validation manifest case IDs")
    _expect(set(quartiles_by_id), set(validation_ids), "quartile case IDs")
    provenance = _require_mapping(endpoint.get("provenance"), "endpoint provenance")
    synthseg_records = {
        str(record["case_id"]): record
        for record in _require_sequence(
            provenance.get("synthseg_manifest"), "endpoint SynthSeg manifest"
        )
    }
    specs = []
    seen_paths: set[str] = set()
    for case in validation:
        case_id = D.case_id(case)
        paths = {
            suffix: os.path.realpath(D.case_path(case, suffix)) for suffix in INPUT_SUFFIXES
        }
        tissue_record = _require_mapping(synthseg_records[case_id], f"{case_id} SynthSeg record")
        tissue_path = os.path.realpath(str(tissue_record["path"]))
        if not os.path.isfile(tissue_path):
            raise FileNotFoundError(tissue_path)
        all_paths = [*paths.values(), tissue_path]
        overlap = seen_paths & set(all_paths)
        if overlap:
            raise ValueError(f"duplicate validation input path: {sorted(overlap)}")
        seen_paths.update(all_paths)
        observed_hashes = {suffix: P.streamed_sha256(path) for suffix, path in paths.items()}
        expected_hashes = _require_mapping(
            manifest_by_id[case_id].get("sha256"), f"{case_id} manifest hashes"
        )
        _expect(observed_hashes, expected_hashes, f"{case_id} bound input hashes")
        tissue_hash = P.streamed_sha256(tissue_path)
        _expect(tissue_hash, tissue_record.get("sha256"), f"{case_id} SynthSeg bytes")
        specs.append(
            {
                "case": case,
                "case_id": case_id,
                "patient_id": D.patient_id(case),
                "paths": paths,
                "input_sha256_before": observed_hashes,
                "synthseg_path": tissue_path,
                "synthseg_sha256_before": tissue_hash,
                "synthseg_affine_sha256": tissue_record["affine_sha256"],
                "synthseg_allowed_labels": tissue_record["allowed_labels"],
                "healthy_volume_quartile": quartiles_by_id[case_id]["quartile"],
                "healthy_voxels": quartiles_by_id[case_id]["healthy_voxels"],
            }
        )
    return specs


def evaluate_case(
    spec: Mapping[str, object],
    models: Mapping[str, Any],
    device: Any,
    torch: Any,
    generate_metrics: Any,
    forward_counts: dict[str, int],
) -> dict[str, object]:
    started = time.time()
    case_id = str(spec["case_id"])
    paths = _require_mapping(spec["paths"], f"{case_id} paths")
    target_image = nib.load(str(paths["t1n"]))
    tissue_image = nib.load(str(spec["synthseg_path"]))
    raw_target = target_image.get_fdata(dtype=np.float32)
    raw_voided = nib.load(str(paths["t1n-voided"])).get_fdata(dtype=np.float32)
    full_mask = nib.load(str(paths["mask"])).get_fdata() > 0
    healthy = nib.load(str(paths["mask-healthy"])).get_fdata() > 0
    unhealthy = nib.load(str(paths["mask-unhealthy"])).get_fdata() > 0
    raw_tissue = tissue_image.get_fdata()
    arrays = (raw_target, raw_voided, full_mask, healthy, unhealthy, raw_tissue)
    if any(array.shape != D.VOLUME_SHAPE for array in arrays):
        raise ValueError(f"{case_id}: input volume shape changed")
    if not np.all(np.isfinite(raw_target)) or not np.all(np.isfinite(raw_voided)):
        raise ValueError(f"{case_id}: non-finite intensity input")
    if not np.array_equal(target_image.affine, tissue_image.affine):
        raise ValueError(f"{case_id}: SynthSeg affine differs from full T1")
    affine_hash = hashlib.sha256(
        np.asarray(tissue_image.affine, dtype="<f8").tobytes(order="C")
    ).hexdigest()
    _expect(affine_hash, spec["synthseg_affine_sha256"], f"{case_id} affine SHA256")
    observed_labels = sorted(int(value) for value in np.unique(raw_tissue).tolist())
    _expect(
        observed_labels,
        spec["synthseg_allowed_labels"],
        f"{case_id} observed SynthSeg labels",
    )
    coarse_tissue = T.synthseg_to_coarse_tissue(raw_tissue)
    D.assert_training_pair(healthy, unhealthy, full_mask)
    if int(healthy.sum()) != int(spec["healthy_voxels"]):
        raise ValueError(f"{case_id}: healthy volume differs from frozen quartile record")
    if not np.array_equal(raw_voided[~full_mask], raw_target[~full_mask]):
        raise ValueError(f"{case_id}: voided image differs outside the union mask")
    if np.any(raw_voided[full_mask] != 0):
        raise ValueError(f"{case_id}: union mask is not fully zeroed")

    voided_pm1, scale = D.max_normalize(raw_voided)
    if not np.all(np.isfinite(voided_pm1)) or float(voided_pm1.min()) < -1.0 or float(
        voided_pm1.max()
    ) > 1.0:
        raise RuntimeError(f"{case_id}: voided-max normalization left [-1,1]")
    expected_scale = max(float(np.maximum(raw_voided, 0).max()), 1e-6)
    if scale != expected_scale:
        raise RuntimeError(f"{case_id}: voided-max normalization scale changed")
    slices = D.centered_crop_slices(full_mask, crop=EXPECTED_CROP)
    crop_mask = require_exact_crop_coverage(full_mask, slices, case_id)
    image = np.stack(
        (voided_pm1[slices], crop_mask.astype(np.float32)), axis=0
    ).astype(np.float32, copy=False)
    image_tensor = torch.from_numpy(np.ascontiguousarray(image))[None].to(
        device=device, dtype=torch.float32
    )
    healthy_tensor = torch.from_numpy(np.ascontiguousarray(healthy[slices])).to(device)
    tissue_tensor = torch.from_numpy(
        np.ascontiguousarray(coarse_tissue[slices].astype(np.int64, copy=False))
    ).to(device)
    outputs = forward_all_arms_once(models, image_tensor, torch, forward_counts)

    arm_rows: dict[str, dict[str, object]] = {}
    for arm in ARMS:
        image_prediction, tissue_logits = outputs[arm]
        prediction_pm1 = image_prediction[0, 0].detach().cpu().numpy()
        prediction_raw = D.max_denormalize(prediction_pm1, scale).astype(np.float32, copy=False)
        full_output = compose_hard_paste(raw_voided, prediction_raw, full_mask, slices)
        if not np.all(np.isfinite(full_output)):
            raise RuntimeError(f"{case_id}: {arm} image output is non-finite")
        arm_rows[arm] = {
            "image": _score_official(
                full_output,
                raw_target,
                raw_voided,
                healthy,
                torch,
                generate_metrics,
            ),
            "tissue": tissue_soft_dice_from_logits(
                tissue_logits, tissue_tensor, healthy_tensor, torch
            ),
            "image_output_float32_sha256": array_sha256(full_output),
        }

    paired_deltas: dict[str, object] = {}
    for candidate, reference in COMPARISONS:
        key = COMPARISON_KEYS[(candidate, reference)]
        paired_deltas[key] = {
            "image": {
                metric: arm_rows[candidate]["image"][metric]
                - arm_rows[reference]["image"][metric]
                for metric in IMAGE_METRICS
            },
            "tissue_macro_soft_dice": (
                arm_rows[candidate]["tissue"]["macro_soft_dice"]
                - arm_rows[reference]["tissue"]["macro_soft_dice"]
            ),
        }

    after = {suffix: P.streamed_sha256(path) for suffix, path in paths.items()}
    _expect(after, spec["input_sha256_before"], f"{case_id} stable image/mask inputs")
    tissue_after = P.streamed_sha256(str(spec["synthseg_path"]))
    _expect(tissue_after, spec["synthseg_sha256_before"], f"{case_id} stable SynthSeg input")
    return {
        "case_id": case_id,
        "patient_id": spec["patient_id"],
        "healthy_voxels": int(healthy.sum()),
        "healthy_volume_quartile": spec["healthy_volume_quartile"],
        "full_union_voxels": int(full_mask.sum()),
        "normalization_scale_voided_max": float(scale),
        "crop_bounds": D.slices_to_array(slices).tolist(),
        "arms": arm_rows,
        "paired_deltas": paired_deltas,
        "input_sha256_before": spec["input_sha256_before"],
        "input_sha256_after": after,
        "synthseg_sha256_before": spec["synthseg_sha256_before"],
        "synthseg_sha256_after": tissue_after,
        "seconds": time.time() - started,
    }


def arm_summary(rows: Sequence[Mapping[str, object]], arm: str) -> dict[str, object]:
    if arm not in ARMS or not rows:
        raise ValueError("arm summary requires a declared arm and non-empty rows")
    image = {}
    for metric in IMAGE_METRICS:
        values = np.asarray(
            [_require_mapping(row["arms"], "row arms")[arm]["image"][metric] for row in rows],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"non-finite {arm} {metric} values")
        image[metric] = {"mean": float(values.mean(dtype=np.float64))}
    tissue = np.asarray(
        [
            _require_mapping(row["arms"], "row arms")[arm]["tissue"][
                "macro_soft_dice"
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(tissue)):
        raise ValueError(f"non-finite {arm} tissue Dice values")
    return {
        "case_count": len(rows),
        "patient_count": len({str(row["patient_id"]) for row in rows}),
        "image": image,
        "tissue_macro_soft_dice": {"mean": float(tissue.mean(dtype=np.float64))},
    }


def paired_summary(
    rows: Sequence[Mapping[str, object]],
    candidate: str,
    reference: str,
    *,
    bootstrap: bool,
) -> dict[str, object]:
    if (candidate, reference) not in COMPARISONS or not rows:
        raise ValueError("paired summary requires a declared comparison and non-empty rows")
    patient_ids = [str(row["patient_id"]) for row in rows]
    image: dict[str, object] = {}
    for metric in IMAGE_METRICS:
        reference_values = np.asarray(
            [row["arms"][reference]["image"][metric] for row in rows], dtype=np.float64
        )
        candidate_values = np.asarray(
            [row["arms"][candidate]["image"][metric] for row in rows], dtype=np.float64
        )
        deltas = candidate_values - reference_values
        if not np.all(np.isfinite(deltas)):
            raise ValueError(f"non-finite paired {metric} values")
        record: dict[str, object] = {
            "reference_mean": float(reference_values.mean(dtype=np.float64)),
            "candidate_mean": float(candidate_values.mean(dtype=np.float64)),
            "mean_delta": float(deltas.mean(dtype=np.float64)),
            "candidate_better_cases": int(
                (deltas > 0).sum() if HIGHER_IS_BETTER[metric] else (deltas < 0).sum()
            ),
            "ties": int((deltas == 0).sum()),
        }
        if bootstrap:
            record["patient_cluster_bootstrap_95"] = patient_cluster_bootstrap_interval(
                deltas,
                patient_ids,
                replicates=EXPECTED_BOOTSTRAP_REPLICATES,
                seed=EXPECTED_BOOTSTRAP_SEED,
            )
        image[metric] = record
    reference_tissue = np.asarray(
        [row["arms"][reference]["tissue"]["macro_soft_dice"] for row in rows],
        dtype=np.float64,
    )
    candidate_tissue = np.asarray(
        [row["arms"][candidate]["tissue"]["macro_soft_dice"] for row in rows],
        dtype=np.float64,
    )
    tissue_delta = candidate_tissue - reference_tissue
    tissue: dict[str, object] = {
        "reference_mean": float(reference_tissue.mean(dtype=np.float64)),
        "candidate_mean": float(candidate_tissue.mean(dtype=np.float64)),
        "mean_delta": float(tissue_delta.mean(dtype=np.float64)),
        "candidate_better_cases": int((tissue_delta > 0).sum()),
        "ties": int((tissue_delta == 0).sum()),
    }
    if bootstrap:
        tissue["patient_cluster_bootstrap_95"] = patient_cluster_bootstrap_interval(
            tissue_delta,
            patient_ids,
            replicates=EXPECTED_BOOTSTRAP_REPLICATES,
            seed=EXPECTED_BOOTSTRAP_SEED,
        )
    return {
        "candidate": candidate,
        "reference": reference,
        "delta_definition": f"{candidate}_minus_{reference}",
        "case_count": len(rows),
        "patient_count": len(set(patient_ids)),
        "bootstrap_unit": "patient" if bootstrap else None,
        "bootstrap_estimand": "case_weighted_mean_paired_delta" if bootstrap else None,
        "image": image,
        "tissue_macro_soft_dice": tissue,
    }


def summarize_screen(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if len(rows) != EXPECTED_CASES:
        raise ValueError(f"screen summary requires exactly {EXPECTED_CASES} rows")
    arms = {arm: arm_summary(rows, arm) for arm in ARMS}
    comparisons = {
        COMPARISON_KEYS[(candidate, reference)]: paired_summary(
            rows, candidate, reference, bootstrap=True
        )
        for candidate, reference in COMPARISONS
    }
    quartiles: dict[str, object] = {}
    for quartile in QUARTILES:
        selected = [row for row in rows if row["healthy_volume_quartile"] == quartile]
        if not selected:
            raise ValueError(f"quartile {quartile} is empty")
        quartiles[quartile] = {
            "arms": {arm: arm_summary(selected, arm) for arm in ARMS},
            "comparisons": {
                COMPARISON_KEYS[(candidate, reference)]: paired_summary(
                    selected, candidate, reference, bootstrap=False
                )
                for candidate, reference in COMPARISONS
            },
        }
    b_key = COMPARISON_KEYS[(AUX_ONLY, IMAGE_ONLY)]
    c_key = COMPARISON_KEYS[(AUX_FEEDBACK, IMAGE_ONLY)]
    cb_key = COMPARISON_KEYS[(AUX_FEEDBACK, AUX_ONLY)]
    b_quartiles = {quartile: quartiles[quartile]["comparisons"][b_key] for quartile in QUARTILES}
    c_quartiles = {quartile: quartiles[quartile]["comparisons"][c_key] for quartile in QUARTILES}
    b_gate = apply_candidate_gate(comparisons[b_key], b_quartiles, AUX_ONLY)
    c_gate = apply_candidate_gate(comparisons[c_key], c_quartiles, AUX_FEEDBACK)
    selection = apply_screen_selection(
        b_gate,
        c_gate,
        comparisons[cb_key],
        quartiles["Q4"]["comparisons"][cb_key],
    )
    return {
        "arms": arms,
        "comparisons": comparisons,
        "quartiles": quartiles,
        "candidate_gates": {AUX_ONLY: b_gate, AUX_FEEDBACK: c_gate},
        "selection": selection,
    }


def _load_torch_payload_stable(
    path: str | Path, torch: Any, label: str
) -> tuple[dict[str, object], str]:
    resolved = os.path.realpath(path)
    before = P.streamed_sha256(resolved)
    payload = torch.load(resolved, map_location="cpu", weights_only=False)
    after = P.streamed_sha256(resolved)
    if before != after:
        raise RuntimeError(f"{label} changed while being loaded")
    return _require_mapping(payload, label), before


def assert_frozen_h100_runtime(torch: Any, monai_module: Any) -> tuple[Any, dict[str, object]]:
    """Fail before inference unless evaluation uses the frozen launch runtime."""

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the full-fold A/B/C screen requires one visible CUDA device")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    runtime = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "monai": monai_module.__version__,
        "numpy": np.__version__,
        "nibabel": nib.__version__,
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
    }
    if runtime != C.EXPECTED_RUNTIME:
        raise RuntimeError(f"evaluation runtime differs from the frozen H100 NVL target: {runtime}")
    return device, runtime


def run_evaluation(args: argparse.Namespace) -> dict[str, object]:
    import inpainting.challenge_metrics_2023 as metric_module
    import models_coarse_tissue_feedback as model_module
    import monai
    import torch

    device, frozen_runtime = assert_frozen_h100_runtime(torch, monai)
    gate, gate_hash = stable_json_load(args.gate, "pre-outcome gate")
    gate = validate_preoutcome_gate(gate)
    prelaunch, prelaunch_path, prelaunch_hash = load_prelaunch_materialization(
        args.gate, gate
    )
    metric_hash = P.streamed_sha256(metric_module.__file__)
    _expect(metric_hash, EXPECTED_SCORER_SHA256, "official scorer SHA256")
    split = reconstruct_split(args.data)
    validation_manifest, validation_manifest_path, validation_manifest_hash = (
        load_validation_manifest(args.gate, gate)
    )
    frozen_quartiles, quartile_path, quartile_hash = load_frozen_quartiles(args.gate, gate)
    endpoint_path = os.path.realpath(args.endpoint)
    endpoint, endpoint_hash = _load_torch_payload_stable(endpoint_path, torch, "A/B/C endpoint")
    endpoint = validate_endpoint_metadata(
        endpoint,
        expected_train_case_ids=split["training_case_ids"],
        expected_validation_case_ids=split["validation_case_ids"],
        expected_all_case_ids=split["all_case_ids"],
    )
    endpoint_code_paths, endpoint_code_hashes = validate_endpoint_code_hashes(endpoint)
    synthseg_audit, synthseg_audit_path, synthseg_audit_hash = (
        load_endpoint_synthseg_audit(endpoint, split["all_case_ids"])
    )
    training_input_hashes_before = rehash_endpoint_training_inputs(endpoint)
    specs = prepare_case_specs(
        split, validation_manifest, frozen_quartiles, endpoint
    )
    _expect([spec["case_id"] for spec in specs], split["validation_case_ids"], "case order")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    models, initial_state_hashes = load_endpoint_models(endpoint, torch, model_module, device)
    forward_counts = {arm: 0 for arm in ARMS}
    rows = []
    for index, spec in enumerate(specs, 1):
        row = evaluate_case(
            spec,
            models,
            device,
            torch,
            metric_module.generate_metrics,
            forward_counts,
        )
        rows.append(row)
        print(
            f"[void-local-abc] {index}/{EXPECTED_CASES} {row['case_id']} "
            f"A={row['arms'][IMAGE_ONLY]['image']['ssim']:.4f} "
            f"B={row['arms'][AUX_ONLY]['image']['ssim']:.4f} "
            f"C={row['arms'][AUX_FEEDBACK]['image']['ssim']:.4f}",
            flush=True,
        )
    _expect(
        forward_counts,
        {arm: EXPECTED_FORWARDS_PER_ARM for arm in ARMS},
        "exact forward accounting",
    )
    _expect(sum(forward_counts.values()), EXPECTED_TOTAL_FORWARDS, "total forwards")
    _expect(len(rows), EXPECTED_CASES, "case row count")
    _expect([row["case_id"] for row in rows], split["validation_case_ids"], "case row order")
    _expect(
        len({row["patient_id"] for row in rows}), EXPECTED_PATIENTS, "case row patients"
    )
    final_state_hashes = {
        arm: _state_sha256(models[arm].state_dict(), torch) for arm in ARMS
    }
    _expect(final_state_hashes, initial_state_hashes, "stable in-memory endpoint states")
    summary = summarize_screen(rows)
    training_input_hashes_after = rehash_endpoint_training_inputs(endpoint)
    _expect(
        training_input_hashes_after,
        training_input_hashes_before,
        "stable endpoint-bound training inputs",
    )

    artifact_paths = {
        "gate": os.path.realpath(args.gate),
        "validation_manifest": validation_manifest_path,
        "quartiles": quartile_path,
        "endpoint": endpoint_path,
        "synthseg_audit": synthseg_audit_path,
        "prelaunch_materialization": prelaunch_path,
        "official_scorer": os.path.realpath(metric_module.__file__),
    }
    expected_hashes = {
        "gate": gate_hash,
        "validation_manifest": validation_manifest_hash,
        "quartiles": quartile_hash,
        "endpoint": endpoint_hash,
        "synthseg_audit": synthseg_audit_hash,
        "prelaunch_materialization": prelaunch_hash,
        "official_scorer": metric_hash,
    }
    final_hashes = {name: P.streamed_sha256(path) for name, path in artifact_paths.items()}
    _expect(final_hashes, expected_hashes, "stable evaluation artifacts")
    final_endpoint_code_hashes = {
        name: P.streamed_sha256(path) for name, path in endpoint_code_paths.items()
    }
    _expect(
        final_endpoint_code_hashes,
        endpoint_code_hashes,
        "stable endpoint-bound training code",
    )
    _expect(
        [D.case_id(case) for case in D.list_cases(split["root"])],
        split["all_case_ids"],
        "stable discovered corpus",
    )

    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "valid",
        "scope": {
            "paired_mechanism_screen_only": True,
            "screen_endpoint_submittable": False,
            "leaderboard_submission_authorized": False,
            "packaging_authorized": False,
        },
        "configuration": {
            "data": split["root"],
            "gate": os.path.realpath(args.gate),
            "endpoint": endpoint_path,
            "output": os.path.realpath(args.output),
            "endpoint_count": 1,
            "model_selection": False,
            "seed_selection": False,
        },
        "bindings": {
            "gate_sha256": gate_hash,
            "endpoint_sha256_before": endpoint_hash,
            "endpoint_sha256_after": final_hashes["endpoint"],
            "source_checkpoint_sha256": endpoint["source_checkpoint_sha256"],
            "validation_manifest_sha256": validation_manifest_hash,
            "validation_quartiles_sha256": quartile_hash,
            "synthseg_manifest_semantic_sha256": endpoint["provenance"][
                "synthseg_manifest_semantic_sha256"
            ],
            "synthseg_audit_sha256": synthseg_audit_hash,
            "synthseg_audit_semantic_sha256": synthseg_audit["semantic_sha256"],
            "prelaunch_materialization_sha256": prelaunch_hash,
            "prelaunch_schedule_semantic_sha256": prelaunch[
                "schedule_records_semantic_sha256"
            ],
            "prelaunch_quartile_semantic_sha256": prelaunch[
                "quartile_records_semantic_sha256"
            ],
            "training_input_manifest_semantic_sha256": endpoint["provenance"][
                "training_input_manifest_semantic_sha256"
            ],
            "training_input_rehash_semantic_sha256": canonical_json_sha256(
                training_input_hashes_before
            ),
            "official_scorer_sha256": metric_hash,
            "endpoint_training_code_sha256": endpoint_code_hashes,
            "initial_model_state_sha256": initial_state_hashes,
            "final_model_state_sha256": final_state_hashes,
        },
        "runtime_contract": {
            "mode": "eval",
            "parameter_input_and_output_dtype": "float32",
            "autocast": False,
            "tf32": False,
            "deterministic_algorithms": True,
            "crop": list(EXPECTED_CROP),
            "normalization": "voided_max_minus1_plus1",
            "paste": "hard_only_inside_full_provided_union_mask",
            "image_metric_mask": "mask-healthy",
            "tissue_metric_mask": "mask-healthy",
            "forward_counts": forward_counts,
        },
        "bootstrap": {
            "replicates": EXPECTED_BOOTSTRAP_REPLICATES,
            "seed": EXPECTED_BOOTSTRAP_SEED,
            "generator": "numpy.random.default_rng PCG64",
            "sampling_unit": "patient",
            "estimand": "case_weighted_mean_paired_delta",
            "quantile_method": "linear",
        },
        "aggregate": {
            "arms": summary["arms"],
            "comparisons": summary["comparisons"],
        },
        "quartiles": summary["quartiles"],
        "candidate_gates": summary["candidate_gates"],
        "screen": summary["selection"],
        "case_count": len(rows),
        "patient_count": len({row["patient_id"] for row in rows}),
        "cases": rows,
        "provenance": {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "python": platform.python_version(),
            "executable": sys.executable,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "nibabel": nib.__version__,
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(device),
            "frozen_runtime": frozen_runtime,
            "integrity": {
                "all_artifact_bytes_stable": True,
                "all_validation_inputs_gate_bound_and_stable": True,
                "all_synthseg_inputs_endpoint_bound_and_stable": True,
                "all_training_inputs_endpoint_bound_and_stable": True,
                "all_model_states_stable": True,
                "exact_endpoint_schema": True,
                "exactly_one_forward_per_arm_per_case": True,
                "no_packaging_or_submission_path": True,
            },
        },
    }


def _write_json_atomic_no_clobber(path: str | Path, payload: Mapping[str, object]) -> None:
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="ascii") as handle:
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as error:
            raise FileExistsError(f"refusing to replace existing output: {output}") from error
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    failure: Exception | None = None
    try:
        report = run_evaluation(args)
    except Exception as error:
        failure = error
        report = integrity_failure_report(error)
    _write_json_atomic_no_clobber(output, report)
    if failure is not None:
        print(
            f"INVALID FAILED SCREEN: {type(failure).__name__}: {failure}; report={output}",
            file=sys.stderr,
        )
        return 2
    selection = report["screen"]
    print(
        f"DONE: n={report['case_count']} result={selection['result']} "
        f"selected={selection['selected_arm']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
