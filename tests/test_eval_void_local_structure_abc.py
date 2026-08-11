#!/usr/bin/env python3
"""Focused tests for the void-local structure A/B/C endpoint evaluator."""

from __future__ import annotations

import ast
import copy
import contextlib
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import eval_void_local_structure_abc as E
import test_train_void_local_structure_abc as TT


ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = (
    ROOT
    / "results"
    / "void_local_structure_abc_screen_2026-07-13"
    / "preoutcome_gate.json"
)


def passing_comparison(
    *,
    ssim: float = 0.003,
    lower: float = 1e-12,
    mse: float = 0.0,
    tissue_mean: float = 0.55,
    tissue_delta: float = 0.10,
) -> dict[str, object]:
    return {
        "image": {
            "ssim": {
                "mean_delta": ssim,
                "patient_cluster_bootstrap_95": [lower, lower + 0.01],
            },
            "mse": {"mean_delta": mse},
        },
        "tissue_macro_soft_dice": {
            "candidate_mean": tissue_mean,
            "mean_delta": tissue_delta,
        },
    }


def quartile_comparisons(
    *,
    q1: float = -0.005,
    q2: float = -0.005,
    q3: float = -0.005,
    q4: float = 0.003,
) -> dict[str, dict[str, object]]:
    return {
        quartile: {"image": {"ssim": {"mean_delta": value}}}
        for quartile, value in zip(E.QUARTILES, (q1, q2, q3, q4))
    }


def candidate_gate(candidate: str, passed: bool) -> dict[str, object]:
    return {"candidate": candidate, "pass": passed}


def comparison_with_ssim(value: float) -> dict[str, object]:
    return {"image": {"ssim": {"mean_delta": value}}}


def endpoint_fixture() -> tuple[dict[str, object], list[str], list[str], list[str]]:
    train_ids = [f"BraTS-GLI-T{index:05d}-000" for index in range(897)]
    train_ids.extend(f"BraTS-GLI-T{index:05d}-001" for index in range(104))
    validation_ids = [f"BraTS-GLI-V{index:05d}-000" for index in range(236)]
    validation_ids.extend(f"BraTS-GLI-V{index:05d}-001" for index in range(14))
    all_ids = sorted([*train_ids, *validation_ids])
    endpoint = TT.EndpointSchemaTests()._endpoint(train_ids, validation_ids)
    manifest_by_id = {
        record["case_id"]: record
        for record in endpoint["provenance"]["synthseg_manifest"]
    }
    endpoint["provenance"]["synthseg_manifest"] = [
        manifest_by_id[case_id] for case_id in all_ids
    ]
    endpoint["provenance"]["synthseg_manifest_semantic_sha256"] = E.canonical_json_sha256(
        endpoint["provenance"]["synthseg_manifest"]
    )
    endpoint["provenance"]["synthseg_audit_sha256"] = E.EXPECTED_SYNTHSEG_AUDIT_SHA256
    endpoint["provenance"][
        "synthseg_audit_semantic_sha256"
    ] = E.EXPECTED_SYNTHSEG_AUDIT_SEMANTIC_SHA256
    endpoint["provenance"]["code_sha256"] = {
        name: "9" * 64 for name in E.EXPECTED_ENDPOINT_CODE_FILES
    }
    return endpoint, train_ids, validation_ids, all_ids


@contextlib.contextmanager
def synthetic_endpoint_contract(reference: dict[str, object]):
    split = reference["split"]
    schedule_final = reference["rng"]["schedule_generator_final"]
    if TT.torch is not None:
        final_sha256 = hashlib.sha256(
            schedule_final.contiguous().numpy().tobytes(order="C")
        ).hexdigest()
    else:
        final_sha256 = E.C.EXPECTED_SCHEDULE_GENERATOR_FINAL_STATE_SHA256
    bindings = {
        "EXPECTED_TRAIN_CASE_IDS_SEMANTIC_SHA256": E.canonical_json_sha256(
            split["train_case_ids"]
        ),
        "EXPECTED_VALIDATION_CASE_IDS_SEMANTIC_SHA256": E.canonical_json_sha256(
            split["validation_case_ids"]
        ),
        "EXPECTED_SCHEDULE_SEMANTIC_SHA256": reference["schedule"]["semantic_sha256"],
        "EXPECTED_QUARTILES_SEMANTIC_SHA256": reference["quartiles"]["semantic_sha256"],
        "EXPECTED_SCHEDULE_GENERATOR_FINAL_STATE_SHA256": final_sha256,
    }
    with contextlib.ExitStack() as stack:
        for name, value in bindings.items():
            stack.enter_context(mock.patch.object(E.C, name, value))
        yield


class PreoutcomeGateTests(unittest.TestCase):
    def load_gate(self) -> dict[str, object]:
        return json.loads(GATE_PATH.read_text(encoding="ascii"))

    def test_frozen_gate_and_bound_validation_artifacts_validate(self) -> None:
        gate = E.validate_preoutcome_gate(self.load_gate())
        prelaunch, _, prelaunch_hash = E.load_prelaunch_materialization(GATE_PATH, gate)
        manifest, _, manifest_hash = E.load_validation_manifest(GATE_PATH, gate)
        quartiles, _, quartile_hash = E.load_frozen_quartiles(GATE_PATH, gate)
        self.assertEqual(len(manifest), E.EXPECTED_CASES)
        self.assertEqual(len(quartiles), E.EXPECTED_CASES)
        self.assertEqual(manifest_hash, E.EXPECTED_VALIDATION_MANIFEST_SHA256)
        self.assertEqual(quartile_hash, E.EXPECTED_QUARTILES_SHA256)
        self.assertEqual(prelaunch_hash, E.EXPECTED_PRELAUNCH_MATERIALIZATION_SHA256)
        self.assertEqual(
            prelaunch["schedule_records_semantic_sha256"],
            E.C.EXPECTED_SCHEDULE_SEMANTIC_SHA256,
        )
        self.assertEqual(
            {label: sum(row["quartile"] == label for row in quartiles.values()) for label in E.QUARTILES},
            {"Q1": 63, "Q2": 63, "Q3": 62, "Q4": 62},
        )

    def test_frozen_full_corpus_tissue_audit_recomputes_and_cross_binds(self) -> None:
        audit_path = GATE_PATH.parent / "coarse_tissue_corpus_audit.json"
        audit = json.loads(audit_path.read_text(encoding="ascii"))
        manifest = [
            {
                "case_id": row["case_id"],
                "path": str(Path(audit["structure_root"]) / row["structure"]["path"]),
                "sha256": row["structure"]["sha256"],
                "shape": list(E.D.VOLUME_SHAPE),
                "affine_sha256": "a" * 64,
                "allowed_labels": row["structure"]["labels"],
            }
            for row in audit["rows"]
        ]
        training_inputs = [
            {
                "case_id": row["case_id"],
                "t1n_path": str(Path(audit["data_root"]) / row["t1n"]["path"]),
                "t1n_sha256": row["t1n"]["sha256"],
                "mask_unhealthy_path": str(
                    Path(audit["data_root"])
                    / row["case_id"]
                    / f"{row['case_id']}-mask-unhealthy.nii.gz"
                ),
                "mask_unhealthy_sha256": "b" * 64,
                "shape": list(E.D.VOLUME_SHAPE),
                "affine_sha256": "c" * 64,
            }
            for row in audit["rows"]
            if row["role"] == "training"
        ]
        endpoint = {
            "split": {
                "train_case_ids": [record["case_id"] for record in training_inputs]
            },
            "provenance": {
                "synthseg_audit_path": str(audit_path),
                "synthseg_audit_sha256": E.EXPECTED_SYNTHSEG_AUDIT_SHA256,
                "synthseg_audit_semantic_sha256": E.EXPECTED_SYNTHSEG_AUDIT_SEMANTIC_SHA256,
                "synthseg_manifest": manifest,
                "training_input_manifest": training_inputs,
            }
        }
        observed, _, observed_hash = E.load_endpoint_synthseg_audit(
            endpoint, [row["case_id"] for row in audit["rows"]]
        )
        self.assertEqual(observed_hash, E.EXPECTED_SYNTHSEG_AUDIT_SHA256)
        self.assertEqual(
            observed["semantic_sha256"], E.EXPECTED_SYNTHSEG_AUDIT_SEMANTIC_SHA256
        )
        self.assertEqual(observed["rows_sha256"], E.EXPECTED_SYNTHSEG_AUDIT_ROWS_SHA256)

        tampered = copy.deepcopy(endpoint)
        tampered["provenance"]["training_input_manifest"][0]["t1n_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "audited training T1 SHA256"):
            E.load_endpoint_synthseg_audit(
                tampered, [row["case_id"] for row in audit["rows"]]
            )

    def test_gate_rejects_outcome_dependent_or_submission_changes(self) -> None:
        mutations = [
            ("frozen_before_endpoint_outcomes_observed", False),
            ("promotion_gate.mean_delta_ssim_minimum", 0.002),
            ("scope.leaderboard_submission_authorized", True),
            ("scope.packaging_authorized", True),
            ("selection_policy.rerun_or_alternate_endpoint_on_failure", True),
            ("evaluation.forward_count_per_arm", 249),
        ]
        for dotted, replacement in mutations:
            with self.subTest(field=dotted):
                changed = copy.deepcopy(self.load_gate())
                cursor = changed
                parts = dotted.split(".")
                for part in parts[:-1]:
                    cursor = cursor[part]
                cursor[parts[-1]] = replacement
                with self.assertRaises(ValueError):
                    E.validate_preoutcome_gate(changed)


class EndpointSchemaTests(unittest.TestCase):
    def test_exact_endpoint_schema_with_all_three_arms_validates(self) -> None:
        endpoint, train_ids, validation_ids, all_ids = endpoint_fixture()
        with synthetic_endpoint_contract(endpoint):
            observed = E.validate_endpoint_metadata(
                endpoint,
                expected_train_case_ids=train_ids,
                expected_validation_case_ids=validation_ids,
                expected_all_case_ids=all_ids,
            )
        self.assertEqual(tuple(observed["arms"]), E.ARMS)

    def test_endpoint_rejects_top_level_arm_and_lineage_drift(self) -> None:
        endpoint, train_ids, validation_ids, all_ids = endpoint_fixture()
        changes = []
        extra = copy.deepcopy(endpoint)
        extra["candidate"] = {}
        changes.append(extra)
        missing_arm = copy.deepcopy(endpoint)
        del missing_arm["arms"][E.AUX_FEEDBACK]
        changes.append(missing_arm)
        posthoc_status = copy.deepcopy(endpoint)
        posthoc_status["status"] = "submittable"
        changes.append(posthoc_status)
        wrong_updates = copy.deepcopy(endpoint)
        wrong_updates["optimizer_updates"] = E.EXPECTED_UPDATES + 1
        changes.append(wrong_updates)
        wrong_source = copy.deepcopy(endpoint)
        wrong_source["source_checkpoint_sha256"] = "a" * 64
        changes.append(wrong_source)
        reordered_manifest = copy.deepcopy(endpoint)
        records = reordered_manifest["provenance"]["synthseg_manifest"]
        records[0], records[1] = records[1], records[0]
        reordered_manifest["provenance"]["synthseg_manifest_semantic_sha256"] = (
            E.canonical_json_sha256(records)
        )
        changes.append(reordered_manifest)
        for index, changed in enumerate(changes):
            with self.subTest(change=index):
                with self.assertRaises(ValueError):
                    with synthetic_endpoint_contract(endpoint):
                        E.validate_endpoint_metadata(
                            changed,
                            expected_train_case_ids=train_ids,
                            expected_validation_case_ids=validation_ids,
                            expected_all_case_ids=all_ids,
                        )

    def test_endpoint_rejects_unknown_tissue_labels_and_semantic_tamper(self) -> None:
        endpoint, train_ids, validation_ids, all_ids = endpoint_fixture()
        unknown = copy.deepcopy(endpoint)
        unknown["provenance"]["synthseg_manifest"][0]["allowed_labels"] = [0, 999]
        unknown["provenance"]["synthseg_manifest_semantic_sha256"] = E.canonical_json_sha256(
            unknown["provenance"]["synthseg_manifest"]
        )
        with self.assertRaisesRegex(ValueError, "unknown SynthSeg labels"):
            with synthetic_endpoint_contract(endpoint):
                E.validate_endpoint_metadata(
                    unknown,
                    expected_train_case_ids=train_ids,
                    expected_validation_case_ids=validation_ids,
                    expected_all_case_ids=all_ids,
                )
        semantic = copy.deepcopy(endpoint)
        semantic["provenance"]["synthseg_manifest_semantic_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "manifest semantic"):
            with synthetic_endpoint_contract(endpoint):
                E.validate_endpoint_metadata(
                    semantic,
                    expected_train_case_ids=train_ids,
                    expected_validation_case_ids=validation_ids,
                    expected_all_case_ids=all_ids,
                )

    def test_training_input_rehash_detects_byte_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            records = []
            for index in range(2):
                t1n = root / f"case-{index}-t1n.nii.gz"
                unhealthy = root / f"case-{index}-mask-unhealthy.nii.gz"
                t1n.write_bytes(f"t1-{index}".encode("ascii"))
                unhealthy.write_bytes(f"mask-{index}".encode("ascii"))
                records.append(
                    {
                        "case_id": f"case-{index}",
                        "t1n_path": str(t1n),
                        "t1n_sha256": E.P.streamed_sha256(t1n),
                        "mask_unhealthy_path": str(unhealthy),
                        "mask_unhealthy_sha256": E.P.streamed_sha256(unhealthy),
                    }
                )
            endpoint = {"provenance": {"training_input_manifest": records}}
            with mock.patch.object(E, "EXPECTED_TRAINING_CASES", 2):
                observed = E.rehash_endpoint_training_inputs(endpoint)
                self.assertEqual(set(observed), {"case-0", "case-1"})
                Path(records[1]["mask_unhealthy_path"]).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "unhealthy mask SHA256"):
                    E.rehash_endpoint_training_inputs(endpoint)


class RuntimeContractTests(unittest.TestCase):
    @staticmethod
    def _torch(gpu_name: str = "NVIDIA H100 NVL") -> SimpleNamespace:
        cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            set_device=lambda device: None,
            get_device_name=lambda device: gpu_name,
            get_device_capability=lambda device: (9, 0),
        )
        return SimpleNamespace(
            __version__="2.12.1+cu130",
            version=SimpleNamespace(cuda="13.0"),
            cuda=cuda,
            backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 92_000)),
            device=lambda value: value,
        )

    def test_evaluation_runtime_is_exactly_h100_nvl(self) -> None:
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(E.platform, "python_version", return_value="3.10.20")
            )
            stack.enter_context(mock.patch.object(E.np, "__version__", "2.2.6"))
            stack.enter_context(mock.patch.object(E.nib, "__version__", "5.4.2"))
            device, runtime = E.assert_frozen_h100_runtime(
                self._torch(), SimpleNamespace(__version__="1.6.0")
            )
            self.assertEqual(device, "cuda:0")
            self.assertEqual(runtime, E.C.EXPECTED_RUNTIME)
            with self.assertRaisesRegex(RuntimeError, "frozen H100 NVL"):
                E.assert_frozen_h100_runtime(
                    self._torch("NVIDIA A100"),
                    SimpleNamespace(__version__="1.6.0"),
                )


class DecisionRuleTests(unittest.TestCase):
    def test_candidate_gate_inclusive_and_strict_boundaries(self) -> None:
        result = E.apply_candidate_gate(
            passing_comparison(), quartile_comparisons(), E.AUX_ONLY
        )
        self.assertTrue(result["pass"])
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(len(result["checks"]), 9)

        failures = [
            (passing_comparison(ssim=np.nextafter(0.003, -np.inf)), quartile_comparisons()),
            (passing_comparison(lower=0.0), quartile_comparisons()),
            (passing_comparison(mse=np.nextafter(0.0, np.inf)), quartile_comparisons()),
            (passing_comparison(), quartile_comparisons(q4=np.nextafter(0.003, -np.inf))),
            (passing_comparison(), quartile_comparisons(q1=np.nextafter(-0.005, -np.inf))),
            (passing_comparison(), quartile_comparisons(q2=np.nextafter(-0.005, -np.inf))),
            (passing_comparison(), quartile_comparisons(q3=np.nextafter(-0.005, -np.inf))),
            (passing_comparison(tissue_mean=np.nextafter(0.55, -np.inf)), quartile_comparisons()),
            (passing_comparison(tissue_delta=np.nextafter(0.10, -np.inf)), quartile_comparisons()),
        ]
        for index, (comparison, quartiles) in enumerate(failures):
            with self.subTest(boundary=index):
                self.assertFalse(
                    E.apply_candidate_gate(comparison, quartiles, E.AUX_FEEDBACK)["pass"]
                )

    def test_c_vs_b_tie_break_and_b_fallback_are_exact(self) -> None:
        b_pass = candidate_gate(E.AUX_ONLY, True)
        b_fail = candidate_gate(E.AUX_ONLY, False)
        c_pass = candidate_gate(E.AUX_FEEDBACK, True)
        c_fail = candidate_gate(E.AUX_FEEDBACK, False)

        selected_c = E.apply_screen_selection(
            b_pass, c_pass, comparison_with_ssim(0.0), comparison_with_ssim(0.0)
        )
        self.assertEqual(selected_c["selected_arm"], E.AUX_FEEDBACK)

        selected_b = E.apply_screen_selection(
            b_pass,
            c_pass,
            comparison_with_ssim(np.nextafter(0.0, -np.inf)),
            comparison_with_ssim(0.0),
        )
        self.assertEqual(selected_b["selected_arm"], E.AUX_ONLY)

        selected_b_after_c_failure = E.apply_screen_selection(
            b_pass, c_fail, comparison_with_ssim(0.1), comparison_with_ssim(0.1)
        )
        self.assertEqual(selected_b_after_c_failure["selected_arm"], E.AUX_ONLY)

        rejected = E.apply_screen_selection(
            b_fail,
            c_pass,
            comparison_with_ssim(-0.001),
            comparison_with_ssim(0.0),
        )
        self.assertIsNone(rejected["selected_arm"])
        self.assertEqual(rejected["result"], "reject_method")
        for outcome in (selected_c, selected_b, selected_b_after_c_failure, rejected):
            self.assertFalse(outcome["leaderboard_submission_authorized"])
            self.assertFalse(outcome["packaging_authorized"])
            self.assertFalse(outcome["screen_endpoint_submittable"])

    def test_integrity_failure_is_closed_and_contains_no_metrics(self) -> None:
        report = E.integrity_failure_report(RuntimeError("tamper"))
        self.assertEqual(report["status"], "invalid")
        self.assertEqual(report["screen"]["result"], "invalid_failed_screen")
        self.assertIsNone(report["screen"]["selected_arm"])
        self.assertNotIn("aggregate", report)
        self.assertNotIn("cases", report)


class BootstrapAndQuartileTests(unittest.TestCase):
    def test_patient_bootstrap_is_deterministic_and_case_weighted(self) -> None:
        values = [1.0, 3.0, 10.0]
        patients = ["p-a", "p-a", "p-b"]
        observed = E.patient_cluster_bootstrap_interval(
            values, patients, replicates=257, seed=17
        )
        repeated = E.patient_cluster_bootstrap_interval(
            values, patients, replicates=257, seed=17
        )
        self.assertEqual(observed, repeated)

        sums = np.asarray([4.0, 10.0], dtype=np.float64)
        counts = np.asarray([2.0, 1.0], dtype=np.float64)
        rng = np.random.default_rng(17)
        sampled = rng.integers(0, 2, size=(257, 2), endpoint=False)
        means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
        expected = np.quantile(means, [0.025, 0.975], method="linear").tolist()
        np.testing.assert_array_equal(observed, expected)

        case_weighted = (1.0 + 3.0 + 10.0) / 3.0
        patient_mean_weighted = ((1.0 + 3.0) / 2.0 + 10.0) / 2.0
        self.assertNotEqual(case_weighted, patient_mean_weighted)

    def test_quartiles_use_stable_volume_then_case_id_rank_and_array_split(self) -> None:
        case_ids = ["c", "a", "b", "j", "i", "h", "g", "f", "e", "d"]
        volumes = [1] * 10
        assignment = E.assign_validation_quartiles(case_ids, volumes)
        self.assertEqual(
            {quartile: sum(value == quartile for value in assignment.values()) for quartile in E.QUARTILES},
            {"Q1": 3, "Q2": 3, "Q3": 2, "Q4": 2},
        )
        self.assertEqual({case_id for case_id, q in assignment.items() if q == "Q1"}, {"a", "b", "c"})
        self.assertEqual({case_id for case_id, q in assignment.items() if q == "Q4"}, {"i", "j"})
        with self.assertRaises(ValueError):
            E.assign_validation_quartiles(["a", "a"], [1, 2])
        with self.assertRaises(ValueError):
            E.assign_validation_quartiles(["a"], [0])


class NoSubmissionAndFailurePathTests(unittest.TestCase):
    def test_evaluator_has_no_callable_packaging_or_submission_surface(self) -> None:
        tree = ast.parse(Path(E.__file__).read_text(encoding="ascii"))
        callable_names = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Name, ast.Attribute)):
                name = getattr(node, "name", getattr(node, "id", getattr(node, "attr", "")))
                callable_names.append(str(name).lower())
        self.assertFalse(any("submit" in name or "packag" in name for name in callable_names))
        parsed = E.parse_args(
            ["--data", "d", "--gate", "g", "--endpoint", "e", "--output", "o"]
        )
        self.assertEqual(set(vars(parsed)), {"data", "gate", "endpoint", "output"})

    def test_main_writes_invalid_failed_screen_and_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            argv = [
                "--data",
                "d",
                "--gate",
                "g",
                "--endpoint",
                "e",
                "--output",
                str(output),
            ]
            with mock.patch.object(E, "run_evaluation", side_effect=RuntimeError("broken")):
                self.assertEqual(E.main(argv), 2)
            report = json.loads(output.read_text(encoding="ascii"))
            self.assertEqual(report["status"], "invalid")
            self.assertEqual(report["screen"]["result"], "invalid_failed_screen")


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in the local test environment")
class TorchForwardTests(unittest.TestCase):
    class DummyModel(torch.nn.Module if torch is not None else object):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, bool]] = []

        def forward_arm(self, image, arm):
            self.calls.append((arm, torch.is_grad_enabled()))
            batch, _, depth, height, width = image.shape
            prediction = torch.zeros(
                (batch, 1, depth, height, width), dtype=torch.float32, device=image.device
            )
            logits = torch.zeros(
                (batch, 4, depth, height, width), dtype=torch.float32, device=image.device
            )
            return SimpleNamespace(image=prediction, tissue_logits=logits)

    def test_exactly_one_float32_eval_forward_per_arm(self) -> None:
        models = {arm: self.DummyModel().eval() for arm in E.ARMS}
        image = torch.zeros((1, 2, 3, 4, 5), dtype=torch.float32)
        counts = {arm: 0 for arm in E.ARMS}
        outputs = E.forward_all_arms_once(models, image, torch, counts)
        self.assertEqual(tuple(outputs), E.ARMS)
        self.assertEqual(counts, {arm: 1 for arm in E.ARMS})
        for arm, model in models.items():
            self.assertEqual(model.calls, [(arm, False)])
        with self.assertRaises(ValueError):
            E.forward_all_arms_once(models, image.double(), torch, counts)
        with self.assertRaises(ValueError):
            E.forward_all_arms_once({E.IMAGE_ONLY: models[E.IMAGE_ONLY]}, image, torch, counts)

    def test_tissue_dice_uses_only_healthy_voxels_and_all_four_classes(self) -> None:
        target = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.int64)
        healthy = torch.ones_like(target, dtype=torch.bool)
        logits = torch.full((1, 4, 1, 2, 2), -80.0, dtype=torch.float32)
        for index, label in enumerate((0, 1, 2, 3)):
            row, column = divmod(index, 2)
            logits[0, label, 0, row, column] = 80.0
        result = E.tissue_soft_dice_from_logits(logits, target, healthy, torch)
        self.assertAlmostEqual(result["macro_soft_dice"], 1.0, places=6)
        self.assertEqual(set(result["per_class_soft_dice"]), set(E.TISSUE_CLASS_NAMES))

        larger_target = torch.zeros((2, 2, 2), dtype=torch.int64)
        selected = torch.zeros_like(larger_target, dtype=torch.bool)
        selected[0] = True
        baseline_logits = torch.zeros((1, 4, 2, 2, 2), dtype=torch.float32)
        changed_outside = baseline_logits.clone()
        changed_outside[:, :, 1] = 1e6
        first = E.tissue_soft_dice_from_logits(
            baseline_logits, larger_target, selected, torch
        )
        second = E.tissue_soft_dice_from_logits(
            changed_outside, larger_target, selected, torch
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main(verbosity=2)
