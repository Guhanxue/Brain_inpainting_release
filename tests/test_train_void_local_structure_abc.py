#!/usr/bin/env python3
"""Focused tests for the void-local structure A/B/C training endpoint."""

from __future__ import annotations

import copy
import contextlib
import hashlib
import json
import tempfile
import unittest
from unittest import mock
from collections import OrderedDict
from pathlib import Path

import nibabel as nib
import numpy as np

import coarse_synthseg_tissue as S
import coarse_tissue_feedback_contract as F
import void_local_structure_training_contract as C
import void_local_structure_training_data as D

try:
    import torch
    from monai.losses import SSIMLoss

    import train_void_local_structure_abc as T
    import void_local_structure_deterministic_reflection_pad as P
except ImportError:
    torch = None
    SSIMLoss = None
    T = None
    P = None

TorchModuleBase = torch.nn.Module if torch is not None else object


class _FiniteFlag:
    def all(self) -> "_FiniteFlag":
        return self

    def item(self) -> bool:
        return True


class _TensorStub:
    """Minimal tensor protocol for contract tests on hosts without PyTorch."""

    dtype = "float32"
    device = "cpu"

    def __init__(self, shape: tuple[int, ...], scalar: float | None = None) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self._scalar = scalar

    def numel(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    def item(self) -> float:
        if self._scalar is None or self.numel() != 1:
            raise ValueError("only scalar stubs have an item")
        return self._scalar

    def is_floating_point(self) -> bool:
        return True

    def isfinite(self) -> _FiniteFlag:
        return _FiniteFlag()


class DatasetAlignmentTests(unittest.TestCase):
    def test_exact_affine_shape_and_strict_synthseg_labels(self) -> None:
        shape = (5, 6, 7)
        affine = np.eye(4, dtype=np.float64)
        t1 = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)
        labels = np.zeros(shape, dtype=np.int16)
        labels[0] = 4
        labels[1] = 3
        labels[2] = 2
        tissue = nib.Nifti1Image(labels, affine.copy())
        coarse, observed = D.validate_aligned_tissue_image(
            t1, tissue, "case", expected_shape=shape
        )
        self.assertEqual(observed, [0, 2, 3, 4])
        self.assertEqual(set(np.unique(coarse).tolist()), {0, 1, 2, 3})

        shifted = affine.copy()
        shifted[0, 3] = np.nextafter(0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "exactly equal"):
            D.validate_aligned_tissue_image(
                t1,
                nib.Nifti1Image(labels, shifted),
                "case",
                expected_shape=shape,
            )
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            D.validate_aligned_tissue_image(
                t1,
                nib.Nifti1Image(labels[:, :, :-1], affine),
                "case",
                expected_shape=shape,
            )
        malformed = labels.copy()
        malformed[0, 0, 0] = 999
        with self.assertRaisesRegex(ValueError, "unknown"):
            D.validate_aligned_tissue_image(
                t1,
                nib.Nifti1Image(malformed, affine),
                "case",
                expected_shape=shape,
            )

    def test_affine_hash_has_frozen_little_endian_float64_convention(self) -> None:
        affine = np.arange(16, dtype=np.float64).reshape(4, 4)
        import hashlib

        expected = hashlib.sha256(
            np.asarray(affine, dtype="<f8").tobytes(order="C")
        ).hexdigest()
        self.assertEqual(D.affine_sha256(affine), expected)


class QuartileAndScheduleTests(unittest.TestCase):
    @staticmethod
    def _quartile_sources() -> list[dict[str, object]]:
        records = []
        for dataset_index in range(C.EXPECTED_UPDATES):
            case_index, mask_index = divmod(dataset_index, C.MASKS_PER_CASE)
            records.append(
                {
                    "dataset_index": dataset_index,
                    "case_id": f"case-{1000 - case_index:04d}",
                    "mask_index": mask_index,
                    "healthy_voxels": 1 + (dataset_index * 37) % 113,
                }
            )
        return records

    def test_quartiles_are_frozen_by_size_case_and_mask_with_array_split(self) -> None:
        sources = self._quartile_sources()
        frozen = D.assign_training_quartiles(sources)
        self.assertEqual(len(frozen), C.EXPECTED_UPDATES)
        counts = {label: 0 for label in ("Q1", "Q2", "Q3", "Q4")}
        for record in frozen:
            counts[str(record["quartile"])] += 1
        self.assertEqual(counts, {"Q1": 1252, "Q2": 1251, "Q3": 1251, "Q4": 1251})

        ranked = sorted(
            frozen,
            key=lambda record: (
                record["healthy_voxels"],
                record["case_id"],
                record["mask_index"],
            ),
        )
        self.assertTrue(all(record["quartile"] == "Q1" for record in ranked[:1252]))
        self.assertTrue(
            all(record["quartile"] == "Q2" for record in ranked[1252:2503])
        )
        self.assertTrue(
            all(record["quartile"] == "Q3" for record in ranked[2503:3754])
        )
        self.assertTrue(all(record["quartile"] == "Q4" for record in ranked[3754:]))
        second = D.assign_training_quartiles(list(reversed(sources)))
        first_assignment = {
            record["dataset_index"]: record["quartile_index"] for record in frozen
        }
        second_assignment = {
            record["dataset_index"]: record["quartile_index"] for record in second
        }
        self.assertEqual(first_assignment, second_assignment)

    @unittest.skipIf(torch is None, "PyTorch and MONAI are not installed")
    def test_materialized_schedule_replays_source_loader_state_without_advancing_it(self) -> None:
        case_ids = [f"case-{index:04d}" for index in range(C.EXPECTED_TRAIN_CASES)]
        generator = torch.Generator(device="cpu").manual_seed(2026)
        source_state = generator.get_state().clone()
        first_indices, first_records, first_final = T.materialize_schedule(
            source_state, case_ids
        )
        second_indices, second_records, second_final = T.materialize_schedule(
            source_state, case_ids
        )
        self.assertEqual(first_indices, second_indices)
        self.assertEqual(first_records, second_records)
        self.assertTrue(torch.equal(first_final, second_final))
        self.assertTrue(torch.equal(generator.get_state(), source_state))
        self.assertEqual(len(set(first_indices)), C.EXPECTED_UPDATES)

        loader = torch.utils.data.DataLoader(
            list(range(C.EXPECTED_UPDATES)),
            batch_size=1,
            sampler=D.FixedScheduleSampler(first_indices),
            num_workers=0,
        )
        replayed = [int(batch[0]) for batch in loader]
        self.assertEqual(replayed, first_indices)
        self.assertEqual(
            C.schedule_records(replayed, case_ids),
            first_records,
        )


class CorpusAuditBindingTests(unittest.TestCase):
    def test_external_file_hash_semantic_hash_and_rows_are_all_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "data"
            structure_root = root / "structures"
            data_root.mkdir()
            structure_root.mkdir()
            manifest = []
            rows = []
            for index in range(C.EXPECTED_ALL_CASES):
                case_id = f"case-{index:04d}"
                digest = f"{index:064x}"[-64:]
                labels = [0, 2, 3, 4]
                manifest.append(
                    {
                        "case_id": case_id,
                        "path": str(structure_root / f"{case_id}-synthseg.nii.gz"),
                        "sha256": digest,
                        "shape": [240, 240, 155],
                        "affine_sha256": "0" * 64,
                        "allowed_labels": labels,
                    }
                )
                rows.append(
                    {
                        "case_id": case_id,
                        "role": "training" if index < C.EXPECTED_TRAIN_CASES else "validation",
                        "t1n": {},
                        "mask_healthy": {},
                        "structure": {
                            "path": f"{case_id}-synthseg.nii.gz",
                            "bytes": 1,
                            "sha256": digest,
                            "labels": labels,
                        },
                    }
                )
            semantic = {
                "schema": D.SYNTHSEG_AUDIT_SCHEMA,
                "data_root": str(data_root.resolve()),
                "structure_root": str(structure_root.resolve()),
                "expected_cases": C.EXPECTED_ALL_CASES,
                "cases": C.EXPECTED_ALL_CASES,
                "training_cases": C.EXPECTED_TRAIN_CASES,
                "validation_cases": C.EXPECTED_VALIDATION_CASES,
                "fold": C.FOLD,
                "folds": C.FOLDS,
                "split_seed": C.SPLIT_SEED,
                "allowed_aseg_labels": sorted(S.ALLOWED_ASEG_LABELS),
                "rows": rows,
                "all_inputs_stable": True,
                "training_launched": False,
                "evaluation_launched": False,
                "submission_authorized": False,
            }
            audit = {**semantic, "semantic_sha256": C.canonical_sha256(semantic)}
            path = root / "audit.json"
            path.write_text(json.dumps(audit, sort_keys=True), encoding="ascii")
            file_sha256 = D.streamed_sha256(path)
            binding = D.validate_synthseg_audit(
                path, file_sha256, data_root, structure_root, manifest
            )
            self.assertEqual(binding["file_sha256"], file_sha256)
            self.assertEqual(binding["semantic_sha256"], audit["semantic_sha256"])
            with self.assertRaisesRegex(ValueError, "launch gate"):
                D.validate_synthseg_audit(
                    path, "f" * 64, data_root, structure_root, manifest
                )


class EndpointSchemaTests(unittest.TestCase):
    @staticmethod
    def _tensor(shape: tuple[int, ...]):
        if torch is not None:
            return torch.zeros(shape, dtype=torch.float32, device="cpu")
        return _TensorStub(shape)

    @staticmethod
    def _step(value: int):
        if torch is not None:
            return torch.tensor(float(value), dtype=torch.float32, device="cpu")
        return _TensorStub((1,), scalar=float(value))

    def _model_state(self) -> OrderedDict[str, object]:
        state = OrderedDict(
            (f"base.parameter_{index:02d}", self._tensor((1,)))
            for index in range(C.BASE_ADAM_PARAMETERS)
        )
        state["tissue_head.weight"] = self._tensor((4, 16, 1, 1, 1))
        state["tissue_head.bias"] = self._tensor((4,))
        state["tissue_feedback.weight"] = self._tensor((1, 4, 1, 1, 1))
        return state

    def _optimizer(
        self,
        parameter_shapes: list[tuple[int, ...]],
        active_parameter_ids: set[int],
        step: int,
    ) -> dict[str, object]:
        state = {
            parameter_id: {
                "step": self._step(step),
                "exp_avg": self._tensor(parameter_shapes[parameter_id]),
                "exp_avg_sq": self._tensor(parameter_shapes[parameter_id]),
            }
            for parameter_id in sorted(active_parameter_ids)
        }
        return {
            "state": state,
            "param_groups": [
                {
                    "lr": C.LEARNING_RATE,
                    "betas": C.ADAM_BETAS,
                    "eps": 1e-8,
                    "weight_decay": 0,
                    "amsgrad": False,
                    "maximize": False,
                    "foreach": None,
                    "capturable": False,
                    "differentiable": False,
                    "fused": None,
                    "decoupled_weight_decay": False,
                    "params": list(range(len(parameter_shapes))),
                }
            ],
        }

    @staticmethod
    def _summary(count: int, *, zero: bool = False) -> dict[str, object]:
        if zero or count == 0:
            return {"count": count, "mean": 0.0, "min": 0.0, "max": 0.0}
        return {"count": count, "mean": 1.0, "min": 0.5, "max": 1.5}

    def _training_totals(self, arm: str) -> dict[str, object]:
        totals = {}
        for metric in C.TRAINING_TOTAL_KEYS:
            tissue_metric = metric in {"tissue_loss", "tissue_dice"}
            count = 0 if arm == F.IMAGE_ONLY_ARM and tissue_metric else C.EXPECTED_UPDATES
            zero = arm == F.IMAGE_ONLY_ARM and (
                tissue_metric or metric == "aux_gradient_norm_before_clip"
            )
            totals[metric] = self._summary(count, zero=zero)
        return totals

    @staticmethod
    def _rng() -> dict[str, object]:
        if torch is not None:
            states = [torch.arange(32, dtype=torch.uint8) + offset for offset in range(5)]
        else:
            states = [_TensorStub((32,)) for _ in range(5)]
        return {
            "final_cpu": states[0],
            "final_cuda_all": [states[1]],
            "final_numpy": np.random.RandomState(20260713).get_state(),
            "worker_initial": states[2],
            "worker_final": states[3],
            "schedule_generator_final": states[4],
        }

    def _validate(
        self,
        payload: dict[str, object],
        reference: dict[str, object] | None = None,
    ) -> None:
        """Bind synthetic fixture artifacts while exercising production validation."""

        reference = payload if reference is None else reference
        split = reference["split"]
        schedule = reference["schedule"]
        quartiles = reference["quartiles"]
        schedule_final = reference["rng"]["schedule_generator_final"]
        if torch is not None:
            schedule_final_sha256 = hashlib.sha256(
                schedule_final.contiguous().numpy().tobytes(order="C")
            ).hexdigest()
        else:
            schedule_final_sha256 = C.EXPECTED_SCHEDULE_GENERATOR_FINAL_STATE_SHA256
        bindings = {
            "EXPECTED_TRAIN_CASE_IDS_SEMANTIC_SHA256": C.canonical_sha256(
                split["train_case_ids"]
            ),
            "EXPECTED_VALIDATION_CASE_IDS_SEMANTIC_SHA256": C.canonical_sha256(
                split["validation_case_ids"]
            ),
            "EXPECTED_SCHEDULE_SEMANTIC_SHA256": schedule["semantic_sha256"],
            "EXPECTED_QUARTILES_SEMANTIC_SHA256": quartiles["semantic_sha256"],
            "EXPECTED_SCHEDULE_GENERATOR_FINAL_STATE_SHA256": schedule_final_sha256,
        }
        with contextlib.ExitStack() as stack:
            for name, value in bindings.items():
                stack.enter_context(mock.patch.object(C, name, value))
            C.validate_endpoint_schema(payload)

    def _endpoint(
        self,
        train_ids: list[str] | None = None,
        validation_ids: list[str] | None = None,
    ) -> dict[str, object]:
        train_ids = (
            [f"train-{index:04d}" for index in range(C.EXPECTED_TRAIN_CASES)]
            if train_ids is None
            else list(train_ids)
        )
        validation_ids = (
            [f"validation-{index:04d}" for index in range(C.EXPECTED_VALIDATION_CASES)]
            if validation_ids is None
            else list(validation_ids)
        )
        if len(train_ids) != C.EXPECTED_TRAIN_CASES or len(validation_ids) != (
            C.EXPECTED_VALIDATION_CASES
        ):
            raise ValueError("endpoint fixture requires the exact split counts")
        schedule = C.schedule_records(list(range(C.EXPECTED_UPDATES)), train_ids)
        quartiles = D.assign_training_quartiles(
            [
                {
                    "dataset_index": index,
                    "case_id": train_ids[index // C.MASKS_PER_CASE],
                    "mask_index": index % C.MASKS_PER_CASE,
                    "healthy_voxels": index + 1,
                }
                for index in range(C.EXPECTED_UPDATES)
            ]
        )
        synthseg = [
            {
                "case_id": case_id,
                "path": f"/structures/{case_id}-synthseg.nii.gz",
                "sha256": f"{index:064x}"[-64:],
                "shape": [240, 240, 155],
                "affine_sha256": "0" * 64,
                "allowed_labels": [0],
            }
            for index, case_id in enumerate(train_ids + validation_ids)
        ]
        training_inputs = [
            {
                "case_id": case_id,
                "t1n_path": f"/data/{case_id}/{case_id}-t1n.nii.gz",
                "t1n_sha256": f"{index + 10_000:064x}"[-64:],
                "mask_unhealthy_path": f"/data/{case_id}/{case_id}-mask-unhealthy.nii.gz",
                "mask_unhealthy_sha256": f"{index + 20_000:064x}"[-64:],
                "shape": [240, 240, 155],
                "affine_sha256": f"{index + 30_000:064x}"[-64:],
            }
            for index, case_id in enumerate(train_ids)
        ]
        base_shapes = [(1,)] * C.BASE_ADAM_PARAMETERS
        aux_shapes = [(4, 16, 1, 1, 1), (4,), (1, 4, 1, 1, 1)]
        active_aux = {
            F.IMAGE_ONLY_ARM: set(),
            F.AUX_ONLY_ARM: {0, 1},
            F.AUX_FEEDBACK_ARM: {0, 1, 2},
        }
        return {
            "schema": C.SCHEMA,
            "status": C.STATUS,
            "source_checkpoint_sha256": C.SOURCE_CHECKPOINT_SHA256,
            "split": {
                "fold": C.FOLD,
                "folds": C.FOLDS,
                "split_seed": C.SPLIT_SEED,
                "train_count": C.EXPECTED_TRAIN_CASES,
                "validation_count": C.EXPECTED_VALIDATION_CASES,
                "train_case_ids": train_ids,
                "validation_case_ids": validation_ids,
                "no_patient_overlap": True,
            },
            "schedule": {
                "construction": C.SCHEDULE_CONSTRUCTION,
                "records": schedule,
                "semantic_sha256": C.canonical_sha256(schedule),
                "observed_semantic_sha256": C.canonical_sha256(schedule),
            },
            "quartiles": {
                "construction": C.QUARTILE_CONSTRUCTION,
                "records": quartiles,
                "counts": {"Q1": 1252, "Q2": 1251, "Q3": 1251, "Q4": 1251},
                "semantic_sha256": C.canonical_sha256(quartiles),
            },
            "execution": copy.deepcopy(C.EXECUTION_CONTRACT),
            "optimizer_updates": C.EXPECTED_UPDATES,
            "arms": OrderedDict(
                (
                    arm,
                    {
                        "model": self._model_state(),
                        "base_optimizer": self._optimizer(
                            base_shapes,
                            set(range(C.BASE_ADAM_PARAMETERS)),
                            C.BASE_ADAM_FINAL_STEP,
                        ),
                        "aux_optimizer": self._optimizer(
                            aux_shapes,
                            active_aux[arm],
                            C.AUX_ADAM_FINAL_STEP,
                        ),
                        "training_totals": self._training_totals(arm),
                    },
                )
                for arm in F.ARMS
            ),
            "rng": self._rng(),
            "provenance": {
                "source_checkpoint_path": "/source.pt",
                "mask_root": "/masks",
                "mask_manifest_path": "/masks/manifest.json",
                "mask_manifest_sha256": C.FOLD_CLEAN_MANIFEST_SHA256,
                "synthseg_root": "/structures",
                "synthseg_manifest": synthseg,
                "synthseg_manifest_semantic_sha256": C.canonical_sha256(synthseg),
                "synthseg_audit_path": "/audit.json",
                "synthseg_audit_sha256": "1" * 64,
                "synthseg_audit_semantic_sha256": "2" * 64,
                "training_input_manifest": training_inputs,
                "training_input_manifest_semantic_sha256": C.canonical_sha256(
                    training_inputs
                ),
                "code_sha256": {},
            },
        }

    def test_exact_endpoint_schema_and_fail_closed_update_count(self) -> None:
        endpoint = self._endpoint()
        self._validate(endpoint)
        tampered = dict(endpoint)
        tampered["optimizer_updates"] = C.EXPECTED_UPDATES - 1
        with self.assertRaisesRegex(ValueError, "5,005"):
            self._validate(tampered, endpoint)
        extended = dict(endpoint)
        extended["submission_zip"] = "/tmp/submission.zip"
        with self.assertRaisesRegex(ValueError, "top-level"):
            self._validate(extended, endpoint)

    def test_execution_rng_and_training_totals_tampering_fail_closed(self) -> None:
        endpoint = self._endpoint()

        execution = copy.deepcopy(endpoint)
        execution["execution"]["tf32"] = False
        with self.assertRaisesRegex(ValueError, "execution"):
            self._validate(execution, endpoint)

        rng = copy.deepcopy(endpoint)
        del rng["rng"]["worker_final"]
        with self.assertRaisesRegex(ValueError, "RNG schema"):
            self._validate(rng, endpoint)

        count = copy.deepcopy(endpoint)
        count["arms"][F.AUX_ONLY_ARM]["training_totals"]["image_loss"]["count"] -= 1
        with self.assertRaisesRegex(ValueError, "summary count"):
            self._validate(count, endpoint)

        dormant = copy.deepcopy(endpoint)
        dormant["arms"][F.IMAGE_ONLY_ARM]["training_totals"][
            "aux_gradient_norm_before_clip"
        ]["mean"] = 1e-12
        with self.assertRaisesRegex(ValueError, "exactly zero"):
            self._validate(dormant, endpoint)

    def test_optimizer_topology_step_and_moment_shape_tampering_fail_closed(self) -> None:
        endpoint = self._endpoint()

        step = copy.deepcopy(endpoint)
        step["arms"][F.AUX_ONLY_ARM]["aux_optimizer"]["state"][0]["step"] = self._step(
            C.AUX_ADAM_FINAL_STEP - 1
        )
        with self.assertRaisesRegex(ValueError, "step count"):
            self._validate(step, endpoint)

        active = copy.deepcopy(endpoint)
        active["arms"][F.IMAGE_ONLY_ARM]["aux_optimizer"]["state"][0] = {
            "step": self._step(C.AUX_ADAM_FINAL_STEP),
            "exp_avg": self._tensor((4, 16, 1, 1, 1)),
            "exp_avg_sq": self._tensor((4, 16, 1, 1, 1)),
        }
        with self.assertRaisesRegex(ValueError, "active-state"):
            self._validate(active, endpoint)

        shape = copy.deepcopy(endpoint)
        shape["arms"][F.AUX_FEEDBACK_ARM]["aux_optimizer"]["state"][2][
            "exp_avg"
        ] = self._tensor((4,))
        with self.assertRaisesRegex(ValueError, "shape differs"):
            self._validate(shape, endpoint)

        non_tensor = copy.deepcopy(endpoint)
        non_tensor["arms"][F.AUX_ONLY_ARM]["aux_optimizer"]["state"][0][
            "exp_avg_sq"
        ] = "not-a-tensor"
        with self.assertRaisesRegex(ValueError, "must be (?:a tensor|tensor-like)"):
            self._validate(non_tensor, endpoint)

    def test_schedule_quartile_and_manifest_tampering_fail_closed(self) -> None:
        endpoint = self._endpoint()

        schedule = copy.deepcopy(endpoint)
        schedule["schedule"]["records"][0]["case_id"] = "wrong-case"
        schedule_sha = C.canonical_sha256(schedule["schedule"]["records"])
        schedule["schedule"]["semantic_sha256"] = schedule_sha
        schedule["schedule"]["observed_semantic_sha256"] = schedule_sha
        with self.assertRaisesRegex(ValueError, "frozen source-derived order"):
            self._validate(schedule, endpoint)

        quartiles = copy.deepcopy(endpoint)
        first = quartiles["quartiles"]["records"][0]
        last = quartiles["quartiles"]["records"][-1]
        first["quartile_index"], last["quartile_index"] = (
            last["quartile_index"],
            first["quartile_index"],
        )
        first["quartile"], last["quartile"] = last["quartile"], first["quartile"]
        quartiles["quartiles"]["semantic_sha256"] = C.canonical_sha256(
            quartiles["quartiles"]["records"]
        )
        with self.assertRaisesRegex(ValueError, "frozen mask-bundle assignment"):
            self._validate(quartiles, endpoint)

        mask = copy.deepcopy(endpoint)
        mask["provenance"]["mask_manifest_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "exact audited bundle"):
            self._validate(mask, endpoint)

        inputs = copy.deepcopy(endpoint)
        inputs["provenance"]["training_input_manifest"][0], inputs["provenance"][
            "training_input_manifest"
        ][1] = (
            inputs["provenance"]["training_input_manifest"][1],
            inputs["provenance"]["training_input_manifest"][0],
        )
        inputs["provenance"]["training_input_manifest_semantic_sha256"] = C.canonical_sha256(
            inputs["provenance"]["training_input_manifest"]
        )
        with self.assertRaisesRegex(ValueError, "order differs"):
            self._validate(inputs, endpoint)


@unittest.skipIf(torch is None, "PyTorch and MONAI are not installed")
class TorchTrainingContractTests(unittest.TestCase):
    class TinyWrapper(TorchModuleBase):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Sequential(
                torch.nn.Conv3d(2, 4, 1),
                torch.nn.Dropout3d(0.5),
            )
            self.image_head = torch.nn.Conv3d(4, 1, 1)
            self.tissue_head = torch.nn.Conv3d(4, 4, 1)
            self.tissue_feedback = torch.nn.Conv3d(4, 1, 1, bias=False)
            torch.nn.init.zeros_(self.tissue_feedback.weight)

        def forward_arm(self, image: torch.Tensor, arm: str):
            feature = self.base(image)
            image_logit = self.image_head(feature)
            tissue_logits = self.tissue_head(feature)
            if F.arm_spec(arm).feedback_coefficient:
                centered = torch.softmax(tissue_logits.float(), dim=1) - 0.25
                image_logit = image_logit + self.tissue_feedback(
                    centered.to(image_logit.dtype)
                )
            return type(
                "Output",
                (),
                {
                    "image": torch.tanh(image_logit),
                    "tissue_logits": tissue_logits,
                },
            )()

    def _models(self):
        torch.manual_seed(41)
        source = self.TinyWrapper().state_dict()
        models = OrderedDict()
        for arm in F.ARMS:
            model = self.TinyWrapper()
            model.load_state_dict(source, strict=True)
            model.train()
            models[arm] = model
        return models

    def test_exact_base_optimizer_transfer_and_aux_dormancy(self) -> None:
        source_model = self.TinyWrapper()
        source_optimizer = torch.optim.Adam(
            source_model.base.parameters(), lr=C.LEARNING_RATE, betas=C.ADAM_BETAS
        )
        for parameter in source_model.base.parameters():
            parameter.grad = torch.ones_like(parameter)
        source_optimizer.step()
        models = self._models()
        base = OrderedDict(
            (arm, T.build_base_optimizer_from_source(model, source_optimizer.state_dict()))
            for arm, model in models.items()
        )
        aux = OrderedDict((arm, T.build_aux_optimizer(model)) for arm, model in models.items())
        T.assert_initial_optimizer_contract(models, base, aux)
        self.assertTrue(all(not optimizer.state for optimizer in aux.values()))

        model_b = models[F.AUX_ONLY_ARM]
        model_b.tissue_head.weight.grad = torch.ones_like(model_b.tissue_head.weight)
        model_b.tissue_head.bias.grad = torch.ones_like(model_b.tissue_head.bias)
        aux[F.AUX_ONLY_ARM].step()
        self.assertIn(model_b.tissue_head.weight, aux[F.AUX_ONLY_ARM].state)
        self.assertNotIn(model_b.tissue_feedback.weight, aux[F.AUX_ONLY_ARM].state)

    def test_base_and_auxiliary_gradient_clipping_are_independent(self) -> None:
        def clipped(auxiliary_scale: float):
            base = torch.nn.Parameter(torch.zeros(2))
            auxiliary = torch.nn.Parameter(torch.zeros(2))
            base.grad = torch.tensor([3.0, 4.0])
            auxiliary.grad = torch.tensor([6.0, 8.0]) * auxiliary_scale
            base_pre = torch.nn.utils.clip_grad_norm_([base], C.GRADIENT_CLIP_NORM)
            auxiliary_pre = torch.nn.utils.clip_grad_norm_(
                [auxiliary], C.GRADIENT_CLIP_NORM
            )
            return {
                "base_pre": float(base_pre),
                "auxiliary_pre": float(auxiliary_pre),
                "base_gradient": base.grad.detach().clone(),
                "auxiliary_gradient": auxiliary.grad.detach().clone(),
            }

        first = clipped(1.0)
        second = clipped(1_000.0)
        self.assertGreater(first["base_pre"], C.GRADIENT_CLIP_NORM)
        self.assertGreater(first["auxiliary_pre"], C.GRADIENT_CLIP_NORM)
        self.assertGreater(second["auxiliary_pre"], first["auxiliary_pre"])
        self.assertLessEqual(
            float(torch.linalg.vector_norm(first["base_gradient"])),
            C.GRADIENT_CLIP_NORM + 1e-6,
        )
        self.assertLessEqual(
            float(torch.linalg.vector_norm(first["auxiliary_gradient"])),
            C.GRADIENT_CLIP_NORM + 1e-6,
        )
        torch.testing.assert_close(
            first["base_gradient"], second["base_gradient"], rtol=0.0, atol=0.0
        )

    def test_rng_replay_fp32_tissue_loss_and_first_step_gradient_contract(self) -> None:
        models = self._models()
        shape = (1, 1, 16, 16, 16)
        torch.manual_seed(20260713)
        batch = {
            "voided": torch.randn(shape),
            "gt": torch.randn(shape).tanh(),
            "fill": torch.ones(shape),
            "healthy": torch.ones(shape, dtype=torch.bool),
            "tissue": (
                torch.arange(16**3, dtype=torch.long).reshape(1, 16, 16, 16) % 4
            ),
            "quartile_index": torch.tensor([3], dtype=torch.long),
        }
        ssim = SSIMLoss(spatial_dims=3, data_range=1.0)
        pre = T.capture_rng()
        _ = models[F.IMAGE_ONLY_ARM].forward_arm(
            torch.cat((batch["voided"], batch["fill"]), dim=1), F.IMAGE_ONLY_ARM
        )
        expected_post = T.capture_rng()
        T.restore_rng(pre)
        for model in models.values():
            model.zero_grad(set_to_none=True)
        result = T.paired_forward_backward(
            models, batch, ssim, torch.device("cpu"), use_bf16=False
        )
        T.assert_first_step_result_contract(result)
        self.assertTrue(T.same_rng(T.capture_rng(), expected_post))
        self.assertTrue(
            torch.equal(
                result[F.IMAGE_ONLY_ARM]["prediction"],
                result[F.AUX_ONLY_ARM]["prediction"],
            )
        )
        self.assertTrue(
            torch.equal(
                result[F.AUX_ONLY_ARM]["prediction"],
                result[F.AUX_FEEDBACK_ARM]["prediction"],
            )
        )
        self.assertEqual(result[F.AUX_ONLY_ARM]["tissue_loss"].dtype, torch.float32)
        T.assert_first_step_gradient_contract(models)

    def test_deterministic_reflection_padding_matches_native_forward_and_gradient(self) -> None:
        native_input = torch.randn((1, 2, 5, 6, 7), dtype=torch.float64, requires_grad=True)
        custom_input = native_input.detach().clone().requires_grad_(True)
        native = torch.nn.ReflectionPad3d(1)
        custom = P.VoidLocalStructureDeterministicReflectionPad3d(1)
        native_output = native(native_input)
        custom_output = custom(custom_input)
        self.assertTrue(torch.equal(native_output, custom_output))
        weight = torch.randn_like(native_output)
        (native_output * weight).sum().backward()
        (custom_output * weight).sum().backward()
        torch.testing.assert_close(custom_input.grad, native_input.grad, rtol=0.0, atol=1e-12)


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "CUDA PyTorch is unavailable")
class CudaPaddingTests(unittest.TestCase):
    def test_custom_padding_backward_is_bitwise_repeatable_on_cuda(self) -> None:
        pad = P.VoidLocalStructureDeterministicReflectionPad3d(1).cuda()
        source = torch.randn((1, 2, 7, 8, 9), device="cuda")
        weight = torch.randn((1, 2, 9, 10, 11), device="cuda")
        gradients = []
        for _ in range(2):
            candidate = source.detach().clone().requires_grad_(True)
            (pad(candidate) * weight).sum().backward()
            gradients.append(candidate.grad.detach().clone())
        self.assertTrue(torch.equal(gradients[0], gradients[1]))


if __name__ == "__main__":
    unittest.main()
