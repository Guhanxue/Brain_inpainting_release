#!/usr/bin/env python3
"""Focused tests for the coarse-tissue feedback model foundation."""

from __future__ import annotations

from collections import OrderedDict
import math
import os
import unittest

import numpy as np

import coarse_synthseg_tissue as S
import coarse_tissue_feedback_contract as C

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import coarse_tissue_feedback_loss as L
    import models_coarse_tissue_feedback as F
    import models_winner as W
    import verify_coarse_tissue_feedback_foundation as V
else:
    L = None
    F = None
    W = None
    V = None


class ContractAndMappingTests(unittest.TestCase):
    def test_frozen_arm_contract(self) -> None:
        self.assertEqual(C.ARMS, ("image_only", "aux_only", "aux_feedback"))
        self.assertEqual(C.arm_spec(C.IMAGE_ONLY_ARM).tissue_loss_weight, 0.0)
        self.assertEqual(C.arm_spec(C.IMAGE_ONLY_ARM).feedback_coefficient, 0)
        self.assertEqual(C.arm_spec(C.AUX_ONLY_ARM).tissue_loss_weight, 0.03)
        self.assertEqual(C.arm_spec(C.AUX_ONLY_ARM).feedback_coefficient, 0)
        self.assertEqual(C.arm_spec(C.AUX_FEEDBACK_ARM).tissue_loss_weight, 0.03)
        self.assertEqual(C.arm_spec(C.AUX_FEEDBACK_ARM).feedback_coefficient, 1)
        self.assertEqual(C.QUARTILE_SIZE_WEIGHTS, (0.5, 0.75, 1.0, 1.75))
        self.assertEqual(C.MODEL_PARAMETER_COUNT, 4_426_361)
        with self.assertRaisesRegex(ValueError, "unknown"):
            C.arm_spec("not_an_arm")

    def test_complete_explicit_coarse_mapping(self) -> None:
        labels = np.array(
            [
                0,
                *sorted(S.CSF_ASEG_LABELS),
                *sorted(S.GRAY_MATTER_ASEG_LABELS),
                *sorted(S.WHITE_MATTER_ASEG_LABELS),
            ],
            dtype=np.int32,
        )
        before = labels.copy()
        tissue = S.synthseg_to_coarse_tissue(labels)

        self.assertEqual(int(tissue[0]), S.BACKGROUND)
        offset = 1
        self.assertTrue(np.all(tissue[offset : offset + len(S.CSF_ASEG_LABELS)] == S.CSF_CLASS))
        offset += len(S.CSF_ASEG_LABELS)
        self.assertTrue(
            np.all(
                tissue[offset : offset + len(S.GRAY_MATTER_ASEG_LABELS)]
                == S.GRAY_MATTER_CLASS
            )
        )
        offset += len(S.GRAY_MATTER_ASEG_LABELS)
        self.assertTrue(
            np.all(
                tissue[offset : offset + len(S.WHITE_MATTER_ASEG_LABELS)]
                == S.WHITE_MATTER_CLASS
            )
        )
        self.assertEqual(tissue.dtype, np.uint8)
        self.assertEqual(set(labels.tolist()), S.ALLOWED_ASEG_LABELS)
        np.testing.assert_array_equal(labels, before)

    def test_mapping_rejects_malformed_labels(self) -> None:
        malformed = [
            (np.array([-1], dtype=np.int16), ValueError, "negative"),
            (np.array([1.5], dtype=np.float32), ValueError, "non-integral"),
            (np.array([np.nan]), ValueError, "non-finite"),
            (np.array([np.inf]), ValueError, "non-finite"),
            (np.array([True]), TypeError, "integer or real floating"),
            (np.array([1 + 0j]), TypeError, "integer or real floating"),
            (np.array([999], dtype=np.int64), ValueError, "unknown"),
            (
                np.array([np.iinfo(np.uint64).max], dtype=np.uint64),
                ValueError,
                "integer range",
            ),
        ]
        for labels, exception, message in malformed:
            with self.subTest(message=message):
                with self.assertRaisesRegex(exception, message):
                    S.synthseg_to_coarse_tissue(labels)

    def test_freesurfer_only_labels_are_not_in_the_frozen_synthseg_schema(self) -> None:
        for label in (24, 72, 77, 85, 251, 252, 253, 254, 255):
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "unknown"):
                    S.synthseg_to_coarse_tissue(np.array([label], dtype=np.int16))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ModelFoundationTests(unittest.TestCase):
    @staticmethod
    def _nonzero_gradient(parameter: torch.nn.Parameter) -> bool:
        return parameter.grad is not None and bool(torch.count_nonzero(parameter.grad).item())

    def test_parameter_count_state_shapes_and_identical_arm_initialization(self) -> None:
        torch.manual_seed(7)
        source = W.build_winner_model().state_dict()
        models = F.build_arm_models_from_winner_state_dict(source)
        reference = models[C.ARMS[0]].state_dict()

        for arm, model in models.items():
            self.assertEqual(sum(p.numel() for p in model.parameters()), 4_426_361, arm)
            self.assertEqual(tuple(model.tissue_head.weight.shape), (4, 16, 1, 1, 1))
            self.assertEqual(tuple(model.tissue_head.bias.shape), (4,))
            self.assertEqual(tuple(model.tissue_feedback.weight.shape), (1, 4, 1, 1, 1))
            self.assertIsNone(model.tissue_feedback.bias)
            self.assertEqual(torch.count_nonzero(model.tissue_feedback.weight).item(), 0)
            self.assertEqual(set(model.state_dict()), set(reference))
            for name, tensor in model.state_dict().items():
                self.assertEqual(tuple(tensor.shape), tuple(reference[name].shape), name)
                self.assertTrue(torch.equal(tensor, reference[name]), f"{arm}: {name}")

    def test_wrapper_preserves_global_rng_and_head_rows_are_class_distinct(self) -> None:
        torch.manual_seed(91)
        before = torch.random.get_rng_state().clone()
        accelerator_before = {}
        if torch.cuda.is_available():
            accelerator_before["cuda"] = tuple(
                state.clone() for state in torch.cuda.get_rng_state_all()
            )
        for namespace_name in ("mps", "xpu"):
            namespace = getattr(torch, namespace_name, None)
            if (
                namespace is not None
                and hasattr(namespace, "is_available")
                and namespace.is_available()
                and hasattr(namespace, "get_rng_state")
            ):
                accelerator_before[namespace_name] = namespace.get_rng_state().clone()
        first = F.build_model()
        after_first = torch.random.get_rng_state().clone()
        second = F.build_model()
        after_second = torch.random.get_rng_state().clone()

        self.assertTrue(torch.equal(before, after_first))
        self.assertTrue(torch.equal(before, after_second))
        if "cuda" in accelerator_before:
            for expected, actual in zip(
                accelerator_before["cuda"], torch.cuda.get_rng_state_all()
            ):
                self.assertTrue(torch.equal(expected, actual))
        for namespace_name in ("mps", "xpu"):
            if namespace_name in accelerator_before:
                namespace = getattr(torch, namespace_name)
                self.assertTrue(
                    torch.equal(
                        accelerator_before[namespace_name], namespace.get_rng_state()
                    )
                )
        self.assertTrue(torch.equal(first.tissue_head.weight, second.tissue_head.weight))
        self.assertTrue(torch.equal(first.tissue_head.bias, second.tissue_head.bias))
        rows = torch.cat(
            (first.tissue_head.weight.detach().flatten(1), first.tissue_head.bias[:, None]),
            dim=1,
        )
        self.assertGreater(torch.count_nonzero(rows).item(), 0)
        for first_class in range(C.TISSUE_CLASSES):
            for second_class in range(first_class + 1, C.TISSUE_CLASSES):
                self.assertFalse(torch.equal(rows[first_class], rows[second_class]))

    def test_global_default_float64_cannot_change_the_frozen_fp32_schema(self) -> None:
        source = W.build_winner_model().state_dict()
        reference = F.build_model()
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            actual = F.build_model_from_winner_state_dict(source)
            self.assertEqual(
                {parameter.dtype for parameter in actual.parameters()},
                {torch.float32},
            )
            self.assertTrue(
                torch.equal(actual.tissue_head.weight, reference.tissue_head.weight)
            )
            self.assertTrue(torch.equal(actual.tissue_head.bias, reference.tissue_head.bias))

            float64_source = W.build_winner_model().state_dict()
            with self.assertRaisesRegex(F.StateDictConversionError, "dtype"):
                F.convert_winner_state_dict(float64_source)
        finally:
            torch.set_default_dtype(previous_dtype)

    def test_strict_converter_clones_base_and_rejects_schema_drift(self) -> None:
        source = W.build_winner_model().state_dict()
        converted = F.convert_winner_state_dict(source)
        for name, tensor in source.items():
            copied = converted[f"base.{name}"]
            self.assertTrue(torch.equal(copied, tensor), name)
            self.assertNotEqual(
                copied.untyped_storage().data_ptr(), tensor.untyped_storage().data_ptr()
            )
        self.assertEqual(torch.count_nonzero(converted["tissue_feedback.weight"]).item(), 0)

        first = "downs.0.convs.0.weight"
        malformed = []
        missing = OrderedDict(source)
        missing.pop(first)
        malformed.append((missing, "missing keys"))
        unexpected = OrderedDict(source)
        unexpected["unexpected"] = torch.zeros(1)
        malformed.append((unexpected, "unexpected keys"))
        reordered = OrderedDict(source)
        reordered.move_to_end(first)
        malformed.append((reordered, "key order"))
        wrong_shape = OrderedDict(source)
        wrong_shape[first] = source[first][:, :1].clone()
        malformed.append((wrong_shape, "shape"))
        wrong_dtype = OrderedDict(source)
        wrong_dtype[first] = source[first].double()
        malformed.append((wrong_dtype, "dtype"))
        wrong_layout = OrderedDict(source)
        wrong_layout[first] = source[first].to_sparse()
        malformed.append((wrong_layout, "layout"))
        not_a_tensor = OrderedDict(source)
        not_a_tensor[first] = None
        malformed.append((not_a_tensor, "expected tensor"))
        nonfinite = OrderedDict(source)
        nonfinite[first] = source[first].clone()
        nonfinite[first].flatten()[0] = float("nan")
        malformed.append((nonfinite, "non-finite"))
        for state, message in malformed:
            with self.subTest(message=message):
                with self.assertRaisesRegex(F.StateDictConversionError, message):
                    F.convert_winner_state_dict(state)

    def test_arbitrary_input_exact_forward_parity_and_feature_shape(self) -> None:
        torch.manual_seed(20_260_714)
        base = W.build_winner_model().eval()
        model = F.build_model_from_winner_state_dict(base.state_dict()).eval()
        image = torch.randn((1, 2, 32, 32, 32), dtype=torch.float32)

        with torch.inference_mode():
            expected = base(image)
            parity = F.verify_forward_parity(base, model, image)
            for arm in C.ARMS:
                output = model.forward_arm(image, arm)
                self.assertTrue(torch.equal(output.image, expected), arm)
                self.assertEqual(tuple(output.tissue_logits.shape), (1, 4, 32, 32, 32))
                self.assertEqual(tuple(output.final_features.shape), (1, 16, 32, 32, 32))
        self.assertEqual(parity, {arm: True for arm in C.ARMS})

    def test_feedback_is_bypassed_when_disabled_and_uses_centered_probabilities(self) -> None:
        torch.manual_seed(29)
        base = W.build_winner_model().eval()
        model = F.build_model_from_winner_state_dict(base.state_dict()).eval()
        image = torch.randn((1, 2, 32, 32, 32), dtype=torch.float32)
        calls = []
        hook = model.tissue_feedback.register_forward_hook(
            lambda _module, _inputs, _output: calls.append(True)
        )
        try:
            with torch.inference_mode():
                model.forward_arm(image, C.IMAGE_ONLY_ARM)
                model.forward_arm(image, C.AUX_ONLY_ARM)
                self.assertEqual(calls, [])

                model.tissue_head.weight.zero_()
                model.tissue_head.bias.zero_()
                model.tissue_feedback.weight.fill_(3.0)
                expected = base(image)
                actual = model.forward_arm(image, C.AUX_FEEDBACK_ARM).image
                self.assertEqual(calls, [True])
                self.assertTrue(torch.equal(actual, expected))
        finally:
            hook.remove()

    def test_gradient_routing_for_all_three_arms(self) -> None:
        torch.manual_seed(31)
        source = W.build_winner_model().state_dict()
        models = F.build_arm_models_from_winner_state_dict(source)
        image = torch.randn((1, 2, 32, 32, 32), dtype=torch.float32)
        image_target = torch.zeros((1, 1, 32, 32, 32), dtype=torch.float32)
        tissue_target = torch.zeros((1, 32, 32, 32), dtype=torch.long)
        tissue_target[:, 8:16] = 1
        tissue_target[:, 16:24] = 2
        tissue_target[:, 24:] = 3
        healthy = torch.zeros((1, 1, 32, 32, 32), dtype=torch.bool)
        healthy[:, :, 4:28, 4:28, 4:28] = True

        observed = {}
        gradients = {}
        for arm, model in models.items():
            model.eval()
            model.zero_grad(set_to_none=True)
            output = model.forward_arm(image, arm)
            image_loss = torch.square(output.image - image_target).mean()
            spec = C.arm_spec(arm)
            total = image_loss
            if spec.tissue_loss_weight:
                tissue = L.healthy_void_tissue_loss(
                    output.tissue_logits,
                    tissue_target,
                    healthy,
                    quartile_indices=3,
                )
                total = total + spec.tissue_loss_weight * tissue.loss
            total.backward()
            observed[arm] = {
                "base": self._nonzero_gradient(model.base.downs[0].convs[0].weight),
                "head": self._nonzero_gradient(model.tissue_head.weight),
                "feedback": self._nonzero_gradient(model.tissue_feedback.weight),
            }
            gradients[arm] = {
                "base": model.base.downs[0].convs[0].weight.grad.detach().clone(),
                "head": (
                    model.tissue_head.weight.grad.detach().clone()
                    if model.tissue_head.weight.grad is not None
                    else None
                ),
            }

        self.assertEqual(
            observed,
            {
                C.IMAGE_ONLY_ARM: {"base": True, "head": False, "feedback": False},
                C.AUX_ONLY_ARM: {"base": True, "head": True, "feedback": False},
                C.AUX_FEEDBACK_ARM: {"base": True, "head": True, "feedback": True},
            },
        )
        self.assertTrue(
            torch.equal(
                gradients[C.AUX_ONLY_ARM]["base"],
                gradients[C.AUX_FEEDBACK_ARM]["base"],
            )
        )
        self.assertTrue(
            torch.equal(
                gradients[C.AUX_ONLY_ARM]["head"],
                gradients[C.AUX_FEEDBACK_ARM]["head"],
            )
        )

    def test_optional_real_input_and_checkpoint_exact_parity(self) -> None:
        checkpoint = os.environ.get("BRATS_COARSE_TISSUE_CHECKPOINT")
        case = os.environ.get("BRATS_COARSE_TISSUE_REAL_CASE")
        if not checkpoint or not case:
            self.skipTest("real checkpoint/case environment is not configured")
        device = os.environ.get("BRATS_COARSE_TISSUE_DEVICE", "cpu")
        report = V.verify(
            checkpoint,
            device_name=device,
            arbitrary_shape=(32, 32, 32),
            case=case,
            real_patch=(32, 32, 32),
        )
        self.assertEqual(report["parameter_count"], 4_426_361)
        self.assertTrue(all(report["arbitrary_forward_parity"].values()))
        self.assertTrue(all(report["real_forward_parity"].values()))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class StructuralLossTests(unittest.TestCase):
    def test_uniform_logits_match_analytic_ce_and_macro_dice(self) -> None:
        logits = torch.zeros((1, 4, 1, 1, 4), dtype=torch.float64, requires_grad=True)
        target = torch.full((1, 1, 1, 4), 2, dtype=torch.long)
        healthy = torch.ones((1, 1, 1, 1, 4), dtype=torch.bool)
        result = L.healthy_void_tissue_loss(logits, target, healthy, quartile_indices=3)

        expected_ce = math.log(4.0)
        present_dice = (2.0 + C.LOSS_SMOOTH) / (5.0 + C.LOSS_SMOOTH)
        absent_dice = C.LOSS_SMOOTH / (1.0 + C.LOSS_SMOOTH)
        expected_dice = (present_dice + 3.0 * absent_dice) / 4.0
        expected = 1.75 * (
            expected_ce + C.MACRO_DICE_LOSS_WEIGHT * (1.0 - expected_dice)
        )
        self.assertAlmostEqual(float(result.cross_entropy), expected_ce, places=6)
        self.assertAlmostEqual(float(result.macro_dice), expected_dice, places=6)
        self.assertAlmostEqual(float(result.loss), expected, places=6)
        self.assertEqual(result.present_class_count, 1)
        self.assertEqual(result.loss.dtype, torch.float32)
        self.assertEqual(result.cross_entropy.dtype, torch.float32)
        self.assertEqual(result.macro_dice.dtype, torch.float32)
        result.loss.backward()
        self.assertGreater(torch.count_nonzero(logits.grad).item(), 0)

    def test_frozen_quartile_weights_scale_the_same_sample(self) -> None:
        logits = torch.zeros((1, 4, 1, 1, 2), dtype=torch.float32)
        target = torch.tensor([[[[1, 2]]]], dtype=torch.long)
        healthy = torch.ones((1, 1, 1, 1, 2), dtype=torch.bool)
        losses = [
            L.healthy_void_tissue_loss(logits, target, healthy, index).loss
            for index in range(4)
        ]
        base = float(losses[2])
        ratios = tuple(float(loss) / base for loss in losses)
        for actual, expected in zip(ratios, C.QUARTILE_SIZE_WEIGHTS):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_unhealthy_and_outside_void_labels_do_not_change_loss_or_gradient(self) -> None:
        torch.manual_seed(41)
        seed_logits = torch.randn((1, 4, 2, 3, 4), dtype=torch.float64)
        healthy = torch.zeros((1, 1, 2, 3, 4), dtype=torch.bool)
        healthy[:, :, 0, 1, 1:3] = True
        selected_logits = healthy.expand(-1, 4, -1, -1, -1)
        logits_a = seed_logits.clone().requires_grad_(True)
        logits_b_values = seed_logits.clone()
        logits_b_values[~selected_logits] += 100.0
        logits_b = logits_b_values.requires_grad_(True)
        unhealthy = torch.zeros_like(healthy)
        unhealthy[:, :, 1, 0:2, 0:2] = True
        target_a = torch.zeros((1, 2, 3, 4), dtype=torch.long)
        target_a[:, 0, 1, 1] = 1
        target_a[:, 0, 1, 2] = 3
        target_b = target_a.clone()
        target_b[unhealthy[:, 0]] = 99
        target_b[(~healthy[:, 0]) & (~unhealthy[:, 0])] = -100

        result_a = L.healthy_void_tissue_loss(logits_a, target_a, healthy, 2)
        result_b = L.healthy_void_tissue_loss(logits_b, target_b, healthy, 2)
        result_a.loss.backward()
        result_b.loss.backward()

        self.assertTrue(torch.equal(result_a.loss, result_b.loss))
        self.assertTrue(
            torch.equal(logits_a.grad[selected_logits], logits_b.grad[selected_logits])
        )
        self.assertEqual(torch.count_nonzero(logits_a.grad[~selected_logits]).item(), 0)
        self.assertEqual(torch.count_nonzero(logits_b.grad[~selected_logits]).item(), 0)

    def test_selected_label_and_shape_validation(self) -> None:
        logits = torch.zeros((1, 4, 2, 2, 2))
        target = torch.zeros((1, 2, 2, 2), dtype=torch.long)
        healthy = torch.ones((1, 1, 2, 2, 2), dtype=torch.bool)
        target[:, 0, 0, 0] = 4
        with self.assertRaisesRegex(ValueError, "labels"):
            L.healthy_void_tissue_loss(logits, target, healthy, 0)
        with self.assertRaisesRegex(ValueError, "quartile"):
            L.healthy_void_tissue_loss(logits, target.clamp_max(3), healthy, 4)
        invalid_quartiles = (
            1.0,
            True,
            [1.9],
            ["2"],
            [False],
            torch.tensor([2.8]),
            torch.tensor([True]),
        )
        for quartiles in invalid_quartiles:
            with self.subTest(quartiles=repr(quartiles)):
                with self.assertRaisesRegex(ValueError, "quartile"):
                    L.healthy_void_tissue_loss(
                        logits,
                        target.clamp_max(3),
                        healthy,
                        quartiles,
                    )
        with self.assertRaisesRegex(ValueError, "empty"):
            L.healthy_void_tissue_loss(
                logits,
                target.clamp_max(3),
                torch.zeros_like(healthy),
                0,
            )


if __name__ == "__main__":
    unittest.main()
