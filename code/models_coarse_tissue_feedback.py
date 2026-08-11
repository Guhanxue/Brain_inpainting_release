"""Function-preserving coarse-tissue feedback extension of WinnerUNet."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import coarse_tissue_feedback_contract as C
import models_winner


class StateDictConversionError(ValueError):
    """The source state is not the exact audited WinnerUNet schema."""


class TissueFeedbackOutput(NamedTuple):
    image: torch.Tensor
    tissue_logits: torch.Tensor
    final_features: torch.Tensor


class CoarseTissueFeedbackWinnerUNet(nn.Module):
    """WinnerUNet plus a coarse-tissue head and a zero-start image residual.

    All experiment arms use this exact module and state schema. Arm behavior is
    selected outside the state dict through the immutable arm contract.
    """

    def __init__(self) -> None:
        super().__init__()
        # Construction preserves the caller's CPU RNG state. The base remains
        # caller-state-dependent until a strict checkpoint is loaded, while the
        # branch initialization is reset to its own fixed seed.
        with torch.random.fork_rng(devices=[], enabled=True), torch.device("cpu"):
            self.base = models_winner.build_winner_model().float()
            self.tissue_head = nn.Conv3d(
                C.FINAL_FEATURE_CHANNELS,
                C.TISSUE_CLASSES,
                kernel_size=1,
                bias=True,
                device="cpu",
                dtype=torch.float32,
            )
            self.tissue_feedback = nn.Conv3d(
                C.TISSUE_CLASSES,
                1,
                kernel_size=1,
                bias=False,
                device="cpu",
                dtype=torch.float32,
            )
            branch_generator = torch.Generator(device="cpu").manual_seed(
                C.TISSUE_HEAD_INITIALIZATION_SEED
            )
            head_bound = 1.0 / math.sqrt(C.FINAL_FEATURE_CHANNELS)
            with torch.no_grad():
                self.tissue_head.weight.uniform_(
                    -head_bound,
                    head_bound,
                    generator=branch_generator,
                )
                self.tissue_head.bias.uniform_(
                    -head_bound,
                    head_bound,
                    generator=branch_generator,
                )
        self._validate_base_architecture()
        nn.init.zeros_(self.tissue_feedback.weight)
        self._validate_branch_initialization()

    def _validate_branch_initialization(self) -> None:
        flattened = torch.cat(
            (
                self.tissue_head.weight.detach().flatten(1),
                self.tissue_head.bias.detach()[:, None],
            ),
            dim=1,
        )
        if torch.count_nonzero(flattened).item() == 0:
            raise RuntimeError("coarse tissue-head initialization is all zero")
        for first in range(C.TISSUE_CLASSES):
            for second in range(first + 1, C.TISSUE_CLASSES):
                if torch.equal(flattened[first], flattened[second]):
                    raise RuntimeError("coarse tissue-head classes share an initialization")

    def _validate_base_architecture(self) -> None:
        if len(self.base.ups) != 3:
            raise RuntimeError("audited WinnerUNet must have exactly three up blocks")
        if not isinstance(self.base.output, nn.Sequential) or len(self.base.output) != 2:
            raise RuntimeError("audited WinnerUNet output head schema changed")
        image_head, activation = self.base.output
        if not isinstance(image_head, nn.Conv3d) or not isinstance(activation, nn.Tanh):
            raise RuntimeError("audited WinnerUNet image head schema changed")
        if (
            image_head.in_channels != C.FINAL_FEATURE_CHANNELS
            or image_head.out_channels != 1
            or image_head.kernel_size != (1, 1, 1)
        ):
            raise RuntimeError("audited WinnerUNet final feature contract changed")

    @property
    def image_head(self) -> nn.Conv3d:
        image_head = self.base.output[0]
        if not isinstance(image_head, nn.Conv3d):
            raise RuntimeError("audited WinnerUNet image head is not Conv3d")
        return image_head

    @property
    def image_activation(self) -> nn.Tanh:
        activation = self.base.output[1]
        if not isinstance(activation, nn.Tanh):
            raise RuntimeError("audited WinnerUNet image activation is not Tanh")
        return activation

    @staticmethod
    def _validate_image(image: torch.Tensor) -> None:
        if not isinstance(image, torch.Tensor):
            raise TypeError("image must be a torch.Tensor")
        if image.ndim != 5:
            raise ValueError(f"image must have NCDHW rank 5, got rank {image.ndim}")
        if image.shape[1] != 2:
            raise ValueError(f"image must have exactly 2 channels, got {image.shape[1]}")
        if not image.is_floating_point():
            raise TypeError("image must be floating point")

    def decode_final_features(self, image: torch.Tensor) -> torch.Tensor:
        """Run the unchanged Winner encoder/decoder and expose its 16 channels."""

        self._validate_image(image)
        skips = []
        features = image
        for down in self.base.downs:
            features, skip = down(features)
            skips.append(skip)
        features = self.base.bridge(features)
        for index, up in enumerate(self.base.ups):
            features = up(features, skips[-index - 1])
        if features.shape[1] != C.FINAL_FEATURE_CHANNELS:
            raise RuntimeError("WinnerUNet produced the wrong final feature width")
        return features

    def forward(
        self,
        image: torch.Tensor,
        *,
        feedback_coefficient: int = 0,
    ) -> TissueFeedbackOutput:
        if feedback_coefficient not in (0, 1):
            raise ValueError("feedback_coefficient must be exactly 0 or 1")

        final_features = self.decode_final_features(image)
        image_logit = self.image_head(final_features)
        tissue_logits = self.tissue_head(final_features)
        if feedback_coefficient:
            centered_probabilities = (
                F.softmax(tissue_logits.float(), dim=1) - (1.0 / C.TISSUE_CLASSES)
            ).to(image_logit.dtype)
            image_logit = image_logit + self.tissue_feedback(centered_probabilities)
        image_prediction = self.image_activation(image_logit)
        return TissueFeedbackOutput(image_prediction, tissue_logits, final_features)

    def forward_arm(self, image: torch.Tensor, arm: str) -> TissueFeedbackOutput:
        spec = C.arm_spec(arm)
        return self.forward(image, feedback_coefficient=spec.feedback_coefficient)


def _validate_source_state(
    winner_state_dict: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
) -> None:
    if not isinstance(winner_state_dict, Mapping):
        raise TypeError("winner_state_dict must be a mapping of names to tensors")
    non_string_keys = [repr(name) for name in winner_state_dict if not isinstance(name, str)]
    if non_string_keys:
        raise StateDictConversionError(f"state-dict keys must be strings: {non_string_keys}")

    source_keys = set(winner_state_dict)
    expected_keys = set(expected)
    missing = sorted(expected_keys - source_keys)
    unexpected = sorted(source_keys - expected_keys)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing keys: {missing}")
        if unexpected:
            details.append(f"unexpected keys: {unexpected}")
        raise StateDictConversionError("; ".join(details))
    if tuple(winner_state_dict) != tuple(expected):
        raise StateDictConversionError("state-dict key order differs from audited WinnerUNet")

    malformed = []
    for name, expected_tensor in expected.items():
        source_tensor = winner_state_dict[name]
        if not isinstance(source_tensor, torch.Tensor):
            malformed.append(f"{name}: expected tensor, got {type(source_tensor).__name__}")
            continue
        if source_tensor.shape != expected_tensor.shape:
            malformed.append(
                f"{name}: shape {tuple(source_tensor.shape)} != {tuple(expected_tensor.shape)}"
            )
        elif source_tensor.dtype != expected_tensor.dtype:
            malformed.append(f"{name}: dtype {source_tensor.dtype} != {expected_tensor.dtype}")
        elif source_tensor.layout != torch.strided:
            malformed.append(f"{name}: layout {source_tensor.layout} != torch.strided")
        elif not torch.isfinite(source_tensor).all().item():
            malformed.append(f"{name}: contains non-finite values")
    if malformed:
        raise StateDictConversionError("malformed tensors: " + "; ".join(malformed))


def _convert_against_model(
    winner_state_dict: Mapping[str, torch.Tensor],
    model: CoarseTissueFeedbackWinnerUNet,
) -> OrderedDict[str, torch.Tensor]:
    expected_base = model.base.state_dict()
    _validate_source_state(winner_state_dict, expected_base)

    converted: OrderedDict[str, torch.Tensor] = OrderedDict()
    for name in expected_base:
        converted[f"base.{name}"] = winner_state_dict[name].detach().clone()
    converted["tissue_head.weight"] = model.tissue_head.weight.detach().clone()
    converted["tissue_head.bias"] = model.tissue_head.bias.detach().clone()
    converted["tissue_feedback.weight"] = torch.zeros_like(model.tissue_feedback.weight)
    if set(converted) != set(model.state_dict()):
        raise RuntimeError("converted coarse-tissue state schema differs from the model")
    return converted


def convert_winner_state_dict(
    winner_state_dict: Mapping[str, torch.Tensor],
) -> OrderedDict[str, torch.Tensor]:
    """Strictly copy a Winner state and add the frozen branch initialization."""

    return _convert_against_model(winner_state_dict, CoarseTissueFeedbackWinnerUNet())


def _verify_loaded_model(
    model: CoarseTissueFeedbackWinnerUNet,
    winner_state_dict: Mapping[str, torch.Tensor],
) -> None:
    if (
        sum(parameter.numel() for parameter in model.parameters())
        != C.MODEL_PARAMETER_COUNT
    ):
        raise RuntimeError("coarse-tissue model parameter count changed")
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("coarse-tissue model parameters must be float32")
    loaded_base = model.base.state_dict()
    for name, source_tensor in winner_state_dict.items():
        loaded_tensor = loaded_base[name]
        source_on_target = source_tensor.detach().to(device=loaded_tensor.device)
        if not torch.equal(loaded_tensor, source_on_target):
            raise RuntimeError(f"base tensor changed while loading: {name}")
    if tuple(model.tissue_head.weight.shape) != (4, 16, 1, 1, 1):
        raise RuntimeError("coarse tissue-head weight shape changed")
    if tuple(model.tissue_head.bias.shape) != (4,):
        raise RuntimeError("coarse tissue-head bias shape changed")
    if tuple(model.tissue_feedback.weight.shape) != (1, 4, 1, 1, 1):
        raise RuntimeError("coarse feedback weight shape changed")
    if model.tissue_feedback.bias is not None:
        raise RuntimeError("coarse feedback unexpectedly has a bias")
    if torch.count_nonzero(model.tissue_feedback.weight).item() != 0:
        raise RuntimeError("coarse feedback is not exactly zero after conversion")


def build_model() -> CoarseTissueFeedbackWinnerUNet:
    return CoarseTissueFeedbackWinnerUNet()


def build_model_from_winner_state_dict(
    winner_state_dict: Mapping[str, torch.Tensor],
) -> CoarseTissueFeedbackWinnerUNet:
    model = CoarseTissueFeedbackWinnerUNet()
    converted = _convert_against_model(winner_state_dict, model)
    incompatible = model.load_state_dict(converted, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict coarse-tissue load failed: {incompatible}")
    _verify_loaded_model(model, winner_state_dict)
    return model


def build_arm_models_from_winner_state_dict(
    winner_state_dict: Mapping[str, torch.Tensor],
) -> OrderedDict[str, CoarseTissueFeedbackWinnerUNet]:
    """Build all arms from one exact converted state."""

    template = CoarseTissueFeedbackWinnerUNet()
    converted = _convert_against_model(winner_state_dict, template)
    models: OrderedDict[str, CoarseTissueFeedbackWinnerUNet] = OrderedDict()
    for arm in C.ARMS:
        model = CoarseTissueFeedbackWinnerUNet()
        incompatible = model.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"strict coarse-tissue arm load failed for {arm}: {incompatible}")
        _verify_loaded_model(model, winner_state_dict)
        models[arm] = model
    reference = models[C.ARMS[0]].state_dict()
    for arm, model in models.items():
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor, reference[name]):
                raise RuntimeError(f"arm initialization differs for {arm}: {name}")
    return models


@torch.no_grad()
def verify_forward_parity(
    base: models_winner.WinnerUNet,
    model: CoarseTissueFeedbackWinnerUNet,
    image: torch.Tensor,
) -> dict[str, bool]:
    """Verify exact initialization output parity for all declared arms."""

    base_mode, model_mode = base.training, model.training
    base.eval()
    model.eval()
    try:
        expected = base(image)
        result = {
            arm: torch.equal(model.forward_arm(image, arm).image, expected) for arm in C.ARMS
        }
    finally:
        base.train(base_mode)
        model.train(model_mode)
    if not all(result.values()):
        failed = [arm for arm, passed in result.items() if not passed]
        raise RuntimeError(f"coarse-tissue initialization parity failed: {failed}")
    return result


__all__ = [
    "StateDictConversionError",
    "TissueFeedbackOutput",
    "CoarseTissueFeedbackWinnerUNet",
    "convert_winner_state_dict",
    "build_model",
    "build_model_from_winner_state_dict",
    "build_arm_models_from_winner_state_dict",
    "verify_forward_parity",
]
