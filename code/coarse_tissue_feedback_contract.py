"""Frozen constants for the coarse-tissue feedback model foundation."""

from __future__ import annotations

from dataclasses import dataclass


SCHEMA = "brats_coarse_tissue_feedback_foundation_v1"
STATUS = "model_foundation_only_not_authorized_to_train_evaluate_or_submit"

IMAGE_ONLY_ARM = "image_only"
AUX_ONLY_ARM = "aux_only"
AUX_FEEDBACK_ARM = "aux_feedback"
ARMS = (IMAGE_ONLY_ARM, AUX_ONLY_ARM, AUX_FEEDBACK_ARM)

WINNER_PARAMETER_COUNT = 4_426_289
FINAL_FEATURE_CHANNELS = 16
TISSUE_CLASSES = 4
TISSUE_HEAD_PARAMETER_COUNT = FINAL_FEATURE_CHANNELS * TISSUE_CLASSES + TISSUE_CLASSES
FEEDBACK_PARAMETER_COUNT = TISSUE_CLASSES
MODEL_PARAMETER_COUNT = (
    WINNER_PARAMETER_COUNT + TISSUE_HEAD_PARAMETER_COUNT + FEEDBACK_PARAMETER_COUNT
)

TISSUE_HEAD_INITIALIZATION_SEED = 20_260_714
TISSUE_LOSS_WEIGHT = 0.03
MACRO_DICE_LOSS_WEIGHT = 0.5
QUARTILE_SIZE_WEIGHTS = (0.50, 0.75, 1.00, 1.75)
QUARTILE_LABELS = ("Q1", "Q2", "Q3", "Q4")
LOSS_SMOOTH = 1e-6


@dataclass(frozen=True)
class ArmSpec:
    name: str
    tissue_loss_weight: float
    feedback_coefficient: int


ARM_SPECS = {
    IMAGE_ONLY_ARM: ArmSpec(
        name=IMAGE_ONLY_ARM,
        tissue_loss_weight=0.0,
        feedback_coefficient=0,
    ),
    AUX_ONLY_ARM: ArmSpec(
        name=AUX_ONLY_ARM,
        tissue_loss_weight=TISSUE_LOSS_WEIGHT,
        feedback_coefficient=0,
    ),
    AUX_FEEDBACK_ARM: ArmSpec(
        name=AUX_FEEDBACK_ARM,
        tissue_loss_weight=TISSUE_LOSS_WEIGHT,
        feedback_coefficient=1,
    ),
}


def arm_spec(arm: str) -> ArmSpec:
    """Return the immutable specification for one declared arm."""

    try:
        return ARM_SPECS[arm]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unknown coarse-tissue arm: {arm!r}") from error


__all__ = [
    "SCHEMA",
    "STATUS",
    "IMAGE_ONLY_ARM",
    "AUX_ONLY_ARM",
    "AUX_FEEDBACK_ARM",
    "ARMS",
    "WINNER_PARAMETER_COUNT",
    "FINAL_FEATURE_CHANNELS",
    "TISSUE_CLASSES",
    "TISSUE_HEAD_PARAMETER_COUNT",
    "FEEDBACK_PARAMETER_COUNT",
    "MODEL_PARAMETER_COUNT",
    "TISSUE_HEAD_INITIALIZATION_SEED",
    "TISSUE_LOSS_WEIGHT",
    "MACRO_DICE_LOSS_WEIGHT",
    "QUARTILE_SIZE_WEIGHTS",
    "QUARTILE_LABELS",
    "LOSS_SMOOTH",
    "ArmSpec",
    "ARM_SPECS",
    "arm_spec",
]
