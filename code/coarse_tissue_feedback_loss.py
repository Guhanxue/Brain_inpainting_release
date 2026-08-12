"""Healthy-void-only coarse-tissue CE and macro-Dice loss."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import NamedTuple

import torch
import torch.nn.functional as F

import coarse_tissue_feedback_contract as C


class TissueLossResult(NamedTuple):
    loss: torch.Tensor
    cross_entropy: torch.Tensor
    macro_dice_loss: torch.Tensor
    macro_dice: torch.Tensor
    mean_size_weight: torch.Tensor
    present_class_count: int


def _without_channel(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 5:
        if tensor.shape[1] != 1:
            raise ValueError(f"{name} must have one channel when rank 5")
        return tensor[:, 0]
    if tensor.ndim != 4:
        raise ValueError(f"{name} must have shape BDHW or B1DHW")
    return tensor


def _quartiles_for_batch(
    quartile_indices: int | Sequence[int] | torch.Tensor,
    batch: int,
) -> tuple[int, ...]:
    def strict_index(value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("quartile indices must use integer values")
        return int(value)

    if isinstance(quartile_indices, Integral) and not isinstance(quartile_indices, bool):
        values = (strict_index(quartile_indices),) * batch
    elif isinstance(quartile_indices, torch.Tensor):
        if quartile_indices.ndim != 1 or quartile_indices.numel() != batch:
            raise ValueError("quartile_indices tensor must have shape [batch]")
        if (
            quartile_indices.dtype == torch.bool
            or quartile_indices.is_floating_point()
            or quartile_indices.is_complex()
        ):
            raise ValueError("quartile_indices tensor must use an integer dtype")
        values = tuple(
            strict_index(value) for value in quartile_indices.detach().cpu().tolist()
        )
    else:
        if isinstance(quartile_indices, bool):
            raise ValueError("quartile indices must use integer values")
        try:
            raw_values = tuple(quartile_indices)
        except TypeError as error:
            raise ValueError("quartile_indices must be an integer or integer sequence") from error
        values = tuple(strict_index(value) for value in raw_values)
        if len(values) != batch:
            raise ValueError("quartile_indices must contain one entry per batch sample")
    if any(value < 0 or value >= len(C.QUARTILE_SIZE_WEIGHTS) for value in values):
        raise ValueError("quartile indices must be integers in [0, 3]")
    return values


def healthy_void_tissue_loss(
    tissue_logits: torch.Tensor,
    tissue_target: torch.Tensor,
    healthy_mask: torch.Tensor,
    quartile_indices: int | Sequence[int] | torch.Tensor,
) -> TissueLossResult:
    """Compute CE + macro-Dice using only healthy target voxels.

    Labels outside ``healthy_mask`` are never selected, validated, or otherwise
    consumed. Each sample is reduced independently, multiplied by its declared
    healthy-volume quartile weight, and then averaged across the batch.
    """

    if not isinstance(tissue_logits, torch.Tensor) or tissue_logits.ndim != 5:
        raise ValueError("tissue_logits must be a rank-5 NCDHW tensor")
    if tissue_logits.shape[1] != C.TISSUE_CLASSES:
        raise ValueError(f"tissue_logits must have {C.TISSUE_CLASSES} channels")
    if not tissue_logits.is_floating_point():
        raise TypeError("tissue_logits must be floating point")
    target = _without_channel(tissue_target, "tissue_target")
    healthy = _without_channel(healthy_mask, "healthy_mask")
    if target.shape != healthy.shape or target.shape != (
        tissue_logits.shape[0],
        *tissue_logits.shape[2:],
    ):
        raise ValueError("logits, tissue target, and healthy mask shapes differ")
    if target.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("tissue_target must use an integer dtype")
    if healthy.is_floating_point() and not torch.all(torch.isfinite(healthy)):
        raise ValueError("healthy_mask contains non-finite values")
    healthy_bool = healthy > 0
    quartiles = _quartiles_for_batch(quartile_indices, tissue_logits.shape[0])

    weighted_losses = []
    cross_entropies = []
    dice_losses = []
    dices = []
    size_weights = []
    present_class_count = 0
    for batch_index, quartile in enumerate(quartiles):
        selected = healthy_bool[batch_index]
        if not torch.any(selected):
            raise ValueError(f"healthy_mask is empty for batch sample {batch_index}")
        logits_b = tissue_logits[batch_index].movedim(0, -1)[selected].float()
        target_b = target[batch_index][selected].long()
        if torch.any((target_b < 0) | (target_b >= C.TISSUE_CLASSES)):
            raise ValueError("selected healthy-void tissue labels must be in [0, 3]")

        ce = F.cross_entropy(logits_b, target_b, reduction="mean")
        probability = F.softmax(logits_b, dim=1)
        one_hot = F.one_hot(target_b, num_classes=C.TISSUE_CLASSES).float()
        target_count = one_hot.sum(dim=0)
        intersection = (probability * one_hot).sum(dim=0)
        denominator = probability.sum(dim=0) + target_count
        per_class_dice = (2.0 * intersection + C.LOSS_SMOOTH) / (
            denominator + C.LOSS_SMOOTH
        )
        # Keep all four classes in the macro, including absent targets. Their
        # fixed smoothing contribution penalizes probability mass assigned to
        # an absent class instead of changing the objective by sample content.
        macro_dice = per_class_dice.mean()
        dice_loss = 1.0 - macro_dice
        size_weight = tissue_logits.new_tensor(C.QUARTILE_SIZE_WEIGHTS[quartile]).float()
        structural = size_weight * (ce + C.MACRO_DICE_LOSS_WEIGHT * dice_loss)

        weighted_losses.append(structural)
        cross_entropies.append(ce)
        dice_losses.append(dice_loss)
        dices.append(macro_dice)
        size_weights.append(size_weight)
        present_class_count += int(torch.count_nonzero(target_count).item())

    return TissueLossResult(
        loss=torch.stack(weighted_losses).mean(),
        cross_entropy=torch.stack(cross_entropies).mean(),
        macro_dice_loss=torch.stack(dice_losses).mean(),
        macro_dice=torch.stack(dices).mean(),
        mean_size_weight=torch.stack(size_weights).mean(),
        present_class_count=present_class_count,
    )


__all__ = ["TissueLossResult", "healthy_void_tissue_loss"]
