#!/usr/bin/env python
"""Evaluate segmentation Dice on the synthesized healthy-void region.

For each held-out case, this script:

1. generates a completed T1 volume with one inpainting checkpoint;
2. applies the frozen 32-class segmentation network used by the
   segmentation-consistency loss to the completed crop;
3. compares the resulting hard labels with the SynthSeg-derived labels; and
4. restricts every reported segmentation metric to ``mask-healthy``.

The primary metric is per-case foreground macro Dice over the 31 non-background
SynthSeg classes present in the reference mask. A three-tissue (CSF/GM/WM)
macro Dice and voxel accuracy are reported as secondary checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import UNet
from torch.utils.data import DataLoader

import models_winner as M
import train_winner_targeted as T
import winner_repro_data as D


ASEG_LABELS = (
    0,
    2,
    3,
    4,
    5,
    7,
    8,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    26,
    28,
    41,
    42,
    43,
    44,
    46,
    47,
    49,
    50,
    51,
    52,
    53,
    54,
    58,
    60,
)
ASEG_TO_INDEX = {label: index for index, label in enumerate(ASEG_LABELS)}
N_CLASSES = len(ASEG_LABELS)

CSF_ASEG = frozenset({4, 5, 14, 15, 43, 44})
GM_ASEG = frozenset(
    {
        3,
        8,
        10,
        11,
        12,
        13,
        17,
        18,
        26,
        28,
        42,
        47,
        49,
        50,
        51,
        52,
        53,
        54,
        58,
        60,
    }
)
WM_ASEG = frozenset({2, 7, 16, 41, 46})
INDEX_TO_TISSUE = np.asarray(
    [
        0
        if label == 0
        else 1
        if label in CSF_ASEG
        else 2
        if label in GM_ASEG
        else 3
        if label in WM_ASEG
        else 255
        for label in ASEG_LABELS
    ],
    dtype=np.uint8,
)
if np.any(INDEX_TO_TISSUE == 255):
    raise RuntimeError("the frozen 32-label schema is not fully mapped to tissue classes")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_segmenter(device: torch.device) -> torch.nn.Module:
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=N_CLASSES,
        channels=(32, 64, 128, 256, 320),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)


def remap_aseg_to_index(labels: np.ndarray) -> np.ndarray:
    rounded = np.rint(labels).astype(np.int64, copy=False)
    if not np.array_equal(rounded, labels):
        raise ValueError("SynthSeg volume contains non-integral labels")
    unknown = sorted(set(np.unique(rounded).tolist()) - set(ASEG_TO_INDEX))
    if unknown:
        raise ValueError(f"SynthSeg volume contains unknown labels: {unknown}")
    output = np.zeros(rounded.shape, dtype=np.int64)
    for label, index in ASEG_TO_INDEX.items():
        output[rounded == label] = index
    return output


def percentile_bounds(volume: np.ndarray) -> tuple[float, float]:
    nonnegative = np.maximum(np.asarray(volume, dtype=np.float32), 0)
    nonzero = nonnegative[nonnegative > 0]
    if nonzero.size:
        lower, upper = np.percentile(nonzero, [0.5, 99.5])
    else:
        lower, upper = 0.0, 1.0
    upper = max(float(upper), float(lower) + 1e-6)
    return float(lower), upper


def percentile_normalize(
    volume: np.ndarray, lower: float, upper: float
) -> np.ndarray:
    nonnegative = np.maximum(np.asarray(volume, dtype=np.float32), 0)
    return np.clip((nonnegative - lower) / (upper - lower), 0, 1).astype(
        np.float32
    )


def present_reference_macro_dice(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    foreground_classes: Iterable[int],
) -> tuple[float, dict[str, float]]:
    """Macro Dice over foreground classes present in the masked reference."""

    scores: dict[str, float] = {}
    for class_index in foreground_classes:
        target_class = reference == class_index
        if not np.any(target_class):
            continue
        predicted_class = prediction == class_index
        denominator = int(predicted_class.sum()) + int(target_class.sum())
        score = (
            2.0 * float(np.logical_and(predicted_class, target_class).sum())
            / float(denominator)
            if denominator
            else float("nan")
        )
        scores[str(class_index)] = score
    if not scores:
        return float("nan"), scores
    return float(np.mean(np.asarray(list(scores.values()), dtype=np.float64))), scores


def summarize(rows: list[dict[str, object]], key: str) -> dict[str, float | int]:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise RuntimeError(f"no finite values for {key}")
    return {
        "n": int(finite.size),
        "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "median": float(np.median(finite)),
    }


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device(args.device)

    checkpoint = Path(args.checkpoint)
    segmenter_checkpoint = Path(args.segmenter_checkpoint)
    for required in (checkpoint, segmenter_checkpoint):
        if not required.is_file():
            raise FileNotFoundError(required)

    model_payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = M.build_winner_model(channels=args.base_channels).to(device)
    incompatible = model.load_state_dict(model_payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict inpainting-model load failed: {incompatible}")
    model.eval()

    segmenter_payload = torch.load(
        segmenter_checkpoint, map_location=device, weights_only=False
    )
    segmenter = build_segmenter(device)
    incompatible = segmenter.load_state_dict(segmenter_payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict segmenter load failed: {incompatible}")
    segmenter.eval()

    cases = D.list_cases(args.data)
    folds = D.patient_grouped_folds(cases, folds=5, seed=2026)
    held_out = folds[args.fold]
    if args.limit:
        held_out = held_out[: args.limit]
    if not held_out:
        raise RuntimeError("held-out case list is empty")

    loader = DataLoader(
        T.WinnerDataset(held_out, args.masks, training=False),
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    case_lookup = {D.case_id(case): case for case in held_out}

    rows: list[dict[str, object]] = []
    for index, batch in enumerate(loader):
        case_id = str(batch["case"][0])
        case = case_lookup[case_id]
        crop_slices = D.array_to_slices(batch["bounds"][0].numpy())

        voided_crop = batch["voided"].to(device, non_blocking=True)
        fill_crop = batch["fill"].to(device, non_blocking=True)
        predicted_crop_pm1 = T.forward_fill(model, voided_crop, fill_crop)

        raw_voided = D.load_volume(case, "t1n-voided")
        raw_full_mask = D.load_volume(case, "mask") > 0
        raw_healthy_mask = D.load_volume(case, "mask-healthy") > 0
        healthy_crop = raw_healthy_mask[crop_slices]
        if not np.any(healthy_crop):
            raise RuntimeError(f"{case_id}: healthy inpainting mask is empty")

        scale = float(batch["scale"][0])
        predicted_raw_crop = D.max_denormalize(
            predicted_crop_pm1[0, 0].float().cpu().numpy(), scale
        )
        raw_completed = np.asarray(raw_voided, dtype=np.float32).copy()
        crop_full_mask = raw_full_mask[crop_slices]
        completed_view = raw_completed[crop_slices]
        completed_view[crop_full_mask] = predicted_raw_crop[crop_full_mask]
        raw_completed[crop_slices] = completed_view

        lower, upper = percentile_bounds(raw_voided)
        segmenter_input = percentile_normalize(
            np.ascontiguousarray(raw_completed[crop_slices]), lower, upper
        )
        logits = segmenter(
            torch.from_numpy(segmenter_input)[None, None].to(
                device, non_blocking=True
            )
        )
        predicted_index = (
            logits.argmax(dim=1)[0].to(dtype=torch.int64).cpu().numpy()
        )

        synthseg_path = Path(args.structure) / f"{case_id}-synthseg.nii.gz"
        if not synthseg_path.is_file():
            raise FileNotFoundError(synthseg_path)
        reference_index = remap_aseg_to_index(
            nib.load(str(synthseg_path)).get_fdata(dtype=np.float32)[crop_slices]
        )

        predicted_void = predicted_index[healthy_crop]
        reference_void = reference_index[healthy_crop]
        fine_dice, fine_per_class = present_reference_macro_dice(
            predicted_void,
            reference_void,
            foreground_classes=range(1, N_CLASSES),
        )

        predicted_tissue = INDEX_TO_TISSUE[predicted_void]
        reference_tissue = INDEX_TO_TISSUE[reference_void]
        tissue_dice, tissue_per_class = present_reference_macro_dice(
            predicted_tissue,
            reference_tissue,
            foreground_classes=range(1, 4),
        )

        row = {
            "case": case_id,
            "healthy_voxels": int(healthy_crop.sum()),
            "seg_dice_void_32_macro_fg": fine_dice,
            "seg_dice_void_4_macro_fg": tissue_dice,
            "seg_accuracy_void_32": float(
                np.mean(predicted_void == reference_void)
            ),
            "seg_dice_void_32_per_class_index": fine_per_class,
            "seg_dice_void_4_per_class": tissue_per_class,
        }
        rows.append(row)
        if index % 10 == 0 or index + 1 == len(held_out):
            print(
                f"[{index + 1}/{len(held_out)}] {case_id} "
                f"Dice32={fine_dice:.4f} Dice4={tissue_dice:.4f}",
                flush=True,
            )

    result = {
        "schema": "brats_inpainted_region_seg_dice_v1",
        "label": args.label,
        "definition": {
            "reference": "SynthSeg-derived labels from the original target T1",
            "prediction": "hard argmax of the frozen 32-class segmenter applied to the completed T1 crop",
            "region": "mask-healthy only",
            "aggregation": "mean of per-case macro Dice; foreground classes present in each reference mask",
            "primary": "seg_dice_void_32_macro_fg",
            "secondary": [
                "seg_dice_void_4_macro_fg",
                "seg_accuracy_void_32",
            ],
        },
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_epoch": model_payload.get("epoch"),
        "segmenter_checkpoint": str(segmenter_checkpoint),
        "segmenter_checkpoint_sha256": sha256_file(segmenter_checkpoint),
        "segmenter_epoch": segmenter_payload.get("ep"),
        "fold": args.fold,
        "n_cases": len(rows),
        "summary": {
            key: summarize(rows, key)
            for key in (
                "seg_dice_void_32_macro_fg",
                "seg_dice_void_4_macro_fg",
                "seg_accuracy_void_32",
            )
        },
        "cases": rows,
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--segmenter-checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = Path(args.out)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args)
    with target.open("w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print(json.dumps(result["summary"], indent=2, sort_keys=True), flush=True)
    print(f"[done] wrote {target}", flush=True)


if __name__ == "__main__":
    main()
