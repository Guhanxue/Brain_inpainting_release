#!/usr/bin/env python
"""Render matched examples of segmentation-consistency loss effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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
    raise RuntimeError("incomplete 32-class to tissue mapping")

TISSUE_CMAP = ListedColormap(["#111111", "#56B4E9", "#E69F00", "#F2F2F2"])


def build_segmenter(device: torch.device) -> torch.nn.Module:
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=len(ASEG_LABELS),
        channels=(32, 64, 128, 256, 320),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)


def load_inpainter(
    checkpoint: Path, base_channels: int, device: torch.device
) -> torch.nn.Module:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = M.build_winner_model(channels=base_channels).to(device)
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict checkpoint load failed: {incompatible}")
    model.eval()
    return model


def remap_aseg(labels: np.ndarray) -> np.ndarray:
    rounded = np.rint(labels).astype(np.int64, copy=False)
    if not np.array_equal(rounded, labels):
        raise ValueError("non-integral SynthSeg labels")
    unknown = sorted(set(np.unique(rounded).tolist()) - set(ASEG_TO_INDEX))
    if unknown:
        raise ValueError(f"unknown SynthSeg labels: {unknown}")
    output = np.zeros(rounded.shape, dtype=np.int64)
    for label, index in ASEG_TO_INDEX.items():
        output[rounded == label] = index
    return output


def percentile_bounds(volume: np.ndarray) -> tuple[float, float]:
    nonnegative = np.maximum(np.asarray(volume, dtype=np.float32), 0)
    nonzero = nonnegative[nonnegative > 0]
    lower, upper = (
        np.percentile(nonzero, [0.5, 99.5])
        if nonzero.size
        else (0.0, 1.0)
    )
    return float(lower), max(float(upper), float(lower) + 1e-6)


def percentile_normalize(
    volume: np.ndarray, lower: float, upper: float
) -> np.ndarray:
    return np.clip(
        (np.maximum(volume, 0).astype(np.float32) - lower) / (upper - lower),
        0,
        1,
    )


def metric_lookup(path: Path) -> dict[str, dict[str, object]]:
    with path.open() as handle:
        payload = json.load(handle)
    return {str(row["case"]): row for row in payload["cases"]}


def compose_completed(
    prediction_pm1: torch.Tensor,
    batch: dict[str, object],
    case: object,
) -> tuple[np.ndarray, tuple[slice, slice, slice]]:
    crop_slices = D.array_to_slices(batch["bounds"][0].numpy())
    scale = float(batch["scale"][0])
    prediction_raw = D.max_denormalize(
        prediction_pm1[0, 0].float().cpu().numpy(), scale
    )
    raw_voided = D.load_volume(case, "t1n-voided")
    full_mask = D.load_volume(case, "mask") > 0
    completed = np.asarray(raw_voided, dtype=np.float32).copy()
    view = completed[crop_slices]
    crop_mask = full_mask[crop_slices]
    view[crop_mask] = prediction_raw[crop_mask]
    completed[crop_slices] = view
    return completed, crop_slices


@torch.inference_mode()
def segment_completed(
    segmenter: torch.nn.Module,
    completed: np.ndarray,
    raw_voided: np.ndarray,
    crop_slices: tuple[slice, slice, slice],
    device: torch.device,
) -> np.ndarray:
    lower, upper = percentile_bounds(raw_voided)
    normalized = percentile_normalize(
        np.ascontiguousarray(completed[crop_slices]), lower, upper
    )
    logits = segmenter(
        torch.from_numpy(normalized)[None, None].to(device, non_blocking=True)
    )
    crop_labels = logits.argmax(dim=1)[0].to(dtype=torch.int64).cpu().numpy()
    full_labels = np.zeros(completed.shape, dtype=np.int64)
    full_labels[crop_slices] = crop_labels
    return full_labels


def display_plane(volume: np.ndarray, x0: int, x1: int, y0: int, y1: int, z: int):
    return np.rot90(volume[x0:x1, y0:y1, z])


def draw_mask_outline(
    axis: plt.Axes,
    mask: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z: int,
) -> None:
    plane = display_plane(mask.astype(np.float32), x0, x1, y0, y1, z)
    axis.contour(plane, levels=[0.5], colors=["#F0E442"], linewidths=1.15)


def choose_view(
    healthy: np.ndarray, full_mask: np.ndarray, margin: int
) -> tuple[int, int, int, int, int]:
    z = int(np.argmax(healthy.sum(axis=(0, 1))))
    coordinates = np.argwhere(full_mask[:, :, z])
    if not coordinates.size:
        coordinates = np.argwhere(healthy[:, :, z])
    if not coordinates.size:
        raise ValueError("selected slice has no fill mask")
    x0 = max(0, int(coordinates[:, 0].min()) - margin)
    x1 = min(full_mask.shape[0], int(coordinates[:, 0].max()) + margin + 1)
    y0 = max(0, int(coordinates[:, 1].min()) - margin)
    y1 = min(full_mask.shape[1], int(coordinates[:, 1].max()) + margin + 1)
    minimum = 104
    if x1 - x0 < minimum:
        extra = minimum - (x1 - x0)
        x0 = max(0, x0 - extra // 2)
        x1 = min(full_mask.shape[0], x0 + minimum)
        x0 = max(0, x1 - minimum)
    if y1 - y0 < minimum:
        extra = minimum - (y1 - y0)
        y0 = max(0, y0 - extra // 2)
        y1 = min(full_mask.shape[1], y0 + minimum)
        y0 = max(0, y1 - minimum)
    return x0, x1, y0, y1, z


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--control-checkpoint", type=Path, required=True)
    parser.add_argument("--seg-checkpoint", type=Path, required=True)
    parser.add_argument("--segmenter-checkpoint", type=Path, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--control-image-metrics", type=Path, required=True)
    parser.add_argument("--seg-image-metrics", type=Path, required=True)
    parser.add_argument("--control-dice", type=Path, required=True)
    parser.add_argument("--seg-dice", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--margin", type=int, default=18)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.out.exists() or args.manifest.exists():
        raise FileExistsError("refusing to overwrite qualitative output")

    device = torch.device(args.device)
    control_model = load_inpainter(
        args.control_checkpoint, args.base_channels, device
    )
    seg_model = load_inpainter(args.seg_checkpoint, args.base_channels, device)
    segmenter_payload = torch.load(
        args.segmenter_checkpoint, map_location=device, weights_only=False
    )
    segmenter = build_segmenter(device)
    incompatible = segmenter.load_state_dict(
        segmenter_payload["model"], strict=True
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict segmenter load failed: {incompatible}")
    segmenter.eval()

    all_cases = D.list_cases(args.data)
    folds = D.patient_grouped_folds(all_cases, folds=5, seed=2026)
    fold_lookup = {D.case_id(case): case for case in folds[args.fold]}
    missing = [case_id for case_id in args.cases if case_id not in fold_lookup]
    if missing:
        raise ValueError(f"selected cases are not in fold {args.fold}: {missing}")
    selected_cases = [fold_lookup[case_id] for case_id in args.cases]
    loader = DataLoader(
        T.WinnerDataset(selected_cases, args.masks, training=False),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    control_image = metric_lookup(args.control_image_metrics)
    seg_image = metric_lookup(args.seg_image_metrics)
    control_dice = metric_lookup(args.control_dice)
    seg_dice = metric_lookup(args.seg_dice)

    figure, axes = plt.subplots(
        2 * len(args.cases),
        4,
        figsize=(9.2, 4.5 * len(args.cases)),
        constrained_layout=True,
        squeeze=False,
    )
    intensity_titles = (
        "Voided input",
        "Control",
        "+ Seg. consistency",
        "Reference",
    )
    analysis_titles = (
        "Seg. $-$ control",
        "Control tissue",
        "+ Seg. tissue",
        "Reference tissue",
    )
    records = []

    for row_index, (case_id, case, batch) in enumerate(
        zip(args.cases, selected_cases, loader)
    ):
        voided_crop = batch["voided"].to(device)
        fill_crop = batch["fill"].to(device)
        control_pm1 = T.forward_fill(control_model, voided_crop, fill_crop)
        seg_pm1 = T.forward_fill(seg_model, voided_crop, fill_crop)
        control_completed, crop_slices = compose_completed(
            control_pm1, batch, case
        )
        seg_completed, seg_slices = compose_completed(seg_pm1, batch, case)
        if crop_slices != seg_slices:
            raise RuntimeError("matched model crops differ")

        raw_voided = D.load_volume(case, "t1n-voided")
        raw_reference = D.load_volume(case, "t1n")
        healthy = D.load_volume(case, "mask-healthy") > 0
        full_mask = D.load_volume(case, "mask") > 0
        control_labels = segment_completed(
            segmenter, control_completed, raw_voided, crop_slices, device
        )
        seg_labels = segment_completed(
            segmenter, seg_completed, raw_voided, crop_slices, device
        )
        synthseg_path = args.structure / f"{case_id}-synthseg.nii.gz"
        reference_labels = remap_aseg(
            nib.load(str(synthseg_path)).get_fdata(dtype=np.float32)
        )

        x0, x1, y0, y1, z = choose_view(healthy, full_mask, args.margin)
        lower, upper = percentile_bounds(raw_voided)
        intensity_volumes = (
            raw_voided,
            control_completed,
            seg_completed,
            raw_reference,
        )
        tissue_volumes = (
            INDEX_TO_TISSUE[control_labels],
            INDEX_TO_TISSUE[seg_labels],
            INDEX_TO_TISSUE[reference_labels],
        )

        intensity_row = 2 * row_index
        analysis_row = intensity_row + 1
        for column, volume in enumerate(intensity_volumes):
            axis = axes[intensity_row, column]
            axis.imshow(
                display_plane(volume, x0, x1, y0, y1, z),
                cmap="gray",
                vmin=lower,
                vmax=upper,
                interpolation="nearest",
            )
            draw_mask_outline(axis, healthy, x0, x1, y0, y1, z)

        difference = np.full(seg_completed.shape, np.nan, dtype=np.float32)
        difference[healthy] = (
            (seg_completed[healthy] - control_completed[healthy])
            / max(upper - lower, 1e-6)
        )
        difference_artist = axes[analysis_row, 0].imshow(
            display_plane(difference, x0, x1, y0, y1, z),
            cmap="RdBu_r",
            vmin=-0.10,
            vmax=0.10,
            interpolation="nearest",
        )
        draw_mask_outline(axes[analysis_row, 0], healthy, x0, x1, y0, y1, z)

        for local_column, volume in enumerate(tissue_volumes):
            column = local_column + 1
            axis = axes[analysis_row, column]
            axis.imshow(
                display_plane(volume, x0, x1, y0, y1, z),
                cmap=TISSUE_CMAP,
                vmin=0,
                vmax=3,
                interpolation="nearest",
            )
            draw_mask_outline(axis, healthy, x0, x1, y0, y1, z)

        delta_dice = float(
            seg_dice[case_id]["seg_dice_void_32_macro_fg"]
            - control_dice[case_id]["seg_dice_void_32_macro_fg"]
        )
        delta_ssim = float(
            seg_image[case_id]["ssim"] - control_image[case_id]["ssim"]
        )
        axes[intensity_row, 0].set_ylabel(
            f"({chr(97 + row_index)}) {case_id}\n"
            f"{int(healthy.sum()) / 1000:.0f}k voxels\n"
            f"SegDice {100 * control_dice[case_id]['seg_dice_void_32_macro_fg']:.1f}%"
            f"$\\rightarrow${100 * seg_dice[case_id]['seg_dice_void_32_macro_fg']:.1f}%\n"
            f"SSIM {control_image[case_id]['ssim']:.3f}"
            f"$\\rightarrow${seg_image[case_id]['ssim']:.3f}",
            fontsize=8.5,
        )
        records.append(
            {
                "case": case_id,
                "healthy_voxels": int(healthy.sum()),
                "slice_axis": "axial",
                "slice_index": z,
                "crop_xy": [x0, x1, y0, y1],
                "control_dice32": float(
                    control_dice[case_id]["seg_dice_void_32_macro_fg"]
                ),
                "seg_dice32": float(
                    seg_dice[case_id]["seg_dice_void_32_macro_fg"]
                ),
                "delta_dice32": delta_dice,
                "control_ssim": float(control_image[case_id]["ssim"]),
                "seg_ssim": float(seg_image[case_id]["ssim"]),
                "delta_ssim": delta_ssim,
            }
        )

        for column, axis in enumerate(axes[intensity_row]):
            if row_index == 0:
                axis.set_title(intensity_titles[column], fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        for column, axis in enumerate(axes[analysis_row]):
            if row_index == 0:
                axis.set_title(analysis_titles[column], fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)

    legend_handles = [
        Patch(facecolor="#56B4E9", edgecolor="none", label="CSF"),
        Patch(facecolor="#E69F00", edgecolor="none", label="Gray matter"),
        Patch(facecolor="#F2F2F2", edgecolor="#777777", label="White matter"),
        Patch(
            facecolor="none",
            edgecolor="#F0E442",
            linewidth=1.5,
            label="Healthy inpainting region",
        ),
    ]
    figure.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    figure.colorbar(
        difference_artist,
        ax=[axes[index, 0] for index in range(1, 2 * len(args.cases), 2)],
        orientation="horizontal",
        label="Normalized intensity change",
        shrink=0.75,
        aspect=28,
        pad=0.04,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(
        args.out.with_suffix(".pdf"),
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w") as handle:
        json.dump(
            {
                "schema": "brats_seg_loss_qualitative_examples_v2",
                "selection": (
                    "final lambda=0.01 epoch-124 examples selected before "
                    "rendering to show large SegDice gains with either stable "
                    "or lower SSIM"
                ),
                "control_checkpoint": str(args.control_checkpoint),
                "seg_checkpoint": str(args.seg_checkpoint),
                "records": records,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    print(f"[done] wrote {args.out}", flush=True)
    print(json.dumps(records, indent=2), flush=True)


if __name__ == "__main__":
    main()
