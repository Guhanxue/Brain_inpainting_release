#!/usr/bin/env python
"""Measure decoder-phase structure in the exact Figure 4 predictions.

This diagnostic intentionally reuses the direct crop inference path used by
``render_seg_loss_examples.py``.  It does not call MONAI sliding-window
inference.  Phase profiles are measured after subtracting a Gaussian-smoothed
volume and are restricted to an eroded healthy-void mask.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion, gaussian_filter
from torch.utils.data import DataLoader

import render_seg_loss_examples as R
import train_winner_targeted as T
import winner_repro_data as D


def phase_summary(
    volume: np.ndarray,
    mask: np.ndarray,
    sigma: float,
) -> dict[str, object]:
    residual = volume - gaussian_filter(volume, sigma=sigma, mode="reflect")
    selected = binary_erosion(mask, iterations=3)
    if not selected.any():
        selected = mask
    residual_std = float(np.std(residual[selected]))
    indices = np.indices(volume.shape, sparse=True)
    result: dict[str, object] = {
        "selected_voxels": int(selected.sum()),
        "highpass_std": residual_std,
        "axes": {},
    }
    for axis in range(3):
        axis_result: dict[str, object] = {}
        coordinate = np.broadcast_to(indices[axis], volume.shape)
        for period in (2, 4, 8):
            means = []
            counts = []
            for phase in range(period):
                phase_mask = selected & ((coordinate % period) == phase)
                counts.append(int(phase_mask.sum()))
                means.append(float(np.mean(residual[phase_mask])))
            amplitude = float(max(means) - min(means))
            axis_result[str(period)] = {
                "phase_means": means,
                "phase_counts": counts,
                "peak_to_peak": amplitude,
                "peak_to_peak_over_highpass_std": (
                    amplitude / residual_std if residual_std > 0 else 0.0
                ),
            }
        result["axes"][str(axis)] = axis_result
    return result


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--control-checkpoint", type=Path, required=True)
    parser.add_argument("--seg-checkpoint", type=Path, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")

    device = torch.device(args.device)
    control_model = R.load_inpainter(
        args.control_checkpoint, args.base_channels, device
    )
    seg_model = R.load_inpainter(args.seg_checkpoint, args.base_channels, device)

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

    records = []
    for case_id, batch in zip(args.cases, loader, strict=True):
        voided = batch["voided"].to(device)
        fill = batch["fill"].to(device)
        target = batch["gt"][0, 0].numpy()
        healthy = batch["healthy"][0, 0].numpy() > 0
        control = T.forward_fill(control_model, voided, fill)[0, 0].cpu().numpy()
        seg = T.forward_fill(seg_model, voided, fill)[0, 0].cpu().numpy()
        crop_bounds = batch["bounds"][0].numpy().astype(int).tolist()
        crop_coverage = float(
            healthy.sum()
            / max(1, (D.load_volume(fold_lookup[case_id], "mask-healthy") > 0).sum())
        )
        records.append(
            {
                "case": case_id,
                "crop_bounds": crop_bounds,
                "healthy_crop_coverage": crop_coverage,
                "control": phase_summary(control, healthy, args.sigma),
                "seg": phase_summary(seg, healthy, args.sigma),
                "seg_minus_control": phase_summary(seg - control, healthy, args.sigma),
                "reference": phase_summary(target, healthy, args.sigma),
            }
        )

    payload = {
        "schema": "brats_fig4_decoder_phase_audit_v1",
        "inference": "single direct 208x208x144 crop forward pass; no sliding window",
        "architecture": "three stride-2 ConvTranspose3d decoder stages",
        "highpass_sigma_voxels": args.sigma,
        "control_checkpoint": str(args.control_checkpoint),
        "seg_checkpoint": str(args.seg_checkpoint),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
