"""Per-case official metrics for one or more checkpoints, on the fold-1 held-out set.

Purpose: answer "is the seg model better on LARGE voids?" properly. Means cannot
answer it. The arms share initialization, case order and seed, so the sensitive
comparison is PAIRED per case, stratified by healthy-void size.

The scoring path is copied from train_winner_targeted.evaluate()'s official
branch so the numbers are directly comparable to what training reports:
full-volume composite into the real voided volume, then generate_metrics with
the voided volume as normalization reference and mask-healthy as the mask.

Writes one JSON per checkpoint with a row per case.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from inpainting.challenge_metrics_2023 import generate_metrics

import winner_repro_data as D
import models_winner as M
import train_winner_targeted as T


@torch.no_grad()
def evaluate_checkpoint(checkpoint, cases, device, base_channels):
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = M.build_winner_model(channels=base_channels).to(device)
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict load failed: {incompatible}")
    model.eval()

    loader = DataLoader(
        T.WinnerDataset(cases, MASKS, training=False),
        batch_size=1, shuffle=False, num_workers=6, pin_memory=True,
    )
    lookup = {D.case_id(c): c for c in cases}

    rows = []
    for index, batch in enumerate(loader):
        voided = batch["voided"].to(device)
        fill_crop = batch["fill"].to(device)
        prediction_tensor = T.forward_fill(model, voided, fill_crop)

        prediction = prediction_tensor[0, 0].float().cpu().numpy()
        scale = float(batch["scale"][0])
        slices = D.array_to_slices(batch["bounds"][0].numpy())
        cid = batch["case"][0]
        case = lookup[cid]

        raw_voided = D.load_volume(case, "t1n-voided")
        raw_target = D.load_volume(case, "t1n")
        full_mask = D.load_volume(case, "mask") > 0
        healthy = D.load_volume(case, "mask-healthy") > 0

        output = raw_voided.copy()
        output_crop = D.max_denormalize(prediction, scale)
        crop_mask = full_mask[slices]
        view = output[slices]
        view[crop_mask] = output_crop[crop_mask]
        output[slices] = view

        with contextlib.redirect_stdout(io.StringIO()):
            metrics = generate_metrics(
                prediction=torch.from_numpy(output[None]).float(),
                target=torch.from_numpy(raw_target[None]).float(),
                normalization_tensor=torch.from_numpy(raw_voided[None]).float(),
                mask=torch.from_numpy(healthy[None]),
            )
        rows.append({
            "case": str(cid),
            "healthy_voxels": int(healthy.sum()),
            "fill_voxels": int(full_mask.sum()),
            "ssim": float(metrics["ssim"]),
            "mse": float(metrics["mse"]),
            "psnr_01": float(metrics["psnr_01"]),
        })
        if index % 25 == 0:
            print(f"  [{index}/{len(cases)}] {cid} ssim={rows[-1]['ssim']:.4f} "
                  f"void={rows[-1]['healthy_voxels']}", flush=True)
    return rows, payload.get("epoch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="label=path pairs")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = D.list_cases(DATA)
    folds = D.patient_grouped_folds(cases, folds=5, seed=2026)
    val_cases = folds[args.fold]
    if args.limit:
        val_cases = val_cases[:args.limit]
    if not val_cases:
        raise RuntimeError(
            f"no validation cases found under {DATA}; refusing to report an empty result"
        )
    print(f"[setup] device={device} val_cases={len(val_cases)}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for pair in args.checkpoints:
        label, _, path = pair.partition("=")
        if not path:
            raise ValueError(f"expected label=path, got {pair}")
        print(f"=== {label} :: {path} ===", flush=True)
        rows, epoch = evaluate_checkpoint(path, val_cases, device, args.base_channels)
        payload = {
            "label": label,
            "checkpoint": path,
            "epoch": epoch,
            "fold": args.fold,
            "n_cases": len(rows),
            "mean_ssim": float(np.mean([r["ssim"] for r in rows])),
            "mean_mse": float(np.mean([r["mse"] for r in rows])),
            "mean_psnr_01": float(np.mean([r["psnr_01"] for r in rows])),
            "cases": rows,
        }
        target = out_dir / f"percase_{label}.json"
        with open(target, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        print(f"[done] {label} mean_ssim={payload['mean_ssim']:.5f} -> {target}", flush=True)


DATA = "/path/to/brats_eval/data_recovery/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Training"
MASKS = "/path/to/brats_inpaint/winner_masks_v3"

if __name__ == "__main__":
    main()
