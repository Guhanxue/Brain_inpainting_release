#!/usr/bin/env python3
"""Train one feature-level anatomy arm from a shared inpainting checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from inpainting.challenge_metrics_2023 import generate_metrics
from monai.losses import SSIMLoss
from torch.utils.data import DataLoader

import coarse_synthseg_tissue as S
import coarse_tissue_feedback_contract as C
import coarse_tissue_feedback_loss as L
import models_coarse_tissue_feedback as M
import train_winner_targeted as T
import winner_repro_data as D


def _structure_path(root: str | Path, case_id: str) -> Path:
    candidates = (
        Path(root) / f"{case_id}-synthseg.nii.gz",
        Path(root) / f"{case_id}.nii.gz",
        Path(root) / case_id / f"{case_id}-synthseg.nii.gz",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"no SynthSeg label map found for {case_id}; checked "
        + ", ".join(str(path) for path in candidates)
    )


def _training_quartile_boundaries(cases: list[str], mask_root: str) -> tuple[float, ...]:
    volumes = []
    for case in cases:
        masks = D.load_mask_archive_all(D.mask_archive_path(mask_root, case))
        volumes.extend(masks.reshape(len(masks), -1).sum(axis=1).astype(float).tolist())
    if not volumes:
        raise ValueError("cannot define healthy-void quartiles from an empty training set")
    return tuple(float(value) for value in np.quantile(volumes, (0.25, 0.50, 0.75)))


class CoarseTissueDataset(T.WinnerDataset):
    """Direct-model samples augmented with four-class SynthSeg tissue targets."""

    def __init__(
        self,
        cases: list[str],
        mask_root: str,
        structure_root: str,
        training: bool,
        quartile_boundaries: tuple[float, ...],
    ) -> None:
        super().__init__(cases, mask_root, training)
        self.structure_root = structure_root
        self.quartile_boundaries = quartile_boundaries

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = super().__getitem__(index)
        case_id = str(sample["case"])
        labels = nib.load(_structure_path(self.structure_root, case_id)).get_fdata()
        if labels.shape != D.VOLUME_SHAPE:
            raise ValueError(
                f"{case_id}: expected SynthSeg shape {D.VOLUME_SHAPE}, got {labels.shape}"
            )
        tissue = S.synthseg_to_coarse_tissue(labels)
        slices = D.array_to_slices(sample["bounds"].numpy())
        sample["tissue"] = torch.from_numpy(
            np.ascontiguousarray(tissue[slices].astype(np.int64, copy=False))
        ).long()
        healthy_voxels = int(sample["healthy"].sum().item())
        sample["quartile_index"] = int(
            np.searchsorted(self.quartile_boundaries, healthy_voxels, side="right")
        )
        return sample


def load_model(
    checkpoint: str | Path,
) -> tuple[M.CoarseTissueFeedbackWinnerUNet, dict[str, object]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model") if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        raise ValueError("initial checkpoint must contain a model state dictionary")
    return M.build_model_from_winner_state_dict(state), payload


def _trainable_parameters(
    model: M.CoarseTissueFeedbackWinnerUNet, arm: str
) -> list[torch.nn.Parameter]:
    parameters = list(model.base.parameters())
    if arm in (C.AUX_ONLY_ARM, C.AUX_FEEDBACK_ARM):
        parameters.extend(model.tissue_head.parameters())
    if arm == C.AUX_FEEDBACK_ARM:
        parameters.extend(model.tissue_feedback.parameters())
    return parameters


def _image_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    healthy: torch.Tensor,
    ssim_loss: SSIMLoss,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = healthy > 0
    if not torch.any(selected):
        raise ValueError("healthy-void mask is empty")
    mae = torch.abs(prediction[selected] - target[selected]).mean()
    ssim = ssim_loss((prediction + 1.0) * 0.5, (target + 1.0) * 0.5)
    return mae + ssim, mae, ssim


@torch.no_grad()
def evaluate(
    model: M.CoarseTissueFeedbackWinnerUNet,
    arm: str,
    loader: DataLoader,
    case_lookup: dict[str, str],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    tissue_dice: list[float] = []
    for batch in loader:
        voided = batch["voided"].to(device, non_blocking=True)
        fill = batch["fill"].to(device, non_blocking=True)
        healthy_crop = batch["healthy"].to(device, non_blocking=True) > 0
        output = model.forward_arm(torch.cat((voided, fill), dim=1), arm)
        prediction_crop = output.image * fill + voided * (1.0 - fill)

        if arm in (C.AUX_ONLY_ARM, C.AUX_FEEDBACK_ARM):
            predicted_tissue = output.tissue_logits.argmax(dim=1)
            target_tissue = batch["tissue"].to(device, non_blocking=True)
            selected = healthy_crop[:, 0]
            class_scores = []
            for tissue_class in range(C.TISSUE_CLASSES):
                reference = (target_tissue == tissue_class) & selected
                if not torch.any(reference):
                    continue
                candidate = (predicted_tissue == tissue_class) & selected
                intersection = torch.count_nonzero(reference & candidate).float()
                denominator = torch.count_nonzero(reference).float() + torch.count_nonzero(
                    candidate
                ).float()
                class_scores.append(
                    float((2.0 * intersection / denominator.clamp_min(1.0)).cpu())
                )
            if class_scores:
                tissue_dice.append(float(np.mean(class_scores)))

        case_id = str(batch["case"][0])
        case = case_lookup[case_id]
        raw_voided = D.load_volume(case, "t1n-voided")
        raw_target = D.load_volume(case, "t1n")
        full_mask = D.load_volume(case, "mask") > 0
        healthy = D.load_volume(case, "mask-healthy") > 0
        slices = D.array_to_slices(batch["bounds"][0].numpy())
        completed = raw_voided.copy()
        candidate = D.max_denormalize(
            prediction_crop[0, 0].float().cpu().numpy(), float(batch["scale"][0])
        )
        completed_view = completed[slices]
        mask_view = full_mask[slices]
        completed_view[mask_view] = candidate[mask_view]
        completed[slices] = completed_view
        metric_args = {
            "prediction": torch.from_numpy(completed[None]).float(),
            "target": torch.from_numpy(raw_target[None]).float(),
            "normalization_tensor": torch.from_numpy(raw_voided[None]).float(),
            "mask": torch.from_numpy(healthy[None]),
        }
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = generate_metrics(**metric_args)
        rows.append(
            {
                "ssim": float(metrics["ssim"]),
                "mse": float(metrics["mse"]),
                "psnr_01": float(metrics["psnr_01"]),
                "healthy_voxels": float(healthy.sum()),
            }
        )

    if not rows:
        raise RuntimeError("validation loader produced no cases")
    q4_indices = np.array_split(
        np.argsort([row["healthy_voxels"] for row in rows]), 4
    )[-1]
    result = {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in ("ssim", "mse", "psnr_01")
    }
    result["q4_ssim"] = float(np.mean([rows[int(index)]["ssim"] for index in q4_indices]))
    if tissue_dice:
        result["tissue_macro_dice"] = float(np.mean(tissue_dice))
    model.train()
    return result


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    arm: str,
    metrics: dict[str, float],
    args: argparse.Namespace,
    direct_contract: object,
    initialization_epoch: object,
) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "arm": arm,
            "metrics": metrics,
            "train_config": vars(args),
            "contract": direct_contract,
            "initialization_epoch": initialization_epoch,
        },
        temporary,
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=C.ARMS, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--amp", choices=("off", "bf16"), default="bf16")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.fold < args.folds:
        parser.error("--fold must be in [0, folds)")
    if args.epochs < 1 or args.batch < 1 or args.workers < 0:
        parser.error("epochs and batch must be positive; workers must be non-negative")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cases = D.list_cases(args.data)
    folds = D.patient_grouped_folds(cases, folds=args.folds, seed=args.split_seed)
    val_cases = folds[args.fold]
    train_cases = [
        case for index, fold_cases in enumerate(folds) if index != args.fold for case in fold_cases
    ]
    if args.smoke:
        train_cases, val_cases = train_cases[:4], val_cases[:2]
        args.epochs = 1
        args.workers = 0
    if not train_cases or not val_cases:
        raise RuntimeError("the selected split must contain training and validation cases")
    if {D.patient_id(case) for case in train_cases} & {
        D.patient_id(case) for case in val_cases
    }:
        raise RuntimeError("patient leakage between training and validation")

    quartile_boundaries = _training_quartile_boundaries(train_cases, args.masks)
    train_dataset = CoarseTissueDataset(
        train_cases, args.masks, args.structure, True, quartile_boundaries
    )
    val_dataset = CoarseTissueDataset(
        val_cases, args.masks, args.structure, False, quartile_boundaries
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, **loader_options)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, initial_payload = load_model(args.init_checkpoint)
    model = model.to(device)
    parameters = _trainable_parameters(model, args.arm)
    trainable_ids = {id(parameter) for parameter in parameters}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in trainable_ids)
    optimizer = torch.optim.Adam(parameters, lr=args.lr, betas=(0.9, 0.999))
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0).to(device)
    use_amp = args.amp == "bf16" and device.type == "cuda"
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    config = {
        "arm": args.arm,
        "train_cases": len(train_cases),
        "validation_cases": len(val_cases),
        "quartile_boundaries": quartile_boundaries,
        "args": vars(args),
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )

    best_ssim = -float("inf")
    case_lookup = {D.case_id(case): case for case in val_cases}
    for epoch in range(args.epochs):
        started = time.time()
        model.train()
        losses = []
        for batch_index, batch in enumerate(train_loader):
            voided = batch["voided"].to(device, non_blocking=True)
            target = batch["gt"].to(device, non_blocking=True)
            fill = batch["fill"].to(device, non_blocking=True)
            healthy = batch["healthy"].to(device, non_blocking=True)
            tissue = batch["tissue"].to(device, non_blocking=True)
            quartile = batch["quartile_index"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                arm_output = model.forward_arm(torch.cat((voided, fill), dim=1), args.arm)
                prediction = arm_output.image * fill + voided * (1.0 - fill)
                image_loss, _, _ = _image_loss(prediction, target, healthy, ssim_loss)
            total = image_loss.float()
            if C.arm_spec(args.arm).tissue_loss_weight:
                with torch.autocast(device_type=device.type, enabled=False):
                    tissue_loss = L.healthy_void_tissue_loss(
                        arm_output.tissue_logits.float(), tissue, healthy, quartile
                    )
                    total = total + C.arm_spec(args.arm).tissue_loss_weight * tissue_loss.loss
            if not torch.isfinite(total):
                raise FloatingPointError(
                    f"non-finite loss at epoch {epoch}, batch {batch_index}"
                )
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(total.detach().cpu()))
            if args.smoke and batch_index >= 1:
                break

        metrics = evaluate(model, args.arm, val_loader, case_lookup, device)
        metrics["train_loss"] = float(np.mean(losses))
        print(
            f"[epoch {epoch}] arm={args.arm} loss={metrics['train_loss']:.4f} "
            f"SSIM={metrics['ssim']:.4f} MSE={metrics['mse']:.5f} "
            f"PSNR={metrics['psnr_01']:.2f} Q4-SSIM={metrics['q4_ssim']:.4f} "
            f"seconds={time.time() - started:.1f}",
            flush=True,
        )
        _save_checkpoint(
            output / "latest.pt",
            model,
            optimizer,
            epoch,
            args.arm,
            metrics,
            args,
            initial_payload.get("contract"),
            initial_payload.get("epoch"),
        )
        if metrics["ssim"] > best_ssim:
            best_ssim = metrics["ssim"]
            _save_checkpoint(
                output / "best.pt",
                model,
                optimizer,
                epoch,
                args.arm,
                metrics,
                args,
                initial_payload.get("contract"),
                initial_payload.get("epoch"),
            )


if __name__ == "__main__":
    main()
