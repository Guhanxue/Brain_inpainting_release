#!/usr/bin/env python
"""Train a specification-matched reproduction of the released BraTS winner.

This copy supports an explicitly requested fresh width-64 run.  That run is
board-oriented: it must use a predeclared endpoint rather than its held-out
training fold to select a checkpoint, because the legacy global mask pool is
not fold-clean.
"""

from __future__ import annotations

import argparse
import copy
import contextlib
import hashlib
import io
import json
import os
import time
from pathlib import Path

import monai
import nibabel
import numpy as np
import scipy
import torch
from monai.losses import SSIMLoss
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from inpainting.challenge_metrics_2023 import generate_metrics

import winner_repro_data as D
import models_winner as M


DATA_DEFAULT = "/path/to/brats_inpaint/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Training"
ADAM_BETAS = (0.9, 0.999)
GRAD_CLIP_NORM = 1.0
BASE_CONTRACT = {
    "schema": D.SCHEMA,
    "normalization": "clip-negative_divide-voided-max_pm1",
    "zero_floor": True,
    "crop": list(D.DEFAULT_CROP),
    "crop_center": "full-mask-healthy-unhealthy",
    "model": "released-winner-3level-unet",
    "fill": "healthy|unhealthy",
    "supervision": "healthy-only-mae_plus-whole-crop-ssim",
    "masks_per_case": D.MASKS_PER_CASE,
    "optimizer": {"name": "Adam", "betas": list(ADAM_BETAS)},
    "gradient_clip_norm": GRAD_CLIP_NORM,
}


def contract_for_channels(channels: int) -> dict[str, object]:
    """Keep width-32 compatibility while making widened checkpoints explicit."""
    if channels == 32:
        return dict(BASE_CONTRACT)
    if channels != 64:
        raise ValueError(f"unsupported base width: {channels}")
    return {**BASE_CONTRACT, "model": "released-winner-3level-unet-width64", "base_channels": channels}


class WinnerDataset(Dataset):
    def __init__(self, cases: list[str], mask_root: str, training: bool):
        self.cases = cases
        self.mask_root = mask_root
        self.training = training

    def __len__(self) -> int:
        multiplier = D.MASKS_PER_CASE if self.training else 1
        return len(self.cases) * multiplier

    def __getitem__(self, index: int) -> dict[str, object]:
        if self.training:
            case_index, mask_index = divmod(index, D.MASKS_PER_CASE)
        else:
            case_index, mask_index = index, 0
        case = self.cases[case_index]
        gt_raw = D.load_volume(case, "t1n")
        unhealthy = D.load_volume(case, "mask-unhealthy") > 0

        if self.training:
            archive = D.mask_archive_path(self.mask_root, case)
            if not archive.is_file():
                raise FileNotFoundError(f"missing generated masks: {archive}")
            healthy = D.load_mask_archive(archive, mask_index)
            fill = healthy | unhealthy
            voided_raw = gt_raw.copy()
            voided_raw[fill] = 0.0
        else:
            healthy = D.load_volume(case, "mask-healthy") > 0
            fill = D.load_volume(case, "mask") > 0
            voided_raw = D.load_volume(case, "t1n-voided")
        D.assert_training_pair(healthy, unhealthy, fill)

        voided_pm1, scale = D.max_normalize(voided_raw)
        gt_pm1, _ = D.max_normalize(gt_raw, scale=scale)
        slices = D.centered_crop_slices(fill)
        to_tensor = lambda array: torch.from_numpy(np.ascontiguousarray(array)).float()
        return {
            "voided": to_tensor(voided_pm1[slices])[None],
            "gt": to_tensor(gt_pm1[slices])[None],
            "fill": to_tensor(fill[slices].astype(np.float32))[None],
            "healthy": to_tensor(healthy[slices].astype(np.float32))[None],
            "scale": torch.tensor(scale, dtype=torch.float32),
            "bounds": torch.from_numpy(D.slices_to_array(slices)),
            "case": D.case_id(case),
        }


def build_training_sampler(
    dataset: WinnerDataset,
    args: argparse.Namespace,
    generator: torch.Generator,
) -> tuple[WeightedRandomSampler | None, dict[str, object]]:
    """Bias a continuation toward real, large healthy voids without dropping the base mix."""
    if args.sampling_policy == "uniform":
        return None, {"policy": "uniform", "dataset_samples": len(dataset)}

    provided_volumes = []
    for case in dataset.cases:
        archive = D.mask_archive_path(dataset.mask_root, case)
        provided_volumes.append(int(D.load_mask_archive(archive, 0).sum()))
    threshold = float(np.quantile(np.asarray(provided_volumes, dtype=np.float64), args.large_void_quantile))

    weights = np.ones(len(dataset), dtype=np.float64)
    large_provided = 0
    for index in range(len(dataset)):
        case_index, mask_index = divmod(index, D.MASKS_PER_CASE)
        if mask_index != 0:
            continue
        weight = float(args.provided_multiplier)
        if provided_volumes[case_index] >= threshold:
            weight *= float(args.large_provided_multiplier)
            large_provided += 1
        weights[index] = weight

    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("sampling weights must be finite and strictly positive")
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )
    summary = {
        "policy": args.sampling_policy,
        "dataset_samples": len(dataset),
        "provided_mask_index": 0,
        "provided_multiplier": float(args.provided_multiplier),
        "large_provided_multiplier": float(args.large_provided_multiplier),
        "large_void_quantile": float(args.large_void_quantile),
        "large_void_threshold_voxels": threshold,
        "large_provided_cases": large_provided,
        "provided_cases": len(provided_volumes),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "effective_provided_probability": float(weights[:: D.MASKS_PER_CASE].sum() / weights.sum()),
        "effective_large_provided_probability": float(
            sum(
                weights[index * D.MASKS_PER_CASE]
                for index, volume in enumerate(provided_volumes)
                if volume >= threshold
            )
            / weights.sum()
        ),
    }
    return sampler, summary


def make_ema_model(model: torch.nn.Module) -> torch.nn.Module:
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters(), strict=True):
        ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers(), strict=True):
        ema_buffer.copy_(buffer)


def forward_fill(model: torch.nn.Module, voided: torch.Tensor, fill: torch.Tensor) -> torch.Tensor:
    prediction = model(torch.cat((voided, fill), dim=1))
    return prediction * fill + voided * (1.0 - fill)


def training_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    healthy: torch.Tensor,
    ssim_loss: SSIMLoss,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = healthy > 0
    mae = torch.abs(prediction[selected] - target[selected]).mean()
    ssim = ssim_loss((prediction + 1.0) * 0.5, (target + 1.0) * 0.5)
    return mae + ssim, mae.detach(), ssim.detach()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    case_lookup: dict[str, str],
    device: torch.device,
    limit: int,
    ssim_loss: SSIMLoss,
    run_official: bool,
    official_limit: int,
) -> dict[str, float]:
    model.eval()
    values = {"ssim": [], "mse": [], "psnr_01": [], "loss": [], "mae": [], "ssim_loss": []}
    for batch_index, batch in enumerate(loader):
        voided = batch["voided"].to(device, non_blocking=True)
        fill_crop = batch["fill"].to(device, non_blocking=True)
        target_crop = batch["gt"].to(device, non_blocking=True)
        healthy_crop = batch["healthy"].to(device, non_blocking=True)
        prediction_tensor = forward_fill(model, voided, fill_crop)
        loss, mae, crop_ssim_loss = training_loss(prediction_tensor, target_crop, healthy_crop, ssim_loss)
        values["loss"].append(float(loss))
        values["mae"].append(float(mae))
        values["ssim_loss"].append(float(crop_ssim_loss))
        if run_official and (not official_limit or len(values["ssim"]) < official_limit):
            prediction = prediction_tensor[0, 0].float().cpu().numpy()
            scale = float(batch["scale"][0])
            slices = D.array_to_slices(batch["bounds"][0].numpy())
            cid = batch["case"][0]
            case = case_lookup[cid]
            raw_voided = D.load_volume(case, "t1n-voided")
            raw_target = D.load_volume(case, "t1n")
            full_mask = D.load_volume(case, "mask") > 0
            healthy = D.load_volume(case, "mask-healthy") > 0

            output = raw_voided.copy()
            output_crop = D.max_denormalize(prediction, scale)
            crop_mask = full_mask[slices]
            output_view = output[slices]
            output_view[crop_mask] = output_crop[crop_mask]
            output[slices] = output_view
            metric_args = {
                "prediction": torch.from_numpy(output[None]).float(),
                "target": torch.from_numpy(raw_target[None]).float(),
                "normalization_tensor": torch.from_numpy(raw_voided[None]).float(),
                "mask": torch.from_numpy(healthy[None]),
            }
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = generate_metrics(**metric_args)
            for key in ("ssim", "mse", "psnr_01"):
                values[key].append(float(metrics[key]))
        if limit and batch_index + 1 >= limit:
            break
    model.train()
    return {key: float(np.mean(items)) for key, items in values.items() if items}


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    best_metrics: dict[str, float],
    run_fingerprint: str,
    loader_generator: torch.Generator,
    args: argparse.Namespace,
    contract: dict[str, object],
    initialization: dict[str, object] | None,
    checkpoint_kind: str,
) -> None:
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "best_metrics": best_metrics,
        "run_fingerprint": run_fingerprint,
        "contract": contract,
        "train_config": vars(args),
        "checkpoint_kind": checkpoint_kind,
        "initialization": initialization,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy_rng_state": np.random.get_state(),
        "loader_rng_state": loader_generator.get_state(),
    }
    torch.save(payload, temporary)
    os.replace(temporary, path)


def build_run_config(
    args: argparse.Namespace,
    train_cases: list[str],
    val_cases: list[str],
    contract: dict[str, object],
    sampling_summary: dict[str, object],
    initialization: dict[str, object] | None,
) -> tuple[dict[str, object], str]:
    mask_metadata_path = Path(args.masks) / "metadata.json"
    if not mask_metadata_path.is_file():
        raise FileNotFoundError(f"mask generation is incomplete; missing {mask_metadata_path}")
    mask_audit_path = Path(args.masks) / "audit.json"
    if not mask_audit_path.is_file():
        raise FileNotFoundError(f"mask audit is incomplete; missing {mask_audit_path}")
    mask_metadata_sha256 = hashlib.sha256(mask_metadata_path.read_bytes()).hexdigest()
    with open(mask_audit_path, encoding="ascii") as handle:
        mask_audit = json.load(handle)
    mask_gate = D.mask_audit_gate(mask_audit, expected_metadata_sha256=mask_metadata_sha256)
    if not mask_gate["pass"]:
        raise RuntimeError(f"mask audit distribution gate failed: {mask_gate['failures']}")
    mask_audit_sha256 = hashlib.sha256(mask_audit_path.read_bytes()).hexdigest()
    split_text = "\n".join(
        ["train", *(D.case_id(case) for case in train_cases), "val", *(D.case_id(case) for case in val_cases)]
    )
    run_config = {
        "contract": contract,
        "data": os.path.realpath(args.data),
        "masks": os.path.realpath(args.masks),
        "mask_metadata_sha256": mask_metadata_sha256,
        "mask_audit_sha256": mask_audit_sha256,
        "fold": args.fold,
        "folds": args.folds,
        "split_seed": args.split_seed,
        "seed": args.seed,
        "split_sha256": hashlib.sha256(split_text.encode("ascii")).hexdigest(),
        "batch": args.batch,
        "workers": args.workers,
        "train_limit": args.train_limit,
        "lr": args.lr,
        "amp": args.amp,
        "val_every": args.val_every,
        "val_limit": args.val_limit,
        "official_every": args.official_every,
        "official_limit": args.official_limit,
        "smoke": args.smoke,
        "sampling": sampling_summary,
        "initialization": initialization,
        "ema_decay": args.ema_decay,
        "code_sha256": {
            "train_winner_targeted.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "winner_repro_data.py": hashlib.sha256(Path(D.__file__).read_bytes()).hexdigest(),
            "models_winner.py": hashlib.sha256(Path(M.__file__).read_bytes()).hexdigest(),
        },
        "runtime_versions": {
            "torch": torch.__version__,
            "monai": monai.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "nibabel": nibabel.__version__,
        },
    }
    encoded = json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode("ascii")
    return run_config, hashlib.sha256(encoded).hexdigest()


def initialize_from_checkpoint(
    model: torch.nn.Module,
    path: str,
    channels: int,
) -> dict[str, object]:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("initialization checkpoint must contain a model state dict")
    if channels == 32 and payload.get("contract") != BASE_CONTRACT:
        raise ValueError("width-32 initialization must use the exact winner preprocessing contract")
    if channels == 64 and payload.get("schema") != "brats_winner_net2wider_checkpoint_v1":
        raise ValueError("width-64 initialization must be a local Net2Wider checkpoint")
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"initialization strict load failed: {incompatible}")
    archived_source = payload.get("source_checkpoint_payload_without_model")
    source_epoch = payload.get("epoch")
    if isinstance(archived_source, dict):
        source_epoch = archived_source.get("epoch")
    return {
        "path": str(source),
        "sha256": source_hash,
        "checkpoint_schema": payload.get("schema", "train_winner_repro"),
        "source_epoch": source_epoch,
        "channels": channels,
        "optimizer_reused": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_DEFAULT)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=0, help="0 uses every training batch")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--val-limit", type=int, default=0, help="0 evaluates the full patient-clean fold")
    parser.add_argument("--official-every", type=int, default=25)
    parser.add_argument("--official-limit", type=int, default=0, help="0 scores the full validation selection")
    parser.add_argument("--amp", choices=("off", "bf16"), default="off")
    parser.add_argument("--base-channels", type=int, choices=(32, 64), default=32)
    parser.add_argument("--init-checkpoint")
    parser.add_argument(
        "--allow-fresh-width64",
        action="store_true",
        help="allow a randomly initialized width-64 model; requires a fixed board endpoint",
    )
    parser.add_argument(
        "--sampling-policy",
        choices=("uniform", "provided-large-mixed"),
        default="uniform",
    )
    parser.add_argument("--provided-multiplier", type=float, default=2.0)
    parser.add_argument("--large-provided-multiplier", type=float, default=2.0)
    parser.add_argument("--large-void-quantile", type=float, default=0.75)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.fold < 0 or args.fold >= args.folds:
        parser.error("--fold must be in [0, folds)")
    if (
        args.val_every < 1
        or args.official_every < 1
        or args.val_limit < 0
        or args.official_limit < 0
        or args.train_limit < 0
    ):
        parser.error("validation intervals must be positive and limits must be non-negative")
    if args.official_every % args.val_every != 0:
        parser.error("--official-every must be a multiple of --val-every")
    if args.provided_multiplier < 1.0 or args.large_provided_multiplier < 1.0:
        parser.error("sampling multipliers must be at least one")
    if not 0.0 < args.large_void_quantile < 1.0:
        parser.error("--large-void-quantile must be strictly between zero and one")
    if not 0.0 < args.ema_decay < 1.0:
        parser.error("--ema-decay must be strictly between zero and one")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cases = D.list_cases(args.data)
    folds = D.patient_grouped_folds(cases, folds=args.folds, seed=args.split_seed)
    val_cases = folds[args.fold]
    train_cases = [case for index, fold_cases in enumerate(folds) if index != args.fold for case in fold_cases]
    if args.smoke:
        train_cases, val_cases = train_cases[:4], val_cases[:2]
        args.epochs, args.workers, args.val_every, args.val_limit = 1, 0, 1, 2
        args.official_every, args.official_limit = 1, 2
        args.train_limit = 0
    train_patients = {D.patient_id(case) for case in train_cases}
    val_patients = {D.patient_id(case) for case in val_cases}
    if train_patients & val_patients:
        raise RuntimeError("patient leakage between training and validation")

    if args.base_channels == 64 and not args.init_checkpoint and not args.allow_fresh_width64:
        parser.error(
            "--base-channels 64 requires --init-checkpoint or --allow-fresh-width64"
        )
    contract = contract_for_channels(args.base_channels)
    model = M.build_winner_model(channels=args.base_channels)
    initialization = (
        initialize_from_checkpoint(model, args.init_checkpoint, args.base_channels)
        if args.init_checkpoint
        else None
    )

    loader_generator = torch.Generator().manual_seed(args.seed)
    train_dataset = WinnerDataset(train_cases, args.masks, training=True)
    sampler, sampling_summary = build_training_sampler(train_dataset, args, loader_generator)
    run_config, run_fingerprint = build_run_config(
        args,
        train_cases,
        val_cases,
        contract,
        sampling_summary,
        initialization,
    )
    config_path = output / "config.json"
    config = {
        "run_config": run_config,
        "run_fingerprint": run_fingerprint,
        "args": vars(args),
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "train_patients": len(train_patients),
        "val_patients": len(val_patients),
        "contract": contract,
        "sampling": sampling_summary,
        "initialization": initialization,
    }
    if config_path.is_file():
        existing_config = json.load(open(config_path, encoding="ascii"))
        if existing_config.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(f"existing output has a different run fingerprint: {config_path}")
    else:
        with open(config_path, "w", encoding="ascii") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)

    loader_options = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=False,
        generator=loader_generator,
        **loader_options,
    )
    val_loader = DataLoader(
        WinnerDataset(val_cases, args.masks, training=False),
        batch_size=1,
        shuffle=False,
        **loader_options,
    )
    case_lookup = {D.case_id(case): case for case in val_cases}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model = model.to(device)
    ema_model = make_ema_model(model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=ADAM_BETAS)
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0).to(device)
    use_amp = args.amp == "bf16" and device.type == "cuda"

    start_epoch = 0
    best_metrics = {"loss": float("inf"), "mse": float("inf"), "ssim": -float("inf")}
    latest_path = output / "latest.pt"
    if latest_path.is_file() and not args.smoke:
        raise RuntimeError("targeted runs are immutable; choose a new --out instead of resuming")

    print(
        f"[setup] device={device} train={len(train_cases)} val={len(val_cases)} "
        f"patients={len(train_patients)}/{len(val_patients)} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
        f"sampling={sampling_summary['policy']} ema_decay={args.ema_decay}",
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        model.train()
        running_sum = torch.zeros((), device=device)
        train_steps = 0
        train_case_ids: set[str] = set()
        loader_wait_seconds = 0.0
        previous_step_finished = time.perf_counter()
        for batch_index, batch in enumerate(train_loader):
            loader_wait_seconds += time.perf_counter() - previous_step_finished
            train_case_ids.update(str(cid) for cid in batch["case"])
            voided = batch["voided"].to(device, non_blocking=True)
            target = batch["gt"].to(device, non_blocking=True)
            fill = batch["fill"].to(device, non_blocking=True)
            healthy = batch["healthy"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                prediction = forward_fill(model, voided, fill)
                loss, mae, ssim = training_loss(prediction, target, healthy, ssim_loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {batch_index}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            update_ema(ema_model, model, args.ema_decay)
            running_sum += loss.detach()
            train_steps += 1
            if args.smoke or batch_index % 50 == 0:
                print(
                    f"  e{epoch} b{batch_index} loss={float(loss.detach()):.4f} mae={float(mae):.4f} "
                    f"ssim_loss={float(ssim):.4f} shape={tuple(voided.shape)}",
                    flush=True,
                )
            if args.train_limit and train_steps >= args.train_limit:
                break
            previous_step_finished = time.perf_counter()

        if train_steps == 0:
            raise RuntimeError("training loader produced no batches")
        train_mean = float((running_sum / train_steps).cpu())
        train_seconds = time.time() - started

        should_validate = args.smoke or (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1
        if not should_validate:
            print(
                f"[epoch {epoch}] train={train_mean:.4f} steps={train_steps} "
                f"unique_cases={len(train_case_ids)} loader_wait_seconds={loader_wait_seconds:.1f} "
                f"train_seconds={train_seconds:.1f} seconds_per_step={train_seconds / train_steps:.4f}",
                flush=True,
            )
            continue

        run_official = args.smoke or (epoch + 1) % args.official_every == 0 or epoch == args.epochs - 1
        metrics = evaluate(
            ema_model,
            val_loader,
            case_lookup,
            device,
            args.val_limit,
            ssim_loss,
            run_official,
            args.official_limit,
        )
        ema_model.eval()
        official_text = (
            f" val_ssim={metrics['ssim']:.4f} val_mse={metrics['mse']:.5f} "
            f"val_psnr01={metrics['psnr_01']:.2f}"
            if "ssim" in metrics
            else ""
        )
        print(
            f"[epoch {epoch}] train={train_mean:.4f} ema_val_loss={metrics['loss']:.4f}"
            f"{official_text} steps={train_steps} unique_cases={len(train_case_ids)} "
            f"loader_wait_seconds={loader_wait_seconds:.1f} train_seconds={train_seconds:.1f} "
            f"seconds_per_step={train_seconds / train_steps:.4f} total_seconds={time.time() - started:.1f}",
            flush=True,
        )
        improved = {
            "loss": metrics["loss"] < best_metrics["loss"],
            "mse": "mse" in metrics and metrics["mse"] < best_metrics["mse"],
            "ssim": "ssim" in metrics and metrics["ssim"] > best_metrics["ssim"],
        }
        best_metrics = {
            "loss": min(best_metrics["loss"], metrics["loss"]),
            "mse": min(best_metrics["mse"], metrics.get("mse", float("inf"))),
            "ssim": max(best_metrics["ssim"], metrics.get("ssim", -float("inf"))),
        }
        save_checkpoint(
            latest_path,
            model,
            optimizer,
            epoch,
            metrics,
            best_metrics,
            run_fingerprint,
            loader_generator,
            args,
            contract,
            initialization,
            "raw",
        )
        save_checkpoint(
            output / "ema_latest.pt",
            ema_model,
            optimizer,
            epoch,
            metrics,
            best_metrics,
            run_fingerprint,
            loader_generator,
            args,
            contract,
            initialization,
            "ema",
        )
        for key, did_improve in improved.items():
            if did_improve:
                save_checkpoint(
                    output / f"ema_best_{key}.pt",
                    ema_model,
                    optimizer,
                    epoch,
                    metrics,
                    best_metrics,
                    run_fingerprint,
                    loader_generator,
                    args,
                    contract,
                    initialization,
                    "ema",
                )
        save_checkpoint(
            output / f"raw-e{epoch}.pt",
            model,
            optimizer,
            epoch,
            metrics,
            best_metrics,
            run_fingerprint,
            loader_generator,
            args,
            contract,
            initialization,
            "raw",
        )
        save_checkpoint(
            output / f"ema-e{epoch}.pt",
            ema_model,
            optimizer,
            epoch,
            metrics,
            best_metrics,
            run_fingerprint,
            loader_generator,
            args,
            contract,
            initialization,
            "ema",
        )
    print(f"DONE best={best_metrics}")


if __name__ == "__main__":
    main()
