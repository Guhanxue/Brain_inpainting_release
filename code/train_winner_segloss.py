"""Large-void seg-consistency continuation of the width-64 winner run.

This is a deliberate fork of `train_winner_targeted.py`. Everything about the
winner contract (architecture, PM1 normalization, 208x208x144 crop,
healthy-only MAE + whole-crop SSIM, constant Adam 1e-4, EMA) is imported from
that module unchanged. Two things are added, both opt-in:

1. RESUME. The targeted trainer refuses in-place resume by design. This driver
   loads raw model/optimizer/RNG state from a previous run's `latest.pt` and
   EMA weights from `ema_latest.pt`, then continues into a NEW output
   directory at `start_epoch = checkpoint_epoch + 1`.

2. SEG-CONSISTENCY LOSS ON LARGE VOIDS (`--w-seg > 0`). A frozen 32-class
   parcellation U-Net scores the composited prediction inside the healthy
   void; its cross-entropy against SynthSeg labels is added to the winner
   loss. Gradients flow THROUGH the frozen segmenter into the fill. The term
   is applied only when the healthy void is at least `--seg-min-void` voxels,
   which is the stratum where our board gap actually lives.

With `--w-seg 0` this script is a pure continuation and serves as the
control arm. Both arms therefore run the exact same code path apart from the
seg term, which is what makes the comparison an A/B rather than two runs.

NORMALIZATION BRIDGE (the footgun this fork exists to handle correctly):
the segmenter was trained on percentile-[0.5,99.5] [0,1] volumes, while this
pipeline works in PM1 max-normalized space. Feeding PM1 straight in would
silently mis-scale it. We invert exactly:

    raw  = ((pm1 + 1) / 2) * scale
    x01  = clip((raw - p_lo) / (p_hi - p_lo), 0, 1)

`scale`, `p_lo`, `p_hi` are per-case constants derived from the VOIDED volume,
which also matches the official scorer's own normalization_tensor convention.
The map is affine plus clamp, so it is differentiable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from monai.losses import SSIMLoss
from monai.networks.nets import UNet
from torch.utils.data import DataLoader

import winner_repro_data as D
import models_winner as M
import train_winner_targeted as T

# SynthSeg aseg label set, copied verbatim from train_stage2_struct.py
ASEG = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28,
        41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60]
LAB2IDX = {lab: i for i, lab in enumerate(ASEG)}
NCLS = len(ASEG)


def remap_struct(seg: np.ndarray) -> np.ndarray:
    out = np.zeros(seg.shape, np.int64)
    for lab, idx in LAB2IDX.items():
        if lab:
            out[seg == lab] = idx
    return out


def percentile_bounds(volume: np.ndarray) -> tuple[float, float]:
    """The seg_helper's training normalization bounds (dataset.py:52-55)."""
    x = volume.copy()
    x[x < 0] = 0
    nz = x[x > 0]
    p_lo, p_hi = (np.percentile(nz, [0.5, 99.5]) if nz.size else (0.0, 1.0))
    p_hi = max(p_hi, p_lo + 1e-6)
    return float(p_lo), float(p_hi)


class SegWinnerDataset(T.WinnerDataset):
    """T.WinnerDataset plus the tensors the seg loss needs.

    The base __getitem__ is reused unchanged; struct labels and the percentile
    bounds are attached afterwards so the winner data contract cannot drift.
    """

    def __init__(self, cases, mask_root, training, struct_root, want_struct):
        super().__init__(cases, mask_root, training)
        self.struct_root = Path(struct_root)
        self.want_struct = want_struct

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if not self.want_struct:
            return item

        case_index = index // D.MASKS_PER_CASE if self.training else index
        case = self.cases[case_index]
        cid = D.case_id(case)

        # Reconstruct exactly the voided volume the base class normalized by,
        # so p_lo/p_hi are consistent with the `scale` already in the item.
        gt_raw = D.load_volume(case, "t1n")
        if self.training:
            archive = D.mask_archive_path(self.mask_root, case)
            mask_index = index % D.MASKS_PER_CASE
            healthy = D.load_mask_archive(archive, mask_index)
            unhealthy = D.load_volume(case, "mask-unhealthy") > 0
            voided_raw = gt_raw.copy()
            voided_raw[healthy | unhealthy] = 0.0
        else:
            voided_raw = D.load_volume(case, "t1n-voided")
        p_lo, p_hi = percentile_bounds(voided_raw)

        struct_path = self.struct_root / f"{cid}-synthseg.nii.gz"
        if not struct_path.is_file():
            raise FileNotFoundError(f"missing SynthSeg structure labels: {struct_path}")
        struct = remap_struct(np.asarray(nib.load(str(struct_path)).get_fdata()))
        slices = D.array_to_slices(item["bounds"].numpy())

        item["struct"] = torch.from_numpy(np.ascontiguousarray(struct[slices]))[None]
        item["p_lo"] = torch.tensor(p_lo, dtype=torch.float32)
        item["p_hi"] = torch.tensor(p_hi, dtype=torch.float32)
        return item


def build_segmenter(device: torch.device) -> torch.nn.Module:
    """build_seg copied verbatim from train_seg_helper.py:47-49."""
    return UNet(spatial_dims=3, in_channels=1, out_channels=NCLS,
                channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2),
                num_res_units=2).to(device)


def load_frozen_segmenter(path: str, device: torch.device) -> tuple[torch.nn.Module, str]:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    model = build_segmenter(device)
    payload = torch.load(source, map_location=device, weights_only=False)
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"segmenter strict load failed: {incompatible}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, digest


def subcrop_slices(mask: torch.Tensor, crop: tuple[int, int, int]) -> tuple[slice, ...]:
    """Fixed-size window centered on `mask`, clamped to the volume."""
    points = torch.nonzero(mask, as_tuple=False)
    if points.numel() == 0:
        raise ValueError("cannot center a sub-crop on an empty mask")
    result = []
    for axis, size in enumerate(crop):
        lo = int(points[:, axis].min())
        hi = int(points[:, axis].max()) + 1
        extent = int(mask.shape[axis])
        size = min(size, extent)
        start = lo - (size - (hi - lo)) // 2
        start = max(0, min(start, extent - size))
        result.append(slice(start, start + size))
    return tuple(result)


def seg_consistency_loss(
    segmenter: torch.nn.Module,
    prediction: torch.Tensor,
    struct: torch.Tensor,
    healthy: torch.Tensor,
    scale: torch.Tensor,
    p_lo: torch.Tensor,
    p_hi: torch.Tensor,
    crop: tuple[int, int, int],
    cross_entropy: torch.nn.Module,
) -> tuple[torch.Tensor, float]:
    """CE between the frozen parcellation of the fill and SynthSeg labels.

    Returns (loss, void_coverage) where void_coverage is the fraction of
    healthy-void voxels that fell inside the sub-crop, so truncation is
    reported rather than silent.
    """
    # PM1 -> raw -> percentile [0,1]; per-case constants, so affine + clamp.
    raw = ((prediction + 1.0) * 0.5) * scale.view(-1, 1, 1, 1, 1)
    lo = p_lo.view(-1, 1, 1, 1, 1)
    hi = p_hi.view(-1, 1, 1, 1, 1)
    x01 = ((raw - lo) / (hi - lo)).clamp(0.0, 1.0)

    healthy_bool = healthy[0, 0] > 0
    slices = subcrop_slices(healthy_bool, crop)
    window = (slice(None), slice(None)) + slices

    x_sub = x01[window]
    struct_sub = struct[window]
    healthy_sub = healthy[window] > 0

    total_void = float(healthy_bool.sum())
    covered = float(healthy_sub.sum())
    coverage = covered / total_void if total_void else 0.0
    if covered == 0:
        return prediction.new_zeros(()), coverage

    logits = segmenter(x_sub)
    selected = healthy_sub[:, 0]
    loss = cross_entropy(
        logits.permute(0, 2, 3, 4, 1)[selected],
        struct_sub[:, 0][selected],
    )
    return loss, coverage


def resume_states(resume_from: str, model, ema_model, optimizer, device, loader_generator):
    """Load raw+EMA state from a previous run directory. Fails loudly."""
    root = Path(resume_from).resolve()
    raw_path = root / "latest.pt"
    ema_path = root / "ema_latest.pt"
    for path in (raw_path, ema_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    raw = torch.load(raw_path, map_location=device, weights_only=False)
    ema = torch.load(ema_path, map_location=device, weights_only=False)
    if raw.get("checkpoint_kind") != "raw" or ema.get("checkpoint_kind") != "ema":
        raise ValueError("resume expects latest.pt=raw and ema_latest.pt=ema")
    if raw.get("epoch") != ema.get("epoch"):
        raise ValueError(f"raw/ema epoch mismatch: {raw.get('epoch')} vs {ema.get('epoch')}")

    model.load_state_dict(raw["model"], strict=True)
    ema_model.load_state_dict(ema["model"], strict=True)
    optimizer.load_state_dict(raw["optimizer"])
    if raw.get("torch_rng_state") is not None:
        torch.set_rng_state(torch.as_tensor(raw["torch_rng_state"], dtype=torch.uint8).cpu())
    if raw.get("numpy_rng_state") is not None:
        np.random.set_state(tuple(raw["numpy_rng_state"]))
    if raw.get("loader_rng_state") is not None:
        loader_generator.set_state(torch.as_tensor(raw["loader_rng_state"], dtype=torch.uint8).cpu())

    return {
        "resume_from": str(root),
        "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "ema_sha256": hashlib.sha256(ema_path.read_bytes()).hexdigest(),
        "resumed_epoch": int(raw["epoch"]),
        "start_epoch": int(raw["epoch"]) + 1,
        "source_contract": raw.get("contract"),
        "source_best_metrics": raw.get("best_metrics"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=T.DATA_DEFAULT)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume-from", required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--official-every", type=int, default=25)
    parser.add_argument("--official-limit", type=int, default=0)
    parser.add_argument("--amp", choices=("off", "bf16"), default="bf16")
    parser.add_argument("--base-channels", type=int, choices=(32, 64), default=64)
    parser.add_argument("--sampling-policy", choices=("uniform", "provided-large-mixed"), default="uniform")
    parser.add_argument("--provided-multiplier", type=float, default=2.0)
    parser.add_argument("--large-provided-multiplier", type=float, default=2.0)
    parser.add_argument("--large-void-quantile", type=float, default=0.75)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    # ---- seg-consistency arm
    parser.add_argument("--seg-ckpt", default="")
    parser.add_argument("--w-seg", type=float, default=0.0)
    parser.add_argument("--seg-min-void", type=int, default=45000,
                        help="apply the seg term only when the healthy void is at least this many voxels")
    parser.add_argument("--seg-crop", type=int, nargs=3, default=(128, 128, 96),
                        help="sub-crop fed to the frozen segmenter; its native training size")
    parser.add_argument("--struct-root", default="/path/to/brats_inpaint/structure_gt")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.w_seg < 0:
        parser.error("--w-seg must be non-negative")
    if args.w_seg > 0 and not args.seg_ckpt:
        parser.error("--w-seg > 0 requires --seg-ckpt")
    if args.fold < 0 or args.fold >= args.folds:
        parser.error("--fold must be in [0, folds)")
    if args.official_every % args.val_every != 0:
        parser.error("--official-every must be a multiple of --val-every")
    if any(size % 16 for size in args.seg_crop):
        parser.error("--seg-crop dims must be divisible by 16 for the segmenter's 4 stride-2 levels")
    if args.w_seg > 0 and args.batch != 1:
        parser.error("the seg term centers one sub-crop per sample; --batch must be 1 when --w-seg > 0")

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
    train_patients = {D.patient_id(case) for case in train_cases}
    val_patients = {D.patient_id(case) for case in val_cases}
    if train_patients & val_patients:
        raise RuntimeError("patient leakage between training and validation")

    want_struct = args.w_seg > 0
    contract = T.contract_for_channels(args.base_channels)
    model = M.build_winner_model(channels=args.base_channels)

    loader_generator = torch.Generator().manual_seed(args.seed)
    train_dataset = SegWinnerDataset(train_cases, args.masks, True, args.struct_root, want_struct)
    sampler, sampling_summary = T.build_training_sampler(train_dataset, args, loader_generator)
    run_config, run_fingerprint = T.build_run_config(
        args, train_cases, val_cases, contract, sampling_summary, None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model = model.to(device)
    ema_model = T.make_ema_model(model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=T.ADAM_BETAS)

    resume_info = resume_states(args.resume_from, model, ema_model, optimizer, device, loader_generator)
    start_epoch = resume_info["start_epoch"]
    if args.smoke:
        # --smoke forces epochs=1, which would make range(start_epoch, 1) empty
        # and silently run nothing at all on a resumed run.
        args.epochs = start_epoch + 1
    if args.epochs <= start_epoch:
        raise ValueError(
            f"--epochs {args.epochs} is not beyond the resumed epoch {resume_info['resumed_epoch']}; "
            "nothing would run"
        )
    if resume_info["source_contract"] != contract:
        raise RuntimeError(
            "resume checkpoint contract does not match this run's contract; refusing to continue"
        )

    segmenter, seg_sha256 = (None, None)
    cross_entropy = None
    if want_struct:
        segmenter, seg_sha256 = load_frozen_segmenter(args.seg_ckpt, device)
        cross_entropy = torch.nn.CrossEntropyLoss()
        print(f"[seg-loss] frozen segmenter sha256={seg_sha256[:16]} w_seg={args.w_seg} "
              f"min_void={args.seg_min_void} crop={tuple(args.seg_crop)}", flush=True)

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
        "resume": resume_info,
        "seg_loss": {
            "enabled": want_struct,
            "checkpoint": args.seg_ckpt or None,
            "checkpoint_sha256": seg_sha256,
            "w_seg": args.w_seg,
            "min_void_voxels": args.seg_min_void,
            "seg_crop": list(args.seg_crop),
            "struct_root": args.struct_root,
            "normalization_bridge": "pm1 -> raw(*scale) -> percentile[0.5,99.5] clip[0,1]",
            "supervised_region": "healthy void only",
        },
        "fork_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    config_path = output / "config.json"
    if config_path.is_file():
        existing = json.load(open(config_path, encoding="ascii"))
        if existing.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(f"existing output has a different run fingerprint: {config_path}")
    else:
        with open(config_path, "w", encoding="ascii") as handle:
            json.dump(config, handle, indent=2, sort_keys=True, default=str)

    loader_options = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=sampler is None, sampler=sampler,
        drop_last=False, generator=loader_generator, **loader_options,
    )
    val_loader = DataLoader(
        SegWinnerDataset(val_cases, args.masks, False, args.struct_root, False),
        batch_size=1, shuffle=False, **loader_options,
    )
    case_lookup = {D.case_id(case): case for case in val_cases}

    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0).to(device)
    use_amp = args.amp == "bf16" and device.type == "cuda"
    best_metrics = {"loss": float("inf"), "mse": float("inf"), "ssim": -float("inf")}

    print(
        f"[setup] device={device} resumed_epoch={resume_info['resumed_epoch']} start_epoch={start_epoch} "
        f"epochs={args.epochs} train={len(train_cases)} val={len(val_cases)} "
        f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M w_seg={args.w_seg}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        model.train()
        running_sum = torch.zeros((), device=device)
        seg_applied = 0
        seg_sum = 0.0
        coverage_sum = 0.0
        train_steps = 0
        for batch_index, batch in enumerate(train_loader):
            voided = batch["voided"].to(device, non_blocking=True)
            target = batch["gt"].to(device, non_blocking=True)
            fill = batch["fill"].to(device, non_blocking=True)
            healthy = batch["healthy"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                prediction = T.forward_fill(model, voided, fill)
                loss, mae, ssim = T.training_loss(prediction, target, healthy, ssim_loss)
                seg_value = 0.0
                coverage = 0.0
                if segmenter is not None:
                    void_voxels = int(healthy.sum().item())
                    if void_voxels >= args.seg_min_void:
                        seg_term, coverage = seg_consistency_loss(
                            segmenter, prediction,
                            batch["struct"].to(device, non_blocking=True),
                            healthy,
                            batch["scale"].to(device),
                            batch["p_lo"].to(device),
                            batch["p_hi"].to(device),
                            tuple(args.seg_crop), cross_entropy,
                        )
                        loss = loss + args.w_seg * seg_term
                        seg_value = float(seg_term.detach())
                        seg_applied += 1
                        seg_sum += seg_value
                        coverage_sum += coverage
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {batch_index}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.GRAD_CLIP_NORM)
            optimizer.step()
            T.update_ema(ema_model, model, args.ema_decay)
            running_sum += loss.detach()
            train_steps += 1
            if args.smoke or batch_index % 50 == 0:
                print(f"  e{epoch} b{batch_index} loss={float(loss.detach()):.4f} mae={float(mae):.4f} "
                      f"ssim_loss={float(ssim):.4f} seg={seg_value:.4f} cov={coverage:.3f}", flush=True)
            if args.train_limit and train_steps >= args.train_limit:
                break

        if train_steps == 0:
            raise RuntimeError("training loader produced no batches")
        train_mean = float((running_sum / train_steps).cpu())
        seg_text = (
            f" seg_applied={seg_applied}/{train_steps} seg_mean={seg_sum / seg_applied:.4f} "
            f"void_coverage={coverage_sum / seg_applied:.3f}"
            if seg_applied else (" seg_applied=0/%d" % train_steps if segmenter is not None else "")
        )

        should_validate = args.smoke or (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1
        if not should_validate:
            print(f"[epoch {epoch}] train={train_mean:.4f} steps={train_steps}{seg_text} "
                  f"train_seconds={time.time() - started:.1f}", flush=True)
            continue

        run_official = args.smoke or (epoch + 1) % args.official_every == 0 or epoch == args.epochs - 1
        metrics = T.evaluate(ema_model, val_loader, case_lookup, device, args.val_limit,
                             ssim_loss, run_official, args.official_limit)
        ema_model.eval()
        official_text = (
            f" val_ssim={metrics['ssim']:.4f} val_mse={metrics['mse']:.5f} val_psnr01={metrics['psnr_01']:.2f}"
            if "ssim" in metrics else ""
        )
        print(f"[epoch {epoch}] train={train_mean:.4f} ema_val_loss={metrics['loss']:.4f}{official_text} "
              f"steps={train_steps}{seg_text} total_seconds={time.time() - started:.1f}", flush=True)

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
        for path, module, kind in (
            (output / "latest.pt", model, "raw"),
            (output / "ema_latest.pt", ema_model, "ema"),
            (output / f"ema-e{epoch}.pt", ema_model, "ema"),
        ):
            T.save_checkpoint(path, module, optimizer, epoch, metrics, best_metrics,
                              run_fingerprint, loader_generator, args, contract, None, kind)
        for key, did_improve in improved.items():
            if did_improve:
                T.save_checkpoint(output / f"ema_best_{key}.pt", ema_model, optimizer, epoch,
                                  metrics, best_metrics, run_fingerprint, loader_generator,
                                  args, contract, None, "ema")

    print(f"DONE best={best_metrics}")


if __name__ == "__main__":
    main()
