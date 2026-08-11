#!/usr/bin/env python
"""Matched input-level anatomy screen on the historical 125-case split.

The comparison reuses the same cases, generated voids, metric implementation,
and full-volume sliding-window geometry for both retained checkpoints:

* mask_gated: image and binary fill mask only;
* anatomy_concat: image, fill mask, contralateral T1, and a class-conditioned
  reference-intensity map concatenated at the input;
* fine_spade: image and fill mask, with a completed 32-class parcellation
  injected through SPADE.

This is a development-stage comparison.  It is intentionally kept separate
from the final width-64 model and official validation results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference

import dataset as D
import models_gated as MG
import train_stage1_v2 as S1V2
import train_stage1_v4 as V4
import train_stage2_ref as S2R
import train_stage2_struct as S2
from inpainting.challenge_metrics_2023 import generate_metrics


METRICS = ("ssim", "mse", "psnr")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_state(model: torch.nn.Module, path: Path, device: torch.device) -> torch.nn.Module:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload["model"]
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict checkpoint load failed for {path}: {incompatible}")
    return model.to(device).eval()


def summarize(rows: list[dict[str, object]], model: str, metric: str) -> float:
    values = np.asarray(
        [float(row["models"][model][metric]) for row in rows], dtype=np.float64
    )
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"non-finite {model}/{metric}")
    return float(values.mean())


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this full-volume screen requires CUDA")

    gated_path = Path(args.gated_checkpoint)
    concat_path = Path(args.concat_checkpoint)
    spade_path = Path(args.spade_checkpoint)
    for path in (gated_path, concat_path, spade_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    gated = load_state(MG.GatedUNet(2, 1), gated_path, device)
    anatomy_concat = load_state(MG.GatedUNet(4, 1), concat_path, device)
    spade = load_state(V4.GatedSpadeUNet(2, S2.K, 1), spade_path, device)

    atlas = np.load(S1V2.ATLAS)
    atlas_foreground = (atlas[1:].argmax(0) + 1).astype(np.int64)

    cases = S2.list_cases()
    rng = np.random.default_rng(0)
    rng.shuffle(cases)
    complete_validation = cases[: max(1, int(len(cases) * 0.1))]
    if args.start < 0 or args.start >= len(complete_validation):
        raise ValueError(
            f"start must be in [0, {len(complete_validation) - 1}], got {args.start}"
        )
    validation = complete_validation[args.start :]
    if args.limit:
        validation = validation[: args.limit]
    void_rng = np.random.default_rng(7)

    # Preserve the exact sequential void stream when this fixed split is
    # evaluated in scheduling-only chunks.
    for case_dir, _ in complete_validation[: args.start]:
        skipped_target = D._load(case_dir, "-t1n")
        skipped_tumor = D._load(case_dir, "-mask-unhealthy")
        skipped_tumor = (
            skipped_tumor > 0
            if skipped_tumor is not None
            else np.zeros(skipped_target.shape, bool)
        )
        D.gen_val_void(
            skipped_tumor,
            (skipped_target > 0).astype(np.float32),
            void_rng,
        )

    def infer_gated(inputs: torch.Tensor) -> torch.Tensor:
        direct = torch.tanh(gated(inputs))
        flipped = torch.flip(
            torch.tanh(gated(torch.flip(inputs, dims=[2]))), dims=[2]
        )
        return 0.5 * (direct + flipped)

    def infer_spade(inputs: torch.Tensor) -> torch.Tensor:
        image = inputs[:, :2]
        labels = inputs[:, 2].long().clamp(0, S2.K - 1)
        condition = F.one_hot(labels, S2.K).permute(0, 4, 1, 2, 3).float()
        return torch.tanh(spade(image, condition))

    def infer_concat(inputs: torch.Tensor) -> torch.Tensor:
        direct = torch.tanh(anatomy_concat(inputs))
        flipped = torch.flip(
            torch.tanh(anatomy_concat(torch.flip(inputs, dims=[2]))), dims=[2]
        )
        return 0.5 * (direct + flipped)

    rows: list[dict[str, object]] = []
    for index, (case_dir, synthseg_path) in enumerate(validation, 1):
        case_id = Path(case_dir).name
        target = D._load(case_dir, "-t1n")
        tumor = D._load(case_dir, "-mask-unhealthy")
        tumor = (tumor > 0) if tumor is not None else np.zeros(target.shape, bool)
        brain = (target > 0).astype(np.float32)
        structure = S2.remap(nib.load(synthseg_path).get_fdata()).astype(np.int64)
        healthy = D.gen_val_void(tumor, brain, void_rng)

        normalized, (lower, upper) = D.norm_case(target, "percentile")
        voided = normalized.copy()
        voided[healthy] = 0.0
        mirrored = np.ascontiguousarray(np.flip(structure, axis=0))
        completed_structure = structure.copy()
        completed_structure[healthy] = np.where(
            mirrored[healthy] != 0,
            mirrored[healthy],
            atlas_foreground[healthy],
        )
        mirrored_image = np.ascontiguousarray(np.flip(voided, axis=0))
        reference_intensity = S2R.build_ref(
            structure,
            completed_structure,
            normalized,
            healthy,
            brain,
        ).astype(np.float32)

        fill = torch.from_numpy(healthy.astype(np.float32))[None, None].to(device)
        voided_pm1 = torch.from_numpy(voided * 2.0 - 1.0)[None, None].float().to(device)
        voided_01 = torch.from_numpy(voided)[None, None].float().to(device)
        structure_tensor = (
            torch.from_numpy(completed_structure.astype(np.float32))[None, None].to(device)
        )
        mirrored_tensor = (
            torch.from_numpy(mirrored_image)[None, None].float().to(device)
        )
        reference_tensor = (
            torch.from_numpy(reference_intensity)[None, None].float().to(device)
        )

        gated_prediction = sliding_window_inference(
            torch.cat((voided_pm1, fill), dim=1),
            (128, 128, 96),
            4,
            infer_gated,
            overlap=0.25,
            mode="gaussian",
        )
        gated_prediction = (
            (gated_prediction * fill + voided_pm1 * (1.0 - fill) + 1.0) / 2.0
        )[0, 0].clamp(0, 1).cpu().numpy()

        spade_prediction = sliding_window_inference(
            torch.cat((voided_01, fill, structure_tensor), dim=1),
            (128, 128, 96),
            4,
            infer_spade,
            overlap=0.25,
            mode="gaussian",
        )
        spade_prediction = (
            spade_prediction * fill + voided_01 * (1.0 - fill)
        )[0, 0].clamp(0, 1).cpu().numpy()

        concat_prediction = sliding_window_inference(
            torch.cat(
                (voided_01, fill, mirrored_tensor, reference_tensor), dim=1
            ),
            (128, 128, 96),
            4,
            infer_concat,
            overlap=0.25,
            mode="gaussian",
        )
        concat_prediction = (
            concat_prediction * fill + voided_01 * (1.0 - fill)
        )[0, 0].clamp(0, 1).cpu().numpy()

        scale = upper - lower
        target_raw = normalized * scale + lower
        voided_raw = voided * scale + lower

        model_rows: dict[str, dict[str, float]] = {}
        for name, prediction in (
            ("mask_gated", gated_prediction),
            ("anatomy_concat", concat_prediction),
            ("fine_spade", spade_prediction),
        ):
            metrics = generate_metrics(
                prediction=torch.from_numpy((prediction * scale + lower)[None]).float(),
                target=torch.from_numpy(target_raw[None]).float(),
                normalization_tensor=torch.from_numpy(voided_raw[None]).float(),
                mask=torch.from_numpy(healthy[None]),
            )
            model_rows[name] = {metric: float(metrics[metric]) for metric in METRICS}

        rows.append(
            {
                "case": case_id,
                "healthy_voxels": int(healthy.sum()),
                "models": model_rows,
            }
        )
        print(
            f"[{index}/{len(validation)}] {case_id} "
            f"gated={model_rows['mask_gated']['ssim']:.4f} "
            f"concat={model_rows['anatomy_concat']['ssim']:.4f} "
            f"spade={model_rows['fine_spade']['ssim']:.4f}",
            flush=True,
        )

    summary = {
        model: {metric: summarize(rows, model, metric) for metric in METRICS}
        for model in ("mask_gated", "anatomy_concat", "fine_spade")
    }
    summary["anatomy_concat_minus_mask_gated"] = {
        metric: summary["anatomy_concat"][metric] - summary["mask_gated"][metric]
        for metric in METRICS
    }
    summary["fine_spade_minus_mask_gated"] = {
        metric: summary["fine_spade"][metric] - summary["mask_gated"][metric]
        for metric in METRICS
    }
    return {
        "schema": "brats_input_level_spade_screen_v1",
        "scope": "development-stage matched full-volume comparison",
        "definition": {
            "mask_gated": "voided T1 and binary fill mask; left-right flip TTA",
            "anatomy_concat": "voided T1, fill mask, contralateral T1, and a class-conditioned reference-intensity map concatenated at the input; left-right flip TTA",
            "fine_spade": "voided T1 and fill mask with completed 32-class parcellation injected by SPADE",
            "completed_parcellation": "observed SynthSeg outside the void; contralateral labels inside, with population-atlas fallback",
            "split": "seed-0 10% historical development split",
            "void_seed": 7,
            "metric_region": "generated healthy void",
            "validation_total": len(complete_validation),
            "selection_start": args.start,
        },
        "n_cases": len(rows),
        "gated_checkpoint": str(gated_path),
        "gated_checkpoint_sha256": file_sha256(gated_path),
        "concat_checkpoint": str(concat_path),
        "concat_checkpoint_sha256": file_sha256(concat_path),
        "spade_checkpoint": str(spade_path),
        "spade_checkpoint_sha256": file_sha256(spade_path),
        "summary": summary,
        "cases": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gated-checkpoint", required=True)
    parser.add_argument("--concat-checkpoint", required=True)
    parser.add_argument("--spade-checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True), flush=True)
    print(f"[done] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
