#!/usr/bin/env python
"""Matched full-volume inference for local width-32 and Net2Wider width-64 checkpoints."""

from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

import winner_repro_data as D
import winner_inference_provenance as P
from decoder_phase_correction import correct_decoder_phase
from models_winner import build_winner_model
from train_winner_targeted import BASE_CONTRACT, contract_for_channels, forward_fill


VAL_DEFAULT = "/path/to/brats_inpaint/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Validation"


def inference_cases(root: str) -> list[tuple[str, str, str]]:
    result = []
    for voided_path in sorted(glob.glob(os.path.join(root, "*", "*-t1n-voided.nii.gz"))):
        cid = os.path.basename(voided_path).removesuffix("-t1n-voided.nii.gz")
        mask_path = os.path.join(os.path.dirname(voided_path), f"{cid}-mask.nii.gz")
        if not os.path.isfile(mask_path):
            raise FileNotFoundError(mask_path)
        result.append((cid, voided_path, mask_path))
    return result


def resolve_checkpoints(items: list[str]) -> list[str]:
    resolved = []
    for item in items:
        path = Path(item)
        if path.is_dir():
            top5 = path / "top5.json"
            if top5.is_file():
                with open(top5, encoding="ascii") as handle:
                    entries = json.load(handle)
                if not isinstance(entries, list) or not entries:
                    raise ValueError(f"{top5}: expected a non-empty checkpoint list")
                for index, entry in enumerate(entries):
                    if not isinstance(entry, dict) or "path" not in entry:
                        raise ValueError(f"{top5}: invalid checkpoint entry {index}")
                    resolved.append(P.resolve_top5_checkpoint(path, entry["path"]))
            else:
                resolved.extend(sorted(str(candidate) for candidate in path.glob("checkpoint-e*.pt")))
        else:
            matches = sorted(glob.glob(item))
            resolved.extend(matches if matches else [item])
    if not resolved:
        raise ValueError("no checkpoints resolved")
    unique = []
    seen: set[str] = set()
    for item in resolved:
        canonical = os.path.realpath(item)
        if not os.path.isfile(canonical):
            raise FileNotFoundError(canonical)
        if canonical in seen:
            raise ValueError(f"duplicate resolved checkpoint: {canonical}")
        seen.add(canonical)
        unique.append(canonical)
    return unique


def acquire_run_marker(output: Path) -> Path:
    marker = output / P.RUN_MARKER
    try:
        descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise RuntimeError(f"another inference run may be active: {marker}") from error
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            json.dump({"host": socket.gethostname(), "pid": os.getpid()}, handle, sort_keys=True)
            handle.write("\n")
    except Exception:
        marker.unlink(missing_ok=True)
        raise
    return marker


def prepare_output(output: Path, force: bool, marker: Path) -> Path:
    manifest_path = output / "inference_manifest.json"
    existing = [path for path in output.iterdir() if path != marker]
    if existing and not force:
        names = sorted(path.name for path in existing)
        raise FileExistsError(f"inference output is not clean: {names[:10]}")
    if force:
        manifest_path.unlink(missing_ok=True)
        for path in output.glob("*-t1n-inference.nii.gz"):
            path.unlink()
        for path in output.glob(".*.tmp.nii.gz"):
            path.unlink()
    return manifest_path


def save_nifti_atomic(image: nib.Nifti1Image, path: str | Path) -> None:
    output = Path(path)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.nii.gz")
    try:
        nib.save(image, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def channels_for_contract(contract: object) -> int:
    if contract == BASE_CONTRACT:
        return 32
    if contract == contract_for_channels(64):
        return 64
    raise RuntimeError(f"unsupported checkpoint preprocessing contract: {contract!r}")


def load_models(
    checkpoints: list[str],
    device: torch.device,
) -> tuple[list[torch.nn.Module], list[dict[str, object]], list[dict[str, object]]]:
    models = []
    records = []
    for path in checkpoints:
        checkpoint_sha256 = P.streamed_sha256(path)
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if P.streamed_sha256(path) != checkpoint_sha256:
            raise RuntimeError(f"{path}: checkpoint changed while it was being loaded")
        metadata = checkpoint
        contract = checkpoint.get("contract")
        if checkpoint.get("schema") == "brats_winner_net2wider_checkpoint_v1":
            metadata = checkpoint.get("source_checkpoint_payload_without_model")
            if not isinstance(metadata, dict) or metadata.get("contract") != BASE_CONTRACT:
                raise RuntimeError(f"{path}: malformed Net2Wider source metadata")
            contract = contract_for_channels(64)
        channels = channels_for_contract(contract)
        run_fingerprint = metadata.get("run_fingerprint")
        train_config = metadata.get("train_config")
        if not isinstance(run_fingerprint, str):
            raise RuntimeError(f"{path}: missing run fingerprint")
        if not isinstance(train_config, dict) or not train_config:
            raise RuntimeError(f"{path}: missing training config")
        model = build_winner_model(channels=channels).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        models.append(model)
        records.append(
            {
                "path": os.path.realpath(path),
                "sha256": checkpoint_sha256,
                "run_fingerprint": run_fingerprint,
                "train_config": train_config,
                "contract": contract,
                "base_channels": channels,
            }
        )
        print(f"[model] {path}", flush=True)
    P.validate_checkpoint_records(records, verify_files=True)
    contracts = []
    for record in records:
        contract = record["contract"]
        if contract not in contracts:
            contracts.append(contract)
    return models, records, contracts


@torch.no_grad()
def infer_case(
    models: list[torch.nn.Module],
    voided_path: str,
    mask_path: str,
    device: torch.device,
    phase_config: dict[str, object] | None = None,
) -> tuple[nib.Nifti1Image, dict[str, object] | None]:
    voided_image = nib.load(voided_path)
    raw_voided = voided_image.get_fdata().astype(np.float32)
    full_mask = nib.load(mask_path).get_fdata() > 0
    voided_pm1, scale = D.max_normalize(raw_voided)
    slices = D.centered_crop_slices(full_mask)
    crop_coverage = float(full_mask[slices].sum()) / float(full_mask.sum())
    if crop_coverage < 1.0:
        warnings.warn(f"{Path(mask_path).name}: crop covers {crop_coverage:.6%} of the supplied mask")
    voided = torch.from_numpy(np.ascontiguousarray(voided_pm1[slices]))[None, None].float().to(device)
    fill = torch.from_numpy(np.ascontiguousarray(full_mask[slices].astype(np.float32)))[None, None].to(device)
    predictions = [forward_fill(model, voided, fill)[0, 0].float().cpu().numpy() for model in models]
    prediction = np.mean(predictions, axis=0, dtype=np.float32)
    phase_report = None
    if phase_config is not None:
        prediction, report = correct_decoder_phase(
            prediction,
            full_mask[slices],
            axis=int(phase_config["axis"]),
            period=int(phase_config["period"]),
            strength=float(phase_config["strength"]),
            min_ratio=float(phase_config["min_ratio"]),
        )
        phase_report = report.to_dict()
    prediction_raw = D.max_denormalize(prediction, scale)

    output = raw_voided.copy()
    crop_mask = full_mask[slices]
    output_view = output[slices]
    output_view[crop_mask] = prediction_raw[crop_mask]
    output[slices] = output_view
    if not np.array_equal(output[~full_mask], raw_voided[~full_mask]):
        raise RuntimeError("inference modified voxels outside the supplied mask")
    image = nib.Nifti1Image(output.astype(np.float32), voided_image.affine, voided_image.header)
    return image, phase_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=VAL_DEFAULT)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--phase-correct",
        action="store_true",
        help="suppress material period-8 decoder-phase bias inside the fill mask",
    )
    parser.add_argument("--phase-axis", type=int, default=1, choices=(0, 1, 2))
    parser.add_argument("--phase-period", type=int, default=8)
    parser.add_argument("--phase-strength", type=float, default=1.0)
    parser.add_argument("--phase-min-ratio", type=float, default=0.05)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    marker = acquire_run_marker(output)
    completed = False
    manifest_owned = False
    manifest_path = output / "inference_manifest.json"
    try:
        manifest_path = prepare_output(output, args.force, marker)
        manifest_owned = True
        cases = inference_cases(args.data)
        case_ids = P.require_unique_case_ids((cid for cid, _, _ in cases), "inference inputs")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        checkpoints = resolve_checkpoints(args.checkpoints)
        models, checkpoint_records, checkpoint_contracts = load_models(checkpoints, device)
        phase_config = None
        if args.phase_correct:
            phase_config = {
                "axis": args.phase_axis,
                "period": args.phase_period,
                "strength": args.phase_strength,
                "min_ratio": args.phase_min_ratio,
            }
        inference_contract = {"member_contracts": checkpoint_contracts}
        if phase_config is not None:
            inference_contract["decoder_phase_correction"] = phase_config
        case_records = []
        case_files = {}
        for index, (cid, voided_path, mask_path) in enumerate(cases, 1):
            voided_path = os.path.realpath(voided_path)
            mask_path = os.path.realpath(mask_path)
            output_path = os.path.realpath(output / f"{cid}-t1n-inference.nii.gz")
            voided_sha256 = P.streamed_sha256(voided_path)
            mask_sha256 = P.streamed_sha256(mask_path)
            image, phase_report = infer_case(
                models, voided_path, mask_path, device, phase_config
            )
            save_nifti_atomic(image, output_path)
            if P.streamed_sha256(voided_path) != voided_sha256:
                raise RuntimeError(f"{cid}: voided input changed during inference")
            if P.streamed_sha256(mask_path) != mask_sha256:
                raise RuntimeError(f"{cid}: mask input changed during inference")
            record = {
                "case_id": cid,
                "voided_path": voided_path,
                "voided_sha256": voided_sha256,
                "mask_path": mask_path,
                "mask_sha256": mask_sha256,
                "output_path": output_path,
                "output_sha256": P.streamed_sha256(output_path),
                "decoder_phase_correction": phase_report,
            }
            case_records.append(record)
            case_files[cid] = {
                "voided_path": voided_path,
                "mask_path": mask_path,
                "output_path": output_path,
            }
            if index % 10 == 0 or index == len(cases):
                print(f"[inference] {index}/{len(cases)}", flush=True)
        manifest = {
            "schema": P.MANIFEST_SCHEMA,
            "data_schema": D.SCHEMA,
            "contract": inference_contract,
            "data": os.path.realpath(args.data),
            "case_count": len(cases),
            "case_ids_sha256": P.case_ids_sha256(case_ids),
            "cases": case_records,
            "checkpoint_count": len(checkpoint_records),
            "checkpoints": checkpoint_records,
        }
        P.validate_manifest(
            manifest,
            inference_contract,
            D.SCHEMA,
            case_ids,
            case_files,
            verify_case_files=True,
            verify_checkpoint_files=True,
        )
        P.write_json_atomic(manifest_path, manifest)
        completed = True
        print(f"DONE: {len(cases)} predictions in {output}")
    finally:
        if manifest_owned and not completed:
            manifest_path.unlink(missing_ok=True)
        try:
            marker.unlink()
        except Exception:
            if manifest_owned:
                manifest_path.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    main()
