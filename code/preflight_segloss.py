"""Pre-flight gate for the large-void seg-consistency loss.

Question this answers, before any training is launched:

  Does the frozen July-8 seg_helper still produce a valid parcellation when it
  is fed through the NEW pipeline's PM1 contract instead of the [0,1]
  percentile contract it was trained on?

If it does not, the seg-consistency loss is meaningless and must not be wired
in. Nothing here trains anything; it only measures.

It also reports the healthy-void size distribution used to pick the
"large void" threshold for gating the loss.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from monai.networks.nets import UNet

sys.path.insert(0, str(Path(__file__).resolve().parent))
import winner_repro_data as D

ASEG = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28,
        41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60]
LAB2IDX = {lab: i for i, lab in enumerate(ASEG)}
NCLS = len(ASEG)

DATA = "/path/to/brats_inpaint/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Training"
STRUCT = "/path/to/brats_inpaint/structure_gt"
MASKS = "/path/to/brats_inpaint/winner_masks_v3"
SEG_CKPT = "/path/to/brats_eval/segloss_largevoid_20260724/assets/seg_helper_best.pt"
OUT = "/path/to/brats_eval/segloss_largevoid_20260724/preflight/preflight_report.json"

N_CASES = 8


def build_seg(device):
    return UNet(spatial_dims=3, in_channels=1, out_channels=NCLS,
                channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2),
                num_res_units=2).to(device)


def remap(seg):
    out = np.zeros(seg.shape, np.int64)
    for lab, idx in LAB2IDX.items():
        if lab:
            out[seg == lab] = idx
    return out


def percentile_bounds(volume):
    """Exactly the seg_helper's training normalization bounds (dataset.py:52-55)."""
    x = volume.copy()
    x[x < 0] = 0
    nz = x[x > 0]
    p_lo, p_hi = (np.percentile(nz, [0.5, 99.5]) if nz.size else (0.0, 1.0))
    p_hi = max(p_hi, p_lo + 1e-6)
    return float(p_lo), float(p_hi)


def percentile_norm(volume, p_lo, p_hi):
    x = volume.copy()
    x[x < 0] = 0
    return np.clip((x - p_lo) / (p_hi - p_lo), 0, 1).astype(np.float32)


def pm1_to_x01(pm1, scale, p_lo, p_hi):
    """The differentiable bridge the training loss would use.

    PM1 -> raw intensity -> percentile [0,1]. scale/p_lo/p_hi are per-case
    constants w.r.t. the prediction, so this is affine + clamp.
    """
    raw = ((pm1 + 1.0) * 0.5) * scale
    return np.clip((raw - p_lo) / (p_hi - p_lo), 0, 1).astype(np.float32)


@torch.no_grad()
def segment(model, x01, device):
    tensor = torch.from_numpy(x01).float()[None, None].to(device)
    logits = model(tensor)
    return logits.argmax(dim=1)[0].cpu().numpy().astype(np.int64)


def dice_per_class(pred, gt, restrict=None):
    """Mean Dice over foreground classes present in gt."""
    if restrict is not None:
        pred = pred[restrict]
        gt = gt[restrict]
    scores = {}
    for idx in range(1, NCLS):
        g = gt == idx
        if not g.any():
            continue
        p = pred == idx
        denom = p.sum() + g.sum()
        scores[ASEG[idx]] = float(2.0 * (p & g).sum() / denom) if denom else float("nan")
    values = [v for v in scores.values() if not np.isnan(v)]
    return (float(np.mean(values)) if values else float("nan")), scores


def main():
    device = torch.device("cpu")
    model = build_seg(device)
    state = torch.load(SEG_CKPT, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    print(f"[setup] seg_helper loaded, params={sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    cases = D.list_cases(DATA)
    folds = D.patient_grouped_folds(cases, folds=5, seed=2026)
    heldout = folds[1]
    print(f"[setup] fold-1 held-out cases: {len(heldout)}", flush=True)

    report = {"cases": [], "void_sizes": {}}

    # ---- void size distribution over the whole fold (cheap, mask files only)
    healthy_voxels = []
    for case in heldout:
        archive = D.mask_archive_path(MASKS, case)
        if not archive.is_file():
            continue
        for mask_index in range(D.MASKS_PER_CASE):
            healthy_voxels.append(int(D.load_mask_archive(archive, mask_index).sum()))
    if healthy_voxels:
        arr = np.asarray(healthy_voxels, dtype=np.float64)
        report["void_sizes"] = {
            "n_samples": int(arr.size),
            "min": float(arr.min()), "p10": float(np.percentile(arr, 10)),
            "p25": float(np.percentile(arr, 25)), "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)), "p90": float(np.percentile(arr, 90)),
            "max": float(arr.max()), "mean": float(arr.mean()),
            "frac_ge_45k": float((arr >= 45000).mean()),
        }
        print("[void sizes]", json.dumps(report["void_sizes"], indent=2), flush=True)

    # ---- segmenter validity under native vs bridged normalization
    for case in heldout[:N_CASES]:
        cid = D.case_id(case)
        struct_path = Path(STRUCT) / f"{cid}-synthseg.nii.gz"
        if not struct_path.is_file():
            print(f"[skip] no synthseg for {cid}", flush=True)
            continue

        gt_raw = D.load_volume(case, "t1n")
        voided_raw = D.load_volume(case, "t1n-voided")
        struct = remap(nib.load(str(struct_path)).get_fdata())
        fill = D.load_volume(case, "mask") > 0
        healthy = D.load_volume(case, "mask-healthy") > 0

        # normalization constants come from the VOIDED volume, matching both the
        # training contract and the official scorer's normalization_tensor.
        p_lo, p_hi = percentile_bounds(voided_raw)
        _, scale = D.max_normalize(voided_raw)
        gt_pm1, _ = D.max_normalize(gt_raw, scale=scale)

        native = percentile_norm(gt_raw, p_lo, p_hi)          # segmenter's own contract
        bridged = pm1_to_x01(gt_pm1, scale, p_lo, p_hi)       # what the loss would feed
        max_abs_diff = float(np.abs(native - bridged).max())

        entry = {"case": cid, "bridge_max_abs_diff": max_abs_diff,
                 "scale": float(scale), "p_lo": p_lo, "p_hi": p_hi,
                 "healthy_voxels": int(healthy.sum()), "fill_voxels": int(fill.sum())}

        brain = gt_raw > 0

        # 128x128x96 crop = the segmenter's OWN training regime. This is the
        # anchor: if Dice here is far below the reported 0.69, the checkpoint
        # itself is unusable and nothing downstream matters.
        slices128 = D.centered_crop_slices(fill, crop=(128, 128, 96))
        pred128_native = segment(model, np.ascontiguousarray(native[slices128]), device)
        pred128_bridge = segment(model, np.ascontiguousarray(bridged[slices128]), device)
        entry["dice_crop128_native"], _ = dice_per_class(pred128_native, struct[slices128], brain[slices128])
        entry["dice_crop128_bridge"], _ = dice_per_class(pred128_bridge, struct[slices128], brain[slices128])
        entry["argmax_agreement_128"] = float((pred128_native == pred128_bridge)[brain[slices128]].mean())

        # the 208x208x144 training crop, which is the regime the loss actually sees
        slices = D.centered_crop_slices(fill)
        crop_native = np.ascontiguousarray(native[slices])
        crop_bridge = np.ascontiguousarray(bridged[slices])
        struct_crop = struct[slices]
        brain_crop = brain[slices]
        pred_crop_native = segment(model, crop_native, device)
        pred_crop_bridge = segment(model, crop_bridge, device)
        entry["dice_crop208_native"], _ = dice_per_class(pred_crop_native, struct_crop, brain_crop)
        entry["dice_crop208_bridge"], _ = dice_per_class(pred_crop_bridge, struct_crop, brain_crop)

        # Dice restricted to the healthy void, i.e. exactly where the loss acts
        healthy_crop = healthy[slices]
        if healthy_crop.any():
            entry["dice_void_bridge"], _ = dice_per_class(pred_crop_bridge, struct_crop, healthy_crop)
        else:
            entry["dice_void_bridge"] = float("nan")

        report["cases"].append(entry)
        print(f"[case] {json.dumps(entry)}", flush=True)

    if report["cases"]:
        for key in ("dice_crop128_native", "dice_crop128_bridge", "dice_crop208_native",
                    "dice_crop208_bridge", "dice_void_bridge", "argmax_agreement_128",
                    "bridge_max_abs_diff"):
            values = [c[key] for c in report["cases"] if not np.isnan(c.get(key, float("nan")))]
            report[f"mean_{key}"] = float(np.mean(values)) if values else float("nan")

    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print("[summary]", json.dumps({k: v for k, v in report.items() if k.startswith("mean_")}, indent=2), flush=True)
    print(f"[done] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
