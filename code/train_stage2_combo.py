#!/usr/bin/env python
"""Combo-conditioned Stage-2 on LARGE voids (the proposed design).
Stage-1 = the deterministic MIRROR+ATLAS combo (best structure: mirror gives realism, atlas
fills the gaps). Stage-2 inpaints the image conditioned on that combo. Trained on
validation-scale large voids so it's not OOD. The honest structure-first test at the right
scale. Mirror is computed on the FULL volume (flip about image center ~ mid-sagittal for
SRI24-centered BraTS) THEN cropped. Reuses train_stage2_struct's build_model/loss_fn verbatim.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D
import train_stage2_struct as S2
import train_stage1_v2 as S1V2
from monai.losses import SSIMLoss
from inpainting.challenge_metrics_2023 import generate_metrics

K = S2.K
ATLAS = np.load(S1V2.ATLAS)                                   # [K,240,240,155]
ATLAS_FG = (ATLAS[1:].argmax(0) + 1).astype(np.int64)        # atlas FG argmax, precomputed once
ssim = SSIMLoss(spatial_dims=3, data_range=1.0)


class Stage2DataCombo(Dataset):
    """Large voids; condition = the MIRROR+ATLAS combo structure (computed full-volume, cropped)."""
    def __init__(self, cases, crop=(128, 128, 96), seed=0):
        self.cases, self.crop, self.rng = cases, crop, np.random.default_rng(seed)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        cdir, sp = self.cases[i]
        t1n = D._load(cdir, "-t1n")
        tumor = D._load(cdir, "-mask-unhealthy"); tumor = (tumor > 0) if tumor is not None else np.zeros(t1n.shape, bool)
        brain = (t1n > 0).astype(np.float32)
        struct = S2.remap(nib.load(sp).get_fdata())
        void = D.gen_val_void(tumor, brain, self.rng)              # VALIDATION-SHAPED voids (was gen_large_void ellipsoids)
        x01, scale = D.norm_case(t1n, "percentile")
        voided = x01.copy(); voided[void] = 0.0
        mirror = np.ascontiguousarray(np.flip(struct, 0))                       # full-volume contralateral
        combo = struct.copy()
        combo[void] = np.where(mirror[void] != 0, mirror[void], ATLAS_FG[void])  # mirror, atlas-fill gaps
        v = {"vt1": voided, "gt": x01, "fill": void.astype(np.float32),
             "healthy": void.astype(np.float32), "cond": combo.astype(np.float32)}
        v = D.crop_center_on_mask(v, void, self.crop)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return {"vt1": to(v["vt1"]).float()[None], "gt": to(v["gt"]).float()[None],
                "fill": to(v["fill"]).float()[None], "healthy": to(v["healthy"] > 0)[None],
                "cond": to(v["cond"].astype(np.int64)),
                "plo": torch.tensor(float(scale[0])), "phi": torch.tensor(float(scale[1]))}


def forward_fill(model, b, dev):
    vt1 = b["vt1"].to(dev); fill = b["fill"].to(dev)
    cond = F.one_hot(b["cond"].to(dev).clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()
    out = torch.tanh(model(torch.cat([vt1, fill, cond], 1)))
    return out * fill + vt1 * (1 - fill)


@torch.no_grad()
def evaluate(model, va, dev):
    model.eval(); ss = []
    for b in va:
        pred = forward_fill(model, b, dev)
        for j in range(pred.shape[0]):
            plo = float(b["plo"][j]); phi = float(b["phi"][j])
            de = lambda t: (t[j].detach().cpu()) * (phi - plo) + plo
            o = generate_metrics(prediction=de(pred), target=de(b["gt"]),
                                 normalization_tensor=de(b["vt1"]), mask=(b["healthy"][j] > 0).cpu())
            ss.append(o["ssim"])
    model.train(); return float(np.mean(ss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/path/to/brats_inpaint/runs/stage2_combo_lv")
    ap.add_argument("--init", default="/path/to/brats_inpaint/runs/stage2_pct/best.pt")
    ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    model = S2.build_model().to(dev)
    if os.path.exists(args.init): model.load_state_dict(torch.load(args.init, map_location=dev)["model"]); print(f"[warm] {args.init}", flush=True)
    cases = S2.list_cases(); rng = np.random.default_rng(0); rng.shuffle(cases)
    nval = max(1, int(len(cases) * 0.1)); val_cases, train_cases = cases[:nval], cases[nval:]
    if args.smoke: train_cases, val_cases, args.epochs, args.workers = cases[:4], cases[4:6], 1, 0
    tr = DataLoader(Stage2DataCombo(train_cases, seed=1), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    va = DataLoader(Stage2DataCombo(val_cases, seed=2), batch_size=1, num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[setup] dev={dev} train={len(train_cases)} val={len(val_cases)} LARGE-voids combo-cond smoke={args.smoke}", flush=True)
    best = -1.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time()
        for it, b in enumerate(tr):
            pred = forward_fill(model, b, dev)
            loss, l1, ss_ = S2.loss_fn(pred, b["gt"].to(dev), b["healthy"].to(dev), ssim)
            opt.zero_grad(); loss.backward(); opt.step()
            if args.smoke or it % 50 == 0:
                print(f"  ep{ep} it{it} loss={float(loss):.4f} l1={float(l1):.4f} ss={float(ss_):.4f}", flush=True)
            if args.smoke and it >= 1: break
        if args.smoke or ep % args.val_every == 0 or ep == args.epochs - 1:
            s = evaluate(model, va, dev)
            print(f"[ep{ep}] {time.time()-t0:.0f}s val SSIM={s:.4f} (best {best:.4f})", flush=True)
            if s > best: best = s; torch.save({"model": model.state_dict(), "ep": ep, "ssim": s}, os.path.join(args.out, "best.pt"))
            json.dump({"ep": ep, "ssim": s}, open(os.path.join(args.out, "last.json"), "w"))
    print(f"DONE best_SSIM={best:.4f}")


if __name__ == "__main__":
    main()
