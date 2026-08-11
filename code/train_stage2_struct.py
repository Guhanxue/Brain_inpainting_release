#!/usr/bin/env python
"""
train_stage2_struct.py -- Stage-2 STRUCTURE-GUIDED image inpainter for S²-Inpaint.

= the control U-Net + K structure channels conditioning. Trains on the SynthSeg
GT structure (teacher structure), but DEGRADES the void's structure on the GPU
(blur/twist/noise) so it's robust to Stage-1's lower-quality output at inference
(exposure-bias correction). Tumor structure -> unknown(zeroed); surrounding kept clean.

Conditioning (per region, matching inference):
  * outside fill           -> CLEAN SynthSeg structure (SynthSeg on tumor brain is clean there)
  * healthy void (scored)  -> DEGRADED real structure   (mimics Stage-1 prediction)
  * tumor                  -> zeroed/unknown             (Stage-1 fills it at infer; unscored)
Loss = L1 on mask-healthy + (1-SSIM). Val = official generate_metrics on healthy void.

Run (smoke): python train_stage2_struct.py --smoke
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D
import nibabel as nib
from monai.networks.nets import UNet
from monai.losses import SSIMLoss
from inpainting.challenge_metrics_2023 import generate_metrics

DATA = "/path/to/brats_inpaint/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Training"
STRUCT = "/path/to/brats_inpaint/structure_gt"
ASEG = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28,
        41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60]
LAB2IDX = {lab: i for i, lab in enumerate(ASEG)}
K = len(ASEG)


def remap(seg):
    out = np.zeros(seg.shape, np.int64)
    for lab, i in LAB2IDX.items():
        if lab:
            out[seg == lab] = i
    return out


def list_cases():
    out = []
    for p in sorted(glob.glob(os.path.join(DATA, "*", "*-t1n.nii.gz"))):
        cid = os.path.basename(p).replace("-t1n.nii.gz", "")
        sp = os.path.join(STRUCT, cid + "-synthseg.nii.gz")
        if os.path.exists(sp):
            out.append((os.path.dirname(p), sp))
    return out


class Stage2Data(Dataset):
    def __init__(self, cases, augment, crop=(128, 128, 96), seed=0):
        self.cases, self.augment, self.crop = cases, augment, crop
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        cdir, sp = self.cases[i]
        t1n = D._load(cdir, "-t1n")
        tumor = D._load(cdir, "-mask-unhealthy")
        tumor = (tumor > 0) if tumor is not None else np.zeros(t1n.shape, bool)
        brain = (t1n > 0).astype(np.float32)
        struct = remap(nib.load(sp).get_fdata())
        prov = D._load(cdir, "-mask-healthy")
        void = (prov > 0) if (not self.augment and prov is not None) else D.gen_healthy_mask(tumor, brain, self.rng)
        fill = void                                    # void_tumor=False: ONLY the supervised (tumor-sized) void is
        x01, scale = D.norm_case(t1n, "percentile")    # blacked; tumor VISIBLE. PERCENTILE[0.5,99.5] scale (robust to
        voided = x01.copy(); voided[fill] = 0.0        # bright specks + consistent across cases + matches the scorer)
        v = {"vt1": voided, "gt": x01, "fill": fill.astype(np.float32),
             "healthy": void.astype(np.float32), "tumor": tumor.astype(np.float32),
             "struct": struct.astype(np.float32)}
        v = D.crop_center_on_mask(v, void, self.crop)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return {"vt1": to(v["vt1"]).float()[None], "gt": to(v["gt"]).float()[None],
                "fill": to(v["fill"]).float()[None], "healthy": to(v["healthy"] > 0)[None],
                "tumor": to(v["tumor"] > 0)[None], "struct": to(v["struct"].astype(np.int64)),
                "plo": torch.tensor(float(scale[0])), "phi": torch.tensor(float(scale[1]))}


def build_model():
    return UNet(spatial_dims=3, in_channels=2 + K, out_channels=1,
                channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2), num_res_units=2)


def degrade_struct(oh):
    """GPU structure degradation -> mimic Stage-1 quality. blur + elastic twist + dropout."""
    B, _, X, Y, Z = oh.shape; dev = oh.device
    if torch.rand(1).item() < 0.7:                                   # blur / coarsen
        sf = 0.4 + 0.3 * torch.rand(1).item()
        oh = F.interpolate(oh, scale_factor=sf, mode="trilinear", align_corners=False, recompute_scale_factor=False)
        oh = F.interpolate(oh, size=(X, Y, Z), mode="trilinear", align_corners=False)
    if torch.rand(1).item() < 0.7:                                   # elastic twist
        disp = torch.randn(B, 3, 8, 8, 8, device=dev) * (0.02 + 0.04 * torch.rand(1).item())
        disp = F.interpolate(disp, size=(X, Y, Z), mode="trilinear", align_corners=False)
        theta = torch.eye(3, 4, device=dev)[None].repeat(B, 1, 1)
        grid = F.affine_grid(theta, (B, 1, X, Y, Z), align_corners=False) + disp.permute(0, 2, 3, 4, 1)
        oh = F.grid_sample(oh, grid, mode="bilinear", align_corners=False, padding_mode="border")
    if torch.rand(1).item() < 0.7:                                   # voxel dropout (label noise)
        keep = (torch.rand(B, 1, X, Y, Z, device=dev) > (0.05 + 0.15 * torch.rand(1).item())).float()
        oh = oh * keep
    return oh


def make_cond(b, dev, degrade):
    """Structure conditioning: clean SynthSeg OUTSIDE the void, DEGRADED across the
    WHOLE void (healthy + tumor). Matches inference, where Stage-1 fills structure
    over the entire mask. (FIX: previously zeroed the tumor -> at validation Stage-2
    saw structure where it was trained to see zeros -> OOD -> saturated bright.)"""
    struct = b["struct"].to(dev)
    oh = F.one_hot(struct.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()
    fill = b["fill"].to(dev).float()
    if degrade:
        deg = degrade_struct(oh)
        oh = oh * (1 - fill) + deg * fill                           # degrade across the whole void
    return oh


def forward_fill(model, b, dev, degrade):
    vt1 = b["vt1"].to(dev); fill = b["fill"].to(dev)
    cond = make_cond(b, dev, degrade)
    out = torch.tanh(model(torch.cat([vt1, fill, cond], 1)))
    return out * fill + vt1 * (1 - fill)


def loss_fn(pred, gt, healthy, ssim):
    m = healthy > 0
    l1 = torch.abs(pred[m] - gt[m]).mean() if m.any() else torch.abs(pred - gt).mean()
    ss = ssim((pred + 1) / 2, (gt + 1) / 2)
    return l1 + ss, float(l1.detach()), float(ss.detach())


@torch.no_grad()
def evaluate(model, loader, dev, max_b=None):
    model.eval(); acc = {"ssim": [], "psnr_01": [], "mse": []}
    for bi, b in enumerate(loader):
        pred = forward_fill(model, b, dev, degrade=True)             # val with degraded struct ~ inference
        for j in range(pred.shape[0]):
            plo = float(b["plo"][j]); phi = float(b["phi"][j])
            deo = lambda t: ((t[j].detach().cpu() + 1) / 2) * (phi - plo) + plo    # -> original intensity
            out = generate_metrics(prediction=deo(pred), target=deo(b["gt"]),
                                   normalization_tensor=deo(b["vt1"]), mask=(b["healthy"][j] > 0).cpu())
            acc["ssim"].append(out["ssim"]); acc["psnr_01"].append(out["psnr_01"]); acc["mse"].append(out["mse"])
        if max_b and bi + 1 >= max_b:
            break
    model.train()
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/path/to/brats_inpaint/runs/stage2_struct")
    ap.add_argument("--resume", default="", help="load weights from ckpt before training (fine-tune)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    cases = list_cases()
    rng = np.random.default_rng(0); rng.shuffle(cases)
    nval = max(1, int(len(cases) * 0.1)); val_cases, train_cases = cases[:nval], cases[nval:]
    if args.smoke:
        train_cases, val_cases, args.epochs, args.workers = cases[:4], cases[4:6], 1, 0
    tr = DataLoader(Stage2Data(train_cases, args.augment, seed=1), batch_size=args.batch,
                    shuffle=True, num_workers=args.workers, drop_last=True)
    va = DataLoader(Stage2Data(val_cases, False, seed=2), batch_size=1, num_workers=args.workers)
    model = build_model().to(dev)
    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=dev)["model"])
        print(f"[resume] loaded {args.resume} (fine-tune with fixed conditioning)", flush=True)
    ssim = SSIMLoss(spatial_dims=3, data_range=1.0).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[setup] dev={dev} in_ch={2+K} train={len(train_cases)} val={len(val_cases)} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M smoke={args.smoke}", flush=True)

    best = -1.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time()
        for it, b in enumerate(tr):
            opt.zero_grad()
            pred = forward_fill(model, b, dev, degrade=True)
            loss, l1, ss = loss_fn(pred, b["gt"].to(dev), b["healthy"].to(dev), ssim)
            if not torch.isfinite(loss):
                print(f"  ep{ep} it{it} non-finite -> skip", flush=True); continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if args.smoke or it % 50 == 0:
                print(f"  ep{ep} it{it} loss={float(loss.detach()):.4f} L1={l1:.4f} SSIMloss={ss:.4f}", flush=True)
            if args.smoke and it >= 1:
                break
        if args.smoke or ep % args.val_every == 0 or ep == args.epochs - 1:
            m = evaluate(model, va, dev, max_b=(2 if args.smoke else None))
            print(f"[ep{ep}] {time.time()-t0:.0f}s  val SSIM={m['ssim']:.4f} PSNR01={m['psnr_01']:.3f} "
                  f"MSE={m['mse']:.5f}  (best {best:.3f})", flush=True)
            if m["psnr_01"] > best:
                best = m["psnr_01"]; torch.save({"model": model.state_dict(), "ep": ep, "val": m}, os.path.join(args.out, "best.pt"))
            json.dump({"ep": ep, "val": m}, open(os.path.join(args.out, "last.json"), "w"))
        else:
            print(f"[ep{ep}] {time.time()-t0:.0f}s (train only)", flush=True)
    print(f"DONE best_val_PSNR01={best:.3f}")


if __name__ == "__main__":
    main()
