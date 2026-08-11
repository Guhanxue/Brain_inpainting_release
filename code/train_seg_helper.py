#!/usr/bin/env python
"""Frozen differentiable 3D segmenter S: t1n[0,1] -> 32-class SynthSeg parcellation.
Used later as a SEGMENTATION-CONSISTENCY loss on the inpainting fill (force fill to segment
as the true structure -> anti-blur, structural correctness). Trained WITH rotation aug so it
handles geom_aug fills. Save best.pt (by val Dice)."""
import os, sys, time, argparse
import numpy as np
import torch
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import rotate as _rot
from monai.networks.nets import UNet
from monai.networks.utils import one_hot
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D
import train_stage2_struct as S2

CROP = (128, 128, 96); NCLS = 32


class SegData(Dataset):
    def __init__(self, cases, seed=0, augment=False):
        self.cases = cases; self.rng = np.random.default_rng(seed); self.augment = augment

    def __len__(self): return len(self.cases)

    def __getitem__(self, i):
        cdir, sp = self.cases[i]
        t1n = D._load(cdir, "-t1n"); x01, _ = D.norm_case(t1n, "percentile")
        struct = S2.remap(nib.load(sp).get_fdata()).astype(np.int64); brain = (t1n > 0)
        if self.augment:
            if self.rng.random() < 0.5:
                x01 = np.ascontiguousarray(np.flip(x01, 0)); struct = np.ascontiguousarray(np.flip(struct, 0)); brain = np.ascontiguousarray(np.flip(brain, 0))
            ang = float(self.rng.uniform(0, 360)); R0 = dict(axes=(0, 1), reshape=False, mode="constant", cval=0)
            x01 = _rot(x01, ang, order=1, **R0); struct = _rot(struct, ang, order=0, **R0); brain = _rot(brain.astype(np.float32), ang, order=0, **R0) > 0.5
        idx = np.argwhere(brain); c = idx[self.rng.integers(len(idx))] if len(idx) else np.array([s // 2 for s in x01.shape])
        sl = []; pads = []
        for k, cr in enumerate(CROP):
            lo = int(c[k] - cr // 2); hi = lo + cr; plo = max(0, -lo); phi = max(0, hi - x01.shape[k]); lo = max(0, lo); hi = min(x01.shape[k], hi)
            sl.append(slice(lo, hi)); pads.append((plo, phi))
        xc = np.pad(x01[tuple(sl)], pads, mode="constant"); lc = np.pad(struct[tuple(sl)], pads, mode="constant")
        return torch.from_numpy(np.ascontiguousarray(xc)).float()[None], torch.from_numpy(np.ascontiguousarray(lc)).long()


def build_seg(dev):
    return UNet(spatial_dims=3, in_channels=1, out_channels=NCLS, channels=(32, 64, 128, 256, 320),
                strides=(2, 2, 2, 2), num_res_units=2).to(dev)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = "cuda"; torch.backends.cudnn.benchmark = True
    model = build_seg(dev)
    cases = S2.list_cases(); rng = np.random.default_rng(0); rng.shuffle(cases); nval = max(1, int(len(cases) * 0.1)); val, tr = cases[:nval], cases[nval:]
    if a.smoke: tr, val, a.epochs, a.workers = cases[:4], cases[4:6], 1, 0
    tl = DataLoader(SegData(tr, seed=1, augment=True), batch_size=2, shuffle=True, num_workers=a.workers, drop_last=True)
    vl = DataLoader(SegData(val, seed=2, augment=False), batch_size=1, num_workers=a.workers)
    lossf = DiceCELoss(to_onehot_y=True, softmax=True); opt = torch.optim.Adam(model.parameters(), 1e-3); dm = DiceMetric(include_background=False, reduction="mean")
    best = -1.0; start = 0; latest = os.path.join(a.out, "latest.pt")
    if os.path.exists(latest) and not a.smoke:
        ck = torch.load(latest, map_location=dev); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start, best = ck["ep"] + 1, ck["best"]; print(f"[resume] ep{start} best={best:.4f}", flush=True)
    print(f"[setup] seg UNet 1->{NCLS} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M cases tr={len(tr)} val={len(val)}", flush=True)
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time()
        for it, (x, y) in enumerate(tl):
            x, y = x.to(dev), y.to(dev); loss = lossf(model(x), y[:, None])
            opt.zero_grad(); loss.backward(); opt.step()
            if a.smoke or it % 50 == 0: print(f"  ep{ep} it{it} loss={float(loss):.4f}", flush=True)
            if a.smoke and it >= 1: break
        model.eval(); dm.reset()
        with torch.no_grad():
            for x, y in vl:
                p = model(x.to(dev)).argmax(1, keepdim=True)
                dm(one_hot(p, NCLS), one_hot(y[:, None].to(dev), NCLS))
        d = float(dm.aggregate().item()); dm.reset()
        print(f"[ep{ep}] {time.time()-t0:.0f}s val Dice={d:.4f} (best {best:.4f})", flush=True)
        if d > best: best = d; torch.save({"model": model.state_dict(), "ep": ep, "dice": d}, os.path.join(a.out, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ep": ep, "best": best}, latest)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
