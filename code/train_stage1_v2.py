#!/usr/bin/env python
"""
train_stage1_v2.py -- Stage-1 structure inpainter UPGRADED with priors.

v1 plateaued at structure-Dice ~0.715 (the chain bottleneck). v2 adds two
structural priors (the highest-value lever) + a vectorized remap (~3x faster):
  * ATLAS prior: data-driven population structure prob (mean SynthSeg over 1251,
    SRI24 space) -> "what structure usually is here".
  * CONTRALATERAL prior: mirror of the subject's own structure across the
    mid-sagittal plane -> for unilateral tumors the healthy opposite side.
Same invariant: learn ONLY healthy structure; tumor = ignore; supervise healthy void.

Input (2+3K ch): [voided_T1, fill, struct_onehot(void-zeroed) K, atlas-prob K, contralateral-onehot K].
Run (smoke): python train_stage1_v2.py --smoke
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

DATA = "/path/to/brats_inpaint/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Training"
STRUCT = "/path/to/brats_inpaint/structure_gt"
ATLAS = "/path/to/brats_inpaint/atlas/atlas_prob.npy"   # configure for your environment
ASEG = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28,
        41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60]
K = len(ASEG)
LUT = np.zeros(int(max(ASEG)) + 1, np.int64)
for _i, _l in enumerate(ASEG):
    LUT[_l] = _i


def remap(seg):                                              # vectorized (fast)
    return LUT[seg.astype(np.int64)]


def list_cases():
    out = []
    for p in sorted(glob.glob(os.path.join(DATA, "*", "*-t1n.nii.gz"))):
        cid = os.path.basename(p).replace("-t1n.nii.gz", "")
        sp = os.path.join(STRUCT, cid + "-synthseg.nii.gz")
        if os.path.exists(sp):
            out.append((os.path.dirname(p), sp))
    return out


class Stage1DataV2(Dataset):
    def __init__(self, cases, augment, crop=(128, 128, 96), seed=0):
        self.cases, self.augment, self.crop = cases, augment, crop
        self.rng = np.random.default_rng(seed)
        self.atlas = np.load(ATLAS, mmap_mode="r")           # [K,240,240,155] f16, shared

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
        fill = void                                          # void_tumor=False (only supervised void blacked)
        x01, _ = D.norm_case(t1n, "percentile"); voided = x01.copy(); voided[fill] = 0.0
        contra = np.ascontiguousarray(np.flip(struct, 0))    # contralateral mirror
        sl = D.crop_slice(void, self.crop)

        def cr3(a):
            c = a[sl]; pad = [(0, self.crop[k] - c.shape[k]) for k in range(3)]
            return np.pad(c, pad) if any(p[1] for p in pad) else c

        atlas_c = np.asarray(self.atlas[:, sl[0], sl[1], sl[2]], dtype=np.float32)
        padK = [(0, 0)] + [(0, self.crop[k] - atlas_c.shape[k + 1]) for k in range(3)]
        if any(p[1] for p in padK):
            atlas_c = np.pad(atlas_c, padK)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return {"vt1": to(cr3(voided)).float()[None], "fill": to(cr3(fill).astype(np.float32)).float()[None],
                "healthy": to(cr3(void) > 0)[None], "struct": to(cr3(struct).astype(np.int64)),
                "contra": to(cr3(contra).astype(np.int64)), "atlas": to(atlas_c).float()}


def build_model():
    return UNet(spatial_dims=3, in_channels=2 + 3 * K, out_channels=K,
                channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2), num_res_units=2)


def forward(model, b, dev):
    vt1, fill = b["vt1"].to(dev), b["fill"].to(dev)
    struct = b["struct"].to(dev); contra = b["contra"].to(dev); atlas = b["atlas"].to(dev)
    oh = F.one_hot(struct.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float() * (1 - fill)   # surrounding (void zeroed)
    coh = F.one_hot(contra.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()               # contralateral
    inp = torch.cat([vt1, fill, oh, atlas, coh], 1)                                          # 2 + 3K
    return model(inp), struct


def loss_fn(logits, struct, healthy):
    """CE + soft-Dice on the void. Dice weights every class equally -> counters the
    WM/cortex class imbalance that makes pure-CE collapse to a uniform blob."""
    tgt = struct.clone(); tgt[~healthy[:, 0]] = -100
    ce = F.cross_entropy(logits, tgt, ignore_index=-100)
    hm = healthy[:, 0].float()[:, None]                      # [B,1,X,Y,Z] supervise only the void
    prob = F.softmax(logits, 1)
    oh = F.one_hot(struct.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()
    inter = (prob * oh * hm).sum((0, 2, 3, 4))
    denom = ((prob + oh) * hm).sum((0, 2, 3, 4))
    dice = (1 - (2 * inter + 1) / (denom + 1))[1:].mean()    # foreground classes (skip bg)
    return ce + dice


@torch.no_grad()
def evaluate(model, loader, dev, max_b=None):
    model.eval(); dices = []
    for bi, b in enumerate(loader):
        logits, struct = forward(model, b, dev); pred = logits.argmax(1)
        h = b["healthy"][:, 0].to(dev)
        for cls in range(1, K):
            p = (pred == cls) & h; g = (struct == cls) & h
            if g.sum() > 0:
                dices.append((2 * (p & g).sum() / (p.sum() + g.sum() + 1e-6)).item())
        if max_b and bi + 1 >= max_b:
            break
    model.train()
    return float(np.mean(dices)) if dices else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/path/to/brats_inpaint/runs/stage1_v2")
    ap.add_argument("--epochs", type=int, default=150)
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
    tr = DataLoader(Stage1DataV2(train_cases, args.augment, seed=1), batch_size=args.batch,
                    shuffle=True, num_workers=args.workers, drop_last=True)
    va = DataLoader(Stage1DataV2(val_cases, False, seed=2), batch_size=1, num_workers=args.workers)
    model = build_model().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[setup] dev={dev} in_ch={2+3*K} classes={K} train={len(train_cases)} val={len(val_cases)} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M smoke={args.smoke}", flush=True)

    best = -1.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time()
        for it, b in enumerate(tr):
            opt.zero_grad()
            logits, struct = forward(model, b, dev)
            loss = loss_fn(logits, struct, b["healthy"].to(dev))
            if not torch.isfinite(loss):
                print(f"  ep{ep} it{it} non-finite -> skip", flush=True); continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if args.smoke or it % 50 == 0:
                print(f"  ep{ep} it{it} CE={float(loss.detach()):.4f} in={tuple(b['vt1'].shape)} "
                      f"logits={tuple(logits.shape)}", flush=True)
            if args.smoke and it >= 1:
                break
        if args.smoke or ep % args.val_every == 0 or ep == args.epochs - 1:
            d = evaluate(model, va, dev, max_b=(2 if args.smoke else None))
            print(f"[ep{ep}] {time.time()-t0:.0f}s  val structDice={d:.4f}  (best {best:.4f})", flush=True)
            if d > best:
                best = d; torch.save({"model": model.state_dict(), "ep": ep, "dice": d}, os.path.join(args.out, "best.pt"))
            json.dump({"ep": ep, "dice": d}, open(os.path.join(args.out, "last.json"), "w"))
        else:
            print(f"[ep{ep}] {time.time()-t0:.0f}s (train only)", flush=True)
    print(f"DONE best_structDice={best:.4f}")


if __name__ == "__main__":
    main()
