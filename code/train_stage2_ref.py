#!/usr/bin/env python
"""Stage-2 with a SINGLE-CHANNEL intensity REFERENCE condition (the proposed design).
Condition = per-structure MEAN-intensity map: each anatomical structure painted with its mean
intensity (averaged over the case's healthy tissue), the void filled via the mirror+atlas labels.
Fed as ONE SPADE condition channel (not K one-hot labels) so the model is handed the *expected
intensity per region* -- exactly the conditional mean SSIM rewards. No adversarial. Loss = L1+SSIM.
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
import train_stage1_v4 as V4
from monai.losses import SSIMLoss

K = S2.K
ATLAS = np.load(S1V2.ATLAS); ATLAS_FG = (ATLAS[1:].argmax(0) + 1).astype(np.int64)
ssim = SSIMLoss(spatial_dims=3, data_range=1.0)


def loss_msl2(pred, gt, healthy, ssimfn, w_l2=3.0, scales=3):
    """L1 + w_l2*L2 + multi-scale SSIM (masked to the void). L2 targets MSE (our weak metric);
    MS-SSIM matches structure across scales. No texture terms (would hurt MSE)."""
    m = healthy.float(); denom = m.sum() + 1.0
    l1 = (F.l1_loss(pred, gt, reduction="none") * m).sum() / denom
    l2 = (F.mse_loss(pred, gt, reduction="none") * m).sum() / denom
    ms = 0.0; p, g = pred, gt
    for s in range(scales):
        ms = ms + ssimfn(p, g)
        if s < scales - 1:
            p = F.avg_pool3d(p, 2); g = F.avg_pool3d(g, 2)
    ms = ms / scales
    return l1 + w_l2 * l2 + ms, l1, ms


def build_ref(struct, combo, x01, void, brain):
    """Per-structure mean-intensity reference map (bincount over healthy tissue)."""
    healthy = (~void) & (brain > 0.5)
    sh = np.where(healthy, struct, 0).astype(np.int64).clip(0, K - 1)
    sums = np.bincount(sh.ravel(), weights=x01.ravel(), minlength=K)[:K]
    cnts = np.bincount(sh.ravel(), minlength=K)[:K]
    gmean = float(x01[healthy].mean()) if healthy.any() else 0.0
    mu = np.full(K, gmean, dtype=np.float32); nz = cnts > 0
    mu[nz] = (sums[nz] / cnts[nz]).astype(np.float32); mu[0] = 0.0
    ref = mu[combo.clip(0, K - 1)]; ref[brain <= 0.5] = 0.0
    return ref.astype(np.float32)


class Stage2DataRef(Dataset):
    def __init__(self, cases, crop=(128, 128, 96), seed=0, augment=False):
        self.cases, self.crop, self.rng, self.augment = cases, crop, np.random.default_rng(seed), augment

    def __len__(self):
        return len(self.cases)

    def _intensity_aug(self, x, m):
        r = self.rng
        if r.random() < 0.5:                                                    # gamma
            x = np.where(m, np.clip(x, 0, 1) ** r.uniform(0.7, 1.4), x)
        if r.random() < 0.4:                                                    # brightness/contrast
            x = np.where(m, np.clip(x * r.uniform(0.9, 1.1) + r.uniform(-0.05, 0.05), 0, 1), x)
        if r.random() < 0.3:                                                    # smooth multiplicative bias field
            from scipy.ndimage import zoom
            sm = r.uniform(-0.3, 0.3, (5, 5, 5)).astype(np.float32)
            f = zoom(sm, [x.shape[k] / 5 for k in range(3)], order=3)
            f = f[:x.shape[0], :x.shape[1], :x.shape[2]]
            if f.shape != x.shape:
                f = np.pad(f, [(0, x.shape[k] - f.shape[k]) for k in range(3)], mode="edge")
            x = np.where(m, np.clip(x * np.exp(f), 0, 1), x)
        if r.random() < 0.3:                                                    # gaussian noise
            x = np.where(m, np.clip(x + r.normal(0, r.uniform(0.01, 0.03), x.shape), 0, 1), x)
        return x.astype(np.float32)

    def _spatial_aug(self, v):
        if self.rng.random() < 0.4:                                            # mild in-plane rotation
            from scipy.ndimage import rotate
            ang = self.rng.uniform(-8, 8)
            for k, o in [("vt1", 1), ("gt", 1), ("cond", 1), ("fill", 0), ("healthy", 0)]:
                v[k] = rotate(v[k], ang, axes=(0, 1), reshape=False, order=o, mode="constant", cval=0).astype(np.float32)
        return v

    def __getitem__(self, i):
        cdir, sp = self.cases[i]
        t1n = D._load(cdir, "-t1n")
        tumor = D._load(cdir, "-mask-unhealthy"); tumor = (tumor > 0) if tumor is not None else np.zeros(t1n.shape, bool)
        brain = (t1n > 0).astype(np.float32)
        struct = S2.remap(nib.load(sp).get_fdata()).astype(np.int64)
        if self.augment and self.rng.random() < 0.5:                            # L-R flip (whole case)
            t1n = np.ascontiguousarray(np.flip(t1n, 0)); struct = np.ascontiguousarray(np.flip(struct, 0))
            tumor = np.ascontiguousarray(np.flip(tumor, 0)); brain = np.ascontiguousarray(np.flip(brain, 0))
        x01, scale = D.norm_case(t1n, "percentile")
        if self.augment:
            x01 = self._intensity_aug(x01, brain > 0.5)                         # aug BEFORE ref so ref matches
        void = D.gen_val_void(tumor, brain, self.rng)
        voided = x01.copy(); voided[void] = 0.0
        mirror = np.ascontiguousarray(np.flip(struct, 0))
        combo = struct.copy(); combo[void] = np.where(mirror[void] != 0, mirror[void], ATLAS_FG[void])
        ref = build_ref(struct, combo, x01, void, brain)
        v = {"vt1": voided, "gt": x01, "fill": void.astype(np.float32),
             "healthy": void.astype(np.float32), "cond": ref}
        v = D.crop_center_on_mask(v, void, self.crop)
        if self.augment:
            v = self._spatial_aug(v)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return {"vt1": to(v["vt1"]).float()[None], "gt": to(v["gt"]).float()[None],
                "fill": to(v["fill"]).float()[None], "healthy": to(v["healthy"] > 0)[None],
                "cond": to(v["cond"]).float()[None],
                "plo": torch.tensor(float(scale[0])), "phi": torch.tensor(float(scale[1]))}


def forward_fill(model, b, dev):
    vt1 = b["vt1"].to(dev); fill = b["fill"].to(dev); cond = b["cond"].to(dev)   # cond = 1-ch ref intensity
    out = torch.tanh(model(torch.cat([vt1, fill], 1), cond))
    return out * fill + vt1 * (1 - fill)


@torch.no_grad()
def evaluate(model, va, dev):
    from inpainting.challenge_metrics_2023 import generate_metrics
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
    ap.add_argument("--out", default="/path/to/brats_inpaint/runs/stage2_ref")
    ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--spade_no_in", action="store_true")                     # drop SPADE InstanceNorm (intensity-preserving)
    ap.add_argument("--loss_msl2", action="store_true"); ap.add_argument("--w_l2", type=float, default=3.0)  # L1+L2+MS-SSIM
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    model = V4.GatedSpadeUNet(2, 1, 1, use_norm=not args.spade_no_in).to(dev)   # cond_ch=1 ref; no_in drops InstanceNorm
    cases = S2.list_cases(); rng = np.random.default_rng(0); rng.shuffle(cases)
    nval = max(1, int(len(cases) * 0.1)); val_cases, train_cases = cases[:nval], cases[nval:]
    if args.smoke: train_cases, val_cases, args.epochs, args.workers = cases[:4], cases[4:6], 1, 0
    tr = DataLoader(Stage2DataRef(train_cases, seed=1, augment=args.augment), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    va = DataLoader(Stage2DataRef(val_cases, seed=2, augment=False), batch_size=1, num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[setup] dev={dev} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"single-ch REF-intensity SPADE cond, no-adv augment={args.augment} smoke={args.smoke}", flush=True)
    start_ep, best = 0, -1.0
    latest = os.path.join(args.out, "latest.pt"); bestpt = os.path.join(args.out, "best.pt")
    if os.path.exists(latest) and not args.smoke:                              # full resume (requeue-safe)
        ck = torch.load(latest, map_location=dev); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep, best = ck["ep"] + 1, ck["best"]; print(f"[resume] ep{start_ep} best={best:.4f}", flush=True)
    elif os.path.exists(bestpt) and not args.smoke:                           # no latest -> at least don't clobber best.pt
        best = float(torch.load(bestpt, map_location="cpu").get("ssim", -1.0)); print(f"[preserve] best.pt ssim={best:.4f}", flush=True)
    for ep in range(start_ep, args.epochs):
        model.train(); t0 = time.time()
        for it, b in enumerate(tr):
            pred = forward_fill(model, b, dev)
            gt_d = b["gt"].to(dev); hh_d = b["healthy"].to(dev)
            loss, l1, ss_ = (loss_msl2(pred, gt_d, hh_d, ssim, args.w_l2) if args.loss_msl2 else S2.loss_fn(pred, gt_d, hh_d, ssim))
            opt.zero_grad(); loss.backward(); opt.step()
            if args.smoke or it % 50 == 0:
                print(f"  ep{ep} it{it} loss={float(loss):.4f} l1={float(l1):.4f} ss={float(ss_):.4f}", flush=True)
            if args.smoke and it >= 1: break
        if args.smoke or ep % args.val_every == 0 or ep == args.epochs - 1:
            s = evaluate(model, va, dev)
            print(f"[ep{ep}] {time.time()-t0:.0f}s val SSIM={s:.4f} (best {best:.4f})", flush=True)
            if s > best: best = s; torch.save({"model": model.state_dict(), "ep": ep, "ssim": s}, os.path.join(args.out, "best.pt"))
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ep": ep, "best": best}, latest)   # requeue-safe
            json.dump({"ep": ep, "ssim": s}, open(os.path.join(args.out, "last.json"), "w"))
    print(f"DONE best_SSIM={best:.4f}")


if __name__ == "__main__":
    main()
