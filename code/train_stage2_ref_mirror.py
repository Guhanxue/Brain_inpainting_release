#!/usr/bin/env python
"""Stage-2 ref + MIRROR-IMAGE conditioning (DCE-like sharp source) + gradient loss (the proposed DCE insight).
The mean-ref is low-pass -> pins coarse structure but leaves high-freq texture undetermined -> blur.
Fix: feed the contralateral MIRROR IMAGE (flip of the voided image) as a full-resolution INPUT channel,
so the model TRANSFORMS a real source (like DCE) instead of hallucinating -> sharp high-freq. A gradient
L1 loss now has genuine high-frequency signal to lock onto (helps MSE, our weakest metric).
  enc = [voided, mask, mirror]   cond = ref (SPADE)   loss = L1 + SSIM + w_grad*gradL1   (no adversarial)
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
import train_stage1_v4 as V4
import models_gated as MG                        # GatedUNet (gated conditioning path)
import train_stage2_ref as R                     # build_ref, ATLAS_FG (read-only import)
from monai.losses import SSIMLoss

K = S2.K
ATLAS_FG = R.ATLAS_FG
ssim = SSIMLoss(spatial_dims=3, data_range=1.0)


class Stage2DataRefMirror(Dataset):
    def __init__(self, cases, crop=(128, 128, 96), seed=0, augment=False, challenge_mask=False, healthy_void=False, geom_aug=False):
        self.cases, self.crop, self.rng, self.augment, self.challenge_mask, self.healthy_void = cases, crop, np.random.default_rng(seed), augment, challenge_mask, healthy_void
        self.geom_aug = geom_aug                                                 # winner's lever: full 0-360 axial rotation on raw arrays

    def __len__(self):
        return len(self.cases)

    def _cvoid(self, cdir, brain):                                              # CHALLENGE's real -mask (+ morph jitter for variety)
        m = D._load(cdir, "-mask") > 0
        if self.augment:
            from scipy.ndimage import binary_dilation, binary_erosion
            k = int(self.rng.integers(-3, 6))
            if k > 0: m = binary_dilation(m, iterations=k)
            elif k < 0: m = binary_erosion(m, iterations=-k)
            m = m & (brain > 0.5)
        return m

    def _hvoid(self, cdir, brain, tumor):                                       # HEALTHY void: VARIED location + size each epoch (not always the same region)
        from scipy.ndimage import binary_dilation
        healthy = (brain > 0.5) & (~tumor)
        if not self.augment:                                                    # val: raw -mask-healthy (board-representative)
            return (D._load(cdir, "-mask-healthy") > 0) & healthy
        if self.rng.random() < 0.5:                                             # (a) real -mask-healthy location, dilated LARGE
            m = D._load(cdir, "-mask-healthy") > 0
            k = int(self.rng.integers(0, 20)) if self.rng.random() < 0.75 else 0
            if k: m = binary_dilation(m, iterations=k)
            return m & healthy
        idx = np.argwhere(healthy)                                              # (b) irregular blob at a RANDOM healthy location
        if len(idx) < 200: return (D._load(cdir, "-mask-healthy") > 0) & healthy
        c = idx[self.rng.integers(len(idx))]; r = int(self.rng.integers(7, 30)); Z, Y, X = healthy.shape; b = r + 6
        z0, z1 = max(0, c[0] - b), min(Z, c[0] + b); y0, y1 = max(0, c[1] - b), min(Y, c[1] + b); x0, x1 = max(0, c[2] - b), min(X, c[2] + b)
        zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
        blob = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) <= r * r
        if self.rng.random() < 0.6:                                            # irregular boundary (validation voids aren't spheres)
            blob = binary_dilation(blob, iterations=int(self.rng.integers(1, 5))) & (blob | (self.rng.random(blob.shape) < 0.5))
        void = np.zeros_like(healthy); void[z0:z1, y0:y1, x0:x1] = blob
        return void & healthy

    def _intensity_aug(self, x, m):
        r = self.rng
        if r.random() < 0.5:
            x = np.where(m, np.clip(x, 0, 1) ** r.uniform(0.7, 1.4), x)
        if r.random() < 0.4:
            x = np.where(m, np.clip(x * r.uniform(0.9, 1.1) + r.uniform(-0.05, 0.05), 0, 1), x)
        if r.random() < 0.3:
            from scipy.ndimage import zoom
            sm = r.uniform(-0.3, 0.3, (5, 5, 5)).astype(np.float32)
            f = zoom(sm, [x.shape[k] / 5 for k in range(3)], order=3)[:x.shape[0], :x.shape[1], :x.shape[2]]
            if f.shape != x.shape:
                f = np.pad(f, [(0, x.shape[k] - f.shape[k]) for k in range(3)], mode="edge")
            x = np.where(m, np.clip(x * np.exp(f), 0, 1), x)
        if r.random() < 0.3:
            x = np.where(m, np.clip(x + r.normal(0, r.uniform(0.01, 0.03), x.shape), 0, 1), x)
        return x.astype(np.float32)

    def _spatial_aug(self, v):
        if self.rng.random() < 0.4:
            from scipy.ndimage import rotate
            ang = self.rng.uniform(-8, 8)
            for k, o in [("vt1", 1), ("gt", 1), ("cond", 1), ("mirror", 1), ("fill", 0), ("healthy", 0), ("struct", 0)]:
                v[k] = rotate(v[k], ang, axes=(0, 1), reshape=False, order=o, mode="constant", cval=0).astype(np.float32)
        return v

    def __getitem__(self, i):
        cdir, sp = self.cases[i]
        t1n = D._load(cdir, "-t1n")
        tumor = D._load(cdir, "-mask-unhealthy"); tumor = (tumor > 0) if tumor is not None else np.zeros(t1n.shape, bool)
        brain = (t1n > 0).astype(np.float32)
        struct = S2.remap(nib.load(sp).get_fdata()).astype(np.int64)
        if self.augment and self.rng.random() < 0.5:
            t1n = np.ascontiguousarray(np.flip(t1n, 0)); struct = np.ascontiguousarray(np.flip(struct, 0))
            tumor = np.ascontiguousarray(np.flip(tumor, 0)); brain = np.ascontiguousarray(np.flip(brain, 0))
        if self.augment and self.geom_aug:                                       # winner's dominant lever: full 0-360 axial rotation
            from scipy.ndimage import rotate as _rot
            ang = float(self.rng.uniform(0, 360)); R0 = dict(axes=(0, 1), reshape=False, mode="constant", cval=0)
            t1n = _rot(t1n, ang, order=1, **R0); struct = _rot(struct, ang, order=0, **R0)
            tumor = _rot(tumor.astype(np.float32), ang, order=0, **R0) > 0.5; brain = _rot(brain, ang, order=0, **R0)
        x01, scale = D.norm_case(t1n, "percentile")
        if self.augment and not self.geom_aug:                                   # intensity aug HURTS -> off for clean geometric run
            x01 = self._intensity_aug(x01, brain > 0.5)
        if self.healthy_void: void = self._hvoid(cdir, brain, tumor)            # dilated -mask-healthy (large), tumor visible
        elif self.challenge_mask: void = self._cvoid(cdir, brain)
        else: void = D.gen_val_void(tumor, brain, self.rng)
        voided = x01.copy(); voided[void] = 0.0
        mirror_img = np.ascontiguousarray(np.flip(voided, 0))                    # DCE-like source: contralateral image
        mstruct = np.ascontiguousarray(np.flip(struct, 0))
        combo = struct.copy(); combo[void] = np.where(mstruct[void] != 0, mstruct[void], ATLAS_FG[void])
        ref = R.build_ref(struct, combo, x01, void, brain)
        v = {"vt1": voided, "gt": x01, "fill": void.astype(np.float32), "healthy": void.astype(np.float32),
             "cond": ref, "mirror": mirror_img.astype(np.float32), "struct": struct.astype(np.float32)}
        v = D.crop_center_on_mask(v, void, self.crop)
        if self.augment and not self.geom_aug:                                   # geom_aug already rotated the full volume (this ±8 rots the crop -> border-in)
            v = self._spatial_aug(v)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return {"vt1": to(v["vt1"]).float()[None], "gt": to(v["gt"]).float()[None],
                "fill": to(v["fill"]).float()[None], "healthy": to(v["healthy"] > 0)[None],
                "cond": to(v["cond"]).float()[None], "mirror": to(v["mirror"]).float()[None],
                "struct": to(v["struct"]).long()[None],                          # 32-cls parcellation labels (for seg-consistency loss)
                "plo": torch.tensor(float(scale[0])), "phi": torch.tensor(float(scale[1]))}


def grad_l1(pred, gt):                                                           # 1st-order structure: gradient (edge) L1
    l = 0.0
    for ax in (2, 3, 4):
        l = l + (torch.diff(pred, dim=ax) - torch.diff(gt, dim=ax)).abs().mean()
    return l / 3.0


def laplace_l1(pred, gt):                                                        # 2nd-order structure: 3D Laplacian (ridge/curvature) L1
    def lap(x):
        o = torch.zeros_like(x)
        for ax in (2, 3, 4):
            o = o + torch.roll(x, 1, ax) + torch.roll(x, -1, ax) - 2 * x         # 6-neighbour discrete Laplacian
        return o
    return (lap(pred) - lap(gt)).abs().mean()                                    # context cancels -> focuses on void + seam


def forward_fill(model, b, dev):
    vt1 = b["vt1"].to(dev); fill = b["fill"].to(dev); cond = b["cond"].to(dev); mir = b["mirror"].to(dev)
    if isinstance(model, MG.GatedCrossAttnUNet):
        out = torch.tanh(model(torch.cat([vt1, fill], 1), torch.cat([fill, cond, mir], 1)))   # query=[voided,mask]; CROSS-ATTEND cond=[mask,ref,mirror]
    elif isinstance(model, MG.GatedUNet):
        out = torch.tanh(model(torch.cat([vt1, fill, mir, cond], 1)))            # GATED: ref+mirror as gated inputs (model gates them)
    else:
        out = torch.tanh(model(torch.cat([vt1, fill, mir], 1), cond))            # SPADE: enc=[voided,mask,mirror], ref modulates
    return out * fill + vt1 * (1 - fill)


@torch.no_grad()
def evaluate(model, va, dev):
    from inpainting.challenge_metrics_2023 import generate_metrics
    model.eval(); ss = []
    for b in va:
        pred = forward_fill(model, b, dev)
        for j in range(pred.shape[0]):
            plo = float(b["plo"][j]); phi = float(b["phi"][j]); de = lambda t: (t[j].detach().cpu()) * (phi - plo) + plo
            o = generate_metrics(prediction=de(pred), target=de(b["gt"]), normalization_tensor=de(b["vt1"]), mask=(b["healthy"][j] > 0).cpu())
            ss.append(o["ssim"])
    model.train(); return float(np.mean(ss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/path/to/brats_inpaint/runs/stage2_ref_mirror")
    ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--w_grad", type=float, default=0.5)
    ap.add_argument("--w_lap", type=float, default=0.0)                           # 2nd-order (Laplacian) structure weight; opt-in
    ap.add_argument("--augment", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gated", action="store_true")                             # ref+mirror via gated encoder (not SPADE)
    ap.add_argument("--fold", type=int, default=0)                              # 10%-val window for multi-fold ensemble
    ap.add_argument("--challenge_mask", action="store_true")                    # train/eval on the REAL challenge -mask (not gen_val_void)
    ap.add_argument("--healthy_void", action="store_true")                      # train on dilated -mask-healthy (LARGE healthy voids, tumor visible)
    ap.add_argument("--big", action="store_true")                               # ~2x wider GatedUNet (capacity experiment)
    ap.add_argument("--geom_aug", action="store_true")                          # winner's lever: 0-360 axial rotation + flip, intensity aug OFF
    ap.add_argument("--seg_ckpt", type=str, default="")                          # frozen segmenter path -> seg-consistency loss
    ap.add_argument("--w_seg", type=float, default=0.0)                          # seg-consistency loss weight; opt-in
    ap.add_argument("--xattn", action="store_true")                              # CROSS-ATTENTION conditioning: mask/ref queried (not concat)
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    CH = (48, 96, 192, 384, 512) if args.big else (32, 64, 128, 256, 320)               # --big = ~2x wider (capacity exp)
    if args.xattn:                                                               # cross-attention conditioning: img=[voided,mask], cond=[mask,ref,mirror]
        model = MG.GatedCrossAttnUNet(img_in=2, cond_in=3, ch=CH).to(dev)
    else:
        model = (MG.GatedUNet(4, 1, ch=CH) if args.gated else V4.GatedSpadeUNet(3, 1, 1)).to(dev)   # gated: [voided,mask,mirror,ref]
    segS, seg_ce = None, None                                                    # seg-consistency loss: frozen S(fill)[void] vs struct[void]
    if args.seg_ckpt and args.w_seg > 0:
        from train_seg_helper import build_seg
        segS = build_seg(dev); segS.load_state_dict(torch.load(args.seg_ckpt, map_location=dev)["model"]); segS.eval()
        for p in segS.parameters(): p.requires_grad_(False)                      # frozen: gradient flows THROUGH S into the fill, S not updated
        seg_ce = torch.nn.CrossEntropyLoss(); print(f"[seg-loss] frozen S {args.seg_ckpt} w_seg={args.w_seg}", flush=True)
    cases = S2.list_cases(); rng = np.random.default_rng(0); rng.shuffle(cases)
    nval = max(1, int(len(cases) * 0.1)); lo = (args.fold * nval) % len(cases); hi = lo + nval
    val_cases, train_cases = cases[lo:hi], cases[:lo] + cases[hi:]                # fold selects 10%-val window
    if args.smoke: train_cases, val_cases, args.epochs, args.workers = cases[:4], cases[4:6], 1, 0
    tr = DataLoader(Stage2DataRefMirror(train_cases, seed=1, augment=args.augment, challenge_mask=args.challenge_mask, healthy_void=args.healthy_void, geom_aug=args.geom_aug), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    va = DataLoader(Stage2DataRefMirror(val_cases, seed=2, augment=False, challenge_mask=args.challenge_mask, healthy_void=args.healthy_void), batch_size=1, num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[setup] dev={dev} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M ref+MIRROR cond, gradL1 w={args.w_grad} augment={args.augment} smoke={args.smoke}", flush=True)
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
            gt_d = b["gt"].to(dev)
            base, l1, ss_ = S2.loss_fn(pred, gt_d, b["healthy"].to(dev), ssim)     # MAE-on-mask + SSIM-whole (winner recipe)
            gl = grad_l1(pred, gt_d)                                               # 1st-order structure
            lap = laplace_l1(pred, gt_d) if args.w_lap > 0 else torch.zeros((), device=dev)   # 2nd-order structure
            if segS is not None:                                                  # seg-consistency: fill must segment as true parcellation
                m = b["fill"].to(dev)[:, 0] > 0.5                                  # void voxels (B,Z,Y,X)
                seg_l = seg_ce(segS(pred).permute(0, 2, 3, 4, 1)[m], b["struct"].to(dev)[:, 0][m]) if m.any() else pred.new_zeros(())
            else:
                seg_l = pred.new_zeros(())
            loss = base + args.w_grad * gl + args.w_lap * lap + args.w_seg * seg_l
            opt.zero_grad(); loss.backward(); opt.step()
            if args.smoke or it % 50 == 0:
                print(f"  ep{ep} it{it} loss={float(loss):.4f} l1={float(l1):.4f} ss={float(ss_):.4f} grad={float(gl):.4f} lap={float(lap):.4f} seg={float(seg_l):.4f}", flush=True)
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
