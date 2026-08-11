#!/usr/bin/env python
"""Structure as a GATED/SPADE PRIOR (the proposed point) -- do NOT concatenate the structure as an
input channel. GatedSpadeUNet: gated encoder on [voided, mask] ONLY; the MIRROR+ATLAS combo
structure conditions via SPADE (spatially-adaptive modulation at every decoder layer); output
= inpainted image. Large voids. Tests whether the structure helps when fed as a modulation
prior instead of a diluted input channel (the combo Stage-2 used concatenation and lost to plain).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_stage2_combo as C        # Stage2DataCombo (large voids + combo structure)
import train_stage1_v4 as V4          # GatedSpadeUNet
import train_stage2_struct as S2      # loss_fn, K, list_cases
from monai.losses import SSIMLoss
from inpainting.challenge_metrics_2023 import generate_metrics

K = S2.K
ssim = SSIMLoss(spatial_dims=3, data_range=1.0)


def forward_fill(model, b, dev):
    vt1 = b["vt1"].to(dev); fill = b["fill"].to(dev)
    cond = F.one_hot(b["cond"].to(dev).clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()
    out = torch.tanh(model(torch.cat([vt1, fill], 1), cond))   # structure via SPADE cond, NOT concatenated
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
    ap.add_argument("--out", default="/path/to/brats_inpaint/runs/stage2_spade_lv")
    ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    model = V4.GatedSpadeUNet(2, K, 1).to(dev)                 # enc=[voided,mask], cond=structure(SPADE), out=image
    cases = S2.list_cases(); rng = np.random.default_rng(0); rng.shuffle(cases)
    nval = max(1, int(len(cases) * 0.1)); val_cases, train_cases = cases[:nval], cases[nval:]
    if args.smoke: train_cases, val_cases, args.epochs, args.workers = cases[:4], cases[4:6], 1, 0
    tr = DataLoader(C.Stage2DataCombo(train_cases, seed=1), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    va = DataLoader(C.Stage2DataCombo(val_cases, seed=2), batch_size=1, num_workers=args.workers)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[setup] dev={dev} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"GatedSpade Stage-2 (structure=SPADE prior, NOT input) LARGE-voids smoke={args.smoke}", flush=True)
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
