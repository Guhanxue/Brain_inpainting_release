#!/usr/bin/env python
"""Stage-1 v4 — realistic structure completion.
  * GATED-conv encoder: mask drives a learned gate (mask-as-attention, not a passive channel).
  * SPADE decoder: atlas + contralateral priors MODULATE features at every level (semantic
    modulation, not concatenation) — the structure-conditioning analog of gating.
  * ADVERSARIAL label-map loss: a 3D PatchGAN judges "does this parcellation look real?" —
    defeats the CE/Dice mode-averaging that makes coarse patches instead of crisp folding.
Loss_G = CE + Dice(all classes) + bg-hole penalty + w_adv*adv.  (the proposed gating+modulation idea.)
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D
import train_stage1_v2 as S1V2
from models_gated import GatedConv3d
K = S1V2.K


class SPADE3d(nn.Module):
    def __init__(self, fc, cc, use_norm=True):
        super().__init__()
        self.norm = nn.InstanceNorm3d(fc, affine=False) if use_norm else None   # use_norm=False -> FiLM-style, intensity-preserving
        self.sh = nn.Sequential(nn.Conv3d(cc, 64, 3, 1, 1), nn.ReLU(inplace=True))
        self.g = nn.Conv3d(64, fc, 3, 1, 1)
        self.b = nn.Conv3d(64, fc, 3, 1, 1)

    def forward(self, x, cond):
        a = self.sh(F.interpolate(cond, size=x.shape[2:], mode="nearest"))
        h = self.norm(x) if self.norm is not None else x
        return h * (1 + self.g(a)) + self.b(a)


class SpadeGated(nn.Module):
    def __init__(self, i, o, cc, use_norm=True):
        super().__init__()
        self.conv = GatedConv3d(i, o)
        self.spade = SPADE3d(o, cc, use_norm)

    def forward(self, x, cond):
        return F.leaky_relu(self.spade(self.conv(x), cond), 0.2, inplace=True)


class GatedSpadeUNet(nn.Module):
    def __init__(self, enc_in, cond_ch, out_ch, ch=(32, 64, 128, 256, 320), use_norm=True):
        super().__init__()
        self.e0 = nn.Sequential(GatedConv3d(enc_in, ch[0]), GatedConv3d(ch[0], ch[0]))
        self.e = nn.ModuleList(nn.Sequential(GatedConv3d(ch[i], ch[i + 1], s=2), GatedConv3d(ch[i + 1], ch[i + 1])) for i in range(4))
        self.d = nn.ModuleList(SpadeGated(ch[i + 1] + ch[i], ch[i], cond_ch, use_norm) for i in range(4))
        self.out = nn.Conv3d(ch[0], out_ch, 1)

    def forward(self, x, cond):
        s0 = self.e0(x); s1 = self.e[0](s0); s2 = self.e[1](s1); s3 = self.e[2](s2); b = self.e[3](s3)
        skips = [s0, s1, s2, s3]; x = b
        for i in reversed(range(4)):
            x = F.interpolate(x, size=skips[i].shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([x, skips[i]], 1)
            x = self.d[i](x, cond)
        return self.out(x)


class PatchD(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        def blk(i, o, s, n=True):
            L = [nn.Conv3d(i, o, 4, s, 1)]
            if n: L.append(nn.InstanceNorm3d(o))
            L.append(nn.LeakyReLU(0.2, True)); return L
        self.net = nn.Sequential(*blk(in_ch, 32, 2, False), *blk(32, 64, 2), *blk(64, 128, 2),
                                 *blk(128, 256, 1), nn.Conv3d(256, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x)


def make_io(b, dev):
    vt1 = b["vt1"].to(dev); fill = b["fill"].to(dev); struct = b["struct"].to(dev)
    contra = b["contra"].to(dev); atlas = b["atlas"].to(dev)
    oh = F.one_hot(struct.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float() * (1 - fill)
    coh = F.one_hot(contra.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()
    enc_in = torch.cat([vt1, fill, oh], 1)              # 2+K
    cond = torch.cat([atlas, coh], 1)                   # 2K  (SPADE modulation)
    return enc_in, cond, struct, vt1


def gen_loss(logits, struct, healthy):
    tgt = struct.clone(); tgt[~healthy[:, 0]] = -100
    ce = F.cross_entropy(logits, tgt, ignore_index=-100)
    hm = healthy[:, 0].float(); hm5 = hm[:, None]
    prob = F.softmax(logits, 1)
    oh = F.one_hot(struct.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()
    inter = (prob * oh * hm5).sum((0, 2, 3, 4)); denom = ((prob + oh) * hm5).sum((0, 2, 3, 4))
    dice = (1 - (2 * inter + 1) / (denom + 1)).mean()
    bv = (struct != 0).float() * hm
    bg_hole = (prob[:, 0] * bv).sum() / (bv.sum() + 1.0)
    return ce + dice + bg_hole, prob


@torch.no_grad()
def evaluate(model, loader, dev, max_b=None):
    model.eval(); dices = []
    for bi, b in enumerate(loader):
        enc_in, cond, struct, _ = make_io(b, dev)
        pred = model(enc_in, cond).argmax(1); h = b["healthy"][:, 0].to(dev)
        for cls in range(1, K):
            p = (pred == cls) & h; g = (struct == cls) & h
            if g.sum() > 0: dices.append((2 * (p & g).sum() / (p.sum() + g.sum() + 1e-6)).item())
        if max_b and bi + 1 >= max_b: break
    model.train(); return float(np.mean(dices)) if dices else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/path/to/brats_inpaint/runs/stage1_v4")
    ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--w_adv", type=float, default=0.1)
    ap.add_argument("--val_every", type=int, default=5); ap.add_argument("--augment", action="store_true")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    cases = S1V2.list_cases(); rng = np.random.default_rng(0); rng.shuffle(cases)
    nval = max(1, int(len(cases) * 0.1)); val_cases, train_cases = cases[:nval], cases[nval:]
    if args.smoke: train_cases, val_cases, args.epochs, args.workers = cases[:4], cases[4:6], 1, 0
    tr = DataLoader(S1V2.Stage1DataV2(train_cases, args.augment, seed=1), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    va = DataLoader(S1V2.Stage1DataV2(val_cases, False, seed=2), batch_size=1, num_workers=args.workers)
    G = GatedSpadeUNet(2 + K, 2 * K, K).to(dev); Dnet = PatchD(K + 1).to(dev)
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(Dnet.parameters(), lr=args.lr, betas=(0.5, 0.999))
    print(f"[setup] dev={dev} G={sum(p.numel() for p in G.parameters())/1e6:.1f}M D={sum(p.numel() for p in Dnet.parameters())/1e6:.1f}M w_adv={args.w_adv} smoke={args.smoke}", flush=True)
    best = -1.0
    for ep in range(args.epochs):
        G.train(); Dnet.train(); t0 = time.time()
        for it, b in enumerate(tr):
            enc_in, cond, struct, vt1 = make_io(b, dev); healthy = b["healthy"].to(dev)
            fill = b["fill"].to(dev)
            logits = G(enc_in, cond); g_l, prob = gen_loss(logits, struct, healthy)
            oh_real = F.one_hot(struct.clamp(0, K - 1), K).permute(0, 4, 1, 2, 3).float()
            # COMPOSITE fake: real GT structure OUTSIDE the void + model's HARD fill INSIDE. real & fake differ
            # ONLY in the void, so D judges exactly "is the filled anatomy realistic & consistent" (the proposed point).
            fake = oh_real * (1 - fill) + F.gumbel_softmax(logits, tau=1.0, hard=True, dim=1) * fill
            # D step (LSGAN)
            d_real = Dnet(torch.cat([oh_real, vt1], 1)); d_fake = Dnet(torch.cat([fake.detach(), vt1], 1))
            lossD = 0.5 * ((d_real - 1) ** 2).mean() + 0.5 * (d_fake ** 2).mean()
            optD.zero_grad(); lossD.backward(); optD.step()
            # G step
            adv = ((Dnet(torch.cat([fake, vt1], 1)) - 1) ** 2).mean()
            lossG = g_l + args.w_adv * adv
            if not torch.isfinite(lossG): print(f"  ep{ep} it{it} non-finite skip", flush=True); continue
            optG.zero_grad(); lossG.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); optG.step()
            if args.smoke or it % 50 == 0:
                print(f"  ep{ep} it{it} G={float(g_l):.4f} adv={float(adv):.4f} D={float(lossD):.4f}", flush=True)
            if args.smoke and it >= 1: break
        if args.smoke or ep % args.val_every == 0 or ep == args.epochs - 1:
            d = evaluate(G, va, dev, max_b=(2 if args.smoke else None))
            print(f"[ep{ep}] {time.time()-t0:.0f}s val structDice={d:.4f} (best {best:.4f})", flush=True)
            if d > best: best = d; torch.save({"model": G.state_dict(), "ep": ep, "dice": d}, os.path.join(args.out, "best.pt"))
            json.dump({"ep": ep, "dice": d}, open(os.path.join(args.out, "last.json"), "w"))
        else:
            print(f"[ep{ep}] {time.time()-t0:.0f}s (train only)", flush=True)
    print(f"DONE best_structDice={best:.4f}")


if __name__ == "__main__":
    main()
