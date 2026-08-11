#!/usr/bin/env python
"""
dataset.py  --  self-supervised training-pair builder for S²-Inpaint,
ALIGNED to the official BraTS 2026 baseline (dataset3D.py / dataset/include.py).

Verified facts it matches (see notes/SETUP.md §1b / §1c):
  * Train target = a HEALTHY-tissue void; the real tumor is NEVER reconstructed
    (it's only added to the *inference* mask). Loss is computed inside the mask.
  * The provided `-mask-healthy` is ONE pre-generated healthy mask per case
    (baseline samplesPerBrain=1, seed=2023) -> use it directly for ready pairs.
  * Augmentation ("free masking") = paste a tumor-shaped blob on healthy tissue,
    excluding the 5-vox-dilated tumor, >=75% in brain. We mirror+rotate the
    case's own tumor (cheap); a cross-case compartment pool can be added later.
  * Normalization (baseline): clip(<0->0) -> /per-case-max -> [0,1] -> [-1,1].
    void voxels set to 0 in [0,1] (=> -1 after). Tanh head. Store max_v.
    (Scorer uses percentile-[0,1]; we expose norm="percentile" for ablation.)
  * Crop = (128,128,96) centered on the mask, expand->clamp->pad->random_crop.
  * Sample dict keys match the baseline (gt_image / voided_healthy_image /
    healthy_mask / max_v) so baseline code & ours interoperate.

Framework-light (numpy+nibabel) so it runs/tests on the Mac (no torch). A thin
torch Dataset wraps make_training_pair on CHPC.

Self-test:  python dataset.py --root ~/brats_data/sample/...Training... --n 2
"""
import argparse, glob, os
from math import ceil
import numpy as np
import nibabel as nib

try:
    from scipy.ndimage import rotate as _rotate, binary_dilation as _dil, distance_transform_edt as _edt
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

CROP_PIX2PIX = (128, 128, 96)


# ---- IO + normalization (baseline-matched) ---------------------------------
def _load(case, suffix):
    hits = glob.glob(os.path.join(case, f"*{suffix}.nii.gz"))
    return nib.load(hits[0]).get_fdata().astype(np.float32) if hits else None


def norm_case(t1n, mode="max"):
    """Return (x01, scale). 'max' = baseline (clip<0, /max). 'percentile' = scorer-like."""
    x = t1n.copy(); x[x < 0] = 0
    if mode == "max":
        mx = float(x.max()) or 1.0
        return np.clip(x / mx, 0, 1).astype(np.float32), mx
    nz = x[x > 0]
    p_lo, p_hi = (np.percentile(nz, [0.5, 99.5]) if nz.size else (0.0, 1.0))
    p_hi = max(p_hi, p_lo + 1e-6)
    return np.clip((x - p_lo) / (p_hi - p_lo), 0, 1).astype(np.float32), (p_lo, p_hi)


to_pm1 = lambda x: (x * 2 - 1).astype(np.float32)          # [0,1] -> [-1,1]


def _dilate(mask, iters=5):
    if HAVE_SCIPY:
        return _dil(mask, iterations=iters)
    m = mask.copy()
    for _ in range(iters):
        m = (m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1)
               | np.roll(m, -1, 1) | np.roll(m, 1, 2) | np.roll(m, -1, 2))
    return m


# ---- healthy-mask generation (augmentation) --------------------------------
def gen_healthy_mask(tumor, brain, rng, dil=4, max_tries=24, sym=True):
    """TUMOR-SIZED void in HEALTHY tissue. With sym=True (for the contralateral-mirror
    prior): place the void where BOTH it AND its left-right mirror are healthy, so the
    mirror channel is a valid healthy reference in training -- matching inference, where
    the tumor's mirror is the healthy hemisphere. Keep the largest placement (~tumor size)."""
    tb = tumor > 0
    brain_b = brain > 0
    tvox = int(tb.sum())
    if tvox == 0:                                          # no tumor -> a sizeable random blob
        return _rand_ellipsoid(brain_b, np.zeros_like(tb), 8000, rng) & brain_b
    valid = brain_b & (~_dilate(tb, dil))
    if sym:
        valid = valid & np.flip(valid, axis=0)            # void AND its mirror both healthy
    shape = np.flip(tb, axis=0)                            # tumor shape on the contralateral side
    best, best_sz = None, -1
    rng_sh = 24 if sym else 10
    for t in range(max_tries):
        sh = [int(rng.integers(-rng_sh, rng_sh + 1)) for _ in range(3)]
        cand = np.roll(shape, sh, axis=(0, 1, 2)) & valid
        sz = int(cand.sum())
        if sz > best_sz:
            best, best_sz = cand, sz
    if best_sz >= 0.2 * tvox:                              # decent tumor-sized void
        return best
    return _rand_ellipsoid(brain_b, ~valid, max(tvox, 3000), rng) & valid   # fallback ellipsoid in valid region


def gen_large_void(tumor, brain, rng, lo=100000, hi=450000, dil=3, max_tries=30):
    """LARGE void matching the BraTS VALIDATION mask distribution (median ~258k, p10 98k,
    p90 426k = 7-43% of brain). gen_healthy_mask topped out ~133k, so the model never learned
    to fill the huge regions the validation requires. Grows an ellipsoid blob in HEALTHY tissue
    (away from the dilated tumor) to a target size sampled from the validation range."""
    brain_b = brain > 0
    forbid = _dilate(tumor > 0, dil) if (tumor > 0).any() else np.zeros_like(brain_b)
    valid = brain_b & (~forbid)
    if int(valid.sum()) < lo:                              # huge tumor -> relax to whole brain
        valid = brain_b
    idx = np.argwhere(valid)
    if len(idx) == 0:
        return np.zeros_like(brain_b)
    X, Y, Z = brain_b.shape
    target = float(rng.uniform(lo, hi))
    best_box, best_loc, best_d = None, None, 1e18
    for _ in range(max_tries):                            # local-box ellipsoid: no full-volume alloc per try
        c = idx[rng.integers(len(idx))]
        r = (target * 1.25 * 3 / (4 * np.pi)) ** (1.0 / 3.0)
        ax = r * rng.uniform(0.7, 1.3, 3)
        rad = (ax * 1.3).astype(int) + 1
        x0, x1 = max(0, c[0] - rad[0]), min(X, c[0] + rad[0] + 1)
        y0, y1 = max(0, c[1] - rad[1]), min(Y, c[1] + rad[1] + 1)
        z0, z1 = max(0, c[2] - rad[2]), min(Z, c[2] + rad[2] + 1)
        gz, gy, gx = np.ogrid[x0:x1, y0:y1, z0:z1]
        ell = (((gz - c[0]) / ax[0]) ** 2 + ((gy - c[1]) / ax[1]) ** 2 + ((gx - c[2]) / ax[2]) ** 2) <= 1.0
        loc = ell & valid[x0:x1, y0:y1, z0:z1]
        sz = int(loc.sum()); d = abs(sz - target)
        if d < best_d:
            best_box, best_loc, best_d = (x0, x1, y0, y1, z0, z1), loc, d
        if 0.7 * target <= sz <= 1.3 * target:
            break
    blob = np.zeros_like(brain_b)
    if best_loc is not None:
        x0, x1, y0, y1, z0, z1 = best_box
        blob[x0:x1, y0:y1, z0:z1] = best_loc
    return blob


_VAL_SHAPES = None
_VAL_DIR = "/path/to/brats_inpaint/ASNR-MICCAI-BraTS2023-Local-Synthesis-Challenge-Validation"


def _val_shapes():
    """Lazy-load the ACTUAL validation mask shapes (bbox-cropped binaries) -- the real irregular
    void shapes (sphericity 0.833), not ellipsoids. Cached per process."""
    global _VAL_SHAPES
    if _VAL_SHAPES is None:
        _VAL_SHAPES = []
        for p in sorted(glob.glob(os.path.join(_VAL_DIR, "*", "*-mask.nii.gz"))):
            m = nib.load(p).get_fdata() > 0
            if int(m.sum()) < 1000:
                continue
            bb = compute_bbox(m)
            _VAL_SHAPES.append(np.ascontiguousarray(m[bb]))
    return _VAL_SHAPES


def gen_val_void(tumor, brain, rng, dil=3, max_tries=24):
    """VALIDATION-SHAPED void: drop a real validation mask shape into HEALTHY tissue (away from
    the dilated tumor), keep the placement with the most healthy overlap. Matches the validation's
    irregular shape + size -- fixes the ellipsoid mismatch that made gen_large_void OOD."""
    shapes = _val_shapes()
    brain_b = brain > 0
    valid = brain_b & (~_dilate(tumor > 0, dil))
    if not shapes:
        return gen_large_void(tumor, brain, rng)
    sh = shapes[rng.integers(len(shapes))]
    sx, sy, sz = sh.shape; X, Y, Z = brain_b.shape
    if sx > X or sy > Y or sz > Z:
        return gen_large_void(tumor, brain, rng)
    idx = np.argwhere(valid)
    if len(idx) == 0:
        return np.zeros_like(brain_b)
    best, best_sz = None, -1
    for _ in range(max_tries):
        c = idx[rng.integers(len(idx))]
        x0 = int(np.clip(c[0] - sx // 2, 0, X - sx)); y0 = int(np.clip(c[1] - sy // 2, 0, Y - sy)); z0 = int(np.clip(c[2] - sz // 2, 0, Z - sz))
        blob = np.zeros_like(brain_b)
        blob[x0:x0 + sx, y0:y0 + sy, z0:z0 + sz] = sh
        v = blob & valid
        szv = int(v.sum())
        if szv > best_sz:
            best, best_sz = v, szv
    return best if best is not None else np.zeros_like(brain_b)


def _rand_ellipsoid(brain_b, forbid, target_vox, rng):
    idx = np.argwhere(brain_b & (~forbid))
    if len(idx) == 0:
        return np.zeros_like(brain_b)
    c = idx[rng.integers(len(idx))]
    r = max(2.0, (target_vox * 3 / (4 * np.pi)) ** (1 / 3))
    rad = r * rng.uniform(0.7, 1.3, size=3)
    zz, yy, xx = np.ogrid[:brain_b.shape[0], :brain_b.shape[1], :brain_b.shape[2]]
    return (((zz - c[0]) / rad[0]) ** 2 + ((yy - c[1]) / rad[1]) ** 2
            + ((xx - c[2]) / rad[2]) ** 2) <= 1.0


# ---- crop (baseline: center on mask) ---------------------------------------
def compute_bbox(m):
    idx = np.where(m > 0)
    return tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)


def crop_slice(mask, crop_shape=CROP_PIX2PIX):
    """Return the (slice,slice,slice) of a fixed cuboid centered on the mask,
    clamped at borders. Reusable for cropping aux volumes (atlas, mirror)."""
    shape = mask.shape
    bbox = compute_bbox(mask) if (mask > 0).any() else tuple(slice(0, s) for s in shape)
    sl = []
    for i in range(3):
        s = bbox[i]; length = s.stop - s.start
        d = crop_shape[i] - length
        start, stop = s.start - d // 2, s.stop + ceil(d / 2)
        if start < 0:                start, stop = 0, crop_shape[i]
        if stop > shape[i]:          start, stop = shape[i] - crop_shape[i], shape[i]
        start = max(start, 0)
        sl.append(slice(start, start + min(crop_shape[i], shape[i])))
    return tuple(sl)


def crop_center_on_mask(vols, mask, crop_shape=CROP_PIX2PIX):
    """vols: dict name->(X,Y,Z). Center a fixed cuboid on the mask, clamp at
    borders, zero-pad if the volume is smaller than crop. Matches baseline."""
    sl = crop_slice(mask, crop_shape)
    out = {}
    for k, v in vols.items():
        c = v[sl]
        pad = [(0, crop_shape[i] - c.shape[i]) for i in range(3)]   # zero-pad if small
        out[k] = np.pad(c, pad, mode="constant") if any(p[1] for p in pad) else c
    return out


# ---- training-pair assembly ------------------------------------------------
def make_training_pair(case_dir, rng, crop=CROP_PIX2PIX, norm="max",
                       use_provided_mask=True, augment=False, void_tumor=True, large_voids=False, val_voids=False, geom_aug=False):
    """void_tumor=True (default): ALSO zero the tumor in the input so the model
    never sees tumor and the train input matches inference (where the whole
    `mask`=healthy∪tumor is voided). Loss stays on the healthy void only.
    geom_aug=True: BraTS-winner geometric aug (0-360 rotation in XY & YZ planes + per-axis
    mirror) applied to the raw volume BEFORE void/crop. Requires val_voids or a generated
    mask (the void is derived from the rotated tumor/brain); do NOT combine with the
    provided -mask-healthy (which would not be rotated)."""
    t1n = _load(case_dir, "-t1n")
    if t1n is None:
        raise FileNotFoundError(f"{case_dir}: no t1n (validation case?)")
    tumor = _load(case_dir, "-mask-unhealthy")
    tumor = (tumor > 0) if tumor is not None else np.zeros_like(t1n, bool)
    if geom_aug:                                          # winner lever: 0-360 rot in XY+YZ + per-axis mirror
        from scipy.ndimage import rotate as _rot
        for _pl in [(0, 1), (1, 2)]:                     # XY plane, then YZ plane
            if rng.random() < 0.9:
                _a = float(rng.uniform(0, 360)); _R = dict(axes=_pl, reshape=False, mode="constant", cval=0)
                t1n = _rot(t1n, _a, order=1, **_R)
                tumor = _rot(tumor.astype(np.float32), _a, order=0, **_R) > 0.5
        for _ax in (0, 1, 2):                            # per-axis mirror
            if rng.random() < 0.5:
                t1n = np.ascontiguousarray(np.flip(t1n, _ax)); tumor = np.ascontiguousarray(np.flip(tumor, _ax))
    brain = (t1n > 0).astype(np.float32)                 # AFTER geom_aug so brain matches the rotated/flipped t1n

    provided = _load(case_dir, "-mask-healthy")
    if val_voids:                                        # VALIDATION-SHAPED voids (real irregular shapes, sphericity 0.833)
        void = gen_val_void(tumor, brain, rng)
    elif large_voids:                                    # ellipsoid voids: size-matched but too ROUND (deprecated -- OOD)
        void = gen_large_void(tumor, brain, rng)
    elif use_provided_mask and provided is not None and not augment:
        void = provided > 0
    else:
        void = gen_healthy_mask(tumor, brain, rng)

    fill = void | tumor if void_tumor else void          # region voided & filled (= inference `mask`)
    x01, scale = norm_case(t1n, norm)
    voided01 = x01.copy(); voided01[fill] = 0.0          # model never sees tumor -> won't paint it back
    vols = dict(gt=x01, voided=voided01,
                healthy=void.astype(np.float32),         # LOSS/score region (mask-healthy, GT exists)
                fill=fill.astype(np.float32),            # model fill region = healthy∪tumor
                brain=brain, tumor=tumor.astype(np.float32))
    vols = crop_center_on_mask(vols, void, crop)         # crop centered on the scored healthy void

    return {
        "gt_image":             to_pm1(vols["gt"])[None],       # (1,X,Y,Z) [-1,1]
        "voided_healthy_image": to_pm1(vols["voided"])[None],   # (healthy∪tumor) -> -1
        "healthy_mask":         (vols["healthy"] > 0)[None],    # bool: loss/score here ONLY
        "fill_mask":            (vols["fill"] > 0)[None],       # bool: model fills here (= inference mask)
        "tumor":                (vols["tumor"] > 0)[None],
        "brain":                (vols["brain"] > 0)[None],
        "max_v":                scale,
        "name":                 os.path.basename(case_dir),
    }


# ---- self-test -------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=2)
    args = ap.parse_args()
    cases = sorted(d for d in glob.glob(os.path.join(args.root, "**", "BraTS-*-*"), recursive=True)
                   if glob.glob(os.path.join(d, "*-t1n.nii.gz")))
    print(f"scipy={'yes' if HAVE_SCIPY else 'NO'}; {len(cases)} cases; crop={CROP_PIX2PIX}")
    rng = np.random.default_rng(0)
    for c in cases[: args.n]:
        for tag, kw in [("provided-mask", dict(augment=False)), ("generated-aug", dict(augment=True))]:
            s = make_training_pair(c, rng, **kw)
            h = s["healthy_mask"][0]; f = s["fill_mask"][0]; tu = s["tumor"][0]; br = s["brain"][0]
            vd = s["voided_healthy_image"][0]; gt = s["gt_image"]
            print(f"\n{s['name']} [{tag}] shape={gt.shape}")
            print(f"  healthy(loss)={int(h.sum())}  fill(model)={int(f.sum())}  tumor_in_crop={int(tu.sum())}")
            print(f"  healthy⊆fill={bool((h & f).sum() == h.sum())}  healthy∩tumor={int((h & tu).sum())}(want 0)  "
                  f"healthy_in_brain={(h & br).sum() / max(h.sum(), 1):.3f}")
            print(f"  voided=-1 over fill:{bool((vd[f] == -1).all())}  "
                  f"tumor_voided:{bool((vd[tu] == -1).all()) if tu.sum() else 'n/a'}  "
                  f"gt∈[{gt.min():.2f},{gt.max():.2f}]")


if __name__ == "__main__":
    main()
