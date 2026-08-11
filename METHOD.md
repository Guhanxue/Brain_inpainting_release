# Method contract

## Task and identity constraint

Let `x_v` be the voided T1-weighted volume and `m` the complete fill mask. The
network predicts an image proposal `f(x_v, m)`, and the completed image is

```text
y_hat = m * f(x_v, m) + (1 - m) * x_v.
```

This composition makes every voxel outside the fill mask identical to the
observed input.

## Direct model

- Three-level 3D U-Net with base width 64.
- Two input channels: voided T1 and fill mask.
- Three stride-2 encoder and decoder stages.
- Transposed-convolution upsampling with skip connections.
- `208 × 208 × 144` crop centered on the complete fill mask.
- Negative clipping, division by the voided-volume maximum, and mapping to
  `[-1, 1]`.
- Healthy-void MAE plus whole-crop SSIM loss with equal weights.
- Adam at `1e-4`, batch size 1, gradient clipping, BF16 autocast, and EMA with
  decay `0.9995`.

## Training masks

Each case supplies five healthy-void realizations. The selected healthy void
is unioned with the case-specific tumor mask to produce the complete fill mask.
Only the healthy portion has a valid reconstruction target and contributes to
the masked MAE and anatomical losses.

## Input-level anatomy

The completed 32-class parcellation preserves observed SynthSeg labels outside
the void and uses the contralateral label inside the void when available, with
a population-atlas fallback. Two integration mechanisms are implemented:

- `train_stage2_combo.py`: converts the completed labels to a
  subject-calibrated reference-intensity image and concatenates it with the
  voided image, fill mask, and contralateral T1 image.
- `train_stage2_spade.py`: injects the one-hot completed parcellation through
  spatially adaptive decoder normalization.

`models_gated.py` implements the mask-gated image-only control.

## Feature-level anatomy

`models_coarse_tissue_feedback.py` augments the final decoder representation
with a four-class tissue head: background, CSF, gray matter, and white matter.
The controlled A/B/C arms are:

- **A:** image reconstruction only;
- **B:** image reconstruction plus the tissue objective, without feedback;
- **C:** the same tissue objective with zero-initialized soft feedback to the
  image path.

The tissue loss is healthy-void cross-entropy plus `0.5 ×` macro soft Dice.
Healthy-void quartile weights are `(0.5, 0.75, 1.0, 1.75)`, and the tissue-loss
weight is `0.03`.

## Objective-level anatomy

The final consistency objective is

```text
L = L_base + lambda * I[|Omega_h| >= 45,000]
                   * CE(S(y_hat)[Omega_h], labels[Omega_h]),
```

where `S` is a frozen 32-class 3D U-Net. Its parameters do not update, but
gradients flow through it into the inpainting network. We evaluate
`lambda ∈ {0, 0.01, 0.03}` from a shared checkpoint and identical case order.

The inpainting model uses PM1 maximum normalization, whereas the segmenter was
trained with robust percentile normalization to `[0, 1]`. The differentiable
bridge in `train_winner_segloss.py` converts the composed prediction into the
segmenter's intensity convention before computing cross-entropy.

## Evaluation

Primary challenge metrics are SSIM, MSE, and PSNR inside the provided healthy
void. Complementary `SegDice` is foreground macro Dice over reference-present
SynthSeg classes inside the same region. Results from different development
splits are not pooled; the input-level screen, 250-case held-out fold, and
219-case challenge validation are reported separately.

