# Anatomy-Aware Healthy Brain Inpainting

This repository contains the method and evaluation code accompanying our
BraTS-Inpainting 2026 submission. It is intentionally limited to executable
research code: internal project notes, experiment ledgers, paper drafts, and
review documents are not included.

The implementation covers three forms of anatomical guidance:

1. **Input level:** completed fine-grained parcellations supplied through
   anatomy-derived input channels or SPADE modulation.
2. **Feature level:** a four-class tissue head with optional zero-initialized
   feedback to the image decoder.
3. **Objective level:** a frozen 32-class segmenter that supplies a
   healthy-void consistency loss during training.

The final challenge model is the identity-preserving 3D U-Net with optional
objective-level segmentation consistency. See [METHOD.md](METHOD.md) for the
model contract and experiment map.

## Repository layout

```text
code/
  models_winner.py                 final 3D U-Net
  decoder_phase_correction.py      optional decoder-lattice suppression
  winner_repro_data.py             normalization, folds, crops, and masks
  train_winner_targeted.py         direct-model training
  train_winner_segloss.py          matched segmentation-consistency arms
  infer_winner_targeted.py         inference with hard output composition
  eval_inpainted_region_seg_dice.py
  models_coarse_tissue_feedback.py feature-level model
  train_coarse_tissue_feedback.py  feature-level A/B/C training
  models_gated.py                  input-level gated models
  train_stage2_combo.py            concatenated anatomy-derived inputs
  train_stage2_spade.py            SPADE anatomy conditioning
tests/                              CPU-oriented implementation checks
```

## Installation

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/code"
```

The BraTS metric package is required for training-time and offline challenge
metrics. We used `inpainting` version `0.0.12`.

## Data contract

The code expects the BraTS Local Synthesis naming convention. A training case
contains:

```text
<case>/<case>-t1n.nii.gz
<case>/<case>-t1n-voided.nii.gz
<case>/<case>-mask.nii.gz
<case>/<case>-mask-healthy.nii.gz
<case>/<case>-mask-unhealthy.nii.gz
```

SynthSeg-derived parcellations and generated-mask archives are stored in
separate roots and passed explicitly to the relevant commands. The repository
does not redistribute BraTS data, SynthSeg outputs, or trained checkpoints.

## Final direct model

```bash
python code/train_winner_targeted.py \
  --data /path/to/training \
  --masks /path/to/generated_masks \
  --out runs/direct \
  --fold 1 --folds 5 --base-channels 64 \
  --batch 1 --lr 1e-4 --amp bf16
```

## Segmentation-consistency study

All arms resume from the same direct-model state. Use `--w-seg 0` for the
matched control and `0.01` or `0.03` for the anatomical objective.

```bash
python code/train_winner_segloss.py \
  --data /path/to/training \
  --masks /path/to/generated_masks \
  --struct-root /path/to/synthseg_labels \
  --resume-from runs/direct \
  --seg-ckpt checkpoints/frozen_segmenter.pt \
  --w-seg 0.01 --seg-min-void 45000 \
  --out runs/seg001
```

## Feature-level study

Run each arm from the same direct-model checkpoint. The three choices are
`image_only` (A), `aux_only` (B), and `aux_feedback` (C).

```bash
python code/train_coarse_tissue_feedback.py \
  --arm aux_feedback \
  --data /path/to/training \
  --masks /path/to/generated_masks \
  --structure /path/to/synthseg_labels \
  --init-checkpoint runs/direct/latest.pt \
  --out runs/feature_c
```

## Inference

```bash
python code/infer_winner_targeted.py \
  --data /path/to/validation \
  --checkpoints runs/seg001/ema-e124.pt \
  --output predictions/seg001_e124
```

For checkpoints with visible period-8 decoder banding, add
`--phase-correct`. The correction is estimated only from the supplied fill
mask, is tapered at its boundary, and leaves voxels outside the mask
unchanged. Each case's measured phase amplitude and correction decision are
stored in `inference_manifest.json`.

The inference path writes only inside the provided fill mask and restores the
original NIfTI affine, header, and full-volume geometry. It uses one centered
crop forward pass; it does not use sliding-window inference for the final
model.

## Evaluation

Healthy-void segmentation agreement can be reproduced with:

```bash
python code/eval_inpainted_region_seg_dice.py \
  --label seg001_e124 \
  --checkpoint runs/seg001/ema-e124.pt \
  --segmenter-checkpoint checkpoints/frozen_segmenter.pt \
  --data /path/to/training \
  --masks /path/to/generated_masks \
  --structure /path/to/synthseg_labels \
  --out results/seg001_e124.json
```

`SegDice` measures agreement in the fixed SynthSeg-derived label space and is
not a substitute for evaluation against manual neuroanatomical annotations.

## Authors

Hanxue Gu, Yan Bao, Kaizar Rangwala, Kang Wang, and Yang Yang  
BraTS Synapse team: **Yangs team**
