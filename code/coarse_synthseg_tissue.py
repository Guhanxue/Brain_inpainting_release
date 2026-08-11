"""Map SynthSeg/FreeSurfer aseg labels to four coarse tissue classes."""

from __future__ import annotations

import numpy as np


BACKGROUND = 0
CSF_CLASS = 1
GRAY_MATTER_CLASS = 2
WHITE_MATTER_CLASS = 3
CLASS_NAMES = ("background", "csf", "gray_matter", "white_matter")

# This is the frozen 32-label SynthSeg schema used by train_stage1_struct.py,
# train_stage1_v2.py, train_stage2_struct.py, and build_atlas.py. Unlike the
# broader legacy make_structure_gt.py helper, this training-facing mapper
# rejects FreeSurfer-only and unknown labels instead of silently treating them
# as gray matter.
CSF_ASEG_LABELS = frozenset({4, 5, 14, 15, 43, 44})
GRAY_MATTER_ASEG_LABELS = frozenset(
    {
        3,
        8,
        10,
        11,
        12,
        13,
        17,
        18,
        26,
        28,
        42,
        47,
        49,
        50,
        51,
        52,
        53,
        54,
        58,
        60,
    }
)
WHITE_MATTER_ASEG_LABELS = frozenset({2, 7, 16, 41, 46})
ASEG_TO_COARSE_TISSUE = {
    0: BACKGROUND,
    **{label: CSF_CLASS for label in CSF_ASEG_LABELS},
    **{label: GRAY_MATTER_CLASS for label in GRAY_MATTER_ASEG_LABELS},
    **{label: WHITE_MATTER_CLASS for label in WHITE_MATTER_ASEG_LABELS},
}
ALLOWED_ASEG_LABELS = frozenset(ASEG_TO_COARSE_TISSUE)

if len(ALLOWED_ASEG_LABELS) != (
    1
    + len(CSF_ASEG_LABELS)
    + len(GRAY_MATTER_ASEG_LABELS)
    + len(WHITE_MATTER_ASEG_LABELS)
):
    raise RuntimeError("coarse SynthSeg tissue groups overlap")

_COARSE_LOOKUP = np.full(max(ALLOWED_ASEG_LABELS) + 1, 255, dtype=np.uint8)
for _aseg_label, _coarse_class in ASEG_TO_COARSE_TISSUE.items():
    _COARSE_LOOKUP[_aseg_label] = _coarse_class


def _integer_labels(labels: np.ndarray) -> np.ndarray:
    array = np.asarray(labels)
    if array.ndim < 1:
        raise ValueError("SynthSeg labels must have at least one dimension")
    if array.dtype == np.bool_ or not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise TypeError("SynthSeg labels must have an integer or real floating dtype")
    if np.issubdtype(array.dtype, np.floating):
        if not np.all(np.isfinite(array)):
            raise ValueError("SynthSeg labels contain non-finite values")
        if not np.all(array == np.floor(array)):
            raise ValueError("SynthSeg labels contain non-integral values")
    if np.any(array < 0):
        raise ValueError("SynthSeg labels contain negative values")
    if np.any(array > np.iinfo(np.int64).max):
        raise ValueError("SynthSeg labels exceed the supported integer range")
    integer = array.astype(np.int64, copy=False)
    unknown = sorted(set(np.unique(integer).tolist()) - ALLOWED_ASEG_LABELS)
    if unknown:
        raise ValueError(f"unknown SynthSeg aseg labels: {unknown}")
    return integer


def synthseg_to_coarse_tissue(labels: np.ndarray) -> np.ndarray:
    """Return uint8 classes 0=background, 1=CSF, 2=GM, 3=WM.

    The input is never modified. Every label must belong to the frozen explicit
    mapping; unknown labels are rejected rather than silently coerced.
    """

    aseg = _integer_labels(labels)
    return _COARSE_LOOKUP[aseg]


__all__ = [
    "BACKGROUND",
    "CSF_CLASS",
    "GRAY_MATTER_CLASS",
    "WHITE_MATTER_CLASS",
    "CLASS_NAMES",
    "CSF_ASEG_LABELS",
    "GRAY_MATTER_ASEG_LABELS",
    "WHITE_MATTER_ASEG_LABELS",
    "ASEG_TO_COARSE_TISSUE",
    "ALLOWED_ASEG_LABELS",
    "synthseg_to_coarse_tissue",
]
