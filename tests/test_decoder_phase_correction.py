from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

from decoder_phase_correction import correct_decoder_phase  # noqa: E402


def test_phase_correction_attenuates_bias_and_preserves_exterior() -> None:
    shape = (32, 40, 24)
    coordinates = np.indices(shape, dtype=np.float32)
    volume = 0.01 * coordinates[0] + 0.005 * coordinates[2]
    bias = np.asarray(
        [-0.030, 0.018, 0.012, 0.006, 0.000, -0.016, -0.012, -0.004],
        dtype=np.float32,
    )
    mask = np.zeros(shape, dtype=bool)
    mask[3:-3, 4:-4, 3:-3] = True
    phase = coordinates[1].astype(np.int16) % 8
    volume[mask] += bias[phase[mask]]

    corrected, report = correct_decoder_phase(volume, mask)

    assert report.applied
    assert report.peak_to_peak_after < 0.35 * report.peak_to_peak_before
    np.testing.assert_array_equal(corrected[~mask], volume[~mask])


def test_phase_correction_skips_weak_signal() -> None:
    rng = np.random.default_rng(17)
    volume = rng.normal(0, 0.02, size=(24, 24, 24)).astype(np.float32)
    mask = np.zeros(volume.shape, dtype=bool)
    mask[2:-2, 2:-2, 2:-2] = True

    corrected, report = correct_decoder_phase(volume, mask, min_ratio=10.0)

    assert not report.applied
    np.testing.assert_array_equal(corrected, volume)
