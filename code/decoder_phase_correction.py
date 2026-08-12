"""Conservative suppression of fixed decoder-phase bias inside a fill mask."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter


@dataclass(frozen=True)
class PhaseCorrectionReport:
    applied: bool
    reason: str
    axis: int
    period: int
    strength: float
    min_ratio: float
    selected_voxels: int
    highpass_std_before: float
    peak_to_peak_before: float
    ratio_before: float
    peak_to_peak_after: float
    ratio_after: float
    centered_phase_bias: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _phase_map(shape: tuple[int, ...], axis: int, period: int) -> np.ndarray:
    coordinates = np.arange(shape[axis], dtype=np.int16)
    broadcast_shape = [1, 1, 1]
    broadcast_shape[axis] = shape[axis]
    return np.broadcast_to((coordinates % period).reshape(broadcast_shape), shape)


def _phase_statistics(
    residual: np.ndarray,
    selected: np.ndarray,
    axis: int,
    period: int,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    phase = _phase_map(residual.shape, axis, period)
    means = np.empty(period, dtype=np.float64)
    for index in range(period):
        phase_mask = selected & (phase == index)
        if not np.any(phase_mask):
            raise ValueError(f"phase {index} has no selected voxels")
        means[index] = float(np.mean(residual[phase_mask], dtype=np.float64))
    highpass_std = float(np.std(residual[selected], dtype=np.float64))
    peak_to_peak = float(np.ptp(means))
    ratio = peak_to_peak / highpass_std if highpass_std > 0 else 0.0
    return phase, means, highpass_std, peak_to_peak, ratio


def correct_decoder_phase(
    volume: np.ndarray,
    apply_mask: np.ndarray,
    *,
    axis: int = 1,
    period: int = 8,
    sigma: float = 3.0,
    erosion_iterations: int = 3,
    boundary_taper: float = 4.0,
    strength: float = 1.0,
    min_ratio: float = 0.05,
) -> tuple[np.ndarray, PhaseCorrectionReport]:
    """Subtract a material phase-wise high-pass mean within ``apply_mask``.

    Estimation uses only the supplied fill mask. The first boundary voxel is
    unchanged, and all voxels outside the mask remain bit-identical.
    """

    array = np.asarray(volume, dtype=np.float32)
    apply = np.asarray(apply_mask, dtype=bool)
    if array.ndim != 3 or apply.shape != array.shape:
        raise ValueError("volume and fill mask must have identical 3D shapes")
    if axis not in (0, 1, 2) or period < 2:
        raise ValueError("axis must be 0, 1, or 2 and period must be at least 2")
    if not np.any(apply):
        raise ValueError("phase correction requires a non-empty fill mask")
    if not 0.0 <= strength <= 1.5:
        raise ValueError("strength must lie in [0, 1.5]")
    if sigma <= 0 or boundary_taper < 0 or min_ratio < 0:
        raise ValueError("sigma must be positive and taper/threshold non-negative")

    selected = binary_erosion(apply, iterations=erosion_iterations)
    if not np.any(selected):
        selected = apply
    residual = array - gaussian_filter(array, sigma=sigma, mode="reflect")
    phase = _phase_map(array.shape, axis, period)
    if any(not np.any(selected & (phase == index)) for index in range(period)):
        report = PhaseCorrectionReport(
            applied=False,
            reason="insufficient_phase_coverage",
            axis=axis,
            period=period,
            strength=float(strength),
            min_ratio=float(min_ratio),
            selected_voxels=int(selected.sum()),
            highpass_std_before=float(np.std(residual[selected], dtype=np.float64)),
            peak_to_peak_before=0.0,
            ratio_before=0.0,
            peak_to_peak_after=0.0,
            ratio_after=0.0,
            centered_phase_bias=tuple(0.0 for _ in range(period)),
        )
        return array.copy(), report

    phase, means, highpass_std, amplitude, ratio = _phase_statistics(
        residual, selected, axis, period
    )
    centered_bias = means - float(np.mean(residual[selected], dtype=np.float64))
    applied = bool(ratio >= min_ratio and strength > 0)
    corrected = array.copy()
    if applied:
        if boundary_taper > 0:
            distance = distance_transform_edt(apply)
            taper = np.clip((distance - 1.0) / boundary_taper, 0.0, 1.0)
        else:
            taper = apply.astype(np.float32)
        correction = centered_bias[phase] * taper * float(strength)
        corrected[apply] = (array - correction.astype(np.float32))[apply]

    corrected_residual = corrected - gaussian_filter(
        corrected, sigma=sigma, mode="reflect"
    )
    _, _, _, amplitude_after, ratio_after = _phase_statistics(
        corrected_residual, selected, axis, period
    )
    report = PhaseCorrectionReport(
        applied=applied,
        reason="applied" if applied else "below_threshold",
        axis=axis,
        period=period,
        strength=float(strength),
        min_ratio=float(min_ratio),
        selected_voxels=int(selected.sum()),
        highpass_std_before=highpass_std,
        peak_to_peak_before=amplitude,
        ratio_before=ratio,
        peak_to_peak_after=amplitude_after,
        ratio_after=ratio_after,
        centered_phase_bias=tuple(float(value) for value in centered_bias),
    )
    if not np.array_equal(corrected[~apply], array[~apply]):
        raise RuntimeError("phase correction modified voxels outside the fill mask")
    return corrected, report
