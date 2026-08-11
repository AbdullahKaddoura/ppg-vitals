"""Per-beat morphology features.

The shape of a pulse — how fast it rises, how long it stays wide, how prominent
the reflected wave is — varies with arterial stiffness and peripheral
resistance, which is why these features are the input to cuffless
blood-pressure models.

    │        ╭──╮
    │       ╱│   ╲
    │      ╱ │    ╰─╮
    │     ╱  │       ╲___
    │____╱   │            ╲____
    │   ↑    ↑
    │  foot  peak
    │   ├────┤  systolic upstroke time
    │   ├─────────────────┤  total pulse duration
    │      ├────────┤  width at 50% amplitude
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .peaks import Pulses

# np.trapz was renamed np.trapezoid in NumPy 2.0.
_trapz = getattr(np, "trapezoid", None) or np.trapz

FEATURE_NAMES = (
    "upstroke_time",
    "pulse_duration",
    "width_25",
    "width_50",
    "width_75",
    "augmentation_index",
    "upstroke_slope",
    "area_ratio",
)


@dataclass(frozen=True)
class BeatFeatures:
    upstroke_time: float       # foot -> peak, seconds
    pulse_duration: float      # foot -> next foot, seconds
    width_25: float            # pulse width at 25% of amplitude, seconds
    width_50: float
    width_75: float
    augmentation_index: float  # diastolic peak height / systolic, unitless
    upstroke_slope: float      # amplitude per second
    area_ratio: float          # systolic area / total area

    def as_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in FEATURE_NAMES], dtype=float)

    def as_dict(self) -> dict:
        return asdict(self)


def _width_at(beat: np.ndarray, fraction: float, fs: float) -> float:
    """Width of the beat where it exceeds ``fraction`` of its amplitude."""
    if beat.size == 0:
        return 0.0
    lo, hi = float(beat.min()), float(beat.max())
    if hi <= lo:
        return 0.0
    threshold = lo + fraction * (hi - lo)
    return float(np.count_nonzero(beat >= threshold) / fs)


def _augmentation(beat: np.ndarray, peak_idx: int) -> float:
    """Height of the reflected (diastolic) wave relative to the systolic peak.

    Located as the largest local maximum after the systolic peak. Falls as
    arteries stiffen, which is the physiological basis for its use here.
    """
    if beat.size == 0 or peak_idx >= beat.size - 2:
        return 0.0
    lo = float(beat.min())
    systolic = float(beat[peak_idx]) - lo
    if systolic <= 0:
        return 0.0

    tail = beat[peak_idx + 1 :]
    # A local maximum in the tail, if there is one; otherwise no reflected wave.
    rising = np.diff(tail) > 0
    if not rising.any():
        return 0.0
    start = int(np.argmax(rising))
    diastolic = float(tail[start:].max()) - lo
    return float(np.clip(diastolic / systolic, 0.0, 1.0))


def beat_features(filtered, pulses: Pulses) -> list[BeatFeatures]:
    """Extract features for every complete beat in the segment.

    A beat runs foot → next foot, so the final peak is skipped: without the
    following foot its duration is unknown, and guessing it would quietly bias
    every duration-derived feature.
    """
    array = np.asarray(filtered, dtype=float)
    fs = pulses.fs
    feet, peaks = pulses.feet, pulses.peaks

    out: list[BeatFeatures] = []
    for i in range(len(feet) - 1):
        start, end, peak = int(feet[i]), int(feet[i + 1]), int(peaks[i])
        if not (start < peak < end <= array.size):
            continue

        beat = array[start:end]
        if beat.size < 3:
            continue

        peak_offset = peak - start
        amplitude = float(beat[peak_offset] - beat.min())
        upstroke = peak_offset / fs

        systolic_area = float(_trapz(beat[:peak_offset] - beat.min()) / fs)
        total_area = float(_trapz(beat - beat.min()) / fs)

        out.append(
            BeatFeatures(
                upstroke_time=upstroke,
                pulse_duration=beat.size / fs,
                width_25=_width_at(beat, 0.25, fs),
                width_50=_width_at(beat, 0.50, fs),
                width_75=_width_at(beat, 0.75, fs),
                augmentation_index=_augmentation(beat, peak_offset),
                upstroke_slope=amplitude / upstroke if upstroke > 0 else 0.0,
                area_ratio=systolic_area / total_area if total_area > 0 else 0.0,
            )
        )
    return out


def summarise(features: list[BeatFeatures]) -> np.ndarray:
    """Median feature vector across beats.

    Median, not mean, so one malformed beat cannot drag the segment-level
    representation with it.
    """
    if not features:
        return np.full(len(FEATURE_NAMES), np.nan)
    return np.median(np.vstack([f.as_array() for f in features]), axis=0)
