"""Locate systolic peaks and pulse feet in a filtered PPG waveform.

Everything downstream is built on these two landmarks:

    amplitude
        │        ╭──╮  ← systolic peak
        │       ╱    ╲
        │      ╱      ╰─╮  ← dicrotic notch
        │     ╱          ╲___
        │____╱                ╲____
        │   ↑ foot (pulse onset)
        └────────────────────────────▶ time

Peak-to-peak intervals give pulse rate and its variability; the foot marks
pulse onset and anchors the morphology features used for blood pressure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from .filters import SignalError, validate

# Physiological bounds. 30–220 bpm spans deep bradycardia to maximal exertion;
# anything outside is an artefact, not a heartbeat.
MIN_BPM = 30.0
MAX_BPM = 220.0


@dataclass(frozen=True)
class Pulses:
    """Detected landmarks for one segment."""

    peaks: np.ndarray   # sample indices of systolic peaks
    feet: np.ndarray    # sample indices of pulse onsets, one per peak
    fs: float

    def __len__(self) -> int:
        return int(self.peaks.size)

    @property
    def intervals(self) -> np.ndarray:
        """Peak-to-peak intervals in seconds (the PPG analogue of R-R)."""
        if self.peaks.size < 2:
            return np.empty(0)
        return np.diff(self.peaks) / self.fs

    @property
    def amplitudes(self) -> np.ndarray:
        """Not meaningful without the signal; kept for API symmetry."""
        return np.empty(0)


def find_peaks(
    filtered,
    fs: float,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
    prominence_sd: float = 0.3,
) -> np.ndarray:
    """Systolic peaks in a **band-passed** signal.

    Two constraints do the work. A minimum spacing of ``60 / max_bpm`` seconds
    prevents the dicrotic notch being counted as a second beat — the classic
    failure that doubles reported heart rate. A prominence floor, scaled to the
    signal's own standard deviation, rejects ripple without needing an absolute
    amplitude (PPG units are arbitrary and sensor-specific).

    Args:
        filtered: output of :func:`~ppg_vitals.filters.bandpass`.
        prominence_sd: required prominence as a multiple of the signal SD.

    Returns:
        Sorted sample indices.
    """
    array = validate(filtered, fs)
    if not 0 < min_bpm < max_bpm:
        raise SignalError(f"need 0 < min_bpm < max_bpm, got {min_bpm}, {max_bpm}")

    sd = float(np.std(array))
    if sd == 0:
        return np.empty(0, dtype=int)

    min_distance = max(1, int(round(fs * 60.0 / max_bpm)))
    peaks, _ = sps.find_peaks(
        array,
        distance=min_distance,
        prominence=prominence_sd * sd,
    )
    return peaks.astype(int)


def find_feet(filtered, peaks, fs: float) -> np.ndarray:
    """Pulse onset preceding each peak.

    Taken as the minimum within one maximum-plausible beat before the peak,
    which is robust to the residual baseline drift that survives filtering.
    Returns one foot per peak; peaks with no room before them are dropped by
    :func:`detect`, not here.
    """
    array = validate(filtered, fs)
    peaks = np.asarray(peaks, dtype=int)
    if peaks.size == 0:
        return np.empty(0, dtype=int)

    window = max(1, int(round(fs * 60.0 / MIN_BPM)))
    feet = []
    for i, peak in enumerate(peaks):
        # Never search back past the previous peak.
        lower = max(0, peak - window)
        if i > 0:
            lower = max(lower, int(peaks[i - 1]))
        if peak <= lower:
            feet.append(lower)
            continue
        feet.append(lower + int(np.argmin(array[lower:peak])))
    return np.asarray(feet, dtype=int)


def detect(filtered, fs: float, **kwargs) -> Pulses:
    """Find peaks and their feet, keeping only well-formed pairs."""
    peaks = find_peaks(filtered, fs, **kwargs)
    feet = find_feet(filtered, peaks, fs)

    # A foot must sit strictly before its peak for the upstroke to have length.
    keep = feet < peaks
    return Pulses(peaks=peaks[keep], feet=feet[keep], fs=float(fs))
