"""Pulse rate and pulse-rate variability.

A note on naming, because it matters and is very commonly got wrong: beat
intervals derived from PPG are **pulse-rate variability (PRV)**, not heart-rate
variability. HRV is defined on R-R intervals from an ECG. PRV tracks HRV closely
at rest but diverges with movement, vasomotor tone and pre-ejection-period
changes, so the metrics below are deliberately named ``prv_*``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .peaks import MAX_BPM, MIN_BPM, Pulses


@dataclass(frozen=True)
class PulseRate:
    bpm: float | None
    beats: int
    mean_interval: float | None      # seconds
    interval_sd: float | None        # seconds

    @property
    def is_valid(self) -> bool:
        return self.bpm is not None


@dataclass(frozen=True)
class Variability:
    """Time-domain PRV. ``None`` where there aren't enough beats."""

    sdnn_ms: float | None    # SD of intervals — overall variability
    rmssd_ms: float | None   # RMS of successive differences — short-term/vagal
    pnn50: float | None      # fraction of successive differences > 50 ms
    beats: int


def clean_intervals(pulses: Pulses) -> np.ndarray:
    """Drop physiologically impossible intervals before computing anything.

    A missed beat doubles an interval; a false positive halves one. Either will
    wreck an SD-based metric, so both are removed up front.
    """
    intervals = pulses.intervals
    if intervals.size == 0:
        return intervals
    lo = 60.0 / MAX_BPM
    hi = 60.0 / MIN_BPM
    return intervals[(intervals >= lo) & (intervals <= hi)]


def pulse_rate(pulses: Pulses) -> PulseRate:
    """Mean pulse rate in beats per minute.

    Uses the **median** interval rather than the mean, so one missed beat moves
    the answer far less than it would otherwise.
    """
    intervals = clean_intervals(pulses)
    if intervals.size == 0:
        return PulseRate(bpm=None, beats=len(pulses), mean_interval=None, interval_sd=None)

    median = float(np.median(intervals))
    return PulseRate(
        bpm=60.0 / median,
        beats=len(pulses),
        mean_interval=float(np.mean(intervals)),
        interval_sd=float(np.std(intervals, ddof=1)) if intervals.size > 1 else 0.0,
    )


def variability(pulses: Pulses, min_beats: int = 20) -> Variability:
    """Time-domain PRV metrics.

    Args:
        min_beats: below this, the numbers are too noisy to be worth reporting
            and every field comes back ``None``. Short-window PRV is one of the
            easiest ways to publish a meaningless number.
    """
    intervals = clean_intervals(pulses)
    beats = int(intervals.size) + 1 if intervals.size else 0

    if intervals.size + 1 < min_beats:
        return Variability(sdnn_ms=None, rmssd_ms=None, pnn50=None, beats=beats)

    ms = intervals * 1000.0
    diffs = np.diff(ms)

    sdnn = float(np.std(ms, ddof=1))
    rmssd = float(np.sqrt(np.mean(diffs**2))) if diffs.size else None
    pnn50 = float(np.mean(np.abs(diffs) > 50.0)) if diffs.size else None

    return Variability(sdnn_ms=sdnn, rmssd_ms=rmssd, pnn50=pnn50, beats=beats)
