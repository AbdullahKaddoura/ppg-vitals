"""ppg-vitals — extract vital signs from photoplethysmography waveforms.

    >>> from ppg_vitals import analyse, synth
    >>> signal = synth.ppg(duration=30, fs=100, bpm=72)
    >>> report = analyse(signal, fs=100)
    >>> round(report.pulse_rate.bpm)
    72
    >>> report.quality.is_acceptable
    True

Quality first: :attr:`Report.quality` is checked before any vital is reported,
because a bad PPG segment yields confident, wrong numbers rather than obvious
garbage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import bp, features, filters, peaks, quality, rate, spo2, synth
from .features import BeatFeatures
from .filters import SignalError, bandpass
from .peaks import Pulses, detect
from .quality import Quality
from .rate import PulseRate, Variability

__version__ = "0.1.0"

__all__ = [
    "analyse", "Report",
    "bandpass", "detect", "SignalError",
    "BeatFeatures", "Pulses", "PulseRate", "Quality", "Variability",
    "bp", "features", "filters", "peaks", "quality", "rate", "spo2", "synth",
    "__version__",
]


@dataclass(frozen=True)
class Report:
    """Everything derived from one PPG segment."""

    fs: float
    duration: float
    quality: Quality
    pulse_rate: PulseRate
    variability: Variability
    pulses: Pulses
    filtered: np.ndarray
    beats: list[BeatFeatures]

    @property
    def is_reliable(self) -> bool:
        """Whether the vitals should be trusted at all."""
        return self.quality.is_acceptable and self.pulse_rate.is_valid

    def summary(self) -> str:
        if not self.quality.is_acceptable:
            return (
                f"Signal quality {self.quality.score:.2f} — below the usable "
                f"threshold. Vitals withheld."
            )
        bpm = f"{self.pulse_rate.bpm:.0f} bpm" if self.pulse_rate.bpm else "unknown"
        line = f"{bpm} · {self.pulse_rate.beats} beats · quality {self.quality.score:.2f}"
        if self.variability.sdnn_ms is not None:
            line += (
                f" · SDNN {self.variability.sdnn_ms:.0f} ms"
                f" · RMSSD {self.variability.rmssd_ms:.0f} ms"
            )
        return line


def analyse(samples, fs: float, *, min_beats_for_prv: int = 20) -> Report:
    """Run the full single-channel pipeline over one PPG segment.

    Filters, detects beats, scores quality, and derives pulse rate, variability
    and per-beat morphology.

    Args:
        samples: raw PPG, one channel.
        fs: sample rate in Hz.
        min_beats_for_prv: below this, variability fields come back ``None``.

    Returns:
        A :class:`Report`. Check :attr:`Report.is_reliable` before using any
        value from it.

    Raises:
        SignalError: if the segment is unusable — empty, non-finite, or too
            short to filter.
    """
    raw = filters.validate(samples, fs)
    filtered = bandpass(raw, fs)
    pulses = detect(filtered, fs)

    return Report(
        fs=float(fs),
        duration=raw.size / fs,
        quality=quality.assess(raw, filtered, fs, pulses),
        pulse_rate=rate.pulse_rate(pulses),
        variability=rate.variability(pulses, min_beats=min_beats_for_prv),
        pulses=pulses,
        filtered=filtered,
        beats=features.beat_features(filtered, pulses),
    )
