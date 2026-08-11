"""Signal quality assessment.

The single most important module here, and the one most PPG projects skip.

A finger shifting on the sensor produces a waveform that looks plausible and
yields a confident, completely wrong heart rate. Nothing downstream can detect
that — the numbers come out clean either way. So quality has to be measured
first, and low-quality segments discarded rather than reported.

The score combines three cheap, independent checks; each catches a failure the
others miss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import validate
from .peaks import MAX_BPM, MIN_BPM, detect

# Below this the vitals should be discarded rather than reported.
ACCEPTABLE = 0.6


@dataclass(frozen=True)
class Quality:
    """Overall score in [0, 1] plus the components, so failures are debuggable."""

    score: float
    perfusion: float      # pulse amplitude relative to baseline
    regularity: float     # beat-interval consistency
    template: float       # beat-to-beat waveform similarity

    @property
    def is_acceptable(self) -> bool:
        return self.score >= ACCEPTABLE

    def __str__(self) -> str:
        verdict = "usable" if self.is_acceptable else "poor"
        return (
            f"{self.score:.2f} ({verdict}) — perfusion {self.perfusion:.2f}, "
            f"regularity {self.regularity:.2f}, template {self.template:.2f}"
        )


def perfusion_index(raw, filtered) -> float:
    """Pulsatile amplitude as a fraction of the DC level.

    The standard clinical perfusion index. Below roughly 0.2% the sensor is
    barely seeing blood — cold fingers, loose strap, poor placement.
    Mapped onto [0, 1] with 2% treated as excellent.
    """
    raw = np.asarray(raw, dtype=float)
    filtered = np.asarray(filtered, dtype=float)

    dc = float(np.mean(np.abs(raw)))
    if dc == 0:
        return 0.0
    ac = float(np.percentile(filtered, 95) - np.percentile(filtered, 5))
    pi = ac / dc
    return float(np.clip(pi / 0.02, 0.0, 1.0))


def regularity(intervals: np.ndarray) -> float:
    """1 - coefficient of variation of the beat intervals.

    Genuine sinus rhythm varies by a few percent. Motion artefact produces
    wildly uneven spacing. Note this scores true arrhythmia as low quality too —
    a real limitation, documented rather than hidden.
    """
    if intervals.size < 3:
        return 0.0
    mean = float(np.mean(intervals))
    if mean <= 0:
        return 0.0
    cv = float(np.std(intervals)) / mean
    return float(np.clip(1.0 - cv / 0.3, 0.0, 1.0))


def template_match(filtered, pulses) -> float:
    """Mean correlation of each beat against the average beat.

    Real pulses are near-copies of one another. Artefact is not, so this catches
    corruption that keeps regular timing — which the regularity check alone
    would happily pass.
    """
    filtered = np.asarray(filtered, dtype=float)
    peaks = pulses.peaks
    if peaks.size < 3:
        return 0.0

    # Window each beat symmetrically around its peak, sized to the shortest
    # plausible beat so windows never overlap.
    half = int(round(pulses.fs * 60.0 / MAX_BPM / 2))
    if half < 2:
        return 0.0

    beats = [
        filtered[p - half : p + half]
        for p in peaks
        if p - half >= 0 and p + half <= filtered.size
    ]
    beats = [b for b in beats if b.size == 2 * half and np.std(b) > 0]
    if len(beats) < 3:
        return 0.0

    stack = np.vstack(beats)
    template = stack.mean(axis=0)
    if np.std(template) == 0:
        return 0.0

    correlations = [
        float(np.corrcoef(beat, template)[0, 1]) for beat in stack
    ]
    return float(np.clip(np.mean(correlations), 0.0, 1.0))


def assess(raw, filtered, fs: float, pulses=None) -> Quality:
    """Score a segment.

    Components are combined as a **weighted geometric mean**, not an arithmetic
    one. That choice matters: a good PPG segment must pass all three checks, and
    an arithmetic mean lets one strong component hide a fatal weakness in
    another. Concretely, white noise scores well on template similarity —
    windows cut around detected peaks all contain a bump in the middle, so they
    correlate with each other — and an arithmetic mean would rate pure noise as
    usable on the strength of it. The geometric mean drags the score down to
    whatever the worst component deserves.

    Template similarity still carries the largest weight, because motion that
    survives both the perfusion and regularity checks almost always distorts
    beat shape.
    """
    raw = validate(raw, fs)
    filtered = np.asarray(filtered, dtype=float)
    if pulses is None:
        pulses = detect(filtered, fs)

    intervals = pulses.intervals
    valid = intervals[
        (intervals >= 60.0 / MAX_BPM) & (intervals <= 60.0 / MIN_BPM)
    ] if intervals.size else intervals

    pi = perfusion_index(raw, filtered)
    reg = regularity(valid)
    tpl = template_match(filtered, pulses)

    # Weighted geometric mean; epsilon keeps a single zero from being absorbing
    # while still driving the score close to zero.
    eps = 1e-6
    weights = (0.25, 0.30, 0.45)
    components = (pi, reg, tpl)
    log_sum = sum(w * np.log(max(c, eps)) for w, c in zip(weights, components))
    score = float(np.clip(np.exp(log_sum), 0.0, 1.0))

    return Quality(score=score, perfusion=pi, regularity=reg, template=tpl)
