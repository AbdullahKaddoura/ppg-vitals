"""Synthetic PPG generation.

For tests and demos. **This is not real physiological data** — it is a
mathematical model that happens to look like a PPG trace, and no accuracy claim
about this library should ever rest on it.

It exists because it makes the test suite deterministic: when a signal is
generated at exactly 72 bpm, peak detection can be asserted to recover 72 bpm.
It also lets someone try the library before wiring up a sensor.

Each pulse is modelled as two Gaussians — the systolic upstroke and the
reflected diastolic wave — separated by the dicrotic notch. Crude, but it
reproduces the landmarks the algorithms actually key on.
"""

from __future__ import annotations

import numpy as np


# A real pulse waveform occupies a roughly fixed span regardless of heart rate:
# the systolic upstroke and dicrotic notch stay put while diastole lengthens or
# shortens. Stretching the whole shape with the beat interval — the obvious
# implementation — is physiologically wrong and makes low heart rates
# undetectable after a 0.5 Hz high-pass.
PULSE_SPAN_S = 0.55


def pulse_template(n: int, dicrotic: float = 0.35, fs: float = 100.0) -> np.ndarray:
    """One pulse occupying ``n`` samples, peak amplitude 1.0.

    The waveform itself spans :data:`PULSE_SPAN_S` seconds; any remaining
    samples are flat diastole. If the beat is shorter than the span, the
    waveform is compressed to fit — which is what genuinely happens at very
    high heart rates.

    Args:
        n: total samples in the beat, including diastole.
        dicrotic: height of the diastolic wave relative to the systolic peak.
            Falls with arterial stiffness, which is exactly why it carries
            blood-pressure information.
        fs: sample rate, needed to keep the waveform span fixed in time.
    """
    if n <= 0:
        return np.zeros(0)

    span = min(n, max(3, int(round(PULSE_SPAN_S * fs))))
    t = np.linspace(0.0, 1.0, span, endpoint=False)
    systolic = np.exp(-(((t - 0.22) / 0.075) ** 2))
    diastolic = dicrotic * np.exp(-(((t - 0.48) / 0.11) ** 2))
    wave = systolic + diastolic

    peak = wave.max()
    if peak > 0:
        wave = wave / peak

    if span < n:
        wave = np.concatenate([wave, np.zeros(n - span)])
    return wave


def ppg(
    duration: float = 30.0,
    fs: float = 100.0,
    bpm: float = 72.0,
    *,
    amplitude: float = 1.0,
    baseline_level: float = 100.0,
    noise: float = 0.0,
    drift: float = 0.0,
    respiration_bpm: float = 15.0,
    dicrotic: float = 0.35,
    jitter: float = 0.0,
    seed: int | None = 0,
) -> np.ndarray:
    """Generate a synthetic PPG trace.

    Args:
        duration: seconds.
        fs: sample rate in Hz.
        bpm: pulse rate.
        amplitude: pulsatile (AC) amplitude.
        baseline_level: DC offset, as a real sensor would report.
        noise: standard deviation of additive Gaussian noise.
        drift: amplitude of slow baseline wander (respiratory modulation).
        respiration_bpm: rate of that wander.
        dicrotic: diastolic wave height, 0 to 1.
        jitter: beat-interval randomness as a fraction of the interval — set
            above 0 to produce realistic pulse-rate variability.
        seed: RNG seed; ``None`` for non-deterministic output.

    Returns:
        The trace, ``int(duration * fs)`` samples long.
    """
    if duration <= 0 or fs <= 0:
        raise ValueError("duration and fs must be positive")
    if not 0 < bpm < 400:
        raise ValueError(f"implausible bpm: {bpm}")

    rng = np.random.default_rng(seed)
    total = int(round(duration * fs))
    signal = np.zeros(total)

    interval = 60.0 / bpm
    position = 0.0
    while True:
        beat = interval * (1.0 + jitter * rng.standard_normal()) if jitter else interval
        beat = max(beat, 0.2)
        n = int(round(beat * fs))
        start = int(round(position * fs))
        if start >= total:
            break
        template = pulse_template(n, dicrotic=dicrotic, fs=fs) * amplitude
        end = min(start + n, total)
        signal[start:end] += template[: end - start]
        position += beat

    t = np.arange(total) / fs
    if drift:
        signal += drift * np.sin(2 * np.pi * (respiration_bpm / 60.0) * t)
    signal += baseline_level
    if noise:
        signal += rng.normal(0.0, noise, total)
    return signal


def dual_channel(
    spo2: float = 98.0,
    duration: float = 30.0,
    fs: float = 100.0,
    bpm: float = 72.0,
    *,
    a: float = 110.0,
    b: float = 25.0,
    seed: int | None = 0,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Red and infrared traces engineered to yield a target SpO2.

    Inverts the calibration to pick the perfusion ratio that produces ``spo2``,
    then scales the red channel accordingly. Useful for testing the SpO2 path
    end to end — and, being circular by construction, useless as evidence that
    the estimate is physiologically correct.
    """
    ratio = (a - spo2) / b
    if ratio <= 0:
        raise ValueError(f"spo2={spo2} is unreachable with a={a}, b={b}")

    infrared = ppg(duration, fs, bpm, amplitude=1.0, baseline_level=100.0,
                   seed=seed, **kwargs)
    # perfusion_red = ratio * perfusion_ir, with both DC levels equal.
    red = ppg(duration, fs, bpm, amplitude=ratio, baseline_level=100.0,
              seed=seed, **kwargs)
    return red, infrared
