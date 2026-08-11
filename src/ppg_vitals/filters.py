"""Pre-processing for photoplethysmography waveforms.

A raw PPG trace is a small pulsatile signal (AC, ~1% of the total) riding on a
large, drifting baseline (DC). Almost every downstream step — peak detection,
morphology, SpO2 — depends on separating those two cleanly, so this module is
where most of the accuracy is won or lost.

Frequency content worth knowing:

* **0.0 – 0.5 Hz** — baseline wander: respiration, venous pooling, the sensor
  settling against skin. Removed.
* **0.5 – 8 Hz** — the pulse itself. A 0.5 Hz lower edge keeps pulse rates down
  to 30 bpm; the 8 Hz upper edge preserves the dicrotic notch, which carries the
  morphology features used for blood-pressure estimation.
* **> 8 Hz** — sensor noise and mains hum. Removed.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

DEFAULT_LOW_HZ = 0.5
DEFAULT_HIGH_HZ = 8.0
DEFAULT_ORDER = 4


class SignalError(ValueError):
    """The input isn't a usable PPG segment."""


def _as_array(samples) -> np.ndarray:
    array = np.asarray(samples, dtype=float).squeeze()
    if array.ndim != 1:
        raise SignalError(f"expected a 1-D signal, got shape {array.shape}")
    if array.size == 0:
        raise SignalError("signal is empty")
    if not np.all(np.isfinite(array)):
        raise SignalError("signal contains NaN or inf")
    return array


def validate(samples, fs: float) -> np.ndarray:
    """Coerce to a finite 1-D float array and sanity-check the sample rate."""
    if fs <= 0:
        raise SignalError(f"sample rate must be positive, got {fs}")
    return _as_array(samples)


def bandpass(
    samples,
    fs: float,
    low_hz: float = DEFAULT_LOW_HZ,
    high_hz: float = DEFAULT_HIGH_HZ,
    order: int = DEFAULT_ORDER,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass.

    Uses ``filtfilt``, which runs the filter forwards then backwards. That
    doubles the effective order but leaves **zero phase distortion** — essential
    here, because a phase shift would move the systolic peaks and quietly
    corrupt every interval-derived metric.

    Raises:
        SignalError: if the band is invalid for this sample rate, or the segment
            is too short for ``filtfilt``'s edge padding.
    """
    array = validate(samples, fs)
    nyquist = fs / 2.0

    if not 0 < low_hz < high_hz:
        raise SignalError(f"need 0 < low_hz < high_hz, got {low_hz} and {high_hz}")
    if high_hz >= nyquist:
        raise SignalError(
            f"high_hz ({high_hz}) must be below Nyquist ({nyquist}). "
            f"Sample faster, or lower the cutoff."
        )

    # filtfilt pads by 3 * max(len(a), len(b)); below that it raises a bare
    # ValueError, so check here and say something useful instead.
    padlen = 3 * (2 * order + 1)
    if array.size <= padlen:
        raise SignalError(
            f"segment too short: {array.size} samples, need more than {padlen} "
            f"for an order-{order} filter (about {padlen / fs:.1f}s at {fs} Hz)"
        )

    sos = sps.butter(order, [low_hz / nyquist, high_hz / nyquist], btype="band", output="sos")
    return sps.sosfiltfilt(sos, array)


def baseline(samples, fs: float, cutoff_hz: float = DEFAULT_LOW_HZ) -> np.ndarray:
    """The slow-moving DC component — what ``bandpass`` throws away.

    Needed on its own for SpO2, where the ratio-of-ratios divides the pulsatile
    amplitude by exactly this baseline.
    """
    array = validate(samples, fs)
    nyquist = fs / 2.0
    if cutoff_hz >= nyquist:
        raise SignalError(f"cutoff ({cutoff_hz}) must be below Nyquist ({nyquist})")

    padlen = 3 * (2 * DEFAULT_ORDER + 1)
    if array.size <= padlen:
        raise SignalError(f"segment too short: {array.size} samples, need > {padlen}")

    sos = sps.butter(DEFAULT_ORDER, cutoff_hz / nyquist, btype="low", output="sos")
    return sps.sosfiltfilt(sos, array)


def normalise(samples) -> np.ndarray:
    """Scale to zero mean and unit standard deviation.

    Returns zeros for a constant signal rather than dividing by zero.
    """
    array = _as_array(samples)
    sd = float(np.std(array))
    if sd == 0:
        return np.zeros_like(array)
    return (array - float(np.mean(array))) / sd


def resample(samples, fs_in: float, fs_out: float) -> np.ndarray:
    """Resample to a new rate. Useful because sensors rarely agree on one."""
    array = validate(samples, fs_in)
    if fs_out <= 0:
        raise SignalError(f"target rate must be positive, got {fs_out}")
    if fs_in == fs_out:
        return array
    n_out = int(round(array.size * fs_out / fs_in))
    if n_out < 1:
        raise SignalError("resampling would leave fewer than one sample")
    return sps.resample(array, n_out)
