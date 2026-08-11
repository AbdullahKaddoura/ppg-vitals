"""Peripheral oxygen saturation from dual-wavelength PPG.

Oxygenated and deoxygenated haemoglobin absorb red (~660 nm) and infrared
(~940 nm) light differently. Comparing how strongly the *pulsatile* part of each
channel is attenuated therefore reveals saturation — and because only the
pulsatile part is used, tissue, bone and pigmentation cancel out.

The ratio of ratios:

    R = (AC_red / DC_red) / (AC_ir / DC_ir)

    SpO2 = A - B * R

⚠️ **The coefficients A and B are device-specific.** Real pulse oximeters derive
them from clinical calibration studies against arterial co-oximetry across
controlled desaturation in human volunteers. The defaults here are the widely
published textbook approximation (A=110, B=25) and will be **wrong for your
hardware**. Treat any absolute number from an uncalibrated sensor as a trend
indicator, never as a clinical measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import SignalError, bandpass, baseline, validate

# Textbook empirical calibration. Replace after calibrating your own device.
DEFAULT_A = 110.0
DEFAULT_B = 25.0

# Physiologically plausible reporting range. Values above 100 are unphysical;
# below 70 the linear approximation has no validity at all.
MIN_SPO2 = 70.0
MAX_SPO2 = 100.0


@dataclass(frozen=True)
class Saturation:
    spo2: float | None          # percent, or None when unreliable
    ratio: float | None         # the raw R, useful for calibration
    ac_red: float
    dc_red: float
    ac_ir: float
    dc_ir: float
    calibrated: bool            # False when the default coefficients were used

    @property
    def is_valid(self) -> bool:
        return self.spo2 is not None


def _ac_dc(channel, fs: float) -> tuple[float, float]:
    """Pulsatile amplitude and baseline level for one wavelength."""
    array = validate(channel, fs)
    ac_component = bandpass(array, fs)
    dc_component = baseline(array, fs)

    # A robust peak-to-peak: percentiles rather than min/max, so a single
    # spike cannot inflate the amplitude.
    ac = float(np.percentile(ac_component, 95) - np.percentile(ac_component, 5))
    dc = float(np.mean(dc_component))
    return ac, dc


def ratio_of_ratios(red, infrared, fs: float) -> tuple[float | None, dict]:
    """Compute R. Returns ``(None, components)`` when it cannot be trusted."""
    ac_red, dc_red = _ac_dc(red, fs)
    ac_ir, dc_ir = _ac_dc(infrared, fs)

    components = {
        "ac_red": ac_red, "dc_red": dc_red,
        "ac_ir": ac_ir, "dc_ir": dc_ir,
    }

    # Any zero denominator means the sensor saw nothing usable on that channel.
    if dc_red == 0 or dc_ir == 0 or ac_ir == 0:
        return None, components

    perfusion_red = ac_red / abs(dc_red)
    perfusion_ir = ac_ir / abs(dc_ir)
    if perfusion_ir == 0:
        return None, components

    return perfusion_red / perfusion_ir, components


def estimate(
    red,
    infrared,
    fs: float,
    a: float = DEFAULT_A,
    b: float = DEFAULT_B,
) -> Saturation:
    """Estimate SpO2 from synchronised red and infrared traces.

    Args:
        red: red-channel samples (~660 nm).
        infrared: infrared-channel samples (~940 nm), same length and clock.
        a, b: calibration coefficients. Leave at the defaults only for relative
            trends — see the module docstring.

    Returns:
        A :class:`Saturation`. ``spo2`` is ``None`` when the ratio could not be
        computed or falls outside the physiological range, which is the correct
        answer far more often than a plausible-looking number.
    """
    red = validate(red, fs)
    infrared = validate(infrared, fs)
    if red.size != infrared.size:
        raise SignalError(
            f"channels must be the same length: {red.size} vs {infrared.size}"
        )

    ratio, parts = ratio_of_ratios(red, infrared, fs)
    calibrated = not (a == DEFAULT_A and b == DEFAULT_B)

    if ratio is None:
        return Saturation(spo2=None, ratio=None, calibrated=calibrated, **parts)

    value = a - b * ratio
    if not (MIN_SPO2 <= value <= MAX_SPO2):
        # Out of range means the model has broken down — report nothing rather
        # than clamping to 100% and looking healthy.
        return Saturation(spo2=None, ratio=ratio, calibrated=calibrated, **parts)

    return Saturation(spo2=float(value), ratio=float(ratio), calibrated=calibrated, **parts)


def calibrate(ratios, references) -> tuple[float, float]:
    """Least-squares fit of A and B from paired (R, reference SpO2) samples.

    ``references`` must come from a calibrated instrument measuring the same
    subject at the same moment. Spanning a range of saturations matters — a fit
    across 96–99% will not extrapolate to hypoxaemia, which is the range that
    actually matters clinically.

    Returns:
        ``(a, b)`` for ``SpO2 = a - b * R``.
    """
    ratios = np.asarray(ratios, dtype=float)
    references = np.asarray(references, dtype=float)

    if ratios.size != references.size:
        raise SignalError("ratios and references must be the same length")
    if ratios.size < 2:
        raise SignalError("need at least two calibration points")
    if np.ptp(ratios) == 0:
        raise SignalError("all ratios identical — cannot fit a slope")

    slope, intercept = np.polyfit(ratios, references, 1)
    return float(intercept), float(-slope)
