<div align="center">

# ppg-vitals

**Heart rate, pulse-rate variability, SpO₂ and blood-pressure features from a raw PPG waveform.**

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square" alt="MIT" /></a>
  <img src="https://img.shields.io/badge/tests-62%20passing-30a46c?style=flat-square" alt="62 tests" />
  <img src="https://img.shields.io/badge/deps-numpy%20%2B%20scipy-3e63dd?style=flat-square" alt="numpy + scipy" />
</p>

<img src="docs/demo.svg" width="640" alt="ppg-vitals reporting vitals from a good recording and withholding them from a bad one" />

</div>

---

## What It Does

A photoplethysmography sensor shines light into skin and measures what comes
back. Blood volume rises and falls with every heartbeat, so the returned signal
pulses — and buried in that pulse are heart rate, its variability, blood oxygen
saturation, and clues about arterial stiffness.

Getting those numbers out is mostly signal processing, and mostly about knowing
when *not* to answer.

```python
from ppg_vitals import analyse

report = analyse(samples, fs=100)

if report.is_reliable:
    print(report.pulse_rate.bpm)        # 72.0
    print(report.variability.rmssd_ms)  # 43.2
else:
    print(report.summary())             # "Signal quality 0.39 — vitals withheld."
```

## Install

```bash
pip install ppg-vitals
```

## Try It Without A Sensor

```bash
ppg-vitals --demo --fs 100
```

Runs the full pipeline on a synthetic waveform. The generator is in
[`synth.py`](src/ppg_vitals/synth.py) and is **explicitly not physiological
data** — it exists so the tests can be deterministic, and no accuracy claim in
this repo rests on it.

## The Part That Matters: Knowing When To Shut Up

This is the design decision the whole library is built around.

A finger shifting on the sensor produces a waveform that looks completely
plausible and yields a confident, entirely wrong heart rate. Nothing downstream
can tell the difference — the numbers come out clean either way. So quality is
measured *first*, and bad segments return nothing at all.

Three independent checks, each catching what the others miss:

| Check | Catches |
| :--- | :--- |
| **Perfusion index** | Cold fingers, loose strap, poor placement — the sensor is barely seeing blood |
| **Regularity** | Motion artefact producing wildly uneven beat spacing |
| **Template match** | Corruption that keeps regular timing but distorts beat shape |

They combine as a **weighted geometric mean, not an arithmetic one**, and that
detail is load-bearing. White noise scores *0.81 on template similarity* —
windows cut around detected peaks all contain a bump in the middle, so they
correlate with one another. An arithmetic mean rated pure noise as usable on the
strength of that. The geometric mean requires every check to pass:

```
                     perfusion  regularity  template   score
clean recording           0.38        0.88      1.00    0.75  ✅ reported
white noise               1.00        0.06      0.81    0.39  ❌ withheld
```

There is a test asserting noise is rejected. It failed when I first wrote it,
which is how the arithmetic mean got found.

## What's In Here

| Module | What it does |
| :--- | :--- |
| [`filters`](src/ppg_vitals/filters.py) | Zero-phase Butterworth bandpass (0.5–8 Hz), baseline extraction, resampling |
| [`peaks`](src/ppg_vitals/peaks.py) | Systolic peak and pulse-foot detection |
| [`quality`](src/ppg_vitals/quality.py) | The three-part signal quality index above |
| [`rate`](src/ppg_vitals/rate.py) | Pulse rate and time-domain PRV (SDNN, RMSSD, pNN50) |
| [`spo2`](src/ppg_vitals/spo2.py) | Ratio-of-ratios saturation, plus a calibration fitter |
| [`features`](src/ppg_vitals/features.py) | Per-beat morphology: upstroke time, pulse widths, augmentation index |
| [`bp`](src/ppg_vitals/bp.py) | Blood-pressure features, a ridge model, and an honest evaluation loop |
| [`synth`](src/ppg_vitals/synth.py) | Synthetic waveform generator for tests and demos |

### Why zero-phase filtering

`filtfilt` runs the filter forwards then backwards. It costs twice the compute
and doubles the effective order — but leaves **zero phase distortion**. A
phase shift would move every systolic peak, and every interval-derived metric
(rate, SDNN, RMSSD) would be quietly wrong in a way nothing would flag.

### Why it's PRV, not HRV

Beat intervals from PPG are **pulse-rate variability**. HRV is defined on R-R
intervals from an ECG. PRV tracks HRV closely at rest and diverges with
movement and vasomotor tone, so the fields are named `prv`-style deliberately.
Below 20 beats every variability field returns `None` — short-window PRV is one
of the easiest ways to publish a meaningless number.

## SpO₂ ⚠️

```
R = (AC_red / DC_red) / (AC_ir / DC_ir)
SpO₂ = A - B · R
```

**The defaults (A=110, B=25) will be wrong for your hardware.** Real pulse
oximeters derive these from clinical calibration against arterial co-oximetry,
across controlled desaturation in human volunteers. Uncalibrated output is a
*trend*, never a measurement — and the CLI labels it as such.

If you have reference readings, fit your own:

```python
from ppg_vitals import spo2
a, b = spo2.calibrate(ratios, reference_readings)
```

Out-of-range results return `None` rather than being clamped to 100%. A device
that reports a healthy number when its model has broken down is worse than one
that reports nothing.

## Blood Pressure ⚠️⚠️

**No pretrained model ships with this library, deliberately.**

Cuffless BP from PPG alone is an open research problem. The literature reports
impressive errors that repeatedly fail to generalise, for three reasons worth
knowing before you trust any of it:

1. **Calibration leakage.** Many papers train and test on the same subjects.
   Split by *subject* instead and the error typically doubles. `bp.subject_split()`
   exists for exactly this, and it's the most important function in the module.
2. **MIMIC is not your users.** It's ICU data — sedated, supine, often on
   vasoactive drugs. Models fitted there don't transfer to a healthy adult
   wearing a wristband.
3. **Predicting the mean scores well.** BP has a narrow distribution, so a model
   that ignores its input entirely and always says 120/80 gets a deceptively low
   MAE. `bp.baseline_error()` computes that number, and `evaluate()` prints
   **`NO BETTER THAN A CONSTANT`** when your model fails to beat it.

```python
from ppg_vitals import bp

train, test = bp.subject_split(subject_ids)       # never split by row
model = bp.RidgeBP().fit(X[train], y[train])
print(bp.evaluate(model, X[test], y[test]))
# MAE 8.4/5.1 mmHg  (baseline 11.2/6.9) — beats baseline, n=180
```

**None of this is a medical device.** Do not use it to make a clinical decision.

## Background

This grew out of my senior design project at the University of Sharjah —
*Mobile Vitals*, a wearable measuring HR, BP and SpO₂ from PPG, built with
Majid M. Almheiri and Firas Obieda Abu-Bader under the supervision of
Dr. Bassel Soudan.

That project was ESP32 firmware, a BLE link, a Flutter app and a cloud model,
and it belongs to the three of us. **This library is not that project.** It is a
clean-room reimplementation of the signal-processing core, written from the
published methods as a standalone, tested, dependency-light package. It shares
no code with the original and makes no claim on my teammates' work.

## Development

```bash
git clone https://github.com/AbdullahKaddoura/ppg-vitals.git && cd ppg-vitals
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

62 tests, covering the failure modes rather than the happy path: pulse rate
recovery at six heart rates and four sample rates, the dicrotic notch *not*
being counted as a second beat, noise rejection, SpO₂ round-tripping and
out-of-range withholding, and subject-split leakage.

## References

- Allen (2007), *Physiol Meas* — PPG and its applications, the standard review
- Elgendi (2012), *Curr Cardiol Rev* — PPG signal analysis and morphology
- Shaffer & Ginsberg (2017), *Front Public Health* — HRV metrics and norms
- Schäfer & Vagedes (2013), *Int J Cardiol* — how far PRV can stand in for HRV
- Mukkamala et al. (2015), *IEEE Trans Biomed Eng* — cuffless BP, and its limits

## License

MIT
