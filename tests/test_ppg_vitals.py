import numpy as np
import pytest

from ppg_vitals import analyse, bp, features, filters, peaks, quality, rate, spo2, synth
from ppg_vitals.filters import SignalError

FS = 100.0


# ------------------------------------------------------------------- filters


def test_bandpass_removes_baseline_drift():
    signal = synth.ppg(30, FS, 72, drift=50.0)
    out = filters.bandpass(signal, FS)
    # The DC offset and slow wander should be gone.
    assert abs(float(np.mean(out))) < 0.1
    assert float(np.std(out)) < float(np.std(signal))


def test_bandpass_preserves_the_pulse():
    signal = synth.ppg(30, FS, 72)
    out = filters.bandpass(signal, FS)
    # Peak count should survive filtering.
    assert len(peaks.find_peaks(out, FS)) >= 30


def test_bandpass_is_zero_phase():
    # filtfilt must not shift peaks; a shift would corrupt every interval.
    signal = synth.ppg(20, FS, 60)
    out = filters.bandpass(signal, FS)
    raw_peaks = peaks.find_peaks(signal - signal.mean(), FS)
    filt_peaks = peaks.find_peaks(out, FS)
    n = min(raw_peaks.size, filt_peaks.size)
    assert n > 5
    assert np.max(np.abs(raw_peaks[:n] - filt_peaks[:n])) <= 2


@pytest.mark.parametrize(
    "bad", [[], [1, 2, np.nan], [[1, 2], [3, 4]], [1, 2, np.inf]]
)
def test_bad_signals_rejected(bad):
    with pytest.raises(SignalError):
        filters.validate(bad, FS)


def test_negative_sample_rate_rejected():
    with pytest.raises(SignalError):
        filters.validate([1.0] * 100, -1)


def test_cutoff_above_nyquist_rejected():
    with pytest.raises(SignalError, match="Nyquist"):
        filters.bandpass(synth.ppg(10, 20.0, 72), 20.0, high_hz=15.0)


def test_short_segment_gives_a_useful_error():
    with pytest.raises(SignalError, match="too short"):
        filters.bandpass(np.zeros(10), FS)


def test_normalise_handles_constant_signal():
    assert np.allclose(filters.normalise(np.full(50, 3.0)), 0.0)


def test_resample_changes_length_proportionally():
    out = filters.resample(synth.ppg(10, FS, 72), FS, 50.0)
    assert out.size == 500


# --------------------------------------------------------------------- peaks


@pytest.mark.parametrize("bpm", [45, 60, 72, 90, 120, 150])
def test_peak_count_matches_generated_rate(bpm):
    signal = synth.ppg(60, FS, bpm)
    found = peaks.find_peaks(filters.bandpass(signal, FS), FS)
    assert abs(len(found) - bpm) <= 2  # 60s at `bpm` -> ~bpm beats


def test_dicrotic_notch_is_not_counted_as_a_beat():
    # A strong reflected wave is the classic cause of doubled heart rate.
    signal = synth.ppg(30, FS, 60, dicrotic=0.8)
    found = peaks.find_peaks(filters.bandpass(signal, FS), FS)
    assert 28 <= len(found) <= 32, f"got {len(found)}, expected ~30"


def test_feet_precede_their_peaks():
    pulses = peaks.detect(filters.bandpass(synth.ppg(30, FS, 72), FS), FS)
    assert len(pulses) > 20
    assert np.all(pulses.feet < pulses.peaks)


def test_flat_signal_has_no_peaks():
    assert peaks.find_peaks(np.zeros(1000), FS).size == 0


def test_inverted_bpm_bounds_rejected():
    with pytest.raises(SignalError):
        peaks.find_peaks(np.random.default_rng(0).normal(size=500), FS,
                         min_bpm=200, max_bpm=50)


# ---------------------------------------------------------------------- rate


@pytest.mark.parametrize("bpm", [50, 72, 100, 140])
def test_pulse_rate_recovers_generated_rate(bpm):
    report = analyse(synth.ppg(60, FS, bpm), FS)
    assert report.pulse_rate.bpm == pytest.approx(bpm, abs=2)


def test_pulse_rate_is_none_for_flat_signal():
    result = rate.pulse_rate(peaks.Pulses(np.empty(0, int), np.empty(0, int), FS))
    assert result.bpm is None
    assert not result.is_valid


def test_prv_withheld_when_too_few_beats():
    # 10 seconds at 60 bpm is 10 beats — below the 20-beat floor.
    report = analyse(synth.ppg(10, FS, 60), FS)
    assert report.variability.sdnn_ms is None
    assert report.variability.rmssd_ms is None


def test_prv_reported_with_enough_beats():
    report = analyse(synth.ppg(60, FS, 72, jitter=0.05), FS)
    assert report.variability.sdnn_ms is not None
    assert report.variability.sdnn_ms > 0


def test_jitter_increases_variability():
    steady = analyse(synth.ppg(60, FS, 72, jitter=0.0), FS).variability
    jittery = analyse(synth.ppg(60, FS, 72, jitter=0.08), FS).variability
    assert jittery.sdnn_ms > steady.sdnn_ms


def test_impossible_intervals_are_discarded():
    # Peaks at 0s and 30s imply 2 bpm — outside the physiological window.
    pulses = peaks.Pulses(np.array([0, 3000]), np.array([0, 2900]), FS)
    assert rate.clean_intervals(pulses).size == 0


# ------------------------------------------------------------------- quality


def test_clean_signal_scores_well():
    report = analyse(synth.ppg(30, FS, 72), FS)
    assert report.quality.is_acceptable
    assert report.quality.score > 0.6


def test_noise_scores_badly():
    rng = np.random.default_rng(0)
    noise = rng.normal(100.0, 10.0, int(30 * FS))
    report = analyse(noise, FS)
    assert not report.quality.is_acceptable


def test_vitals_withheld_when_quality_is_poor():
    rng = np.random.default_rng(1)
    report = analyse(rng.normal(100.0, 10.0, int(30 * FS)), FS)
    assert not report.is_reliable
    assert "withheld" in report.summary()


def test_quality_components_are_bounded():
    q = analyse(synth.ppg(30, FS, 72), FS).quality
    for value in (q.score, q.perfusion, q.regularity, q.template):
        assert 0.0 <= value <= 1.0


def test_weak_perfusion_lowers_the_score():
    strong = analyse(synth.ppg(30, FS, 72, amplitude=2.0), FS).quality
    weak = analyse(synth.ppg(30, FS, 72, amplitude=0.02), FS).quality
    assert weak.perfusion < strong.perfusion


# -------------------------------------------------------------------- spo2


@pytest.mark.parametrize("target", [95.0, 97.0, 99.0])
def test_spo2_round_trips_through_the_default_calibration(target):
    red, ir = synth.dual_channel(spo2=target, duration=30, fs=FS)
    result = spo2.estimate(red, ir, FS)
    assert result.is_valid
    assert result.spo2 == pytest.approx(target, abs=1.5)


def test_spo2_flags_uncalibrated_defaults():
    red, ir = synth.dual_channel(spo2=98.0, duration=30, fs=FS)
    assert spo2.estimate(red, ir, FS).calibrated is False
    assert spo2.estimate(red, ir, FS, a=105.0, b=22.0).calibrated is True


def test_mismatched_channel_lengths_rejected():
    red, ir = synth.dual_channel(duration=30, fs=FS)
    with pytest.raises(SignalError, match="same length"):
        spo2.estimate(red, ir[:-10], FS)


def test_out_of_range_result_is_withheld_not_clamped():
    # Equal channels give R = 1 -> 110 - 25 = 85; push a to make it unphysical.
    red, ir = synth.dual_channel(spo2=98.0, duration=30, fs=FS)
    result = spo2.estimate(red, ir, FS, a=200.0, b=25.0)
    assert result.spo2 is None
    assert result.ratio is not None  # the raw ratio is still reported


def test_calibrate_recovers_known_coefficients():
    ratios = np.linspace(0.4, 1.2, 12)
    a_true, b_true = 108.0, 23.0
    references = a_true - b_true * ratios
    a, b = spo2.calibrate(ratios, references)
    assert a == pytest.approx(a_true, abs=0.01)
    assert b == pytest.approx(b_true, abs=0.01)


def test_calibrate_rejects_degenerate_input():
    with pytest.raises(SignalError):
        spo2.calibrate([0.5], [98.0])
    with pytest.raises(SignalError, match="identical"):
        spo2.calibrate([0.5, 0.5, 0.5], [98.0, 97.0, 96.0])


# ----------------------------------------------------------------- features


def test_features_extracted_for_each_complete_beat():
    report = analyse(synth.ppg(30, FS, 60), FS)
    # ~30 beats, minus the last (no following foot).
    assert 25 <= len(report.beats) <= 30


def test_feature_values_are_physiological():
    report = analyse(synth.ppg(30, FS, 60), FS)
    for beat in report.beats:
        assert 0.0 < beat.upstroke_time < 0.6
        assert 0.5 < beat.pulse_duration < 1.5
        assert 0.0 <= beat.augmentation_index <= 1.0
        assert 0.0 <= beat.area_ratio <= 1.0
        assert beat.width_75 <= beat.width_50 <= beat.width_25


def test_summarise_of_no_beats_is_all_nan():
    assert np.all(np.isnan(features.summarise([])))


def test_stiffer_arteries_lower_the_augmentation_index():
    soft = features.summarise(analyse(synth.ppg(30, FS, 60, dicrotic=0.6), FS).beats)
    stiff = features.summarise(analyse(synth.ppg(30, FS, 60, dicrotic=0.1), FS).beats)
    idx = features.FEATURE_NAMES.index("augmentation_index")
    assert stiff[idx] < soft[idx]


# ----------------------------------------------------------------------- bp


def make_dataset(n_subjects=20, per_subject=4, seed=0):
    rng = np.random.default_rng(seed)
    X, y, subjects = [], [], []
    for s in range(n_subjects):
        systolic = rng.uniform(100, 160)
        diastolic = systolic * 0.65
        for _ in range(per_subject):
            X.append(rng.normal(size=len(features.FEATURE_NAMES)))
            y.append([systolic, diastolic])
            subjects.append(s)
    return np.array(X), np.array(y), np.array(subjects)


def test_fit_and_predict_shapes():
    X, y, _ = make_dataset()
    model = bp.RidgeBP().fit(X, y)
    assert model.is_fitted
    assert model.predict(X).shape == y.shape


def test_predict_before_fit_raises():
    with pytest.raises(SignalError, match="not fitted"):
        bp.RidgeBP().predict(np.zeros((1, len(features.FEATURE_NAMES))))


def test_wrong_feature_count_rejected():
    with pytest.raises(SignalError, match="shape"):
        bp.RidgeBP().fit(np.zeros((10, 3)), np.zeros((10, 2)))


def test_mismatched_lengths_rejected():
    with pytest.raises(SignalError, match="same length"):
        bp.RidgeBP().fit(np.zeros((10, len(features.FEATURE_NAMES))), np.zeros((5, 2)))


def test_rows_with_nan_are_dropped_not_propagated():
    X, y, _ = make_dataset()
    X[0, 0] = np.nan
    model = bp.RidgeBP().fit(X, y)
    assert np.all(np.isfinite(model.predict(X[1:])))


def test_subject_split_has_no_leakage():
    _, _, subjects = make_dataset()
    train, test = bp.subject_split(subjects, test_fraction=0.3, seed=1)
    assert set(subjects[train]).isdisjoint(set(subjects[test]))
    assert train.size > 0 and test.size > 0


def test_subject_split_needs_two_subjects():
    with pytest.raises(SignalError):
        bp.subject_split(np.zeros(10, dtype=int))


def test_baseline_error_is_reported_for_comparison():
    _, y, _ = make_dataset()
    sys_mae, dia_mae = bp.baseline_error(y)
    assert sys_mae > 0 and dia_mae > 0


def test_evaluation_flags_a_model_that_does_not_beat_the_baseline():
    # Random features carry no signal, so the model should not beat a constant
    # on held-out subjects. This is the honesty check the README talks about.
    X, y, subjects = make_dataset(n_subjects=30, seed=3)
    train, test = bp.subject_split(subjects, seed=3)
    model = bp.RidgeBP(alpha=1.0).fit(X[train], y[train])
    result = bp.evaluate(model, X[test], y[test])
    assert not result.beats_baseline
    assert "NO BETTER THAN A CONSTANT" in str(result)


def test_extract_returns_one_value_per_feature():
    vector = bp.extract(synth.ppg(30, FS, 72), FS)
    assert vector.shape == (len(features.FEATURE_NAMES),)
    assert np.all(np.isfinite(vector))


# ------------------------------------------------------------------ pipeline


def test_report_summary_is_readable():
    text = analyse(synth.ppg(60, FS, 72, jitter=0.04), FS).summary()
    assert "bpm" in text and "quality" in text


def test_analyse_rejects_unusable_input():
    with pytest.raises(SignalError):
        analyse([], FS)


def test_works_at_other_sample_rates():
    for fs in (25.0, 50.0, 125.0, 250.0):
        report = analyse(synth.ppg(30, fs, 72), fs)
        assert report.pulse_rate.bpm == pytest.approx(72, abs=3), f"failed at {fs} Hz"
