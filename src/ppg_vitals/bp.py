"""Cuffless blood-pressure estimation from PPG morphology.

Read this before using anything in this module.

**No pretrained model ships with this library, and that is deliberate.**

Cuffless BP from PPG alone is an open research problem, not a solved one. The
published literature reports impressive errors that repeatedly fail to
generalise, for three reasons worth knowing:

1. **Calibration leakage.** Many papers train and test on the same subjects.
   Per-subject models look excellent and tell you nothing about a new user.
   Splitting by *subject* usually doubles the reported error or worse.
2. **MIMIC's distribution is not yours.** MIMIC is ICU data — sedated, supine,
   often on vasoactive drugs. A model fitted there does not transfer to a
   healthy adult wearing a wristband.
3. **Predicting the mean scores well.** BP has a narrow distribution. A model
   that ignores its input and always predicts 120/80 achieves a deceptively
   low MAE. :func:`baseline_error` computes that number so you can check
   whether your model actually beats it — it frequently does not.

So this module gives you feature extraction, an honest train/evaluate loop with
subject-aware splitting, and that baseline. What it does not give you is a
number to put on a slide. Nothing here is a medical device.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FEATURE_NAMES, beat_features, summarise
from .filters import SignalError, bandpass
from .peaks import detect


@dataclass(frozen=True)
class Prediction:
    systolic: float
    diastolic: float

    def __str__(self) -> str:
        return f"{self.systolic:.0f}/{self.diastolic:.0f} mmHg"


@dataclass(frozen=True)
class Evaluation:
    """Errors in mmHg, alongside the constant-prediction baseline."""

    mae_systolic: float
    mae_diastolic: float
    baseline_mae_systolic: float
    baseline_mae_diastolic: float
    n: int

    @property
    def beats_baseline(self) -> bool:
        """Whether the model is doing anything at all."""
        return (
            self.mae_systolic < self.baseline_mae_systolic
            and self.mae_diastolic < self.baseline_mae_diastolic
        )

    def __str__(self) -> str:
        verdict = "beats baseline" if self.beats_baseline else "NO BETTER THAN A CONSTANT"
        return (
            f"MAE {self.mae_systolic:.1f}/{self.mae_diastolic:.1f} mmHg  "
            f"(baseline {self.baseline_mae_systolic:.1f}/"
            f"{self.baseline_mae_diastolic:.1f}) — {verdict}, n={self.n}"
        )


def extract(samples, fs: float) -> np.ndarray:
    """Feature vector for one PPG segment. NaNs when no complete beat is found."""
    filtered = bandpass(samples, fs)
    pulses = detect(filtered, fs)
    return summarise(beat_features(filtered, pulses))


def baseline_error(targets) -> tuple[float, float]:
    """MAE of always predicting the training median. The bar to clear."""
    targets = np.asarray(targets, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise SignalError("targets must have shape (n, 2) as [systolic, diastolic]")
    median = np.median(targets, axis=0)
    errors = np.abs(targets - median)
    return float(errors[:, 0].mean()), float(errors[:, 1].mean())


class RidgeBP:
    """Ridge regression from morphology features to systolic/diastolic.

    Deliberately linear. With a few hundred subjects and eight features, a
    linear model with regularisation is honest; a deep network on the same data
    mostly memorises subjects.
    """

    def __init__(self, alpha: float = 1.0):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.coef_ is not None

    def fit(self, features, targets) -> "RidgeBP":
        """Fit on feature vectors and ``[systolic, diastolic]`` targets."""
        X = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
            raise SignalError(
                f"features must have shape (n, {len(FEATURE_NAMES)}), got {X.shape}"
            )
        if y.ndim != 2 or y.shape[1] != 2:
            raise SignalError(f"targets must have shape (n, 2), got {y.shape}")
        if X.shape[0] != y.shape[0]:
            raise SignalError("features and targets must have the same length")

        finite = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(y), axis=1)
        X, y = X[finite], y[finite]
        if X.shape[0] < 2:
            raise SignalError("need at least two usable samples to fit")

        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        Xs = np.hstack([Xs, np.ones((Xs.shape[0], 1))])

        # Closed-form ridge; the bias column is left unpenalised.
        penalty = self.alpha * np.eye(Xs.shape[1])
        penalty[-1, -1] = 0.0
        self.coef_ = np.linalg.solve(Xs.T @ Xs + penalty, Xs.T @ y)
        return self

    def predict(self, features) -> np.ndarray:
        if not self.is_fitted:
            raise SignalError("model is not fitted — call fit() first")
        X = np.atleast_2d(np.asarray(features, dtype=float))
        Xs = (X - self.mean_) / self.scale_
        Xs = np.hstack([Xs, np.ones((Xs.shape[0], 1))])
        return Xs @ self.coef_

    def predict_one(self, features) -> Prediction:
        row = self.predict(features)[0]
        return Prediction(systolic=float(row[0]), diastolic=float(row[1]))


def evaluate(model: RidgeBP, features, targets) -> Evaluation:
    """Score a fitted model against the constant-prediction baseline."""
    X = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    finite = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(y), axis=1)
    X, y = X[finite], y[finite]
    if X.shape[0] == 0:
        raise SignalError("no usable evaluation samples")

    predictions = model.predict(X)
    errors = np.abs(predictions - y)
    base_sys, base_dia = baseline_error(y)

    return Evaluation(
        mae_systolic=float(errors[:, 0].mean()),
        mae_diastolic=float(errors[:, 1].mean()),
        baseline_mae_systolic=base_sys,
        baseline_mae_diastolic=base_dia,
        n=int(X.shape[0]),
    )


def subject_split(subjects, test_fraction: float = 0.3, seed: int = 0):
    """Split indices so no subject appears in both train and test.

    The single most important line of code in any cuffless-BP pipeline. Split
    by row instead and the same person's beats land on both sides, the model
    learns to recognise *them* rather than their blood pressure, and the
    reported error becomes meaningless.

    Returns:
        ``(train_idx, test_idx)`` as integer arrays.
    """
    subjects = np.asarray(subjects)
    unique = np.unique(subjects)
    if unique.size < 2:
        raise SignalError("need at least two subjects for a subject-aware split")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_test = max(1, int(round(unique.size * test_fraction)))
    test_subjects = set(shuffled[:n_test].tolist())

    mask = np.array([s in test_subjects for s in subjects])
    return np.flatnonzero(~mask), np.flatnonzero(mask)
