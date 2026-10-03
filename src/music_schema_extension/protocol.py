"""Shared recording-level numerical policies, with no model dependencies."""

import hashlib
import json
import numpy as np

PROTOCOL_VERSION = "paper-v1-recording-average"


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def consecutive_starts(n_samples, window_samples):
    if n_samples <= 0 or window_samples <= 0:
        raise ValueError("Audio and window lengths must be positive")
    if n_samples <= window_samples:
        return [0]
    starts = list(range(0, n_samples - window_samples + 1, window_samples))
    tail = n_samples - window_samples
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def consecutive_windows(waveform, window_samples):
    """Native consecutive windows with a unique end tail; repeat short audio."""
    audio = np.asarray(waveform)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono waveform")
    for start in consecutive_starts(len(audio), window_samples):
        yield (
            np.resize(audio, window_samples)
            if len(audio) < window_samples
            else audio[start : start + window_samples]
        )


def average_predictions(window_predictions, clip=False):
    predictions = np.asarray(window_predictions, dtype=np.float64)
    if (
        predictions.ndim != 2
        or not len(predictions)
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Expected finite windows by attributes matrix")
    mean = predictions.mean(axis=0)
    return np.clip(mean, 0, 1) if clip else mean


def fit_ridge(features, labels, penalty=0.0):
    """Mean recording MSE + penalty*||W||², with an unpenalized intercept.

    Each input row is one recording's mean feature vector. Missing permitted
    labels may be NaN; each output is fitted on its observed recordings.
    """
    x, y = np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    scalar = y.ndim == 1
    if scalar:
        y = y[:, None]
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or not len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid recording feature/label matrices")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Penalty must be finite and nonnegative")
    w, b = np.empty((x.shape[1], y.shape[1])), np.empty(y.shape[1])
    for j in range(y.shape[1]):
        observed = np.isfinite(y[:, j])
        if not observed.any():
            raise ValueError(f"No fitting labels for output {j}")
        a, target = x[observed], y[observed, j]
        xm, ym = a.mean(axis=0), target.mean()
        a, target = a - xm, target - ym
        if penalty == 0:
            weights = np.linalg.lstsq(a, target, rcond=1e-12)[0]
        elif len(a) <= a.shape[1]:
            weights = a.T @ np.linalg.solve(
                a @ a.T + len(a) * penalty * np.eye(len(a)), target
            )
        else:
            weights = np.linalg.solve(
                a.T @ a + len(a) * penalty * np.eye(a.shape[1]), a.T @ target
            )
        w[:, j], b[j] = weights, ym - xm @ weights
    return (w[:, 0], b[0]) if scalar else (w, b)


def selection_score(base_rmse, simulated_target_rmse):
    """Paper deeper selection uses the 51:7 schema weighting."""
    return (51 * float(base_rmse) + 7 * float(simulated_target_rmse)) / 58
