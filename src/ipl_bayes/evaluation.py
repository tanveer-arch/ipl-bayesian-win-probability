"""Evaluation metrics and cross-validation fold generators.

Metrics are computed on posterior-mean probabilities (one point summary
per row), matching ``scripts/fit_models.py::test_metrics``.

Expected Calibration Error (ECE) definition used here
------------------------------------------------------
10 equal-width bins over predicted probability [0, 1]. For each bin
``b`` with ``n_b`` rows, predicted mean ``pbar_b`` and observed win rate
``obar_b``:

    ECE = sum_b (n_b / n) * |obar_b - pbar_b|

i.e. the bin-size-weighted mean absolute gap between observed and
predicted probability. Bins with no rows contribute 0.

Fold generators
---------------
All generators yield ``(train_idx, test_idx)`` as NumPy integer arrays
of *positional* indices into the dataframe passed in. Never random row
splits: rows from the same match share a label and are strongly
correlated, so a random split would leak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold


def evaluate_probabilities(y_true, p_mean, *, threshold: float = 0.5) -> dict:
    """AUC, log-loss, Brier score, accuracy at ``threshold``, ECE, ``n``.

    ``y_true``: 0/1 labels. ``p_mean``: predicted probabilities in
    [0, 1]. Probabilities are clipped to [1e-15, 1 - 1e-15] before
    log-loss only (sklearn's ``log_loss`` does this internally; the clip
    is stated here so the value is reproducible by hand).
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(p_mean, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs p {p.shape}")
    if y.size == 0:
        raise ValueError("empty input")
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("y_true must be 0/1")
    return {
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(((p >= threshold).astype(int) == y).mean()),
        "ece": float(_ece(y, p, n_bins=10)),
        "n": int(y.size),
    }


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Bin-size-weighted mean |observed - predicted|, equal-width bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p < hi) if b < n_bins - 1 else (p >= lo) & (p <= hi)
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        total += (n_b / y.size) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return total


def calibration_curve_data(y_true, p, n_bins: int = 10) -> pd.DataFrame:
    """Per-bin calibration table: bin edges, n, mean predicted, observed rate.

    Columns: ``bin_lo, bin_hi, n, mean_predicted, observed_rate``.
    Empty bins are kept with ``n == 0`` and NaN rates. Equal-width bins
    over [0, 1]; the last bin is closed on the right (p == 1.0 included).
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p < hi) if b < n_bins - 1 else (p >= lo) & (p <= hi)
        n_b = int(mask.sum())
        rows.append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "n": n_b,
                "mean_predicted": float(p[mask].mean()) if n_b else np.nan,
                "observed_rate": float(y[mask].mean()) if n_b else np.nan,
            }
        )
    return pd.DataFrame(rows)


def season_folds(df: pd.DataFrame):
    """Leave-one-season-out folds over every season present in ``df``.

    Yields ``(train_idx, test_idx)`` positional index arrays; the test
    fold is one whole season, the train fold is all other seasons.
    """
    seasons = sorted(df["season_year"].unique())
    pos = np.arange(len(df))
    season = df["season_year"].to_numpy()
    for s in seasons:
        test_mask = season == s
        yield pos[~test_mask], pos[test_mask]


def match_grouped_folds(df: pd.DataFrame, n_splits: int = 5):
    """5-fold CV grouped by match (``GroupKFold`` on ``match_id``).

    No match appears in both train and test of a fold. Yields
    ``(train_idx, test_idx)`` positional index arrays into ``df``.
    """
    gkf = GroupKFold(n_splits=n_splits)
    groups = df["match_id"].to_numpy()
    for train_idx, test_idx in gkf.split(df, groups=groups):
        yield np.asarray(train_idx), np.asarray(test_idx)


def forward_chain_folds(df: pd.DataFrame):
    """Expanding-window forward chaining over seasons.

    Yields exactly three folds (train seasons ``<= 2018 -> test 2019``,
    ``<= 2019 -> test 2020``, ``<= 2020 -> test 2021``) as
    ``(train_idx, test_idx)`` positional index arrays. Only seasons
    2019-2021 appear as test folds; other seasons are never test data
    here. Folds whose test season is absent from ``df`` are skipped.
    """
    pos = np.arange(len(df))
    season = df["season_year"].to_numpy()
    for test_season in (2019, 2020, 2021):
        test_mask = season == test_season
        if not test_mask.any():
            continue
        train_mask = season <= test_season - 1
        yield pos[train_mask], pos[test_mask]
