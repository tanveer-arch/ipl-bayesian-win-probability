"""Standardisation of the modelled features.

Features are standardised using the **train** mean and standard deviation
only; the test set is transformed with those same train statistics. Using
test statistics would leak information about the test seasons into the
features. Standardisation uses the pandas defaults (mean, and sample
standard deviation with ``ddof=1``), identical to the original
``scripts/fit_models.py``.
"""

import numpy as np
import pandas as pd


def standardize(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """Standardise ``features`` with train-only mean/sd.

    Parameters
    ----------
    train, test : pd.DataFrame
        Train and test frames (as returned by
        :func:`ipl_bayes.data.split_train_test`).
    features : list[str]
        Feature column names to standardise.

    Returns
    -------
    X_train, X_test : np.ndarray, shape (n_rows, n_features)
        Standardised feature matrices as float arrays.
    mu, sd : pd.Series
        Train mean and train (sample, ``ddof=1``) standard deviation per
        feature, indexed by feature name.

    Raises
    ------
    ValueError
        If a feature column is missing from either frame, if any feature
        value is null, or if a feature has zero variance in train
        (``sd == 0`` or non-finite), which would make standardisation
        undefined.
    """
    missing_train = [f for f in features if f not in train.columns]
    missing_test = [f for f in features if f not in test.columns]
    if missing_train or missing_test:
        raise ValueError(
            f"missing feature columns: train={missing_train}, test={missing_test}"
        )

    null_train = train[features].isna().sum()
    null_test = test[features].isna().sum()
    bad = {
        f: (int(null_train[f]), int(null_test[f]))
        for f in features
        if null_train[f] or null_test[f]
    }
    if bad:
        raise ValueError(
            "null feature values (train_nulls, test_nulls): "
            + ", ".join(f"{f}={v}" for f, v in bad.items())
        )

    mu = train[features].mean()
    sd = train[features].std()  # pandas default: sample sd, ddof=1
    zero_var = [f for f in features if sd[f] == 0 or not np.isfinite(sd[f])]
    if zero_var:
        raise ValueError(
            f"zero-variance / non-finite sd in train for features: {zero_var}"
        )

    X_train = ((train[features] - mu) / sd).to_numpy(dtype=float)
    X_test = ((test[features] - mu) / sd).to_numpy(dtype=float)
    return X_train, X_test, mu, sd
