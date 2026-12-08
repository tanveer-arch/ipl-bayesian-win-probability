"""Tests for ipl_bayes.preprocessing.standardize.

The train/test frames in the ``feature_pair`` fixture have
hand-computable means and sample sds, so the expected standardised
values below are arithmetic, not calls to the function under test.
"""

import numpy as np
import pytest

from ipl_bayes.config import FEATURES
from ipl_bayes.preprocessing import standardize

# Train means / sds, by hand (pandas std is the sample sd, ddof=1):
#   target/balls_remaining/runs_needed/crr/rrr/wickets/inn1_wickets are
#   [a, b, c] progressions with mu=(a+c)/2 and sd=(c-a)/2, i.e. the
#   standardised train rows are exactly [-1, 0, 1].
#   toss_win = [0, 1, 0]: mu = 1/3, sd = sqrt(1/3).
SQRT_THIRD = 0.5773502691896258  # sqrt(1/3)

EXPECTED_MU = {
    "target": 200.0,
    "balls_remaining": 90.0,
    "runs_needed": 20.0,
    "crr": 8.0,
    "rrr": 9.0,
    "wickets_in_hand": 6.0,
    "toss_win": 1.0 / 3.0,
    "inn1_wickets": 4.0,
}
EXPECTED_SD = {
    "target": 100.0,
    "balls_remaining": 30.0,
    "runs_needed": 10.0,
    "crr": 2.0,
    "rrr": 3.0,
    "wickets_in_hand": 2.0,
    "toss_win": SQRT_THIRD,
    "inn1_wickets": 2.0,
}
# Standardised train rows: [-1, 0, 1] for every feature except
# toss_win, whose values are [-(1/3)/sd, (2/3)/sd, -(1/3)/sd].
EXPECTED_X_TRAIN = np.array(
    [
        [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -SQRT_THIRD, -1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2 * SQRT_THIRD, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -SQRT_THIRD, 1.0],
    ]
)
# The single test row sits half a train sd above each train mean
# (toss_win: 1 is (2/3)/sd = 2/sqrt(3) sd above the mean).
EXPECTED_X_TEST = np.array([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 2 * SQRT_THIRD, 0.5]])


def test_standardize_uses_train_only_mu_sd(feature_pair):
    train, test = feature_pair
    X_train, X_test, mu, sd = standardize(train, test, FEATURES)
    assert X_train.shape == (3, 8)
    assert X_test.shape == (1, 8)
    for f in FEATURES:
        assert mu[f] == pytest.approx(EXPECTED_MU[f], rel=1e-12)
        assert sd[f] == pytest.approx(EXPECTED_SD[f], rel=1e-12)
    np.testing.assert_allclose(X_train, EXPECTED_X_TRAIN, rtol=1e-12)
    np.testing.assert_allclose(X_test, EXPECTED_X_TEST, rtol=1e-12)


def test_test_transform_ignores_test_statistics(feature_pair):
    # Move the test row far away: the transform must still use the
    # TRAIN mu/sd, so the output must move by exactly the shift/sd.
    train, test = feature_pair
    _, X_test_base, _, _ = standardize(train, test, FEATURES)
    shifted = test.copy()
    shifted["target"] = shifted["target"] + 1000.0  # +10 train sds
    _, X_test_shifted, _, _ = standardize(train, shifted, FEATURES)
    assert X_test_shifted[0, 0] == pytest.approx(X_test_base[0, 0] + 10.0, rel=1e-12)
    # Every other feature is untouched by the shift.
    np.testing.assert_allclose(X_test_shifted[0, 1:], X_test_base[0, 1:], rtol=1e-12)


def test_zero_variance_raises(feature_pair):
    train, test = feature_pair
    train = train.copy()
    train["target"] = 200  # constant in train -> sd == 0
    with pytest.raises(ValueError, match="zero-variance"):
        standardize(train, test, FEATURES)


def test_missing_feature_raises(feature_pair):
    train, test = feature_pair
    with pytest.raises(ValueError, match="missing feature columns"):
        standardize(train, test.drop(columns=["rrr"]), FEATURES)
    with pytest.raises(ValueError, match="missing feature columns"):
        standardize(train.drop(columns=["crr"]), test, FEATURES)


def test_nulls_raise(feature_pair):
    train, test = feature_pair
    train_null = train.copy()
    train_null.loc[0, "crr"] = None
    with pytest.raises(ValueError, match="null feature values"):
        standardize(train_null, test, FEATURES)
    test_null = test.copy()
    test_null.loc[0, "rrr"] = None
    with pytest.raises(ValueError, match="null feature values"):
        standardize(train, test_null, FEATURES)
