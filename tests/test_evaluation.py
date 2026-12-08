"""Tests for ipl_bayes.evaluation.

Metric expectations are HAND-COMPUTED literals (verified against an
independent Mann-Whitney / log-sum calculation in scratch, never by
calling the function under test):

    y = [0, 0, 1, 1, 0, 1],  p = [0.1, 0.4, 0.35, 0.8, 0.6, 0.9]
    AUC      = 7/9   (7 of 9 pos-vs-neg pairs won by the positive)
    log-loss = 0.485133843794781
    Brier    = 0.167083333333333
    accuracy@0.5 = 4/6
    ECE (10 equal-width bins) = 0.341666666666667
"""

import numpy as np
import pandas as pd
import pytest

from ipl_bayes.evaluation import (
    calibration_curve_data,
    evaluate_probabilities,
    forward_chain_folds,
    match_grouped_folds,
    season_folds,
)

Y = np.array([0, 0, 1, 1, 0, 1])
P = np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9])


def test_evaluate_probabilities_hand_computed():
    m = evaluate_probabilities(Y, P)
    assert m["auc"] == pytest.approx(7 / 9, rel=1e-12)
    assert m["log_loss"] == pytest.approx(0.485133843794781, rel=1e-12)
    assert m["brier"] == pytest.approx(0.167083333333333, rel=1e-12)
    assert m["accuracy"] == pytest.approx(4 / 6, rel=1e-12)
    assert m["ece"] == pytest.approx(0.341666666666667, rel=1e-12)
    assert m["n"] == 6


def test_evaluate_threshold_changes_accuracy():
    # At threshold 0.4 the predictions are [0, 1, 0, 1, 1, 1]:
    # 3 of 6 correct.
    m = evaluate_probabilities(Y, P, threshold=0.4)
    assert m["accuracy"] == pytest.approx(3 / 6, rel=1e-12)
    # AUC / log-loss / Brier do not depend on the threshold.
    assert m["auc"] == pytest.approx(7 / 9, rel=1e-12)


def test_evaluate_validation():
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_probabilities(Y, P[:-1])
    with pytest.raises(ValueError, match="probabilities must lie"):
        evaluate_probabilities(Y, np.full(6, 1.2))
    with pytest.raises(ValueError, match="y_true must be 0/1"):
        evaluate_probabilities(np.array([0, 1, 2, 1, 0, 1]), P)
    with pytest.raises(ValueError, match="empty input"):
        evaluate_probabilities(np.array([]), np.array([]))


def test_calibration_curve_data_bins():
    # 5 bins over [0, 1]. Note the float-edge convention: the bin
    # edges come from np.linspace, whose 0.6 edge is
    # 0.6000000000000001, so p = 0.6 falls in bin 2 ([0.4, 0.6)),
    # leaving bin 3 empty — binning is by the float edges, not by
    # decimal boundaries.
    df = calibration_curve_data(Y, P, n_bins=5)
    assert list(df.columns) == [
        "bin_lo",
        "bin_hi",
        "n",
        "mean_predicted",
        "observed_rate",
    ]
    assert list(df["n"]) == [1, 1, 2, 0, 2]
    assert df["mean_predicted"].iloc[0] == pytest.approx(0.1)
    assert df["mean_predicted"].iloc[1] == pytest.approx(0.35)
    assert df["mean_predicted"].iloc[2] == pytest.approx(0.5)
    assert np.isnan(df["mean_predicted"].iloc[3])
    assert df["mean_predicted"].iloc[4] == pytest.approx(0.85)
    assert list(df["observed_rate"].iloc[[0, 1, 2, 4]]) == pytest.approx(
        [0.0, 1.0, 0.0, 1.0]
    )
    assert np.isnan(df["observed_rate"].iloc[3])
    assert list(df["bin_lo"]) == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])
    assert list(df["bin_hi"]) == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])


def test_calibration_curve_data_empty_bins():
    # p = 0.05 and 0.95 only: the middle bins are empty and keep
    # n == 0 with NaN rates (not dropped, not zero-filled).
    df = calibration_curve_data(np.array([0, 1]), np.array([0.05, 0.95]), n_bins=5)
    assert list(df["n"]) == [1, 0, 0, 0, 1]
    assert np.isnan(df["mean_predicted"].iloc[1])
    assert np.isnan(df["observed_rate"].iloc[2])
    assert df["mean_predicted"].iloc[0] == pytest.approx(0.05)
    assert df["observed_rate"].iloc[4] == pytest.approx(1.0)


def test_season_folds_cover_each_season_once(synthetic_frame):
    folds = list(season_folds(synthetic_frame))
    seasons = sorted(synthetic_frame["season_year"].unique())
    assert len(folds) == len(seasons) == 5
    seen_test_seasons = []
    for train_idx, test_idx in folds:
        test_seasons = set(synthetic_frame["season_year"].iloc[test_idx].unique())
        assert len(test_seasons) == 1
        seen_test_seasons.append(test_seasons.pop())
        # Train and test are disjoint and jointly cover all rows.
        assert not set(train_idx) & set(test_idx)
        assert len(train_idx) + len(test_idx) == len(synthetic_frame)
    assert sorted(seen_test_seasons) == seasons


def test_match_grouped_folds_leak_free(synthetic_frame):
    folds = list(match_grouped_folds(synthetic_frame, n_splits=5))
    assert len(folds) == 5
    all_test = []
    for train_idx, test_idx in folds:
        train_matches = set(synthetic_frame["match_id"].iloc[train_idx])
        test_matches = set(synthetic_frame["match_id"].iloc[test_idx])
        # No match on both sides of any fold: the leak the audit
        # warns about (same match, same label, in train and test).
        assert not train_matches & test_matches
        all_test.extend(test_idx.tolist())
    # Every row is test data in exactly one fold.
    assert sorted(all_test) == list(range(len(synthetic_frame)))


def test_forward_chain_folds_expanding():
    # Seasons 2017-2021, two rows each, so every fold has a
    # non-empty expanding train window.
    df = pd.DataFrame({"season_year": [s for s in range(2017, 2022) for _ in range(2)]})
    folds = list(forward_chain_folds(df))
    # Only 2019/2020/2021 appear as test seasons, in order.
    test_seasons = [int(df["season_year"].iloc[t].unique()[0]) for _, t in folds]
    assert test_seasons == [2019, 2020, 2021]
    train_sizes = []
    for (train_idx, test_idx), test_season in zip(folds, test_seasons):
        train_seasons = df["season_year"].iloc[train_idx]
        assert train_seasons.max() == test_season - 1
        assert set(df["season_year"].iloc[test_idx]) == {test_season}
        train_sizes.append(len(train_idx))
    # Expanding windows: each train fold strictly contains the last.
    assert train_sizes == [4, 6, 8]


def test_forward_chain_skips_missing_season(synthetic_frame):
    # Only 2019 and 2021 present: the 2020 fold is skipped, not
    # yielded empty.
    df = synthetic_frame[synthetic_frame["season_year"].isin([2019, 2021])]
    folds = list(forward_chain_folds(df))
    test_seasons = [int(df["season_year"].iloc[t].unique()[0]) for _, t in folds]
    assert test_seasons == [2019, 2021]
