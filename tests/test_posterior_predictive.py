"""Tests for ipl_bayes.posterior_predictive.

Fast tests use fixed arrays or prior sampling only (no NUTS);
tests needing a posterior trace are ``slow``.
"""

import numpy as np
import pytest

from ipl_bayes.models import build_hierarchical, build_pooled
from ipl_bayes.posterior_predictive import (
    calibration_table,
    evaluate_probabilities,
    franchise_spread_from_prior,
    posterior_predictive_checks,
    prediction_summary,
    prior_predictive_probabilities,
    prior_predictive_summary,
    sample_outcome_draws,
    sample_prior_predictive,
    unseen_franchise_modes,
)

# Fixed 4-draw x 2-row probability array: column means/medians are
# 0.25/0.75 by hand.
P_DRAWS = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])


def test_prediction_summary_bounds():
    summ = prediction_summary(P_DRAWS)
    assert list(summ.columns) == [
        "mean",
        "median",
        "ci50_lo",
        "ci50_hi",
        "ci90_lo",
        "ci90_hi",
        "ci95_lo",
        "ci95_hi",
    ]
    assert len(summ) == 2
    assert list(summ["mean"]) == pytest.approx([0.25, 0.75])
    assert list(summ["median"]) == pytest.approx([0.25, 0.75])
    assert np.all(summ["ci50_lo"] <= summ["median"])
    assert np.all(summ["median"] <= summ["ci50_hi"])
    w50 = summ["ci50_hi"] - summ["ci50_lo"]
    w90 = summ["ci90_hi"] - summ["ci90_lo"]
    w95 = summ["ci95_hi"] - summ["ci95_lo"]
    assert np.all(w50 < w90)
    assert np.all(w90 < w95)
    assert np.all((summ["ci95_lo"] >= 0) & (summ["ci95_hi"] <= 1))


def test_sample_outcome_draws_shape_values_seed():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, size=(50, 6))
    y1 = sample_outcome_draws(p, seed=42)
    y2 = sample_outcome_draws(p, seed=42)
    y3 = sample_outcome_draws(p, seed=43)
    assert y1.shape == (50, 6)
    assert set(np.unique(y1)) <= {0, 1}
    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(y1, y3)
    # Degenerate probabilities are deterministic.
    assert np.all(sample_outcome_draws(np.zeros((10, 3))) == 0)
    assert np.all(sample_outcome_draws(np.ones((10, 3))) == 1)


def test_prior_predictive_summary_runs_without_posterior(tiny_X_y):
    # Prior predictive checks need no NUTS fit at all.
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    model = build_hierarchical(
        X,
        y,
        chase_idx,
        bowl_idx,
        3,
        crossed=False,
        franchises=["A", "B", "C"],
    )
    prior = sample_prior_predictive(model, draws=50, seed=42)
    p = prior_predictive_probabilities(prior, X, chase_idx, bowl_idx)
    assert p.shape == (50, 24)
    assert np.all((p >= 0) & (p <= 1))
    summ = prior_predictive_summary(p, y_obs=y)
    assert summ["n_draws"] == 50
    assert summ["n_rows"] == 24
    assert 0 <= summ["mean_p"] <= 1
    assert summ["q01"] <= summ["q50"] <= summ["q99"]
    assert 0 <= summ["frac_p_lt_0.01"] <= 1
    assert 0 <= summ["frac_p_gt_0.99"] <= 1
    assert summ["observed_win_proportion"] == pytest.approx(y.mean())
    spread = franchise_spread_from_prior(prior, var="eff_chase")
    assert spread["n_draws"] == 50
    assert spread["n_franchises"] == 3
    assert spread["sd_mean"] >= 0
    assert spread["sd_q05"] <= spread["sd_q50"] <= spread["sd_q95"]


def test_prior_predictive_pooled_model(tiny_X_y):
    X, y, _, _, _ = tiny_X_y
    prior = sample_prior_predictive(build_pooled(X, y), draws=50, seed=1)
    p = prior_predictive_probabilities(prior, X)
    assert p.shape == (50, 24)
    summ = prior_predictive_summary(p)
    assert summ["mean_p"] == pytest.approx(float(p.mean()))


def test_calibration_table_ece_matches_hand_value():
    # Same hand-computed array as test_evaluation.py: ECE = 0.3416...
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.6, 0.9])
    table = calibration_table(y, p, n_bins=10)
    assert table.attrs["ece"] == pytest.approx(0.341666666666667, rel=1e-12)
    m = evaluate_probabilities(y, p)
    assert m["ece"] == pytest.approx(0.341666666666667, rel=1e-12)
    assert m["auc"] == pytest.approx(7 / 9, rel=1e-12)


@pytest.mark.slow
def test_unseen_franchise_modes(tiny_trace_m1, tiny_X_y):
    # All rows assigned to one franchise (as if it were unseen):
    # all three modes must be returned, with the population mode
    # (effects = 0) the narrowest — it carries no team-effect
    # uncertainty at all, while "new" and "conditional" both add a
    # Normal(0, sigma) effect per draw.
    X, _, _, _, _ = tiny_X_y
    X_rows = X[:6]
    chase_idx = np.zeros(6, dtype=int)
    modes = unseen_franchise_modes(tiny_trace_m1, X_rows, chase_idx)
    assert set(modes) == {"population", "new", "conditional"}
    for p in modes.values():
        assert p.shape == (100, 6)
        assert np.all((p >= 0) & (p <= 1))
    widths = {
        name: (
            prediction_summary(p)["ci95_hi"] - prediction_summary(p)["ci95_lo"]
        ).mean()
        for name, p in modes.items()
    }
    assert widths["population"] < widths["conditional"]
    assert widths["population"] < widths["new"]


@pytest.mark.slow
def test_posterior_predictive_checks(tiny_trace_m1, tiny_X_y):
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    wickets = np.tile([10, 8, 6, 4], 6)
    runs_needed = np.tile([10, 40, 80, 160], 6)
    out = posterior_predictive_checks(
        tiny_trace_m1,
        X,
        y,
        chase_idx,
        bowl_idx,
        wickets=wickets,
        runs_needed=runs_needed,
        n_keep=50,
        seed=42,
    )
    assert 0 <= out["overall"]["observed"] <= 1
    assert 0 <= out["overall"]["rep_mean"] <= 1
    assert 0 <= out["overall"]["p_value"] <= 1
    assert out["overall"]["rep_q05"] <= out["overall"]["rep_q95"]
    assert out["y_rep"].shape == (50, 24)
    assert set(np.unique(out["y_rep"])) <= {0, 1}
    assert out["p_mean"].shape == (24,)
    # Bins that have rows are reported; each bin's observed rate is
    # the label mean over exactly that bin's rows.
    assert set(out["by_wickets"]) == {"4-5", "6-7", "8", "10"}
    assert out["by_wickets"]["10"]["n"] == 6
    assert out["by_wickets"]["10"]["observed"] == pytest.approx(y[wickets == 10].mean())
    assert set(out["by_runs_needed"]) == {"0-20", "20-50", "50-100", "150+"}
