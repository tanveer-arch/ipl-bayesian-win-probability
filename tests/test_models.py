"""Tests for the model builders (M0/M1/M2/M3).

Construction only — no sampling here except the two ``slow`` tests
that check the M3 deterministic's posterior shape and the M3
predictor. Shapes and coords are checked via ``named_vars``,
``model.coords`` and ``model.initial_point()``.
"""

import numpy as np
import pytest

from ipl_bayes.inference import prediction_summary
from ipl_bayes.models import build_hierarchical, build_pooled
from ipl_bayes.models.dynamic import (
    build_temporal,
    season_index,
    summarize_walk,
    temporal_predict_probability_draws,
)

FRANCHISES = ["A", "B", "C"]


def test_build_pooled_variables(tiny_X_y):
    X, y, _, _, _ = tiny_X_y
    model = build_pooled(X, y)
    assert set(model.named_vars) == {"alpha", "beta", "y"}
    init = model.initial_point()
    assert init["alpha"].shape == ()
    assert init["beta"].shape == (8,)


def test_build_pooled_validation(tiny_X_y):
    X, y, _, _, _ = tiny_X_y
    with pytest.raises(ValueError, match="y must be 1-D"):
        build_pooled(X, y[:-1])
    with pytest.raises(ValueError, match="y must be binary"):
        build_pooled(X, np.where(y == 0, 2, y))
    with pytest.raises(ValueError, match="X must be 2-D"):
        build_pooled(X[0], y)


def test_build_hierarchical_m1_variables(tiny_X_y):
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    model = build_hierarchical(
        X, y, chase_idx, bowl_idx, 3, crossed=False, franchises=FRANCHISES
    )
    assert set(model.named_vars) == {
        "alpha",
        "beta",
        "sigma_chase",
        "eff_chase",
        "y",
    }
    # M1 has no bowling effect at all.
    assert "sigma_bowl" not in model.named_vars
    assert "eff_bowl" not in model.named_vars
    assert model.coords["franchise"] == tuple(FRANCHISES)
    init = model.initial_point()
    assert init["beta"].shape == (8,)
    assert init["eff_chase"].shape == (3,)
    assert init["sigma_chase_log__"].shape == ()


def test_build_hierarchical_m2_variables(tiny_X_y):
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    model = build_hierarchical(
        X, y, chase_idx, bowl_idx, 3, crossed=True, franchises=FRANCHISES
    )
    assert set(model.named_vars) == {
        "alpha",
        "beta",
        "sigma_chase",
        "eff_chase",
        "sigma_bowl",
        "eff_bowl",
        "y",
    }
    init = model.initial_point()
    assert init["eff_chase"].shape == (3,)
    assert init["eff_bowl"].shape == (3,)


def test_build_hierarchical_default_franchise_coord(tiny_X_y):
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    model = build_hierarchical(X, y, chase_idx, bowl_idx, 3, crossed=False)
    assert model.coords["franchise"] == (0, 1, 2)


def test_build_hierarchical_validation(tiny_X_y):
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    bad_chase = chase_idx.copy()
    bad_chase[0] = 3  # out of range for n_fran=3
    with pytest.raises(ValueError, match="out of range"):
        build_hierarchical(
            X,
            y,
            bad_chase,
            bowl_idx,
            3,
            crossed=False,
            franchises=FRANCHISES,
        )
    with pytest.raises(ValueError, match="one entry per row"):
        build_hierarchical(X, y, chase_idx[:-1], bowl_idx, 3, crossed=False)
    with pytest.raises(ValueError, match="len\\(franchises\\)"):
        build_hierarchical(
            X,
            y,
            chase_idx,
            bowl_idx,
            3,
            crossed=False,
            franchises=["A", "B"],
        )
    with pytest.raises(ValueError, match="n_fran must be"):
        build_hierarchical(X, y, chase_idx, bowl_idx, 0, crossed=False)


def test_build_temporal_variables(tiny_X_y):
    X, y, chase_idx, _, season_idx = tiny_X_y
    model = build_temporal(X, y, chase_idx, season_idx, 3, 3, franchises=FRANCHISES)
    assert set(model.named_vars) == {
        "alpha",
        "beta",
        "sigma_walk",
        "sigma_init",
        "eff_init",
        "walk_increments",
        "eff_chase_season",
        "y",
    }
    assert model.coords["franchise"] == tuple(FRANCHISES)
    assert model.coords["season"] == (0, 1, 2)
    init = model.initial_point()
    assert init["beta"].shape == (8,)
    assert init["eff_init"].shape == (3,)
    # (n_seasons - 1, n_fran) walk increments.
    assert init["walk_increments"].shape == (2, 3)


def test_build_temporal_validation(tiny_X_y):
    X, y, chase_idx, _, season_idx = tiny_X_y
    with pytest.raises(ValueError, match="season_idx out of range"):
        build_temporal(X, y, chase_idx, season_idx + 1, 3, 3)
    # n_seasons=1 with all rows in season 0: the season-count
    # validation (not the index-range one) must fire.
    with pytest.raises(ValueError, match="n_fran >= 1"):
        build_temporal(X, y, chase_idx, np.zeros(24, dtype=int), 3, 1)


def test_season_index():
    train_seasons = list(range(2008, 2022))
    assert list(season_index([2008, 2015, 2021], train_seasons)) == [0, 7, 13]
    # Test seasons continue the index past the last training season.
    assert list(season_index([2022, 2026], train_seasons)) == [14, 18]
    with pytest.raises(ValueError, match="before first train season"):
        season_index([2007], train_seasons)


@pytest.mark.slow
def test_temporal_trace_shapes(tiny_trace_m3):
    # The deterministic walk has dims (season, franchise) in the trace.
    eff = tiny_trace_m3.posterior["eff_chase_season"]
    assert eff.dims == ("chain", "draw", "season", "franchise")
    assert eff.shape == (2, 50, 3, 3)
    assert tiny_trace_m3.posterior["walk_increments"].shape == (2, 50, 2, 3)


@pytest.mark.slow
def test_temporal_predict_and_summarize_walk(tiny_trace_m3, tiny_X_y):
    X, _, chase_idx, _, season_idx = tiny_X_y
    # In-sample rows: seed must not matter (no extrapolation draws).
    p_a = temporal_predict_probability_draws(
        tiny_trace_m3, X[:6], chase_idx[:6], season_idx[:6], seed=1
    )
    p_b = temporal_predict_probability_draws(
        tiny_trace_m3, X[:6], chase_idx[:6], season_idx[:6], seed=99
    )
    assert p_a.shape == (100, 6)
    assert np.all((p_a >= 0) & (p_a <= 1))
    np.testing.assert_array_equal(p_a, p_b)

    # Extrapolated rows: same X and franchise, 1 vs 2 steps ahead.
    # The walk variance grows with distance, so the mean 95% CI
    # width must grow too; and the extrapolation is seed-reproducible.
    X_rep = np.tile(X[0:1], (5, 1))
    ch_rep = np.zeros(5, dtype=int)
    p_1 = temporal_predict_probability_draws(
        tiny_trace_m3, X_rep, ch_rep, np.full(5, 3), seed=7
    )
    p_2 = temporal_predict_probability_draws(
        tiny_trace_m3, X_rep, ch_rep, np.full(5, 4), seed=7
    )
    p_2_again = temporal_predict_probability_draws(
        tiny_trace_m3, X_rep, ch_rep, np.full(5, 4), seed=7
    )
    np.testing.assert_array_equal(p_2, p_2_again)
    w_1 = prediction_summary(p_1)
    w_2 = prediction_summary(p_2)
    width_1 = (w_1["ci95_hi"] - w_1["ci95_lo"]).mean()
    width_2 = (w_2["ci95_hi"] - w_2["ci95_lo"]).mean()
    assert width_2 > width_1

    walk = summarize_walk(tiny_trace_m3)
    assert set(walk) == {
        "sigma_walk",
        "sigma_init",
        "sd_across_franchises_by_season_posterior_mean",
        "eff_2021_posterior_mean",
        "eff_2008_posterior_mean",
    }
    assert walk["sigma_walk"]["mean"] > 0
    assert len(walk["sd_across_franchises_by_season_posterior_mean"]) == 3
    assert len(walk["eff_2021_posterior_mean"]) == 3
