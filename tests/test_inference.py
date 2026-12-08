"""Tests for ipl_bayes.inference: prediction draws and summaries.

The sampling-backed tests are ``slow`` (tiny models: draws=50,
tune=50, chains=2, via the session fixtures in conftest.py).
"""

import numpy as np
import pytest

from ipl_bayes.inference import (
    predict_probability_draws,
    prediction_summary,
)

EXPECTED_SUMMARY_COLUMNS = [
    "mean",
    "median",
    "ci50_lo",
    "ci50_hi",
    "ci90_lo",
    "ci90_hi",
    "ci95_lo",
    "ci95_hi",
]


@pytest.mark.slow
def test_predict_m0_shape_and_bounds(tiny_trace_m0, tiny_X_y):
    X, _, _, _, _ = tiny_X_y
    p = predict_probability_draws(tiny_trace_m0, X[:5])
    assert p.shape == (100, 5)  # chains * draws = 2 * 50
    assert np.all((p >= 0) & (p <= 1))


@pytest.mark.slow
def test_predict_m1_posterior_shape(tiny_trace_m1, tiny_X_y):
    X, _, chase_idx, bowl_idx, _ = tiny_X_y
    p = predict_probability_draws(
        tiny_trace_m1,
        X[:6],
        chase_idx[:6],
        bowl_idx[:6],
        team_mode="posterior",
    )
    assert p.shape == (100, 6)
    assert np.all((p >= 0) & (p <= 1))


@pytest.mark.slow
def test_team_modes_all_work(tiny_trace_m1, tiny_X_y):
    X, _, chase_idx, bowl_idx, _ = tiny_X_y
    for mode in ("posterior", "population", "new"):
        p = predict_probability_draws(
            tiny_trace_m1,
            X[:6],
            chase_idx[:6],
            bowl_idx[:6],
            team_mode=mode,
            seed=42,
        )
        assert p.shape == (100, 6)
        assert np.all((p >= 0) & (p <= 1))
    # Population mode ignores team identity: the same rows with
    # swapped franchise indices give identical draws, while
    # posterior mode does not.
    p_pop_a = predict_probability_draws(
        tiny_trace_m1,
        X[:2],
        np.array([0, 1]),
        bowl_idx[:2],
        team_mode="population",
    )
    p_pop_b = predict_probability_draws(
        tiny_trace_m1,
        X[:2],
        np.array([1, 0]),
        bowl_idx[:2],
        team_mode="population",
    )
    np.testing.assert_array_equal(p_pop_a, p_pop_b)
    p_post_a = predict_probability_draws(
        tiny_trace_m1,
        X[:2],
        np.array([0, 1]),
        bowl_idx[:2],
        team_mode="posterior",
    )
    p_post_b = predict_probability_draws(
        tiny_trace_m1,
        X[:2],
        np.array([1, 0]),
        bowl_idx[:2],
        team_mode="posterior",
    )
    assert not np.array_equal(p_post_a, p_post_b)


@pytest.mark.slow
def test_new_mode_seed_reproducible(tiny_trace_m1, tiny_X_y):
    X, _, chase_idx, bowl_idx, _ = tiny_X_y
    p_a = predict_probability_draws(
        tiny_trace_m1,
        X[:6],
        chase_idx[:6],
        bowl_idx[:6],
        team_mode="new",
        seed=7,
    )
    p_b = predict_probability_draws(
        tiny_trace_m1,
        X[:6],
        chase_idx[:6],
        bowl_idx[:6],
        team_mode="new",
        seed=7,
    )
    p_c = predict_probability_draws(
        tiny_trace_m1,
        X[:6],
        chase_idx[:6],
        bowl_idx[:6],
        team_mode="new",
        seed=8,
    )
    np.testing.assert_array_equal(p_a, p_b)
    assert not np.array_equal(p_a, p_c)


@pytest.mark.slow
def test_prediction_summary_columns_and_ordering(tiny_trace_m1, tiny_X_y):
    X, _, chase_idx, bowl_idx, _ = tiny_X_y
    p = predict_probability_draws(
        tiny_trace_m1,
        X[:6],
        chase_idx[:6],
        bowl_idx[:6],
        team_mode="posterior",
    )
    summ = prediction_summary(p)
    assert list(summ.columns) == EXPECTED_SUMMARY_COLUMNS
    assert len(summ) == 6
    assert np.all(summ["ci50_lo"] <= summ["median"])
    assert np.all(summ["median"] <= summ["ci50_hi"])
    assert np.all(summ["ci90_lo"] <= summ["ci50_lo"])
    assert np.all(summ["ci50_hi"] <= summ["ci90_hi"])
    assert np.all(summ["ci95_lo"] <= summ["ci90_lo"])
    assert np.all(summ["ci90_hi"] <= summ["ci95_hi"])
    # Central-interval widths grow with the level, row by row.
    w50 = summ["ci50_hi"] - summ["ci50_lo"]
    w90 = summ["ci90_hi"] - summ["ci90_lo"]
    w95 = summ["ci95_hi"] - summ["ci95_lo"]
    assert np.all(w50 < w90)
    assert np.all(w90 < w95)
    # Mean and median agree with the raw draws.
    np.testing.assert_allclose(summ["mean"].to_numpy(), p.mean(axis=0))
    np.testing.assert_allclose(summ["median"].to_numpy(), np.median(p, axis=0))


def test_bad_team_mode_raises():
    # team_mode is validated before the trace is touched.
    with pytest.raises(ValueError, match="team_mode must be one of"):
        predict_probability_draws(None, np.zeros((2, 8)), team_mode="average")


@pytest.mark.slow
def test_missing_chase_idx_raises(tiny_trace_m1, tiny_X_y):
    X, _, _, bowl_idx, _ = tiny_X_y
    with pytest.raises(ValueError, match="chase_idx is required"):
        predict_probability_draws(
            tiny_trace_m1,
            X[:4],
            None,
            bowl_idx[:4],
            team_mode="posterior",
        )


@pytest.mark.slow
def test_missing_bowl_idx_raises(tiny_trace_m2, tiny_X_y):
    X, _, chase_idx, _, _ = tiny_X_y
    with pytest.raises(ValueError, match="bowl_idx is required"):
        predict_probability_draws(
            tiny_trace_m2,
            X[:4],
            chase_idx[:4],
            None,
            team_mode="posterior",
        )


@pytest.mark.slow
def test_feature_mismatch_raises(tiny_trace_m0, tiny_X_y):
    X, _, _, _, _ = tiny_X_y
    with pytest.raises(ValueError, match="X has 7 features"):
        predict_probability_draws(tiny_trace_m0, X[:, :7])


@pytest.mark.slow
def test_m1_trace_carries_franchise_dim(tiny_trace_m1):
    # The dims="franchise" from build_hierarchical must survive
    # into the InferenceData, so effects are labelled, not positional.
    assert tiny_trace_m1.posterior["eff_chase"].dims == (
        "chain",
        "draw",
        "franchise",
    )
    assert list(tiny_trace_m1.posterior["eff_chase"].coords["franchise"].values) == [
        "A",
        "B",
        "C",
    ]
