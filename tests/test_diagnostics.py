"""Tests for ipl_bayes.diagnostics.

All tests are ``slow``: they run on the tiny sampled traces from
conftest.py (draws=50, tune=50, chains=2).
"""

from types import SimpleNamespace

import arviz as az
import numpy as np
import pytest
import xarray as xr

from ipl_bayes.diagnostics import (
    loo_compare,
    pareto_k_summary,
    summarize_diagnostics,
)


@pytest.mark.slow
def test_summarize_diagnostics_keys(tiny_trace_m0):
    d = summarize_diagnostics(tiny_trace_m0)
    assert set(d) == {
        "rhat_max",
        "ess_bulk_min",
        "ess_tail_min",
        "divergences",
        "n_chains",
        "n_draws",
    }
    assert d["rhat_max"] >= 1.0
    assert d["ess_bulk_min"] > 0
    assert d["ess_tail_min"] > 0
    assert d["divergences"] == 0
    assert d["n_chains"] == 2
    assert d["n_draws"] == 50


@pytest.mark.slow
def test_pareto_k_summary_matches_arviz(tiny_trace_m0):
    # The wrapper must count exactly what az.loo reports, taking
    # the max over finite k only.
    summ = pareto_k_summary(tiny_trace_m0)
    k = az.loo(tiny_trace_m0).pareto_k.to_numpy()
    assert summ["n_obs"] == int(k.size)
    assert summ["k_gt_0.7"] == int((k > 0.7).sum())
    assert summ["k_nan"] == int(np.isnan(k).sum())
    finite = k[np.isfinite(k)]
    if finite.size:
        assert summ["k_max_finite"] == pytest.approx(float(finite.max()))
    else:
        assert summ["k_max_finite"] is None


def test_pareto_k_nan_handling(monkeypatch):
    # Force the NaN branch directly: k is NaN where the
    # log-likelihood is constant across draws, and the reported max
    # must ignore those entries (k.max() over raw k would be NaN).
    fake_loo = SimpleNamespace(
        pareto_k=xr.DataArray(np.array([0.2, np.nan, 0.9, np.nan, 0.5]))
    )
    monkeypatch.setattr(az, "loo", lambda trace: fake_loo)
    summ = pareto_k_summary(trace=None)
    assert summ == {
        "k_gt_0.7": 1,
        "k_nan": 2,
        "k_max_finite": 0.9,
        "n_obs": 5,
    }
    # All-NaN: no finite max exists.
    fake_all_nan = SimpleNamespace(pareto_k=xr.DataArray(np.array([np.nan, np.nan])))
    monkeypatch.setattr(az, "loo", lambda trace: fake_all_nan)
    summ = pareto_k_summary(trace=None)
    assert summ["k_gt_0.7"] == 0
    assert summ["k_nan"] == 2
    assert summ["k_max_finite"] is None


@pytest.mark.slow
def test_loo_compare_two_traces(tiny_trace_m0, tiny_trace_m1):
    comp = loo_compare({"M0": tiny_trace_m0, "M1": tiny_trace_m1})
    assert set(comp.index) == {"M0", "M1"}
    for col in ("rank", "elpd", "p", "elpd_diff", "se"):
        assert col in comp.columns
    assert set(comp["rank"]) == {0, 1}
    # The best model has elpd_diff exactly 0.
    assert comp.loc[comp["rank"] == 0, "elpd_diff"].iloc[0] == 0.0
