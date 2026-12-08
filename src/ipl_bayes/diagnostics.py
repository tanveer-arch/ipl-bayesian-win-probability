"""Diagnostics for PyMC/ArviZ traces.

Thin, verified wrappers around ArviZ 1.3.0. In ArviZ 1.3.0 ``az.rhat`` /
``az.ess`` return a DataTree, so all scalar summaries here go through
``az.summary``, which returns a plain ``pandas.DataFrame`` (the same
approach ``scripts/fit_models.py`` uses).

Pareto-k handling follows ``fit_models.py`` exactly: ``k`` is NaN for
observations whose log-likelihood is constant across draws (PSIS cannot
fit a Pareto shape there — near-certain outcomes). Those are counted
separately and the reported max is taken over finite ``k`` only, so the
result is strict-valid JSON.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd


def summarize_diagnostics(trace: az.InferenceData) -> dict:
    """Scalar convergence diagnostics from ``az.summary``.

    Returns ``{"rhat_max", "ess_bulk_min", "ess_tail_min", "divergences",
    "n_chains", "n_draws"}``. ``ess_bulk_min`` / ``ess_tail_min`` are the
    minima over all parameters in the summary table.
    """
    summ = az.summary(trace, round_to=3)
    n_div = int(trace.sample_stats["diverging"].to_numpy().sum())
    return {
        "rhat_max": float(summ["r_hat"].max()),
        "ess_bulk_min": float(summ["ess_bulk"].min()),
        "ess_tail_min": float(summ["ess_tail"].min()),
        "divergences": n_div,
        "n_chains": int(trace.posterior.sizes["chain"]),
        "n_draws": int(trace.posterior.sizes["draw"]),
    }


def pareto_k_summary(trace: az.InferenceData) -> dict:
    """Pareto-k summary from ``az.loo``.

    Returns ``{"k_gt_0.7", "k_nan", "k_max_finite", "n_obs"}`` where
    ``k_max_finite`` is the max over finite ``k`` only (``None`` if no
    finite ``k`` exists). NaN ``k`` values are *not* evidence of a bad
    fit: they occur where the log-likelihood is constant across draws.
    """
    loo = az.loo(trace)
    k = loo.pareto_k.to_numpy()
    finite = k[np.isfinite(k)]
    return {
        "k_gt_0.7": int((k > 0.7).sum()),
        "k_nan": int(np.isnan(k).sum()),
        "k_max_finite": float(finite.max()) if finite.size else None,
        "n_obs": int(k.size),
    }


def loo_compare(traces: dict[str, az.InferenceData]) -> pd.DataFrame:
    """LOO model comparison via ``az.compare``.

    ``traces`` maps model name -> InferenceData (each must carry
    ``log_likelihood``). Returns the ``az.compare`` DataFrame, indexed by
    model name with columns ``rank, elpd, p, elpd_diff, se`` (plus the
    usual ArviZ extras). Row-wise LOO treats rows as independent; with
    ~19 correlated rows per match the effective sample size is overstated
    and the standard errors are optimistic — see ``docs/audit.md`` §3.17.
    """
    return az.compare(traces)
