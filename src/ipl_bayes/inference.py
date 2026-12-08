"""Sampling and posterior prediction for the IPL models.

Prediction semantics
--------------------
:func:`predict_probability_draws` returns the posterior draws of the win
probability ``p`` for each row — that is *parameter* uncertainty (the
posterior of ``p``), not outcome uncertainty (a Bernoulli draw given
``p``). The three ``team_mode`` settings decide what happens to the
franchise random intercepts:

* ``"posterior"`` — use the trace's own effect draws, indexed by
  ``chase_idx`` / ``bowl_idx``. For test-only franchises (Gujarat Titans,
  Lucknow Super Giants) the trace contains no data-informed effect: those
  draws are draws from the *prior* (posterior = prior), so predictions for
  those teams are shrunk to the population mean. That is partial pooling
  working as designed.
* ``"population"`` — set all team effects to 0, i.e. predict every row at
  the population-mean team strength. Use this to ask "what if this were an
  average team?".
* ``"new"`` — draw a fresh effect per row from ``Normal(0, sigma)`` using
  each posterior draw of ``sigma``. This is the predictive distribution
  for a *new, unseen* franchise, propagating the uncertainty in the
  population scale. It needs a ``seed`` for reproducibility; without one
  the draws are non-deterministic.
"""

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from .config import SAMPLING, SEED

TEAM_MODES = ("posterior", "population", "new")


def sample_model(
    model,
    *,
    draws: int = SAMPLING["draws"],
    tune: int = SAMPLING["tune"],
    chains: int = SAMPLING["chains"],
    target_accept: float = SAMPLING["target_accept"],
    seed: int = SEED,
    progressbar: bool = False,
) -> az.InferenceData:
    """Fit ``model`` with NUTS and return the InferenceData.

    Defaults are the project sampling configuration (1000 draws, 1000
    tune, 4 chains, ``target_accept=0.9``, seed 42). The log-likelihood
    is stored (``idata_kwargs={"log_likelihood": True}``) so LOO / WAIC
    are computable afterwards.
    """
    with model:
        trace = pm.sample(
            draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=progressbar,
            idata_kwargs={"log_likelihood": True},
        )
    return trace


def load_trace(path) -> az.InferenceData:
    """Load a saved trace (``.nc``) as InferenceData."""
    return az.from_netcdf(path)


def _flatten_posterior(trace, name):
    """Posterior draws of ``name`` with chains and draws flattened.

    Returns shape ``(n_samples, ...)`` where
    ``n_samples = chains * draws``.
    """
    arr = trace.posterior[name].to_numpy()
    return arr.reshape(-1, *arr.shape[2:])


def predict_probability_draws(
    trace,
    X,
    chase_idx=None,
    bowl_idx=None,
    *,
    team_mode: str = "posterior",
    seed=None,
) -> np.ndarray:
    """Posterior draws of the win probability for each row.

    Parameters
    ----------
    trace : az.InferenceData
        A fitted trace (M0, M1 or M2).
    X : array-like, shape (n_rows, n_features)
        Standardised feature matrix for the rows to predict.
    chase_idx, bowl_idx : array-like of int, optional
        Per-row franchise indices. Required when the trace has team
        effects and ``team_mode="posterior"``; ignored for
        ``team_mode="population"``; not needed for ``team_mode="new"``
        (each row gets a fresh effect draw regardless of identity).
    team_mode : {"posterior", "population", "new"}
        How to treat franchise effects — see the module docstring.
    seed : int, optional
        Seed for ``team_mode="new"`` only; makes the fresh effect draws
        reproducible. Ignored otherwise.

    Returns
    -------
    np.ndarray, shape (n_samples, n_rows)
        Posterior draws of ``p`` (in [0, 1]), with
        ``n_samples = chains * draws`` flattened in chain-major order.

    Raises
    ------
    ValueError
        If ``team_mode`` is unknown, if ``X`` has the wrong number of
        features, or if ``team_mode="posterior"`` needs an index that was
        not supplied.
    """
    if team_mode not in TEAM_MODES:
        raise ValueError(f"team_mode must be one of {TEAM_MODES}, got {team_mode!r}")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")

    post = trace.posterior
    alpha = _flatten_posterior(trace, "alpha")  # (n_samples,)
    beta = _flatten_posterior(trace, "beta")  # (n_samples, n_features)
    if beta.shape[1] != X.shape[1]:
        raise ValueError(
            f"X has {X.shape[1]} features but trace beta has {beta.shape[1]}"
        )
    # Same computation as the original scripts/fit_models.py test_metrics:
    # eta = alpha + X . beta, then add team effects, then the logistic.
    eta = alpha[:, None] + np.einsum("sj,ij->si", beta, X)

    has_chase = "eff_chase" in post
    has_bowl = "eff_bowl" in post
    if team_mode == "posterior":
        if has_chase:
            if chase_idx is None:
                raise ValueError(
                    "chase_idx is required for team_mode='posterior' "
                    "with a trace that has eff_chase"
                )
            eff_c = _flatten_posterior(trace, "eff_chase")
            eta = eta + eff_c[:, np.asarray(chase_idx, dtype=int)]
        if has_bowl:
            if bowl_idx is None:
                raise ValueError(
                    "bowl_idx is required for team_mode='posterior' "
                    "with a trace that has eff_bowl"
                )
            eff_b = _flatten_posterior(trace, "eff_bowl")
            eta = eta + eff_b[:, np.asarray(bowl_idx, dtype=int)]
    elif team_mode == "new":
        rng = np.random.default_rng(seed)
        if has_chase:
            sigma_c = _flatten_posterior(trace, "sigma_chase")
            eta = eta + rng.normal(0, sigma_c[:, None], size=eta.shape)
        if has_bowl:
            sigma_b = _flatten_posterior(trace, "sigma_bowl")
            eta = eta + rng.normal(0, sigma_b[:, None], size=eta.shape)
    # "population": effects are 0, so eta is unchanged.

    with np.errstate(over="ignore", invalid="ignore"):
        p = 1.0 / (1.0 + np.exp(-eta))
    return p


def prediction_summary(p_draws) -> pd.DataFrame:
    """Summarise posterior probability draws per row.

    Parameters
    ----------
    p_draws : array-like, shape (n_samples, n_rows)
        As returned by :func:`predict_probability_draws`.

    Returns
    -------
    pd.DataFrame, shape (n_rows, 8)
        One row per input row, with columns ``mean``, ``median``,
        ``ci50_lo``, ``ci50_hi`` (25/75%), ``ci90_lo``, ``ci90_hi``
        (5/95%) and ``ci95_lo``, ``ci95_hi`` (2.5/97.5%) — central
        credible intervals of the win probability. These intervals
        quantify parameter uncertainty about ``p``; the outcome itself
        is still Bernoulli given ``p``.
    """
    p = np.asarray(p_draws, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"p_draws must be 2-D, got shape {p.shape}")
    qs = np.quantile(p, [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975], axis=0)
    return pd.DataFrame(
        {
            "mean": p.mean(axis=0),
            "median": qs[3],
            "ci50_lo": qs[2],
            "ci50_hi": qs[4],
            "ci90_lo": qs[1],
            "ci90_hi": qs[5],
            "ci95_lo": qs[0],
            "ci95_hi": qs[6],
        }
    )
