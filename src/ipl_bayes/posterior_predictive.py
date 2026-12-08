"""Prior predictive checks, posterior predictive checks and uncertainty
outputs for the IPL Bayesian win-probability models (M0/M1/M2).

Self-contained by design: this module imports only numpy / pandas /
pymc / arviz / scikit-learn, never the sibling package modules (they
were built in parallel). The eta math is copied from the proven
``scripts/fit_models.py`` ``test_metrics`` computation
(``eta = alpha + X . beta`` plus team effects, then the logistic) and
is identical to it; the ``predict_probability_draws`` /
``prediction_summary`` functions below mirror the audit contract
(``docs/audit.md`` section 4) and the ``inference`` module's semantics
so results agree to numerical precision.

Two kinds of uncertainty — do not confuse them
----------------------------------------------
*Parameter uncertainty* is uncertainty about the win probability ``p``
itself: the posterior distribution of ``p`` for a row, summarised by
:func:`prediction_summary` (mean, median, central 50/90/95% credible
intervals). A wide interval means the model does not know ``p`` well.

*Outcome uncertainty* is uncertainty about the *result* given ``p``:
even if ``p`` were known exactly, the match outcome is a Bernoulli
draw with that ``p``. :func:`sample_outcome_draws` makes this explicit:
draw ``y_rep ~ Bernoulli(p)`` per posterior draw of ``p``. The spread
of ``y_rep`` is (almost always) much wider than the spread of ``p`` —
that is the game, not the model failing.

Prior predictive checks
------------------------
:func:`sample_prior_predictive` draws from the prior (no likelihood),
:func:`prior_predictive_probabilities` turns those draws into implied
win probabilities on a feature matrix, and
:func:`prior_predictive_summary` reports what distribution of ``p``
the priors imply: quantiles, and the mass piled up at the extremes
(``p < 0.01`` / ``p > 0.99``). A prior that routinely implies
near-certain wins or losses for ordinary game states is too wide,
whatever the marginal prior on ``beta`` looks like. For hierarchical
models, :func:`franchise_spread_from_prior` reports the per-draw
standard deviation of the franchise effects, i.e. how much
between-franchise spread a given ``sigma`` prior scale implies.

Posterior predictive checks
---------------------------
:func:`posterior_predictive_checks` compares replicated outcomes
``y_rep`` (Bernoulli draws from posterior ``p`` draws) against the
observed labels, overall and within bins of game situation
(wickets in hand, runs required). It reports, per bin, the observed
win proportion against the posterior-predictive mean proportion and
its 5-95% interval. A bin whose observed proportion falls far outside
its predictive interval is a place the model miscalibrates, not just
a place it is uncertain.

Unseen franchises
-----------------
Test-only franchises (Gujarat Titans, Lucknow Super Giants) have no
training rows. :func:`unseen_franchise_modes` reports all three ways
of predicting for them, explicitly:

* ``"population"`` — effects set to 0: the average-team prediction.
* ``"new"`` — a fresh effect drawn per row from
  ``Normal(0, sigma)`` using each posterior draw of ``sigma``: the
  predictive distribution for a brand-new franchise, propagating the
  uncertainty in the population scale.
* ``"conditional"`` — the trace's own effect draws for that franchise.
  Because there is no likelihood information for an unseen franchise,
  its posterior *is* its prior (draws centred at 0 with scale
  ``sigma``); this is the conditional-on-the-data estimate, and it is
  honest about how little the data say. It coincides with ``"new"``
  in distribution but differs in meaning: ``"conditional"`` is the
  posterior of *this* franchise's effect, ``"new"`` is the
  distribution for *a* new franchise.

Never silently treat an unseen team as an observed team.
"""

import numpy as np
import pandas as pd
import pymc as pm
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

TEAM_MODES = ("posterior", "population", "new")

# The 8 features, in the original order (scripts/fit_models.py).
FEATURES = [
    "target",
    "balls_remaining",
    "runs_needed",
    "crr",
    "rrr",
    "wickets_in_hand",
    "toss_win",
    "inn1_wickets",
]


def _sigmoid(eta):
    with np.errstate(over="ignore", invalid="ignore"):
        return 1.0 / (1.0 + np.exp(-eta))


def _flatten_posterior(trace, name):
    """Posterior draws of ``name`` with chains and draws flattened.

    Returns shape ``(n_samples, ...)`` with ``n_samples = chains*draws``.
    """
    arr = trace.posterior[name].to_numpy()
    return arr.reshape(-1, *arr.shape[2:])


def _flatten_prior(prior_idata, name):
    """Prior draws of ``name`` with chains and draws flattened."""
    arr = prior_idata.prior[name].to_numpy()
    return arr.reshape(-1, *arr.shape[2:])


# ----------------------------------------------------------------------
# Posterior probability draws + summaries (audit contract)
# ----------------------------------------------------------------------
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
        For test-only franchises, ``"posterior"`` draws are prior
        draws (posterior = prior): predictions are shrunk to the
        population mean, which is partial pooling working as designed.
    seed : int, optional
        Seed for ``team_mode="new"`` only; makes the fresh effect
        draws reproducible. Ignored otherwise.

    Returns
    -------
    np.ndarray, shape (n_samples, n_rows)
        Posterior draws of ``p`` (in [0, 1]), with
        ``n_samples = chains * draws`` flattened in chain-major order.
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

    # Same computation as scripts/fit_models.py test_metrics.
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
    return _sigmoid(eta)


def prediction_summary(p_draws) -> pd.DataFrame:
    """Summarise posterior probability draws per row (audit contract).

    Parameters
    ----------
    p_draws : array-like, shape (n_samples, n_rows)
        As returned by :func:`predict_probability_draws`.

    Returns
    -------
    pd.DataFrame, shape (n_rows, 8)
        Columns ``mean``, ``median``, ``ci50_lo``, ``ci50_hi`` (25/75%),
        ``ci90_lo``, ``ci90_hi`` (5/95%) and ``ci95_lo``, ``ci95_hi``
        (2.5/97.5%) — central credible intervals of the win
        probability. These quantify *parameter* uncertainty about ``p``;
        the outcome itself is still Bernoulli given ``p``.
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


def sample_outcome_draws(p_draws, seed=42) -> np.ndarray:
    """Bernoulli outcome draws given posterior probability draws.

    Parameters
    ----------
    p_draws : array-like, shape (n_samples, n_rows)
        Posterior draws of ``p``.
    seed : int
        Seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_samples, n_rows), dtype int
        ``y_rep`` draws. Their spread is *outcome* uncertainty
        (Bernoulli given ``p``) on top of the parameter uncertainty
        already in ``p_draws``; compare the two spreads before
        concluding a prediction is "uncertain" because of the model.
    """
    p = np.asarray(p_draws, dtype=float)
    rng = np.random.default_rng(seed)
    return (rng.random(p.shape) < p).astype(int)


def unseen_franchise_modes(trace, X, chase_idx, bowl_idx=None, *, seed=42):
    """All three prediction modes for unseen (test-only) franchises.

    Returns ``{"population": p, "new": p, "conditional": p}`` where each
    ``p`` is an ``(n_samples, n_rows)`` array of win-probability draws
    for the supplied rows (call it on the unseen-franchise rows only).
    ``"conditional"`` is ``team_mode="posterior"``: the trace's own
    effect draws for those franchises, which equal prior draws because
    no training row informs them. ``"population"`` sets effects to 0
    and ``"new"`` draws a fresh effect per row from ``Normal(0, sigma)``.
    """
    return {
        "population": predict_probability_draws(
            trace, X, chase_idx, bowl_idx, team_mode="population"
        ),
        "new": predict_probability_draws(
            trace, X, chase_idx, bowl_idx, team_mode="new", seed=seed
        ),
        "conditional": predict_probability_draws(
            trace, X, chase_idx, bowl_idx, team_mode="posterior"
        ),
    }


# ----------------------------------------------------------------------
# Prior predictive checks
# ----------------------------------------------------------------------
def sample_prior_predictive(model, draws=500, seed=42):
    """Draw from the prior predictive distribution of ``model``.

    Uses ``pm.sample_prior_predictive`` (PyMC 6.4.0) with
    ``random_seed``; returns the InferenceData with ``prior`` and
    ``prior_predictive`` groups. ``draws`` is the number of prior
    samples (500 is enough to see the shape of the implied ``p``
    distribution; it is not a posterior).
    """
    with model:
        prior = pm.sample_prior_predictive(draws=draws, random_seed=seed)
    return prior


def prior_predictive_probabilities(
    prior_idata, X, chase_idx=None, bowl_idx=None
) -> np.ndarray:
    """Implied win probabilities from prior draws.

    Computes ``eta = alpha + X . beta`` (+ team effects when the
    prior contains them) from the ``prior`` group of a
    ``sample_prior_predictive`` result, then the logistic. This is
    the same eta math as :func:`predict_probability_draws`, applied
    to prior draws instead of posterior draws.

    Returns
    -------
    np.ndarray, shape (n_draws, n_rows)
        Prior draws of ``p`` for each row.
    """
    X = np.asarray(X, dtype=float)
    prior = prior_idata.prior
    alpha = _flatten_prior(prior_idata, "alpha")
    beta = _flatten_prior(prior_idata, "beta")
    eta = alpha[:, None] + np.einsum("sj,ij->si", beta, X)
    if "eff_chase" in prior:
        if chase_idx is None:
            raise ValueError("chase_idx is required: prior has eff_chase")
        eff_c = _flatten_prior(prior_idata, "eff_chase")
        eta = eta + eff_c[:, np.asarray(chase_idx, dtype=int)]
    if "eff_bowl" in prior:
        if bowl_idx is None:
            raise ValueError("bowl_idx is required: prior has eff_bowl")
        eff_b = _flatten_prior(prior_idata, "eff_bowl")
        eta = eta + eff_b[:, np.asarray(bowl_idx, dtype=int)]
    return _sigmoid(eta)


def prior_predictive_summary(p_draws, y_obs=None) -> dict:
    """Summarise what win-probability distribution the priors imply.

    Parameters
    ----------
    p_draws : array-like, shape (n_draws, n_rows)
        Prior draws of ``p`` from
        :func:`prior_predictive_probabilities`.
    y_obs : array-like, optional
        Observed labels, used only to report the observed win
        proportion alongside the prior-implied one.

    Returns
    -------
    dict with: ``n_draws``, ``n_rows``, ``mean_p`` (mean over all
    draws and rows), quantiles of ``p`` (``q01`` … ``q99``),
    ``frac_p_lt_0.01``, ``frac_p_gt_0.99``, ``frac_p_lt_0.05``,
    ``frac_p_gt_0.95`` (fraction of all draw×row probabilities in
    the extreme tails), ``mean_p_per_draw`` quantiles (how much the
    *average* implied win probability varies across prior draws),
    and, when ``y_obs`` is given, ``observed_win_proportion`` and
    the distribution of the prior-predictive *outcome* proportion
    implied by the mean ``p`` per draw.
    """
    p = np.asarray(p_draws, dtype=float)
    out = {
        "n_draws": int(p.shape[0]),
        "n_rows": int(p.shape[1]),
        "mean_p": float(p.mean()),
        "q01": float(np.quantile(p, 0.01)),
        "q05": float(np.quantile(p, 0.05)),
        "q25": float(np.quantile(p, 0.25)),
        "q50": float(np.quantile(p, 0.50)),
        "q75": float(np.quantile(p, 0.75)),
        "q95": float(np.quantile(p, 0.95)),
        "q99": float(np.quantile(p, 0.99)),
        "frac_p_lt_0.01": float((p < 0.01).mean()),
        "frac_p_gt_0.99": float((p > 0.99).mean()),
        "frac_p_lt_0.05": float((p < 0.05).mean()),
        "frac_p_gt_0.95": float((p > 0.95).mean()),
        "mean_p_per_draw_q05": float(np.quantile(p.mean(axis=1), 0.05)),
        "mean_p_per_draw_q50": float(np.quantile(p.mean(axis=1), 0.50)),
        "mean_p_per_draw_q95": float(np.quantile(p.mean(axis=1), 0.95)),
    }
    if y_obs is not None:
        y_obs = np.asarray(y_obs)
        out["observed_win_proportion"] = float(y_obs.mean())
        # Prior-predictive outcome proportion per draw, using each
        # draw's mean p as the expected win rate for that draw.
        out["implied_win_prop_q05"] = float(np.quantile(p.mean(axis=1), 0.05))
        out["implied_win_prop_q95"] = float(np.quantile(p.mean(axis=1), 0.95))
    return out


def franchise_spread_from_prior(prior_idata, var="eff_chase") -> dict:
    """Between-franchise spread implied by the hierarchical prior.

    For each prior draw, takes the standard deviation of the
    franchise effects across franchises; reports the distribution
    of that SD (mean, quantiles). Compare across ``sigma`` prior
    scales: a HalfNormal(2) prior on ``sigma`` implies roughly
    twice the between-franchise logit spread of HalfNormal(1),
    and the implied spread in *probability* terms at a reference
    state (``eta = 0``) is ``sigmoid(sd) - sigmoid(-sd)`` wide.
    """
    eff = _flatten_prior(prior_idata, var)  # (n_draws, n_fran)
    sd_per_draw = eff.std(axis=1)
    return {
        "variable": var,
        "n_draws": int(eff.shape[0]),
        "n_franchises": int(eff.shape[1]),
        "sd_mean": float(sd_per_draw.mean()),
        "sd_q05": float(np.quantile(sd_per_draw, 0.05)),
        "sd_q50": float(np.quantile(sd_per_draw, 0.50)),
        "sd_q95": float(np.quantile(sd_per_draw, 0.95)),
        "implied_p_spread_at_eta0_q50": float(
            _sigmoid(np.quantile(sd_per_draw, 0.50))
            - _sigmoid(-np.quantile(sd_per_draw, 0.50))
        ),
    }


def extreme_prior_combination_summary(p_draws, X, feature_names=None) -> dict:
    """How extreme do implied probabilities get at extreme game states?

    Splits rows by the standardised ``rrr`` feature (the dominant
    coefficient in the fitted models) into the lowest and highest
    deciles and reports the implied-``p`` quantiles within each.
    If the priors imply near-0 / near-1 probabilities *en masse*
    even for ordinary states, the prior is too wide; extremes at
    genuinely extreme states (e.g. needing 150 off 12 balls) are
    expected and not evidence against the prior.
    """
    p = np.asarray(p_draws, dtype=float)
    X = np.asarray(X, dtype=float)
    rrr_col = (
        list(feature_names).index("rrr")
        if feature_names is not None and "rrr" in feature_names
        else 4
    )
    rrr = X[:, rrr_col]
    lo = rrr <= np.quantile(rrr, 0.1)
    hi = rrr >= np.quantile(rrr, 0.9)
    out = {}
    for name, mask in (("rrr_lowest_decile", lo), ("rrr_highest_decile", hi)):
        sub = p[:, mask]
        out[name] = {
            "n_rows": int(mask.sum()),
            "mean_p": float(sub.mean()),
            "q05": float(np.quantile(sub, 0.05)),
            "q50": float(np.quantile(sub, 0.50)),
            "q95": float(np.quantile(sub, 0.95)),
            "frac_p_lt_0.01": float((sub < 0.01).mean()),
            "frac_p_gt_0.99": float((sub > 0.99).mean()),
        }
    return out


# ----------------------------------------------------------------------
# Posterior predictive checks
# ----------------------------------------------------------------------
def _thin_indices(n_samples, n_keep, seed=42):
    """Evenly spaced indices (plus shuffle-free) thinning to n_keep draws."""
    if n_keep is None or n_keep >= n_samples:
        return np.arange(n_samples)
    return np.linspace(0, n_samples - 1, n_keep).round().astype(int)


def posterior_predictive_checks(
    trace,
    X,
    y,
    chase_idx=None,
    bowl_idx=None,
    *,
    wickets=None,
    runs_needed=None,
    n_keep=1000,
    seed=42,
    team_mode="posterior",
):
    """Posterior predictive checks: replicated vs observed win proportions.

    Draws ``y_rep ~ Bernoulli(p)`` from thinned posterior draws of
    ``p`` (thinning keeps the ``(n_samples, n_rows)`` arrays tractable
    for 15k rows) and compares replicated win proportions with the
    observed proportion, overall and within bins of game situation.

    Parameters
    ----------
    trace, X, y, chase_idx, bowl_idx
        As in :func:`predict_probability_draws`; ``y`` is the observed
        labels for the same rows as ``X``.
    wickets : array-like, optional
        Wickets in hand per row (raw counts). Bins: 1-3, 4-5, 6-7,
        8, 9, 10.
    runs_needed : array-like, optional
        Runs still needed per row. Bins: 0-20, 20-50, 50-100,
        100-150, 150+.
    n_keep : int
        Posterior draws kept after even thinning (default 1000 of
        4000). Thinning is deterministic (even spacing), not random.
    seed : int
        Seed for the Bernoulli ``y_rep`` draws.
    team_mode : str
        Passed through to :func:`predict_probability_draws`.

    Returns
    -------
    dict with:
    ``overall`` — observed proportion, replicated mean proportion
    and its 5/95% interval across draws, plus the posterior
    predictive p-value ``P(rep proportion >= observed)``;
    ``by_wickets`` / ``by_runs_needed`` — one row per bin with
    ``n``, ``observed``, ``rep_mean``, ``rep_q05``, ``rep_q95``
    and ``p_value`` (same definition per bin);
    ``p_mean`` — posterior-mean ``p`` per row (for calibration);
    ``y_rep`` — the thinned replicated outcomes
    (``n_keep`` x ``n_rows``), returned so callers can build
    further checks without re-drawing.
    """
    y = np.asarray(y)
    p_all = predict_probability_draws(
        trace, X, chase_idx, bowl_idx, team_mode=team_mode
    )
    keep = _thin_indices(p_all.shape[0], n_keep)
    p = p_all[keep]
    del p_all
    y_rep = sample_outcome_draws(p, seed=seed)

    def _bin_report(mask):
        rep = y_rep[:, mask].mean(axis=1)
        return {
            "n": int(mask.sum()),
            "observed": float(y[mask].mean()),
            "rep_mean": float(rep.mean()),
            "rep_q05": float(np.quantile(rep, 0.05)),
            "rep_q95": float(np.quantile(rep, 0.95)),
            "p_value": float((rep >= y[mask].mean()).mean()),
        }

    overall = _bin_report(np.ones(len(y), dtype=bool))
    out = {
        "overall": overall,
        "by_wickets": {},
        "by_runs_needed": {},
        "p_mean": p.mean(axis=0),
        "y_rep": y_rep,
        "n_keep": len(keep),
    }
    if wickets is not None:
        w = np.asarray(wickets)
        for label, mask in (
            ("1-3", (w >= 1) & (w <= 3)),
            ("4-5", (w >= 4) & (w <= 5)),
            ("6-7", (w >= 6) & (w <= 7)),
            ("8", w == 8),
            ("9", w == 9),
            ("10", w == 10),
        ):
            if mask.sum():
                out["by_wickets"][label] = _bin_report(mask)
    if runs_needed is not None:
        r = np.asarray(runs_needed, dtype=float)
        for label, mask in (
            ("0-20", (r >= 0) & (r <= 20)),
            ("20-50", (r > 20) & (r <= 50)),
            ("50-100", (r > 50) & (r <= 100)),
            ("100-150", (r > 100) & (r <= 150)),
            ("150+", r > 150),
        ):
            if mask.sum():
                out["by_runs_needed"][label] = _bin_report(mask)
    return out


def calibration_table(y_true, p_mean, n_bins=10) -> pd.DataFrame:
    """Calibration by predicted-probability decile + ECE.

    Equal-width bins over [0, 1]; per bin the mean predicted ``p``
    against the observed win rate, with the bin's contribution to
    the expected calibration error (ECE). ECE is the
    count-weighted mean absolute gap across bins. A well-calibrated
    model has observed ≈ predicted in every bin; the table shows
    *where* it is not, which a single ECE number hides.
    """
    y_true = np.asarray(y_true)
    p_mean = np.asarray(p_mean, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    ece = 0.0
    for b in range(n_bins):
        mask = (p_mean >= edges[b]) & (
            p_mean < edges[b + 1] if b < n_bins - 1 else p_mean <= edges[b + 1]
        )
        n = int(mask.sum())
        if n == 0:
            rows.append(
                {
                    "bin": f"[{edges[b]:.1f}, {edges[b + 1]:.1f})",
                    "n": 0,
                    "mean_p": float("nan"),
                    "observed": float("nan"),
                    "gap": float("nan"),
                }
            )
            continue
        mp = float(p_mean[mask].mean())
        obs = float(y_true[mask].mean())
        ece += (n / len(y_true)) * abs(obs - mp)
        rows.append(
            {
                "bin": f"[{edges[b]:.1f}, {edges[b + 1]:.1f})",
                "n": n,
                "mean_p": mp,
                "observed": obs,
                "gap": obs - mp,
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["ece"] = float(ece)
    return df


def evaluate_probabilities(y_true, p_mean, *, threshold=0.5) -> dict:
    """Test metrics on posterior-mean probabilities (audit contract).

    Returns ``{auc, log_loss, brier, accuracy, ece, n}`` — the same
    AUC / log-loss / Brier computation as ``scripts/fit_models.py``
    ``test_metrics``, plus accuracy at ``threshold`` and ECE from
    :func:`calibration_table` (10 equal-width bins).
    """
    y_true = np.asarray(y_true)
    p_mean = np.asarray(p_mean, dtype=float)
    ece = float(calibration_table(y_true, p_mean).attrs["ece"])
    return {
        "auc": float(roc_auc_score(y_true, p_mean)),
        "log_loss": float(log_loss(y_true, p_mean)),
        "brier": float(brier_score_loss(y_true, p_mean)),
        "accuracy": float(((p_mean >= threshold).astype(int) == y_true).mean()),
        "ece": ece,
        "n": len(y_true),
    }
