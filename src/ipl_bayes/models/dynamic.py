"""M3 — temporal team strength: a hierarchical Gaussian random walk of
chasing-team effects over seasons.

Math
----
For row ``i`` in season ``s(i)`` with standardised features ``x_i``
and chasing-franchise index ``c_i``:

    logit(p_i) = alpha + beta . x_i + eff[c_i, s(i)]
    y_i ~ Bernoulli(p_i)

    alpha ~ Normal(0, alpha_sd),  beta ~ Normal(0, beta_sd)
    eff[f, 0] ~ Normal(0, sigma_init)                       (first season)
    eff[f, s] = eff[f, s-1] + eps[f, s],                     (s >= 1)
        eps[f, s] ~ Normal(0, sigma_walk)
    sigma_walk ~ HalfNormal(sigma_walk_sd)
    sigma_init ~ HalfNormal(sigma_init_sd)

Implemented explicitly (initial effect + cumulative sum of increments)
rather than via ``pm.GaussianRandomWalk``, so the time axis and the
initial condition are unambiguous in the code. ``eff`` is stored as a
``pm.Deterministic`` named ``eff_chase_season`` with shape
``(n_seasons, n_fran)``.

Why a random walk, and what it assumes
--------------------------------------
Team strength is not static: squads, auctions, retirements and form
move it year to year, and M1/M2's single static intercept per franchise
averages all of that away. A random walk says strength this season is
last season's strength plus a small unpredictable change — smooth
evolution, no mean reversion, no trend. That is a modelling choice,
not a fact: if a franchise genuinely rebuilds in one off-season, the
walk can only absorb it over several seasons, and it will lag.

Identifiability concerns (read before trusting M3)
--------------------------------------------------
1. Sparse cells. Train covers 14 seasons (2008-2021) x 15 franchises,
   but many franchise x season cells have zero rows: Chennai Super
   Kings are absent 2016-2017 (suspension), Deccan Chargers exist only
   2008-2012, Kochi Tuskers Kerala only 2011, Gujarat Lions only
   2016-2017, Pune Warriors only 2011-2013, Rising Pune Supergiant
   only 2016-2017, Sunrisers Hyderabad only from 2013. In a zero-row
   cell the effect is prior-driven: it is just the previous season's
   effect plus a ``sigma_walk`` increment, i.e. the walk interpolates
   through the gap. That is honest, but it means the "effect" in those
   cells is an assumption, not a measurement.
2. Level confounding. The global intercept ``alpha`` and the average
   level of ``eff`` are only weakly separated: shifting all effects by
   a constant and shifting ``alpha`` the other way leaves the
   likelihood nearly unchanged. The ``Normal(0, sigma_init)`` initial
   condition and the zero-centred increments anchor the level only
   softly. If ``sigma_init`` / ``sigma_walk`` posteriors are wide or
   the sampler shows poor R-hat / ESS on ``eff_chase_season``, this
   confounding is biting.
3. Walk variance vs noise. With ~100-200 rows per franchise-season
   cell, a small true ``sigma_walk`` is hard to distinguish from zero
   (the walk collapses to a static effect) and a large one is hard to
   distinguish from overfitting season noise. The posterior of
   ``sigma_walk`` is the diagnostic: near zero means "no detectable
   temporal movement"; large with wide intervals means "the data
   cannot pin the movement down".
4. No bowling walk. Only the chasing-team effect walks; the bowling
   side (if it matters) is folded into the static part. This keeps M3
   a direct temporal extension of M1, not of M2.

Test-season extrapolation (2022-2026)
--------------------------------------
The test seasons lie 1-5 steps beyond the last training season
(2021). The walk is extrapolated forward: for future season
``2021 + k``, ``eff[f] = eff[f, 2021] + sum of k fresh
Normal(0, sigma_walk) increments``. The variance therefore grows
linearly with ``k`` — predictions for 2026 are honestly much wider
than for 2022. :func:`temporal_predict_probability_draws` does this
per posterior draw, propagating both the uncertainty in
``sigma_walk`` and in the 2021 effect. Do not report M3 test
predictions without their intervals: the point prediction for 2026
carries five steps of accumulated walk variance.

Computational concerns
-----------------------
``eff_chase_season`` has ``n_seasons * n_fran`` = 14 * 15 = 210
parameters (plus 13 * 15 = 195 increment parameters underlying
them), against 15,731 training rows. NUTS handles this size, but
the random-walk geometry is strongly correlated along the time
axis, so expect slower sampling and lower ESS than M1; use
``target_accept=0.9`` and check divergences. Reduced sampling
(tune=500, draws=500, chains=4) is the right first fit: if
diagnostics are poor there, a full fit will not fix them.
"""

import numpy as np
import pymc as pm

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


def season_index(seasons, train_seasons):
    """Map season years to 0-based walk indices.

    ``train_seasons`` is the sorted list of training seasons
    (2008-2021 -> indices 0-13). Seasons after the last training
    season continue the index (2022 -> 14, ..., 2026 -> 18), which
    is what :func:`temporal_predict_probability_draws` treats as
    walk extrapolation. Seasons before the first training season
    raise ValueError.
    """
    train_seasons = sorted(train_seasons)
    base = {s: i for i, s in enumerate(train_seasons)}
    out = []
    for s in np.asarray(seasons):
        s = int(s)
        if s in base:
            out.append(base[s])
        elif s > train_seasons[-1]:
            out.append(len(train_seasons) + (s - train_seasons[-1]) - 1)
        else:
            raise ValueError(f"season {s} is before first train season")
    return np.asarray(out, dtype=int)


def build_temporal(
    X,
    y,
    chase_idx,
    season_idx,
    n_fran,
    n_seasons,
    *,
    alpha_sd: float = 2.0,
    beta_sd: float = 1.0,
    sigma_walk_sd: float = 1.0,
    sigma_init_sd: float = 1.0,
    franchises=None,
) -> pm.Model:
    """Build M3, the temporal chasing-team random-walk model.

    Parameters
    ----------
    X : array-like, shape (n_rows, n_features)
        Standardised feature matrix.
    y : array-like, shape (n_rows,)
        Binary labels (0/1).
    chase_idx : array-like of int, shape (n_rows,)
        Per-row chasing-franchise index (0..n_fran-1).
    season_idx : array-like of int, shape (n_rows,)
        Per-row season index (0..n_seasons-1 for training rows).
    n_fran : int
        Number of franchises (15 for the committed data).
    n_seasons : int
        Number of training seasons (14 for 2008-2021).
    alpha_sd, beta_sd : float
        Prior scales for the intercept and per-feature coefficients
        (same weakly informative values as M0/M1/M2).
    sigma_walk_sd, sigma_init_sd : float
        HalfNormal scales on the walk-increment SD and the
        first-season effect SD.
    franchises : list[str], optional
        Franchise names labelling the ``franchise`` coord.

    Returns
    -------
    pm.Model
        Variables: ``alpha``, ``beta``, ``sigma_walk``,
        ``sigma_init``, ``eff_init``, ``walk_increments``,
        ``eff_chase_season`` (Deterministic, dims
        ``("season", "franchise")``), plus observed ``y``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    chase_idx = np.asarray(chase_idx, dtype=int)
    season_idx = np.asarray(season_idx, dtype=int)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(f"y must be 1-D with len {X.shape[0]}, got shape {y.shape}")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"y must be binary (0/1), got {np.unique(y)}")
    if chase_idx.shape != (X.shape[0],) or season_idx.shape != (X.shape[0],):
        raise ValueError("chase_idx and season_idx must have one entry per row")
    if chase_idx.min() < 0 or chase_idx.max() >= n_fran:
        raise ValueError("chase_idx out of range")
    if season_idx.min() < 0 or season_idx.max() >= n_seasons:
        raise ValueError("season_idx out of range [0, n_seasons)")
    if n_fran < 1 or n_seasons < 2:
        raise ValueError("need n_fran >= 1 and n_seasons >= 2")
    if franchises is None:
        franchises = list(range(n_fran))
    if len(franchises) != n_fran:
        raise ValueError(f"len(franchises)={len(franchises)} != n_fran={n_fran}")
    seasons = list(range(n_seasons))

    with pm.Model(coords={"franchise": franchises, "season": seasons}) as model:
        alpha = pm.Normal("alpha", 0, alpha_sd)
        beta = pm.Normal("beta", 0, beta_sd, shape=X.shape[1])
        sigma_walk = pm.HalfNormal("sigma_walk", sigma_walk_sd)
        sigma_init = pm.HalfNormal("sigma_init", sigma_init_sd)
        eff_init = pm.Normal("eff_init", 0, sigma_init, shape=n_fran, dims="franchise")
        increments = pm.Normal(
            "walk_increments",
            0,
            sigma_walk,
            shape=(n_seasons - 1, n_fran),
        )
        # eff[s] = eff_init + cumsum(increments)[:s]; row 0 is eff_init.
        # walk_increments carries no dims: its first axis is time
        # (length n_seasons - 1), and cumsum is over that axis.
        eff = pm.Deterministic(
            "eff_chase_season",
            pm.math.concatenate(
                [
                    eff_init[None, :],
                    eff_init[None, :] + pm.math.cumsum(increments, axis=0),
                ],
                axis=0,
            ),
            dims=("season", "franchise"),
        )
        eta = alpha + pm.math.dot(X, beta) + eff[season_idx, chase_idx]
        pm.Bernoulli("y", logit_p=eta, observed=y)
    return model


def _flatten_posterior(trace, name):
    arr = trace.posterior[name].to_numpy()
    return arr.reshape(-1, *arr.shape[2:])


def _sigmoid(eta):
    with np.errstate(over="ignore", invalid="ignore"):
        return 1.0 / (1.0 + np.exp(-eta))


def temporal_predict_probability_draws(
    trace,
    X,
    chase_idx,
    season_idx,
    *,
    seed=42,
) -> np.ndarray:
    """Posterior draws of ``p`` under M3, with walk extrapolation.

    Parameters
    ----------
    trace : az.InferenceData
        A fitted M3 trace (``eff_chase_season`` shape
        ``(chain, draw, n_seasons, n_fran)``).
    X, chase_idx, season_idx : array-like
        Rows to predict. ``season_idx`` values below ``n_seasons``
        use the posterior walk directly; values at or above
        ``n_seasons`` are extrapolated forward: for a row ``k``
        steps beyond the last training season, the effect is the
        last-season effect plus ``k`` fresh ``Normal(0, sigma_walk)``
        increments drawn per posterior sample (seeded, so the
        extrapolation is reproducible). The variance therefore grows
        with distance from 2021, as it should.
    seed : int
        Seed for the extrapolation increments.

    Returns
    -------
    np.ndarray, shape (n_samples, n_rows)
        Posterior draws of ``p``.
    """
    X = np.asarray(X, dtype=float)
    chase_idx = np.asarray(chase_idx, dtype=int)
    season_idx = np.asarray(season_idx, dtype=int)
    alpha = _flatten_posterior(trace, "alpha")
    beta = _flatten_posterior(trace, "beta")
    eff = _flatten_posterior(trace, "eff_chase_season")
    # (n_samples, n_seasons, n_fran)
    sigma_walk = _flatten_posterior(trace, "sigma_walk")
    n_samples = alpha.shape[0]
    n_seasons = eff.shape[1]

    eta = alpha[:, None] + np.einsum("sj,ij->si", beta, X)
    # Per-row effect: posterior value for in-sample seasons,
    # extrapolated value for future seasons.
    eff_row = np.empty((n_samples, X.shape[0]))
    in_sample = season_idx < n_seasons
    if in_sample.any():
        eff_row[:, in_sample] = eff[:, season_idx[in_sample], chase_idx[in_sample]]
    if (~in_sample).any():
        rng = np.random.default_rng(seed)
        fut_idx = np.where(~in_sample)[0]
        steps = season_idx[fut_idx] - (n_seasons - 1)  # 1..5
        max_steps = int(steps.max())
        # increments[s, step, row]: fresh Normal(0, sigma_walk_s)
        inc = rng.normal(
            0,
            sigma_walk[:, None, None],
            size=(n_samples, max_steps, len(fut_idx)),
        )
        cum = np.cumsum(inc, axis=1)  # (n_samples, max_steps, n_fut)
        last = eff[:, n_seasons - 1, chase_idx[fut_idx]]  # (n_samples, n_fut)
        # cum[sample, steps-1, row] is the total walk after `steps` increments
        eff_row[:, fut_idx] = (
            last
            + cum[
                np.arange(n_samples)[:, None],
                (steps - 1)[None, :],
                np.arange(len(fut_idx))[None, :],
            ]
        )
    eta = eta + eff_row
    return _sigmoid(eta)


def summarize_walk(trace) -> dict:
    """Posterior summaries of the walk scales and the effects.

    Returns ``sigma_walk`` / ``sigma_init`` posterior mean and
    95% credible interval, the per-season SD of franchise effects
    across franchises (posterior mean), and the posterior mean of
    each franchise's 2021 (last training season) effect. A
    ``sigma_walk`` posterior concentrated near zero means the data
    see no detectable season-to-season movement; a wide one means
    the movement is not pinned down.
    """
    out = {}
    for name in ("sigma_walk", "sigma_init"):
        v = _flatten_posterior(trace, name).ravel()
        out[name] = {
            "mean": float(v.mean()),
            "sd": float(v.std()),
            "q025": float(np.quantile(v, 0.025)),
            "q50": float(np.quantile(v, 0.50)),
            "q975": float(np.quantile(v, 0.975)),
        }
    eff = _flatten_posterior(trace, "eff_chase_season")  # (S, T, F)
    eff_mean = eff.mean(axis=0)  # (T, F)
    out["sd_across_franchises_by_season_posterior_mean"] = [
        float(x) for x in eff_mean.std(axis=1)
    ]
    out["eff_2021_posterior_mean"] = [float(x) for x in eff_mean[-1]]
    out["eff_2008_posterior_mean"] = [float(x) for x in eff_mean[0]]
    return out
