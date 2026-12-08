"""M1 / M2 — hierarchical models with franchise random intercepts.

Math
----
For row ``i`` with standardised features ``x_i``, chasing-franchise index
``c_i`` and bowling-franchise index ``b_i``:

    logit(p_i) = alpha + beta . x_i + eff_chase[c_i]            (M1)
    logit(p_i) = alpha + beta . x_i + eff_chase[c_i]
                 + eff_bowl[b_i]                                (M2)
    y_i ~ Bernoulli(p_i)

Partial pooling. Each franchise gets its own intercept, but the
intercepts are drawn from a shared population distribution instead of
being estimated freely:

    sigma_chase ~ HalfNormal(sigma_sd)
    eff_chase[f] ~ Normal(0, sigma_chase)   for each franchise f
    sigma_bowl  ~ HalfNormal(sigma_sd)      (M2 only)
    eff_bowl[f]  ~ Normal(0, sigma_bowl)    (M2 only)

A franchise with many training rows gets an effect close to its own
data; a franchise with few (or no) training rows is shrunk towards the
population mean (effect 0). Test-only franchises (Gujarat Titans,
Lucknow Super Giants — debuted 2022) have no training rows at all, so
their posterior is the prior: predictions for them use the population
mean. That is partial pooling working as designed, not a bug.

Priors for ``alpha`` / ``beta`` are the same weakly informative priors
as M0 (see :mod:`ipl_bayes.models.pooled`).

Team effects are static: one intercept per franchise for 2008-2026,
with no temporal structure. The model dimension is the number of
franchises over train + test (15), fixed via the ``franchise`` coord,
so test-only franchises occupy a slot even though they never appear in
the training data.
"""

import numpy as np
import pymc as pm


def build_hierarchical(
    X,
    y,
    chase_idx,
    bowl_idx,
    n_fran,
    *,
    crossed: bool,
    alpha_sd: float = 2.0,
    beta_sd: float = 1.0,
    sigma_sd: float = 1.0,
    franchises=None,
) -> pm.Model:
    """Build the hierarchical franchise-intercept model.

    Parameters
    ----------
    X : array-like, shape (n_rows, n_features)
        Standardised feature matrix.
    y : array-like, shape (n_rows,)
        Binary labels (0/1).
    chase_idx, bowl_idx : array-like of int, shape (n_rows,)
        Per-row franchise indices (see
        :func:`ipl_bayes.data.franchise_index`). ``bowl_idx`` is ignored
        when ``crossed=False`` but is still required, keeping the call
        signature identical for M1 and M2.
    n_fran : int
        Number of franchises (15 for the committed data: all franchises
        over train + test).
    crossed : bool
        ``False`` -> M1 (chasing-team intercept only);
        ``True`` -> M2 (crossed chasing + bowling intercepts).
    alpha_sd, beta_sd, sigma_sd : float
        Prior scales: intercept, per-feature coefficients, and the
        HalfNormal scale on the team-effect standard deviations.
    franchises : list[str], optional
        Franchise names labelling the ``franchise`` coord. When omitted,
        the coord is labelled ``0..n_fran-1``.

    Returns
    -------
    pm.Model
        The PyMC model with coords ``{"franchise": franchises}`` and
        variables ``alpha``, ``beta``, ``sigma_chase``, ``eff_chase``
        (dims ``franchise``) and, when ``crossed=True``, ``sigma_bowl``
        and ``eff_bowl`` (dims ``franchise``), plus observed ``y``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    chase_idx = np.asarray(chase_idx, dtype=int)
    bowl_idx = np.asarray(bowl_idx, dtype=int)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(f"y must be 1-D with len {X.shape[0]}, got shape {y.shape}")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"y must be binary (0/1), got {np.unique(y)}")
    if chase_idx.shape != (X.shape[0],) or bowl_idx.shape != (X.shape[0],):
        raise ValueError(
            "chase_idx and bowl_idx must have one entry per row: "
            f"got {chase_idx.shape}, {bowl_idx.shape} for {X.shape[0]} rows"
        )
    if n_fran < 1:
        raise ValueError(f"n_fran must be >= 1, got {n_fran}")
    for name, idx in (("chase_idx", chase_idx), ("bowl_idx", bowl_idx)):
        if idx.min() < 0 or idx.max() >= n_fran:
            raise ValueError(
                f"{name} out of range [0, {n_fran}): min {idx.min()}, max {idx.max()}"
            )
    if franchises is None:
        franchises = list(range(n_fran))
    if len(franchises) != n_fran:
        raise ValueError(f"len(franchises)={len(franchises)} != n_fran={n_fran}")

    with pm.Model(coords={"franchise": franchises}) as model:
        alpha = pm.Normal("alpha", 0, alpha_sd)
        beta = pm.Normal("beta", 0, beta_sd, shape=X.shape[1])
        eta = alpha + pm.math.dot(X, beta)
        sigma_chase = pm.HalfNormal("sigma_chase", sigma_sd)
        eff_chase = pm.Normal(
            "eff_chase", 0, sigma_chase, shape=n_fran, dims="franchise"
        )
        eta = eta + eff_chase[chase_idx]
        if crossed:
            sigma_bowl = pm.HalfNormal("sigma_bowl", sigma_sd)
            eff_bowl = pm.Normal(
                "eff_bowl", 0, sigma_bowl, shape=n_fran, dims="franchise"
            )
            eta = eta + eff_bowl[bowl_idx]
        pm.Bernoulli("y", logit_p=eta, observed=y)
    return model
