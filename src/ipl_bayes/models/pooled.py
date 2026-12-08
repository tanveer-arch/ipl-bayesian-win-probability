"""M0 — the pooled logistic model.

Math
----
For row ``i`` with standardised feature vector ``x_i`` and label
``y_i`` in {0, 1} (1 = chasing team eventually won):

    logit(p_i) = alpha + beta . x_i
    y_i ~ Bernoulli(p_i)

Priors (weakly informative, no prior predictive check was performed —
see ``docs/model_assumptions.md``):

    alpha ~ Normal(0, alpha_sd)      (default alpha_sd = 2)
    beta_j ~ Normal(0, beta_sd)      (default beta_sd = 1, per feature)

The model is additive on the logit scale: no interaction terms, and
``beta`` coefficients are conditional associations, not causal effects
(the features are algebraically linked — see :mod:`ipl_bayes.features`).
"""

import numpy as np
import pymc as pm


def build_pooled(X, y, *, alpha_sd: float = 2.0, beta_sd: float = 1.0) -> pm.Model:
    """Build the pooled Bernoulli-logit model (M0).

    Parameters
    ----------
    X : array-like, shape (n_rows, n_features)
        Standardised feature matrix.
    y : array-like, shape (n_rows,)
        Binary labels (0/1).
    alpha_sd, beta_sd : float
        Prior scales for the intercept and the per-feature coefficients.

    Returns
    -------
    pm.Model
        The PyMC model with variables ``alpha``, ``beta`` and observed
        ``y``. Use :func:`ipl_bayes.inference.sample_model` to fit it.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(f"y must be 1-D with len {X.shape[0]}, got shape {y.shape}")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"y must be binary (0/1), got {np.unique(y)}")

    with pm.Model() as model:
        alpha = pm.Normal("alpha", 0, alpha_sd)
        beta = pm.Normal("beta", 0, beta_sd, shape=X.shape[1])
        eta = alpha + pm.math.dot(X, beta)
        pm.Bernoulli("y", logit_p=eta, observed=y)
    return model
