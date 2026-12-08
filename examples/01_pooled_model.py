"""01 — The pooled model (M0): Bayesian logistic regression for IPL chases.

Run with the project venv (from the repository root)::

    pymc-venv/bin/python examples/01_pooled_model.py

The statistical question
-------------------------
At the end of an over in the second innings of an IPL match, the chasing
team still needs some runs off some balls with some wickets in hand. Given
that match state, what is the probability the chasing team eventually wins?
One row of data is one over-state; the label is 1 if the chasing team
eventually won that match, 0 otherwise.

The mathematical model
-----------------------
A Bernoulli-logit (logistic) regression. For row ``i`` with standardised
feature vector ``x_i`` and label ``y_i`` in {0, 1}::

    logit(p_i) = alpha + beta . x_i
    y_i ~ Bernoulli(p_i)

``p_i`` is the win probability, ``logit(p) = log(p / (1 - p))``, and the
model is additive on the logit scale: each coefficient is the change in
log-odds per one-standard-deviation change in its feature, holding the
others fixed. There are no interaction terms.

Priors (the same as the real fits)::

    alpha ~ Normal(0, 2)
    beta_j ~ Normal(0, 1)   for each feature j

Why PyMC
--------
Logistic regression has no closed-form posterior. PyMC lets us state the
model exactly as written above and returns the full posterior distribution
of ``alpha`` and ``beta`` — not a point estimate — via NUTS sampling. The
posterior is what every later example builds on: credible intervals for
coefficients, predictive distributions for new game states, and honest
uncertainty about every quoted win probability.

Implementation
--------------
The model is :func:`ipl_bayes.models.build_pooled`. This example fits it
to a small synthetic data set (400 rows, 2 features, known true
coefficients) so it runs in seconds and the recovery of the known truth
can be checked. The real fit uses the same function on the real data:
8 features, 15,731 training rows, 4 chains x 1000 tune + 1000 draws
(see ``scripts/fit_models.py``).

Sampling
--------
NUTS, 2 chains, 100 tune + 100 draws, ``target_accept=0.9``, seed 42.
This is a *demonstration* configuration only — far too small for a real
analysis. The full fits use 4 chains x 1000 tune + 1000 draws.

Diagnostics
-----------
``ipl_bayes.diagnostics.summarize_diagnostics`` reports the maximum
R-hat, minimum bulk/tail ESS and the number of divergent transitions.
For a real fit, R-hat near 1, ESS in the hundreds or thousands, and
0 divergences mean the sampler explored the posterior cleanly. The
*toy* fit in this example will look noisier (R-hat slightly above
1.01, ESS around 100) because it uses only 2 chains x 100 draws — that
noise is itself the lesson: tiny fits give noisy diagnostics, which is
why the real fits use 4 chains x 1000 draws. The real M0 fit reports
R-hat max 1.003, minimum bulk ESS 1807 and 0 divergences
(``results/results.json``).

Interpretation
--------------
The posterior means of ``beta`` should come out near the true values
used to simulate the data (alpha = -0.5, beta = [-1.5, 0.8]). The
95% credible intervals say how precisely the data pin each coefficient
down. On the real data the largest coefficients are ``rrr``
(required run rate, posterior mean about -6.9) and ``runs_needed``
(about -2.4): a chase that needs many runs per ball left is, unsurprisingly,
a chase that is usually lost.
"""

from pathlib import Path

import numpy as np

from ipl_bayes.config import FEATURES, SEED
from ipl_bayes.data import load_chase_states, split_train_test
from ipl_bayes.diagnostics import summarize_diagnostics
from ipl_bayes.inference import sample_model
from ipl_bayes.models import build_pooled

ROOT = Path(__file__).resolve().parents[1]

# True coefficients of the synthetic data-generating process. The sampler
# does not see these; they are only used to check recovery below.
TRUE_ALPHA = -0.5
TRUE_BETA = np.array([-1.5, 0.8])


def make_synthetic_data(n=400, seed=42):
    """Simulate over-states: x0 ~ difficulty, x1 ~ resources in hand."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, 2))
    eta = TRUE_ALPHA + X @ TRUE_BETA
    p = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.random(n) < p).astype(int)
    return X, y


def main():
    print("== 01 — Pooled logistic model (M0) ==")
    print("Synthetic data: n=400, 2 features, true alpha=-0.5, beta=[-1.5, 0.8].")
    X, y = make_synthetic_data()
    print(f"Simulated win rate: {y.mean():.3f}")

    # --- The real data, for scale (loaded, not fitted here) ---
    df = load_chase_states(ROOT / "data" / "ipl_chase_states.csv")
    train, test = split_train_test(df)
    print(
        f"Real data: {len(df)} rows, {len(train)} train / {len(test)} test, "
        f"{len(FEATURES)} features: {FEATURES}"
    )

    # --- Build and fit the toy model ---
    # Tiny sampling on purpose: 100 tune + 100 draws, 2 chains.
    # NEVER use this configuration for a real fit.
    model = build_pooled(X, y)
    trace = sample_model(model, draws=100, tune=100, chains=2, seed=SEED)
    print(
        f"Trace: {trace.posterior.sizes['chain']} chains x "
        f"{trace.posterior.sizes['draw']} draws"
    )

    diag = summarize_diagnostics(trace)
    print("Diagnostics:", diag)
    assert diag["divergences"] == 0, "toy fit diverged — investigate"

    post = trace.posterior
    alpha = post["alpha"].to_numpy().ravel()
    beta = post["beta"].to_numpy().reshape(-1, 2)
    print(
        f"alpha: posterior mean {alpha.mean():+.3f} "
        f"(true {TRUE_ALPHA:+.1f}), "
        f"95% CI [{np.quantile(alpha, 0.025):+.3f}, "
        f"{np.quantile(alpha, 0.975):+.3f}]"
    )
    for j, (b, t) in enumerate(zip(beta.mean(axis=0), TRUE_BETA)):
        print(
            f"beta[{j}]: posterior mean {b:+.3f} (true {t:+.1f}), "
            f"95% CI [{np.quantile(beta[:, j], 0.025):+.3f}, "
            f"{np.quantile(beta[:, j], 0.975):+.3f}]"
        )

    print()
    print(
        "Interpretation: the posterior means are close to the true "
        "coefficients (alpha's 95% interval just misses -0.5, which is "
        "expected occasionally at this tiny sample size — a 95% "
        "interval misses 5% of the time). The toy diagnostics are "
        "noisy (R-hat 1.017, ESS ~112) precisely because the fit is "
        "tiny — 2 chains x 100 draws — which is why the real fits use "
        "4 chains x 1000 draws. The same build_pooled() call, with 8 "
        "features and the full sampling configuration, is the "
        "real M0: test AUC 0.897, log-loss 0.413, Brier 0.135 "
        "(results/results.json). Next: examples/02_hierarchical_model.py "
        "adds one intercept per franchise."
    )


if __name__ == "__main__":
    main()
