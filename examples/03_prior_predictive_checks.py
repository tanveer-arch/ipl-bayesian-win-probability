"""03 — Prior predictive checks: what do the priors imply before seeing data?

Run with the project venv (from the repository root)::

    pymc-venv/bin/python examples/03_prior_predictive_checks.py

The statistical question
-------------------------
The models use priors that were chosen as "weakly informative" without
evidence (``alpha ~ Normal(0, 2)``, ``beta ~ Normal(0, 1)``,
``sigma ~ HalfNormal(1)``). Do those priors actually imply reasonable
win probabilities? A prior that looks harmless on one coefficient can
imply absurd predictions once eight coefficients and the logistic
transformation combine. The check is done *before* looking at the
posterior: draw parameters from the prior, push them through the model,
and look at the implied distribution of win probabilities.

The mathematical model
-----------------------
The same logit model as examples 01–02, but with parameters drawn from
the prior instead of the posterior::

    alpha, beta ~ prior;  eta = alpha + beta . x;  p = sigmoid(eta)

For M1/M2 the team effects are also drawn from their prior,
``eff ~ Normal(0, sigma)`` with ``sigma ~ HalfNormal(1)``. The question
is what distribution of ``p`` results on the real training rows.

Why PyMC
--------
``pm.sample_prior_predictive`` draws from the prior of a model defined
in PyMC code — the same model object that is later fitted, so the check
cannot drift away from the fitted model. No likelihood evaluation and no
MCMC are involved, so it is cheap.

Implementation
--------------
:func:`ipl_bayes.posterior_predictive.sample_prior_predictive` draws
200 prior samples for M0 and M1 on the real (standardised) training
features; :func:`prior_predictive_probabilities` turns them into implied
``p`` values; :func:`prior_predictive_summary` reports quantiles and the
mass in the extreme tails (``p < 0.01`` / ``p > 0.99``); and
:func:`franchise_spread_from_prior` reports the between-franchise spread
implied by the ``sigma`` prior. The stored full results (500 draws, all
three models) live in
``results/prior_predictive/prior_predictive_summary.json`` and are printed
alongside for comparison.

Sampling
--------
Prior sampling only — no NUTS, no likelihood. 200 draws here (the stored
analysis used 500). The number of draws is a Monte Carlo choice, not a
modelling choice: 200 is enough to see the shape of the implied ``p``
distribution.

Diagnostics
-----------
There are no MCMC diagnostics for prior draws (they are independent
samples, not a Markov chain). The diagnostic here is substantive: is the
implied ``p`` distribution plausible? Two warning signs would be (a) a
large fraction of implied probabilities piled at 0 or 1 for ordinary
game states, and (b) a per-draw mean win proportion that varies wildly
across draws.

Interpretation
--------------
The stored analysis (500 prior draws, 15,731 training rows) finds the
priors are *much wider than "weakly informative" suggests*: about 8–10%
of implied probabilities fall below 0.01 and about 9–11% above 0.99
(M0: 8.2% / 8.9%; M1: 8.3% / 8.9%; M2: 9.8% / 10.9%), and the mean win
proportion implied by a single prior draw has a 90% interval of
roughly 0.12–0.87 for M0 — i.e. one prior draw can imply that chasers
win 12% of games and another that they win 87%. The observed train win
proportion is 0.5407, which sits comfortably inside that range, so the
prior does not rule the data out — but it barely constrains anything
either. For M1, the ``sigma ~ HalfNormal(1)`` prior implies a median
between-franchise SD of about 0.58 on the logit scale, i.e. a typical
franchise shifts the win probability by roughly 0.28 at a balanced game
state (eta = 0); doubling the ``sigma`` scale to HalfNormal(2) roughly
doubles that spread. The prior sensitivity analysis
(``results/sensitivity/summary.json``) shows the posterior is
nevertheless insensitive to these choices — the data overwhelm the
prior — but the priors should be described as *wide*, not weakly
informative, in any honest write-up. See ``docs/methodology.md``.
"""

import json
from pathlib import Path

import numpy as np

from ipl_bayes.config import FEATURES
from ipl_bayes.data import franchise_index, load_chase_states, split_train_test
from ipl_bayes.models import build_hierarchical, build_pooled
from ipl_bayes.posterior_predictive import (
    franchise_spread_from_prior,
    prior_predictive_probabilities,
    prior_predictive_summary,
    sample_prior_predictive,
)
from ipl_bayes.preprocessing import standardize

ROOT = Path(__file__).resolve().parents[1]
N_PRIOR_DRAWS = 200  # demonstration size; the stored analysis used 500


def main():
    print("== 03 — Prior predictive checks ==")
    df = load_chase_states(ROOT / "data" / "ipl_chase_states.csv")
    train, test = split_train_test(df)
    X_train, _, _, _ = standardize(train, test, FEATURES)
    chase_idx, _bowl_idx, franchises = franchise_index(df)
    # Franchise indices run over the FULL frame, so select the train
    # rows with a boolean mask — the CSV is NOT ordered train-first
    # (split changes at rows 5413 and 12063), so positional slicing
    # would scramble the team assignment.
    is_train = (df["split"] == "train").to_numpy()
    n_train = len(train)
    chase_tr = chase_idx[is_train]

    # Use a 2,000-row subsample of the training rows for the demo: the
    # shape of the implied-p distribution is the same, and it is fast.
    rng = np.random.default_rng(42)
    sub = np.sort(rng.choice(n_train, size=2000, replace=False))
    X_sub, chase_sub = X_train[sub], chase_tr[sub]
    y_sub = train["label"].to_numpy()[sub]
    print(
        f"Prior draws: {N_PRIOR_DRAWS}; evaluated on a 2,000-row "
        f"subsample of the {n_train} training rows."
    )

    for name, model in (
        ("M0 pooled", build_pooled(X_sub, y_sub)),
        (
            "M1 chasing-team",
            build_hierarchical(
                X_sub,
                y_sub,
                chase_sub,
                chase_sub,
                len(franchises),
                crossed=False,
                franchises=franchises,
            ),
        ),
    ):
        prior = sample_prior_predictive(model, draws=N_PRIOR_DRAWS, seed=42)
        p = prior_predictive_probabilities(
            prior,
            X_sub,
            chase_idx=chase_sub if "M1" in name else None,
        )
        s = prior_predictive_summary(p, y_obs=y_sub)
        print(
            f"\n{name}: mean implied p {s['mean_p']:.3f}; "
            f"q05 {s['q05']:.3f}, median {s['q50']:.3f}, q95 {s['q95']:.3f}"
        )
        print(
            f"  frac p < 0.01: {s['frac_p_lt_0.01']:.3f}; "
            f"frac p > 0.99: {s['frac_p_gt_0.99']:.3f}"
        )
        print(
            f"  mean p per draw, 90% interval: "
            f"[{s['mean_p_per_draw_q05']:.3f}, "
            f"{s['mean_p_per_draw_q95']:.3f}] "
            f"(observed win proportion {s['observed_win_proportion']:.3f})"
        )
        if "M1" in name:
            spread = franchise_spread_from_prior(prior, "eff_chase")
            print(
                f"  franchise spread: median SD across franchises "
                f"{spread['sd_q50']:.2f} logits; implied p-spread at "
                f"eta=0: {spread['implied_p_spread_at_eta0_q50']:.2f}"
            )

    # --- What a wider sigma prior would imply (M1, prior only) ---
    print("\nSigma-prior sweep (M1, prior draws only, no fitting):")
    for sigma_sd in (0.5, 1.0, 2.0):
        model = build_hierarchical(
            X_sub,
            y_sub,
            chase_sub,
            chase_sub,
            len(franchises),
            crossed=False,
            sigma_sd=sigma_sd,
            franchises=franchises,
        )
        prior = sample_prior_predictive(model, draws=N_PRIOR_DRAWS, seed=42)
        spread = franchise_spread_from_prior(prior, "eff_chase")
        print(
            f"  sigma ~ HalfNormal({sigma_sd}): median franchise SD "
            f"{spread['sd_q50']:.2f} logits, implied p-spread at eta=0 "
            f"{spread['implied_p_spread_at_eta0_q50']:.2f}"
        )

    # --- Stored full analysis for comparison ---
    stored_path = (
        ROOT / "results" / "prior_predictive" / "prior_predictive_summary.json"
    )
    if stored_path.exists():
        stored = json.loads(stored_path.read_text())
        print("\nStored full analysis (500 draws, all 15,731 train rows):")
        for m in ("M0", "M1", "M2"):
            s = stored[m]
            print(
                f"  {m}: frac p<0.01 {s['frac_p_lt_0.01']:.3f}, "
                f"frac p>0.99 {s['frac_p_gt_0.99']:.3f}; per-draw mean "
                f"p 90% interval [{s['mean_p_per_draw_q05']:.3f}, "
                f"{s['mean_p_per_draw_q95']:.3f}]"
            )
        print(
            "  M0 per-draw win-proportion 90% interval 0.12–0.87: the "
            "priors are wide, not weakly informative."
        )
    else:
        print(f"\nStored summary not found at {stored_path}.")

    print()
    print(
        "Interpretation: the priors do not rule the data out (the "
        "observed train win proportion 0.5407 is inside the implied "
        "range), but they barely constrain the predictions — more "
        "than a third of implied probabilities are more extreme than "
        "0.05 or 0.95. That is a fact about the model "
        "as specified, and the reason docs/methodology.md describes "
        "these priors as wide. Next: examples/04_posterior_predictive_"
        "checks.py asks whether the *fitted* model can reproduce the "
        "data it was trained on."
    )


if __name__ == "__main__":
    main()
