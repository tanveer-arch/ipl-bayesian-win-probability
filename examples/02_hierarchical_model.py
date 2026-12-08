"""02 — The hierarchical model (M1): partial pooling of franchise effects.

Run with the project venv (from the repository root)::

    pymc-venv/bin/python examples/02_hierarchical_model.py

The statistical question
-------------------------
Does *which team* is chasing add anything beyond the match state? Some
franchises may simply be better chasers than others — but each franchise
plays only ~1,000 over-states, and two test-season franchises never
appear in training at all. Estimating a free intercept per team would
overfit the small-sample teams and say nothing about the unseen ones.

The mathematical model
-----------------------
M1 adds one intercept per chasing franchise, drawn from a shared
population distribution instead of estimated freely::

    logit(p_i) = alpha + beta . x_i + eff_chase[c_i]
    y_i ~ Bernoulli(p_i)
    sigma_chase ~ HalfNormal(1)
    eff_chase[f] ~ Normal(0, sigma_chase)   for each franchise f

``c_i`` is the chasing franchise of row ``i``. This is *partial pooling*:
a franchise with many rows gets an effect close to its own data; a
franchise with few rows is shrunk towards the population mean (effect 0).
The amount of shrinkage is learned from the data through ``sigma_chase``,
the between-franchise standard deviation. M2 (``crossed=True``) adds a
second set of intercepts for the bowling franchise, ``eff_bowl[b_i]``
with its own scale ``sigma_bowl``.

Why PyMC
--------
The hierarchy has two levels of unknowns (the population scale
``sigma_chase`` and the 15 team effects) with the effects' prior scale
itself unknown. PyMC handles that joint posterior directly with NUTS;
there is no need to tune a shrinkage penalty by hand or by
cross-validation, and the posterior of ``sigma_chase`` quantifies how
much teams genuinely differ.

Implementation
--------------
:func:`ipl_bayes.models.build_hierarchical` with ``crossed=False``
(M1) or ``crossed=True`` (M2). Franchise indices come from
:func:`ipl_bayes.data.franchise_index`, which indexes over the sorted
union of chasing and bowling franchises in train + test (15 for the real
data) — so test-only franchises occupy a slot even though they never
appear in training. The function also accepts an optional
``franchises=[...]`` keyword that labels the ``franchise`` coordinate
with names instead of integers.

Sampling
--------
Tiny demonstration fit on synthetic data: 6 franchises, 300 rows,
100 tune + 100 draws, 2 chains, seed 42. The real M1/M2 fits use
4 chains x 1000 tune + 1000 draws. If the saved real M1 trace
(``results/fit_M1.nc``) is present, this example also prints its
``sigma_chase`` posterior and the largest/smallest team effects; if it
is absent, that section is skipped with a message.

Diagnostics
-----------
Same checks as example 01, plus: hierarchical models mix more slowly
than the pooled model — the lowest ESS values in the real fits sit on
the team effects and ``alpha`` (real M1: minimum bulk ESS 705, R-hat
max 1.006, 0 divergences). That is expected: team effects are only
weakly identified by ~1,000 rows per franchise and trade off against
``alpha``.

Interpretation
--------------
On the synthetic data, compare each posterior-mean effect with the true
effect: well-observed franchises are recovered closely, while the
franchise given only a handful of rows is pulled towards 0 — shrinkage
in action. On the real data, ``sigma_chase`` has posterior mean ~0.88
(89% interval roughly [0.62, 1.23]), so teams do differ, but the largest
effects belong to short-lived franchises estimated from few matches
(Pune Warriors about -1.70, Gujarat Lions about +1.11) and should not be
over-interpreted. Gujarat Titans and Lucknow Super Giants have no
training rows, so their posterior is the prior: effect ~0 with the full
prior width — partial pooling working as designed.
"""

import json
from pathlib import Path

import arviz as az
import numpy as np

from ipl_bayes.diagnostics import summarize_diagnostics
from ipl_bayes.inference import load_trace, sample_model
from ipl_bayes.models import build_hierarchical

ROOT = Path(__file__).resolve().parents[1]

FRANCHISES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
# True team effects for the synthetic data. Zeta is deliberately given
# very few rows, so its effect should be visibly shrunk towards 0.
TRUE_EFF = np.array([0.9, -0.6, 0.3, 0.0, -1.2, 1.5])
TRUE_ALPHA = -0.4
TRUE_BETA = np.array([-1.2, 0.7])


def make_synthetic_data(seed=42):
    """300 rows; Zeta appears only 5 times, the others ~59 times each."""
    rng = np.random.default_rng(seed)
    counts = [59, 59, 59, 59, 59, 5]
    chase_idx = np.concatenate([np.full(c, f, dtype=int) for f, c in enumerate(counts)])
    rng.shuffle(chase_idx)
    n = len(chase_idx)
    X = rng.normal(0, 1, size=(n, 2))
    eta = TRUE_ALPHA + X @ TRUE_BETA + TRUE_EFF[chase_idx]
    p = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.random(n) < p).astype(int)
    bowl_idx = rng.integers(0, len(FRANCHISES), size=n)  # unused for M1
    return X, y, chase_idx, bowl_idx


def main():
    print("== 02 — Hierarchical model (M1), partial pooling ==")
    X, y, chase_idx, bowl_idx = make_synthetic_data()
    print(
        f"Synthetic data: n={len(y)}, 6 franchises, "
        f"rows per franchise: {[int((chase_idx == f).sum()) for f in range(6)]}"
    )

    model = build_hierarchical(
        X,
        y,
        chase_idx,
        bowl_idx,
        n_fran=6,
        crossed=False,
        franchises=FRANCHISES,
    )
    trace = sample_model(model, draws=100, tune=100, chains=2, seed=42)
    diag = summarize_diagnostics(trace)
    print("Diagnostics (toy fit):", diag)

    eff = trace.posterior["eff_chase"].to_numpy().reshape(-1, 6)
    sigma = trace.posterior["sigma_chase"].to_numpy().ravel()
    print(
        f"sigma_chase: posterior mean {sigma.mean():.3f} "
        f"(between-franchise SD; true SD of TRUE_EFF "
        f"is {TRUE_EFF.std():.3f})"
    )
    print(f"{'franchise':<10}{'n rows':>7}{'true eff':>10}{'post mean':>10}")
    for f, name in enumerate(FRANCHISES):
        print(
            f"{name:<10}{(chase_idx == f).sum():>7d}"
            f"{TRUE_EFF[f]:>10.2f}{eff[:, f].mean():>10.2f}"
        )
    print(
        "Note Zeta (5 rows): its posterior mean is pulled towards 0 "
        "relative to its true effect — shrinkage. A franchise with no "
        "rows at all would sit at 0 with the full prior width."
    )

    # --- Real M1 trace, if present ---
    trace_path = ROOT / "results" / "fit_M1.nc"
    if trace_path.exists():
        print()
        print(f"Real M1 trace found ({trace_path}).")
        real = load_trace(trace_path)
        summ = az.summary(real, var_names=["sigma_chase"], round_to=3)
        print(
            f"Real M1 sigma_chase (posterior mean): {float(summ['mean'].iloc[0]):.3f}"
        )
        # The saved trace labels franchise effects by integer index, so
        # map them to names with the franchise list in results.json.
        prov = json.loads((ROOT / "results" / "results.json").read_text())
        frans = prov["franchises"]
        eff_summ = az.summary(real, var_names=["eff_chase"], round_to=3)
        eff_mean = eff_summ["mean"]

        # az.summary labels rows "eff_chase[3]"; extract the index.
        def _idx(label):
            return int(str(label).split("[")[1].rstrip("]"))

        i_max, i_min = _idx(eff_mean.idxmax()), _idx(eff_mean.idxmin())
        print(
            "Real M1 largest chasing effects "
            f"(posterior mean): {frans[i_max]} "
            f"{eff_mean.iloc[i_max]:+.2f}; {frans[i_min]} "
            f"{eff_mean.iloc[i_min]:+.2f}"
        )
        print(
            "Full per-team means/intervals are in results/diagnostics/metrics_M1.json."
        )
    else:
        print()
        print(
            f"Real M1 trace not found at {trace_path} — skipping the "
            "real-data section. Run scripts/fit_models.py to generate "
            "it (about 30 minutes for all three models)."
        )

    print()
    print(
        "Interpretation: partial pooling lets the model borrow strength "
        "across franchises — strong evidence where the data are rich, "
        "shrinkage where they are thin, and a principled answer (the "
        "population mean, with prior-width uncertainty) for teams never "
        "seen in training. Next: examples/03_prior_predictive_checks.py "
        "asks what these priors imply before any data are seen."
    )


if __name__ == "__main__":
    main()
