"""06 — Uncertainty analysis: how sure is each prediction?

Run with the project venv (from the repository root)::

    pymc-venv/bin/python examples/06_uncertainty_analysis.py

The statistical question
-------------------------
A win probability of 0.6 can mean two very different things: the model
is confident the true probability is near 0.6, or it is torn between
0.2 and 0.9 and 0.6 is just the average. The headline metrics (AUC,
log-loss, Brier) are all computed from posterior-mean probabilities and
say nothing about this. This example asks, for individual game states:
how wide is the posterior of ``p``, where does that width come from,
and what happens for the two franchises that never appear in training?

The mathematical model
-----------------------
For a row with features ``x``, each posterior draw ``s`` gives a win
probability ``p^(s) = sigmoid(alpha^(s) + beta^(s) . x + team effects)``.
The distribution of ``p^(s)`` over draws is the *parameter uncertainty*
about ``p``. Two things must not be confused with it:

* **Outcome uncertainty**: even if ``p`` were known exactly, the match
  outcome is a Bernoulli draw with probability ``p``. Drawing
  ``y_rep ~ Bernoulli(p)`` per posterior draw (see
  :func:`ipl_bayes.posterior_predictive.sample_outcome_draws`) shows
  this second layer — it is almost always much wider than the spread
  of ``p`` itself, and it is the game being uncertain, not the model.
* **Unseen-franchise uncertainty**: for Gujarat Titans and Lucknow
  Super Giants there is no training data, so their team effect is
  prior-driven. Three prediction modes are reported side by side —
  ``"population"`` (effect set to 0: the average-team prediction),
  ``"new"`` (a fresh effect drawn per row from ``Normal(0, sigma)``:
  the predictive distribution for a brand-new franchise), and
  ``"conditional"`` (the trace's own effect draws for that franchise,
  which equal prior draws because no likelihood information exists).

Why PyMC
--------
Only a posterior gives credible intervals for ``p``. A point-estimate
model (e.g. the Spark logistic-regression baseline) can rank chases but
cannot say how uncertain any single probability is, and cannot
propagate the uncertainty in ``sigma_chase`` into predictions for a new
franchise. ``prediction_summary`` reports mean, median and central
50/90/95% credible intervals per row.

Implementation
--------------
Load the saved M1 trace (``results/fit_M1.nc``) and compute
:func:`ipl_bayes.inference.predict_probability_draws` on a 1,000-row
subsample of the test seasons, summarised with
:func:`prediction_summary`. For the unseen-franchise rows (chasing team
Gujarat Titans or Lucknow Super Giants), call
:func:`ipl_bayes.posterior_predictive.unseen_franchise_modes` and
compare the mean 95% credible-interval width across the three modes.
One illustrative row is then shown with both its ``p`` distribution and
its replicated-outcome distribution. If the trace is absent, the example
fits a tiny synthetic model instead so it still runs. Stored numbers
from ``results/posterior_predictive/posterior_predictive_summary.json``
are printed for comparison.

Sampling
--------
No new sampling: the analysis reuses the existing trace. The only random
numbers are the Bernoulli outcome draws (seed 42) and, for mode
``"new"``, the fresh team-effect draws (seed 42).

Diagnostics
-----------
The intervals are only as good as the trace: real M1 has R-hat max
1.006, minimum bulk ESS 705 and 0 divergences. Note the lowest ESS
values sit on the team effects and ``alpha`` — the quantities these
intervals depend on most — so the intervals themselves carry Monte
Carlo error of a few percent of the posterior SD. That is fine for the
comparisons made here (interval widths differ by factors, not percent).

Interpretation
--------------
The stored analysis (full test set, 6,650 rows) finds the mean 95%
credible-interval width on test probabilities is 0.036 for M0, 0.131
for M1 and 0.210 for M2: the hierarchical models' per-row predictions
are far less certain than M0's even where their means are similar —
M0's narrow intervals come from ignoring team uncertainty entirely,
not from knowing more. For the unseen franchises under M1, the
population mode gives a mean 95% interval width of 0.13, while the
"new" and "conditional" modes give 0.45: reporting only the population
mode would understate the uncertainty for those teams by more than a
factor of three. For M2 the same pattern is wider still (population
0.17 vs new 0.58). And for a single balanced game state the outcome
itself is far more uncertain than ``p``: a 95% interval for ``p`` of,
say, [0.45, 0.65] still means the replicated outcome is a coin flip
with extra steps. Quote the interval, not just the mean — and never
quote a probability for an unseen franchise without saying which mode
produced it.
"""

import json
from pathlib import Path

import numpy as np

from ipl_bayes.config import FEATURES
from ipl_bayes.data import franchise_index, load_chase_states, split_train_test
from ipl_bayes.inference import (
    load_trace,
    predict_probability_draws,
    prediction_summary,
    sample_model,
)
from ipl_bayes.models import build_hierarchical
from ipl_bayes.posterior_predictive import (
    sample_outcome_draws,
    unseen_franchise_modes,
)
from ipl_bayes.preprocessing import standardize

ROOT = Path(__file__).resolve().parents[1]
UNSEEN = ("Gujarat Titans", "Lucknow Super Giants")


def _width(summary):
    return float((summary["ci95_hi"] - summary["ci95_lo"]).mean())


def main():
    print("== 06 — Uncertainty analysis ==")
    df = load_chase_states(ROOT / "data" / "ipl_chase_states.csv")
    train, test = split_train_test(df)
    _, X_test, _, _ = standardize(train, test, FEATURES)
    chase_idx, bowl_idx, _franchises = franchise_index(df)
    # Franchise indices run over the FULL frame, so select the test
    # rows with a boolean mask — the CSV is NOT ordered train-first
    # (split changes at rows 5413 and 12063), so positional slicing
    # would scramble the team assignment. This is the same pattern as
    # tests/test_port_check.py.
    is_test = (df["split"] == "test").to_numpy()
    chase_te = chase_idx[is_test]
    bowl_te = bowl_idx[is_test]

    rng = np.random.default_rng(42)
    sub = np.sort(rng.choice(len(test), size=1000, replace=False))
    X_sub = X_test[sub]
    chase_sub = chase_te[sub]
    bowl_sub = bowl_te[sub]

    trace_path = ROOT / "results" / "fit_M1.nc"
    if trace_path.exists():
        print(f"Loading saved M1 trace ({trace_path}) ...")
        trace = load_trace(trace_path)
        model_label = "M1 (real trace)"
    else:
        print(
            f"M1 trace not found at {trace_path} — fitting a tiny "
            "synthetic hierarchical model instead."
        )
        rng2 = np.random.default_rng(7)
        Xs = rng2.normal(0, 1, size=(300, 2))
        cs = rng2.integers(0, 3, size=300)
        eff = np.array([0.8, -0.5, 0.0])
        ps = 1.0 / (1.0 + np.exp(-(-0.4 + Xs @ np.array([-1.2, 0.7]) + eff[cs])))
        ys = (rng2.random(300) < ps).astype(int)
        trace = sample_model(
            build_hierarchical(
                Xs, ys, cs, cs, 3, crossed=False, franchises=["A", "B", "C"]
            ),
            draws=100,
            tune=100,
            chains=2,
            seed=42,
        )
        X_sub, chase_sub, bowl_sub = Xs, cs, cs
        model_label = "synthetic toy M1"

    # --- Parameter uncertainty on the test subsample ---
    p_draws = predict_probability_draws(
        trace, X_sub, chase_sub, bowl_sub, team_mode="posterior"
    )
    summary = prediction_summary(p_draws)
    print(
        f"\n{model_label}: {len(X_sub)} rows, {p_draws.shape[0]} posterior draws each."
    )
    print(f"Mean 95% credible-interval width of p: {_width(summary):.3f}")
    print(f"Mean posterior SD of p: {float(p_draws.std(axis=0).mean()):.3f}")
    print("First 5 rows (mean p and 95% CI):")
    for i in range(5):
        r = summary.iloc[i]
        print(
            f"  row {i}: p = {r['mean']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]"
        )

    # --- One row: parameter uncertainty vs outcome uncertainty ---
    i = int(np.argmin(np.abs(summary["mean"].to_numpy() - 0.5)))
    p_row = p_draws[:, i]
    y_rep = sample_outcome_draws(p_draws[:, [i]], seed=42).ravel()
    print(f"\nRow closest to p = 0.5 (row {i}):")
    print(
        f"  p posterior: mean {p_row.mean():.3f}, 95% CI "
        f"[{np.quantile(p_row, 0.025):.3f}, "
        f"{np.quantile(p_row, 0.975):.3f}]"
    )
    print(
        f"  replicated outcome: win in {y_rep.mean():.1%} of draws — "
        "the outcome is far more uncertain than p itself. That is "
        "the game, not the model failing."
    )

    # --- Unseen franchises (real data only) ---
    if "real trace" in model_label:
        unseen_mask = np.isin(test["chase_fran"].to_numpy()[sub], list(UNSEEN))
        n_unseen = int(unseen_mask.sum())
        print(
            f"\nUnseen-franchise rows in the subsample: {n_unseen} "
            f"(chasing team in {list(UNSEEN)})."
        )
        if n_unseen:
            modes = unseen_franchise_modes(
                trace,
                X_sub[unseen_mask],
                chase_sub[unseen_mask],
                bowl_sub[unseen_mask],
                seed=42,
            )
            for mode, p in modes.items():
                s = prediction_summary(p)
                print(
                    f"  mode {mode!r:>13}: mean p "
                    f"{float(s['mean'].mean()):.3f}, mean 95% CI width "
                    f"{_width(s):.3f}"
                )
            print(
                "  The population mode understates the uncertainty for "
                "these teams: their effects are prior-driven, so the "
                "honest interval is the 'new'/'conditional' width."
            )
        else:
            print(
                "  (No unseen-franchise rows fell in this subsample; "
                "the stored full-test numbers are printed below.)"
            )

    stored_path = (
        ROOT / "results" / "posterior_predictive" / "posterior_predictive_summary.json"
    )
    if stored_path.exists():
        stored = json.loads(stored_path.read_text())
        print("\nStored full-test-set numbers (6,650 rows):")
        for m in ("M0", "M1", "M2"):
            print(
                f"  {m}: mean 95% CI width on test p "
                f"{stored[m]['test_mean_ci95_width']:.3f}"
            )
        u = stored["M1"]["unseen_franchises"]
        print(
            "  M1 unseen-franchise rows (n=1,396): mean 95% CI width "
            f"population {u['population']['mean_ci95_width']:.2f} vs "
            f"new {u['new']['mean_ci95_width']:.2f} vs conditional "
            f"{u['conditional']['mean_ci95_width']:.2f}"
        )
        u2 = stored["M2"]["unseen_franchises"]
        print(
            "  M2 unseen-franchise rows (n=1,396): mean 95% CI width "
            f"population {u2['population']['mean_ci95_width']:.2f} vs "
            f"new {u2['new']['mean_ci95_width']:.2f} vs conditional "
            f"{u2['conditional']['mean_ci95_width']:.2f}"
        )
    else:
        print(f"\nStored summary not found at {stored_path}.")

    print()
    print(
        "Interpretation: M0 looks the most certain and is the least "
        "honest about it — its narrow intervals ignore team "
        "uncertainty. The hierarchical models widen the intervals "
        "where the data are thin, and for unseen franchises the "
        "honest interval is three times wider than the population "
        "mode suggests. Always quote the interval and the mode."
    )


if __name__ == "__main__":
    main()
