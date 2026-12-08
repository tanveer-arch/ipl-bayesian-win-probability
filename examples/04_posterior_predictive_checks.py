"""04 — Posterior predictive checks: can the fitted model reproduce the data?

Run with the project venv (from the repository root)::

    pymc-venv/bin/python examples/04_posterior_predictive_checks.py

The statistical question
-------------------------
A model can fit its coefficients well and still misdescribe the game:
it might get the overall win rate right but fail for teams with few
wickets left, or for chases needing very few (or very many) runs. A
posterior predictive check (PPC) asks the fitted model to *replicate*
the training data — draw new outcomes from the posterior predictive
distribution — and compares the replicated data with the observed data,
overall and within bins of game situation.

The mathematical model
-----------------------
For each posterior draw ``s`` and each row ``i``, the model gives a win
probability ``p_i^(s)``. A replicated outcome is a Bernoulli draw::

    y_rep,i^(s) ~ Bernoulli(p_i^(s))

The check compares the observed win proportion with the distribution of
replicated win proportions, overall and within bins (wickets in hand:
1–3, 4–5, 6–7, 8, 9, 10; runs needed: 0–20, 20–50, 50–100, 100–150,
150+). The posterior predictive p-value for a bin is
``P(rep proportion >= observed proportion)``; values near 0 or 1 mean
the model systematically under- or over-predicts wins in that bin.

Why PyMC
--------
The check needs draws of ``p`` from the posterior, which is exactly
what a fitted PyMC trace contains. The package function
:func:`ipl_bayes.posterior_predictive.posterior_predictive_checks`
turns those draws into replicated outcomes and bin-wise comparisons, so
the check is one call once a trace exists.

Implementation
--------------
This example loads the saved M0 trace (``results/fit_M0.nc``) and runs
the check on a 3,000-row subsample of the training rows, thinning the
4,000 posterior draws to 500 so the replicated-outcome array stays
small. It prints the overall check and the two binned checks, then
prints the stored full-train results from
``results/posterior_predictive/posterior_predictive_summary.json`` for
comparison. If the trace is absent, it fits a tiny synthetic model
instead (100 tune + 100 draws) and runs the same check on synthetic
data, so the example still runs.

Sampling
--------
No new sampling: the check reuses the existing trace. The only random
numbers are the Bernoulli draws for ``y_rep`` (seed 42) and the
deterministic even thinning of posterior draws.

Diagnostics
-----------
A PPC is itself a diagnostic, not something that needs MCMC diagnostics
— but it is only meaningful if the trace it uses is trustworthy (real
M0: R-hat max 1.003, minimum bulk ESS 1807, 0 divergences). A bin whose
observed proportion falls outside the replicated 5–95% interval is a
misfit, not sampling noise.

Interpretation
--------------
On the full training set the stored analysis finds the overall check
passes for all three models (observed win proportion 0.5407 against
replicated 0.5405–0.5406), so the models reproduce the average outcome.
The bins tell a more interesting story: with 8 wickets in hand the
models *over*-predict wins (observed 0.605 vs replicated 0.628–0.633),
with 0–20 runs needed they *under*-predict (observed 0.823 vs
replicated 0.784–0.786), and with 150+ runs needed they also
under-predict (observed 0.300 vs replicated 0.255–0.256). The additive
logit model gets the average right but misallocates wins across game
situations — the extremes of the game are harder than the model thinks
in one direction and easier in the other. That is a limitation of the
linear logit form, and a reason to consider interactions or a
non-linear term in future work (see README, "Future work").

Note on the demonstration subsample: this example runs the check on a
random 3,000-row subsample, not the full 15,731 training rows, so its
numbers are noisier and its row mix differs from the full set — on one
seed the subsample's overall replicated proportion came out at 0.528
against an observed 0.542 (p=0.032), where the full-train check gives
0.541 vs 0.541 (p=0.478). The binned *pattern* (under-prediction at
0–20 and 150+ runs needed) is the same in both, but the subsample
numbers are illustrative, not authoritative: quote the stored
full-training-set values, not the demo output.
"""

import json
from pathlib import Path

import numpy as np

from ipl_bayes.config import FEATURES
from ipl_bayes.data import load_chase_states, split_train_test
from ipl_bayes.inference import load_trace, sample_model
from ipl_bayes.models import build_pooled
from ipl_bayes.posterior_predictive import posterior_predictive_checks
from ipl_bayes.preprocessing import standardize

ROOT = Path(__file__).resolve().parents[1]
N_KEEP = 500  # posterior draws kept after deterministic thinning


def _print_bins(title, bins):
    print(f"  {title}")
    for label, b in bins.items():
        print(
            f"    {label:>7}: n={b['n']:>5} observed {b['observed']:.3f} "
            f"vs rep {b['rep_mean']:.3f} "
            f"[{b['rep_q05']:.3f}, {b['rep_q95']:.3f}] "
            f"p={b['p_value']:.3f}"
        )


def _run_check(trace, X, y, wickets, runs_needed, label):
    print(f"\n--- {label} ---")
    out = posterior_predictive_checks(
        trace,
        X,
        y,
        wickets=wickets,
        runs_needed=runs_needed,
        n_keep=N_KEEP,
        seed=42,
    )
    o = out["overall"]
    print(
        f"Overall: observed {o['observed']:.4f} vs replicated "
        f"{o['rep_mean']:.4f} [{o['rep_q05']:.4f}, {o['rep_q95']:.4f}] "
        f"p={o['p_value']:.3f}"
    )
    _print_bins("By wickets in hand:", out["by_wickets"])
    _print_bins("By runs needed:", out["by_runs_needed"])
    return out


def main():
    print("== 04 — Posterior predictive checks ==")
    df = load_chase_states(ROOT / "data" / "ipl_chase_states.csv")
    train, test = split_train_test(df)
    X_train, _, _, _ = standardize(train, test, FEATURES)

    rng = np.random.default_rng(42)
    sub = np.sort(rng.choice(len(train), size=3000, replace=False))
    X_sub = X_train[sub]
    y_sub = train["label"].to_numpy()[sub]
    wickets_sub = train["wickets_in_hand"].to_numpy()[sub]
    runs_sub = train["runs_needed"].to_numpy()[sub]

    trace_path = ROOT / "results" / "fit_M0.nc"
    if trace_path.exists():
        print(f"Loading saved M0 trace ({trace_path}) ...")
        trace = load_trace(trace_path)
        _run_check(
            trace,
            X_sub,
            y_sub,
            wickets_sub,
            runs_sub,
            f"M0 on a 3,000-row training subsample ({N_KEEP} thinned posterior draws)",
        )
    else:
        print(
            f"M0 trace not found at {trace_path} — fitting a tiny "
            "synthetic model instead so the check still runs."
        )
        rng2 = np.random.default_rng(7)
        Xs = rng2.normal(0, 1, size=(300, 2))
        ps = 1.0 / (1.0 + np.exp(-(-0.5 + Xs @ np.array([-1.2, 0.7]))))
        ys = (rng2.random(300) < ps).astype(int)
        trace = sample_model(
            build_pooled(Xs, ys), draws=100, tune=100, chains=2, seed=42
        )
        _run_check(
            trace,
            Xs,
            ys,
            wickets=rng2.integers(1, 11, size=300),
            runs_needed=rng2.integers(0, 180, size=300),
            label="Synthetic toy model (300 rows)",
        )

    stored_path = (
        ROOT / "results" / "posterior_predictive" / "posterior_predictive_summary.json"
    )
    if stored_path.exists():
        stored = json.loads(stored_path.read_text())
        print("\nStored full-training-set PPC (15,731 rows):")
        for m in ("M0", "M1", "M2"):
            o = stored[m]["overall_ppc"]
            print(
                f"  {m}: observed {o['observed']:.4f} vs rep "
                f"{o['rep_mean']:.4f} "
                f"[{o['rep_q05']:.4f}, {o['rep_q95']:.4f}] "
                f"p={o['p_value']:.3f}"
            )
        print("  Miscalibration by game situation (all models):")
        print("    8 wickets in hand: observed 0.605 vs rep 0.628–0.633")
        print("    runs needed 0–20:  observed 0.823 vs rep 0.784–0.786")
        print("    runs needed 150+:  observed 0.300 vs rep 0.255–0.256")
    else:
        print(f"\nStored summary not found at {stored_path}.")

    print()
    print(
        "Interpretation: on the FULL training set (stored values "
        "above) the overall check passes — the models reproduce the "
        "average win rate — but the binned checks show the additive "
        "logit form misallocates wins across game situations. The "
        "3,000-row demo subsample is noisier than the full check "
        "(its overall replicated proportion can sit a point or two "
        "from the observed rate, and its bins are wider); quote the "
        "stored full-training-set numbers, not the demo output. A "
        "PPC that only reports the overall proportion would have "
        "hidden the binned misfits. Next: "
        "examples/05_model_comparison.py compares M0/M1/M2 with LOO "
        "and the held-out test seasons."
    )


if __name__ == "__main__":
    main()
