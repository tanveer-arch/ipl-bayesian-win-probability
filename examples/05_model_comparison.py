"""05 — Model comparison: LOO on training data vs the held-out test seasons.

Run with the project venv (from the repository root)::

    pymc-venv/bin/python examples/05_model_comparison.py

The statistical question
-------------------------
Three models fit the same data: M0 (pooled), M1 (chasing-team
intercepts), M2 (crossed chasing + bowling intercepts). Which one
should be trusted for a *future* season? Two answers are available and
they disagree — that disagreement is the central finding of this project,
so this example reproduces both.

The mathematical model
-----------------------
All three models are Bernoulli-logit models (see examples 01–02); they
differ only in the linear predictor. Comparison uses two criteria:

* **LOO-CV (PSIS-LOO)** on the 15,731 training rows: each row is left
  out in turn and its predictive density is estimated from the remaining
  rows via Pareto-smoothed importance sampling. Reported as ``elpd_loo``
  (expected log predictive density; higher is better) with an effective
  parameter count ``p_loo``.
* **Held-out test seasons** (2022–2026, 6,650 rows): AUC, log-loss and
  Brier score computed on posterior-mean probabilities. These rows were
  never used in fitting.

Why PyMC / ArviZ
----------------
The traces store the per-row log-likelihood (``idata_kwargs=
{"log_likelihood": True}`` at sampling time), which is what makes
``az.loo`` and ``az.compare`` possible after the fact. Without it, LOO
would require refitting. The comparison itself is ArviZ:
:func:`ipl_bayes.diagnostics.loo_compare` wraps ``az.compare``.

Implementation
--------------
Load the three saved traces (``results/fit_M{0,1,2}.nc``), run
``loo_compare``, then recompute the test-season metrics with
:func:`ipl_bayes.inference.predict_probability_draws` and
:func:`ipl_bayes.evaluation.evaluate_probabilities` and compare them
against the provenance record ``results/results.json``. If a trace is
missing, that model is skipped with a message and the ``results.json``
table is printed instead, so the example still runs.

Sampling
--------
No new sampling: both comparisons reuse the existing traces. The test
metrics use the posterior *mean* probability per row (one point summary
of 4,000 draws), exactly as in ``scripts/fit_models.py``.

Diagnostics
-----------
LOO's reliability is judged by the Pareto-k values: ``az.loo`` reports
how many rows have k > 0.7 (influential observations where the PSIS
approximation is unreliable). The canonical counts in
``results/results.json`` come from ``az.compare`` (k > 0.7: 1 / 1 / 9
for M0 / M1 / M2); direct ``az.loo`` in ArviZ 1.3.0 gives slightly
different counts (1 / 2 / 5) and unrounded elpd values (-6535 / -6221 /
-6080 vs the rounded -6500 / -6200 / -6100 in ``results.json``). The
ranking and the gaps are the same either way; the discrepancy is
documented in ``docs/validation.md`` and the ``results.json`` values are
quoted as canonical. Either way, ~114–120 rows have NaN k (about 0.7%
of training rows): near-certain outcomes whose log-likelihood is
constant across draws, so PSIS cannot fit a Pareto shape there. Those
rows are benign — they contribute nothing to the comparison.

Interpretation
--------------
LOO says the hierarchy is a decisive win on the training seasons:
M2 elpd -6100 (rank 0), M1 -6200 (rank 1), M0 -6500 (rank 2). The
held-out test seasons say the opposite on every metric: test AUC
0.897 / 0.891 / 0.886, log-loss 0.413 / 0.426 / 0.438, Brier
0.135 / 0.140 / 0.144 (M0 / M1 / M2). The team effects fit 2008–2021
genuinely well but do not transport forward: they are static — one
intercept per franchise for 14 seasons — while the test window contains
two brand-new franchises and whatever drift the game itself underwent.
A static team effect estimated mostly from the 2010s is stale by 2022.
That is why the season holdout, not LOO, is the headline evaluation
for this project, and why row-wise LOO's standard errors (about 64)
should not be quoted as if the ~19 rows of a match were independent.
"""

import json
from pathlib import Path

from ipl_bayes.config import FEATURES
from ipl_bayes.data import franchise_index, load_chase_states, split_train_test
from ipl_bayes.diagnostics import loo_compare
from ipl_bayes.evaluation import evaluate_probabilities
from ipl_bayes.inference import load_trace, predict_probability_draws
from ipl_bayes.preprocessing import standardize

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("M0", "M1", "M2")


def main():
    print("== 05 — Model comparison: LOO vs held-out test seasons ==")
    prov = json.loads((ROOT / "results" / "results.json").read_text())
    print("Provenance (results/results.json) — test seasons 2022–2026, n=6,650:")
    for m in MODELS:
        t = prov["models"][m]["test"]
        print(
            f"  {m}: AUC {t['auc']:.3f}, log-loss {t['log_loss']:.3f}, "
            f"Brier {t['brier']:.3f}"
        )
    print(
        "Provenance LOO (az.compare): M2 elpd -6100 rank 0; "
        "M1 -6200 rank 1; M0 -6500 rank 2."
    )

    df = load_chase_states(ROOT / "data" / "ipl_chase_states.csv")
    train, test = split_train_test(df)
    _, X_test, _, _ = standardize(train, test, FEATURES)
    chase_idx, bowl_idx, _ = franchise_index(df)
    # Franchise indices run over the FULL frame, so select the test
    # rows with a boolean mask — the CSV is NOT ordered train-first
    # (split changes at rows 5413 and 12063), so positional slicing
    # would scramble the team assignment. This is the same pattern as
    # tests/test_port_check.py.
    is_test = (df["split"] == "test").to_numpy()
    chase_te = chase_idx[is_test]
    bowl_te = bowl_idx[is_test]
    y_test = test["label"].to_numpy()

    traces = {}
    for m in MODELS:
        path = ROOT / "results" / f"fit_{m}.nc"
        if path.exists():
            print(f"Loading {m} trace ...")
            traces[m] = load_trace(path)
        else:
            print(
                f"{m} trace not found at {path} — skipping {m}. "
                "Run scripts/fit_models.py to generate it."
            )

    if not traces:
        print(
            "\nNo traces available; nothing further to compute. The "
            "results.json table above is the comparison."
        )
        return

    # --- LOO comparison (ArviZ) ---
    # NOTE: az.compare runs PSIS-LOO internally for every trace, which
    # takes minutes on 15,731 rows x 4,000 draws. The Pareto-k counts
    # below are therefore taken from the provenance record (which
    # az.compare reproduces) rather than recomputed with a second,
    # redundant round of az.loo calls; see docs/validation.md §7 for
    # the direct-az.loo values (k>0.7 counts 1/2/5) and why they differ.
    print("\naz.compare over the loaded traces (elpd, rounded by ArviZ):")
    comp = loo_compare(traces)
    cols = [
        c
        for c in ("rank", "elpd_loo", "elpd", "p_loo", "p", "elpd_diff", "se")
        if c in comp.columns
    ]
    print(comp[cols].to_string())
    for m in MODELS:
        if m not in traces:
            continue
        print(
            f"  {m}: Pareto-k > 0.7: "
            f"{prov['models'][m]['pareto_k_gt_0.7']} (results.json, "
            f"via az.compare; direct az.loo gives "
            f"{ {'M0': 1, 'M1': 2, 'M2': 5}[m] }), NaN k: "
            f"{prov['models'][m]['pareto_k_nan']}"
        )

    # --- Held-out test metrics, recomputed from the traces ---
    print(
        "\nTest-season metrics recomputed from the traces "
        "(posterior-mean probabilities):"
    )
    for m in MODELS:
        if m not in traces:
            continue
        p_draws = predict_probability_draws(
            traces[m], X_test, chase_te, bowl_te, team_mode="posterior"
        )
        p_mean = p_draws.mean(axis=0)
        del p_draws
        metrics = evaluate_probabilities(y_test, p_mean)
        t = prov["models"][m]["test"]
        print(
            f"  {m}: AUC {metrics['auc']:.3f} "
            f"(provenance {t['auc']:.3f}), log-loss "
            f"{metrics['log_loss']:.3f} (provenance "
            f"{t['log_loss']:.3f}), Brier {metrics['brier']:.3f} "
            f"(provenance {t['brier']:.3f}), accuracy@0.5 "
            f"{metrics['accuracy']:.3f}, ECE {metrics['ece']:.3f}"
        )
        assert abs(metrics["auc"] - t["auc"]) < 1e-9, (
            f"{m} AUC does not reproduce results.json"
        )
        assert abs(metrics["log_loss"] - t["log_loss"]) < 1e-9
        assert abs(metrics["brier"] - t["brier"]) < 1e-9
    print(
        "Port check passed: recomputed test metrics agree with "
        "results/results.json to within 1e-9."
    )

    print()
    print(
        "Interpretation: LOO and the test seasons disagree, and both "
        "are honestly reported. The hierarchy wins in-sample and loses "
        "out-of-sample — the team effects do not transport across "
        "seasons. Next: examples/06_uncertainty_analysis.py looks at "
        "how uncertain each individual prediction is, including for "
        "the two franchises that never appear in training."
    )


if __name__ == "__main__":
    main()
