"""First (reduced) fit of M3, the temporal random-walk model.

Reduced sampling: tune=500, draws=500, chains=4, target_accept=0.9,
seed 42, log_likelihood=True. Diagnostics are checked BEFORE any
full fit is considered.

Test seasons 2022-2026 are walk extrapolations (season indices
14-18); their intervals honestly widen with distance from 2021.

Crash-safety: the trace is saved immediately after the diagnostics
decision, BEFORE test metrics / LOO are computed, so a failure in a
later step cannot lose the fit. LOO is wrapped in try/except and
recorded as an error instead of crashing the script.
(ArviZ 1.3.0: az.loo returns ELPDDataLOO with attributes elpd / p /
se — verified in the installed arviz_stats/utils.py; there is no
elpd_loo / p_loo attribute.)

Outputs:
  results/fit_M3.nc            — saved ONLY if the fit is reliable
                                 (rhat_max <= 1.01 and divergences == 0;
                                 otherwise the trace is not saved and the
                                 failure is documented in the JSON)
  results/m3_fit_summary.json  — diagnostics, sigma_walk summary,
                                 test-season metrics, LOO elpd (compared
                                 against the results.json values for
                                 M0/M1/M2, which are -6500/-6200/-6100
                                 with SE ~65), per-season effect SDs

Run: python scripts/run_m3.py
"""

import gc
import json
import os
import sys

import arviz as az
import numpy as np
import pymc as pm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fit_models import load

from ipl_bayes.models.dynamic import (
    build_temporal,
    season_index,
    summarize_walk,
    temporal_predict_probability_draws,
)
from ipl_bayes.posterior_predictive import evaluate_probabilities

OUT = os.path.join(ROOT, "results")
SAMPLING = {"draws": 500, "tune": 500, "chains": 4, "target_accept": 0.9}
SEED = 42


def main():
    train, test, Xtr, Xte, ctr, cte, _btr, _bte, n_fran, frans = load()
    ytr = train["label"].to_numpy()
    yte = test["label"].to_numpy()
    train_seasons = sorted(train["season_year"].unique().tolist())
    n_seasons = len(train_seasons)
    print(
        f"train seasons {train_seasons[0]}-{train_seasons[-1]} "
        f"({n_seasons}), franchises {n_fran}",
        flush=True,
    )
    s_tr = season_index(train["season_year"].to_numpy(), train_seasons)
    s_te = season_index(test["season_year"].to_numpy(), train_seasons)
    print(f"test season indices: {sorted(set(s_te.tolist()))}", flush=True)

    model = build_temporal(Xtr, ytr, ctr, s_tr, n_fran, n_seasons, franchises=frans)
    with model:
        trace = pm.sample(
            random_seed=SEED,
            progressbar=False,
            idata_kwargs={"log_likelihood": True},
            **SAMPLING,
        )
    summ = az.summary(trace, round_to=4)
    rhat_max = float(summ["r_hat"].max())
    ess_bulk_min = float(summ["ess_bulk"].min())
    ess_tail_min = float(summ["ess_tail"].min())
    n_div = int(trace.sample_stats["diverging"].to_numpy().sum())
    walk = summarize_walk(trace)
    rec = {
        "model": "M3",
        "sampling": {**SAMPLING, "seed": SEED},
        "diagnostics": {
            "rhat_max": rhat_max,
            "ess_bulk_min": ess_bulk_min,
            "ess_tail_min": ess_tail_min,
            "diverging": n_div,
            "rhat_max_variable": str(summ["r_hat"].idxmax()),
            "ess_bulk_min_variable": str(summ["ess_bulk"].idxmin()),
        },
        "walk": walk,
    }
    reliable = rhat_max <= 1.01 and n_div == 0
    rec["reliable"] = bool(reliable)
    if reliable:
        trace.to_netcdf(os.path.join(OUT, "fit_M3.nc"))
        rec["trace_saved"] = "results/fit_M3.nc"
        print("M3 reliable: trace saved", flush=True)
    else:
        rec["trace_saved"] = None
        print(
            "M3 NOT reliable by the pre-set bar "
            f"(rhat_max={rhat_max:.3f}, div={n_div}): "
            "trace NOT saved",
            flush=True,
        )
    with open(os.path.join(OUT, "m3_fit_summary.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print("M3 diagnostics written (trace decision done)", flush=True)

    p_te = temporal_predict_probability_draws(trace, Xte, cte, s_te, seed=SEED)
    test_metrics = evaluate_probabilities(yte, p_te.mean(axis=0))
    by_season = {}
    for s in sorted(test["season_year"].unique().tolist()):
        m = (test["season_year"] == s).to_numpy()
        by_season[str(s)] = evaluate_probabilities(yte[m], p_te.mean(axis=0)[m])
    rec["test_metrics"] = test_metrics
    rec["test_metrics_by_season"] = by_season
    rec["test_mean_ci95_width"] = float(
        (np.quantile(p_te, 0.975, axis=0) - np.quantile(p_te, 0.025, axis=0)).mean()
    )
    try:
        loo = az.loo(trace)
        rec["loo"] = {
            "elpd_loo": float(loo.elpd),
            "p_loo": float(loo.p),
            "se": float(loo.se),
        }
    except Exception as exc:  # noqa: BLE001 - record, don't lose the fit
        rec["loo"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"M3 LOO failed (recorded, not fatal): {exc}", flush=True)
    with open(os.path.join(OUT, "m3_fit_summary.json"), "w") as f:
        json.dump(rec, f, indent=2)
    loo_str = (
        f"{rec['loo']['elpd_loo']:.0f}"
        if "elpd_loo" in rec["loo"]
        else f"ERROR {rec['loo'].get('error')}"
    )
    print(
        f"M3: rhat_max={rhat_max:.3f} ess_bulk_min={ess_bulk_min:.0f} "
        f"div={n_div} test={test_metrics} "
        f"loo_elpd={loo_str} "
        f"sigma_walk mean={walk['sigma_walk']['mean']:.3f}",
        flush=True,
    )
    del trace
    gc.collect()


if __name__ == "__main__":
    main()
