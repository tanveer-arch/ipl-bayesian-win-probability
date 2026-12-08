"""Posterior predictive checks for M0/M1/M2 on the EXISTING traces.

Reads traces from results/ (the repo's own trace directory; override
with the IPL_TRACES_DIR environment variable) — no refits.
Only the ``posterior`` group is kept in memory (the log-likelihood
group is ~500MB per trace and is not needed for PPC); the trace object
is dropped after extraction.

For each model:
  * train PPC: replicated vs observed win proportions overall and by
    wickets-in-hand / runs-required bins (1000 thinned posterior draws)
  * calibration tables (train + test) and ECE
  * test-season metrics on posterior-mean p — a PORT CHECK against
    results/results.json (must agree; same computation, same traces)
  * unseen-franchise modes (Gujarat Titans / Lucknow Super Giants
    test rows): population / new / conditional, with per-mode test
    metrics on those rows only

Outputs (results/posterior_predictive/):
  posterior_predictive_summary.json
  ppc_bins.svg, calibration.svg

Run AFTER the sensitivity refits finish (memory):
  python scripts/run_ppc.py
"""

import gc
import json
import os
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Traces live in the repo's results/ (gitignored; regenerate with
# scripts/fit_models.py). IPL_TRACES_DIR overrides the location.
TRACES_DIR = os.environ.get("IPL_TRACES_DIR", os.path.join(ROOT, "results"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fit_models import load

from ipl_bayes.posterior_predictive import (
    calibration_table,
    evaluate_probabilities,
    posterior_predictive_checks,
    predict_probability_draws,
    prediction_summary,
    unseen_franchise_modes,
)

OUT = os.path.join(ROOT, "results", "posterior_predictive")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(ROOT, "results", "results.json")) as f:
    PROVENANCE = json.load(f)

UNSEEN = {"Gujarat Titans", "Lucknow Super Giants"}


def _load_posterior_only(name):
    """Load ONLY the posterior group of a trace (xarray, lazy).

    The full .nc also carries a ~500MB log-likelihood group that PPC
    does not need; opening just the posterior group keeps memory
    small enough to run while the sensitivity sampler is working.
    Returns a SimpleNamespace with a ``.posterior`` xarray Dataset,
    which is all the PPC functions touch.
    """
    ds = xr.open_dataset(os.path.join(TRACES_DIR, f"fit_{name}.nc"), group="posterior")
    return SimpleNamespace(posterior=ds.load())


def _bin_table(checks, key):
    return [{"bin": k, **v} for k, v in checks[key].items()]


def main():
    train, test, Xtr, Xte, ctr, cte, btr, bte, _n_fran, _frans = load()
    ytr = train["label"].to_numpy()
    yte = test["label"].to_numpy()
    results = {}

    for name in ("M0", "M1", "M2"):
        trace = _load_posterior_only(name)
        checks = posterior_predictive_checks(
            trace,
            Xtr,
            ytr,
            ctr,
            btr,
            wickets=train["wickets_in_hand"].to_numpy(),
            runs_needed=train["runs_needed"].to_numpy(),
            n_keep=1000,
            seed=42,
        )
        # Test-season port check (full posterior draws, posterior-mean p).
        p_te = predict_probability_draws(trace, Xte, cte, bte)
        p_te_mean = p_te.mean(axis=0)
        test_metrics = evaluate_probabilities(yte, p_te_mean)
        prov = PROVENANCE["models"][name]["test"]
        port_ok = all(
            abs(test_metrics[k] - prov[k]) < 1e-9 for k in ("auc", "log_loss", "brier")
        )
        cal_tr = calibration_table(ytr, checks["p_mean"])
        cal_te = calibration_table(yte, p_te_mean)
        summ_tr = prediction_summary(predict_probability_draws(trace, Xtr, ctr, btr))
        rec = {
            "overall_ppc": checks["overall"],
            "by_wickets": _bin_table(checks, "by_wickets"),
            "by_runs_needed": _bin_table(checks, "by_runs_needed"),
            "calibration_train": {
                "ece": float(cal_tr.attrs["ece"]),
                "bins": cal_tr.to_dict("records"),
            },
            "calibration_test": {
                "ece": float(cal_te.attrs["ece"]),
                "bins": cal_te.to_dict("records"),
            },
            "test_metrics_port_check": {
                "computed": test_metrics,
                "provenance_results_json": prov,
                "agree_within_1e-9": bool(port_ok),
            },
            "train_mean_ci95_width": float(
                (summ_tr["ci95_hi"] - summ_tr["ci95_lo"]).mean()
            ),
            "test_mean_ci95_width": float(
                (
                    prediction_summary(p_te)["ci95_hi"]
                    - prediction_summary(p_te)["ci95_lo"]
                ).mean()
            ),
        }
        # Unseen franchises (test rows only).
        unseen_mask = test["chase_fran"].isin(UNSEEN).to_numpy()
        if unseen_mask.any() and name in ("M1", "M2"):
            modes = unseen_franchise_modes(
                trace,
                Xte[unseen_mask],
                cte[unseen_mask],
                bte[unseen_mask],
                seed=42,
            )
            rec["unseen_franchises"] = {}
            for mode, p in modes.items():
                s = prediction_summary(p)
                rec["unseen_franchises"][mode] = {
                    "n_rows": int(unseen_mask.sum()),
                    "mean_p": float(p.mean()),
                    "mean_ci95_width": float((s["ci95_hi"] - s["ci95_lo"]).mean()),
                    "metrics_on_unseen_rows": evaluate_probabilities(
                        yte[unseen_mask], p.mean(axis=0)
                    ),
                }
            print(
                f"{name}: unseen rows={int(unseen_mask.sum())} "
                f"modes mean_p="
                + ", ".join(
                    f"{m}={rec['unseen_franchises'][m]['mean_p']:.3f}"
                    for m in ("population", "new", "conditional")
                ),
                flush=True,
            )
        results[name] = rec
        print(
            f"{name}: PPC overall obs={checks['overall']['observed']:.4f} "
            f"rep={checks['overall']['rep_mean']:.4f} "
            f"[{checks['overall']['rep_q05']:.4f}, "
            f"{checks['overall']['rep_q95']:.4f}] "
            f"ECE train={cal_tr.attrs['ece']:.4f} "
            f"test={cal_te.attrs['ece']:.4f} "
            f"port_check={port_ok}",
            flush=True,
        )
        del trace, checks, p_te
        gc.collect()

    with open(os.path.join(OUT, "posterior_predictive_summary.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    # ---- Figures ----
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
    for j, name in enumerate(("M0", "M1", "M2")):
        r = results[name]
        for i, key in enumerate(("by_wickets", "by_runs_needed")):
            ax = axes[i, j]
            bins = r[key]
            x = np.arange(len(bins))
            obs = [b["observed"] for b in bins]
            rep = [b["rep_mean"] for b in bins]
            lo = [b["rep_q05"] for b in bins]
            hi = [b["rep_q95"] for b in bins]
            ax.errorbar(
                x,
                rep,
                yerr=[np.array(rep) - np.array(lo), np.array(hi) - np.array(rep)],
                fmt="o",
                capsize=3,
                label="replicated (5-95%)",
                color="#4a7fb5",
            )
            ax.plot(x, obs, "s", color="#c0392b", label="observed")
            ax.set_xticks(x)
            ax.set_xticklabels([b["bin"] for b in bins], fontsize=8)
            ax.set_ylim(0, 1)
            ax.set_title(f"{name}: {'wickets in hand' if i == 0 else 'runs needed'}")
            if j == 0:
                ax.set_ylabel("win proportion")
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ppc_bins.svg"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, name in zip(axes, ("M0", "M1", "M2")):
        for key, ls, lab in (
            ("calibration_train", "-", "train"),
            ("calibration_test", "--", "test"),
        ):
            bins = [b for b in results[name][key]["bins"] if b["n"] > 0]
            ax.plot(
                [b["mean_p"] for b in bins],
                [b["observed"] for b in bins],
                marker="o",
                ls=ls,
                label=lab,
                ms=4,
            )
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set_title(f"{name} calibration")
        ax.set_xlabel("mean predicted p")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("observed win rate")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "calibration.svg"))
    plt.close(fig)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
