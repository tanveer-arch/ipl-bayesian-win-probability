"""Calibration + diagnostics analysis on the existing M0/M1/M2 traces.

Self-contained by design: it does NOT import from src/ipl_bayes (the
package's inference module is being built in parallel). The eta math is
copied verbatim from scripts/fit_models.py::test_metrics, and the metric
definitions are the same ones implemented in src/ipl_bayes/evaluation.py
(ECE = 10 equal-width bins, bin-size-weighted mean |obs - pred|).

Reads traces read-only from results/ (the repo's own trace directory;
override with the IPL_TRACES_DIR environment variable).
Writes:
  results/diagnostics/p_mean_<M>.npz          posterior-mean test probs
  results/diagnostics/metrics_<M>.json        evaluate + calibration + diagnostics
  results/diagnostics/calibration_<M>.svg     reliability diagram
  results/diagnostics/roc_<M>.svg             ROC curve
  results/diagnostics/loo_compare.json        az.compare over M0/M1/M2
  results/diagnostics/analysis_log.txt        stdout log
Usage: pymc-venv python scripts/analysis_calibration.py
"""

import json
import os
import time

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve

PUBLISH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Traces live in the repo's results/ (gitignored; regenerate with
# scripts/fit_models.py). IPL_TRACES_DIR overrides the location, e.g.
# to point at another copy of the traces.
TRACES_DIR = os.environ.get("IPL_TRACES_DIR", os.path.join(PUBLISH, "results"))
DATA = os.path.join(PUBLISH, "data", "ipl_chase_states.csv")
OUT = os.path.join(PUBLISH, "results", "diagnostics")
os.makedirs(OUT, exist_ok=True)

FEATURES = [
    "target",
    "balls_remaining",
    "runs_needed",
    "crr",
    "rrr",
    "wickets_in_hand",
    "toss_win",
    "inn1_wickets",
]


def load_data():
    df = pd.read_csv(DATA)
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    mu = train[FEATURES].mean()
    sd = train[FEATURES].std()
    Xte = ((test[FEATURES] - mu) / sd).to_numpy()
    frans = sorted(df["chase_fran"].unique())
    fidx = {f: i for i, f in enumerate(frans)}
    cte = test["chase_fran"].map(fidx).to_numpy()
    bte = test["bowl_fran"].map(fidx).to_numpy()
    return test, Xte, cte, bte, frans


def posterior_mean_p(trace, Xte, cte, bte):
    """Copied eta math from fit_models.py::test_metrics."""
    post = trace.posterior
    alpha = post["alpha"].to_numpy()
    beta = post["beta"].to_numpy()
    eta = alpha[..., None] + np.einsum("...j,ij->...i", beta, Xte)
    if "eff_chase" in post:
        eta = eta + post["eff_chase"].to_numpy()[..., cte]
    if "eff_bowl" in post:
        eta = eta + post["eff_bowl"].to_numpy()[..., bte]
    p = 1 / (1 + np.exp(-eta))
    return p.mean(axis=(0, 1)), p


def ece(y, p, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p < hi) if b < n_bins - 1 else (p >= lo) & (p <= hi)
        if m.sum():
            total += (m.sum() / y.size) * abs(float(y[m].mean()) - float(p[m].mean()))
    return total


def evaluate(y, p):
    return {
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(((p >= 0.5).astype(int) == y).mean()),
        "ece": float(ece(y, p)),
        "n": int(y.size),
    }


def calib_table(y, p, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p < hi) if b < n_bins - 1 else (p >= lo) & (p <= hi)
        rows.append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "n": int(m.sum()),
                "mean_predicted": float(p[m].mean()) if m.sum() else None,
                "observed_rate": float(y[m].mean()) if m.sum() else None,
            }
        )
    return rows


def main():
    test, Xte, cte, bte, frans = load_data()
    yte = test["label"].to_numpy()
    print(f"test rows={len(yte)} label mean={yte.mean():.4f}", flush=True)

    for name in ("M0", "M1", "M2"):
        if os.path.exists(os.path.join(OUT, f"metrics_{name}.json")):
            print(f"{name}: metrics JSON exists, skipping", flush=True)
            continue
        t0 = time.time()
        print(f"--- {name}: loading trace ---", flush=True)
        trace = az.from_netcdf(os.path.join(TRACES_DIR, f"fit_{name}.nc"))
        summ = az.summary(trace, round_to=3)
        diag = {
            "rhat_max": float(summ["r_hat"].max()),
            "ess_bulk_min": float(summ["ess_bulk"].min()),
            "ess_tail_min": float(summ["ess_tail"].min()),
            "divergences": int(trace.sample_stats["diverging"].to_numpy().sum()),
            "n_chains": int(trace.posterior.sizes["chain"]),
            "n_draws": int(trace.posterior.sizes["draw"]),
            "worst_ess_bulk": [
                {
                    "param": str(idx),
                    "ess_bulk": float(r["ess_bulk"]),
                    "ess_tail": float(r["ess_tail"]),
                    "r_hat": float(r["r_hat"]),
                }
                for idx, r in summ.nsmallest(5, "ess_bulk").iterrows()
            ],
            "worst_rhat": [
                {
                    "param": str(idx),
                    "ess_bulk": float(r["ess_bulk"]),
                    "r_hat": float(r["r_hat"]),
                }
                for idx, r in summ.nlargest(5, "r_hat").iterrows()
            ],
        }
        # team-effect posterior means + 89% ETI (az.summary default in
        # ArviZ 1.3.0 is ci_kind='eti', ci_prob=0.89 -> eti89_lb/eti89_ub)
        for var in ("eff_chase", "eff_bowl"):
            if var in trace.posterior:
                s = summ.loc[[i for i in summ.index if i.startswith(var)]]
                diag[var] = {
                    frans[int(i.split("[")[1].rstrip("]"))]: {
                        "mean": float(r["mean"]),
                        "eti_89_lb": float(r["eti89_lb"]),
                        "eti_89_ub": float(r["eti89_ub"]),
                        "ess_bulk": float(r["ess_bulk"]),
                    }
                    for i, r in s.iterrows()
                }
        if "sigma_chase" in trace.posterior:
            diag["sigma_chase_mean"] = float(summ.loc["sigma_chase", "mean"])
            diag["sigma_chase_eti89"] = [
                float(summ.loc["sigma_chase", "eti89_lb"]),
                float(summ.loc["sigma_chase", "eti89_ub"]),
            ]
        if "sigma_bowl" in trace.posterior:
            diag["sigma_bowl_mean"] = float(summ.loc["sigma_bowl", "mean"])
            diag["sigma_bowl_eti89"] = [
                float(summ.loc["sigma_bowl", "eti89_lb"]),
                float(summ.loc["sigma_bowl", "eti89_ub"]),
            ]
        print(
            f"{name}: diag rhat_max={diag['rhat_max']} ess_bulk_min={diag['ess_bulk_min']:.0f} "
            f"ess_tail_min={diag['ess_tail_min']:.0f} div={diag['divergences']}",
            flush=True,
        )

        print(f"{name}: az.loo ...", flush=True)
        loo = az.loo(trace)
        k = loo.pareto_k.to_numpy()
        finite = k[np.isfinite(k)]
        diag["pareto_k"] = {
            "k_gt_0.7": int((k > 0.7).sum()),
            "k_nan": int(np.isnan(k).sum()),
            "k_max_finite": float(finite.max()) if finite.size else None,
            "elpd_loo": float(loo.elpd),
            "p_loo": float(loo.p),
            "se": float(loo.se),
        }
        print(
            f"{name}: pareto k>0.7={(k > 0.7).sum()} nan={int(np.isnan(k).sum())} "
            f"max_finite={finite.max():.3f} elpd_loo={float(loo.elpd):.1f}",
            flush=True,
        )

        print(f"{name}: posterior-mean test probs ...", flush=True)
        p_mean, p_draws = posterior_mean_p(trace, Xte, cte, bte)
        np.savez_compressed(os.path.join(OUT, f"p_mean_{name}.npz"), p_mean=p_mean)
        # posterior sd of p per row (parameter uncertainty in the prediction)
        p_sd = p_draws.std(axis=(0, 1))
        metrics = evaluate(yte, p_mean)
        metrics["p_mean_sd_mean"] = float(p_sd.mean())
        metrics["p_mean_sd_median"] = float(np.median(p_sd))
        print(f"{name}: metrics {metrics}", flush=True)
        out = {
            "model": name,
            "diagnostics": diag,
            "test_metrics": metrics,
            "calibration": calib_table(yte, p_mean),
        }
        with open(os.path.join(OUT, f"metrics_{name}.json"), "w") as f:
            json.dump(out, f, indent=2)
        del p_draws, trace
        # figures
        cal = pd.DataFrame(out["calibration"])
        fig, ax = plt.subplots()
        d = cal[cal["n"] > 0]
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
        ax.plot(d["mean_predicted"], d["observed_rate"], "o-", label=name)
        for _, r in d.iterrows():
            ax.annotate(
                f"n={int(r['n'])}",
                (r["mean_predicted"], r["observed_rate"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
            )
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed win rate")
        ax.set_title(f"Reliability diagram — {name} (test seasons 2022–2026, n=6650)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"calibration_{name}.svg"))
        plt.close(fig)
        fpr, tpr, _ = roc_curve(yte, p_mean)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label=f"AUC = {metrics['auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC — {name} (test seasons 2022–2026)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"roc_{name}.svg"))
        plt.close(fig)
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)

    # LOO comparison (loads all three traces at once; guarded)
    try:
        print("--- az.compare over M0/M1/M2 ---", flush=True)
        idatas = {
            n: az.from_netcdf(os.path.join(TRACES_DIR, f"fit_{n}.nc"))
            for n in ("M0", "M1", "M2")
        }
        comp = az.compare(idatas)
        print(comp.to_string(), flush=True)
        with open(os.path.join(OUT, "loo_compare.json"), "w") as f:
            json.dump(
                {
                    str(k): {
                        "rank": int(v["rank"]),
                        "elpd_loo": float(v["elpd"]),
                        "p_loo": float(v["p"]),
                        "elpd_diff": float(v["elpd_diff"]),
                        "se": float(v["se"]),
                    }
                    for k, v in comp.iterrows()
                },
                f,
                indent=2,
            )
    except Exception as e:  # noqa: BLE001 — best-effort diagnostics step;
        # a failed LOO comparison must not abort the whole analysis.
        print(f"az.compare FAILED: {type(e).__name__}: {e}", flush=True)
    print("ANALYSIS DONE", flush=True)


if __name__ == "__main__":
    main()
