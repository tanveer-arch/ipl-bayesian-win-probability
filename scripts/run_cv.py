"""Cross-validation refits for the IPL Bayesian win-probability models.

Uses the ORIGINAL build_model from scripts/fit_models.py (proven identical
math) — no new model is invented here. Posterior-mean probabilities are
computed with the same eta math as fit_models.py::test_metrics, and
metrics use the definitions in src/ipl_bayes/evaluation.py
(AUC, log-loss, Brier, accuracy @ 0.5, ECE with 10 equal-width bins).

Sampling (ALL refits, reduced): tune=500, draws=500, chains=4,
target_accept=0.9, seed=42, log_likelihood=True.
Full traces are NOT saved (too many); per-fold metrics + diagnostics go
to results/cv/<scheme>_<model>_<fold>.json, each recording the exact
sampling config. Re-runnable: folds whose JSON already exists are skipped.

Standardisation: features are standardised with the FOLD-TRAIN mean/sd
(not the global train mean/sd), so no information leaks from the test
fold into the training features. Franchise indices run over all 15
franchises, as in fit_models.py.

Schemes (run in this order):
  (a) grouped5: match-grouped 5-fold CV (GroupKFold on match_id) on TRAIN
      seasons only (<=2021), models M0/M1/M2 — 15 fits.
  (b) forward: forward-chaining expanding windows (train <=2018 -> test
      2019; <=2019 -> 2020; <=2020 -> 2021), models M0/M2 — 6 fits.
  (c) loso: leave-one-season-out over test seasons 2022-2026; for held-out
      season S, train = all other seasons (2008-2026 except S), test = S,
      models M0/M2 — 10 fits. NOTE: this is a season-heterogeneity check,
      NOT a forecasting evaluation — training data includes seasons after
      the held-out season. Compare models only on identical splits.

Usage: nohup pymc-venv python scripts/run_cv.py > results/cv/cv_log.txt 2>&1 &
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

PUBLISH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PUBLISH, "scripts"))
sys.path.insert(0, os.path.join(PUBLISH, "src"))

import pymc as pm
from fit_models import FEATURES, build_model
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

DATA = os.path.join(PUBLISH, "data", "ipl_chase_states.csv")
OUT = os.path.join(PUBLISH, "results", "cv")
os.makedirs(OUT, exist_ok=True)

SAMPLING = {
    "tune": 500,
    "draws": 500,
    "chains": 4,
    "target_accept": 0.9,
    "seed": 42,
    "log_likelihood": True,
}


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


def posterior_mean_p(trace, X, c_idx, b_idx, model_name):
    """Same eta math as fit_models.py::test_metrics."""
    post = trace.posterior
    alpha = post["alpha"].to_numpy()
    beta = post["beta"].to_numpy()
    eta = alpha[..., None] + np.einsum("...j,ij->...i", beta, X)
    if "eff_chase" in post:
        eta = eta + post["eff_chase"].to_numpy()[..., c_idx]
    if "eff_bowl" in post:
        eta = eta + post["eff_bowl"].to_numpy()[..., b_idx]
    p = 1 / (1 + np.exp(-eta))
    return p.mean(axis=(0, 1))


def run_one_fit(df, train_idx, test_idx, model_name, fold_id, scheme, fold_desc):
    """One CV refit. Returns the record dict (also written to JSON)."""
    out_path = os.path.join(OUT, f"{scheme}_{model_name}_{fold_id}.json")
    if os.path.exists(out_path):
        print(f"SKIP {scheme}/{model_name}/{fold_id}: {out_path} exists", flush=True)
        return json.load(open(out_path))
    t0 = time.time()
    train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    mu = train[FEATURES].mean()
    sd = train[FEATURES].std()
    Xtr = ((train[FEATURES] - mu) / sd).to_numpy()
    Xte = ((test[FEATURES] - mu) / sd).to_numpy()
    frans = sorted(df["chase_fran"].unique())
    fidx = {f: i for i, f in enumerate(frans)}
    ctr = train["chase_fran"].map(fidx).to_numpy()
    cte = test["chase_fran"].map(fidx).to_numpy()
    btr = train["bowl_fran"].map(fidx).to_numpy()
    bte = test["bowl_fran"].map(fidx).to_numpy()
    ytr = train["label"].to_numpy()
    yte = test["label"].to_numpy()
    model = build_model(model_name, Xtr, ytr, ctr, btr, len(frans))
    with model:
        trace = pm.sample(
            SAMPLING["draws"],
            tune=SAMPLING["tune"],
            chains=SAMPLING["chains"],
            target_accept=SAMPLING["target_accept"],
            random_seed=SAMPLING["seed"],
            progressbar=False,
            idata_kwargs={"log_likelihood": True},
        )
    import arviz as az

    summ = az.summary(trace, round_to=3)
    diag = {
        "rhat_max": float(summ["r_hat"].max()),
        "ess_bulk_min": float(summ["ess_bulk"].min()),
        "ess_tail_min": float(summ["ess_tail"].min()),
        "divergences": int(trace.sample_stats["diverging"].to_numpy().sum()),
    }
    p_mean = posterior_mean_p(trace, Xte, cte, bte, model_name)
    rec = {
        "scheme": scheme,
        "model": model_name,
        "fold": fold_id,
        "fold_desc": fold_desc,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "train_seasons": sorted(int(s) for s in train["season_year"].unique()),
        "test_seasons": sorted(int(s) for s in test["season_year"].unique()),
        "sampling": dict(SAMPLING),
        "standardisation": "fold-train mean/sd",
        "diagnostics": diag,
        "metrics": evaluate(yte, p_mean),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=2)
    print(
        f"DONE {scheme}/{model_name}/{fold_id}: {rec['metrics']} "
        f"rhat={diag['rhat_max']:.3f} ess_min={diag['ess_bulk_min']:.0f} "
        f"div={diag['divergences']} in {rec['runtime_seconds']:.0f}s",
        flush=True,
    )
    del trace
    return rec


def main():
    df = pd.read_csv(DATA).reset_index(drop=True)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    print(f"rows={len(df)} train={len(train_df)}", flush=True)
    pos_all = np.arange(len(df))
    pos_tr = np.arange(len(train_df))
    season_tr = train_df["season_year"].to_numpy()
    season_all = df["season_year"].to_numpy()

    # (a) match-grouped 5-fold on train seasons only
    gkf = GroupKFold(n_splits=5)
    for i, (tr, te) in enumerate(
        gkf.split(train_df, groups=train_df["match_id"].to_numpy())
    ):
        for model_name in ("M0", "M1", "M2"):
            run_one_fit(
                train_df,
                tr,
                te,
                model_name,
                f"fold{i}",
                "grouped5",
                f"GroupKFold fold {i} on train seasons (match-grouped)",
            )

    # (b) forward chaining
    for test_season in (2019, 2020, 2021):
        tr = pos_tr[season_tr <= test_season - 1]
        te = pos_tr[season_tr == test_season]
        for model_name in ("M0", "M2"):
            run_one_fit(
                train_df,
                tr,
                te,
                model_name,
                f"test{test_season}",
                "forward",
                f"train seasons <= {test_season - 1} -> test {test_season}",
            )

    # (c) leave-one-season-out over test seasons 2022-2026
    for s in (2022, 2023, 2024, 2025, 2026):
        tr = pos_all[season_all != s]
        te = pos_all[season_all == s]
        for model_name in ("M0", "M2"):
            run_one_fit(
                df,
                tr,
                te,
                model_name,
                f"hold{s}",
                "loso",
                f"train all seasons except {s} -> test {s} "
                f"(season-heterogeneity check, not forecasting)",
            )
    print("CV ALL DONE", flush=True)


if __name__ == "__main__":
    main()
