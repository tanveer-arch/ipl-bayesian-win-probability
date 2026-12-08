"""Fit the three Bayesian win-probability models for the PyMC IPL notebook.

Data: data/ipl_chase_states.csv (one row per completed over of a chase).
Train = seasons <= 2021 (15,731 rows), test = seasons >= 2022 (6,650 rows),
the same split as the Spark logreg baseline (AUC 0.897, accuracy 0.796).

Features (standardized on train; the two exact linear duplicates from the
Spark feature list are dropped: runs_so_far = target - runs_needed and
wickets_lost = 10 - wickets_in_hand):
    target, balls_remaining, runs_needed, crr, rrr, wickets_in_hand,
    toss_win, inn1_wickets

Models (all Bernoulli-logit on label = chasing team won):
    M0 pooled:      logit p = alpha + beta . X
    M1 chase-team:  + chase franchise random intercept (partial pooling)
    M2 crossed:     + bowling franchise random intercept

Priors are weakly informative. Unseen-in-train franchises (Gujarat Titans,
Lucknow Super Giants — debuted 2022) get effects drawn from the population
prior, i.e. shrunk to the grand mean: partial pooling doing its job.

Outputs: results/fit_M{i}.nc (InferenceData), results/results.json
(LOO comparison, diagnostics, test-season metrics).
"""

import json
import os

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "ipl_chase_states.csv")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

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
SEED = 42


def load():
    df = pd.read_csv(DATA)
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    mu = train[FEATURES].mean()
    sd = train[FEATURES].std()
    Xtr = ((train[FEATURES] - mu) / sd).to_numpy()
    Xte = ((test[FEATURES] - mu) / sd).to_numpy()
    # franchise indices over ALL 15 franchises (test-only ones are
    # prior-driven in train: partial pooling shrinks them to the mean)
    frans = sorted(df["chase_fran"].unique())
    fidx = {f: i for i, f in enumerate(frans)}
    ctr = train["chase_fran"].map(fidx).to_numpy()
    cte = test["chase_fran"].map(fidx).to_numpy()
    btr = train["bowl_fran"].map(fidx).to_numpy()
    bte = test["bowl_fran"].map(fidx).to_numpy()
    return train, test, Xtr, Xte, ctr, cte, btr, bte, len(frans), frans


def build_model(name, X, y, c_idx, b_idx, n_fran):
    with pm.Model() as model:
        alpha = pm.Normal("alpha", 0, 2)
        beta = pm.Normal("beta", 0, 1, shape=X.shape[1])
        eta = alpha + pm.math.dot(X, beta)
        if name in ("M1", "M2"):
            sigma_c = pm.HalfNormal("sigma_chase", 1)
            eff_c = pm.Normal("eff_chase", 0, sigma_c, shape=n_fran)
            eta = eta + eff_c[c_idx]
        if name == "M2":
            sigma_b = pm.HalfNormal("sigma_bowl", 1)
            eff_b = pm.Normal("eff_bowl", 0, sigma_b, shape=n_fran)
            eta = eta + eff_b[b_idx]
        pm.Bernoulli("y", logit_p=eta, observed=y)
    return model


def test_metrics(trace, Xte, cte, bte, yte):
    post = trace.posterior
    alpha = post["alpha"].to_numpy()
    beta = post["beta"].to_numpy()
    eta = alpha[..., None] + np.einsum("...j,ij->...i", beta, Xte)
    if "eff_chase" in post:
        eta = eta + post["eff_chase"].to_numpy()[..., cte]
    if "eff_bowl" in post:
        eta = eta + post["eff_bowl"].to_numpy()[..., bte]
    p = 1 / (1 + np.exp(-eta))
    p_mean = p.mean(axis=(0, 1))
    return {
        "auc": float(roc_auc_score(yte, p_mean)),
        "log_loss": float(log_loss(yte, p_mean)),
        "brier": float(brier_score_loss(yte, p_mean)),
    }


def main():
    train, test, Xtr, Xte, ctr, cte, btr, bte, n_fran, frans = load()
    ytr = train["label"].to_numpy()
    yte = test["label"].to_numpy()
    print(f"train {len(ytr)} rows, test {len(yte)} rows, {n_fran} franchises")

    out = {"franchises": frans, "models": {}}
    idatas = {}
    for name in ("M0", "M1", "M2"):
        nc_path = os.path.join(RES, f"fit_{name}.nc")
        if os.path.exists(nc_path):
            trace = az.from_netcdf(nc_path)
            print(f"{name}: loaded saved trace")
        else:
            model = build_model(name, Xtr, ytr, ctr, btr, n_fran)
            with model:
                trace = pm.sample(
                    1000,
                    tune=1000,
                    chains=4,
                    target_accept=0.9,
                    random_seed=SEED,
                    progressbar=False,
                    idata_kwargs={"log_likelihood": True},
                )
            trace.to_netcdf(nc_path)
            print(f"{name}: sampled and saved")
        idatas[name] = trace
        # az.rhat/az.ess return a DataTree in ArviZ 1.3.0 (no .to_array()),
        # so diagnostics come from az.summary, which is a plain DataFrame.
        summ = az.summary(trace, round_to=3)
        rhat_max = float(summ["r_hat"].max())
        ess_min = float(summ["ess_bulk"].min())
        n_div = int(trace.sample_stats["diverging"].to_numpy().sum())
        tm = test_metrics(trace, Xte, cte, bte, yte)
        print(
            f"{name}: rhat_max={rhat_max:.3f} ess_min={ess_min:.0f} "
            f"diverging={n_div} test={tm}"
        )
        out["models"][name] = {
            "rhat_max": rhat_max,
            "ess_min": ess_min,
            "diverging": n_div,
            "test": tm,
            "alpha_mean": float(summ.loc["alpha", "mean"]),
            "beta_means": {
                f: float(summ.loc[f"beta[{i}]", "mean"]) for i, f in enumerate(FEATURES)
            },
        }

    comp = az.compare(idatas)
    print(comp.to_string())
    out["loo"] = {
        str(k): {
            "rank": int(v["rank"]),
            "elpd_loo": float(v["elpd"]),
            "p_loo": float(v["p"]),
            "elpd_diff": float(v["elpd_diff"]),
            "se": float(v["se"]),
        }
        for k, v in comp.iterrows()
    }
    # Pareto-k diagnostics per model. k is NaN for observations whose
    # log-likelihood is constant across draws (PSIS cannot fit a Pareto
    # shape there); count those separately and take the max over finite k
    # only, so results.json stays strict-valid JSON (no NaN literal).
    for name, trace in idatas.items():
        loo = az.loo(trace)
        k = loo.pareto_k.to_numpy()
        finite = k[np.isfinite(k)]
        out["models"][name]["pareto_k_gt_0.7"] = int((k > 0.7).sum())
        out["models"][name]["pareto_k_nan"] = int(np.isnan(k).sum())
        out["models"][name]["pareto_k_max"] = (
            float(finite.max()) if finite.size else None
        )
        print(
            f"{name}: pareto k>0.7: {(k > 0.7).sum()} of {len(k)}, "
            f"nan: {int(np.isnan(k).sum())}, "
            f"max (finite): {float(finite.max()):.2f}"
        )

    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote results/results.json")


if __name__ == "__main__":
    main()
