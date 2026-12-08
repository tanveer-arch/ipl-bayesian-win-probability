"""Prior-sensitivity refits for M0/M1/M2 (modelling extensions, package C).

Uses the ORIGINAL build_model math from scripts/fit_models.py, with the
prior scales parameterised (beta_sd, sigma_sd). Nothing else changes:
same data/load, same standardisation, same test_metrics computation,
same seed (42), same target_accept (0.9).

Reduced sampling for ALL variants: tune=500, draws=500, chains=4.
Variant traces are NOT saved; only per-variant JSON summaries.

Configs (13 fits, no duplicated config):
  beta sweep (sigma fixed at 1, the original): M0/M1/M2 x beta_sd in {1,2,3}
  sigma sweep (beta fixed at 1, the original): M1/M2 x sigma_sd in {0.5,1,2}
    -- the (beta=1, sigma=1) cell is the shared reduced-sampling baseline
       for both sweeps, so it is run once per model, not twice.
Total: M1 5 + M2 5 + M0 3 = 13 fits.

Run: nohup python scripts/run_sensitivity.py \
       > results/sensitivity/run.log 2>&1 &
"""

import gc
import json
import os
import sys
import time

import arviz as az
import numpy as np
import pymc as pm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fit_models import FEATURES, load, test_metrics

OUT = os.path.join(ROOT, "results", "sensitivity")
os.makedirs(OUT, exist_ok=True)

SAMPLING = {"draws": 500, "tune": 500, "chains": 4, "target_accept": 0.9}
SEED = 42


def build_model_param(name, X, y, c_idx, b_idx, n_fran, *, beta_sd, sigma_sd):
    """Identical math to fit_models.build_model, prior scales parameterised.

    alpha ~ Normal(0, 2) always; beta ~ Normal(0, beta_sd);
    sigma_* ~ HalfNormal(sigma_sd); eff_* ~ Normal(0, sigma_*).
    """
    with pm.Model() as model:
        alpha = pm.Normal("alpha", 0, 2)
        beta = pm.Normal("beta", 0, beta_sd, shape=X.shape[1])
        eta = alpha + pm.math.dot(X, beta)
        if name in ("M1", "M2"):
            sigma_c = pm.HalfNormal("sigma_chase", sigma_sd)
            eff_c = pm.Normal("eff_chase", 0, sigma_c, shape=n_fran)
            eta = eta + eff_c[c_idx]
        if name == "M2":
            sigma_b = pm.HalfNormal("sigma_bowl", sigma_sd)
            eff_b = pm.Normal("eff_bowl", 0, sigma_b, shape=n_fran)
            eta = eta + eff_b[b_idx]
        pm.Bernoulli("y", logit_p=eta, observed=y)
    return model


def summarise(trace, name):
    summ = az.summary(trace, round_to=4)
    post = trace.posterior
    out = {
        "rhat_max": float(summ["r_hat"].max()),
        "ess_bulk_min": float(summ["ess_bulk"].min()),
        "ess_tail_min": float(summ["ess_tail"].min()),
        "diverging": int(trace.sample_stats["diverging"].to_numpy().sum()),
        "alpha_mean": float(summ.loc["alpha", "mean"]),
        "beta_means": {
            f: float(summ.loc[f"beta[{i}]", "mean"]) for i, f in enumerate(FEATURES)
        },
        "beta_sd_post": {
            f: float(summ.loc[f"beta[{i}]", "sd"]) for i, f in enumerate(FEATURES)
        },
    }
    for sig in ("sigma_chase", "sigma_bowl"):
        if sig in post:
            v = post[sig].to_numpy().ravel()
            out[sig] = {
                "mean": float(v.mean()),
                "sd": float(v.std()),
                "q025": float(np.quantile(v, 0.025)),
                "q50": float(np.quantile(v, 0.5)),
                "q975": float(np.quantile(v, 0.975)),
            }
    if "eff_chase" in post:
        eff = post["eff_chase"].to_numpy()  # (chain, draw, fran)
        out["eff_chase_mean"] = [float(x) for x in eff.mean(axis=(0, 1))]
        out["eff_chase_sd_across_franchises_of_posterior_mean"] = float(
            eff.mean(axis=(0, 1)).std()
        )
    if "eff_bowl" in post:
        eff = post["eff_bowl"].to_numpy()
        out["eff_bowl_mean"] = [float(x) for x in eff.mean(axis=(0, 1))]
        out["eff_bowl_sd_across_franchises_of_posterior_mean"] = float(
            eff.mean(axis=(0, 1)).std()
        )
    return out


# Order: beta sweep on M1/M2 first, then sigma sweep, then M0 control.
CONFIGS = []
for model in ("M1", "M2"):
    for beta_sd in (1.0, 2.0, 3.0):
        CONFIGS.append((model, beta_sd, 1.0, "beta"))
for model in ("M1", "M2"):
    for sigma_sd in (0.5, 2.0):  # sigma=1.0 already run as beta-sweep baseline
        CONFIGS.append((model, 1.0, sigma_sd, "sigma"))
for beta_sd in (1.0, 2.0, 3.0):
    CONFIGS.append(("M0", beta_sd, None, "beta"))


def main():
    train, test, Xtr, Xte, ctr, cte, btr, bte, n_fran, frans = load()
    ytr = train["label"].to_numpy()
    yte = test["label"].to_numpy()
    print(
        f"train {len(ytr)} rows, test {len(yte)} rows, {n_fran} franchises",
        flush=True,
    )
    results = []
    for model, beta_sd, sigma_sd, sweep in CONFIGS:
        tag = (
            f"{model}_beta{beta_sd:g}_sigma{sigma_sd:g}"
            if sigma_sd is not None
            else f"{model}_beta{beta_sd:g}"
        )
        path = os.path.join(OUT, f"{tag}.json")
        if os.path.exists(path):
            print(f"{tag}: SKIP (already exists)", flush=True)
            with open(path) as f:
                results.append(json.load(f))
            continue
        t0 = time.time()
        print(f"{tag}: sampling ({sweep} sweep) ...", flush=True)
        m = build_model_param(
            model,
            Xtr,
            ytr,
            ctr,
            btr,
            n_fran,
            beta_sd=beta_sd,
            sigma_sd=sigma_sd if sigma_sd else 1.0,
        )
        with m:
            trace = pm.sample(
                random_seed=SEED,
                progressbar=False,
                idata_kwargs={"log_likelihood": True},
                **SAMPLING,
            )
        rec = {
            "model": model,
            "sweep": sweep,
            "beta_sd": beta_sd,
            "sigma_sd": sigma_sd,
            "sampling": {**SAMPLING, "seed": SEED},
            "franchises": frans,
            "test": test_metrics(trace, Xte, cte, bte, yte),
            "diagnostics": summarise(trace, model),
            "wall_seconds": round(time.time() - t0, 1),
        }
        with open(path, "w") as f:
            json.dump(rec, f, indent=2)
        results.append(rec)
        print(
            f"{tag}: DONE in {rec['wall_seconds']}s test={rec['test']} "
            f"rhat_max={rec['diagnostics']['rhat_max']:.3f} "
            f"ess_bulk_min={rec['diagnostics']['ess_bulk_min']:.0f} "
            f"div={rec['diagnostics']['diverging']}",
            flush=True,
        )
        del trace
        gc.collect()
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"ALL DONE: {len(results)} variants -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
