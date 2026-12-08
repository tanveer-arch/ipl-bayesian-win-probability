"""Prior predictive checks for M0/M1/M2 (modelling extensions, package C).

Builds each model with the ORIGINAL scripts/fit_models.py build_model
(beta ~ Normal(0,1), sigma ~ HalfNormal(1)) and draws 500 prior
predictive samples (seed 42). Reports the implied win-probability
distribution on the TRAIN feature matrix, the mass at the extremes,
behaviour at extreme game states (lowest/highest rrr decile), and —
for M1 — how the HalfNormal sigma scale (0.5 / 1 / 2) changes the
between-franchise spread.

Outputs (results/prior_predictive/):
  prior_predictive_summary.json — per-model summaries + sigma sweep
  prior_p_dist.svg             — implied-p histograms per model
  franchise_spread.svg         — per-draw SD of eff_chase by sigma scale
  extreme_states.svg           — implied p at extreme rrr deciles

Run: python scripts/run_prior_predictive.py
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fit_models import FEATURES, build_model, load
from run_sensitivity import build_model_param

from ipl_bayes.posterior_predictive import (
    extreme_prior_combination_summary,
    franchise_spread_from_prior,
    prior_predictive_probabilities,
    prior_predictive_summary,
    sample_prior_predictive,
)

OUT = os.path.join(ROOT, "results", "prior_predictive")
os.makedirs(OUT, exist_ok=True)
DRAWS = 500
SEED = 42


def main():
    train, _test, Xtr, _Xte, ctr, _cte, btr, _bte, n_fran, _frans = load()
    ytr = train["label"].to_numpy()
    results = {}

    for name in ("M0", "M1", "M2"):
        model = build_model(name, Xtr, ytr, ctr, btr, n_fran)
        prior = sample_prior_predictive(model, draws=DRAWS, seed=SEED)
        p = prior_predictive_probabilities(prior, Xtr, ctr, btr)
        summ = prior_predictive_summary(p, ytr)
        summ["extreme_states"] = extreme_prior_combination_summary(p, Xtr, FEATURES)
        if name in ("M1", "M2"):
            summ["franchise_spread_chase"] = franchise_spread_from_prior(
                prior, "eff_chase"
            )
        if name == "M2":
            summ["franchise_spread_bowl"] = franchise_spread_from_prior(
                prior, "eff_bowl"
            )
        # Prior-predictive *outcome* draws (Bernoulli given p) for the
        # overall win proportion: the honest prior-implied outcome rate.
        rng = np.random.default_rng(SEED)
        y_rep = (rng.random(p.shape) < p).astype(int)
        rep_prop = y_rep.mean(axis=1)
        summ["prior_predictive_win_prop"] = {
            "mean": float(rep_prop.mean()),
            "q05": float(np.quantile(rep_prop, 0.05)),
            "q50": float(np.quantile(rep_prop, 0.50)),
            "q95": float(np.quantile(rep_prop, 0.95)),
        }
        results[name] = summ
        np.save(os.path.join(OUT, f"prior_p_{name}.npy"), p)
        print(
            f"{name}: mean_p={summ['mean_p']:.3f} "
            f"frac<0.01={summ['frac_p_lt_0.01']:.4f} "
            f"frac>0.99={summ['frac_p_gt_0.99']:.4f} "
            f"win_prop q05-q95={summ['prior_predictive_win_prop']['q05']:.3f}-"
            f"{summ['prior_predictive_win_prop']['q95']:.3f}",
            flush=True,
        )

    # Sigma-scale sweep on M1: what between-franchise spread does the
    # HalfNormal(sigma_sd) prior imply?
    results["sigma_sweep_M1"] = {}
    for sigma_sd in (0.5, 1.0, 2.0):
        model = build_model_param(
            "M1",
            Xtr,
            ytr,
            ctr,
            btr,
            n_fran,
            beta_sd=1.0,
            sigma_sd=sigma_sd,
        )
        prior = sample_prior_predictive(model, draws=DRAWS, seed=SEED)
        spread = franchise_spread_from_prior(prior, "eff_chase")
        p = prior_predictive_probabilities(prior, Xtr, ctr, btr)
        results["sigma_sweep_M1"][f"sigma_{sigma_sd:g}"] = {
            "franchise_spread": spread,
            "mean_p": float(p.mean()),
            "frac_p_lt_0.01": float((p < 0.01).mean()),
            "frac_p_gt_0.99": float((p > 0.99).mean()),
        }
        print(
            f"M1 sigma={sigma_sd}: eff SD median="
            f"{spread['sd_q50']:.3f} (q05-q95 "
            f"{spread['sd_q05']:.3f}-{spread['sd_q95']:.3f})",
            flush=True,
        )

    with open(os.path.join(OUT, "prior_predictive_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- Figures ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, name in zip(axes, ("M0", "M1", "M2")):
        p = np.load(os.path.join(OUT, f"prior_p_{name}.npy"))
        ax.hist(p.ravel(), bins=50, range=(0, 1), color="#4a7fb5")
        ax.axvline(0.5311, color="red", ls="--", lw=1, label="observed win rate")
        ax.set_title(f"{name}: prior-implied p")
        ax.set_xlabel("win probability p")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("count (draws x rows)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "prior_p_dist.svg"))
    plt.close(fig)

    # Franchise spread by sigma scale (recompute from saved spreads).
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels, medians, lo, hi = [], [], [], []
    for k, v in results["sigma_sweep_M1"].items():
        s = v["franchise_spread"]
        labels.append(f"HalfNormal({k.split('_')[1]})")
        medians.append(s["sd_q50"])
        lo.append(s["sd_q05"])
        hi.append(s["sd_q95"])
    x = np.arange(len(labels))
    ax.errorbar(
        x,
        medians,
        yerr=[np.array(medians) - np.array(lo), np.array(hi) - np.array(medians)],
        fmt="o",
        capsize=5,
        color="#4a7fb5",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("SD of eff_chase across franchises (logit)")
    ax.set_title("Between-franchise spread implied by the sigma prior (M1)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "franchise_spread.svg"))
    plt.close(fig)

    # Extreme states: mean implied p at lowest/highest rrr decile.
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(3)
    width = 0.35
    lo_means = [
        results[m]["extreme_states"]["rrr_lowest_decile"]["mean_p"]
        for m in ("M0", "M1", "M2")
    ]
    hi_means = [
        results[m]["extreme_states"]["rrr_highest_decile"]["mean_p"]
        for m in ("M0", "M1", "M2")
    ]
    ax.bar(x - width / 2, lo_means, width, label="rrr lowest decile (easy chase)")
    ax.bar(x + width / 2, hi_means, width, label="rrr highest decile (hard chase)")
    ax.set_xticks(x)
    ax.set_xticklabels(["M0", "M1", "M2"])
    ax.set_ylabel("mean prior-implied p")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Prior-implied p at extreme game states")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "extreme_states.svg"))
    plt.close(fig)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
