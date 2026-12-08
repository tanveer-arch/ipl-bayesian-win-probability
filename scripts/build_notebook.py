"""Build the PyMC IPL notebook (.ipynb) with nbformat.

The notebook is written so it can be re-run top to bottom:
- RUN_FITS = False (default): loads the saved traces (results/fit_M*.nc)
  and results.json, so it runs in seconds.
- RUN_FITS = True: refits all three models from scratch (~20 min) and
  overwrites the saved traces. The fitting code is the same logic as
  scripts/fit_models.py.

Run: python scripts/build_notebook.py
Output: notebooks/exploratory_analysis.ipynb
"""

import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(ROOT, "notebooks", "exploratory_analysis.ipynb")

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Do team strengths matter in an IPL chase? A Bayesian hierarchical win-probability model

**Question.** Ball-by-ball, a chasing side's win probability depends on the match state: runs needed, balls left, wickets in hand. But do *team strengths* add anything beyond the match state? A team that chases well should win more often than the state alone suggests — and a team that chases badly should win less often.

**Approach.** Three logistic models in PyMC, all on the same data, compared with LOO-CV and checked on held-out seasons:
- **M0 — pooled:** one logistic regression for every team.
- **M1 — chasing-team intercept:** each chasing franchise gets its own intercept, partially pooled toward the grand mean.
- **M2 — crossed intercepts:** chasing *and* bowling franchise intercepts.

**Data.** 22,381 completed-over states from IPL chases (Cricsheet ball-by-ball data, 2008–2026), engineered by the author's Big Data Systems project. Train = seasons up to 2021 (15,731 rows), test = 2022–2026 (6,650 rows) — the same split as the project's Spark logistic-regression baseline (test AUC 0.897).

**Why this matters.** Two franchises in the test seasons — Gujarat Titans and Lucknow Super Giants — never appear in training (both debuted in 2022). A fixed-effects model cannot score them at all; a hierarchical model shrinks their effects to the population mean. Partial pooling is not a flourish here, it is the mechanism that lets the model handle unseen teams.
""")

code("""
import json
import os

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve

# Set RUN_FITS = True to refit all three models from scratch (~20 min) and
# overwrite the saved traces. Default False loads the saved traces, so the
# notebook runs in seconds.
RUN_FITS = False
SEED = 42

DATA = "data/ipl_chase_states.csv"
RES = "results"
print("PyMC", pm.__version__, "| ArviZ", az.__version__)
""")

md("""
## 1. Data

The modelling table is one row per completed over of a second innings (a chase), for eligible normal matches only: the winner is one of the two teams, and DLS-shortened matches are excluded. Only *live* states are kept — runs still needed, balls remaining, wickets in hand — so the model never sees a decided game. The label is 1 when the chasing team eventually won.

Source: [Cricsheet](https://cricsheet.org) IPL ball-by-ball JSON, flattened and engineered by the author's Big Data Systems project (`src/01_parse_cricsheet.py`, `src/03_spark_features.py`). The notebook reads the enriched table built by `scripts/prep_data.py`, which adds the chasing and bowling franchise for every row.
""")

code("""
df = pd.read_csv(DATA)
print(df.shape)
print("columns:", list(df.columns))
print("\\nlabel (chasing team won):")
print(df["label"].value_counts(normalize=True).round(3))
print("\\ntrain/test split (same as the Spark baseline):")
print(df.groupby("split").size())
print("\\nseasons:", df["season_year"].min(), "-", df["season_year"].max())
print("missing values:", int(df.isna().sum().sum()))
df.head(3)
""")

md("""
## 2. Teams: renames, and two franchises the model has never seen

Franchises rename themselves: Delhi Daredevils became Delhi Capitals, Kings XI Punjab became Punjab Kings, Royal Challengers Bangalore became Bengaluru. Treating each spelling as a different team would split one franchise's history in two, so renames are collapsed to one canonical name each (the mapping lives in `scripts/prep_data.py`).

That leaves 15 franchises. Thirteen appear in training; ten in test. The two test-only franchises — Gujarat Titans and Lucknow Super Giants — are the point of the exercise: they debuted in 2022, so no training row contains them.
""")

code("""
RENAME_NOTE = (
    "Delhi Daredevils -> Delhi Capitals; Kings XI Punjab -> Punjab Kings; "
    "Royal Challengers Bangalore -> Royal Challengers Bengaluru; "
    "Rising Pune Supergiants -> Rising Pune Supergiant"
)
print(RENAME_NOTE)
train = df[df["split"] == "train"]
test = df[df["split"] == "test"]
print("\\nfranchises in train:", sorted(train["chase_fran"].unique()))
print("franchises in test: ", sorted(test["chase_fran"].unique()))
print("test-only (unseen in train):",
      sorted(set(test["chase_fran"]) - set(train["chase_fran"])))

tab = (
    train.groupby("chase_fran")["label"]
    .agg(["mean", "count"])
    .sort_values("mean")
    .rename(columns={"mean": "chase win rate", "count": "over-states"})
)
print("\\nraw chase win rate by franchise (train — mixes team strength with")
print("how hard the chases were; the model separates the two):")
print(tab.round(3))
""")

md("""
Two things to notice before modelling. First, the raw win rates spread widely — Chennai Super Kings win 66% of their chases in training, Pune Warriors 22% — so there is real between-team variation to explain (or to expose as an artefact of who faced easier targets). Second, the required run rate is extremely skewed: most chases need 7–12 runs per over, but a chase needing 100+ off the last few balls is a real match state, not a data error. Standardisation will keep it from dominating the fit.
""")

code("""
print(df[["target", "runs_needed", "balls_remaining", "wickets_in_hand",
          "crr", "rrr"]].describe().round(2))
print("\\nrrr above 30 (near-impossible chases):",
      int((df["rrr"] > 30).sum()), "rows of", len(df))
""")

md("""
## 3. Features

The Spark baseline used ten numeric features. Two are exact linear duplicates of two others (`runs_so_far = target - runs_needed`, `wickets_lost = 10 - wickets_in_hand`), so they are dropped here — duplicated predictors add nothing but collinearity. The eight kept features are standardised on the training seasons.
""")

code("""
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
mu = train[FEATURES].mean()
sd = train[FEATURES].std()
X_train = ((train[FEATURES] - mu) / sd).to_numpy()
X_test = ((test[FEATURES] - mu) / sd).to_numpy()
y_train = train["label"].to_numpy()
y_test = test["label"].to_numpy()

# Franchise indices over ALL 15 franchises. Test-only franchises have no
# training rows, so their effects are driven by the prior alone.
frans = sorted(df["chase_fran"].unique())
fidx = {f: i for i, f in enumerate(frans)}
c_train = train["chase_fran"].map(fidx).to_numpy()
c_test = test["chase_fran"].map(fidx).to_numpy()
b_train = train["bowl_fran"].map(fidx).to_numpy()
b_test = test["bowl_fran"].map(fidx).to_numpy()
print(f"{len(frans)} franchises, {X_train.shape[1]} features")
print(f"train {X_train.shape}, test {X_test.shape}")
""")

md("""
## 4. The three models

All three are Bernoulli-logit on the label. Priors are weakly informative: the intercept and slopes are `Normal(0, 2)` and `Normal(0, 1)` on the standardised scale, and each team's intercept is drawn from `Normal(0, sigma_team)` with `sigma_team ~ HalfNormal(1)`. The `HalfNormal(1)` on the team scale says, before seeing data, that a team's log-odds advantage is probably within about ±2 — large enough to matter, small enough to shrink the noisy estimates of short-lived franchises (Gujarat Lions, Kochi Tuskers) toward the mean.

The sampling is NUTS, 4 chains, 1000 tuning + 1000 draws, `target_accept = 0.9`, seed 42 — the same configuration as `scripts/fit_models.py`.
""")

code("""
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


idatas = {}
if RUN_FITS:
    for name in ("M0", "M1", "M2"):
        model = build_model(name, X_train, y_train, c_train, b_train, len(frans))
        with model:
            idatas[name] = pm.sample(
                1000, tune=1000, chains=4, target_accept=0.9,
                random_seed=SEED, progressbar=False,
                idata_kwargs={"log_likelihood": True},
            )
        idatas[name].to_netcdf(os.path.join(RES, f"fit_{name}.nc"))
        print(name, "fitted and saved")
else:
    for name in ("M0", "M1", "M2"):
        idatas[name] = az.from_netcdf(os.path.join(RES, f"fit_{name}.nc"))
    print("loaded saved traces")
""")

md("""
## 5. Diagnostics

First, did the sampler behave? R-hat near 1, no divergences, and a usable effective sample size are the minimum before any number below is believed.
""")

code("""
for name, trace in idatas.items():
    # az.rhat/az.ess return a DataTree in ArviZ 1.3.0 (no .to_array()),
    # so diagnostics come from az.summary, a plain DataFrame.
    summ = az.summary(trace, round_to=3)
    rhat_max = float(summ["r_hat"].max())
    ess_min = float(summ["ess_bulk"].min())
    n_div = int(trace.sample_stats["diverging"].to_numpy().sum())
    print(f"{name}: max R-hat {rhat_max:.3f} | min ESS {ess_min:.0f} | "
          f"divergences {n_div}")
print()
print("M2 fixed effects (posterior mean, 94% HDI):")
print(az.summary(idatas["M2"], var_names=["alpha", "beta"], round_to=3)
      .to_string())
""")

md("""
## 6. LOO comparison

`az.compare` ranks the models by expected log predictive density on the training rows. Two honest caveats belong here, not in a footnote at the end:

1. **Rows from one match share a label.** LOO treats rows as independent, so the effective sample size is overstated and the standard errors are optimistic. The LOO ranking is used for model selection among the three; the held-out-season evaluation in the next section is the out-of-sample claim.
2. **Pareto-k.** If many rows have k > 0.7, the importance-sampling approximation behind LOO is unreliable for those rows. The counts are printed below.
""")

code("""
comp = az.compare(idatas)
print(comp[["rank", "elpd", "p", "elpd_diff", "se"]].round(2)
      .to_string())
for name, trace in idatas.items():
    k = az.loo(trace).pareto_k.to_numpy()
    print(f"{name}: Pareto k > 0.7 for {int((k > 0.7).sum())} of {len(k)} "
          f"rows (max {k.max():.2f})")
""")

md("""
## 7. Held-out seasons: 2022–2026

This is the check that matters for the GSoC claim. The test rows come from seasons the models never saw, and the split is the same one the Spark logistic regression was scored on (test AUC 0.897, accuracy 0.796). Predictions use the posterior mean win probability. Gujarat Titans and Lucknow Super Giants appear here for the first time — their team effects are the prior mean, so any accuracy on their rows comes from the match state alone.
""")

code("""
def posterior_mean_p(trace, X, c_idx, b_idx):
    post = trace.posterior
    eta = (post["alpha"].to_numpy()[..., None]
           + np.einsum("...j,ij->...i", post["beta"].to_numpy(), X))
    if "eff_chase" in post:
        eta = eta + post["eff_chase"].to_numpy()[..., c_idx]
    if "eff_bowl" in post:
        eta = eta + post["eff_bowl"].to_numpy()[..., b_idx]
    return (1 / (1 + np.exp(-eta))).mean(axis=(0, 1))


test_rows = {}
for name, trace in idatas.items():
    p = posterior_mean_p(trace, X_test, c_test, b_test)
    test_rows[name] = p
    print(f"{name}: AUC {roc_auc_score(y_test, p):.3f} | "
          f"log-loss {log_loss(y_test, p):.3f} | "
          f"Brier {brier_score_loss(y_test, p):.3f}")
print("Spark logreg baseline (same split): AUC 0.897, accuracy 0.796")

fig, ax = plt.subplots(figsize=(6, 5))
for name, p in test_rows.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC on held-out seasons 2022–2026")
ax.legend()
plt.tight_layout()
plt.show()

# Calibration: binned posterior-mean probability vs observed win rate.
fig, ax = plt.subplots(figsize=(6, 5))
for name, p in test_rows.items():
    qs = np.quantile(p, np.linspace(0, 1, 11))
    centres, obs = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (p >= lo) & (p <= hi if hi == qs[-1] else p < hi)
        centres.append(p[m].mean())
        obs.append(y_test[m].mean())
    ax.plot(centres, obs, "o-", label=name)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("Mean predicted win probability")
ax.set_ylabel("Observed chase win rate")
ax.set_title("Calibration on held-out seasons 2022–2026")
ax.legend()
plt.tight_layout()
plt.show()
""")

md("""
## 8. What the team effects say

The payoff of the hierarchical model is interpretable: each franchise's intercept, after adjusting for the match state. A positive intercept means the franchise wins chases more often than the state alone predicts. The plot below uses the better of the two hierarchical models by LOO. Gujarat Titans and Lucknow Super Giants sit at zero by construction — no training data, so the posterior is the prior — which is the shrinkage story from the introduction, visible in the output.
""")

code("""
# pick the hierarchical model with the better (lower) LOO rank
hier = min(("M1", "M2"), key=lambda n: comp.loc[n, "rank"])
print(f"team effects from {hier} (better hierarchical model by LOO)")

post = idatas[hier].posterior["eff_chase"].to_numpy()  # (chain, draw, fran)
means = post.mean(axis=(0, 1))
lo, hi = np.quantile(post, [0.03, 0.97], axis=(0, 1))
order = np.argsort(means)
fig, ax = plt.subplots(figsize=(7, 6))
ax.errorbar(means[order], np.arange(len(frans)),
            xerr=[means[order] - lo[order], hi[order] - means[order]],
            fmt="o", capsize=3)
ax.set_yticks(np.arange(len(frans)))
ax.set_yticklabels([frans[i] for i in order])
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("Chasing-franchise intercept (log-odds, 94% HDI)")
ax.set_title(f"Team effects after adjusting for match state ({hier})")
plt.tight_layout()
plt.show()

for i in order:
    print(f"{frans[i]:32s} {means[i]:+.3f}  [{lo[i]:+.3f}, {hi[i]:+.3f}]")
""")

md("""
## 9. Limitations and next steps

- **Within-match correlation.** Over-states from one match share a label. LOO treats them as independent; a leave-one-match-out scheme would be the rigorous version, and it is the first thing to build next.
- **No venue effect.** The Spark baseline uses venue as a categorical feature; these models do not. Venue is a real factor in IPL chases and belongs in the next iteration, probably as a third random intercept.
- **Static team strength.** A franchise's intercept is one number for 2008–2026. Teams rebuild; a time-varying strength (e.g. a random walk by season) would be more faithful, at the cost of a bigger model.
- **No interaction with phase.** The effect of wickets in hand probably grows as balls run out; the current model is additive on the logit scale.

What this notebook establishes: a Bayesian hierarchical win-probability model on 22,381 real chase states, with honest diagnostics, LOO model comparison, and a held-out-season evaluation on the same split as the Spark baseline — including two franchises the model had never seen, handled by partial pooling rather than by failing.
""")

nb.cells = cells
with open(NB_PATH, "w") as f:
    nbf.write(nb, f)
print(f"wrote {NB_PATH}: {len(cells)} cells")
