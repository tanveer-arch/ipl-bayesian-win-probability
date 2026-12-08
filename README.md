# Do team strengths matter in an IPL chase?

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyMC](https://img.shields.io/badge/PyMC-6.4-3e5f8a)
![ArviZ](https://img.shields.io/badge/ArviZ-1.3-6a5acd)
![Data](https://img.shields.io/badge/chase%20states-22%2C381-0e7490)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

> **Short answer: in-sample, yes — out-of-sample, no.** Team effects clearly improve LOO-CV, but the pooled model wins on held-out seasons (2022–2026) and ties the Spark baseline at **AUC 0.897**. Partial pooling still earns its place: it is the only way the model can score the two test-season franchises that never appear in training.

A Bayesian hierarchical win-probability model for IPL second innings, built in PyMC. For readers new to cricket: in a limited-overs match the team batting second ("chasing") is set a target score; this project estimates, at the end of each over of the chase, the probability the chasing team eventually wins, from the match state (runs needed, balls left, wickets in hand) and the identities of the two teams.

## 1. Introduction

One row of data is one completed over of a second innings: 22,381 such states from IPL seasons 2008–2026, each labelled by whether the chasing team eventually won. The project fits three Bayesian logistic models to those states — a pooled model and two hierarchical models with team effects — and asks whether knowing *which* teams are playing adds anything beyond the match state. The answer turns out to depend on what "adds anything" means: team effects help a lot on the seasons they were estimated from, and not at all on future seasons. That disagreement, and the calibration failure that accompanies it, is the finding.

Everything in this repository is built to be checked: the package (`src/ipl_bayes/`) is the single implementation of the models, the results are stored as JSON summaries under `results/`, and the provenance record `results/results.json` is never modified. The original analysis notebook is preserved as `notebooks/exploratory_analysis.ipynb`.

## 2. Research question

Does *which team* is chasing (and bowling) add predictive value beyond the match state — runs needed, balls left, wickets in hand, run rates, toss, first-innings wickets?

The question matters because the naive answer is "obviously yes": some teams are better than others. But team identity is only useful if the advantage persists. Squads rebuild every year, two franchises in the test window did not exist in the training window, and a team effect estimated mostly from the 2010s may be stale by 2022. The project tests persistence directly by splitting on season: train on 2008–2021, test on 2022–2026.

## 3. Main findings

**Out of sample (held-out seasons 2022–2026, 6,650 rows), the pooled model wins.**

![Test AUC by model](assets/test-auc.svg)

| Model | AUC | Log-loss | Brier |
|---|---:|---:|---:|
| **M0 — pooled** | **0.897** | **0.413** | **0.135** |
| M1 — chasing-team intercept | 0.891 | 0.426 | 0.140 |
| M2 — crossed intercepts | 0.886 | 0.438 | 0.144 |
| Spark logistic-regression baseline | 0.897 | — | — |

**In-sample (LOO-CV on the 15,731 training rows), team effects clearly help.**

![LOO elpd by model](assets/loo-elpd.svg)

| Model | Rank | elpd_loo | p_loo | elpd_diff | SE |
|---|---:|---:|---:|---:|---:|---:|
| **M2 — crossed** | 1 | −6100 | 32.5 | 0 | 65 |
| M1 — chasing-team | 2 | −6200 | 20.3 | −140 | 64 |
| M0 — pooled | 3 | −6500 | 8.9 | −450 | 64 |

Three further findings qualify the headline:

- **The models under-predict chasing wins on recent seasons.** On the test seasons the observed win rate is 0.508 but the mean predicted probability is only 0.452 (M0), 0.448 (M1), 0.444 (M2) — a gap of 5–6 points on average and about 10 points for genuinely balanced games (test ECE 0.056 / 0.060 / 0.065). The models rank chases well but their absolute probabilities should not be quoted without that caveat.
- **The hierarchy is honest about uncertainty the pooled model ignores.** Mean 95% credible-interval width on test probabilities is 0.036 for M0 but 0.131 for M1 and 0.210 for M2 — and for the two unseen franchises the honest interval is three times wider than the population-mean interval (0.45 vs 0.13 under M1).
- **A temporal team-strength model (M3) does not rescue the idea.** Letting team effects follow a random walk over seasons performs worse on the test seasons (AUC 0.835) with poor diagnostics, and is reported as a cautionary result.

The honest conclusion: team effects are real in-sample but do not transfer across seasons. Partial pooling still earns its place as the mechanism that lets the model score unseen teams at all, by shrinking their effects to the population mean.

## 4. Architecture

```
.
├── README.md
├── pyproject.toml                  # src-layout package, pinned pymc==6.4.0 / arviz==1.3.0
├── data/
│   ├── ipl_chase_states.csv        # the modelling table (22,381 rows, canonical artefact)
│   └── README.md                   # column docs + provenance + prep-script warning
├── src/ipl_bayes/
│   ├── config.py                   # features, seed (42), split rule, sampling config
│   ├── data.py                     # load + strict validation, train/test split, franchise index
│   ├── preprocessing.py            # train-only standardisation
│   ├── features.py                 # feature documentation, dropped duplicates
│   ├── models/
│   │   ├── pooled.py               # M0
│   │   ├── hierarchical.py         # M1 (crossed=False) / M2 (crossed=True)
│   │   └── dynamic.py              # M3 temporal random walk + extrapolation
│   ├── inference.py                # NUTS sampling, trace loading, posterior predictions
│   ├── diagnostics.py              # R-hat / ESS / divergences, Pareto-k, LOO comparison
│   ├── evaluation.py               # AUC / log-loss / Brier / accuracy / ECE + CV fold generators
│   ├── posterior_predictive.py     # prior + posterior predictive checks, uncertainty outputs
│   └── visualization.py            # thin ArviZ / matplotlib wrappers (no new statistics)
├── scripts/
│   ├── fit_models.py               # fit M0/M1/M2, write results/results.json
│   ├── run_cv.py / summarize_cv.py # match-grouped, forward-chaining, leave-one-season-out CV
│   ├── run_sensitivity.py          # prior sensitivity refits
│   ├── run_m3.py                   # temporal model fit
│   ├── run_prior_predictive.py / run_ppc.py
│   ├── analysis_calibration.py / compare_loo.py
│   └── prep_data.py                # rebuild the modelling CSV (--bds-dir / --out)
├── examples/                       # 01–06, progressive, inexpensive (see §12)
├── docs/
│   ├── audit.md                    # implementation audit (foundation of this transformation)
│   ├── methodology.md              # the 10 design questions, with math
│   ├── model_assumptions.md        # every assumption, tested vs limitation
│   ├── validation.md               # holdout, CV, LOO-vs-test, calibration, Pareto-k
│   └── reproducibility.md          # environment, seeds, regeneration, gaps
├── notebooks/exploratory_analysis.ipynb   # original analysis notebook (provenance record)
├── tests/                          # pytest, synthetic data only, no full NUTS fits
├── results/
│   ├── results.json                # PROVENANCE — never modified
│   ├── fit_M{0,1,2}.nc             # saved traces, ~1.5 GB, gitignored (see §14)
│   ├── diagnostics/                # calibration, ROC, LOO comparison, metrics JSON
│   ├── cv/                         # per-fold JSONs + summary (31 of 31 fits complete)
│   ├── sensitivity/                # prior sensitivity refits
│   ├── prior_predictive/           # prior predictive summaries + figures
│   ├── posterior_predictive/       # posterior predictive summaries + figures
│   └── m3_fit_summary.json         # M3 (trace not saved)
└── assets/                         # README charts, generated from results/results.json
```

## 5. Bayesian model descriptions

All three main models are Bernoulli-logit models on the same 8 standardised features (`target`, `balls_remaining`, `runs_needed`, `crr`, `rrr`, `wickets_in_hand`, `toss_win`, `inn1_wickets`). For row `i` with label `y_i ∈ {0, 1}` (1 = chasing team eventually won):

| Model | Linear predictor | What it is |
|---|---|---|
| **M0 pooled** | `logit(p_i) = α + β · x_i` | One logistic regression for every team |
| **M1 chasing-team** | `logit(p_i) = α + β · x_i + eff_chase[c_i]` | Each chasing franchise gets its own intercept, partially pooled toward the population mean |
| **M2 crossed** | `logit(p_i) = α + β · x_i + eff_chase[c_i] + eff_bowl[b_i]` | Chasing *and* bowling franchise intercepts |

`c_i` / `b_i` are the chasing / bowling franchise indices (15 franchises over train + test). Sampling is NUTS, 4 chains, 1000 tune + 1000 draws, `target_accept=0.9`, seed 42, with the log-likelihood stored so LOO is computable afterwards.

**M3 (temporal, experimental).** A fourth model lets the chasing-team effect follow a Gaussian random walk over seasons: `eff[f, s] = eff[f, s−1] + ε`, `ε ~ Normal(0, σ_walk)`. Test seasons are extrapolated forward from 2021, so the predictive variance grows with distance from the training window. M3 is reported as a cautionary result: R-hat max 1.0129, minimum bulk ESS 317, test AUC 0.835, log-loss 0.500, Brier 0.169 — worse than every static model — and its trace was not saved.

## 6. Prior specifications

```
α ~ Normal(0, 2)
β_j ~ Normal(0, 1)            per feature
σ_chase ~ HalfNormal(1)       (M1, M2)
σ_bowl ~ HalfNormal(1)        (M2 only)
eff_chase[f] ~ Normal(0, σ_chase)
eff_bowl[f] ~ Normal(0, σ_bowl)
```

These were chosen as "weakly informative" before any prior predictive check existed — and the checks show the label was wrong. The priors imply a much wider distribution of win probabilities than the name suggests: about 8–10% of implied probabilities fall below 0.01 and about 9–11% above 0.99, and a single prior draw can imply a mean win proportion anywhere from roughly 0.12 to 0.87 (M0). The fitted `σ_chase` posterior mean is about 0.88. The posterior is nevertheless insensitive to the prior scales (maximum test-AUC spread 0.0006 across `β` scales 1/2/3 and 0.0002 across `σ` scales 0.5/1/2; model ordering M0 > M1 > M2 holds in every variant), so the conclusions do not hinge on the choice — but the priors should be described as *wide*, not weakly informative. Full detail: `docs/methodology.md` §4 and `results/prior_predictive/`.

## 7. Data provenance

Source: **Cricsheet** IPL ball-by-ball data (https://cricsheet.org), flattened and engineered by the author's Big Data Systems project ("Live IPL Win-Probability Engine"), which produced one row per completed over of each second innings (live states only — runs still needed, balls remaining, wickets in hand — so the model never sees a decided game). `scripts/prep_data.py` merged those tables, added canonical franchise columns and the season-based split to produce the committed CSV.

`data/ipl_chase_states.csv` — 22,381 rows × 20 columns, 0 nulls, seasons 2008–2026. Label mean 0.5311 (chasing team won). Train = seasons ≤ 2021: 15,731 rows. Test = seasons ≥ 2022: 6,650 rows. 1,192 unique matches (mean 18.78 rows per match). 15 franchises after renames (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, Royal Challengers Bangalore → Royal Challengers Bengaluru, Rising Pune Supergiants → Rising Pune Supergiant); 13 in train, 10 in test. Test-only: Gujarat Titans, Lucknow Super Giants (both debuted 2022).

**`scripts/prep_data.py` takes `--bds-dir` / `--out` arguments** (or the `IPL_BDS_DIR` environment variable) and defaults its output to the repo's `data/ipl_chase_states.csv`, so the script runs on any machine. Its BDS input tables are not in this repository, so the committed CSV is the canonical artefact: everything in this repository reads it directly, and `load_chase_states` validates its schema strictly (fail loudly, never silently drop rows). See `data/README.md` and `docs/reproducibility.md`.

## 8. Methodology

The design, in one paragraph per decision (full version with math: `docs/methodology.md`):

- **Logistic regression** because the outcome is binary and the coefficients are interpretable as log-odds changes; the cost is additivity on the logit scale, with no interactions.
- **Partial pooling** because 15 franchises with ~1,000 rows each (and two with none) sit between "ignore teams" and "a free intercept per team": the data learn the shrinkage through `σ_chase`.
- **Hierarchical team effects** because the hierarchy learns *how much* teams differ and propagates that uncertainty into predictions — including for franchises never seen in training.
- **Season-based validation** because cricket changes: a random split would leak matches and would evaluate team effects on the seasons they were estimated from.
- **Match-level dependence handled in validation, not in the likelihood**: rows of a match share a label, so CV is match-grouped and LOO standard errors are reported as optimistic.
- **AUC plus log-loss, Brier, accuracy and ECE**, because AUC measures ranking only; a model can rank perfectly and still report meaningless probabilities.
- **Calibration checked explicitly**, because the test-season probabilities are systematically too low (see §3) — a failure AUC cannot see.
- **Posterior uncertainty reported as intervals**, distinguishing uncertainty about the probability from uncertainty about the outcome itself.
- **Unseen franchises handled in three explicit modes** — population (effect 0), new (fresh draw from `Normal(0, σ)`), conditional (the trace's own, prior-driven draws) — never silently treated as observed teams.

## 9. Validation methodology

The headline evaluation is the **season holdout** (train ≤2021, test ≥2022): M0 test AUC 0.897, M1 0.891, M2 0.886. Three further evaluations check the ranking:

- **Match-grouped 5-fold CV** (GroupKFold on `match_id`, train seasons only; 15/15 fits complete): mean AUC M0 0.884 ± 0.017, M1 0.888 ± 0.019, M2 0.880 ± 0.021. Inside the training window the hierarchy helps — M1 is best on AUC, log-loss and Brier.
- **Forward-chaining CV** (train ≤2018 → test 2019, ≤2019 → 2020, ≤2020 → 2021; 6/6 fits complete, M0 and M2): mean AUC M0 0.885, M2 0.879; M2's calibration is worse in every fold. The transport failure appears before 2022. No M1 forward fits were run.
- **Leave-one-season-out** over 2022–2026: **10 of 10 fits complete** — mean AUC M0 0.901, M2 0.894; per-season AUCs span 0.838 (2023, hardest) to 0.952 (2026, easiest on AUC but worst-calibrated, ECE 0.144/0.148). Season heterogeneity is real; M0 beats M2 on every mean metric, as on the headline holdout. A season-heterogeneity check, not a forecasting evaluation (training contains seasons after the held-out one). No M1 LOSO fits exist.
- **LOO-CV** on the training rows ranks the models the other way (M2 −6100, M1 −6200, M0 −6500 elpd). Both computations are correct; they answer different questions, and the season holdout is the headline because it tests future seasons. Full discussion, including the calibration findings and the `az.loo`-vs-`az.compare` Pareto-k discrepancy (direct `az.loo` gives k>0.7 counts 1/2/5 and unrounded elpd −6535/−6221/−6080; `results.json` values are canonical), is in `docs/validation.md`.

## 10. Diagnostics

| Model | R-hat max | ESS bulk min | ESS tail min | Divergences |
|---|---|---|---|---|
| M0 | 1.003 | 1807 | 2049 | 0 |
| M1 | 1.006 | 705 | 930 | 0 |
| M2 | 1.006 | 777 | 1195 | 0 |

No divergences, R-hat ≤ 1.006: the sampler is healthy in all three models. The lowest ESS values sit on the team effects and `α` — expected, since team effects are weakly identified by ~1,000 rows per franchise. Pareto-k: only 1 / 1 / 9 rows have k > 0.7 (M0 / M1 / M2), and 114 / 117 / 120 rows have NaN k — near-certain outcomes whose log-likelihood is essentially constant across draws, so PSIS cannot fit a Pareto shape there (benign). Caveat: row-wise LOO treats the ~19 rows of a match as independent, so its standard errors (≈64 elpd units) are optimistic; the elpd gaps (140, 450) are large enough that the ranking survives. Detail: `results/diagnostics/diagnostics_M0M1M2.md`.

## 11. Installation

```bash
git clone https://github.com/tanveer-arch/ipl-bayesian-win-probability.git
cd ipl-bayesian-win-probability
python -m venv pymc-venv
source pymc-venv/bin/activate
pip install -e .            # installs ipl_bayes + pinned deps (pymc==6.4.0, arviz==1.3.0)
pip install -e ".[dev]"     # adds pytest + ruff
```

Python ≥ 3.11 (verified with 3.12.3). A clean clone does **not** contain the fitted traces (~1.5 GB, gitignored) — see §14 for how to regenerate them. The examples run without traces where possible and skip trace-dependent sections with a clear message when they are absent.

## 12. Usage

Fit all three models (about 30 minutes; skips models whose trace already exists):

```bash
python scripts/fit_models.py
```

Run the worked examples in order — each explains the question, the math, why PyMC, the implementation, sampling, diagnostics and interpretation, and each runs in minutes at most (tiny synthetic fits, or the saved traces):

```bash
python examples/01_pooled_model.py            # M0 on synthetic data
python examples/02_hierarchical_model.py      # M1, partial pooling (+ real M1 trace if present)
python examples/03_prior_predictive_checks.py # what the priors imply
python examples/04_posterior_predictive_checks.py  # can the fitted model reproduce the data?
python examples/05_model_comparison.py        # LOO vs held-out test seasons
python examples/06_uncertainty_analysis.py    # credible intervals, unseen franchises
```

Use the package directly:

```python
from ipl_bayes import load_chase_states, split_train_test, standardize
from ipl_bayes import build_pooled, build_hierarchical, sample_model
from ipl_bayes import load_trace, predict_probability_draws, prediction_summary
from ipl_bayes.config import FEATURES

df = load_chase_states("data/ipl_chase_states.csv")
train, test = split_train_test(df)
X_train, X_test, mu, sd = standardize(train, test, FEATURES)

model = build_hierarchical(
    X_train, train["label"].to_numpy(), chase_idx, bowl_idx, n_fran=15, crossed=False
)
trace = sample_model(model)  # 1000 tune + 1000 draws, 4 chains, seed 42
p_draws = predict_probability_draws(
    trace, X_test, chase_idx_test, bowl_idx_test, team_mode="posterior"
)
summary = prediction_summary(p_draws)  # mean, median, 50/90/95% credible intervals
```

(`chase_idx` / `bowl_idx` come from `ipl_bayes.data.franchise_index(df)`; see `examples/02_hierarchical_model.py` for the full pattern.)

## 13. Testing

```bash
pip install -e ".[dev]"
pytest                # unit + integration tests
pytest -m "not slow"  # the CI subset
ruff check . && ruff format --check .
```

Tests use synthetic data only. No full NUTS fit runs in the test suite: unit tests cover schema validation, standardisation, model construction, indexing, unseen-team handling, metric calculations and prediction shapes; integration tests fit tiny models at draws=50, tune=50, chains=2. CI (`.github/workflows/ci.yml`) runs install, ruff and `pytest -m "not slow"`.

## 14. Reproducibility

- **Versions:** Python 3.12.3, PyMC 6.4.0, ArviZ 1.3.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2. Pinned in `pyproject.toml`.
- **Seeds:** 42 everywhere (the `SEED` constant in `ipl_bayes.config`).
- **Sampling:** full fits 4 chains × 1000 tune + 1000 draws, `target_accept=0.9`; CV/sensitivity/M3 refits 500 + 500.
- **Regeneration:** `python scripts/fit_models.py` (~30 min) rebuilds the traces and `results/results.json`. CV, sensitivity, M3, prior and posterior predictive scripts are separate, each logging its config in its output JSON.
- **Traces are gitignored** (`results/*.nc`, ~1.5 GB) because they are outputs, not inputs: the committed CSV, the package code and the seed regenerate them. What is committed instead is everything needed to check the outputs — `results/results.json` (never modified) plus the per-analysis JSON summaries.
- **Not reproducible:** regenerating the CSV without the BDS input tables (not in this repo); bit-for-bit sampler output across machines (expect metric agreement to ~1e-3); M3's numbers from a stored trace (the M3 trace was not saved). Full detail: `docs/reproducibility.md`.

## 15. Limitations

- **Static team effects.** The models assume one intercept per franchise for 2008–2026. The results show this does not transport across seasons; the temporal alternative tried (M3) performs worse. The right time structure is unresolved.
- **Venue omitted.** The Spark baseline used venue; these models do not. Ground effects (boundaries, dew, pitch) are a real omission.
- **Additive on the logit scale.** No interactions. Posterior predictive checks show systematic misfits by game situation (8 wickets in hand over-predicted; 0–20 and 150+ runs needed under-predicted) that coefficient changes cannot fix.
- **Rows treated as independent in the likelihood.** Rows of a match share a label; the effective sample size is closer to 1,192 matches than 22,381 rows. LOO standard errors are optimistic.
- **`rrr` untransformed.** The required run rate is extremely skewed (max 792); standardising it without transformation lets outliers stretch the scale, and `β_rrr` (≈ −6.9 to −7.9 depending on the prior) is partly a prior artefact.
- **Calibration.** Test-season probabilities are systematically too low by ~5–6 points on average (up to ~10 for balanced games). Do not quote absolute probabilities without that caveat.
- **Coefficients are not causal.** The features are algebraically linked, so `β` values are conditional associations, not causal effects.
- **M3 is not reliable** (R-hat max 1.0129, minimum bulk ESS 317, trace not saved) and **LOSO has no M1 fits**, so the LOSO comparison covers M0 vs M2 only.
- **Prior predictive checks were retrospective.** The priors are wide, not weakly informative; the description should not be repeated.

Every assumption, with whether it is tested or a limitation: `docs/model_assumptions.md`.

## 16. Future work

- **Venue effect.** Add venue as a partially pooled effect (grounds differ in boundaries, dew and pitch) and test whether it closes any of the gap to the Spark baseline, which used it.
- **Interactions and non-linearity.** Add wickets × runs-needed interactions, or a non-linear term in `rrr` (log / winsorised), targeting the posterior predictive misfits by game situation.
- **M3 follow-up.** The random-walk idea is not dead — the implementation is what failed. Options: a tighter `σ_walk` prior (the fitted walk scale of 1.37 is implausibly large), partial pooling of the walk across franchises, a mean-reverting (AR(1)) rather than random-walk evolution, or a bowling-side walk. Any retry needs a saved trace and a full diagnostic report before its test metrics are quoted.
- **Match-level structure.** A match random effect (or match-grouped likelihood / leave-one-match-out LOO) to handle the within-match correlation honestly instead of only in validation.
- **Recalibration.** Fit a calibration correction (intercept shift or Platt scaling) on pre-2022 seasons only and validate it on the holdout — never fitted on the test seasons themselves.
- **Complete the CV programme.** LOSO is now 10/10 complete (31 of 31 fits); the remaining gap is the missing M1 forward-chaining and M1 LOSO fits, so the model comparison covers all three models across every scheme.
