# Do team strengths matter in an IPL chase?

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyMC](https://img.shields.io/badge/PyMC-6.4-3e5f8a)
![ArviZ](https://img.shields.io/badge/ArviZ-1.3-6a5acd)
![Data](https://img.shields.io/badge/chase%20states-22%2C381-0e7490)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

> **Short answer: in-sample, yes — out-of-sample, no.** Team effects clearly improve LOO-CV, but the pooled model wins on held-out seasons (2022–2026) and ties the Spark baseline at **AUC 0.897**. Partial pooling still earns its place: it is the only way the model can score the two test-season franchises that never appear in training.

A Bayesian hierarchical win-probability model for IPL second innings, built in PyMC. The question: does *which team* is chasing add anything beyond the match state — runs needed, balls left, wickets in hand?

## The finding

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
|---|---:|---:|---:|---:|---:|
| **M2 — crossed** | 1 | −6100 | 32.5 | 0 | 65 |
| M1 — chasing-team | 2 | −6200 | 20.3 | −140 | 64 |
| M0 — pooled | 3 | −6500 | 8.9 | −450 | 64 |

The honest conclusion: team effects are real in-sample but do not transfer across seasons — squads rebuild, and two test-season franchises never appear in training. Partial pooling still earns its place: it is the mechanism that lets the model score those unseen teams at all, by shrinking their effects to the population mean.

**Sampling was clean.** Max R-hat 1.003 (M0), 1.006 (M1, M2); minimum bulk ESS 1807 / 705 / 777; zero divergences in every model. Pareto-k diagnostics are healthy: only 1 / 1 / 9 rows have k > 0.7 (M0 / M1 / M2), and 114 / 117 / 120 rows have NaN k — near-certain outcomes whose log-likelihood is essentially constant across draws, so PSIS cannot fit a Pareto shape there.

## Models

Three logistic models on the same data, compared with LOO-CV and checked on held-out seasons:

| Model | What it is |
|---|---|
| **M0 — pooled** | One logistic regression for every team |
| **M1 — chasing-team intercept** | Each chasing franchise gets its own intercept, partially pooled toward the grand mean |
| **M2 — crossed intercepts** | Chasing *and* bowling franchise intercepts |

Priors are weakly informative (`alpha ~ Normal(0, 2)`, `beta ~ Normal(0, 1)`, team scales `~ HalfNormal(1)`). Sampling is NUTS, 4 chains, 1000 tuning + 1000 draws, seed 42.

Two franchises in the test seasons — Gujarat Titans and Lucknow Super Giants — never appear in training (both debuted in 2022). A fixed-effects model cannot score them at all; the hierarchical model shrinks their effects to the population mean. Partial pooling is the mechanism that lets the model handle unseen teams, not a flourish.

## Data

22,381 completed-over states from IPL chases (Cricsheet ball-by-ball data, 2008–2026), engineered by the author's Big Data Systems project (Spark MLlib logistic-regression baseline: test AUC 0.897 on the same split). Train = seasons up to 2021 (15,731 rows), test = 2022–2026 (6,650 rows). Only live states are kept — runs still needed, balls remaining, wickets in hand — so the model never sees a decided game.

`data/ipl_chase_states.csv` is the enriched modelling table: the BDS project's `chase_states` plus chasing/bowling franchise, with renames collapsed (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, Royal Challengers Bangalore → Royal Challengers Bengaluru, Rising Pune Supergiants → Rising Pune Supergiant).

## Run it

```bash
python -m venv pymc-venv && source pymc-venv/bin/activate
pip install pymc arviz pandas scikit-learn nbformat jupyter_client ipykernel netCDF4
python scripts/fit_models.py  # ~30 min for all three models
                              # (M0 ~5 min, M1 ~9 min, M2 ~15 min), plus
                              # a few minutes for the LOO comparison.
                              # This regenerates the traces in results/.
jupyter nbconvert --to notebook --execute ipl_bayesian_win_probability.ipynb
```

`data/ipl_chase_states.csv` is included, so start at `fit_models.py`. `scripts/prep_data.py` is only needed to regenerate that CSV from the author's Big Data Systems project tables; it is not needed to run the notebook.

The notebook loads the saved traces by default (`RUN_FITS = False`), so it skips sampling and runs in a few minutes (most of that is the LOO computation). Set `RUN_FITS = True` in the first code cell to refit all three models from scratch.

## Files

| File | What it is |
|---|---|
| `ipl_bayesian_win_probability.ipynb` | The notebook (21 cells) |
| `scripts/prep_data.py` | Builds `data/ipl_chase_states.csv` from the BDS project's processed tables |
| `scripts/fit_models.py` | Fits M0/M1/M2, saves traces to `results/`, writes `results/results.json` (LOO table, diagnostics, test metrics). Skips any model whose trace already exists |
| `scripts/build_notebook.py` | Regenerates the notebook with nbformat |
| `scripts/make_readme_charts.py` | Regenerates the charts in `assets/` from `results/results.json` |
| `results/results.json` | LOO table, diagnostics, test metrics |
| `assets/` | Charts for this README, generated from `results/results.json` |

The saved traces (`fit_M0.nc`, `fit_M1.nc`, `fit_M2.nc`) are ~1.5 GB and are not committed; run `scripts/fit_models.py` to regenerate them.

## Caveats

LOO treats rows as independent, but rows from one match share a label, so the LOO standard errors are optimistic. The held-out-season evaluation is the out-of-sample claim.

Full numbers in `results/results.json` and in the notebook.
