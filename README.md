# Do team strengths matter in an IPL chase?

A Bayesian hierarchical win-probability model for IPL second innings, built
in PyMC. The question: does *which team* is chasing add anything beyond the
match state (runs needed, balls left, wickets in hand)?

## Models

Three logistic models on the same data, compared with LOO-CV and checked on
held-out seasons (2022–2026):

- **M0 — pooled:** one logistic regression for every team.
- **M1 — chasing-team intercept:** each chasing franchise gets its own
  intercept, partially pooled toward the grand mean.
- **M2 — crossed intercepts:** chasing *and* bowling franchise intercepts.

Priors are weakly informative (`alpha ~ Normal(0, 2)`, `beta ~ Normal(0, 1)`,
team scales `~ HalfNormal(1)`). Sampling is NUTS, 4 chains, 1000 tuning +
1000 draws, seed 42.

Two franchises in the test seasons — Gujarat Titans and Lucknow Super
Giants — never appear in training (both debuted in 2022). A fixed-effects
model cannot score them at all; the hierarchical model shrinks their
effects to the population mean. Partial pooling is the mechanism that lets
the model handle unseen teams, not a flourish.

## Data

22,381 completed-over states from IPL chases (Cricsheet ball-by-ball data,
2008–2026), engineered by the author's Big Data Systems project (Spark
MLlib logistic-regression baseline: test AUC 0.897 on the same split).
Train = seasons up to 2021 (15,731 rows), test = 2022–2026 (6,650 rows).
Only live states are kept — runs still needed, balls remaining, wickets in
hand — so the model never sees a decided game.

`data/ipl_chase_states.csv` is the enriched modelling table: the BDS
project's `chase_states` plus chasing/bowling franchise, with renames
collapsed (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab
Kings, Royal Challengers Bangalore → Royal Challengers Bengaluru, Rising
Pune Supergiants → Rising Pune Supergiant).

## Files

- `ipl_bayesian_win_probability.ipynb` — the notebook (21 cells).
- `scripts/prep_data.py` — builds `data/ipl_chase_states.csv` from the BDS
  project's processed tables.
- `scripts/fit_models.py` — fits M0/M1/M2, saves traces to `results/`,
  writes `results/results.json` (LOO table, diagnostics, test metrics).
  Skips any model whose trace already exists.
- `scripts/build_notebook.py` — regenerates the notebook with nbformat.
- `results/` — `results.json` (LOO table, diagnostics, test metrics).
  The saved traces (`fit_M0.nc`, `fit_M1.nc`, `fit_M2.nc`) are ~1.5 GB
  and are not committed; run `scripts/fit_models.py` to regenerate them.

## Run it

```bash
python -m venv pymc-venv && source pymc-venv/bin/activate
pip install pymc arviz pandas scikit-learn nbformat jupyter_client ipykernel netCDF4
python scripts/fit_models.py  # ~30 min for all three models on this VM
                              # (M0 ~5 min, M1 ~9 min, M2 ~15 min), plus
                              # a few minutes for the LOO comparison.
                              # This regenerates the traces in results/.
jupyter nbconvert --to notebook --execute ipl_bayesian_win_probability.ipynb
```

`data/ipl_chase_states.csv` is included, so start at `fit_models.py`.
`scripts/prep_data.py` is only needed to regenerate that CSV from the
author's Big Data Systems project tables; it is not needed to run the
notebook.

The notebook loads the saved traces by default (`RUN_FITS = False`), so it
skips sampling and runs in a few minutes (most of that is the LOO
computation). Set `RUN_FITS = True` in the first code cell to refit all
three models from scratch.

## Results

Full numbers in `results/results.json` and in the notebook.

**Sampling was clean.** Max R-hat 1.003 (M0), 1.006 (M1, M2); minimum bulk
ESS 1807 / 705 / 777; zero divergences in every model.

**In-sample (LOO-CV on the 15,731 training rows), team effects clearly
help.** M2 ranks first (elpd ≈ −6100), M1 second (≈ −6200, diff −140,
SE 16), M0 last (≈ −6500, diff −450, SE 29). Pareto-k diagnostics are
healthy: only 1 / 1 / 9 rows have k > 0.7 (M0 / M1 / M2), and 114 / 117 /
120 rows have NaN k — near-certain outcomes whose log-likelihood is
essentially constant across draws, so PSIS cannot fit a Pareto shape
there.

**Out of sample (held-out seasons 2022–2026, 6,650 rows), the pooled
model wins.** M0: AUC 0.897, log-loss 0.413, Brier 0.135. M1: 0.891 /
0.426 / 0.140. M2: 0.886 / 0.438 / 0.144. The pooled model ties the
Spark logistic-regression baseline (test AUC 0.897) on the same split.

The honest conclusion: team effects are real in-sample but do not
transfer across seasons — squads rebuild, and two test-season franchises
never appear in training. Partial pooling still earns its place: it is
the mechanism that lets the model score those unseen teams at all, by
shrinking their effects to the population mean.

Caveat: LOO treats rows as independent, but rows from one match share a
label, so the LOO standard errors are optimistic. The held-out-season
evaluation is the out-of-sample claim.
