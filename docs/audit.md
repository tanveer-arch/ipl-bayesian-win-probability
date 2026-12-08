# Implementation audit — ipl-bayesian-win-probability

Date: 2026-12-08. Auditor: coordinator subagent (working tree:
`/home/hatch/workspace/pymc-ipl-notebook-publish/`, published at
`tanveer-arch/ipl-bayesian-win-probability`, head `f8876a1e`).
Original working folder with the 1.5 GB traces:
`/home/hatch/workspace/pymc-ipl-notebook/` (do not modify; read traces only).

This audit is the foundation for the transformation into a rigorous,
reproducible Bayesian modelling project. Nothing in `results/results.json`
may be modified — it is the provenance record of the original fits.

## 1. Inventory of the existing repository

| File | Size | Role |
|---|---|---|
| `README.md` | 6.2 KB | Redesigned 2026-12-08: badges, answer up front, result tables, 2 charts |
| `ipl_bayesian_win_probability.ipynb` | 240 KB | 21 cells, executed, 0 errors. The original analysis notebook |
| `scripts/fit_models.py` | 7.1 KB | Fit M0/M1/M2, diagnostics, LOO, test metrics, writes `results.json` |
| `scripts/prep_data.py` | 3.0 KB | Builds the enriched CSV from BDS project tables |
| `scripts/build_notebook.py` | 16.6 KB | Regenerates the notebook with nbformat |
| `scripts/make_readme_charts.py` | 2.8 KB | Regenerates README charts from `results.json` |
| `data/ipl_chase_states.csv` | 3.9 MB | 22,381 rows × 20 cols, the modelling table (committed) |
| `results/results.json` | 2.6 KB | **Provenance record — DO NOT MODIFY** |
| `assets/test-auc.svg`, `assets/loo-elpd.svg` | ~8 KB each | README charts, generated from `results.json` |
| `.gitignore` | 52 B | `results/*.nc`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc` |
| `LICENSE` | 1.1 KB | MIT, copyright 2026 Tanveer Rajput |

No `pyproject.toml`, no package, no tests, no CI, no `CITATION.cff`,
no `CONTRIBUTING.md`, no docs/.

## 2. Verified facts

**Environment** (venv `/home/hatch/workspace/pymc-venv`): Python 3.12.3,
PyMC 6.4.0, ArviZ 1.3.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1,
matplotlib 3.11.2, netCDF4. Disk: 125 GB free.

**Data** (`data/ipl_chase_states.csv`): 22,381 rows, 20 columns, 0 nulls.
Label mean 0.5311 (chasing team won). Seasons 2008–2026 (19).
Train = seasons ≤ 2021: 15,731 rows. Test = seasons ≥ 2022: 6,650 rows.
1,192 unique matches; mean 18.78 rows/match, max 20.
15 franchises after renames; 13 in train, 10 in test; test-only:
Gujarat Titans, Lucknow Super Giants.
`rrr` max 792.0; 253 rows have `rrr > 100`.

**Original fits** (`/home/hatch/workspace/pymc-ipl-notebook/results/`):
`fit_M0.nc` (505 MB), `fit_M1.nc` (505 MB), `fit_M2.nc` (506 MB).
NUTS, 4 chains, 1000 tune + 1000 draws, `target_accept=0.9`, seed 42,
`idata_kwargs={"log_likelihood": True}`.

**Verified original results** (`results/results.json`):

| Model | Test AUC | Test log-loss | Test Brier | LOO elpd | LOO rank |
|---|---|---|---|---|---|
| M0 pooled | 0.897 | 0.413 | 0.135 | −6500 | 2 |
| M1 chasing-team | 0.891 | 0.426 | 0.140 | −6200 | 1 |
| M2 crossed | 0.886 | 0.438 | 0.144 | −6100 | 0 |

R-hat max 1.003 / 1.006 / 1.006; min bulk ESS 1807 / 705 / 777;
0 divergences in every model. Pareto-k: k>0.7 counts 1 / 1 / 9;
NaN k counts 114 / 117 / 120 (log-likelihood constant across draws for
near-certain outcomes — PSIS cannot fit a Pareto shape there).

**Notebook**: 21 cells, 0 code-cell errors. Structure: data → teams →
features → models → diagnostics → LOO → held-out → team effects →
limitations. It already contains a decile-binned calibration plot and a
ROC plot (as inline code, not as reusable functions, and with no
calibration-error number). Its LOO cell uses `k.max()` on Pareto-k values
that include NaN (returns NaN — the `fit_models.py` version correctly uses
the finite max).

## 3. Every assumption in the current implementation

### Data and design
1. One row = one completed over of a second innings (a chase).
   Rows from the same match share the eventual label and are strongly
   correlated (~19 rows per match, 1,192 matches).
2. Only *live* states are kept (runs still needed, balls remaining,
   wickets in hand); decided games and DLS-shortened matches were excluded
   upstream in the BDS project, not re-verified here.
3. Label = 1 if the chasing team eventually won; the same label is
   attached to every over-state of a match.
4. Train/test split is by season (≤2021 / ≥2022), identical to the Spark
   logistic-regression baseline, so the baseline comparison is apples to
   apples.
5. Venue is omitted (documented limitation); the Spark baseline used it.
6. `toss_win` is a binary feature; no interaction terms; the model is
   additive on the logit scale.

### Features
7. Eight numeric features, standardised using **train** mean/sd only:
   `target, balls_remaining, runs_needed, crr, rrr, wickets_in_hand,
   toss_win, inn1_wickets`.
8. `runs_so_far` and `wickets_lost` are dropped as exact linear
   duplicates (`runs_so_far = target − runs_needed`,
   `wickets_lost = 10 − wickets_in_hand`).
9. `rrr` is extremely skewed (max 792) and is standardised with mean/sd
   with no transformation — outliers stretch the standardised scale.
10. Features are mutually related (`crr`, `rrr`, `target`,
    `balls_remaining`, `runs_needed` are algebraically linked), so
    individual `beta` coefficients are conditional associations, not
    causal effects.

### Teams
11. Four franchise renames are collapsed to one canonical name each
    (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings,
    Royal Challengers Bangalore → Royal Challengers Bengaluru,
    Rising Pune Supergiants → Rising Pune Supergiant).
12. Team effects are **static**: one intercept per franchise for
    2008–2026. No temporal structure.
13. Test-only franchises (Gujarat Titans, Lucknow Super Giants) have no
    training rows; their effects are prior-driven (posterior = prior) and
    predictions for them use the population mean. This is partial pooling
    working as designed, not a bug.
14. Franchise indices run over all 15 franchises (train + test), so the
    model dimension is fixed at 15.

### Priors and sampling
15. `alpha ~ Normal(0, 2)`, `beta ~ Normal(0, 1)` per feature,
    `sigma_chase ~ HalfNormal(1)`, `sigma_bowl ~ HalfNormal(1)`,
    `eff ~ Normal(0, sigma)`. No prior predictive check was performed;
    these scales were chosen as "weakly informative" without evidence.
16. NUTS, 4 chains, 1000 tune + 1000 draws, `target_accept=0.9`,
    seed 42. `log_likelihood=True` so LOO is computable.

### Evaluation
17. Row-wise LOO (`az.compare`) treats rows as independent — the
    effective sample size is overstated and LOO standard errors are
    optimistic. The README and notebook state this honestly.
18. Test metrics use the **posterior-mean probability** (one point
    summary). No credible intervals, no calibration-error number, no
    accuracy at a documented threshold.
19. No match-grouped, season-based, or forward-chaining validation
    exists yet. A random row split would leak (same match in train and
    test) and must never be used without addressing it.

### Reproducibility (gaps — the main ones)
20. `scripts/prep_data.py` has **hardcoded absolute paths**
    (`/home/hatch/workspace/bds-ipl/...`, output to the *original* folder
    `/home/hatch/workspace/pymc-ipl-notebook/...`). As shipped in the
    publish folder it cannot regenerate the CSV on another machine. The
    CSV is committed, so prep is optional — but the script is broken
    as shipped.
21. `scripts/build_notebook.py` has a hardcoded absolute `NB_PATH`
    pointing at the *original* folder, not the publish folder.
22. The notebook loads traces from `results/fit_M*.nc` by default
    (`RUN_FITS=False`), but the traces are **not in the publish folder**
    (only in the original folder). A clean clone cannot execute the
    notebook without first running `fit_models.py` (~30 min) or copying
    the traces in.
23. `fit_models.py` uses repo-relative paths (good) but the notebook and
    `fit_models.py` **duplicate** `build_model` and the
    posterior-mean-probability code inline — the same math in two places,
    able to drift apart.
24. No dependency pinning in-repo: the README install command lists
    package names without versions.
25. `results.json` is written by `fit_models.py` with no provenance
    stamp (no versions, no seed, no sampling config recorded in the file).

## 4. What will change (transformation plan)

### Package (src-layout, `pyproject.toml`)
- `src/ipl_bayes/`: `config`, `data`, `preprocessing`, `features`,
  `models/{pooled,hierarchical,dynamic}`, `inference`, `diagnostics`,
  `posterior_predictive`, `evaluation`, `visualization`.
- `pyproject.toml`: setuptools src-layout, `requires-python >=3.11`,
  pinned `pymc==6.4.0`, `arviz==1.3.0`, lower-bounded numpy/pandas/
  scikit-learn/matplotlib; `[project.optional-dependencies] test`
  (pytest) and `dev` (ruff). No dependency without a reason recorded.
- Move the original notebook to `notebooks/exploratory_analysis.ipynb`
  with **path fixes only** (`../data`, `../results`); it is a provenance
  record, not to be rewritten.
- `data/README.md` documents provenance and the prep script's limits.
- `CITATION.cff`, `CONTRIBUTING.md`, `.gitignore` extended
  (`results/*.nc` kept; add `results/sensitivity/*.nc` if used,
  `__pycache__/`, `.pytest_cache/`, `*.egg-info/`, `build/`, `dist/`).

### API contract (all subagents MUST follow this — it is the integration seam)

```python
# config.py
FEATURES: list[str]          # the 8 features, in the original order
SEED: int = 42
TRAIN_MAX_SEASON: int = 2021
SAMPLING: dict               # draws=1000, tune=1000, chains=4, target_accept=0.9
FRANCHISE_RENAMES: dict[str, str]
N_CHAINS, N_DRAWS, N_TUNE, TARGET_ACCEPT

# data.py
load_chase_states(path) -> pd.DataFrame   # validates schema (see below)
split_train_test(df) -> tuple[pd.DataFrame, pd.DataFrame]
franchise_index(df) -> tuple[np.ndarray, np.ndarray, list[str]]
#   returns (chase_idx, bowl_idx, franchises) over ALL 15 franchises

# preprocessing.py
standardize(train, test, features) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]
#   mu/sd from train only; raises on zero-variance or missing values

# models/pooled.py
build_pooled(X, y, *, alpha_sd=2.0, beta_sd=1.0) -> pm.Model
# models/hierarchical.py
build_hierarchical(X, y, chase_idx, bowl_idx, n_fran, *, crossed: bool,
                   alpha_sd=2.0, beta_sd=1.0, sigma_sd=1.0) -> pm.Model
#   crossed=False -> M1, crossed=True -> M2. Use coords {"franchise": frans}
#   and dims so InferenceData is labelled. Variable names MUST stay:
#   alpha, beta, sigma_chase, eff_chase, sigma_bowl, eff_bowl, y
# models/dynamic.py  (M3, new — see §5)
build_temporal(X, y, chase_idx, season_idx, n_fran, n_seasons, *, ...) -> pm.Model

# inference.py
sample_model(model, *, draws, tune, chains, target_accept, seed) -> az.InferenceData
load_trace(path) -> az.InferenceData
predict_probability_draws(trace, X, chase_idx=None, bowl_idx=None, *,
                          team_mode="posterior") -> np.ndarray
#   shape (n_samples, n_rows), n_samples = chains*draws flattened.
#   team_mode: "posterior" = trace effect draws (for test-only franchises
#   these are prior draws — document it); "population" = effects set to 0;
#   "new" = fresh draws from Normal(0, sigma posterior) per row.
prediction_summary(p_draws) -> pd.DataFrame
#   columns: mean, median, ci50_lo, ci50_hi, ci90_lo, ci90_hi, ci95_lo, ci95_hi

# diagnostics.py
summarize_diagnostics(trace) -> dict   # rhat_max, ess_bulk_min, ess_tail_min, divergences
pareto_k_summary(trace) -> dict        # k>0.7 count, NaN count, finite max
loo_compare(traces: dict[str, az.InferenceData]) -> pd.DataFrame

# evaluation.py
evaluate_probabilities(y_true, p_mean, *, threshold=0.5) -> dict
#   {auc, log_loss, brier, accuracy, ece, n}
calibration_curve_data(y_true, p, n_bins=10) -> pd.DataFrame
season_folds(df) / match_grouped_folds(df, n_splits=5) / forward_chain_folds(df)
#   yield (train_idx, test_idx) index arrays; match-grouped uses GroupKFold
#   on match_id; forward-chaining uses expanding season windows.

# posterior_predictive.py
prior_predictive_summary(...) / posterior_predictive_checks(...) — see §5
# visualization.py — thin wrappers over ArviZ/matplotlib; no new statistics
```

**Schema validation** (`load_chase_states` must enforce): required
columns present; no nulls in modelled columns; `label` in {0, 1};
`split` in {"train", "test"}; `season_year` integer; franchise columns
non-empty strings. Fail loudly, never silently drop rows.

**Port check (mandatory)**: the ported M0/M1/M2 code, applied to the
*existing* traces, must reproduce `results.json` test metrics to within
1e-9 (same computation, same traces). Report the comparison; do not
refit M0/M1/M2.

### Modelling extensions
- **Prior predictive checks**: `pm.sample_prior_predictive` on M0/M1/M2
  (small draws); check implied win-probability distribution, extreme
  prior combinations, hierarchical SD scales. Figures + interpretation.
- **Posterior predictive checks**: `pm.sample_posterior_predictive` (or
  manual draws) on the existing traces; win proportions overall and by
  wickets-in-hand / runs-required bins; calibration by game situation.
- **Prior sensitivity**: refit M1 and M2 (M0 as control) with
  beta ~ Normal(0, 1/2/3) and sigma ~ HalfNormal(0.5/1/2).
  Reduced sampling for variants (500 tune + 500 draws, 4 chains,
  target_accept 0.9, seed 42) — document it. Do NOT save full variant
  traces; save per-variant metrics + diagnostics JSON to
  `results/sensitivity/`. Report actual findings; do not assume differences.
- **M3 temporal team strength** (new): hierarchical Gaussian random walk
  of chasing-team effects over seasons. Constraints: 14 train seasons;
  sparse franchise×season cells; franchises absent in some seasons are
  prior-driven; test seasons 2022–2026 require extrapolating the walk
  forward (variance grows — honest, wide intervals). If it is not
  identifiable or does not sample reliably, document the evidence and
  skip it honestly. Fit once at reduced sampling first
  (500/500, 4 chains) to check diagnostics before any full fit.
- **Uncertainty outputs**: `prediction_summary` (above); distinguish
  parameter uncertainty (posterior of p) from outcome uncertainty
  (Bernoulli draw given p). Unseen franchises: report all three modes
  explicitly; never silently treat unseen teams as observed teams.

### Evaluation
- Reusable `evaluate_probabilities` (AUC, log-loss, Brier, accuracy @ 0.5,
  ECE with 10 equal-width bins) + reliability diagrams + calibration curves.
- Keep the season holdout as the headline evaluation. Add:
  match-grouped 5-fold CV (GroupKFold on `match_id`, train seasons only),
  season-based CV (leave-one-season-out over 2022–2026 for the test
  comparison), forward-chaining (expanding windows: train ≤2018→test 2019,
  ≤2019→2020, ≤2020→2021). Reduced sampling (500 tune + 500 draws,
  4 chains) for CV refits; record exact configs. Compare models only on
  identical splits; keep the Spark baseline on the season holdout only.

### Tests (pytest, `tests/`)
- Unit tests on synthetic data: schema validation, missing values,
  invalid labels, standardisation (train-only mu/sd), train/test
  separation, model construction (variables exist, shapes, coords),
  hierarchical indexing, unseen-team handling (all three modes),
  probability bounds, metric calculations (against hand-computed values),
  reproducibility (same seed → same draws), prediction output shapes.
- NO full NUTS in unit tests. Integration tests: tiny models,
  draws=50, tune=50, chains=2, on synthetic data.
- CI: `.github/workflows/ci.yml` — install, `ruff check` + `ruff format
  --check`, `pytest -m "not slow"`; a `slow` marker for integration tests.

### Docs, examples, README
- `docs/methodology.md` (the 10 questions, with math), `docs/model_assumptions.md`,
  `docs/validation.md`, `docs/reproducibility.md`.
- `examples/01_pooled_model.py` … `06_uncertainty_analysis.py`,
  progressive, each explaining question/math/why PyMC/implementation/
  sampling/diagnostics/interpretation. Inexpensive examples must run
  without full fits (load existing traces or use small synthetic data).
- README rewritten to the 16 sections in the spec; no exaggerated claims;
  keep the existing charts (regenerate from `results.json` if needed).

## 5. Work packages and file ownership (no two agents edit the same file)

- **Package + models (A)**: `src/ipl_bayes/{__init__,config,data,
  preprocessing,features,models/__init__,models/pooled,
  models/hierarchical,inference}.py`, `pyproject.toml`, `.gitignore`,
  `data/README.md`, `CITATION.cff`, `CONTRIBUTING.md`, notebook move
  (path fixes only). Port check vs `results.json` mandatory.
- **Diagnostics + evaluation + CV (B)**: `src/ipl_bayes/{diagnostics,
  evaluation,visualization}.py`, CV refits (background, reduced sampling),
  calibration analysis, figures for docs. Uses existing traces; for refits
  uses the *original* `fit_models.py` `build_model` (proven identical math)
  until the package port is verified — record exact configs.
- **Modelling extensions (C)**: `src/ipl_bayes/models/dynamic.py`
  (M3), `src/ipl_bayes/posterior_predictive.py` (prior + posterior
  predictive checks, uncertainty outputs), sensitivity refits (background,
  reduced sampling, JSON summaries only), M3 fit. Uses existing traces for
  PPC; uses original `build_model` for sensitivity refits.
- **Tests + examples + docs + README (D, after A/B/C)**: `tests/`,
  `.github/workflows/ci.yml`, `examples/01–06`, `docs/*.md`, README rewrite.

## 6. Non-negotiables

- `results/results.json` is never modified. New results go to new files
  under `results/` (e.g. `results/sensitivity/`, `results/cv/`).
- Never fabricate a metric, a test result, or a conclusion. If a fit
  fails or a model is not identifiable, report the evidence and skip it.
- Never push to GitHub, create issues/PRs, or email anyone. The parent
  verifies and pushes.
- Traces (`*.nc`) stay out of git (`.gitignore`). The M3 trace, if saved,
  goes to `results/fit_M3.nc` (gitignored). Sensitivity variant traces
  are NOT saved.
- The original folder `/home/hatch/workspace/pymc-ipl-notebook/` is
  read-only for this work (traces only).
- Installed-API rule: verify every PyMC/ArviZ call against PyMC 6.4.0 /
  ArviZ 1.3.0 actually installed here before using it. (Known: in ArviZ
  1.3.0, `az.rhat`/`az.ess` return a DataTree — use `az.summary` for plain
  DataFrames, as `fit_models.py` already does.)
