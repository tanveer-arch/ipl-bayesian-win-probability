# Reproducibility

How to reproduce every number in this repository, what is pinned, what
is not reproducible, and why.

## Environment

The original fits were run and verified with:

| Component | Version |
|---|---|
| Python | 3.12.3 |
| PyMC | 6.4.0 |
| ArviZ | 1.3.0 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |

`pyproject.toml` pins `pymc==6.4.0` and `arviz==1.3.0` and lower-bounds
numpy (`>=2.0`), pandas (`>=2.0`), scikit-learn (`>=1.5`) and
matplotlib (`>=3.8`). The pins are the versions the original fits were
run and verified with; the lower bounds are the oldest versions the
code is known to work with. There is no lockfile: exact reproduction
across machines is expected to agree to numerical tolerance, not
bit-for-bit, because sampler behaviour can vary with platform and BLAS
versions. The port check tolerance used in this project is 1e-9 on test
metrics recomputed from the same traces on the same machine; across
machines, expect agreement to roughly 1e-3 on metrics and wider on
individual posterior draws.

## Install from a clean clone

```bash
git clone https://github.com/tanveer-arch/ipl-bayesian-win-probability.git
cd ipl-bayesian-win-probability
python -m venv pymc-venv
source pymc-venv/bin/activate
pip install -e .
```

That installs the `ipl_bayes` package (src-layout, setuptools) with
its pinned dependencies. For tests and linting:

```bash
pip install -e ".[dev]"
```

Note that a clean clone does **not** contain the fitted traces (see
"Why the traces are gitignored" below). The examples handle that case
by skipping the trace-dependent sections with a clear message; the
exploratory notebook does not — it needs traces or a refit first.

## Dataset provenance

The modelling table is `data/ipl_chase_states.csv`: 22,381 rows × 20
columns, 0 nulls, seasons 2008–2026. One row is one completed over of
a second innings (a chase); the label is 1 if the chasing team
eventually won. Train is seasons ≤ 2021 (15,731 rows); test is seasons
≥ 2022 (6,650 rows); 1,192 unique matches; 15 franchises after
renames; 13 in train, 10 in test (Gujarat Titans and Lucknow Super
Giants are test-only). Full column documentation is in
`data/README.md`.

Source: **Cricsheet** IPL ball-by-ball data (https://cricsheet.org),
flattened and engineered by the author's Big Data Systems project
("Live IPL Win-Probability Engine"), which produced
`chase_states.parquet` (one row per completed over of each second
innings, live states only) and `deliveries.csv`. `scripts/prep_data.py`
merged those tables, added the canonical franchise columns and the
season-based train/test split to produce the committed CSV.

**`scripts/prep_data.py` is portable, but its inputs are not in this
repository.** It takes `--bds-dir` / `--out` arguments (or the
`IPL_BDS_DIR` environment variable) and defaults the output to the
repo's `data/ipl_chase_states.csv`, so the script itself runs on any
machine — but the BDS input tables (`chase_states.parquet`,
`deliveries.csv`) are not committed here, so the CSV cannot be
regenerated from a clean clone alone. The committed CSV is therefore
the canonical artefact. All modelling, fitting and evaluation in this
repository read it directly, and
`ipl_bayes.data.load_chase_states` validates its schema strictly
(fail loudly, never silently drop rows) rather than rebuilding it.
`scripts/build_notebook.py` is likewise portable now: its output
path is resolved relative to the repository root
(`notebooks/exploratory_analysis.ipynb`).

## Seeds

Seed **42** is used for every fit, every CV refit, every sensitivity
refit, every prior/posterior predictive draw and every synthetic-data
example. It is the single constant `SEED` in `ipl_bayes.config`, and
every sampling function takes it as a default rather than a literal.
Fixing one seed does not make the analysis robust to seed choice — no
seed-sensitivity check was run — but it makes any single run exactly
repeatable on the same machine and environment.

## Sampling configuration

Full fits (M0/M1/M2): NUTS, 4 chains, 1000 tune + 1000 draws,
`target_accept=0.9`, seed 42, `idata_kwargs={"log_likelihood": True}`
(so LOO is computable afterwards). Reduced-sampling refits (CV folds,
sensitivity variants, M3): 500 tune + 500 draws, 4 chains,
`target_accept=0.9`, seed 42. Tiny demonstration fits in
`examples/` use 100 tune + 100 draws, 2 chains — labelled as
demonstrations, never as analysis.

## How to regenerate the traces

```bash
pip install -e .
python scripts/fit_models.py   # ~30 minutes for all three models
```

`fit_models.py` fits M0, M1 and M2, saves the traces to
`results/fit_M{0,1,2}.nc`, and writes `results/results.json`. It skips
any model whose trace already exists, so re-running it after a partial
run resumes rather than restarting. Per-model runtimes on the original
machine were roughly M0 ~5 min, M1 ~9 min, M2 ~15 min, plus a few
minutes for the LOO comparison. The CV refits (`scripts/run_cv.py`),
sensitivity refits (`scripts/run_sensitivity.py`), M3
(`scripts/run_m3.py`), prior predictive checks
(`scripts/run_prior_predictive.py`) and posterior predictive checks
(`scripts/run_ppc.py`) are separate scripts with their own logs under
`results/`; each records its sampling configuration in its output JSON.

## Why the traces are gitignored

The three traces are about 505 MB each — roughly 1.5 GB total. They
are excluded by `.gitignore` (`results/*.nc`) because committing them
would make every clone carry 1.5 GB of binary data that cannot be
diffed, reviewed or meaningfully versioned. The working tree used to
build this documentation has copies in `results/` (copied from the
original working folder for the port check and the examples), but a
clean clone does not. The traces are *outputs*, not inputs: the
inputs are the committed CSV, the package code and the seed, and the
outputs can be regenerated with the command above. What is committed
instead is everything needed to check the outputs without the traces:
`results/results.json` (the provenance record — never modified), the
per-analysis JSON summaries under `results/diagnostics/`,
`results/cv/`, `results/sensitivity/`,
`results/prior_predictive/`, `results/posterior_predictive/` and
`results/m3_fit_summary.json`, and the posterior-mean probabilities
(`results/diagnostics/p_mean_M{0,1,2}.npz`).

The M3 trace was never saved at all (only its summary JSON), so M3's
numbers cannot be recomputed from a stored trace — one more reason M3
is reported as a cautionary result rather than a validated model.
Sensitivity variant traces were likewise never saved, by design: only
their per-variant metrics and diagnostics JSON were kept.

## How to run the tests

```bash
pip install -e ".[dev]"
pytest              # unit + integration tests (no full NUTS fits)
pytest -m "not slow"  # the CI subset; `slow` marks the tiny-model
                       # integration tests (draws=50, tune=50, chains=2)
ruff check . && ruff format --check .
```

Tests use synthetic data only. No full NUTS fit runs in the test suite:
unit tests cover schema validation, standardisation, model
construction, indexing, unseen-team handling, metric calculations and
prediction shapes; integration tests fit tiny models at draws=50,
tune=50, chains=2. CI (`.github/workflows/ci.yml`) runs install, ruff
and `pytest -m "not slow"`.

## What is not reproducible

- **Regenerating the modelling CSV from a clean clone.**
  `scripts/prep_data.py` is portable now (`--bds-dir` / `--out`), but
  its BDS input tables are not in this repo. The committed CSV is
  canonical instead.
- **Bit-for-bit sampler output across machines.** Same seed, same code
  and same versions reproduce metrics to about 1e-3 across machines;
  exact draws may differ with platform/BLAS. The 1e-9 port check is a
  same-machine, same-trace check.
- **M3's LOO and test metrics from a stored trace.** The M3 trace was
  not saved; only `results/m3_fit_summary.json` exists.
- **Seed robustness.** No analysis in this repository varies the seed,
  so nothing is known about seed-to-seed variability of the headline
  numbers. The Monte Carlo error on the test metrics is estimated at
  about 0.001 from the posterior SDs (see
  `results/diagnostics/diagnostics_M0M1M2.md` §2), which bounds the
  sampling noise but not seed sensitivity of the sampler itself.
