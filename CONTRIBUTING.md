# Contributing

## Install the dev environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The project requires Python ≥ 3.11. The original fits were run and
verified with PyMC 6.4.0 and ArviZ 1.3.0 (pinned in `pyproject.toml`);
other versions may work but have not been verified against the recorded
results.

## Run the tests

```bash
pytest            # unit tests (no full NUTS fits)
pytest -m slow    # integration tests (tiny models, draws=50, tune=50)
ruff check src tests
ruff format --check src tests
```

## Run the fits

```bash
python scripts/fit_models.py
```

This fits M0/M1/M2 (NUTS, 1000 tune + 1000 draws, 4 chains,
`target_accept=0.9`, seed 42) and writes `results/fit_M{i}.nc` plus
`results/results.json`. It takes ~30 minutes. **Do not edit
`results/results.json` by hand** — it is the provenance record of the
original fits. New results (sensitivity analyses, cross-validation)
go in new files under `results/` (e.g. `results/sensitivity/`).

## Never fabricate results

- Report only metrics you actually computed, from traces you actually
  sampled or loaded. Never copy a number from a plan, a guess, or
  another model's output.
- If a fit fails, diverges, or a model is not identifiable, report the
  evidence (diagnostics, error) and skip it honestly — do not smooth
  it over or invent a workaround result.
- New models must be validated against the existing traces first (the
  port check: recomputed test metrics must match `results/results.json`
  to within 1e-9) before any refit is trusted.
- Keep `results/results.json` untouched; it is never modified.

## Style

- One issue at a time, with a maintainer go-ahead before opening a PR.
- Keep the package API in `docs/audit.md` stable; if a signature must
  change, update the audit contract and every caller in the same change.
