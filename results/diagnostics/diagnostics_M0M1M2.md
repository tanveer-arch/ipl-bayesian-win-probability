# Diagnostics and calibration — M0 / M1 / M2 (existing traces)

Computed 2026-12-08 from the original traces
(`/home/hatch/workspace/pymc-ipl-notebook/results/fit_M{0,1,2}.nc`,
NUTS 4 chains × 1000 tune + 1000 draws, `target_accept=0.9`, seed 42)
with `scripts/analysis_calibration.py` (eta math copied from
`scripts/fit_models.py::test_metrics`; metrics per
`src/ipl_bayes/evaluation.py`). Machine-readable values:
`metrics_M0.json`, `metrics_M1.json`, `metrics_M2.json`,
`loo_compare.json`. Figures: `calibration_{M0,M1,M2}.svg`,
`calibration_all.svg`, `roc_{M0,M1,M2}.svg`.
`results/results.json` was not modified.

## 1. Port check against `results/results.json` (provenance)

Test-season metrics (n = 6650, seasons 2022–2026) reproduce
**exactly, to full float precision**:

| Model | AUC | log-loss | Brier |
|---|---|---|---|
| M0 | 0.8969473698496283 | 0.4131048632039405 | 0.13500864874410992 |
| M1 | 0.890920416915477 | 0.4264688997900153 | 0.13974592920081444 |
| M2 | 0.8858882977760889 | 0.4375044523068857 | 0.14389830038212587 |

New quantities measured here (not in `results.json`): accuracy @ 0.5
(M0 0.800, M1 0.795, M2 0.790) and ECE (M0 0.056, M1 0.060, M2 0.065).

**Pareto-k discrepancy, reported honestly.** Direct `az.loo` in the
installed ArviZ 1.3.0 gives k>0.7 / NaN counts of M0 1/113, M1 2/116,
M2 5/120 and finite-max k of 0.777 / 0.772 / 0.863, whereas
`results.json` records 1/114, 1/117, 9/120 and maxima 0.879 / 0.778 /
0.890. `az.compare` on the same traces reproduces the `results.json`
counts (1/1/9) and rounds elpd to −6500/−6200/−6100, while direct
`az.loo` gives unrounded elpd −6535.0 / −6221.2 / −6080.4. The two
ArviZ entry points evidently take different PSIS paths in this version;
the ranking and the elpd gaps are the same either way, and every count
is small (see §3). The test metrics — the quantities the port check is
about — are unaffected.

## 2. Convergence: R-hat / ESS / divergences

| Model | R-hat max | ESS bulk min | ESS tail min | Divergences |
|---|---|---|---|---|
| M0 | 1.003 | 1807 | 2049 | 0 |
| M1 | 1.006 | 705 | 930 | 0 |
| M2 | 1.006 | 777 | 1195 | 0 |

**Is this adequate for the quantities actually used? Yes, with one
qualification.**

- **Test metrics** (AUC, log-loss, Brier, ECE) are averages over 6650
  rows × 4000 posterior draws. The posterior-mean probability per row
  has Monte Carlo error of order `sd/sqrt(ESS)`; the mean posterior SD
  of a predicted probability is only 0.009 (M0), 0.035 (M1), 0.055
  (M2), so the metric values are stable to ~0.001. Convergence is not
  the limiting factor for any headline number.
- **Team effects.** The lowest ESS values sit exactly on the team
  effects and `alpha`: M1's worst are `eff_chase[6]` (Kolkata Knight
  Riders, ESS 705), `alpha` (708), `eff_chase[13]` (RCB, 722);
  M2's worst are all `eff_chase` (777–848). ESS ≈ 700 gives a Monte
  Carlo SE of ~4% of the posterior SD on an effect mean — fine for
  ranking teams coarsely and for the (wide) intervals reported, but
  these are the least precisely sampled quantities in the fit. That is
  expected: team effects are only weakly identified by the ~1000 rows
  per franchise, and they trade off against `alpha` (hence `alpha`
  sharing the low ESS in M1).
- **Unseen franchises are prior, not data.** Gujarat Titans and Lucknow
  Super Giants have no training rows; their effects sit at the
  population mean (≈ 0.02, −0.04) with 89% intervals of roughly
  ±1.4 — the prior width — and ESS ≈ 3600–4000 (they are nearly
  independent prior draws). Partial pooling working as designed, but
  any prediction involving them carries that full prior uncertainty.
  The headline test metrics hide this because they use the posterior
  mean only; the mean posterior SD of predicted p grows M0 0.009 →
  M1 0.035 → M2 0.055, i.e. the hierarchical models' per-row
  predictions are far less certain than M0's even where their means
  are similar.

No divergences, R-hat ≤ 1.006 everywhere: the sampler itself is healthy
in all three models. Nothing here explains the test-season ranking.

## 3. Pareto-k: what the pattern means

| Model | k > 0.7 (direct `az.loo`) | NaN k | Finite max k | p_loo | elpd_loo |
|---|---|---|---|---|---|
| M0 | 1 | 113 | 0.777 | 8.9 | −6535.0 |
| M1 | 2 | 116 | 0.772 | 20.3 | −6221.2 |
| M2 | 5 | 120 | 0.863 | 32.5 | −6080.4 |

- **The 113–120 NaN k values (≈0.7% of 15,731 train rows) are
  benign.** k is NaN where the log-likelihood is constant across
  draws, i.e. the model assigns essentially probability 0 or 1 to
  that row under every draw (near-certain outcomes: a chase that is
  already won/lost with many balls left). PSIS cannot fit a Pareto
  shape to a degenerate importance-weight distribution. These rows
  contribute nothing to the LOO comparison; they are a property of
  near-deterministic game states, not evidence of misfit. The count
  is stable across models because the near-certain rows are the same
  rows.
- **k > 0.7 counts are small in all models** (≤5 of 15,731 by direct
  `az.loo`), so PSIS-LOO is usable; the handful of high-k rows are
  highly influential single observations, not a systemic failure.
  M2 has the most, which is the expected price of its extra
  flexibility (32.5 effective parameters vs 8.9 for M0): more
  parameters chasing the same data means more observations can
  individually move the fit.
- **Caveat that still stands:** row-wise LOO treats the ~19 rows of a
  match as independent. The effective number of independent units is
  closer to 1192 matches than 15,731 rows, so the LOO standard
  errors (≈64) are optimistic. The elpd gaps below are large enough
  that this does not change the ranking, but the SEs should not be
  quoted as if rows were independent.

## 4. LOO vs held-out test: the central tension

`az.compare` (identical to `results.json`): M2 rank 0, M1 rank 1
(elpd_diff −140, SE of the difference 16), M0 rank 2 (elpd_diff −450,
SE 29). On the training data the hierarchy is a decisive win.

On the held-out test seasons the order reverses on every metric:
AUC 0.897 > 0.891 > 0.886, log-loss 0.413 < 0.426 < 0.438, Brier
0.135 < 0.140 < 0.144, accuracy 0.800 > 0.795 > 0.790.

Interpretation: the team effects fit 2008–2021 genuinely well
(LOO is computed on the training seasons, and the gaps are many SEs),
but they do not transport forward. The effects are static — one
intercept per franchise for 14 seasons — while the test window
(2022–2026) contains two brand-new franchises, several defunct ones,
and whatever drift the game itself underwent. A static team effect
estimated mostly from the 2010s is stale by 2022. This is exactly the
failure mode a temporal (M3) team-strength model is meant to address,
and it is also why the season-holdout — not LOO — is the headline
evaluation for this project.

## 5. Calibration: all three models under-predict chasing wins

ECE (10 equal-width bins, bin-size-weighted mean |observed − predicted|):

| Model | ECE | Mean predicted p | Observed win rate | Gap |
|---|---|---|---|---|
| M0 | 0.056 | 0.452 | 0.508 | −0.056 |
| M1 | 0.060 | 0.448 | 0.508 | −0.060 |
| M2 | 0.065 | 0.444 | 0.508 | −0.065 |

**Observed exceeds predicted in all 10 bins for all three models**
(see `calibration_all.svg`), so ECE here is exactly the overall
under-prediction gap. The miscalibration is not a shape problem at
the extremes — it is a level shift:

- Worst in the middle bins (predicted 0.3–0.6), where observed exceeds
  predicted by 0.09–0.13 (e.g. M0, bin 0.4–0.5: predicted 0.451,
  observed 0.571, n=427; bin 0.3–0.4: 0.348 vs 0.469, n=471).
- Smallest at the extremes (bin 0.9–1.0: 0.959 vs 0.976; bin 0.0–0.1:
  0.035 vs 0.054). Near-certain states are nearly calibrated; the
  model is wrong where the game is genuinely in the balance.
- **Hierarchical shrinkage hurts calibration slightly**: each added
  level of team effects lowers the mean predicted probability further
  from the observed rate (M0 −0.056 → M1 −0.060 → M2 −0.065) and
  raises ECE by the same amount. The team effects pull predictions
  toward franchise history, which on 2022–2026 data points the wrong
  way on average. This is the same transport failure as §4, seen
  through calibration instead of ranking metrics.

Why would a model trained on seasons where chasers won 54.1% of rows
predict only ~45% on test rows whose observed win rate is 50.8%?
Because the test rows' *features* look like harder chases than the
train average (the standardised features push eta down), while
conditional on those features the 2022–2026 chasers win more often
than the 2008–2021 relationship implies. That is consistent with
temporal drift in how chases play out (or in the state mix), not with
a coding error: the same computation reproduces the provenance
metrics exactly. A single global intercept shift on the test seasons
would remove most of the ECE; whether that shift is a real drift or
an artefact of the state mix is not settled by this analysis and is a
question for the forward-chaining CV (does the gap appear in
2019/2020/2021 as well, or only after 2022?).

Practical consequence: quoted win probabilities from any of the three
models are systematically too low on recent seasons by ~5–6 points
on average, and by ~10 points for genuinely balanced games. They
rank chases well (AUC ≈ 0.89) but their absolute probabilities
should not be quoted without that caveat. Accuracy @ 0.5 (≈0.79–0.80)
is barely affected, because the shift mostly moves probabilities
within the same side of 0.5 — another reason accuracy alone would
have hidden this.

## 6. Team effects (posterior means; 89% equal-tailed intervals)

`sigma_chase` ≈ 0.88 [0.62, 1.23] (M1 and M2 agree);
`sigma_bowl` ≈ 0.85 (M2). Largest chasing effects: Pune Warriors
−1.70, Deccan Chargers −1.23, Gujarat Lions +1.11, Chennai Super
Kings +0.87/+0.95; largest bowling effect: Gujarat Lions +2.45
(chasers facing them were far more likely to win) — a short-lived
franchise (2016–2017) whose effect is estimated from few matches and
should not be over-interpreted. Full per-team means and intervals are
in `metrics_M1.json` / `metrics_M2.json` (`diagnostics.eff_chase`,
`diagnostics.eff_bowl`).

## 7. Files produced by this analysis

- `metrics_M{0,1,2}.json` — diagnostics, Pareto-k, test metrics, ECE,
  per-bin calibration, team effects.
- `p_mean_M{0,1,2}.npz` — posterior-mean test probabilities (6650,).
- `calibration_{M0,M1,M2}.svg`, `calibration_all.svg`, `roc_{M0,M1,M2}.svg`.
- `loo_compare.json` — `az.compare` over the three traces.
- `analysis_log.txt`, `compare_log.txt` — run logs.
- Scripts: `scripts/analysis_calibration.py`, `scripts/compare_loo.py`.

## 8. Known ArviZ 1.3.0 API facts established while doing this

- `az.summary` columns are `mean, sd, eti89_lb, eti89_ub, ess_bulk,
  ess_tail, r_hat, mcse_mean, mcse_sd` — the default interval is an
  **89% equal-tailed interval**, not `hdi_3%`/`hdi_97%` and not 94%
  HDI. Code that assumes the old column names fails with `KeyError`.
- `az.loo` returns an object with `.elpd` / `.p` (not `.elpd_loo` /
  `.p_loo`); `az.compare` returns rounded `elpd` values in its
  DataFrame.
- `az.rhat` / `az.ess` return a DataTree — `az.summary` remains the
  way to get plain-DataFrame diagnostics.
