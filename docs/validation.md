# Validation

How the models were evaluated, what each evaluation can and cannot
show, and where the evaluations disagree. Headline numbers are from
`results/results.json` (provenance); CV numbers from
`results/cv/summary.json` and `results/cv/summary.md`; calibration and
LOO detail from `results/diagnostics/diagnostics_M0M1M2.md`;
posterior predictive numbers from
`results/posterior_predictive/posterior_predictive_summary.json`.

All metrics are computed on posterior-mean probabilities unless stated
otherwise. Accuracy is at the 0.5 threshold; ECE uses 10 equal-width
bins over [0, 1], bin-size-weighted mean |observed − predicted|.

## 1. The season holdout (headline evaluation)

Train is seasons ≤ 2021 (15,731 rows); test is seasons ≥ 2022 (6,650
rows). This is the headline evaluation because it tests what the
models are actually for: predicting *future* seasons. The split is
identical to the Spark logistic-regression baseline's split.

| Model | AUC | Log-loss | Brier | Accuracy @ 0.5 | ECE |
|---|---|---|---|---|---|
| M0 pooled | 0.897 | 0.413 | 0.135 | 0.800 | 0.056 |
| M1 chasing-team | 0.891 | 0.426 | 0.140 | 0.795 | 0.060 |
| M2 crossed | 0.886 | 0.438 | 0.144 | 0.790 | 0.065 |
| Spark baseline | 0.897 | — | — | — | — |

The pooled model wins on every metric, and ties the Spark baseline on
AUC. The ordering M0 > M1 > M2 is consistent across all five metrics,
which is stronger evidence than any single metric: ranking (AUC),
whole-distribution accuracy (log-loss, Brier), hard classification
(accuracy) and calibration (ECE) all point the same way.

Two cautions. First, the test window contains two franchises that never
appear in training (Gujarat Titans, Lucknow Super Giants — 1,396 of
the 6,650 test rows as the chasing team), so part of what the holdout
measures is the unseen-franchise handling, not just the team effects.
Second, a single 5-season window is one draw from history: the
forward-chaining and grouped CV below exist to check whether the
ranking is stable across other splits. It is — with the caveat that
inside the training window the hierarchy sometimes wins (see §2).

## 2. Match-grouped 5-fold CV

**Design.** `GroupKFold` on `match_id` over the train seasons only
(2008–2021): 5 folds × 3 models = 15 refits, all complete. No match
appears in both train and test of a fold, so the shared-label leakage
of a random row split is avoided. Each refit uses reduced sampling
(500 tune + 500 draws, 4 chains, `target_accept=0.9`, seed 42) and
fold-train mean/sd standardisation; full traces were not saved.
Per-fold metrics are in `results/cv/summary.md`.

**Results (mean ± SD over 5 folds).**

| Model | AUC | Log-loss | Brier | Accuracy | ECE |
|---|---|---|---|---|---|
| M0 | 0.884 ± 0.017 | 0.420 | 0.139 | 0.790 | 0.043 |
| M1 | 0.888 ± 0.019 | 0.412 | 0.136 | 0.797 | 0.043 |
| M2 | 0.880 ± 0.021 | 0.429 | 0.140 | 0.794 | 0.046 |

**Reading.** Inside the training window the hierarchy *does* help:
M1 has the best mean AUC, log-loss and Brier of the three models, and
M0 and M1 are statistically indistinguishable on AUC (their fold
means differ by 0.004 against fold SDs of about 0.018). M2 is worst on
every metric, as on the holdout. The fold-to-fold spread is wide
(per-fold AUC ranges 0.865–0.903 for M0, 0.863–0.908 for M1,
0.857–0.906 for M2), so no single fold would be a reliable witness —
the means over 5 folds are the finding, and the finding is that the
team effects earn their keep *within* the seasons they were estimated
from. That is exactly what LOO also says (§4), and exactly what the
season holdout contradicts (§1). The grouped CV therefore sharpens the
question rather than settling it: the hierarchy fits the past and
fails the future.

Reduced-sampling diagnostics for these refits are noisier than the full
fits (R-hat up to 1.018, minimum bulk ESS as low as 266), which is
expected at 500 draws and does not invalidate fold metrics that average
over ~3,145 rows each. No refit diverged.

## 3. Forward-chaining CV

**Design.** Expanding windows that respect time: train on seasons
≤2018 and test on 2019; train ≤2019, test 2020; train ≤2020, test
2021. This is the closest analogue of the headline holdout inside the
training window — each fold asks the model to predict a season it has
never seen. Six fits are present (M0 and M2 across the three folds),
**all 6 complete** against the 6 planned in
`scripts/summarize_cv.py`; no M1 forward fits were run.

**Results.**

| Model | Fold | AUC | Log-loss | Brier | Accuracy | ECE | n |
|---|---|---|---|---|---|---|---|
| M0 | test 2019 | 0.872 | 0.430 | 0.147 | 0.757 | 0.075 | 1,091 |
| M0 | test 2020 | 0.911 | 0.375 | 0.121 | 0.823 | 0.050 | 1,062 |
| M0 | test 2021 | 0.874 | 0.428 | 0.137 | 0.805 | 0.021 | 1,105 |
| M2 | test 2019 | 0.855 | 0.458 | 0.159 | 0.740 | 0.085 | 1,091 |
| M2 | test 2020 | 0.908 | 0.381 | 0.123 | 0.820 | 0.056 | 1,062 |
| M2 | test 2021 | 0.874 | 0.427 | 0.138 | 0.804 | 0.026 | 1,105 |

Mean over the three folds: M0 AUC 0.885 ± 0.022, log-loss 0.411, Brier
0.135, ECE 0.049; M2 AUC 0.879 ± 0.027, log-loss 0.422, Brier 0.140,
ECE 0.056. M0 beats M2 on every fold-mean metric and on calibration in
every single fold.

**Reading.** Forward chaining is the most damning evidence against the
static team effects, because it shows the transport failure *before*
2022: even one season ahead, inside the training era, the crossed
model is already worse — and its calibration is worse in all three
folds (ECE 0.085 / 0.056 / 0.026 for M2 vs 0.075 / 0.050 / 0.021 for
M0). The 2019 fold is the worst for both models (ECE 0.075 and 0.085),
which is also the fold where the under-prediction documented in §5
first appears at full strength; whether the calibration gap is a
growing drift or a 2019-specific artefact is not settled by three
folds. The missing M1 forward fits are a gap: M1 is the middle model
and the one a reader most wants to see forward-chained. It was not
run; do not quote an M1 forward-chaining result.

## 4. Leave-one-season-out (LOSO)

**Design.** Hold out one test season (2022–2026) at a time and train on
all other seasons — including seasons *after* the held-out one. This
measures season heterogeneity (is 2023 intrinsically harder to predict
than 2024?), **not** forecasting ability, because the training set
contains the future relative to the held-out season. Ten fits are
planned in total (per `scripts/summarize_cv.py`).

**Status: all 10 fits complete.** The completed fits:

| Model | Held-out season | AUC | Log-loss | Brier | Accuracy | ECE | n |
|---|---|---|---|---|---|---|---|
| M0 | 2022 | 0.893 | 0.416 | 0.135 | 0.804 | 0.034 | 1,398 |
| M0 | 2023 | 0.838 | 0.503 | 0.168 | 0.757 | 0.077 | 1,376 |
| M0 | 2024 | 0.923 | 0.359 | 0.115 | 0.825 | 0.052 | 1,300 |
| M0 | 2025 | 0.897 | 0.401 | 0.131 | 0.800 | 0.038 | 1,283 |
| M0 | 2026 | 0.952 | 0.368 | 0.119 | 0.821 | 0.144 | 1,293 |
| M2 | 2022 | 0.894 | 0.412 | 0.134 | 0.807 | 0.036 | 1,398 |
| M2 | 2023 | 0.840 | 0.514 | 0.171 | 0.748 | 0.092 | 1,376 |
| M2 | 2024 | 0.927 | 0.347 | 0.111 | 0.838 | 0.032 | 1,300 |
| M2 | 2025 | 0.878 | 0.446 | 0.144 | 0.791 | 0.050 | 1,283 |
| M2 | 2026 | 0.931 | 0.410 | 0.135 | 0.798 | 0.148 | 1,293 |

Mean over the five held-out seasons: M0 AUC 0.901 ± 0.042, log-loss
0.409, Brier 0.134, ECE 0.069; M2 AUC 0.894 ± 0.038, log-loss 0.426,
Brier 0.139, ECE 0.072. Diagnostics are clean (R-hat max 1.003–1.020,
minimum bulk ESS 354–1058, 0 divergences). Two things are visible.
First, the two 2022 fits agree closely (M0 AUC 0.893 vs M2 0.894;
ECE 0.034 vs 0.036) — on that season the models are interchangeable.
Second, holding out 2023 drops sharply for *both* models (M0 AUC
0.838, M2 0.840; log-loss 0.503/0.514; ECE 0.077/0.092), while
holding out 2026 is the easiest season yet on AUC for both (M0 0.952,
M2 0.931): season AUCs span 0.838–0.952, so season heterogeneity is
real and a single holdout season is not the whole story. M0 beats M2
on every mean metric, as on the headline holdout — but the
per-season picture is messier: M2 wins 2022 and 2024 on AUC (0.894
vs 0.893; 0.927 vs 0.923), M0 wins 2023, 2025 and 2026. And 2026,
the easiest season on AUC, is the worst-calibrated for both models
(ECE 0.144/0.148, against 0.032–0.092 elsewhere): high ranking
accuracy and poor calibration coexist in that season, the same
level-shift miscalibration documented in §6. What is *not* visible
is whether M1 (for which no LOSO fit exists at all) shares the
pattern. LOSO remains a season-heterogeneity check, not a
forecasting evaluation — the training set contains seasons after the
held-out one — but it is now a *complete* one: all 10 planned fits
exist, and the M0 > M2 ordering on mean AUC, log-loss and Brier
agrees with the headline holdout.

## 5. The LOO-vs-test tension

This is the central tension in the project, stated plainly:

| Criterion | Ranking | Numbers |
|---|---|---|
| LOO on train (elpd) | M2 > M1 > M0 | −6100 / −6200 / −6500 |
| Test seasons (AUC) | M0 > M1 > M2 | 0.897 / 0.891 / 0.886 |
| Test seasons (log-loss) | M0 > M1 > M2 | 0.413 / 0.426 / 0.438 |
| Test seasons (Brier) | M0 > M1 > M2 | 0.135 / 0.140 / 0.144 |

LOO says the team effects are worth 450 elpd units (M2 vs M0, with an
SE of the difference of 29 — many standard errors); the test seasons
say they cost 0.011 AUC, 0.025 log-loss and 0.009 Brier. Both
computations are correct. They answer different questions: LOO asks
"how well does the model predict a held-out *row* from the same
seasons it was trained on?", the holdout asks "how well does it
predict a *future season*?". The team effects are real in-sample — the
grouped CV agrees — but they are static intercepts estimated mostly
from the 2010s, and by 2022 the game has moved on: two new franchises,
several defunct ones, and whatever drift the game itself underwent. A
static team effect is stale by the time it is used.

The headline evaluation for this project is therefore the season
holdout, not LOO. LOO is retained as a diagnostic (it is the right
tool for comparing models on the same data, and its Pareto-k values
are reported below), but no out-of-sample claim in this repository
rests on it. The M3 experiment reinforces the point from the other
direction: M3's LOO elpd (−5533) is *better* than M2's (−6100) while
its test AUC (0.835) is far worse — in-sample fit and future
performance can diverge even more sharply than M0/M1/M2 suggest.

## 6. Calibration findings

ECE (10 equal-width bins) on the test seasons: M0 0.056, M1 0.060,
M2 0.065. On the training seasons the same quantity is about 0.019
for all three models. The test miscalibration is a level shift, not a
shape problem:

| Model | Mean predicted p | Observed win rate | Gap |
|---|---|---|---|
| M0 | 0.452 | 0.508 | −0.056 |
| M1 | 0.448 | 0.508 | −0.060 |
| M2 | 0.444 | 0.508 | −0.065 |

The observed win rate exceeds the predicted probability in **all 10
bins for all three models**. Worst in the middle bins (M0, bin 0.4–0.5:
predicted 0.451, observed 0.571, n=427; bin 0.3–0.4: 0.348 vs 0.469,
n=471); smallest at the extremes (bin 0.9–1.0: 0.959 vs 0.976; bin
0.0–0.1: 0.035 vs 0.054). Hierarchical shrinkage hurts calibration
slightly: each added level of team effects lowers the mean predicted
probability further from the observed rate and raises ECE by the same
amount — the team effects pull predictions towards franchise history,
which on 2022–2026 data points the wrong way on average.

The posterior predictive checks give the in-sample complement: on
training data the models reproduce the overall win rate (observed
0.5407 vs replicated 0.5405–0.5406) but misallocate wins across game
situations — 8 wickets in hand: observed 0.605 vs replicated
0.628–0.633; runs needed 0–20: 0.823 vs 0.784–0.786; runs needed 150+:
0.300 vs 0.255–0.256. In-sample the shape is wrong; out-of-sample the
level is wrong too. A single global intercept shift on the test seasons
would remove most of the test ECE; whether that shift is real drift or
an artefact of the state mix is not settled — the forward-chaining CV
(§3) suggests the gap appears in 2019 already, which leans towards
drift, but three folds cannot settle it.

Practical consequence, repeated because it matters: quoted win
probabilities from any of the three models are systematically too low
on recent seasons by about 5–6 points on average, and by about 10
points for genuinely balanced games. Accuracy @ 0.5 (≈0.79–0.80) is
barely affected, because the shift mostly moves probabilities within
the same side of 0.5 — another reason accuracy alone would have hidden
this.

## 7. Pareto-k and the az.loo-vs-az.compare discrepancy

**What Pareto-k is.** LOO is computed by Pareto-smoothed importance
sampling (PSIS); the Pareto shape parameter k measures how heavy-tailed
the importance weights are for each left-out row. k > 0.7 means the
PSIS approximation for that row is unreliable; k = NaN means the
log-likelihood is constant across draws, so no Pareto shape can be fit
at all.

**The numbers (canonical: `results/results.json`, via `az.compare`).**

| Model | k > 0.7 | NaN k | Finite max k | p_loo | elpd_loo |
|---|---|---|---|---|---|
| M0 | 1 | 114 | 0.879 | 8.9 | −6500 |
| M1 | 1 | 117 | 0.778 | 20.3 | −6200 |
| M2 | 9 | 120 | 0.890 | 32.5 | −6100 |

The 114–120 NaN k values (about 0.7% of 15,731 train rows) are benign:
they are near-certain outcomes — a chase already won or lost with many
balls left — where the model assigns essentially probability 0 or 1
under every draw. PSIS cannot fit a Pareto shape to a degenerate
importance-weight distribution; those rows contribute nothing to the
comparison. The count is stable across models because the near-certain
rows are the same rows. The k > 0.7 counts are small in all models, so
PSIS-LOO is usable; M2 has the most, which is the expected price of
its extra flexibility (32.5 effective parameters vs 8.9 for M0).

**The discrepancy, reported honestly.** Direct `az.loo` in the
installed ArviZ 1.3.0 gives different numbers from `az.compare` on
the same traces: k > 0.7 / NaN counts of M0 1/113, M1 2/116, M2 5/120
and finite-max k of 0.777 / 0.772 / 0.863, and unrounded elpd of
−6535.0 / −6221.2 / −6080.4 (M0 / M1 / M2), against the
`results.json` values of 1/114, 1/117, 9/120, maxima 0.879 / 0.778 /
0.890 and rounded elpd −6500 / −6200 / −6100. The two ArviZ entry
points evidently take different PSIS paths in this version. The
ranking and the elpd gaps are the same either way, and every count is
small. **The `results.json` values are quoted as canonical throughout
this repository** (they are the provenance record, and `az.compare`
reproduces them); the direct-`az.loo` values are recorded here and in
`results/diagnostics/diagnostics_M0M1M2.md` so that anyone recomputing
LOO a different way is not surprised. The test metrics — the quantities
the port check is about — are unaffected: they reproduce exactly, to
within 1e-9.

## 8. What was not validated

- **M3** has one fit at reduced sampling (500 tune + 500 draws) with
  R-hat max 1.0129, minimum bulk ESS 317 and 0 divergences, and its
  trace was not saved — so its LOO value cannot be recomputed and its
  test metrics cannot be port-checked. It is reported as a cautionary
  result (test AUC 0.835, log-loss 0.500, Brier 0.169), not as a
  validated model.
- **No M1 forward-chaining fits and no M1 LOSO fits** exist
  (see §§3–4). The CV programme is 31 of 31 fits complete; the
  missing M1 fits were never part of the 31 planned fits, so the
  model comparison across CV schemes covers M0 vs M2 only.
- **No match-grouped LOO** (leave-one-match-out) was computed; the
  row-wise LOO standard errors remain optimistic (see §5 and
  `docs/model_assumptions.md` A17).
- **No calibration recalibration** (e.g. Platt scaling or an intercept
  shift on recent seasons) was fitted or validated. The miscalibration
  is documented, not corrected — correcting it on the test seasons
  themselves would be fitting to the test set.
