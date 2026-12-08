# Methodology

This document answers the ten design questions behind the models in this
repository. Notation: one row `i` is one completed over of a second
innings (a chase); `y_i ∈ {0, 1}` is 1 if the chasing team eventually
won the match; `x_i` is the 8-dimensional standardised feature vector;
`p_i` is the modelled win probability. All models are Bernoulli-logit
models fitted with NUTS in PyMC 6.4.0 (4 chains, 1000 tune + 1000
draws, `target_accept=0.9`, seed 42). Headline numbers are quoted from
`results/results.json` (the provenance record) and the analyses under
`results/`.

## 1. Why logistic regression?

The outcome is binary — the chasing team either wins or loses — so the
model must return a probability in [0, 1]. Logistic regression does
this with the smallest possible machinery:

```
logit(p_i) = log(p_i / (1 - p_i)) = α + β · x_i
y_i ~ Bernoulli(p_i)
```

The logit link maps the real-valued linear predictor `η_i = α + β · x_i`
onto (0, 1) monotonically, so a larger `η_i` always means a larger win
probability, and coefficients are interpretable as changes in log-odds:
`β_j` is the change in the log-odds of winning per one-standard-deviation
increase in feature `j`, holding the others fixed. That interpretability
is the point. A more flexible model (gradient boosting, a neural network)
could squeeze more predictive accuracy out of the same features, but its
coefficients would not be readable as statements about the game, and the
project's question — *what* drives win probability, and does team
identity add anything — is a question about structure, not about
maximising AUC. The cost is the linearity assumption: the model is
additive on the logit scale, with no interactions (see §8 of
`docs/model_assumptions.md` and the posterior predictive misfits in
question 8 below). The Spark logistic-regression baseline on the same
split reaches test AUC 0.897 — identical to M0 — which suggests the
linear form is not leaving much on the table for ranking, even though
its calibration is imperfect.

## 2. Why partial pooling?

There are 15 franchises, each contributing roughly 1,000 training rows,
and two test-season franchises contribute none at all. Three ways to
handle team identity:

- **Complete pooling** (M0): ignore teams entirely. Every team is the
  average team. This wastes genuine signal — teams do differ — but it
  can never overfit a team.
- **No pooling**: a free intercept per team, estimated independently.
  A franchise with few matches (Gujarat Lions played only 2016–2017;
  Pune Warriors only 2011–2013) would get a noisy, extreme intercept,
  and a franchise with no training rows would get no intercept at all —
  the model could not score it.
- **Partial pooling** (M1/M2): each franchise gets its own intercept,
  but the intercepts are drawn from a shared population distribution:

```
σ_chase ~ HalfNormal(1)
eff_chase[f] ~ Normal(0, σ_chase)     for each franchise f
```

The data decide the shrinkage through `σ_chase`. A franchise with many
rows gets an effect close to its own data; a franchise with few rows is
pulled towards the population mean (effect 0); a franchise with no rows
stays at the population mean with the full prior width. The fitted
`σ_chase` posterior mean is about 0.88 (89% interval roughly
[0.62, 1.23]) for M1 and M2, so teams genuinely differ — but the largest
estimated effects belong to short-lived franchises (Pune Warriors about
−1.70, Gujarat Lions about +1.11 as chasers) and should not be
over-interpreted. Partial pooling is also the *only* mechanism in this
project that lets the model score Gujarat Titans and Lucknow Super
Giants at all (see question 10).

## 3. Why hierarchical team effects?

"Hierarchical" here means the team effects are themselves modelled:
individual effects `eff_chase[f]` at the bottom, a population scale
`σ_chase` above them. The hierarchy does two things a flat set of team
dummies cannot:

1. **It learns how much teams differ.** `σ_chase` is a parameter with
   its own posterior, so the model reports its uncertainty about
   between-team variation instead of assuming it. If teams barely
   differed, the posterior of `σ_chase` would concentrate near 0 and
   the effects would shrink to nothing — the hierarchy can effectively
   turn itself off.
2. **It propagates that uncertainty into predictions.** A prediction
   for a new franchise draws a fresh effect from `Normal(0, σ_chase)`
   per posterior draw of `σ_chase`, so the predictive interval widens
   honestly (see `examples/06_uncertainty_analysis.py`: for the unseen
   franchises under M1, the mean 95% interval width is 0.13 in
   "population" mode but 0.45 in "new"/"conditional" mode).

M2 extends the hierarchy to the bowling side (`eff_bowl[b_i]` with its
own scale `σ_bowl`, posterior mean about 0.85). The crossed structure
says a chase is shaped by who is chasing *and* who is bowling — a
reasonable cricketing claim — but on the test seasons M2 performs worst
of the three models, so the extra structure does not earn its keep
out of sample. That negative result is itself a finding: see
`docs/validation.md`.

## 4. How were the priors selected — and what did the prior predictive checks actually show?

Honestly: the priors were chosen as "weakly informative" without
evidence, before any prior predictive check existed:

```
α ~ Normal(0, 2)
β_j ~ Normal(0, 1)          per feature
σ_chase, σ_bowl ~ HalfNormal(1)
eff ~ Normal(0, σ)
```

The prior predictive checks (`results/prior_predictive/`,
`examples/03_prior_predictive_checks.py`, 500 prior draws on the 15,731
training rows) show these priors are **much wider than "weakly
informative" suggests**:

- About 8–10% of implied win probabilities fall below 0.01 and about
  9–11% above 0.99 (M0: 8.2% / 8.9%; M1: 8.3% / 8.9%; M2: 9.8% /
  10.9%). Roughly a third of implied probabilities are more extreme
  than 0.05 or 0.95.
- The mean win proportion implied by a single prior draw has a 90%
  interval of 0.12–0.87 for M0 (0.15–0.86 for M1, 0.16–0.88 for M2):
  one prior draw can imply that chasers win 12% of games and another
  that they win 87%. The observed train win proportion, 0.5407, sits
  comfortably inside that range, so the prior does not rule the data
  out — but it barely constrains anything either.
- For M1, the `σ ~ HalfNormal(1)` prior implies a median
  between-franchise SD of about 0.58 on the logit scale — a typical
  franchise shifting the win probability by roughly 0.28 at a balanced
  game state (`η = 0`). Doubling the `σ` prior scale to HalfNormal(2)
  roughly doubles that spread (median SD about 1.15, implied
  probability spread about 0.52).

The reason eight individually reasonable priors combine into such a
wide implied distribution is the logistic transformation: `β_rrr`
alone has prior SD 1, and the standardised `rrr` feature reaches
extreme values (raw max 792), so `η` routinely reaches ±5 or more
before the data are seen. The priors should therefore be described as
*wide*, not weakly informative, in any honest write-up — and any future
revision of this project should start from a prior predictive check,
not from round-number prior scales.

The saving grace is that the posterior is insensitive to these choices:
the prior sensitivity analysis (`results/sensitivity/summary.json`,
refits at 500 tune + 500 draws) finds the maximum test-AUC spread is
0.0006 across `β` prior scales (1/2/3) and 0.0002 across `σ` prior
scales (0.5/1/2), the model ordering M0 > M1 > M2 holds in every
variant, and the `σ_chase` posterior moves only from 0.81 to 0.90 as
its prior scale goes from 0.5 to 2.0. The data overwhelm the prior —
which is reassuring for the conclusions, but does not retroactively
make the priors well-chosen. One coefficient does move: `β_rrr`
grows from about −6.9 to about −7.9 as the `β` prior widens, because
the `rrr` likelihood is weak relative to its extreme values; that
coefficient's magnitude is partly a prior artefact and should be
quoted with that caveat.

## 5. Why does season-based validation matter?

Cricket changes. Squads rebuild at auction, players retire, tactics
evolve, and two franchises in the test window did not exist in the
training window. A random split of rows would pretend the future looks
like the past and would leak: rows from the same match share a label,
so the same match would appear on both sides of the split. The
train/test split is therefore by season — train is seasons ≤ 2021
(15,731 rows), test is seasons ≥ 2022 (6,650 rows) — identical to the
Spark baseline split, so the baseline comparison is apples to apples.

Season-based validation is what exposes the project's central finding.
On the training seasons, LOO ranks the models M2 > M1 > M0 (elpd
−6100 / −6200 / −6500). On the held-out seasons the order reverses on
every metric (test AUC 0.897 / 0.891 / 0.886, log-loss 0.413 / 0.426 /
0.438, Brier 0.135 / 0.140 / 0.144). A random-split validation would
have hidden this, because the team effects would have been evaluated
on the same seasons they were estimated from. The forward-chaining CV
(`results/cv/`, train ≤2018 → test 2019, ≤2019 → 2020, ≤2020 → 2021)
gives the same message inside the training window: M0's mean AUC is
0.885 against M2's 0.879, with M2's calibration worse in every fold
(ECE 0.049 vs 0.056 on average). The team effects were already losing
their edge before 2022; the season holdout makes it decisive. See
`docs/validation.md`.

## 6. Why does match-level dependence matter?

One row is one over-state, but the label is a *match* outcome: all
~19 rows of a match (1,192 unique matches, mean 18.78 rows per match,
max 20) share the same label and are strongly correlated — as the chase
progresses the rows are just successive snapshots of one unfolding
event. Two consequences:

1. **The effective sample size is closer to 1,192 matches than to
   22,381 rows.** Any uncertainty statement that treats rows as
   independent overstates the information in the data. In particular,
   row-wise LOO (`az.compare`) treats the ~19 rows of a match as
   independent observations, so its standard errors (about 64 elpd
   units) are optimistic. The elpd gaps between models (140 and 450)
   are large enough that the ranking survives this, but the standard
   errors should never be quoted as if rows were independent.
2. **Validation must respect match boundaries.** The match-grouped
   5-fold CV (`GroupKFold` on `match_id`, train seasons only) exists
   for exactly this reason: no match appears in both train and test of
   a fold. Its results (mean AUC M0 0.884 ± 0.017, M1 0.888 ± 0.019,
   M2 0.880 ± 0.021) are close to the season-holdout numbers, which
   suggests the headline ranking is not an artefact of one particular
   split — though note the fold-to-fold spread (AUC 0.857–0.908) is
   wide, so any single fold would be a noisy witness.

The models themselves do not account for within-match correlation in
the likelihood: each row's Bernoulli term is treated as independent
given the features and team effects. That is a misspecification (see
`docs/model_assumptions.md` §3.1), and a match-level random effect or
a match-grouped likelihood would be a principled extension — at the
cost of a considerably harder model.

## 7. Why is AUC alone insufficient?

AUC measures ranking: given one chase the chasers eventually won and
one they lost, how often does the model assign the higher probability
to the winner? It says nothing about whether the probabilities mean
what they claim. A model can rank perfectly and still be useless as a
probability forecaster — for example, by reporting 0.51 for every win
and 0.49 for every loss (AUC 1.0, probabilities meaningless). This
project therefore reports, for every model on the test seasons:

| Metric | What it measures | M0 / M1 / M2 |
|---|---|---|
| AUC | Ranking | 0.897 / 0.891 / 0.886 |
| Log-loss | Whole-distribution accuracy (penalises confident errors) | 0.413 / 0.426 / 0.438 |
| Brier score | Mean squared probability error | 0.135 / 0.140 / 0.144 |
| Accuracy @ 0.5 | Hard-classification accuracy at the 0.5 threshold | 0.800 / 0.795 / 0.790 |
| ECE | Calibration (see question 8) | 0.056 / 0.060 / 0.065 |

All five agree on the ordering here, which strengthens the conclusion
— but they need not have agreed, and the accuracy column shows why the
extra metrics matter: accuracy barely distinguishes the models (0.800
vs 0.790) because the systematic under-prediction documented in
question 8 mostly moves probabilities within the same side of 0.5.
Accuracy alone would have hidden both the ranking differences and the
calibration failure. Log-loss and Brier are proper scoring rules: they
reward honest probabilities, not just correct orderings.

## 8. Why does calibration matter?

A win probability is a claim about frequency: if the model says 0.7
for a set of game states, chasers should win about 70% of those games.
Calibration is the check that the claim holds, and it fails here in a
way AUC cannot see. Expected calibration error (ECE) is the
bin-size-weighted mean absolute gap between observed and predicted win
rates over 10 equal-width probability bins. On the test seasons ECE is
0.056 (M0), 0.060 (M1), 0.065 (M2) — and the gap is not a shape problem
at the extremes, it is a *level shift*: the observed win rate exceeds
the predicted probability in **all 10 bins for all three models**. Mean
predicted probability is 0.452 / 0.448 / 0.444 against an observed win
rate of 0.508. The miscalibration is worst in the middle bins, where
the game is genuinely in the balance (M0, bin 0.4–0.5: predicted 0.451,
observed 0.571, n=427; bin 0.3–0.4: 0.348 vs 0.469, n=471), and
smallest at the extremes (bin 0.9–1.0: 0.959 vs 0.976).

Practical consequence: quoted win probabilities from any of the three
models are systematically too low on recent seasons by about 5–6 points
on average, and by about 10 points for genuinely balanced games. They
rank chases well (AUC about 0.89) but their absolute probabilities
should not be quoted without that caveat.

Why does this happen? The test rows' *features* look like harder
chases than the train average (the standardised features push `η`
down), while conditional on those features the 2022–2026 chasers win
more often than the 2008–2021 relationship implies — consistent with
temporal drift in how chases play out, not with a coding error (the
same computation reproduces the provenance metrics exactly). The
posterior predictive checks add a second, complementary view: on the
*training* data the models reproduce the overall win rate (observed
0.5407 vs replicated 0.5405–0.5406) but misallocate wins across game
situations — over-predicting with 8 wickets in hand (observed 0.605 vs
replicated 0.628–0.633), under-predicting with 0–20 runs needed
(0.823 vs 0.784–0.786) and with 150+ runs needed (0.300 vs
0.255–0.256). In-sample calibration (train ECE about 0.019) is far
better than test calibration (0.056–0.065): the miscalibration is a
transport failure, not a fitting failure.

## 9. How is posterior uncertainty interpreted?

Every prediction is a distribution, not a number. For a row, the
posterior draws of `p` are summarised by their mean, median and central
50/90/95% credible intervals (`prediction_summary` in
`ipl_bayes.inference`). A 95% credible interval [0.45, 0.65] means:
given the model and the training data, there is a 95% posterior
probability that the true win probability for this game state lies in
that range. Three distinctions matter:

- **Parameter uncertainty vs outcome uncertainty.** The interval above
  is uncertainty about `p`. The outcome itself is still a Bernoulli
  draw given `p`: even if `p` were known to be exactly 0.55, the match
  outcome would be a coin flip weighted 55/45. Replicated outcomes
  (`y_rep ~ Bernoulli(p)`, see `examples/06_uncertainty_analysis.py`)
  are far more spread out than `p` itself. Do not mistake a wide
  outcome distribution for a failing model — it is the game.
- **Narrower is not better.** The mean 95% interval width on test
  probabilities is 0.036 for M0, 0.131 for M1 and 0.210 for M2. M0's
  intervals are narrow because M0 ignores team uncertainty entirely,
  not because it knows more. The hierarchical models are honest about
  an uncertainty M0 pretends does not exist.
- **Intervals depend on the sampler being trustworthy.** The lowest
  ESS values in the real fits sit on the team effects and `α` (M1
  minimum bulk ESS 705), so the intervals carry Monte Carlo error of
  roughly 4% of the posterior SD on an effect mean. That is fine for
  the comparisons made here — interval widths differ by factors, not
  percent — but the team-effect intervals are the least precisely
  sampled quantities in the fits.

For the temporal model M3 the same logic applies with an extra layer:
test-season predictions extrapolate a random walk forward, so the
interval width grows with distance from 2021 (mean test 95% interval
width 0.778). An M3 point prediction for 2026 without its interval is
actively misleading.

## 10. How is the unseen-franchise problem handled?

Gujarat Titans and Lucknow Super Giants debuted in 2022, so they have
no training rows: 1,396 of the 6,650 test rows involve them as the
chasing team. A fixed-effects model cannot score these rows at all.
Partial pooling handles them by construction — their effects are
prior-driven (posterior = prior) — but *how* the prior is used in a
prediction is a choice, and the package reports all three modes
explicitly (`predict_probability_draws(..., team_mode=...)`):

| Mode | What it does | When to use it |
|---|---|---|
| `"population"` | Sets the team effect to 0: the average-team prediction. | "What if this were an average team?" |
| `"new"` | Draws a fresh effect per row from `Normal(0, σ)` using each posterior draw of `σ`. | The predictive distribution for a *new, unseen* franchise, propagating uncertainty in `σ`. |
| `"conditional"` (via `team_mode="posterior"`) | Uses the trace's own effect draws for that franchise — which equal prior draws, since no likelihood information exists. | The posterior of *this* franchise's effect. |

`"new"` and `"conditional"` coincide in distribution but differ in
meaning: one is the distribution for *a* new franchise, the other is
the posterior of *this* franchise's effect. The headline test metrics
use `"conditional"` (the trace's own draws). The widths differ
dramatically: for M1's unseen-franchise rows the mean 95% interval
width is 0.13 in population mode but 0.45 in new/conditional mode (for
M2: 0.17 vs 0.58). Reporting only the population mode would understate
the uncertainty for those teams by more than a factor of three. Point
metrics on the unseen rows are similar across modes (M1 AUC 0.882 in
all three; log-loss 0.469–0.476), so the mode matters for the intervals,
not the ranking — which is exactly why the intervals, not just the
means, are reported. Never silently treat an unseen team as an observed
team: every prediction for Gujarat Titans or Lucknow Super Giants
should name the mode that produced it.
