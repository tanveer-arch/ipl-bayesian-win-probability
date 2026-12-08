# Model assumptions

Every assumption in the current implementation, taken from
`docs/audit.md` §3 plus the assumptions of the temporal model M3
(`src/ipl_bayes/models/dynamic.py`). Each entry states whether it is
**tested** (there is evidence for or against it in `results/`) or a
**limitation** (unexamined, or known to be false and carried anyway).
"Tested" does not mean "true" — it means the project has measured
something relevant to it.

## Data and design

### A1. One row = one completed over of a second innings (a chase); rows from the same match share the eventual label and are strongly correlated (~19 rows per match, 1,192 matches).
**Limitation.** The likelihood treats rows as independent Bernoulli
trials given features and team effects, which is false: the rows of a
match are successive snapshots of one unfolding event. The consequence
is overstated effective sample size — LOO standard errors are
optimistic and the likelihood is overconfident. Mitigations in place:
match-grouped CV (no match on both sides of a fold), season-based
holdout, and honest reporting of the LOO caveat. A match-level random
effect would address the assumption directly; it is future work.

### A2. Only *live* states are kept (runs still needed, balls remaining, wickets in hand); decided games and DLS-shortened matches were excluded upstream in the BDS project, not re-verified here.
**Limitation.** The exclusion was done when the BDS project built
`chase_states.parquet`; this repository takes it on trust. If a decided
game leaked into the table, its rows would be near-deterministic
(`p` near 0 or 1) and would distort both fitting and the Pareto-k
diagnostics. The 113–120 NaN Pareto-k rows (near-certain outcomes) are
consistent with genuinely extreme live states, not with leakage, but
that is circumstantial. Re-verifying the exclusion against the raw
Cricsheet deliveries is not possible from the committed CSV alone.

### A3. Label = 1 if the chasing team eventually won; the same label is attached to every over-state of a match.
**Tested (by construction).** This is the definition of the prediction
target, not an empirical claim. It is what makes rows of a match share
a label (A1) and what makes the task "predict the eventual winner from
the current state" rather than "predict the next over". Any use of the
model mid-match must remember the label is the *eventual* outcome, so
early-over probabilities are predictions about a distant event, not
about the next ball.

### A4. Train/test split is by season (≤2021 / ≥2022), identical to the Spark logistic-regression baseline, so the baseline comparison is apples to apples.
**Tested.** The split is enforced by the `split` column and validated by
`load_chase_states`; the Spark baseline used the same rule. The
comparison (M0 test AUC 0.897, Spark baseline 0.897) is therefore on
identical rows. The split is a *choice*, not a law: it tests transport
across seasons, which is the harder and more honest test (see
`docs/methodology.md` §5).

### A5. Venue is omitted (documented limitation); the Spark baseline used it.
**Limitation.** Venue is in the CSV but not in the models. Grounds
differ (boundaries, dew, pitch), so omitting venue is a real omission
— and it cuts against the Bayesian models in the baseline comparison,
since the Spark baseline used it and still only tied M0. Adding venue
as a (partially pooled) effect is listed under future work in the
README. No measurement in this repository quantifies how much venue
would help.

### A6. `toss_win` is a binary feature; no interaction terms; the model is additive on the logit scale.
**Tested — and the tests point against it.** The posterior predictive
checks find systematic misfits by game situation (8 wickets in hand:
observed 0.605 vs replicated 0.628–0.633; runs needed 0–20: 0.823 vs
0.784–0.786; 150+: 0.300 vs 0.255–0.256) that an additive model cannot
fix by adjusting coefficients — the shape is wrong, not the level.
Interactions (e.g. wickets × runs needed) or a non-linear term are the
natural next step; they are future work, not fitted here.

## Features

### A7. Eight numeric features, standardised using train mean/sd only: `target`, `balls_remaining`, `runs_needed`, `crr`, `rrr`, `wickets_in_hand`, `toss_win`, `inn1_wickets`.
**Tested.** Standardisation with train-only statistics is enforced by
`standardize` (which raises on zero-variance or missing features) and
re-applied per fold in the CV refits, so no test information leaks into
the features. The feature list itself is inherited from the BDS
project, not selected by this analysis — feature selection was never
done, so "these eight" is an assumption, not a finding.

### A8. `runs_so_far` and `wickets_lost` are dropped as exact linear duplicates (`runs_so_far = target − runs_needed`, `wickets_lost = 10 − wickets_in_hand`).
**Tested (algebraically).** The identities hold exactly in the data by
construction of the columns. Keeping either would make the design
matrix rank-deficient and the `β` coefficients unidentifiable. No
information is lost: the dropped columns are deterministic functions
of kept ones.

### A9. `rrr` is extremely skewed (max 792) and is standardised with mean/sd with no transformation — outliers stretch the standardised scale.
**Tested.** The raw max of 792 is verified in the data (253 rows have
`rrr > 100`), and the consequence is visible: `β_rrr` is the largest
coefficient (about −6.9 to −7.0) and the only one that moves materially
with the prior (about −6.9 at `β ~ Normal(0, 1)` to about −7.9 at
`β ~ Normal(0, 3)` in the sensitivity analysis). A log or winsorised
transform of `rrr` would reduce the outlier leverage; it was not tried.
Any reading of `β_rrr` as "the effect of required run rate" should
carry this caveat.

### A10. Features are mutually related (`crr`, `rrr`, `target`, `balls_remaining`, `runs_needed` are algebraically linked), so individual `β` coefficients are conditional associations, not causal effects.
**Limitation (structural).** The features are deterministic functions
of a smaller set of underlying quantities (runs, balls, wickets), so
no coefficient can be read as "the causal effect of changing X while
holding everything else fixed" — the "everything else" cannot change
independently. The models are predictive, not causal. Nothing in this
repository estimates a causal effect, and no coefficient should be
quoted as one.

## Teams

### A11. Four franchise renames are collapsed to one canonical name each (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, Royal Challengers Bangalore → Royal Challengers Bengaluru, Rising Pune Supergiants → Rising Pune Supergiant).
**Tested.** The renames are applied by `load_chase_states` and the
committed CSV already carries canonical names (applying them is a
no-op there). Collapsing is a substantive choice — it treats a renamed
franchise as the same team — but it is the standard treatment and the
alternative (treating pre- and post-rename as different teams) would
split already-thin histories further.

### A12. Team effects are static: one intercept per franchise for 2008–2026. No temporal structure.
**Tested — and the tests point against it.** This is the assumption the
results most clearly indict: static effects fit the training seasons
(LOO elpd −6100 for M2 vs −6500 for M0) but do not transport to
2022–2026 (test AUC 0.886 for M2 vs 0.897 for M0), and the
forward-chaining CV shows M2 already losing inside the training window.
The temporal model M3 was built to relax exactly this assumption; it
samples poorly and performs worse (test AUC 0.835), so the relaxation
as implemented does not rescue the idea — see A22–A27. The static
assumption is false; what is unresolved is what should replace it.

### A13. Test-only franchises (Gujarat Titans, Lucknow Super Giants) have no training rows; their effects are prior-driven (posterior = prior) and predictions for them use the population mean. This is partial pooling working as designed, not a bug.
**Tested.** Verified in the traces: the two franchises' effects sit at
the population mean (about 0.02, −0.04) with 89% intervals of roughly
±1.4 — the prior width — and ESS about 3600–4000. The uncertainty
consequence is measured: for M1's unseen-franchise rows the mean 95%
interval width is 0.13 in population mode vs 0.45 in new/conditional
mode. The assumption is therefore not just stated but quantified; the
open question is whether "population mean" is the right *point*
prediction for a debutant franchise, which no data in this repository
can answer.

### A14. Franchise indices run over all 15 franchises (train + test), so the model dimension is fixed at 15.
**Tested (by construction).** `franchise_index` takes the sorted union
of chasing and bowling franchises over the full table, so the dimension
is 15 even though only 13 franchises appear in train and 10 in test.
This is what makes A13 work mechanically: the test-only franchises
occupy slots in the parameter vector. If the table were ever extended
with a 16th franchise, the dimension would change and the traces would
not be comparable — the franchise list is part of the model, not just
metadata.

## Priors and sampling

### A15. `α ~ Normal(0, 2)`, `β ~ Normal(0, 1)` per feature, `σ_chase ~ HalfNormal(1)`, `σ_bowl ~ HalfNormal(1)`, `eff ~ Normal(0, σ)`. No prior predictive check was performed; these scales were chosen as "weakly informative" without evidence.
**Tested — retrospectively, and the label was wrong.** The prior
predictive checks (done after the fact, in
`results/prior_predictive/`) show the priors are wide, not weakly
informative: about 8–10% of implied probabilities below 0.01, about
9–11% above 0.99, and a per-draw mean win proportion with a 90%
interval of roughly 0.12–0.87 for M0. The posterior is nevertheless
insensitive to the prior scales (max test-AUC spread 0.0006 across
`β` scales, 0.0002 across `σ` scales), so the conclusions do not hinge
on the choice — but the description "weakly informative" should not be
repeated. See `docs/methodology.md` §4.

### A16. NUTS, 4 chains, 1000 tune + 1000 draws, `target_accept=0.9`, seed 42. `log_likelihood=True` so LOO is computable.
**Tested.** Convergence is measured, not assumed: R-hat max 1.003 /
1.006 / 1.006, minimum bulk ESS 1807 / 705 / 777, 0 divergences (M0 /
M1 / M2). The lowest ESS values sit on the team effects and `α`, which
is expected (weak identification, trade-off with `α`). Seed 42 is used
for every fit, so sampling is reproducible in principle; exact
bit-for-bit reproduction across machines is not guaranteed by PyMC and
is not claimed.

## Evaluation

### A17. Row-wise LOO (`az.compare`) treats rows as independent — the effective sample size is overstated and LOO standard errors are optimistic.
**Tested (in the sense that the size of the problem is quantified).**
The effective number of independent units is closer to 1,192 matches
than 15,731 rows. The LOO gaps (140 and 450 elpd units, with SEs of
the difference of 16 and 29) are large enough that the ranking
survives the optimism, but the SEs should not be quoted as if rows
were independent. A match-grouped LOO (leave-one-match-out) would be
the correct comparison; it was not computed. See `docs/validation.md`.

### A18. Test metrics use the posterior-mean probability (one point summary). No credible intervals, no calibration-error number, no accuracy at a documented threshold.
**Superseded.** This was true of the original notebook and
`results.json`. The transformation adds all three: credible intervals
via `prediction_summary` (mean 95% interval widths 0.036 / 0.131 /
0.210 on test for M0 / M1 / M2), calibration error (test ECE 0.056 /
0.060 / 0.065), and accuracy at the documented 0.5 threshold (0.800 /
0.795 / 0.790). The headline metrics in `results.json` are still the
posterior-mean summaries, and are still quoted as such.

### A19. No match-grouped, season-based, or forward-chaining validation exists yet. A random row split would leak (same match in train and test) and must never be used without addressing it.
**Superseded.** All three now exist under `results/cv/` (31 of 31
planned refits complete: match-grouped 5-fold 15/15, forward chaining
6/6, leave-one-season-out 10/10). A random row split is still never
used. See `docs/validation.md` for the numbers; the remaining gap is
that no M1 forward-chaining or LOSO fits exist.

## Reproducibility gaps (audit §3.20–25)

### A20. `scripts/prep_data.py` has hardcoded absolute paths and cannot regenerate the CSV on another machine. The CSV is committed, so prep is optional — but the script is broken as shipped.
**Superseded — fixed in the integration pass.** `scripts/prep_data.py`
now takes `--bds-dir` / `--out` arguments (or the `IPL_BDS_DIR`
environment variable) and defaults the output to the repo's
`data/ipl_chase_states.csv`; no absolute paths remain in it
(verified: `grep -rn /home/hatch` over `src/ scripts/ examples/
tests/` returns nothing). The BDS input tables are still not in this
repo, so the committed CSV remains the canonical artefact — but the
script itself is portable now. See `docs/reproducibility.md`.

### A21. `scripts/build_notebook.py` has a hardcoded absolute `NB_PATH` pointing at the original folder, not the publish folder.
**Superseded — fixed in the integration pass.** `NB_PATH` is now
resolved relative to the repository root
(`notebooks/exploratory_analysis.ipynb`), and the same pass removed
the hardcoded trace paths from `scripts/analysis_calibration.py`,
`scripts/run_ppc.py` and `scripts/compare_loo.py` (they now read the
repo's `results/`, overridable with `IPL_TRACES_DIR`).

### A22. The notebook loads traces from `results/fit_M*.nc` by default, but the traces are not in the publish folder (only in the original folder). A clean clone cannot execute the notebook without first running `fit_models.py` (~30 min) or copying the traces in.
**Partly superseded.** The traces are now copied into the publish
folder's `results/` (gitignored, ~1.5 GB total), so the working tree
runs end to end — but a *clean clone* still has no traces, because
they are not committed. The examples in this repository handle that
case by skipping gracefully with a clear message; the notebook does
not. See `docs/reproducibility.md`.

### A23. The notebook and `fit_models.py` duplicate `build_model` and the posterior-mean-probability code inline — the same math in two places, able to drift apart.
**Superseded.** The package (`src/ipl_bayes/`) is now the single
implementation. The port check reproduces the `results.json` test
metrics exactly (to within 1e-9) from the package code applied to the
existing traces, so the duplication is resolved for M0/M1/M2. The
original notebook is kept as a provenance record and is not rewritten.

### A24. No dependency pinning in-repo: the README install command lists package names without versions.
**Superseded.** `pyproject.toml` pins `pymc==6.4.0` and
`arviz==1.3.0` with lower bounds on numpy/pandas/scikit-learn/
matplotlib. The original fits were run and verified with Python
3.12.3, PyMC 6.4.0, ArviZ 1.3.0, NumPy 2.5.5, pandas 3.1.2,
scikit-learn 1.9.1.

### A25. `results.json` is written by `fit_models.py` with no provenance stamp (no versions, no seed, no sampling config recorded in the file).
**Limitation (unchanged, by design).** `results/results.json` is never
modified — it is the provenance record of the original fits, and
adding a stamp to it now would falsify the record. Provenance for the
original fits lives in `docs/audit.md` and `docs/reproducibility.md`
instead. New result files (sensitivity, CV, PPC, M3) record their own
sampling configuration in their JSON.

## M3 — temporal team strength (new model)

M3 replaces the static chasing-team effect with a Gaussian random walk
over seasons (`src/ipl_bayes/models/dynamic.py`). Its assumptions:

### A26. Team strength evolves as a random walk: this season's strength is last season's plus a small unpredictable change — smooth evolution, no mean reversion, no trend.
**Tested — and the fit does not support it as implemented.** The walk
scale posterior is `σ_walk` mean 1.37 (95% interval [1.17, 1.62]) —
large, not small — and the per-season spread of franchise effects
grows from 0.94 in 2008 to 1.61 in 2021, i.e. the walk mostly
accumulates variance rather than tracking smooth evolution. A genuine
rebuild (e.g. a franchise changing most of its squad in one off-season)
would take the walk several seasons to absorb, and it would lag. The
random-walk form is a modelling choice, not a fact about cricket.

### A27. Franchises absent in some seasons are prior-driven: the walk interpolates through gaps (e.g. Chennai Super Kings absent 2016–2017, Kochi Tuskers Kerala only in 2011).
**Limitation.** In a zero-row franchise × season cell the effect is
just the previous season's effect plus a `σ_walk` increment — an
assumption, not a measurement. With 14 seasons × 15 franchises = 210
effect parameters against many empty cells, a substantial share of the
walk is interpolation. This is honest in the sense that the intervals
widen accordingly, but the "effect" in those cells carries no
information from data.

### A28. The global intercept `α` and the average level of the walk are only weakly separated (level confounding).
**Tested.** The minimum bulk ESS in the M3 fit is 317 and sits on
`α`; the maximum R-hat is 1.0129, on
`eff_chase_season[2, Kochi Tuskers Kerala]`. Shifting all effects by a
constant and shifting `α` the other way leaves the likelihood nearly
unchanged, and the `Normal(0, σ_init)` initial condition anchors the
level only softly. This confounding is part of why M3 is reported as
not reliable (`"reliable": false` in `results/m3_fit_summary.json`).

### A29. Test seasons 2022–2026 require extrapolating the walk forward; variance grows linearly with distance from 2021.
**Tested.** The extrapolation is implemented per posterior draw in
`temporal_predict_probability_draws` (fresh `Normal(0, σ_walk)`
increments per step), and the consequence is measured: the mean test
95% interval width is 0.778 — nearly the whole [0, 1] range on
average — and test AUC is 0.835 with log-loss 0.500 and Brier 0.169,
worse than every static model on every metric. M3's LOO elpd of
−5533 looks better than M2's −6100, but that is an in-sample
comparison on a model with 109 effective parameters against a model
with 32.5, and M3's trace was not saved, so the LOO number cannot be
recomputed from a stored trace. M3 is reported as a cautionary result,
not a success.

### A30. Only the chasing-team effect walks; the bowling side is folded into the static part.
**Limitation.** M3 is a temporal extension of M1, not of M2. If
bowling strength also drifts over seasons — and there is no reason to
think it does not — M3 attributes that drift to the chasing walk or to
noise. Extending the walk to the bowling side would roughly double the
effect parameters and was not attempted given M3's already-poor
diagnostics.
