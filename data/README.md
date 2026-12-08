# Data — `ipl_chase_states.csv`

## What it is

One row per completed over of a second innings (a chase) in the Indian
Premier League, seasons 2008–2026: **22,381 rows × 20 columns, 0 nulls**.

| Column | Meaning |
|---|---|
| `match_id` | Match identifier (1,192 unique matches) |
| `season_year` | IPL season (2008–2026) |
| `venue` | Ground (not modelled — documented limitation) |
| `over` | Over number within the chase |
| `target` | Runs the chasing team must score to win |
| `runs_so_far`, `wickets_lost` | Chase progress so far (dropped from the models — exact linear duplicates of modelled features) |
| `balls_remaining`, `runs_needed` | Balls left / runs still required |
| `crr`, `rrr` | Current / required run rate |
| `wickets_in_hand`, `toss_win`, `inn1_wickets` | Batting resources left / toss / first-innings wickets lost |
| `label` | 1 if the chasing team eventually won, else 0 (mean 0.5311) |
| `chasing_team`, `bowling_team` | Team names as recorded on the day |
| `chase_fran`, `bowl_fran` | Canonical franchise names (after the 4 renames in `ipl_bayes.config.FRANCHISE_RENAMES`) |
| `split` | `train` (seasons ≤ 2021, 15,731 rows) / `test` (seasons ≥ 2022, 6,650 rows) |

15 franchises after renames; 13 in train, 10 in test. Test-only
franchises (Gujarat Titans, Lucknow Super Giants, debuted 2022) have no
training rows — their team effects are prior-driven by design.

## Provenance

Source: **Cricsheet** IPL ball-by-ball data (https://cricsheet.org),
flattened and engineered by the BDS project *"Live IPL Win-Probability
Engine"* (`src/01_parse_cricsheet.py`, `src/03_spark_features.py`), which
produced `chase_states.parquet` (one row per completed over of each 2nd
innings, live states only) and `deliveries.csv` (innings-2 team = chasing
team, innings-1 team = bowling team). `scripts/prep_data.py` merged those
tables, added the canonical franchise columns and the season-based
train/test split to produce this CSV.

## Reproducibility warning

**`scripts/prep_data.py` is portable, but its inputs are not in this
repository.** It takes `--bds-dir` / `--out` arguments (or the
`IPL_BDS_DIR` environment variable) and defaults its output to this
file, so the script itself runs on any machine — but the BDS input
tables are not committed here, so this CSV cannot be regenerated
from a clean clone alone. The committed CSV is therefore the
canonical artefact: all modelling, fitting and evaluation in this repo
read it directly, and `ipl_bayes.data.load_chase_states` validates its
schema strictly (fail loudly, never silently drop rows) rather than
rebuilding it.
