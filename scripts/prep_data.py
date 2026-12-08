"""Build the enriched modelling table for the PyMC IPL notebook.

Reads the BDS project's processed tables and adds normalized franchise
identities for the chasing and bowling sides:
  - chase_states.parquet: one row per completed over of each 2nd innings
    (live states only), with the match-state features and the label
    (1 = chasing team won).
  - deliveries.csv: innings-2 team = chasing team, innings-1 team = bowling
    team (the side that batted first bowls second).

Franchise renames are collapsed to one canonical name each
(Delhi Daredevils -> Delhi Capitals, Kings XI Punjab -> Punjab Kings,
Royal Challengers Bangalore -> Royal Challengers Bengaluru,
Rising Pune Supergiants -> Rising Pune Supergiant).

Output: data/ipl_chase_states.csv (22,381 rows).
Provenance: Cricsheet IPL ball-by-ball data (https://cricsheet.org),
flattened and engineered by the BDS 'Live IPL Win-Probability Engine'
project (src/01_parse_cricsheet.py, src/03_spark_features.py).

The BDS processed tables are NOT in this repo: pass their directory
with --bds-dir (or the IPL_BDS_DIR environment variable). The output
defaults to the repo's data/ipl_chase_states.csv.

Usage:
  python scripts/prep_data.py --bds-dir /path/to/bds-ipl/data/processed
"""

import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RENAME = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bds-dir",
        default=os.environ.get("IPL_BDS_DIR"),
        help="Directory holding chase_states.parquet + deliveries.csv "
        "(default: $IPL_BDS_DIR).",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "data", "ipl_chase_states.csv"),
        help="Output CSV path (default: data/ipl_chase_states.csv).",
    )
    args = ap.parse_args()
    if not args.bds_dir:
        ap.error(
            "pass --bds-dir or set IPL_BDS_DIR: the BDS processed "
            "tables are not in this repo"
        )
    bds = args.bds_dir
    out = args.out

    cs = pd.read_parquet(f"{bds}/chase_states.parquet")
    cs["match_id"] = cs["match_id"].astype(str)

    d = pd.read_csv(
        f"{bds}/deliveries.csv",
        usecols=["match_id", "innings", "inn_team"],
        dtype={"match_id": str},
    )
    chase = (
        d[d["innings"] == 2]
        .drop_duplicates("match_id")[["match_id", "inn_team"]]
        .rename(columns={"inn_team": "chasing_team"})
    )
    bowl = (
        d[d["innings"] == 1]
        .drop_duplicates("match_id")[["match_id", "inn_team"]]
        .rename(columns={"inn_team": "bowling_team"})
    )
    teams = chase.merge(bowl, on="match_id", how="outer")

    df = cs.merge(teams, on="match_id", how="left")
    assert df["chasing_team"].notna().all(), "rows missing chasing team"
    assert df["bowling_team"].notna().all(), "rows missing bowling team"
    df["chase_fran"] = df["chasing_team"].replace(RENAME)
    df["bowl_fran"] = df["bowling_team"].replace(RENAME)

    # train/test split identical to the Spark logreg baseline (model_metrics.json)
    df["split"] = df["season_year"].apply(lambda y: "train" if y <= 2021 else "test")

    df.to_csv(out, index=False)
    print(f"wrote {out}: {df.shape[0]} rows, {df.shape[1]} cols")
    print("franchises:", df["chase_fran"].nunique())
    print("train/test:", (df["split"] == "train").sum(), (df["split"] == "test").sum())
    print("label rate:", round(df["label"].mean(), 3))
    print(
        "test-only franchises:",
        sorted(
            set(df[df["split"] == "test"]["chase_fran"])
            - set(df[df["split"] == "train"]["chase_fran"])
        ),
    )


if __name__ == "__main__":
    main()
