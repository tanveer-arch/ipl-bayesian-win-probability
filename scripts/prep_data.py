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
"""
import pandas as pd

BDS = "/home/hatch/workspace/bds-ipl/data/processed"
OUT = "/home/hatch/workspace/pymc-ipl-notebook/data/ipl_chase_states.csv"

RENAME = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


def main():
    cs = pd.read_parquet(f"{BDS}/chase_states.parquet")
    cs["match_id"] = cs["match_id"].astype(str)

    d = pd.read_csv(
        f"{BDS}/deliveries.csv",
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

    df.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {df.shape[0]} rows, {df.shape[1]} cols")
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
