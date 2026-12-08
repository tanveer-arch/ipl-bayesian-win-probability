"""Load and validate the IPL chase-states modelling table.

The committed CSV (``data/ipl_chase_states.csv``) is the canonical
artefact: one row per completed over of a second innings (a chase), 22,381
rows x 20 columns, 0 nulls, seasons 2008-2026. See ``data/README.md`` for
provenance and for why ``scripts/prep_data.py`` cannot regenerate it as
shipped.

Validation policy: fail loudly, never silently drop rows. Any schema
violation raises :class:`ValueError` with a message naming the problem.
"""

import numpy as np
import pandas as pd

from .config import FEATURES, FRANCHISE_RENAMES

REQUIRED_COLUMNS: list[str] = [
    "match_id",
    "season_year",
    "venue",
    "over",
    "target",
    "runs_so_far",
    "wickets_lost",
    "balls_remaining",
    "runs_needed",
    "crr",
    "rrr",
    "wickets_in_hand",
    "toss_win",
    "inn1_wickets",
    "label",
    "chasing_team",
    "bowling_team",
    "chase_fran",
    "bowl_fran",
    "split",
]
"""All 20 columns the committed CSV must carry."""

MODELLED_COLUMNS: list[str] = FEATURES + [
    "label",
    "split",
    "season_year",
    "chase_fran",
    "bowl_fran",
]
"""Columns the models actually use; these must contain no nulls.

Non-modelled columns (``venue``, ``runs_so_far``, ...) are required to be
present so the file is recognisably the modelling table, but nulls in
them are not checked here.
"""


def load_chase_states(path) -> pd.DataFrame:
    """Load and strictly validate the chase-states CSV.

    Parameters
    ----------
    path : str or path-like
        Path to ``ipl_chase_states.csv``.

    Returns
    -------
    pd.DataFrame
        The validated table (22,381 rows x 20 columns for the committed
        file). Historical franchise names are collapsed via
        :data:`ipl_bayes.config.FRANCHISE_RENAMES` (a no-op on the
        committed CSV, which already carries canonical names).

    Raises
    ------
    ValueError
        If a required column is missing; if any modelled column contains
        nulls; if ``label`` is not in {0, 1}; if ``split`` is not in
        {"train", "test"}; if ``season_year`` is not integer; or if a
        franchise column contains empty / missing strings.
    """
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    null_counts = df[MODELLED_COLUMNS].isna().sum()
    bad_nulls = null_counts[null_counts > 0]
    if not bad_nulls.empty:
        raise ValueError(
            "null values in modelled columns (refusing to drop rows): "
            + ", ".join(f"{c}={int(n)}" for c, n in bad_nulls.items())
        )

    if not set(pd.unique(df["label"])).issubset({0, 1}):
        raise ValueError(
            f"label must be in {{0, 1}}, got {sorted(pd.unique(df['label']).tolist())}"
        )

    if not set(pd.unique(df["split"])).issubset({"train", "test"}):
        raise ValueError(
            f"split must be in {{'train', 'test'}}, "
            f"got {sorted(pd.unique(df['split']).tolist())}"
        )

    if not pd.api.types.is_integer_dtype(df["season_year"]):
        raise ValueError(
            f"season_year must be integer dtype, got {df['season_year'].dtype}"
        )

    for col in ("chase_fran", "bowl_fran"):
        values = df[col].astype(str).str.strip()
        if (values == "").any():
            raise ValueError(f"{col} contains empty franchise names")
        if (values.str.lower() == "nan").any():
            raise ValueError(f"{col} contains missing franchise names")

    df["chase_fran"] = df["chase_fran"].replace(FRANCHISE_RENAMES)
    df["bowl_fran"] = df["bowl_fran"].replace(FRANCHISE_RENAMES)
    return df


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the validated table into train and test frames.

    Uses the ``split`` column, which encodes the season rule
    (train = seasons ``<= TRAIN_MAX_SEASON`` (2021), test = seasons
    ``> TRAIN_MAX_SEASON``). The split is by season, never by row: rows
    from the same match share a label, so a random row split would leak.
    Both frames are returned with a fresh ``RangeIndex``.

    Raises
    ------
    ValueError
        If ``split`` contains values other than "train"/"test", or if
        either side of the split is empty.
    """
    if "split" not in df.columns:
        raise ValueError("dataframe has no 'split' column")
    unknown = set(pd.unique(df["split"])) - {"train", "test"}
    if unknown:
        raise ValueError(f"unknown split values: {sorted(unknown)}")
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    if len(train) == 0 or len(test) == 0:
        raise ValueError(f"empty split: train={len(train)} rows, test={len(test)} rows")
    return train, test


def franchise_index(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Map franchise names to integer indices over ALL franchises.

    Parameters
    ----------
    df : pd.DataFrame
        The full (train + test) validated table.

    Returns
    -------
    chase_idx, bowl_idx : np.ndarray of int
        Per-row franchise indices for the chasing and bowling sides.
    franchises : list[str]
        The sorted union of chasing and bowling franchise names (15 for
        the committed data). Indices run over this list, so the model
        dimension is fixed at 15 even though only 13 franchises appear in
        train and 10 in test. Test-only franchises (Gujarat Titans,
        Lucknow Super Giants) have no training rows; their effects are
        prior-driven (posterior = prior) — partial pooling working as
        designed, not a bug.
    """
    franchises = sorted(
        set(pd.unique(df["chase_fran"])) | set(pd.unique(df["bowl_fran"]))
    )
    fidx = {f: i for i, f in enumerate(franchises)}
    chase_idx = df["chase_fran"].map(fidx).to_numpy(dtype=int)
    bowl_idx = df["bowl_fran"].map(fidx).to_numpy(dtype=int)
    return chase_idx, bowl_idx, franchises
