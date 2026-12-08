"""Tests for ipl_bayes.data: schema validation, split, franchise index.

All tests use the small synthetic frame from conftest.py; the real
22,381-row CSV is only touched by the port check.
"""

import pytest

from ipl_bayes.config import TRAIN_MAX_SEASON
from ipl_bayes.data import (
    REQUIRED_COLUMNS,
    franchise_index,
    load_chase_states,
    split_train_test,
)


def _write(tmp_path, df, name="data.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def test_valid_frame_loads(synthetic_csv):
    df = load_chase_states(synthetic_csv)
    assert len(df) == 24
    assert list(df.columns) == REQUIRED_COLUMNS
    # Historical name is collapsed to the canonical name on load.
    assert "Delhi Capitals" in set(df["chase_fran"])
    assert "Delhi Daredevils" not in set(df["chase_fran"])


def test_missing_column_raises(tmp_path, synthetic_frame):
    df = synthetic_frame.drop(columns=["rrr"])
    with pytest.raises(ValueError, match="missing required columns"):
        load_chase_states(_write(tmp_path, df))


def test_null_in_modelled_column_raises(tmp_path, synthetic_frame):
    df = synthetic_frame.copy()
    df.loc[0, "rrr"] = None
    with pytest.raises(ValueError, match="null values in modelled columns"):
        load_chase_states(_write(tmp_path, df))


def test_null_in_non_modelled_column_is_allowed(tmp_path, synthetic_frame):
    # ``venue`` is required to be present but is not a modelled column,
    # so a null there must not fail validation.
    df = synthetic_frame.copy()
    df.loc[0, "venue"] = None
    loaded = load_chase_states(_write(tmp_path, df))
    assert len(loaded) == 24


def test_label_not_binary_raises(tmp_path, synthetic_frame):
    df = synthetic_frame.copy()
    df.loc[0, "label"] = 2
    with pytest.raises(ValueError, match="label must be in"):
        load_chase_states(_write(tmp_path, df))


def test_bad_split_raises(tmp_path, synthetic_frame):
    df = synthetic_frame.copy()
    df.loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="split must be in"):
        load_chase_states(_write(tmp_path, df))


def test_non_integer_season_year_raises(tmp_path, synthetic_frame):
    df = synthetic_frame.copy()
    df["season_year"] = 2019.5
    with pytest.raises(ValueError, match="season_year must be integer"):
        load_chase_states(_write(tmp_path, df))


def test_empty_franchise_raises(tmp_path, synthetic_frame):
    df = synthetic_frame.copy()
    df.loc[0, "chase_fran"] = "   "
    with pytest.raises(ValueError, match="empty franchise names"):
        load_chase_states(_write(tmp_path, df))


def test_split_train_test_respects_season_rule(synthetic_frame):
    train, test = split_train_test(synthetic_frame)
    assert len(train) == 16
    assert len(test) == 8
    assert train["season_year"].max() <= TRAIN_MAX_SEASON
    assert test["season_year"].min() > TRAIN_MAX_SEASON
    assert set(train["split"]) == {"train"}
    assert set(test["split"]) == {"test"}
    # Fresh RangeIndex on both sides.
    assert list(train.index) == list(range(len(train)))
    assert list(test.index) == list(range(len(test)))


def test_split_train_test_unknown_value_raises(synthetic_frame):
    df = synthetic_frame.copy()
    df.loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="unknown split values"):
        split_train_test(df)


def test_split_train_test_empty_side_raises(synthetic_frame):
    train_only = synthetic_frame[synthetic_frame["split"] == "train"]
    with pytest.raises(ValueError, match="empty split"):
        split_train_test(train_only)


def test_split_train_test_missing_column_raises(synthetic_frame):
    df = synthetic_frame.drop(columns=["split"])
    with pytest.raises(ValueError, match="no 'split' column"):
        split_train_test(df)


def test_franchise_index_sorted_union(synthetic_csv):
    # Kolkata Knight Riders only ever bowls in this frame, and
    # Gujarat Titans / Lucknow Super Giants only ever chase: the
    # index must run over the sorted UNION of both sides.
    df = load_chase_states(synthetic_csv)
    chase_idx, bowl_idx, franchises = franchise_index(df)
    assert franchises == sorted(franchises)
    assert franchises == [
        "Chennai Super Kings",
        "Delhi Capitals",
        "Gujarat Titans",
        "Kolkata Knight Riders",
        "Lucknow Super Giants",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
    ]
    # Indices are consistent with the franchise list, row by row.
    fidx = {f: i for i, f in enumerate(franchises)}
    assert list(chase_idx) == [fidx[f] for f in df["chase_fran"]]
    assert list(bowl_idx) == [fidx[f] for f in df["bowl_fran"]]
    assert len(chase_idx) == len(bowl_idx) == len(df)


def test_franchise_index_does_not_rename(synthetic_frame):
    # Renaming is load_chase_states' job: franchise_index just
    # indexes the names it is given, so the raw frame still yields
    # the historical "Delhi Daredevils" slot.
    _, _, franchises = franchise_index(synthetic_frame)
    assert "Delhi Daredevils" in franchises
    assert "Delhi Capitals" not in franchises
