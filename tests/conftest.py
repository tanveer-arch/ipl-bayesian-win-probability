"""Shared fixtures for the ipl_bayes test suite.

All unit tests run on small SYNTHETIC data built here; the real
22,381-row CSV is used only by the (slow, skipped-when-absent) port
check in ``test_port_check.py``. Sampling fixtures are session-scoped
so each tiny model is fitted once per pytest run and shared by every
slow test that needs it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipl_bayes.config import FEATURES
from ipl_bayes.inference import sample_model
from ipl_bayes.models import build_hierarchical, build_pooled
from ipl_bayes.models.dynamic import build_temporal

REPO_ROOT = Path(__file__).resolve().parents[1]

# Match specs for the synthetic frame: (match_id, season, split, target,
# label, chasing_team, bowling_team, chase_fran, bowl_fran).
_MATCHES = [
    (
        1000001,
        2019,
        "train",
        180,
        1,
        "Mumbai Indians",
        "Chennai Super Kings",
        "Mumbai Indians",
        "Chennai Super Kings",
    ),
    (
        1000002,
        2020,
        "train",
        200,
        0,
        "Chennai Super Kings",
        "Royal Challengers Bengaluru",
        "Chennai Super Kings",
        "Royal Challengers Bengaluru",
    ),
    (
        1000003,
        2021,
        "train",
        160,
        1,
        "Royal Challengers Bengaluru",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
        "Mumbai Indians",
    ),
    # Historical name on purpose: load_chase_states must rename it.
    (
        1000004,
        2021,
        "train",
        190,
        0,
        "Delhi Daredevils",
        "Kolkata Knight Riders",
        "Delhi Daredevils",
        "Kolkata Knight Riders",
    ),
    (
        1000005,
        2022,
        "test",
        170,
        1,
        "Gujarat Titans",
        "Mumbai Indians",
        "Gujarat Titans",
        "Mumbai Indians",
    ),
    (
        1000006,
        2023,
        "test",
        210,
        0,
        "Lucknow Super Giants",
        "Chennai Super Kings",
        "Lucknow Super Giants",
        "Chennai Super Kings",
    ),
]


def _synthetic_frame() -> pd.DataFrame:
    """24 rows: 6 matches x 4 overs, seasons 2019-2023."""
    rows = []
    for i, (
        mid,
        season,
        split,
        target,
        label,
        chase_team,
        bowl_team,
        chase_fran,
        bowl_fran,
    ) in enumerate(_MATCHES):
        for over in range(4):
            runs_so_far = 8 * (over + 1)
            wickets_lost = over % 3
            balls_remaining = 120 - 6 * (over + 1)
            rows.append(
                {
                    "match_id": mid,
                    "season_year": season,
                    "venue": "Some Stadium",
                    "over": over,
                    "target": target,
                    "runs_so_far": runs_so_far,
                    "wickets_lost": wickets_lost,
                    "balls_remaining": balls_remaining,
                    "runs_needed": target - runs_so_far,
                    "crr": runs_so_far / (over + 1),
                    "rrr": (target - runs_so_far) / (balls_remaining / 6),
                    "wickets_in_hand": 10 - wickets_lost,
                    "toss_win": i % 2,
                    "inn1_wickets": 4 + (i % 4),
                    "label": label,
                    "chasing_team": chase_team,
                    "bowling_team": bowl_team,
                    "chase_fran": chase_fran,
                    "bowl_fran": bowl_fran,
                    "split": split,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    """A small valid chase-states frame (24 rows, 20 columns)."""
    return _synthetic_frame()


@pytest.fixture
def synthetic_csv(tmp_path, synthetic_frame) -> Path:
    """The synthetic frame written to a CSV file."""
    path = tmp_path / "chase_states.csv"
    synthetic_frame.to_csv(path, index=False)
    return path


@pytest.fixture
def feature_pair():
    """Train/test frames with hand-computable means and sds.

    Train feature values are [1, 2, 3]-style progressions, so the
    train mean and (sample, ddof=1) sd are known by hand for every
    feature; the single test row sits exactly half a sd above each
    train mean (except toss_win, where it is 2/sqrt(3) sd above).
    """
    train = pd.DataFrame(
        {
            "target": [100, 200, 300],
            "balls_remaining": [60, 90, 120],
            "runs_needed": [10, 20, 30],
            "crr": [6.0, 8.0, 10.0],
            "rrr": [6.0, 9.0, 12.0],
            "wickets_in_hand": [4, 6, 8],
            "toss_win": [0, 1, 0],
            "inn1_wickets": [2, 4, 6],
        }
    )
    test = pd.DataFrame(
        {
            "target": [250],
            "balls_remaining": [105],
            "runs_needed": [25],
            "crr": [9.0],
            "rrr": [10.5],
            "wickets_in_hand": [7],
            "toss_win": [1],
            "inn1_wickets": [5],
        }
    )
    return train, test


@pytest.fixture(scope="session")
def tiny_X_y():
    """Tiny synthetic design: 24 rows, 8 features, 3 franchises.

    Session-scoped (read-only arrays) so the session-scoped trace
    fixtures below may depend on it. Returns (X, y, chase_idx,
    bowl_idx, season_idx) with ``season_idx`` in {0, 1, 2} (8 rows
    per season) for M3.
    """
    rng = np.random.default_rng(1)
    X = rng.normal(size=(24, len(FEATURES)))
    y = (X[:, 0] + rng.normal(size=24) > 0).astype(int)
    chase_idx = np.tile([0, 1, 2], 8)
    bowl_idx = np.tile([2, 1, 0], 8)
    season_idx = np.repeat([0, 1, 2], 8)
    return X, y, chase_idx, bowl_idx, season_idx


@pytest.fixture(scope="session")
def tiny_trace_m0(tiny_X_y):
    """Tiny M0 fit: draws=50, tune=50, chains=2 (slow)."""
    X, y, _, _, _ = tiny_X_y
    return sample_model(build_pooled(X, y), draws=50, tune=50, chains=2)


@pytest.fixture(scope="session")
def tiny_trace_m1(tiny_X_y):
    """Tiny M1 fit: draws=50, tune=50, chains=2 (slow)."""
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    model = build_hierarchical(
        X,
        y,
        chase_idx,
        bowl_idx,
        3,
        crossed=False,
        franchises=["A", "B", "C"],
    )
    return sample_model(model, draws=50, tune=50, chains=2)


@pytest.fixture(scope="session")
def tiny_trace_m2(tiny_X_y):
    """Tiny M2 fit: draws=50, tune=50, chains=2 (slow)."""
    X, y, chase_idx, bowl_idx, _ = tiny_X_y
    model = build_hierarchical(
        X,
        y,
        chase_idx,
        bowl_idx,
        3,
        crossed=True,
        franchises=["A", "B", "C"],
    )
    return sample_model(model, draws=50, tune=50, chains=2)


@pytest.fixture(scope="session")
def tiny_trace_m3(tiny_X_y):
    """Tiny M3 fit: draws=50, tune=50, chains=2 (slow)."""
    X, y, chase_idx, _, season_idx = tiny_X_y
    model = build_temporal(
        X, y, chase_idx, season_idx, 3, 3, franchises=["A", "B", "C"]
    )
    return sample_model(model, draws=50, tune=50, chains=2)
