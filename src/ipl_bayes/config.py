"""Project-wide configuration for the IPL Bayesian win-probability models.

Single source of truth for the feature list, the train/test split rule,
the sampling configuration and the franchise renames. Every other module
imports from here so the numbers in the notebook, ``scripts/fit_models.py``
and this package cannot drift apart.
"""

FEATURES: list[str] = [
    "target",
    "balls_remaining",
    "runs_needed",
    "crr",
    "rrr",
    "wickets_in_hand",
    "toss_win",
    "inn1_wickets",
]
"""The eight modelled features, in the original order.

``runs_so_far`` and ``wickets_lost`` are deliberately absent: they are
exact linear duplicates of modelled features
(``runs_so_far = target - runs_needed``,
``wickets_lost = 10 - wickets_in_hand``). See :mod:`ipl_bayes.features`.
"""

SEED: int = 42
"""Random seed used for every fit, so sampling is reproducible."""

TRAIN_MAX_SEASON: int = 2021
"""Train/test split: seasons ``<= TRAIN_MAX_SEASON`` are train,
seasons ``> TRAIN_MAX_SEASON`` are test. Identical to the Spark
logistic-regression baseline split, so the baseline comparison is
apples to apples."""

SAMPLING: dict = {
    "draws": 1000,
    "tune": 1000,
    "chains": 4,
    "target_accept": 0.9,
}
"""Default NUTS sampling configuration (see :func:`ipl_bayes.inference.sample_model`)."""

N_DRAWS: int = SAMPLING["draws"]
N_TUNE: int = SAMPLING["tune"]
N_CHAINS: int = SAMPLING["chains"]
TARGET_ACCEPT: float = SAMPLING["target_accept"]

FRANCHISE_RENAMES: dict[str, str] = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
"""Historical franchise names collapsed to one canonical name each.

Applied by :func:`ipl_bayes.data.load_chase_states`. The committed CSV
already carries the canonical names, so applying the renames there is a
no-op; it only matters if the table is ever rebuilt from raw team names.
"""
