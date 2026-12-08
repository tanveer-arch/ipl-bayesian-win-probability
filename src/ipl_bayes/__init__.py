"""Bayesian win-probability models for IPL chases.

One row is one completed over of a second innings; the label is 1 if the
chasing team eventually won. Models:

* M0 pooled — :func:`ipl_bayes.models.build_pooled`
* M1 chasing-team intercept — :func:`ipl_bayes.models.build_hierarchical`
  with ``crossed=False``
* M2 crossed chasing + bowling intercepts — ``crossed=True``

Public API: :func:`load_chase_states`, :func:`split_train_test`,
:func:`franchise_index`, :func:`standardize`, :func:`build_pooled`,
:func:`build_hierarchical`, :func:`sample_model`, :func:`load_trace`,
:func:`predict_probability_draws`, :func:`prediction_summary`, plus the
constants in :mod:`ipl_bayes.config` and the feature documentation in
:mod:`ipl_bayes.features`.
"""

from .config import (
    FEATURES,
    FRANCHISE_RENAMES,
    N_CHAINS,
    N_DRAWS,
    N_TUNE,
    SAMPLING,
    SEED,
    TARGET_ACCEPT,
    TRAIN_MAX_SEASON,
)
from .data import franchise_index, load_chase_states, split_train_test
from .features import DROPPED_FEATURES, FEATURE_DESCRIPTIONS
from .inference import (
    load_trace,
    predict_probability_draws,
    prediction_summary,
    sample_model,
)
from .models import build_hierarchical, build_pooled
from .preprocessing import standardize

__version__ = "0.1.0"

__all__ = [  # noqa: RUF022  # grouped by module section, not alphabetical
    "__version__",
    # config
    "FEATURES",
    "FRANCHISE_RENAMES",
    "SAMPLING",
    "SEED",
    "TRAIN_MAX_SEASON",
    "N_CHAINS",
    "N_DRAWS",
    "N_TUNE",
    "TARGET_ACCEPT",
    # features
    "FEATURE_DESCRIPTIONS",
    "DROPPED_FEATURES",
    # data
    "load_chase_states",
    "split_train_test",
    "franchise_index",
    # preprocessing
    "standardize",
    # models
    "build_pooled",
    "build_hierarchical",
    # inference
    "sample_model",
    "load_trace",
    "predict_probability_draws",
    "prediction_summary",
]
