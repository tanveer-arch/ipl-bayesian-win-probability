"""Port check (slow, skipped when traces are absent).

The ported package code, applied to the EXISTING traces in
``results/fit_M{0,1,2}.nc``, must reproduce the test metrics in the
provenance record ``results/results.json`` to within 1e-9 — the same
computation (posterior-mean probability, then sklearn AUC / log-loss /
Brier), the same traces. This file never refits anything and never
modifies ``results.json``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ipl_bayes import (
    FEATURES,
    franchise_index,
    load_chase_states,
    split_train_test,
    standardize,
)
from ipl_bayes.evaluation import evaluate_probabilities
from ipl_bayes.inference import load_trace, predict_probability_draws

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = ("M0", "M1", "M2")
TOL = 1e-9


@pytest.mark.slow
def test_port_check_reproduces_results_json():
    trace_paths = {name: REPO_ROOT / "results" / f"fit_{name}.nc" for name in MODELS}
    missing = [n for n, p in trace_paths.items() if not p.exists()]
    if missing:
        pytest.skip(f"traces absent, cannot port-check: {missing}")

    with open(REPO_ROOT / "results" / "results.json") as f:
        ref = json.load(f)

    df = load_chase_states(REPO_ROOT / "data" / "ipl_chase_states.csv")
    train, test = split_train_test(df)
    _, X_test, _, _ = standardize(train, test, FEATURES)
    # Franchise indices run over the FULL frame (train + test), so
    # test-only franchises occupy the same slots the original fits
    # used; slice them to the test rows afterwards.
    chase_idx, bowl_idx, franchises = franchise_index(df)
    assert franchises == ref["franchises"]
    assert len(train) == 15731
    assert len(test) == 6650
    is_train = (df["split"] == "train").to_numpy()
    cte, bte = chase_idx[~is_train], bowl_idx[~is_train]
    y_test = test["label"].to_numpy()

    for name in MODELS:
        trace = load_trace(trace_paths[name])
        p_draws = predict_probability_draws(
            trace, X_test, cte, bte, team_mode="posterior"
        )
        assert p_draws.shape == (4000, 6650)  # 4 chains x 1000 draws
        assert np.all((p_draws >= 0) & (p_draws <= 1))
        metrics = evaluate_probabilities(y_test, p_draws.mean(axis=0))
        for key in ("auc", "log_loss", "brier"):
            assert metrics[key] == pytest.approx(
                ref["models"][name]["test"][key], abs=TOL
            ), (
                f"{name} {key}: got {metrics[key]}, expected {ref['models'][name]['test'][key]}"
            )
