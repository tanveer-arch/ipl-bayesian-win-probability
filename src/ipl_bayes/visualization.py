"""Visualisation: thin wrappers over ArviZ / matplotlib.

No new statistics are computed here. Every function takes already
computed quantities (probabilities, calibration tables, traces) and
returns a ``matplotlib.figure.Figure``; callers save it (SVG under
``results/diagnostics/`` or ``results/cv/``).
"""

from __future__ import annotations

import arviz as az
import matplotlib.pyplot as plt
import pandas as pd


def plot_calibration(
    calib_df: pd.DataFrame, *, title: str = "Reliability diagram", ax=None
):
    """Reliability diagram: binned observed rate vs mean predicted prob.

    ``calib_df`` is the output of
    ``evaluation.calibration_curve_data``. Empty bins are skipped. The
    diagonal is perfect calibration; points above it mean the model
    under-predicts (outcomes more frequent than forecast), below it the
    model over-predicts.
    """
    fig, ax = plt.subplots() if ax is None else (ax.figure, ax)
    d = calib_df[calib_df["n"] > 0]
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.plot(d["mean_predicted"], d["observed_rate"], "o-", label="Model")
    for _, r in d.iterrows():
        ax.annotate(
            f"n={int(r['n'])}",
            (r["mean_predicted"], r["observed_rate"]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed win rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_roc(y_true, p_mean, *, title: str = "ROC curve", ax=None):
    """ROC curve from true labels and predicted probabilities."""
    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(y_true, p_mean)
    auc = roc_auc_score(y_true, p_mean)
    fig, ax = plt.subplots() if ax is None else (ax.figure, ax)
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_team_effects(
    trace: az.InferenceData,
    var_name: str = "eff_chase",
    *,
    title: str = "Team effects (94% HDI)",
    ax=None,
):
    """Forest plot of a team-effect variable with HDIs (via ArviZ).

    Delegates to ``az.plot_forest``; the HDI level is ArviZ's default
    94%. Requires the trace to carry labelled ``franchise`` coordinates
    (as the package model builders set); falls back to plain indices.
    """
    fig, ax = plt.subplots(figsize=(8, 6)) if ax is None else (ax.figure, ax)
    az.plot_forest(trace, var_names=[var_name], combined=True, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_trace(trace: az.InferenceData, var_names=None, **kwargs):
    """Trace plot delegating to ``az.plot_trace``."""
    return az.plot_trace(trace, var_names=var_names, **kwargs)


def plot_rank(trace: az.InferenceData, var_names=None, **kwargs):
    """Rank plot delegating to ``az.plot_rank``."""
    return az.plot_rank(trace, var_names=var_names, **kwargs)


def plot_posterior(trace: az.InferenceData, var_names=None, **kwargs):
    """Posterior density plot delegating to ``az.plot_posterior``."""
    return az.plot_posterior(trace, var_names=var_names, **kwargs)
