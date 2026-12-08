"""Aggregate per-fold CV JSONs into results/cv/summary.md + figures.

Rerunnable: reads whatever <scheme>_<model>_<fold>.json files exist and
summarises only those. Never claims a fit ran if its JSON is absent.
Usage: pymc-venv python scripts/summarize_cv.py
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PUBLISH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CV = os.path.join(PUBLISH, "results", "cv")

SCHEMES = {
    "grouped5": (
        "Match-grouped 5-fold CV on train seasons only "
        "(GroupKFold on match_id; 15 fits planned)"
    ),
    "forward": (
        "Forward chaining, expanding windows "
        "(<=2018->2019, <=2019->2020, <=2020->2021; 6 fits planned)"
    ),
    "loso": (
        "Leave-one-season-out over test seasons 2022-2026 "
        "(train = all other seasons; season-heterogeneity check, "
        "NOT a forecasting evaluation; 10 fits planned)"
    ),
}
PLANNED = {"grouped5": 15, "forward": 6, "loso": 10}


def md_table(df, floatfmt=".4f"):
    """Minimal markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:{floatfmt}}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


def main():
    recs = []
    for path in sorted(glob.glob(os.path.join(CV, "*.json"))):
        if os.path.basename(path) == "summary.json":
            continue
        with open(path) as f:
            recs.append(json.load(f))
    if not recs:
        print("no CV results yet")
        return
    df = pd.json_normalize(recs)
    df.to_csv(os.path.join(CV, "summary_table.csv"), index=False)
    with open(os.path.join(CV, "summary.json"), "w") as f:
        json.dump(recs, f, indent=2)

    counts = ", ".join(
        f"{s}: {sum(1 for r in recs if r['scheme'] == s)}/{PLANNED[s]}" for s in PLANNED
    )
    lines = [
        "# Cross-validation results (refits at reduced sampling)",
        "",
        (
            "Sampling for every refit: tune=500, draws=500, chains=4, "
            "target_accept=0.9, seed=42, `log_likelihood=True`; model = "
            "original `scripts/fit_models.py::build_model`; features "
            "standardised with fold-train mean/sd; metrics on "
            "posterior-mean probabilities. Full traces NOT saved."
        ),
        "",
        f"Fits completed: {len(recs)} of 31 planned ({counts}).",
        "",
    ]
    for scheme, desc in SCHEMES.items():
        sub = [r for r in recs if r["scheme"] == scheme]
        lines.append(f"## {scheme} — {desc}")
        lines.append("")
        if not sub:
            lines.append("No fits completed yet.")
            lines.append("")
            continue
        rows = []
        for r in sorted(sub, key=lambda x: (x["model"], x["fold"])):
            m = r["metrics"]
            rows.append(
                (
                    r["model"],
                    r["fold"],
                    m["auc"],
                    m["log_loss"],
                    m["brier"],
                    m["accuracy"],
                    m["ece"],
                    m["n"],
                    r["diagnostics"]["rhat_max"],
                    round(r["diagnostics"]["ess_bulk_min"]),
                    r["diagnostics"]["divergences"],
                    r["runtime_seconds"],
                )
            )
        t = pd.DataFrame(
            rows,
            columns=[
                "model",
                "fold",
                "auc",
                "log_loss",
                "brier",
                "accuracy",
                "ece",
                "n",
                "rhat_max",
                "ess_bulk_min",
                "divergences",
                "runtime_s",
            ],
        )
        lines.append(md_table(t))
        lines.append("")
        agg = t.groupby("model")[["auc", "log_loss", "brier", "accuracy", "ece"]].agg(
            ["mean", "std"]
        )
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        lines.append("Per-model mean (std) over completed folds:")
        lines.append("")
        lines.append(md_table(agg.round(4).reset_index()))
        lines.append("")
        # figure: AUC per fold per model
        fig, ax = plt.subplots()
        for model, g in t.groupby("model"):
            ax.plot(g["fold"], g["auc"], "o-", label=model)
        ax.set_xlabel("Fold")
        ax.set_ylabel("AUC")
        ax.set_title(f"AUC by fold — {scheme} (n={len(sub)} fits)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(CV, f"auc_by_fold_{scheme}.svg"))
        plt.close(fig)
        fig, ax = plt.subplots()
        for model, g in t.groupby("model"):
            ax.plot(g["fold"], g["ece"], "o-", label=model)
        ax.set_xlabel("Fold")
        ax.set_ylabel("ECE")
        ax.set_title(f"ECE by fold — {scheme} (n={len(sub)} fits)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(CV, f"ece_by_fold_{scheme}.svg"))
        plt.close(fig)
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Compare models only on identical folds/splits. "
        "The season holdout (M0 0.897 / M1 0.891 / M2 0.886 AUC) "
        "remains the headline evaluation; CV is a second opinion, "
        "not a replacement."
    )
    lines.append(
        "- Reduced sampling (500 draws) gives noisier diagnostics "
        "than the full fits: ESS minima of a few hundred and "
        "R-hat up to ~1.02 are expected and do not invalidate the "
        "fold metrics, which average over thousands of rows."
    )
    lines.append(
        "- `loso` trains on seasons after the held-out season: it "
        "measures season heterogeneity, not forecasting ability."
    )
    with open(os.path.join(CV, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote summary.md for {len(recs)} fits")


if __name__ == "__main__":
    main()
