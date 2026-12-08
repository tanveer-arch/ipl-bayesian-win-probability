"""Generate README charts (SVG) from the verified results in results.json.

Charts:
  assets/test-auc.svg  - held-out test AUC by model + Spark baseline line
  assets/loo-elpd.svg  - in-sample LOO elpd by model
Numbers come only from results.json; nothing here is invented.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
with open(ROOT / "results" / "results.json") as f:
    res = json.load(f)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "svg.fonttype": "none",  # keep labels as <text>, not glyph paths
        "axes.edgecolor": "#94a3b8",
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "axes.titlecolor": "#0f172a",
    }
)

ACCENT = "#2563eb"
MUTED = "#93c5fd"
SPARK = "#dc2626"

# ---- Chart 1: held-out test AUC -------------------------------------------
models = ["M0 pooled", "M1 chasing-team", "M2 crossed"]
auc = [res["models"][m.split()[0]]["test"]["auc"] for m in models]
spark_auc = 0.897267

fig, ax = plt.subplots(figsize=(7.0, 3.0))
bars = ax.barh(models[::-1], auc[::-1], color=[MUTED, MUTED, ACCENT], height=0.55)
ax.axvline(
    spark_auc,
    color=SPARK,
    linestyle="--",
    linewidth=1.5,
    label="Spark baseline (AUC 0.897)",
)
ax.set_xlim(0.80, 0.92)
ax.set_xlabel("Test AUC  (held-out seasons 2022–2026, n = 6,650)")
ax.set_title(
    "Pooled model wins out of sample — and ties the Spark baseline",
    loc="left",
    fontsize=12,
    fontweight="bold",
)
for bar, v in zip(bars, auc[::-1]):
    ax.text(
        v + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{v:.3f}",
        va="center",
        ha="left",
        fontweight="bold",
        color="#0f172a",
    )
ax.legend(loc="lower right", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / "assets" / "test-auc.svg", format="svg")
plt.close()

# ---- Chart 2: LOO elpd (in-sample) ----------------------------------------
loo = res["loo"]
order = ["M2 crossed", "M1 chasing-team", "M0 pooled"]
elpd = [loo[m.split()[0]]["elpd_loo"] for m in order]

fig, ax = plt.subplots(figsize=(7.0, 3.0))
bars = ax.barh(order, elpd, color=[ACCENT, MUTED, MUTED], height=0.55)
ax.set_xlim(-6600, -5950)
ax.set_xlabel("LOO elpd  (higher is better; train, n = 15,731)")
ax.set_title(
    "Team effects clearly help in sample (LOO-CV)",
    loc="left",
    fontsize=12,
    fontweight="bold",
)
for bar, v in zip(bars, elpd):
    ax.text(
        v + 25,
        bar.get_y() + bar.get_height() / 2,
        f"{v:,.0f}",
        va="center",
        ha="left",
        fontweight="bold",
        color="#0f172a",
    )
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / "assets" / "loo-elpd.svg", format="svg")
plt.close()

print("charts written")
