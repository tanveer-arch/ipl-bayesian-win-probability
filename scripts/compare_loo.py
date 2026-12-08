"""Memory-lean LOO comparison: compute az.loo per trace (one at a time),
keep only the small ELPDData objects, then az.compare on those.

az.compare accepts ELPDData inputs, which avoids holding three ~500MB
traces in memory at once (the full-load attempt was killed by the
runtime restart / memory pressure).
"""

import json
import os

import arviz as az

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Traces live in the repo's results/ (gitignored; regenerate with
# scripts/fit_models.py). IPL_TRACES_DIR overrides the location.
TRACES_DIR = os.environ.get("IPL_TRACES_DIR", os.path.join(ROOT, "results"))
OUT = os.path.join(ROOT, "results", "diagnostics")

loos = {}
for name in ("M0", "M1", "M2"):
    print(f"{name}: loading trace + az.loo ...", flush=True)
    trace = az.from_netcdf(os.path.join(TRACES_DIR, f"fit_{name}.nc"))
    loos[name] = az.loo(trace)
    del trace
    print(f"{name}: elpd={float(loos[name].elpd):.1f}", flush=True)

comp = az.compare(loos)
print(comp.to_string(), flush=True)
with open(os.path.join(OUT, "loo_compare.json"), "w") as f:
    json.dump(
        {
            str(k): {
                "rank": int(v["rank"]),
                "elpd_loo": float(v["elpd"]),
                "p_loo": float(v["p"]),
                "elpd_diff": float(v["elpd_diff"]),
                "se": float(v["se"]),
            }
            for k, v in comp.iterrows()
        },
        f,
        indent=2,
    )
print("WROTE loo_compare.json", flush=True)
