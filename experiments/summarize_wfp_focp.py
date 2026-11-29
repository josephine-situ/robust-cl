"""Summarize the WFP FO-CP runs (probe_wfp.py --stage focp). Read-only.

Per network (the untagged (32, 32) run and the screen + CV choice, tagged by
architecture) and method setting: runs solved, feasibility against the
clean-label model (same network trained on the noise-free labels) and the true
palatability (T = 0.5), cost over the run's nominal (% of the nominal objective),
and the cost to reach 0.9 for the one-parameter families (margin, C-MICL),
interpolated between settings as summarize_trees.py does.

    python experiments/summarize_wfp_focp.py
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

D = os.path.join("results", "paper_a", "prelim")
T = 0.5


def load():
    rows = []
    for p in glob.glob(os.path.join(D, "wfp_focp_r*.json")):
        m = re.match(r"wfp_focp_r(\d+)(?:_([0-9x]+))?_a([0-9.e-]+)\.json$", os.path.basename(p))
        if not m:
            continue
        f = json.load(open(p))
        net = "x".join(map(str, f.get("hidden", [32, 32])))
        for k, rec in f["runs"].items():
            if not rec.get("done"):
                continue
            nom = next((r for r in rec["rows"] if r["kind"] == "nominal"), None)
            if nom is None or "obj" not in nom:
                continue
            for r in rec["rows"]:
                ok = r.get("x") is not None and np.isfinite(r.get("obj", np.nan))
                rows.append({"net": f"{net} a{f['alpha']:g}", "redraw": int(k), "kind": r["kind"],
                             "param": r["param"], "solved": ok,
                             "clean": (r["clean"] >= T) if ok else np.nan,
                             "truth": (r["truth"] >= T) if ok else np.nan,
                             "cost": 100 * (r["obj"] - nom["obj"]) / nom["obj"] if ok else np.nan,
                             "time_s": r["time_s"], "true_gap": 100 * (nom["obj"] - rec["true_opt"]["obj"]) / nom["obj"]
                             if rec.get("true_opt", {}).get("obj") else np.nan,
                             "iters": r.get("iters"), "converged": r.get("converged")})
    return pd.DataFrame(rows)


def reach(g, col, target=0.9):
    """Cost at which a one-parameter family first reaches `target` (linear interpolation)."""
    g = g.sort_values("cost")
    v, c = g[col].values, g["cost"].values
    for i in range(len(v)):
        if v[i] >= target:
            if i == 0:
                return c[0]
            return c[i - 1] + (target - v[i - 1]) * (c[i] - c[i - 1]) / (v[i] - v[i - 1])
    return np.nan


def main():
    df = load()
    for net, g in df.groupby("net"):
        n = g.redraw.nunique()
        print(f"\n=== WFP network {net}: {n} redraws; nominal costs {g.true_gap.mean():+.1f}% "
              f"vs the true optimum (negative: cheaper)")
        t = (g.groupby(["kind", "param"], sort=False)
             .agg(n=("solved", "size"), solved=("solved", "mean"), clean=("clean", "mean"),
                  truth=("truth", "mean"), cost=("cost", "mean"), time_s=("time_s", "median")))
        print(t.round(3).to_string())
        fo = g[g.kind == "focp"]
        if len(fo):
            print(f"  FO-CP: converged {fo.converged.mean():.2f}, median iterations {fo.iters.median():.0f}")
        for col in ("clean", "truth"):
            parts = []
            for kind in ("margin", "cmicl"):
                s = t.loc[kind].reset_index() if kind in t.index.get_level_values(0) else None
                if s is not None:
                    c = reach(s, col)
                    parts.append(f"{kind} {c:.2f}%" if np.isfinite(c) else f"{kind} never")
            if len(fo):
                parts.append(f"focp {fo[col].mean():.2f} feasible at {fo.cost.mean():.2f}%")
            print(f"  cost to reach 0.9 vs {col}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
