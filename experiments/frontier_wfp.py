"""WFP frontier: cost (% of each run's nominal objective) at which each method
reaches a feasibility level against the clean-label network or the true
palatability, by linear interpolation along its conservatism parameter, read
with the oracle for EVERY method (the outline's "at equal feasibility" device),
as frontier_f2.py does for the reactor. CV network (10, 5), alpha = 3.

  FO-CP        s x radius (c), s in {0.5, 0.75} (wfp_focp_r*_10x5_a3_s<s>.json)
               and s = 1 (the base run's focp row)
  margin       m (base run rows)
  conformal    one-sided (conformal1) and two-sided (conformal2) over alpha
               (wfp_conf1_*.json)
  C-MICL       two-sided (cmicl2) and one-sided (cmicl1) over alpha
  wrapper      over a with P = 20 (wfp_wrap_*_tl3600.json), then P = 50 at
               a = 0 (*_P50.json) as the next, more conservative point

Read-only.

    python experiments/frontier_wfp.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

D = "results/paper_a/prelim"
TAG = "10x5_a3"


def interp(points, lvl):
    """points: (rate, cost) from loosest to strictest setting."""
    r = np.array([p[0] for p in points]); c = np.array([p[1] for p in points])
    if (r >= lvl).sum() == 0:
        return None
    i = int(np.argmax(r >= lvl))
    if i == 0:
        return c[0]
    w = (lvl - r[i - 1]) / (r[i] - r[i - 1])
    return c[i - 1] + w * (c[i] - c[i - 1])


rows = []
for p in sorted(glob.glob(f"{D}/wfp_focp_r*_{TAG}.json")):
    base = json.load(open(p))
    k = base["redraw"]
    T = base["T"]
    run = base["runs"][str(k)]
    rr = {(x["kind"], x["param"]): x for x in run["rows"]}
    if ("nominal", 0.0) not in rr:
        continue
    nom = rr[("nominal", 0.0)]["obj"]

    def add(method, param, x):
        ok = x.get("obj") == x.get("obj")
        rows.append({"k": k, "method": method, "p": param, "solved": ok,
                     "c": ok and x["clean"] >= T - 1e-9, "t": ok and x["truth"] >= T,
                     "cost": 100 * (x["obj"] - nom) / nom if ok else np.nan})

    for (kind, prm), x in rr.items():
        if kind == "margin":
            add("margin", prm, x)
        if kind == "focp":
            add("focp", 1.0, x)
    for s in (0.5, 0.75):
        q = f"{D}/wfp_focp_r{k}_{TAG}_s{s:g}.json"
        if os.path.exists(q):
            g = {(x["kind"], x["param"]): x for x in json.load(open(q))["runs"][str(k)]["rows"]}
            if ("focp", 1.0) in g:
                add("focp", s, g[("focp", 1.0)])
    for s in (0.5, 0.75, 1.0):          # s x the gap-aware radius (2026-12-02)
        q = f"{D}/wfp_focp_r{k}_{TAG}_gap_s{s:g}.json"
        if os.path.exists(q):
            g = {(x["kind"], x["param"]): x for x in json.load(open(q))["runs"][str(k)]["rows"]}
            if ("focp", 1.0) in g:
                add("focp_gap", s, g[("focp", 1.0)])
    q = f"{D}/wfp_conf1_r{k}_{TAG}.json"
    if os.path.exists(q):
        for x in json.load(open(q))["runs"][str(k)]["rows"]:
            add(x["kind"], x["param"], x)
    q = f"{D}/wfp_wrap_r{k}_{TAG}_tl3600.json"
    if os.path.exists(q):
        for x in json.load(open(q))["runs"][str(k)]["rows"]:
            add("wrapper", x["param"], x)
    q = f"{D}/wfp_wrap_r{k}_{TAG}_tl3600_P50.json"
    if os.path.exists(q):
        for x in json.load(open(q))["runs"][str(k)]["rows"]:
            add("wrapper", -1.0, x)      # P = 50 at a = 0: stricter than any P = 20 setting

df = pd.DataFrame(rows)
g = df[df.solved].groupby(["method", "p"]).agg(n=("k", "nunique"), clean=("c", "mean"), truth=("t", "mean"),
                                               cost=("cost", "mean")).reset_index()
print(f"{df.k.nunique()} redraws")
print(g.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
# loosest -> strictest ordering of each method's parameter
order = {"focp": lambda t: t.sort_values("p"), "focp_gap": lambda t: t.sort_values("p"), "margin": lambda t: t.sort_values("p"),
         "conformal1": lambda t: t.sort_values("p", ascending=False),
         "conformal2": lambda t: t.sort_values("p", ascending=False),
         "cmicl1": lambda t: t.sort_values("p", ascending=False),
         "cmicl2": lambda t: t.sort_values("p", ascending=False),
         "wrapper": lambda t: t.sort_values("p", ascending=False)}
for ref, lab in (("clean", "clean-label model"), ("truth", "truth")):
    for lvl in (0.9, 0.95):
        out = []
        for mth, f in order.items():
            t = f(g[g.method == mth])
            if t.empty:
                continue
            c = interp(list(zip(t[ref], t.cost)), lvl)
            out.append(f"{mth} " + (f"{c:.2f}%" if c is not None else "never"))
        print(f"vs {lab} at {lvl}: " + "; ".join(out))
