"""One-sided against two-sided split conformal and C-MICL (JS, 2026-11-29).
Reactor: f2conf1_*.json (conformal1, cmicl1) beside f2base_*.json (conformal,
cmicl) on the same h80, u, split and redraw. WFP: wfp_conf1_*.json, where both
sides are computed on the same refit u. Per method and alpha: solved fraction,
feasibility against the clean-label model and the truth over solved runs, cost
over nominal (reactor: % of the objective range; WFP: % of the nominal
objective), and the mean q. Read-only.

    python experiments/summarize_conf1.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

D = "results/paper_a/prelim"
PAIRS = [("conformal", "conformal1"), ("cmicl", "cmicl1")]


def show(rows, label, two, one):
    df = pd.DataFrame(rows)
    if df.empty:
        print(f"{label}: no runs")
        return
    print(f"\n== {label} ({df.k.nunique()} redraws)")
    for t, o in ((two[0], one[0]), (two[1], one[1])):
        out = []
        for a in sorted(df.a.unique(), reverse=True):
            r = {"alpha": a}
            for kind, tagname in ((t, "two"), (o, "one")):
                g = df[(df.kind == kind) & (df.a == a)]
                s = g[g.solved]
                r.update({f"{tagname}_solved": g.solved.mean(), f"{tagname}_clean": s.clean.mean(),
                          f"{tagname}_truth": s.truth.mean(), f"{tagname}_cost": s.cost.mean(),
                          f"{tagname}_q": g.q.replace(np.inf, np.nan).mean()})
            out.append(r)
        print(f"-- {t} (two-sided) against {o} (one-sided)")
        print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def rec(kind, a, x, nom, scale, T, k):
    ok = x.get("obj") == x.get("obj")
    return {"k": k, "kind": kind, "a": a, "solved": ok, "q": x.get("q", np.nan),
            "clean": ok and x["clean"] >= T - 1e-9, "truth": ok and x["truth"] >= T,
            "cost": 100 * (x["obj"] - nom) / scale if ok else np.nan}


for arm in ("net", "ode"):
    rows = []
    for p in sorted(glob.glob(f"{D}/f2conf1_{arm}_r*_a1.json")):
        r = json.load(open(p))
        if not r.get("done"):
            continue
        base = json.load(open(f"{D}/f2base_{arm}_r{r['redraw']}_a1.json"))
        nom = next(x for x in base["rows"] if x["kind"] == "nominal")["obj"]
        for x in base["rows"]:
            if x["kind"] in ("conformal", "cmicl"):
                rows.append(rec(x["kind"], x["param"], x, nom, base["obj_range"], 50.0, r["redraw"]))
        for x in r["rows"]:
            rows.append(rec(x["kind"], x["param"], x, nom, r["obj_range"], 50.0, r["redraw"]))
    show(rows, f"reactor arm {arm}", ("conformal", "cmicl"), ("conformal1", "cmicl1"))

rows = []
for p in sorted(glob.glob(f"{D}/wfp_conf1_r*.json")):
    r = json.load(open(p))
    k = r["redraw"]
    run = r["runs"][str(k)]
    if not run.get("done"):
        continue
    net = os.path.basename(p).split("_")[3]
    f = json.load(open(f"{D}/wfp_focp_r{k}_{net}_a{r['alpha']:g}.json"))["runs"][str(k)]
    nom = next(x for x in f["rows"] if x["kind"] == "nominal")["obj"]
    for x in run["rows"]:
        rows.append(rec(x["kind"], x["param"], x, nom, nom, r["T"], k))
show(rows, "WFP", ("conformal2", "cmicl2"), ("conformal1", "cmicl1"))
