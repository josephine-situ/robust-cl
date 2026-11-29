"""Wrapper reruns W1 (reactor, f2wrap_*.json) and W2 (WFP, wfp_wrap_*.json):
per violation limit a, the fraction solved and solved to optimality, median and
max solve time, feasibility against the clean-label model and the truth (over
solved runs), and cost over each run's nominal (reactor: % of the objective
range; WFP: % of the nominal objective), with the 120 s rows of job 30532214
beside the reactor's. Then each method's cost at equal feasibility: the wrapper
interpolated over a, against FO-CP, the margin, split conformal and C-MICL as in
frontier_f2.py (reactor). Read-only.

    python experiments/summarize_wrap.py [--tl 3600]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

D = "results/paper_a/prelim"


def table(rows, label):
    df = pd.DataFrame(rows)
    if df.empty:
        print(f"{label}: no runs")
        return df
    out = []
    for a, g in df.groupby("a"):
        s = g[g.solved]
        out.append({"a": a, "n": len(g), "solved": g.solved.mean(), "optimal": g.optimal.mean(),
                    "t_med": g.time_s.median(), "t_max": g.time_s.max(),
                    "clean": s.clean_ok.mean(), "truth": s.truth_ok.mean(),
                    "cost": s.cost.mean(), "cost_se": s.cost.std() / max(np.sqrt(len(s)), 1)})
    print(f"\n== {label}")
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    return df


def interp(a_vals, rate, cost, lvl):
    """Cost at which the rate reaches lvl, moving from the loosest a to a = 0."""
    order = np.argsort(-np.asarray(a_vals))           # loose -> strict
    r, c = np.asarray(rate)[order], np.asarray(cost)[order]
    if (r >= lvl).sum() == 0:
        return None
    i = int(np.argmax(r >= lvl))
    if i == 0:
        return c[0]
    w = (lvl - r[i - 1]) / (r[i] - r[i - 1])
    return c[i - 1] + w * (c[i] - c[i - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tl", type=float, default=3600.0)
    args = ap.parse_args()
    for arm in ("net", "ode"):
        rows, old = [], []
        for p in sorted(glob.glob(f"{D}/f2wrap_{arm}_r*_a1_tl{args.tl:g}.json")):
            r = json.load(open(p))
            base = json.load(open(f"{D}/f2base_{arm}_r{r['redraw']}_a1.json"))
            nom = next(x for x in base["rows"] if x["kind"] == "nominal")["obj"]
            for x in r["rows"]:
                ok = x.get("obj") == x.get("obj")
                rows.append({"k": r["redraw"], "a": x["param"], "solved": ok, "optimal": x["status"] == 2,
                             "time_s": x["time_s"], "clean_ok": ok and x["clean"] >= 50 - 1e-6,
                             "truth_ok": ok and x["truth"] >= 50,
                             "cost": 100 * (x["obj"] - nom) / r["obj_range"] if ok else np.nan})
            for x in base["rows"]:
                if x["kind"] == "wrapper":
                    ok = x.get("obj") == x.get("obj")
                    old.append({"k": r["redraw"], "a": x["param"], "solved": ok, "optimal": x["status"] == 2,
                                "time_s": x["time_s"], "clean_ok": ok and x["clean"] >= 50 - 1e-6,
                                "truth_ok": ok and x["truth"] >= 50,
                                "cost": 100 * (x["obj"] - nom) / r["obj_range"] if ok else np.nan})
        df = table(rows, f"reactor arm {arm}, wrapper at {args.tl:g} s ({len({r['k'] for r in rows})} redraws)")
        table(old, f"reactor arm {arm}, the same redraws at 120 s (job 30532214)")
        if not df.empty:
            g = df[df.solved].groupby("a").agg(clean=("clean_ok", "mean"), truth=("truth_ok", "mean"),
                                                cost=("cost", "mean")).reset_index()
            for ref in ("clean", "truth"):
                for lvl in (0.9, 0.95):
                    c = interp(g.a, g[ref], g.cost, lvl)
                    print(f"  wrapper vs {ref} at {lvl}: " + (f"{c:.2f}%" if c is not None else "never"))
    rows = []
    for p in sorted(glob.glob(f"{D}/wfp_wrap_r*_tl{args.tl:g}.json")):
        r = json.load(open(p))
        k = r["redraw"]
        net = os.path.basename(p).split("_")[3]          # e.g. 10x5
        f = glob.glob(f"{D}/wfp_focp_r{k}_{net}_a{r['alpha']:g}.json")
        if not f:
            continue
        frec = json.load(open(f[0]))["runs"][str(k)]
        nom = next(x for x in frec["rows"] if x["kind"] == "nominal")["obj"]
        for x in r["runs"][str(k)]["rows"]:
            ok = x.get("obj") == x.get("obj")
            rows.append({"k": k, "a": x["param"], "solved": ok, "optimal": x["status"] == 2,
                         "time_s": x["time_s"], "clean_ok": ok and x["clean"] >= r["T"] - 1e-9,
                         "truth_ok": ok and x["truth"] >= r["T"],
                         "cost": 100 * (x["obj"] - nom) / nom if ok else np.nan})
    df = table(rows, f"WFP, wrapper at {args.tl:g} s ({len({r['k'] for r in rows})} redraws)")
    if not df.empty:
        g = df[df.solved].groupby("a").agg(clean=("clean_ok", "mean"), truth=("truth_ok", "mean"),
                                            cost=("cost", "mean")).reset_index()
        for ref in ("clean", "truth"):
            for lvl in (0.9, 0.95):
                c = interp(g.a, g[ref], g.cost, lvl)
                print(f"  wrapper vs {ref} at {lvl}: " + (f"{c:.2f}%" if c is not None else "never"))


if __name__ == "__main__":
    main()
