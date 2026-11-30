"""FO-CP with the method's sigma estimated (recipe step 1, --sigma-hat) against
the true sigma, on the same stored theta0, cost vector and judges.
Reactor: f2_<arm>_r<k>_a1_sh_gpu.json against the true-sigma run at s = 1
(f2_<arm>_r<k>_a1_s1.json); sigma_hat from sigmahat_<arm>_r<k>_a1.json.
WFP: wfp_focp_r<k>_10x5_a3_sh.json against wfp_focp_r<k>_10x5_a3.json.
Per instance and arm: sigma_hat (mean, range), the radius, feasibility against
the clean-label model and the truth, cost over nominal. Read-only.

    python experiments/summarize_sigma_hat.py
"""
import glob
import json
import os

import numpy as np

D = "results/paper_a/prelim"


def line(label, ok_c, ok_t, cost, extra=""):
    n = len(ok_c)
    print(f"  {label}: n {n}, clean {np.mean(ok_c):.2f}, truth {np.mean(ok_t):.2f}, "
          f"cost {np.mean(cost):.2f}% (se {np.std(cost) / np.sqrt(max(n, 1)):.2f}){extra}")


for arm in ("net", "ode"):
    rows = []
    for p in sorted(glob.glob(f"{D}/f2_{arm}_r*_a1_sh_gpu.json")):
        g = json.load(open(p))
        v = g["variants"].get("multi", {})
        if not v.get("done") or "final" not in v:
            continue
        k = g["redraw"]
        ref = f"{D}/f2_{arm}_r{k}_a1_s1.json"
        if not os.path.exists(ref):
            continue
        r = json.load(open(ref))
        f, fr = v["final"], r["variants"]["multi"]["final"]
        rows.append({"sh": g["sigma_method"], "R": g["R"], "R_true": r["R"],
                     "c": f["clean"] >= 50, "t": f["truth"] >= 50,
                     "cost": 100 * (f["obj"] - g["nominal"]["obj"]) / g["obj_range"],
                     "c0": fr["clean"] >= 50, "t0": fr["truth"] >= 50,
                     "cost0": 100 * (fr["obj"] - r["nominal"]["obj"]) / r["obj_range"]})
    if not rows:
        continue
    sh = np.array([x["sh"] for x in rows])
    print(f"== reactor arm {arm}: sigma_hat mean {sh.mean():.3f} (range {sh.min():.3f} to {sh.max():.3f}; true 2.0); "
          f"R {np.mean([x['R'] for x in rows]):.2f} sigma_hat-units vs {np.mean([x['R_true'] for x in rows]):.2f}")
    line("true sigma", [x["c0"] for x in rows], [x["t0"] for x in rows], [x["cost0"] for x in rows])
    line("sigma_hat ", [x["c"] for x in rows], [x["t"] for x in rows], [x["cost"] for x in rows],
         f", paired cost difference {np.mean([x['cost'] - x['cost0'] for x in rows]):+.2f} points")

rows = []
for p in sorted(glob.glob(f"{D}/wfp_focp_r*_10x5_a3_sh.json")):
    g = json.load(open(p))
    k = g["redraw"]
    run = g["runs"][str(k)]
    rs = {(x["kind"], x["param"]): x for x in run["rows"]}
    ref = f"{D}/wfp_focp_r{k}_10x5_a3.json"
    if ("focp", 1.0) not in rs or not os.path.exists(ref):
        continue
    r = {(x["kind"], x["param"]): x for x in json.load(open(ref))["runs"][str(k)]["rows"]}
    f, fr, nom = rs[("focp", 1.0)], r[("focp", 1.0)], r[("nominal", 0.0)]["obj"]
    if f.get("obj") != f.get("obj") or fr.get("obj") != fr.get("obj"):
        continue
    rows.append({"sh": g["sigma_method"], "R": run["radius"]["R"],
                 "c": f["clean"] >= g["T"], "t": f["truth"] >= g["T"], "cost": 100 * (f["obj"] - nom) / nom,
                 "c0": fr["clean"] >= g["T"], "t0": fr["truth"] >= g["T"], "cost0": 100 * (fr["obj"] - nom) / nom})
if rows:
    sh = np.array([x["sh"] for x in rows])
    print(f"== WFP: sigma_hat mean {sh.mean():.4f} (range {sh.min():.4f} to {sh.max():.4f}; true 0.05)")
    line("true sigma", [x["c0"] for x in rows], [x["t0"] for x in rows], [x["cost0"] for x in rows])
    line("sigma_hat ", [x["c"] for x in rows], [x["t"] for x in rows], [x["cost"] for x in rows],
         f", paired cost difference {np.mean([x['cost'] - x['cost0'] for x in rows]):+.2f} points")
