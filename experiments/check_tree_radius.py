"""Why the RC on RF and GBM falls short of 1 - eps against the clean-label model.

Hypothesis: the simulated radius (probe_rc_trees.sim_radius) takes the maximum of
s(x)'e / ||s(x)|| over the cells that the domain sample (20,000 points) hits. An
ensemble has combinatorially many cells, so the optimizer can pick a cell the
radius never saw, and Theorem 1's uniformity over x fails.

For each finished redraw of a probe_rc_trees run at Ovalle et al.'s settings
(results/paper_a/prelim/trees_{family}_{variant}_{arm}_{first}.json), refit the
same map (sklearn trees are deterministic given random_state), and record:
  - whether the RC solution's cell (g = 1) is among the sample's cells;
  - z* = s(x*)'e / ||s(x*)|| with the realized noise e = (ybar - y*) / sigma
    (clean-label feasibility fails iff z* > R, up to the solver's tolerance);
  - W(e) over the sample's cells and over a BIG sample's cells, with that e;
  - the radius recomputed on the big sample (same draws as sim_radius).
Writes trees_radius_check_{family}_{variant}_{arm}.json, resumable per redraw.

    python experiments/check_tree_radius.py --family rf --variant standard --arm ode [--big 1000000]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from probe_rc_trees import OVALLE, OUT_DIR, build_map  # noqa: E402
from probe_rc_ridge import domain_sample, setup  # noqa: E402
from probe_focp import arm_truth  # noqa: E402


def cell_ids(tm, Xq):
    """(m, T) leaf index per tree: the cell of each point."""
    return np.column_stack([tr.apply(np.asarray(Xq, np.float32)) for tr in tm.trees])


def cells_S(tm, ids):
    """s for one representative per cell, from the leaf ids (m x nR)."""
    out = np.tile(tm.c0, (len(ids), 1))
    for t, amap in enumerate(tm.A):
        col = ids[:, t]
        for node in np.unique(col):
            out[col == node] += amap[node]
    return out


def max_ratio(tm, ids, E, chunk=5000):
    """max over cells of s'e/||s|| for each column of E (nR x D)."""
    best = np.full(E.shape[1], -np.inf)
    for i in range(0, len(ids), chunk):
        S = cells_S(tm, ids[i:i + chunk])
        sn = np.linalg.norm(S, axis=1)
        S, sn = S[sn > 0], sn[sn > 0]
        best = np.maximum(best, ((S @ E) / sn[:, None]).max(axis=0))
    return best


def main(a):
    inst, md, sigma = setup()
    lb, ub = inst.variable_lb, inst.variable_ub
    X = md.X_train
    n = len(X)
    ystar, _ = arm_truth(a.arm, inst, md)
    Xs = domain_sample(lb, ub, inst, a.n_sample, seed=0)
    Xb = domain_sample(lb, ub, inst, a.big, seed=1)
    name = f"trees_radius_check_{a.family}_{a.variant}_{a.arm}.json"
    path = os.path.join(OUT_DIR, name)
    out = json.load(open(path)) if os.path.exists(path) else {"runs": {}}
    out.update(family=a.family, variant=a.variant, arm=a.arm, n_sample=len(Xs), n_big=len(Xb),
               n_draws=a.n_draws, eps=a.eps, hp="ovalle")
    files = sorted(p for p in glob.glob(os.path.join(OUT_DIR, f"trees_{a.family}_{a.variant}_{a.arm}_[0-9][0-9][0-9].json")))
    todo = []
    for p in files:
        f = json.load(open(p))
        for k, rec in f["runs"].items():
            if rec.get("done") and k not in out["runs"]:
                todo.append((int(k), rec))
    todo.sort(key=lambda t: t[0])
    for k, rec in todo[: a.max_redraws]:
        t0 = time.time()
        ybar = ystar + sigma * np.random.default_rng([a.seed, k]).standard_normal(n)
        tm = build_map(a.family, a.variant, X, ybar, a.seed, k, params=OVALLE[a.family])
        e = (ybar - ystar)[tm.rows] / sigma
        rc = next(r for r in rec["rows"] if r["kind"] == "rc" and r["param"] == 1.0)
        R = rec["R"]
        res = {"R": R, "n_cells_run": rec["n_cells"], "rc_clean": rc.get("clean"), "rc_h": rc.get("h")}
        ids_s = np.unique(cell_ids(tm, Xs), axis=0)
        ids_b = np.unique(cell_ids(tm, Xb), axis=0)
        res.update(n_cells=len(ids_s), n_cells_big=len(ids_b))
        if rc.get("x") is not None:
            xs = np.array(rc["x"])[None]
            c = cell_ids(tm, xs)[0]
            s = cells_S(tm, c[None])[0]
            res["z_star"] = float(s @ e / np.linalg.norm(s))
            res["covered"] = bool((ids_s == c).all(axis=1).any())
            res["covered_big"] = bool((ids_b == c).all(axis=1).any())
        res["W_sample"] = float(max_ratio(tm, ids_s, e[:, None])[0])
        res["W_big"] = float(max_ratio(tm, ids_b, e[:, None])[0])
        E = np.column_stack([np.random.default_rng([a.seed, k, 11, i]).standard_normal(tm.nR)
                             for i in range(a.n_draws)])
        Wb = np.sort(max_ratio(tm, ids_b, E))
        kk = int(np.ceil((a.n_draws + 1) * (1 - a.eps)))
        res["R_big"] = float(Wb[min(kk, a.n_draws) - 1])
        res["time_s"] = time.time() - t0
        out["runs"][str(k)] = res
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"{name} redraw {k}: R {R:.2f} -> {res['R_big']:.2f} on {len(ids_b)} cells "
              f"(run {len(ids_s)}); z* {res.get('z_star', np.nan):.2f}, covered {res.get('covered')}"
              f"/{res.get('covered_big')}; clean {res['rc_clean']}; {res['time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["rf", "gbm"], required=True)
    ap.add_argument("--variant", choices=["standard", "honest"], required=True)
    ap.add_argument("--arm", choices=["ode", "net"], default="ode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sample", type=int, default=20000)   # probe_rc_trees' default
    ap.add_argument("--big", type=int, default=1000000)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--max-redraws", type=int, default=100)
    main(ap.parse_args())
