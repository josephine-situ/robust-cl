"""Simulation-calibrated constant margin (2026-12-03): choose the margin from the data
alone, by a parametric bootstrap, and judge the chosen margin's real decision.

The constant margin, with its size read off the ground truth, is the cheapest method
at equal feasibility on the grid and pricing2. The question here is whether its size
can be chosen without the truth. Per redraw k, with the redraw's stored fit theta0:

  1. Stand-in truth g(x) = f(x; theta0), the fitted model.
  2. For b = 1..B: simulated labels y_b = g(X) + e_b, e_b ~ N(0, Sigma) with the KNOWN
     noise level (the one FO-CP's prescribed run is given; for pricing2 the per-row
     Poisson sd, labels boxed at 0), and the simulated fit theta_b = T(y_b), retrained
     from theta0 (the training map radius (c) and FO-CP use).
  3. For every margin m on the instance's margin grid: the decision x_bm of the
     nominal problem on theta_b tightened by m; it violates if the simulation's
     clean-label model T(g), retrained from theta0 on the labels g(X), misses a limit
     at x_bm (the analog of judging the real decision against T(y*); the rate
     against g itself is recorded beside it). rate(m) = the fraction of the B simulations whose decision violates
     (a simulation with no decision counts as not violating, and is counted apart).
  4. m_hat(eps) = the smallest margin on the grid with rate(m) <= eps.

The real decision is the existing margin row at m_hat on theta0 (the same grid), so
nothing new is solved on the real data; paper_results.py looks it up and judges it
against the truth and the clean-label model as every other row. No ground truth and
no held-out rows are used. What it cannot see: approximation error (g is in the
model class) and training randomness (theta_b is a warm retrain).

Instances (margins in each instance's own units, as their margin rows):
  reactor_ode / reactor_net  probe_focp f2base rows, FRONTIER_MARGIN (flow units)
  wfp                        probe_wfp wfp_focp rows (10x5 net, alpha 3), MARGINS
  grid / pricing2            probe_multi run rows, MARGINS (x each output's sd)

    python experiments/probe_bootcal.py --inst grid --redraw 0 [--B 50]
Output: results/paper_a/prelim/bootcal_<inst>_r<k>.json (checkpointed per b).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_rc_ridge import OUT_DIR  # noqa: E402

EPS = (0.1, 0.05)


# --------------------------------------------------------------------------
# Instance adapters: outputs, models, theta0, X, noise sd per output, sense and
# limit, the margin grid, and solve(thetas, m) -> x or None
# --------------------------------------------------------------------------
def reactor(arm, k, seed=0):
    from probe_focp import MLPModel, _master, _solve, arm_truth, chosen_alpha, fits_for
    from probe_rc_ridge import FRONTIER_MARGIN, cost_vectors, setup
    from src.data.dma_mr import PRODUCT_FLOOR
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    X, lb, ub = md.X_train, inst.variable_lb, inst.variable_ub
    ystar, _ = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([seed, k]).standard_normal(len(ystar))
    model = MLPModel(X, lb, ub, ybar, alpha=alpha)
    theta0, _, _ = fits_for(model, arm, k, ybar, ystar)       # stored fits only
    cost = cost_vectors("paper", k + 1, inst)[k]

    def solve(th, m):
        mm, u, x = _master(inst, lb, ub)
        mm.addConstr(model.gurobi_out(mm, u, th["y"]) >= PRODUCT_FLOOR + m)
        return _solve(mm, u, x, cost, lb, ub)
    return dict(outputs=["y"], models={"y": model}, th0={"y": theta0}, X=X,
                sig={"y": np.full(len(X), sigma)}, sense={"y": 1.0}, limit={"y": PRODUCT_FLOOR},
                margins=list(FRONTIER_MARGIN), solve=solve, box=None)


def wfp(k, seed=0):
    from probe_focp import MLPModel, arch_tag, chosen_net
    from probe_wfp import MARGINS, SIGMA, T_PAL, WFP, labels
    w = WFP()
    hidden, alpha, _ = chosen_net("wfp_net")
    sfx = "_" + arch_tag(hidden)
    X = w.X_all[w.rest]
    ybar, _ = labels(w, w.rest, seed, k)
    model = MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
    fpath = os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz")
    if not os.path.exists(fpath):
        raise SystemExit(f"{fpath} missing")
    theta0 = np.load(fpath)["theta0"]
    cost = w.costs(k + 1)[k]

    def solve(th, m):
        mm, x = w.master()
        mm.addConstr(model.gurobi_out(mm, w.u_of(x), th["y"]) >= T_PAL + m)
        return w.solve(mm, x, cost)
    return dict(outputs=["y"], models={"y": model}, th0={"y": theta0}, X=X,
                sig={"y": np.full(len(X), SIGMA)}, sense={"y": 1.0}, limit={"y": T_PAL},
                margins=list(MARGINS), solve=solve, box=None, fits=os.path.basename(fpath))


def multi(name, k):
    from probe_multi import MARGINS, Multi, _load
    S = Multi(name)
    meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)

    def solve(th, m):
        mm, x, u = S.master(obj_fit, limit=float(os.environ.get("MIP_LIMIT", "3600")))
        for o in S.outputs:
            S.con(mm, o, models[o].gurobi_out(mm, u, th[o]), m * S.sd[o])
        return S.solve(mm, x)
    return dict(outputs=list(S.outputs), models=models, th0={o: th0[o] for o in S.outputs}, X=X,
                sig={o: S.sigma(o, clean) for o in S.outputs}, sense=dict(S.sense), limit=dict(S.limit),
                margins=list(MARGINS), solve=solve, box=S.box)


def adapter(inst, k, seed):
    if inst.startswith("reactor_"):
        return reactor(inst.split("_")[1], k, seed)
    if inst == "wfp":
        return wfp(k, seed)
    return multi(inst, k)


# --------------------------------------------------------------------------
def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True,
                    choices=["reactor_ode", "reactor_net", "wfp", "grid", "pricing2"])
    ap.add_argument("--redraw", type=int, required=True)
    ap.add_argument("--B", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    k = args.redraw
    A = adapter(args.inst, k, args.seed)
    path = os.path.join(OUT_DIR, f"bootcal_{args.inst}_r{k}.json")
    rec = json.load(open(path)) if os.path.exists(path) else {
        "inst": args.inst, "redraw": k, "B": args.B, "margins": A["margins"], "sims": []}
    rec.update(job=os.environ.get("SLURM_JOB_ID", "local"), fits=A.get("fits"))
    X, outs = A["X"], A["outputs"]
    g = {o: A["models"][o].predict(X, A["th0"][o]) for o in outs}     # stand-in truth on the rows

    def save():
        tmp = path + ".tmp"
        json.dump(rec, open(tmp, "w"))
        os.replace(tmp, path)

    # the simulation's clean-label model T(g), retrained from theta0 on the stand-in's
    # noise-free labels: the analog of T(y*), against which the real decisions are
    # judged. Judging against g itself would compare a twice-shrunk fit with a once-
    # shrunk one (the smoke test, reactor r44: no violation at any margin, against
    # 61% for the real decisions at the smallest margin), so the rate uses T(g); the
    # rate against g is recorded beside it.
    if "th_g" not in rec:
        rec["th_g_note"] = "T(g) from theta0, per output"
    th_g = {o: A["models"][o].train(g[o] if A["box"] is None else np.clip(g[o], *A["box"]), A["th0"][o])[0]
            for o in outs}

    def violates(x, th):
        return any(A["sense"][o] * (float(A["models"][o].predict(x[None], th[o])[0]) - A["limit"][o]) < 0
                   for o in outs)

    for b in range(len(rec["sims"]), args.B):
        t0 = time.time()
        th = {}
        for j, o in enumerate(outs):
            e = A["sig"][o] * np.random.default_rng([args.seed, k, 31, b, j]).standard_normal(len(X))
            y = g[o] + e
            if A["box"] is not None:
                y = np.clip(y, A["box"][0], A["box"][1])
            th[o], _ = A["models"][o].train(y, A["th0"][o])
        t_fit = time.time() - t0
        row = {"b": b, "fit_s": t_fit, "m": []}
        for m in A["margins"]:
            r = A["solve"](th, m)
            row["m"].append({"m": m, "status": r["status"], "time_s": r["time_s"],
                             "decided": r["x"] is not None,
                             "violates": (bool(violates(r["x"], th_g)) if r["x"] is not None else None),
                             "violates_g": (bool(violates(r["x"], A["th0"])) if r["x"] is not None else None)})
        rec["sims"].append(row)
        save()
        print(f"bootcal {args.inst} r{k} b{b}: fit {t_fit:.0f}s, solves {time.time() - t0 - t_fit:.0f}s, "
              f"violations {[int(bool(z['violates'])) for z in row['m']]}", flush=True)

    sims = rec["sims"][:args.B]
    rate = []
    for i, m in enumerate(A["margins"]):
        v = [s["m"][i]["violates"] for s in sims]
        rate.append({"m": m, "rate": float(np.mean([bool(z) for z in v])),
                     "no_decision": int(sum(z is None for z in v))})
    rec["rate"] = rate
    rec["m_hat"] = {str(eps): next((r["m"] for r in rate if r["rate"] <= eps), None) for eps in EPS}
    rec["done"] = len(sims) >= args.B
    save()
    print(f"bootcal {args.inst} r{k}: m_hat {rec['m_hat']}", flush=True)


if __name__ == "__main__":
    main()
