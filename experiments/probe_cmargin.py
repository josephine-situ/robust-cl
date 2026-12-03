"""Certified margins on the reactor (both arms) and WFP (2026-12-03), as
probe_multi.py's cmargin does on the grid and pricing.

FO-CP's separation and certificate, but the master holds no cut networks: it is the
nominal problem with one margin m (a single learned constraint here). When separation
at the master's decision x finds a violation at radius R, the margin rises to the
adverse change found there plus tau, m <- max(m, h0(x) - h_worst(x) + tau); margins only
grow, so the loop ends. A decision at which separation finds no violation is certified
exactly as a converged FO-CP decision is. With exact separation the certified-margin
decision is feasible for the robust problem, whose optimum FO-CP returns, so it costs
at least as much; the question is by how much on curved constraints, and how long it
takes.

Same data, stored theta0, cost vector, radius (c) at s = 1 with the known sigma,
tau = 0.05 sigma, and separation as FO-CP's prescribed run (projected ascent, 20
steps, zero + 5 random starts in parallel, FOCP_WORKERS), under the 1-hour budget.
Judged against theta0, the clean-label model, and the truth, as FO-CP's rows.

    python experiments/probe_cmargin.py --inst reactor_ode --redraw 0
Output: results/paper_a/prelim/cmargin_<inst>_r<k>.json (checkpointed per iteration).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_rc_ridge import OUT_DIR  # noqa: E402


def reactor(arm, k, seed=0):
    from probe_focp import (MLPModel, _master, _solve, arm_truth, chosen_alpha, fits_for,
                            radius_for)
    from probe_rc_ridge import cost_vectors, setup
    from src.data.dma_mr import PRODUCT_FLOOR
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    X, lb, ub = md.X_train, inst.variable_lb, inst.variable_ub
    ystar, truth = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([seed, k]).standard_normal(len(ystar))
    model = MLPModel(X, lb, ub, ybar, alpha=alpha)
    theta0, th_clean, th_cold = fits_for(model, arm, k, ybar, ystar)
    cost = cost_vectors("paper", k + 1, inst)[k]

    def solve(m, limit):
        mm, u, x = _master(inst, lb, ub)
        mm.Params.TimeLimit = limit
        mm.addConstr(model.gurobi_out(mm, u, theta0) >= PRODUCT_FLOOR + m)
        r = _solve(mm, u, x, cost, lb, ub)
        if r["x"] is not None:
            r["obj"] = float(cost @ r["x"])
        return r

    def judge(x):
        return {"x": x.tolist(), "obj": float(cost @ x), "h": float(model.predict(x[None], theta0)[0]),
                "clean": float(model.predict(x[None], th_clean)[0]),
                "clean_cold": float(model.predict(x[None], th_cold)[0]), "truth": float(truth(x))}
    return dict(model=model, theta0=theta0, ybar=ybar, sigma=sigma, R=radius_for(arm, k, alpha),
                floor=PRODUCT_FLOOR, solve=solve, judge=judge)


def wfp(k, seed=0):
    from probe_focp import MLPModel, arch_tag, chosen_net
    from probe_wfp import SIGMA, T_PAL, WFP, labels
    w = WFP()
    hidden, alpha, _ = chosen_net("wfp_net")
    sfx = "_" + arch_tag(hidden)
    X = w.X_all[w.rest]
    ybar, _ = labels(w, w.rest, seed, k)
    model = MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
    z = np.load(os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz"))
    theta0, th_clean = z["theta0"], z["th_clean"]
    base = json.load(open(os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}.json")))["runs"][str(k)]
    cost = w.costs(k + 1)[k]

    def solve(m, limit):
        mm, x = w.master()
        mm.Params.TimeLimit = limit
        mm.addConstr(model.gurobi_out(mm, w.u_of(x), theta0) >= T_PAL + m)
        r = w.solve(mm, x, cost)
        if r["x"] is not None:
            r["obj"] = float(cost @ r["x"])
        return r

    def judge(x):
        return {"x": x.tolist(), "obj": float(cost @ x), "h": float(model.predict(x[None], theta0)[0]),
                "clean": float(model.predict(x[None], th_clean)[0]), "truth": float(w.truth(x)[0])}
    return dict(model=model, theta0=theta0, ybar=ybar, sigma=SIGMA, R=float(base["radius"]["R"]),
                floor=T_PAL, solve=solve, judge=judge)


def main():
    import torch
    from probe_focp import ascend
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True, choices=["reactor_ode", "reactor_net", "wfp"])
    ap.add_argument("--redraw", type=int, required=True)
    ap.add_argument("--budget", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-rel", type=float, default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    k = args.redraw
    A = reactor(args.inst.split("_")[1], k, args.seed) if args.inst.startswith("reactor_") else wfp(k, args.seed)
    model, theta0, ybar, sigma, R, floor = A["model"], A["theta0"], A["ybar"], A["sigma"], A["R"], A["floor"]
    tau = 0.05 * sigma
    n = model.n
    path = os.path.join(OUT_DIR, f"cmargin_{args.inst}_r{k}.json")
    rec = json.load(open(path)) if os.path.exists(path) else {"inst": args.inst, "redraw": k, "R": R,
                                                              "tau": tau, "sigma": sigma, "iters": []}
    if rec.get("done"):
        return

    def save():
        tmp = path + ".tmp"
        json.dump(rec, open(tmp, "w"))
        os.replace(tmp, path)
    loop = rec["iters"]
    m = loop[-1]["margin_next"] if loop else 0.0
    used0 = loop[-1]["wall"] if loop else 0.0
    rng = np.random.default_rng([args.seed, k, 17, len(loop)])
    t_loop, conv, res = time.time(), False, None

    def used():
        return used0 + time.time() - t_loop
    while used() < args.budget and len(loop) < 200:
        res = A["solve"](m, max(1.0, args.budget - used()))
        if res["x"] is None:
            break
        x = res["x"]
        starts = [("zero", np.zeros(n))] + [(f"random{j}", R * g / np.linalg.norm(g))
                                            for j, g in enumerate(rng.standard_normal((5, n)))]
        t1 = time.time()
        best = ascend(model, x, ybar, sigma, R, theta0, starts, args.lam_rel, max_steps=20)
        worst = float(model.predict(x[None], best["theta"])[0])
        h0 = float(model.predict(x[None], theta0)[0])
        nxt = m if worst >= floor else max(m, h0 - worst + tau)
        loop.append({"obj": res["obj"], "status": res["status"], "master_s": res["time_s"],
                     "sep_s": time.time() - t1, "margin": m, "worst": worst, "h": h0,
                     "margin_next": nxt, "wall": used()})
        print(f"cmargin {args.inst} r{k} iter {len(loop)}: obj {res['obj']:.4f} margin {m / sigma:.2f} sd "
              f"worst {worst:.4f} (master {res['time_s']:.1f}s, sep {time.time() - t1:.0f}s)", flush=True)
        save()
        if nxt == m:
            conv = True
            break
        m = nxt
    rec.update(converged=conv, margin=m, margin_sd=m / sigma, time_s=used(), iters_n=len(loop),
               status=res["status"] if res else -1, done=True,
               job=os.environ.get("SLURM_JOB_ID", "local"))
    if res is not None and res["x"] is not None:
        rec["final"] = A["judge"](res["x"])
    save()
    print(f"cmargin {args.inst} r{k}: converged {conv}, margin {m / sigma:.2f} sd, "
          f"{rec.get('final', {}).get('truth')}, {used():.0f}s", flush=True)


if __name__ == "__main__":
    main()
