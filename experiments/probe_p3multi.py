"""Probe P3-multi (2026-11-30, JS: "try a similar, not chemotherapy, problem"):
a reactor instance with SEVERAL learned constraints, judged by the exact ODE.
A probe for Paper A: it imports no runner and writes only under
results/paper_a/prelim/.

The DMA-MR reactor (src/data/dma_mr.py) integrates eight flows: tube and shell
CH4 / C2H6 / H2 / C6H6. SS1 learns one of them (benzene, F_C6H6 >= 50 g/h).
Candidate learned constraints from the same integration, each with an exact
truth:
    benz   benzene outlet flow [g/h]            >= 50 (SS1's floor)
    eth    ethane slip, tube outlet [mmol/h]    <= cap (by-product limit)
    h2rec  H2 recovered through the membrane,   >= floor (separation quality)
           shell / (tube + shell) at the outlet
    conv   CH4 conversion, 1 - CH4 out / CH4 in >= floor
Stage data: the outputs at SS1's 1,000 training designs and a 5,000-point
domain sample, with their percentiles, so the limits can be placed where they
bind. Stage nominal (next): one network per output fitted to noisy labels, the
nominal MIP on Ovalle et al.'s cost vectors with all constraints, judged by the
ODE; go if the nominal violates jointly in at least 15% of runs with at least
two constraints binding, and a margin leaves most runs feasible (headroom).

    python experiments/probe_p3multi.py --stage data
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.integrate as spint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data import dma_mr as D  # noqa: E402

OUT_DIR = os.path.join("results", "paper_a", "prelim")
OUTPUTS = ("benz", "eth", "h2rec", "conv")


def outputs(u):
    """All candidate outputs for one design u = (v0, v_He, T, dt, L)."""
    v0, v_He, T, dt, L = (float(t) for t in u)
    At = 0.25 * np.pi * dt ** 2
    Ft0 = D.PT * v0 / (D.R_GAS * T)
    F_He = D.PS * v_He / (D.R_GAS * T)
    try:
        sol = spint.solve_ivp(D._dma_mr_rhs, (0.0, L), np.hstack((Ft0, np.zeros(7))),
                              args=(D.K1, D.K1_INV, D.K2, D.K2_INV, T, D.Q_MEM, D.PT, v0, At, Ft0, D.PS,
                                    v_He, F_He, dt, D.SELEC), rtol=D.RTOL, atol=D.ATOL)
    except Exception:
        return [np.nan] * len(OUTPUTS)
    if not sol.success:
        return [np.nan] * len(OUTPUTS)
    F = sol.y[:, -1]
    return [F[3] * 1000 * D.MM_B, F[1] * 1000, F[6] / max(F[2] + F[6], 1e-12), 1 - (F[0] + F[4]) / Ft0]


def stage_data(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from probe_focp import setup
    from probe_rc_ridge import domain_sample
    inst, md, _ = setup()
    t0 = time.time()
    from multiprocessing import Pool
    Xd = domain_sample(inst.variable_lb, inst.variable_ub, inst, args.n_sample, seed=0)
    with Pool(args.procs) as pool:
        Ytr = np.array(pool.map(outputs, list(md.X_train), chunksize=20))
        Yd = np.array(pool.map(outputs, list(Xd), chunksize=20))
    np.savez(os.path.join(OUT_DIR, "p3multi_data.npz"), X_train=md.X_train, Y_train=Ytr, X_dom=Xd, Y_dom=Yd)
    chk = float(np.nanmax(np.abs(Ytr[:, 0] - md.y_true)))
    out = {"outputs": OUTPUTS, "benz_check_vs_y_true": chk, "time_s": time.time() - t0, "percentiles": {}}
    for j, o in enumerate(OUTPUTS):
        for name, Y in (("train", Ytr), ("domain", Yd)):
            v = Y[:, j][np.isfinite(Y[:, j])]
            out["percentiles"][f"{o}_{name}"] = {str(q): float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)}
            out["percentiles"][f"{o}_{name}"]["sd"] = float(v.std())
    out["corr_train"] = np.corrcoef(Ytr[np.isfinite(Ytr).all(axis=1)].T).round(3).tolist()
    with open(os.path.join(OUT_DIR, "p3multi_data.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1), flush=True)


SENSE = {"benz": 1.0, "eth": -1.0, "h2rec": 1.0, "conv": 1.0}     # +1: output >= limit; -1: output <= limit


def stage_nominal(args):
    """Go / no-go: per run k (noise redraw k with Ovalle et al.'s cost vector k), one
    (32, 32) network per chosen output (alpha 1, SS1's CV choice) fitted cold to
    y + sigma_o N(0, I), sigma_o = (SS1's sigma 2 / benzene's training sd) x the
    output's training sd (the same noise-to-spread ratio as SS1); the clean-label
    reference T(y*) from theta0; the nominal MIP with every chosen constraint and
    margins m x sigma_o toward the safe side; judged by the ODE."""
    import torch
    import gurobipy as gp
    from probe_focp import MLPModel, _master, _solve
    from probe_rc_ridge import cost_vectors, setup
    torch.set_num_threads(1)
    inst, md, _ = setup()
    lb, ub = inst.variable_lb, inst.variable_ub
    z = np.load(os.path.join(OUT_DIR, "p3multi_data.npz"))
    X, Y = z["X_train"], z["Y_train"]
    idx = [OUTPUTS.index(o) for o in args.cons]
    sd_b = float(np.nanstd(Y[:, 0]))
    sig = {o: 2.0 / sd_b * float(np.nanstd(Y[:, OUTPUTS.index(o)])) for o in args.cons}
    lim = dict(zip(args.cons, args.limits))
    costs = cost_vectors("paper", args.first + args.n, inst)
    for k in range(args.first, args.first + args.n):
        path = os.path.join(OUT_DIR, f"p3multi_{'-'.join(args.cons)}_r{k:03d}.json")
        if os.path.exists(path):
            continue
        rec = {"run": k, "cons": list(args.cons), "limits": lim, "sigma": sig, "rows": []}
        models = {}
        for o, j in zip(args.cons, idx):
            ystar = Y[:, j]
            y = ystar + sig[o] * np.random.default_rng([0, k, 31, j]).standard_normal(len(ystar))
            m_ = MLPModel(X, lb, ub, y, alpha=1.0)
            th0, _ = m_.cold_fit(y, seed=k)
            thc, _ = m_.train(ystar, th0)
            models[o] = (m_, th0, thc)
        for mg in [0.0] + list(args.margins):
            mm, u, x = _master(inst, lb, ub)
            mm.Params.TimeLimit = 300
            for o in args.cons:
                m_, th0, _ = models[o]
                e = m_.gurobi_out(mm, u, th0)
                if SENSE[o] > 0:
                    mm.addConstr(e >= lim[o] + mg * sig[o])
                else:
                    mm.addConstr(e <= lim[o] - mg * sig[o])
            res = _solve(mm, u, x, costs[k], lb, ub)
            row = {"margin": mg, "status": res["status"], "time_s": res["time_s"], "feasible": res["x"] is not None}
            if res["x"] is not None:
                xs = res["x"]
                tv = outputs(xs)
                row.update(x=xs.tolist(), obj=float(costs[k] @ xs), per={})
                for o, j in zip(args.cons, idx):
                    m_, th0, thc = models[o]
                    h, c = float(m_.predict(xs[None], th0)[0]), float(m_.predict(xs[None], thc)[0])
                    row["per"][o] = {"h": h, "clean": c, "truth": float(tv[j]),
                                     "truth_ok": bool(SENSE[o] * (tv[j] - lim[o]) >= 0),
                                     "clean_ok": bool(SENSE[o] * (c - lim[o]) >= -1e-9),
                                     "binding": bool(abs(h - lim[o] - SENSE[o] * mg * sig[o]) < 1e-3 * sig[o] + 1e-6)}
                row["truth_ok"] = all(v["truth_ok"] for v in row["per"].values())
                row["clean_ok"] = all(v["clean_ok"] for v in row["per"].values())
            rec["rows"].append(row)
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1)
        r0 = rec["rows"][0]
        print(f"p3 r{k}: nominal truth_ok {r0.get('truth_ok')} binding "
              f"{[o for o, v in r0.get('per', {}).items() if v['binding']]}; margins "
              + ", ".join(f"{r_['margin']:g}: {'infeas' if not r_['feasible'] else r_['truth_ok']}" for r_ in rec["rows"][1:]),
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "nominal"], required=True)
    ap.add_argument("--cons", nargs="*", default=["benz", "eth", "h2rec"])
    ap.add_argument("--limits", type=float, nargs="*", default=[50.0])
    ap.add_argument("--margins", type=float, nargs="*", default=[1.0, 2.0])
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--n-sample", type=int, default=5000)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = ap.parse_args()
    {"data": stage_data, "nominal": stage_nominal}[args.stage](args)
