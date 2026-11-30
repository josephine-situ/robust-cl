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


def _w_draw(model, y, th0, Xs, h0, snorm, sig, sense, seed):
    """One W for one output (module level, for the worker pool): the max over the
    domain sample of the adverse change, sense-signed, over the linearized sd."""
    e = sig * np.random.default_rng(list(seed)).standard_normal(len(y))
    th, _ = model.train(y + e, th0)
    return float((-sense * (model.predict(Xs, th) - h0) / snorm).max())


def stage_focp(args):
    """FO-CP on P3, run k (noise redraw k, cost vector k), as F2 on SS1 but with one
    set per output: theta0 per output = the cold fit polished (fix A), stored;
    radius (c) JOINT over the outputs (per draw the max over outputs of W, the
    adverse change over ||sigma s(x)|| on the domain sample); the loop with a cut
    per violated output (separation: multistart ascent of the adverse direction,
    -h for a floor and +h for a cap; cuts enforced tau = 0.05 sigma inside);
    then the a posteriori attack. On the same theta0: the nominal and margins."""
    import torch
    from probe_focp import (WORKERS, MLPModel, Sensitivity, _master, _pool, _solve, ascend, polish)
    from probe_rc_ridge import cost_vectors, setup
    torch.set_num_threads(1)
    inst, md, _ = setup()
    lb, ub = inst.variable_lb, inst.variable_ub
    z = np.load(os.path.join(OUT_DIR, "p3multi_data.npz"))
    X, Y, Xd = z["X_train"], z["Y_train"], z["X_dom"]
    cons = list(args.cons)
    idx = {o: OUTPUTS.index(o) for o in cons}
    sd_b = float(np.nanstd(Y[:, 0]))
    sig = {o: 2.0 / sd_b * float(np.nanstd(Y[:, idx[o]])) for o in cons}
    lim = dict(zip(cons, args.limits))
    tau = {o: 0.05 * sig[o] for o in cons}
    k = args.redraw
    cost = cost_vectors("paper", k + 1, inst)[k]
    tag = f"p3focp_{'-'.join(cons)}_r{k:03d}"
    path = os.path.join(OUT_DIR, tag + ".json")
    rec = json.load(open(path)) if os.path.exists(path) else {"run": k, "cons": cons, "limits": lim,
                                                              "sigma": sig, "rows": []}

    def save():
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1)
    ys, models, th0, thc = {}, {}, {}, {}
    fpath = os.path.join(OUT_DIR, tag + "_fits.npz")
    store = dict(np.load(fpath)) if os.path.exists(fpath) else {}
    for o in cons:
        ystar = Y[:, idx[o]]
        ys[o] = ystar + sig[o] * np.random.default_rng([0, k, 31, idx[o]]).standard_normal(len(ystar))
        models[o] = MLPModel(X, lb, ub, ys[o], alpha=1.0)
        if f"theta0_{o}" not in store:
            raw, _ = models[o].cold_fit(ys[o], seed=k)
            store[f"theta0_{o}"], info = polish(models[o], ys[o], raw)
            store[f"clean_{o}"] = models[o].train(ystar, store[f"theta0_{o}"])[0]
            rec.setdefault("polish", {})[o] = info
            np.savez(fpath, **store)
        th0[o], thc[o] = store[f"theta0_{o}"], store[f"clean_{o}"]
    save()

    # radius (c), joint over the outputs, on the domain sample
    if "R" not in rec:
        Xs = Xd[: args.n_sample]
        snorm, h0 = {}, {}
        for o in cons:
            sens = Sensitivity(models[o], th0[o], ys[o])
            snorm[o] = np.concatenate([sig[o] * np.linalg.norm(sens.dh_dy(Xs[i:i + 2000], None), axis=0)
                                       for i in range(0, len(Xs), 2000)])
            h0[o] = models[o].predict(Xs, th0[o])
        jobs = [(o, i) for i in range(args.n_draws) for o in cons]
        argl = [(models[o], ys[o], th0[o], Xs, h0[o], snorm[o], sig[o], SENSE[o], (0, k, 11, i, idx[o]))
                for o, i in jobs]
        out = (list(_pool(WORKERS).map(_w_draw, *zip(*argl))) if WORKERS > 1 else [_w_draw(*a) for a in argl])
        W = {o: [w for (oo, _), w in zip(jobs, out) if oo == o] for o in cons}
        Wj = np.max([W[o] for o in cons], axis=0)
        kk = min(int(np.ceil((args.n_draws + 1) * (1 - args.eps))), args.n_draws)
        kb = min(int(np.ceil((args.n_draws + 1) * (1 - args.eps / len(cons)))), args.n_draws)
        rec.update(R=float(np.sort(Wj)[kk - 1]), W=W,
                   R_by_output={o: float(np.sort(W[o])[kk - 1]) for o in cons},
                   R_bonferroni=float(max(np.sort(W[o])[kb - 1] for o in cons)))
        save()
        print(f"p3 r{k}: R {rec['R']:.2f} (by output {rec['R_by_output']}, Bonferroni {rec['R_bonferroni']:.2f})",
              flush=True)
    R = rec["R"]

    def judge(xs):
        tv = outputs(xs)
        out = {"x": xs.tolist(), "obj": float(cost @ xs), "per": {}}
        for o in cons:
            c = float(models[o].predict(xs[None], thc[o])[0])
            out["per"][o] = {"h": float(models[o].predict(xs[None], th0[o])[0]), "clean": c,
                             "truth": float(tv[idx[o]]),
                             "truth_ok": bool(SENSE[o] * (tv[idx[o]] - lim[o]) >= 0),
                             "clean_ok": bool(SENSE[o] * (c - lim[o]) >= -1e-9)}
        out["truth_ok"] = all(v["truth_ok"] for v in out["per"].values())
        out["clean_ok"] = all(v["clean_ok"] for v in out["per"].values())
        return out
    done = {(r_["kind"], r_["param"]) for r_ in rec["rows"]}

    def master(shift=0.0, cuts=None):
        mm, u, x = _master(inst, lb, ub)
        for o in cons:
            e = models[o].gurobi_out(mm, u, th0[o])
            mm.addConstr(SENSE[o] * e >= SENSE[o] * lim[o] + shift * sig[o])
            for th in (cuts or {}).get(o, []):
                mm.addConstr(SENSE[o] * models[o].gurobi_out(mm, u, th) >= SENSE[o] * lim[o] + tau[o])
        return _solve(mm, u, x, cost, lb, ub)

    def add(kind, param, res, **extra):
        row = {"kind": kind, "param": param, "status": res["status"], "time_s": res["time_s"],
               "feasible": res["x"] is not None}
        if res["x"] is not None:
            row.update(judge(res["x"]))
        row.update(extra)
        rec["rows"].append(row)
        done.add((kind, param))
        save()
    if ("nominal", 0.0) not in done:
        add("nominal", 0.0, master())
    for mg in args.margins:
        if ("margin", mg) not in done:
            add("margin", mg, master(shift=mg))

    if ("focp", 1.0) not in done:
        ck = os.path.join(OUT_DIR, tag + "_cuts.npz")
        loop = rec.setdefault("loop", [])
        cuts, zs = {o: [] for o in cons}, {o: [] for o in cons}
        if os.path.exists(ck) and loop:
            zc = np.load(ck)
            for o in cons:
                cuts[o], zs[o] = list(zc[f"cuts_{o}"]), list(zc[f"zs_{o}"])
        rng = np.random.default_rng([0, k, 13, len(loop)])
        n = len(X)
        t_loop, conv, res = time.time(), False, None
        while len(loop) < args.max_iter:
            res = master(cuts=cuts)
            if res["x"] is None:
                break
            x = res["x"]
            it = {"obj": float(cost @ x), "master_s": res["time_s"], "worst": {}, "sep_s": {}}
            added = 0
            for o in cons:
                sgn = -SENSE[o]                       # the adversary lowers a floor, raises a cap
                starts = [("zero", np.zeros(n))]
                if cuts[o]:
                    hs = [sgn * float(models[o].predict(x[None], th)[0]) for th in cuts[o]]
                    starts.append(("warm", zs[o][int(np.argmax(hs))]))
                for j in range(4):
                    g = rng.standard_normal(n)
                    starts.append((f"random{j}", R * g / np.linalg.norm(g)))
                t1 = time.time()
                best = ascend(models[o], x, ys[o], sig[o], R, th0[o], starts, None, sign=sgn, max_steps=20)
                worst = float(models[o].predict(x[None], best["theta"])[0])
                it["worst"][o], it["sep_s"][o] = worst, time.time() - t1
                if SENSE[o] * (worst - lim[o]) < 0:
                    cuts[o].append(best["theta"])
                    zs[o].append(best["z"])
                    added += 1
            loop.append(it)
            print(f"p3 r{k} iter {len(loop)}: obj {it['obj']:.2f} cuts +{added} "
                  + " ".join(f"{o} {SENSE[o] * (it['worst'][o] - lim[o]) / sig[o]:+.2f}sd" for o in cons), flush=True)
            if added == 0:
                conv = True
                break
            np.savez(ck, **{f"cuts_{o}": np.array(cuts[o]).reshape(len(cuts[o]), models[o].p) for o in cons},
                     **{f"zs_{o}": np.array(zs[o]).reshape(len(zs[o]), n) for o in cons})
            save()
        if res is not None and res["x"] is not None:
            add("focp", 1.0, dict(res, time_s=time.time() - t_loop), R=R, iters=len(loop), converged=conv,
                n_cuts={o: len(cuts[o]) for o in cons})
        else:
            add("focp", 1.0, {"status": res["status"] if res else -1, "time_s": time.time() - t_loop, "x": None},
                R=R, iters=len(loop), converged=False)
    rec["done"] = True
    save()
    rows = {(r_["kind"], r_["param"]): r_ for r_ in rec["rows"]}
    print(f"p3 r{k} done: " + "; ".join(f"{kd} {pm:g}: {'infeas' if not r_['feasible'] else r_['truth_ok']}"
                                       for (kd, pm), r_ in rows.items()), flush=True)


def stage_summary(args):
    import glob
    R = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"p3focp_{'-'.join(args.cons)}_r*[0-9].json")))]
    R = [r for r in R if r.get("rows")]
    print(f"{len(R)} runs; radius median {np.median([r['R'] for r in R]):.2f} "
          f"(Bonferroni {np.median([r['R_bonferroni'] for r in R]):.2f})")
    keys = sorted({(r_["kind"], r_["param"]) for r in R for r_ in r["rows"]})
    for key in keys:
        rows = [(r, next(x for x in r["rows"] if (x["kind"], x["param"]) == key)) for r in R
                if any((x["kind"], x["param"]) == key for x in r["rows"])]
        f = [(r, x) for r, x in rows if x["feasible"]]
        nom = {r["run"]: next(x for x in r["rows"] if x["kind"] == "nominal") for r in R}
        cost = [100 * (x["obj"] - nom[r["run"]]["obj"]) / abs(nom[r["run"]]["obj"]) for r, x in f]
        print(f"{key[0]:8s} {key[1]:4g} | n {len(rows)} | feasible {len(f) / max(len(rows), 1):.2f} | joint truth "
              f"{np.mean([x['truth_ok'] for _, x in f]):.2f} | joint clean {np.mean([x['clean_ok'] for _, x in f]):.2f} "
              f"| cost {np.mean(cost):+.2f}% | time median {np.median([x['time_s'] for _, x in rows]):.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "nominal", "focp", "summary"], required=True)
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--cons", nargs="*", default=["benz", "eth", "h2rec"])
    ap.add_argument("--limits", type=float, nargs="*", default=[50.0, 0.055, 0.62])
    ap.add_argument("--margins", type=float, nargs="*", default=[0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--n-sample", type=int, default=5000, help="data: domain sample size; focp: points used for W")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = ap.parse_args()
    {"data": stage_data, "nominal": stage_nominal, "focp": stage_focp, "summary": stage_summary}[args.stage](args)
