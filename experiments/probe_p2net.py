"""Probe P2-net (paper/paper_plan.md, Chemotherapy, "Third example"): go/no-go
for SS2, semi-synthetic chemotherapy with networks, arm (ii) only. A probe for
Paper A: it imports no runner and writes only under results/paper_a/prelim/.
The design is the PROPOSED one (2026-11-29), awaiting JS's confirmation.

Truth (arm ii, realizable): per toxicity outcome, a network fitted to the raw
rates of all 416 arms (the protocol's full cohort, gt_eval_data), the same
class the method embeds. Labels for the 320 training arms are drawn as
Binomial(N_i, p*_k(x_i)) / N_i with the real arm sizes N_i (N_Patient):
heteroscedastic, non-Gaussian. Limits on the raw scale: b_k = the raw rate at
Maragno et al.'s 0.6 percentile rank of the training rates (percentile_inverse).
Objective: the protocol's survival model (its CV pick, trained once on the real
data, fixed). Decision space: the protocol's (at most 3 drugs, convex hull of
the training regimens), context fixed to the test cohort.

Run r pairs noise redraw r with test cohort r (96 runs). Per run: one network
per outcome fitted cold to the noisy labels (architecture and alpha fixed
beforehand: --hidden, alpha by 5-fold CV on a pilot draw), the clean-label
reference T(p*) from that fit, the nominal MIP. Recorded: whether the cohort
has a nominally feasible regimen, and at the nominal decision each outcome's
model value, truth and clean-label value against b_k (joint feasibility
against the truth and the clean-label model; which constraints bind).

No-go if the nominal meets all five constraints against the truth in at least
85% of the feasible runs (nothing to protect), or fewer than half the cohorts
are nominally feasible.

    python experiments/probe_p2net.py --stage truth        # truth nets + pilot CV of alpha
    python experiments/probe_p2net.py --stage runs --first 0 --n 8
    python experiments/probe_p2net.py --stage summary
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_focp import MLPModel, _save  # noqa: E402
from src.data.instances import gastric_instance  # noqa: E402
from src.data.gastric_v11 import percentile_inverse  # noqa: E402
from src.methods.nominal import (add_problem_constraints, build_decision_vars,  # noqa: E402
                                 build_and_set_objective, embed_constraints,
                                 train_constraint_models)

OUT_DIR = os.path.join("results", "paper_a", "prelim")
TOX = ["dlt", "blood", "constitutional", "infection", "gi"]
ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
TIME_LIMIT = 120
P_CLIP = 1e-3


def setup(hidden):
    inst = gastric_instance()
    # scaling bounds: the variable bounds widened to the test contexts (the split is
    # temporal, so e.g. later publication years occur only in test cohorts), so every
    # embedded input lies in [-1, 1], which the ReLU embedding's big-M bounds assume
    lb = np.minimum(inst.variable_lb.astype(float), inst.X_test.min(axis=0))
    ub = np.maximum(inst.variable_ub.astype(float), inst.X_test.max(axis=0))
    ub_s = np.where(ub > lb, ub, lb + 1.0)          # fixed features: unit width
    N = inst.X_train[:, inst.feature_names.index("N_Patient")]
    js = {t: next(i for i, c in enumerate(inst.constraints) if c.name == f"{t}_constraint") for t in TOX}
    raw = {t: inst.constraints[js[t]].models_data[0].y_true for t in TOX}
    b = {t: float(percentile_inverse(raw[t])(inst.constraints[js[t]].rhs)) for t in TOX}
    return inst, lb, ub_s, N, raw, b


def cv_alpha(X, y, lb, ub, hidden, seed):
    from sklearn.model_selection import KFold
    mse = {}
    for a in ALPHAS:
        err = []
        for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
            m = MLPModel(X[tr], lb, ub, y[tr], alpha=a, hidden=hidden)
            th, _ = m.cold_fit(y[tr], seed=seed + f)
            err.append(np.mean((y[te] - m.predict(X[te], th)) ** 2))
        mse[a] = float(np.mean(err))
    return min(mse, key=mse.get), mse


def tag_of(hidden):
    return "x".join(map(str, hidden))


def stage_truth(args):
    inst, lb, ub_s, N, raw, b = setup(args.hidden)
    out = {"hidden": list(args.hidden), "b": b, "truth": {}, "model_alpha": {}}
    th = {}
    for t in TOX:
        Xa, ya = inst.gt_eval_data[t]["X"], np.asarray(inst.gt_eval_data[t]["y"], float)
        a_t, mse_t = cv_alpha(Xa, ya, lb, ub_s, args.hidden, seed=0)
        mt = MLPModel(Xa, lb, ub_s, ya, alpha=a_t, hidden=args.hidden)
        th[t], _ = mt.cold_fit(ya, seed=0)
        pstar = mt.predict(inst.X_train, th[t])
        out["truth"][t] = {"alpha": a_t, "cv_mse": mse_t, "label_var": float(ya.var()),
                           "r2_in": float(1 - np.mean((ya - mt.predict(Xa, th[t])) ** 2) / ya.var()),
                           "p_train_range": [float(pstar.min()), float(pstar.max())],
                           "frac_train_above_b": float(np.mean(pstar > b[t]))}
        # the model's alpha: 5-fold CV on a pilot noisy draw (outside the runs)
        p = np.clip(pstar, P_CLIP, 1 - P_CLIP)
        y_pilot = np.random.default_rng([7, 999, TOX.index(t)]).binomial(N.astype(int), p) / N
        a_m, mse_m = cv_alpha(inst.X_train, y_pilot, lb, ub_s, args.hidden, seed=1)
        out["model_alpha"][t] = {"alpha": a_m, "cv_mse": mse_m,
                                 "binomial_var_mean": float(np.mean(p * (1 - p) / N))}
        print(f"{t}: b {b[t]:.3f}; truth alpha {a_t} (in-sample R2 {out['truth'][t]['r2_in']:.2f}); "
              f"model alpha {a_m}", flush=True)
    np.savez(os.path.join(OUT_DIR, f"p2net_truth_{tag_of(args.hidden)}.npz"), **{t: th[t] for t in TOX})
    _save(f"p2net_truth_{tag_of(args.hidden)}.json", out)


def stage_runs(args):
    hid = tag_of(args.hidden)
    meta = json.load(open(os.path.join(OUT_DIR, f"p2net_truth_{hid}.json")))
    thz = np.load(os.path.join(OUT_DIR, f"p2net_truth_{hid}.npz"))
    inst, lb, ub_s, N, raw, b = setup(args.hidden)
    Xtr = inst.X_train
    trained = train_constraint_models(inst)                       # the protocol's CV picks
    obj_only = [[e for e in row if e[2] != 0.0] for row in trained]   # survival only
    truth = {}
    for t in TOX:
        Xa, ya = inst.gt_eval_data[t]["X"], np.asarray(inst.gt_eval_data[t]["y"], float)
        mt = MLPModel(Xa, lb, ub_s, ya, alpha=meta["truth"][t]["alpha"], hidden=args.hidden)
        truth[t] = (mt, thz[t])
    for r in range(args.first, min(args.first + args.n, len(inst.X_test))):
        path = os.path.join(OUT_DIR, f"p2net_{hid}_r{r:03d}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        rec = {"run": r, "cohort": r, "hidden": list(args.hidden), "b": b, "outcomes": {}}
        models = {}
        for t in TOX:
            mt, tht = truth[t]
            p = np.clip(mt.predict(Xtr, tht), P_CLIP, 1 - P_CLIP)
            y = np.random.default_rng([7, r, TOX.index(t)]).binomial(N.astype(int), p) / N
            mm = MLPModel(Xtr, lb, ub_s, y, alpha=meta["model_alpha"][t]["alpha"], hidden=args.hidden)
            th0, info = mm.cold_fit(y, seed=r)
            thc, _ = mm.train(p, th0)                      # clean-label reference T(p*)
            models[t] = (mm, th0, thc)
            rec["outcomes"][t] = {"fit_ok": bool(info["ok"]),
                                  "label_noise_sd": float(np.std(y - p)),
                                  "fit_rmse_vs_truth": float(np.sqrt(np.mean((mm.predict(Xtr, th0) - p) ** 2)))}
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = TIME_LIMIT
        m.Params.Threads = 1
        x = build_decision_vars(m, inst)
        _, _, obj_terms = embed_constraints(m, x, inst, obj_only, name_prefix="p2")
        add_problem_constraints(m, x, inst)
        build_and_set_objective(m, x, inst, obj_terms)
        for k in inst.context_var_indices:
            x[k].LB = x[k].UB = float(inst.X_test[r, k])
        u = [2.0 * (x[j] - lb[j]) / (ub_s[j] - lb[j]) - 1.0 for j in range(len(x))]
        for t in TOX:
            mm, th0, _ = models[t]
            m.addConstr(mm.gurobi_out(m, u, th0) <= b[t], name=f"tox_{t}")
        m.optimize()
        rec.update(status=int(m.Status), time_s=time.time() - t0, feasible=bool(m.SolCount > 0))
        if m.SolCount > 0:
            xs = np.array([v.X for v in x])
            rec["x"] = xs.tolist()
            rec["mip_gap"] = float(m.MIPGap)
            for t in TOX:
                mm, th0, thc = models[t]
                mt, tht = truth[t]
                rec["outcomes"][t].update(model=float(mm.predict(xs[None], th0)[0]),
                                          clean=float(mm.predict(xs[None], thc)[0]),
                                          truth=float(mt.predict(xs[None], tht)[0]))
            rec["truth_ok"] = all(rec["outcomes"][t]["truth"] <= b[t] for t in TOX)
            rec["clean_ok"] = all(rec["outcomes"][t]["clean"] <= b[t] for t in TOX)
            rec["binding"] = [t for t in TOX if rec["outcomes"][t]["model"] >= b[t] - 1e-3]
        _save(os.path.basename(path), rec)
        print(f"run {r}: status {rec['status']} feasible {rec['feasible']} truth_ok {rec.get('truth_ok')} "
              f"clean_ok {rec.get('clean_ok')} binding {rec.get('binding')} ({rec['time_s']:.0f}s)", flush=True)


def stage_summary(args):
    hid = tag_of(args.hidden)
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"p2net_{hid}_r*.json")))]
    feas = [r for r in recs if r["feasible"]]
    print(f"{len(recs)} runs; nominally feasible {len(feas)} ({len(feas) / max(len(recs), 1):.2f})")
    if not feas:
        return
    print(f"joint feasibility at the nominal decision: truth {np.mean([r['truth_ok'] for r in feas]):.2f}, "
          f"clean-label {np.mean([r['clean_ok'] for r in feas]):.2f}")
    for t in TOX:
        tr = np.mean([r["outcomes"][t]["truth"] <= r["b"][t] for r in feas])
        bd = np.mean([t in r["binding"] for r in feas])
        sd = np.mean([r["outcomes"][t]["label_noise_sd"] for r in feas])
        print(f"  {t}: b {feas[0]['b'][t]:.3f}, truth-feasible {tr:.2f}, binding {bd:.2f}, label noise sd {sd:.3f}")
    print(f"binding constraints per run: mean {np.mean([len(r['binding']) for r in feas]):.1f}; "
          f"median time {np.median([r['time_s'] for r in recs]):.0f} s")
    go = (np.mean([r['truth_ok'] for r in feas]) < 0.85) and (len(feas) >= 0.5 * len(recs))
    print("GO" if go else "NO-GO", "(no-go if truth feasibility >= 0.85 or < half the cohorts feasible)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["truth", "runs", "summary"], required=True)
    ap.add_argument("--hidden", type=lambda s: tuple(int(v) for v in s.split("x")), default=(10, 5))
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    {"truth": stage_truth, "runs": stage_runs, "summary": stage_summary}[args.stage](args)
