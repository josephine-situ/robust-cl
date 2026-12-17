"""The grid and pricing examples (JS, 2026-11-30; paper_plan.md, Sequence,
"Handoff 2026-11-30 evening"): FO-CP and the baselines with several learned
constraints, on the instances of probe_newinst.py (both GO). A probe for Paper A:
it imports no runner and writes only under results/paper_a/prelim/
(multi_<inst>_*).

  grid     two-period EV / PV dispatch on the 33-bus feeder; four learned voltage
           limits (midday v14, v30 <= 1.05; evening v17, v32 >= 0.95); labels =
           exact AC power flow + N(0, 0.005^2) at 300 operating points; known
           linear objective
  pricing  four products, learned demand d_j(p) <= C_j; labels Poisson(d_j(p)) at
           500 historical price vectors; the objective (revenue) is a network
           fitted to the observed revenue, once per redraw, the same for every
           method (as on SS2); judged by the true MNL revenue

Stages (one network per learned output, and for pricing one for the objective):
  screen   per architecture, all outputs at alpha = 1 on the screen draws
           (SCREEN_DRAWS); the nominal and the 1 and 2 sd margins must solve to
           optimality (or be proved infeasible) within SCREEN_LIMIT s
  cv       per architecture and output, 5-fold CV over ALPHAS on the pilot draw
           (PILOT); the model per output is the argmin CV MSE over the screened
           architectures (the rule used everywhere)
  fit      per noise redraw k: theta0 = the cold fit POLISHED to a local minimum
           (probe_focp.polish, fix A); the clean-label fit T(y*) from theta0; the
           objective network; the baselines' own fits (h80 and C-MICL's width net
           on an 80 / 20 split; WRAP_P_MAX bootstrap networks per output); radius
           (c) JOINT over the outputs on a domain sample (draw i: e'_o = sigma_o
           N(0, I) for every o, labels kept in their bounds; W_io = max over the
           sample of the ADVERSE change of h_o (up for a cap, down for a floor)
           over ||sigma_o s_o(x)||; W_i = max_o W_io; R = the ceil((N+1)(1-eps))-th
           smallest)
  run      per redraw k: the nominal; margins m x the output's noise sd at its
           limit; FO-CP at scales s x R (one set per output, a cut per violated
           output, cuts tau = 0.05 sd inside; then the a posteriori attack); split
           conformal and C-MICL per output (one- and two-sided over CONF_ALPHAS);
           the wrapper (P = 20 over WRAP_ALPHAS, P = 50 at a = 0; incumbents
           logged). Resumable per row and per FO-CP iteration.
  summary  per method and setting: prescribed, joint truth / clean feasibility
           (standard errors by redraw), true objective lost against the nominal,
           the equal-feasibility frontier (frontier_wfp.py's interpolation) and
           the time-limit rule (q5_optimal.py: >= 95% proved optimal or infeasible)

Noise sd sigma_o per row (the KNOWN sd, as SS1's sigma = 2 and SS2's binomial sd):
grid 0.005 on every row; pricing sqrt(d_j(p_i)) (Poisson), labels boxed at 0.

    python experiments/probe_multi.py --inst grid --stage screen --arch 16x16
    python experiments/probe_multi.py --inst grid --stage cv --arch 16x16
    python experiments/probe_multi.py --inst grid --stage fit --redraw 0
    python experiments/probe_multi.py --inst grid --stage run --redraw 0
    python experiments/probe_multi.py --inst grid --stage summary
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
from probe_focp import (WORKERS, MLPModel, Sensitivity, _pool, _save, arch_tag, ascend,  # noqa: E402
                        cv_net, parse_arch)
from probe_newinst import INSTANCES  # noqa: E402

OUT_DIR = os.path.join("results", "paper_a", "prelim")
ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
MARGINS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]    # x each output's noise sd at its limit
SCALES = [0.5, 0.75, 1.0]                          # FO-CP: s x radius (c)
WRAP_ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3]
WRAP_P, WRAP_P_MAX = 20, 50
TIME_LIMIT = 300
SCREEN_DRAWS, SCREEN_LIMIT = (900, 901, 902), 60.0
PILOT = 999
SOLVED = (2, 3, 4)                                 # optimal, infeasible, infeasible or unbounded
OBJ = "_obj"


class Multi:
    def __init__(self, name):
        self.name = name
        self.inst = INSTANCES[name]()
        inst = self.inst
        self.lb = inst.lb
        self.ub_s = np.where(inst.ub > inst.lb, inst.ub, inst.lb + 1)
        self.outputs = list(inst.outputs)
        self.sense, self.limit, self.sd = inst.sense, inst.limit, inst.noise_sd_at_limit
        self.learned_obj = not hasattr(inst, "known_obj")
        self.box = (0.0, np.inf) if name.startswith("pricing") else None
        self.fitted = self.outputs + ([OBJ] if self.learned_obj else [])

    def data(self, k):
        """Redraw k's history: X, noisy labels, clean labels, observed objective."""
        return self.inst.history(k)

    def sigma(self, o, clean):
        if self.name.startswith("pricing"):
            return np.sqrt(np.maximum(clean[o], 1e-6))
        return np.full(len(clean[o]), float(self.inst.SD))

    def model(self, X, y, hidden, alpha):
        return MLPModel(X, self.lb, self.ub_s, y, alpha=alpha, hidden=hidden)

    def true_obj(self, x):
        if self.name.startswith("pricing"):
            return float(self.inst.revenue(x[None])[0])
        return float(self.inst.true_obj(x))

    def master(self, obj_fit=None, limit=TIME_LIMIT):
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = limit
        m.Params.Threads = int(os.environ.get("GRB_THREADS", "1"))
        inst = self.inst
        x = [m.addVar(lb=float(inst.lb[j]), ub=float(inst.ub[j])) for j in range(len(inst.lb))]
        inst.side(m, x)
        u = [2.0 * (x[j] - self.lb[j]) / (self.ub_s[j] - self.lb[j]) - 1.0 for j in range(len(x))]
        if self.learned_obj:
            mo, tho = obj_fit
            oexpr = mo.gurobi_out(m, u, tho)
        else:
            oexpr = gp.quicksum(float(cj) * x[j] for j, cj in enumerate(inst.known_obj()))
        m.setObjective(oexpr, GRB.MAXIMIZE)
        return m, x, u

    def con(self, m, o, expr, shift=0.0):
        """sense * h >= sense * limit + shift (shift > 0 tightens)."""
        s = self.sense[o]
        m.addConstr(s * expr >= s * self.limit[o] + shift)

    def solve(self, m, x, cb=None):
        t0 = time.time()
        m.optimize(cb) if cb is not None else m.optimize()
        out = {"status": int(m.Status), "time_s": time.time() - t0, "x": None}
        if m.SolCount > 0:
            out.update(x=np.clip(np.array([v.X for v in x]), self.inst.lb, self.inst.ub), obj=float(m.ObjVal),
                       mip_gap=float(m.MIPGap) if m.IsMIP else 0.0)
        return out

    def domain_sample(self, n, seed):
        """Uniform on the decision box, kept where the side constraints hold."""
        rng = np.random.default_rng([seed, 23])
        X = rng.uniform(self.inst.lb, self.inst.ub, size=(4 * n, len(self.inst.lb)))
        if self.name == "grid":
            X = X[np.all(X[:, :3] + X[:, 6:9] <= self.inst.CAP, axis=1)]
        return X[:n]


# --------------------------------------------------------------------------
# Model choice
# --------------------------------------------------------------------------
def stage_screen(args):
    import torch
    torch.set_num_threads(1)
    S = Multi(args.inst)
    hidden = parse_arch(args.arch)
    t0 = time.time()
    times, status = [], []
    ok = True
    for d in SCREEN_DRAWS:
        X, labels, clean, obj = S.data(d)
        fits = {}
        for o in S.fitted:
            y = obj if o == OBJ else labels[o]
            mm = S.model(X, y, hidden, 1.0)
            fits[o] = (mm, mm.cold_fit(y, seed=0)[0])
        for mg in (0.0, 1.0, 2.0):
            m, x, u = S.master(fits.get(OBJ), limit=SCREEN_LIMIT)
            for o in S.outputs:
                mm, th = fits[o]
                S.con(m, o, mm.gurobi_out(m, u, th), mg * S.sd[o])
            res = S.solve(m, x)
            times.append(res["time_s"])
            status.append(res["status"])
            if res["status"] not in SOLVED or res["time_s"] > SCREEN_LIMIT:
                ok = False
                break
        if not ok:
            break
    out = {"inst": args.inst, "hidden": list(hidden), "ok": bool(ok), "n_relu": int(sum(hidden)),
           "max_time": max(times), "median_time": float(np.median(times)), "status": status,
           "problem": "nominal and margins 1, 2 sd, every output's network embedded",
           "limit_s": SCREEN_LIMIT, "draws": list(SCREEN_DRAWS), "wall_s": time.time() - t0}
    _save(f"multi_{args.inst}_screen_{arch_tag(hidden)}.json", out)
    print(f"{args.inst} screen {arch_tag(hidden)}: {'ok' if ok else 'OUT'}, max {max(times):.1f}s, "
          f"statuses {status}", flush=True)


def stage_cv(args):
    import torch
    torch.set_num_threads(1)
    S = Multi(args.inst)
    hidden = parse_arch(args.arch)
    sp = os.path.join(OUT_DIR, f"multi_{args.inst}_screen_{arch_tag(hidden)}.json")
    if not (os.path.exists(sp) and json.load(open(sp))["ok"]):
        print(f"{arch_tag(hidden)} did not pass the screen (or has not run): no CV")
        return
    X, labels, clean, obj = S.data(PILOT)
    for o in ([args.output] if args.output else S.fitted):
        y = obj if o == OBJ else labels[o]

        def make_model(h, a, Xt, yt):
            return S.model(Xt, yt, h, a)
        cv_net(hidden, make_model, X, y, ALPHAS, f"multi_{args.inst}_cv_{o}_{arch_tag(hidden)}.json")


RULE = "argmin"        # --rule: "argmin" (the rule used everywhere) or "1se" (outputs under multi_<inst>_1se_*)


def _tag(inst):
    return inst if RULE == "argmin" else f"{inst}_{RULE}"


def chosen(inst, o):
    """(hidden, alpha) for output o over the screened architectures: argmin CV MSE,
    or with RULE "1se" the smallest network (fewest ReLUs, then the largest alpha)
    whose CV MSE is within one standard error of the minimum (proposed 2026-12-01:
    pricing's argmin networks made FO-CP's masters time out)."""
    ok = {tuple(json.load(open(p))["hidden"]) for p in glob.glob(os.path.join(OUT_DIR, f"multi_{inst}_screen_*.json"))
          if json.load(open(p))["ok"]}
    rows = []
    for p in glob.glob(os.path.join(OUT_DIR, f"multi_{inst}_cv_{o}_*.json")):
        f = json.load(open(p))
        if tuple(f["hidden"]) in ok:
            rows += [dict(r, hidden=tuple(f["hidden"])) for r in f["rows"]]
    if not rows:
        raise SystemExit(f"no CV rows for {inst} {o}: run --stage screen and --stage cv first")
    best = min(rows, key=lambda r: r["cv_mse"])
    if RULE == "1se":
        best = min([r for r in rows if r["cv_mse"] <= best["cv_mse"] + best["cv_se"]],
                   key=lambda r: (sum(r["hidden"]), -r["alpha"]))
    return best["hidden"], best["alpha"]


# --------------------------------------------------------------------------
# Per redraw: fits and radius (c)
# --------------------------------------------------------------------------
def _paths(inst, k):
    b = os.path.join(OUT_DIR, f"multi_{_tag(inst)}_k{k:03d}")
    return {"fits": b + "_fits.npz", "base": b + "_fitsbase.npz", "wrap": b + "_wrapfits.npz",
            "W": b + "_W.npz", "fit_json": b + "_fit.json", "run": b + ".json", "cuts": b + "_{tag}_cuts.npz"}


def _clip(y, box):
    return y if box is None else np.clip(y, box[0], box[1])


def _w_draw(model, y, th0, Xs, h0, snorm, sig, sense, box, seed, limit=None):
    """One draw for one output (module level, for the worker pool): W = the max over
    the domain sample of the adverse change (sense-signed) over ||sigma s(x)||; and,
    given the limit, the gap-aware W_gap = the max of g(x) / ||sigma s(x)|| over the
    points where the adverse change exceeds the nominal slack g = sense (h0 - b) >= 0
    (0 if there is none)."""
    e = sig * np.random.default_rng(list(seed)).standard_normal(len(y))
    th, _ = model.train(_clip(y + e, box), th0)
    adv = -sense * (model.predict(Xs, th) - h0)
    W = float((adv / snorm).max())
    if limit is None:
        return W
    g = sense * (h0 - limit)
    hit = (g >= 0) & (adv > g)
    return W, (float((g[hit] / snorm[hit]).max()) if hit.any() else 0.0)


def stage_fit(args):
    import torch
    from probe_focp import WRAP_FRAC, polish, width_net
    from probe_rc_ridge import CAL_FRAC
    torch.set_num_threads(args.threads)
    S = Multi(args.inst)
    k = args.redraw
    P = _paths(args.inst, k)
    meta = json.load(open(P["fit_json"])) if os.path.exists(P["fit_json"]) else {"inst": args.inst, "redraw": k}

    def save():
        _save(os.path.basename(P["fit_json"]), meta)
    ch = {o: chosen(args.inst, o) for o in S.fitted}
    meta["models"] = {o: {"hidden": list(ch[o][0]), "alpha": ch[o][1]} for o in S.fitted}
    X, labels, clean, obj = S.data(k)
    ys = dict(labels, **({OBJ: obj} if S.learned_obj else {}))
    n = len(X)
    models = {o: S.model(X, ys[o], *ch[o]) for o in S.fitted}
    if os.path.exists(P["fits"]):
        z = np.load(P["fits"])
        th0 = {o: z[f"theta0_{o}"] for o in S.outputs}
    else:
        th0, store, meta["polish"] = {}, {}, {}
        for o in S.outputs:
            raw, info = models[o].cold_fit(ys[o], seed=k)
            th0[o], pinfo = polish(models[o], ys[o], raw)
            store.update({f"theta0_{o}": th0[o], f"raw_{o}": raw,
                          f"clean_{o}": models[o].train(clean[o], th0[o])[0]})
            meta["polish"][o] = dict(pinfo, dead_retries=info["dead_retries"])
            print(f"fit {args.inst} k{k} {o}: eigmin {pinfo['eigmin_in']:.2e} -> {pinfo['eigmin_out']:.2e}, "
                  f"lam_rel {pinfo['lam_rel_in']:.3f} -> {pinfo['lam_rel_out']:.3f}", flush=True)
        if S.learned_obj:
            store[f"theta_{OBJ}"] = models[OBJ].cold_fit(ys[OBJ], seed=k)[0]
        meta["fit_rmse_vs_clean"] = {o: float(np.sqrt(np.mean((models[o].predict(X, th0[o]) - clean[o]) ** 2)))
                                     for o in S.outputs}
        np.savez(P["fits"], **store)
        save()
    if not os.path.exists(P["base"]):
        perm = np.random.default_rng([args.seed, k, 5]).permutation(n)
        n_cal = int(round(CAL_FRAC * n))
        cal, tr = np.sort(perm[:n_cal]), np.sort(perm[n_cal:])
        store = {"cal": cal, "tr": tr}
        for o in S.outputs:
            hm = S.model(X[tr], ys[o][tr], *ch[o])
            store[f"h_{o}"] = hm.cold_fit(ys[o][tr], seed=k)[0]
            resid = np.abs(ys[o][tr] - hm.predict(X[tr], store[f"h_{o}"]))
            store[f"u_{o}"] = width_net(X[tr], resid, S.lb, S.ub_s, seed=k)[1]
        np.savez(P["base"], **store)
        print(f"fit {args.inst} k{k}: baseline fits stored", flush=True)
    if not os.path.exists(P["wrap"]):
        store = {}
        for j, o in enumerate(S.outputs):
            for p in range(WRAP_P_MAX):
                ix = np.random.default_rng([args.seed, k, 3, j, p]).choice(n, int(round(WRAP_FRAC * n)), replace=True)
                bm = S.model(X[ix], ys[o][ix], *ch[o])
                store[f"{o}_{p}"] = bm.cold_fit(ys[o][ix], seed=1000 * k + p)[0]
                store[f"ix_{o}_{p}"] = ix
        np.savez(P["wrap"], **store)
        print(f"fit {args.inst} k{k}: {WRAP_P_MAX} bootstrap networks per output stored", flush=True)
    # Gap-aware radius (2026-12-01, found on pricing: W's max sat where demand ~ 0,
    # far below capacity, where ||sigma s|| is small and a retrain moves h by 2-5
    # units; R = 27). FO-CP adds no margin (master = nominal + cut networks), but to
    # first order its cuts enforce h0 + R ||sigma s|| <= b, the reading radius (c)'s
    # argument rests on. Given it, a draw can cause a violation at x only if its
    # adverse change exceeds the slack g(x) = sense (h0 - b) >= R ||sigma s||,
    # so P(violation at x*) <= P(W_gap >= R) with W_gap = max over {adv > g >= 0} of
    # g / ||sigma s|| <= W: the same argument as radius (c), strictly tighter.
    # R_gap comes from the same draws as R; on redraws fitted before it, from fresh
    # draws (seed suffix 1; stored in *_Wgap.npz, R untouched).
    if "R" not in meta or "R_gap" not in meta:
        Xs = S.domain_sample(args.n_sample, args.seed)
        sig = {o: S.sigma(o, clean) for o in S.outputs}
        snorm, h0 = {}, {}
        for o in S.outputs:
            sens = Sensitivity(models[o], th0[o], ys[o])
            snorm[o] = np.concatenate([np.linalg.norm(sig[o][:, None] * sens.dh_dy(Xs[i:i + 2000], None), axis=0)
                                       for i in range(0, len(Xs), 2000)])
            h0[o] = models[o].predict(Xs, th0[o])
        t1 = time.time()
        jobs = [(o, i) for i in range(args.n_draws) for o in S.outputs]
        fresh = "R" in meta                   # R exists: these draws only give R_gap
        argl = [(models[o], ys[o], th0[o], Xs, h0[o], snorm[o], sig[o], S.sense[o], S.box,
                 (args.seed, k, 11, i, j) + ((1,) if fresh else ()), S.limit[o])
                for o, i in jobs for j in [S.outputs.index(o)]]
        out = (list(_pool(WORKERS).map(_w_draw, *zip(*argl))) if WORKERS > 1 else [_w_draw(*a) for a in argl])
        W = {o: np.array([w[0] for (oo, _), w in zip(jobs, out) if oo == o]) for o in S.outputs}
        Wg = {o: np.array([w[1] for (oo, _), w in zip(jobs, out) if oo == o]) for o in S.outputs}
        N = args.n_draws
        kk = min(int(np.ceil((N + 1) * (1 - args.eps))), N)
        kb = min(int(np.ceil((N + 1) * (1 - args.eps / len(S.outputs)))), N)
        if not fresh:
            np.savez(P["W"], **W)
            Wj = np.max([W[o] for o in S.outputs], axis=0)
            meta.update(R=float(np.sort(Wj)[kk - 1]), R_by_output={o: float(np.sort(W[o])[kk - 1]) for o in S.outputs},
                        R_bonferroni=float(max(np.sort(W[o])[kb - 1] for o in S.outputs)),
                        n_points=int(len(Xs)), n_draws=N, eps=args.eps, radius_s=time.time() - t1)
        np.savez(P["W"].replace("_W.npz", "_Wgap.npz"), **Wg, **{f"W_{o}": W[o] for o in S.outputs})
        Wgj = np.max([Wg[o] for o in S.outputs], axis=0)
        meta.update(R_gap=float(np.sort(Wgj)[kk - 1]),
                    R_gap_by_output={o: float(np.sort(Wg[o])[kk - 1]) for o in S.outputs},
                    R_gap_fresh_draws=fresh)
        save()
    print(f"fit {args.inst} k{k}: R {meta['R']:.2f} (by output "
          + ", ".join(f"{o} {v:.2f}" for o, v in meta["R_by_output"].items())
          + f"; Bonferroni {meta['R_bonferroni']:.2f}); gap-aware R_gap {meta['R_gap']:.2f} (by output "
          + ", ".join(f"{o} {v:.2f}" for o, v in meta["R_gap_by_output"].items()) + ")", flush=True)


def stage_sigmahat(args):
    """R3 (paper_plan.md, "Finalization"; 2026-12-03): recipe step 1, sigma
    estimated from the data, as on the reactor and WFP (probe_focp.sigma_hat_for).
    Per redraw and output: 5-fold out-of-fold residuals of the SAME network class
    (architecture, alpha; fold f a cold fit, seed k + 100 f), stored once.
      grid      homoscedastic: sigma_hat = the OOF RMSE
      pricing2  Poisson counts: sigma_hat_i = phi_hat sqrt(max(h0(x_i), 1)), phi_hat^2
                = mean(oof^2 / max(h_oof, 1)), the out-of-fold Pearson dispersion
                (quasi-Poisson; phi = 1 under the true model)
    Cross-check, not used: the in-sample df-corrected estimate on theta0,
    ||y - h0||^2 / (n - tr S) (Pearson-weighted on pricing2), S = dh0(X)/dy.
    Then radius (c) with sigma_hat in place of the known sigma, on the SAME draws
    as R (seeds (seed, k, 11, i, j)), so R_sh pairs with R draw by draw. Stored in
    multi_<inst>_k<k>_sigmahat.json; nothing else is touched."""
    import torch
    from sklearn.model_selection import KFold
    torch.set_num_threads(args.threads)
    S = Multi(args.inst)
    k = args.redraw
    P = _paths(args.inst, k)
    out_path = P["fit_json"].replace("_fit.json", "_sigmahat.json")
    rec = json.load(open(out_path)) if os.path.exists(out_path) else {"inst": args.inst, "redraw": k}
    meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
    pois = args.inst.startswith("pricing")
    n = len(X)
    if "sigma_hat" not in rec:
        rec.update(sigma_hat={}, sigma_df={}, ratio_hat={}, ratio_df={}, ratio_realized={})
        for o in S.outputs:
            y = ys[o]
            oof, hoof = np.empty(n), np.empty(n)
            for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=k).split(X)):
                mf = S.model(X[tr], y[tr], *ch[o])
                th, _ = mf.cold_fit(y[tr], seed=k + 100 * f)
                hoof[te] = mf.predict(X[te], th)
                oof[te] = y[te] - hoof[te]
            h0 = models[o].predict(X, th0[o])
            trS = float(np.trace(Sensitivity(models[o], th0[o], y).dh_dy(X, None)))
            if pois:
                phi = float(np.sqrt(np.mean(oof ** 2 / np.maximum(hoof, 1.0))))
                phi_df = float(np.sqrt(np.sum((y - h0) ** 2 / np.maximum(h0, 1.0)) / (n - trS)))
                true_sig = S.sigma(o, clean)
                real = float(np.sqrt(np.mean((y - clean[o]) ** 2 / true_sig ** 2)))
                rec["sigma_hat"][o] = {"phi": phi, "base": "sqrt(max(h0, 1))"}
                rec["sigma_df"][o] = {"phi": phi_df, "trS": trS}
                rec["ratio_hat"][o], rec["ratio_df"][o], rec["ratio_realized"][o] = phi, phi_df, real
            else:
                sh = float(np.sqrt(np.mean(oof ** 2)))
                sdf = float(np.sqrt(np.sum((y - h0) ** 2) / (n - trS)))
                rec["sigma_hat"][o] = {"sigma": sh}
                rec["sigma_df"][o] = {"sigma": sdf, "trS": trS}
                rec["ratio_hat"][o], rec["ratio_df"][o] = sh / S.inst.SD, sdf / S.inst.SD
                rec["ratio_realized"][o] = float(np.std(y - clean[o]) / S.inst.SD)
        rec["job"] = os.environ.get("SLURM_JOB_ID", "local")
        _save(os.path.basename(out_path), rec)
        print(f"sigmahat {args.inst} k{k}: sigma_hat / true " + ", ".join(
            f"{o} {rec['ratio_hat'][o]:.3f} (df {rec['ratio_df'][o]:.3f}, realized {rec['ratio_realized'][o]:.3f})"
            for o in S.outputs), flush=True)
    if "R_sh" not in rec:
        sig = sigma_hat_vectors(S, rec, models, th0, X)
        Xs = S.domain_sample(args.n_sample, args.seed)
        snorm, h0 = {}, {}
        for o in S.outputs:
            sens = Sensitivity(models[o], th0[o], ys[o])
            snorm[o] = np.concatenate([np.linalg.norm(sig[o][:, None] * sens.dh_dy(Xs[i:i + 2000], None), axis=0)
                                       for i in range(0, len(Xs), 2000)])
            h0[o] = models[o].predict(Xs, th0[o])
        t1 = time.time()
        jobs = [(o, i) for i in range(args.n_draws) for o in S.outputs]
        argl = [(models[o], ys[o], th0[o], Xs, h0[o], snorm[o], sig[o], S.sense[o], S.box,
                 (args.seed, k, 11, i, j), None)
                for o, i in jobs for j in [S.outputs.index(o)]]
        out = (list(_pool(WORKERS).map(_w_draw, *zip(*argl))) if WORKERS > 1 else [_w_draw(*a) for a in argl])
        W = {o: np.array([w for (oo, _), w in zip(jobs, out) if oo == o]) for o in S.outputs}
        N = args.n_draws
        kk = min(int(np.ceil((N + 1) * (1 - args.eps))), N)
        Wj = np.max([W[o] for o in S.outputs], axis=0)
        np.savez(P["W"].replace("_W.npz", "_Wsh.npz"), **W)
        rec.update(R_sh=float(np.sort(Wj)[kk - 1]), R_sh_by_output={o: float(np.sort(W[o])[kk - 1]) for o in S.outputs},
                   R_known=meta["R"], n_draws=N, eps=args.eps, radius_s=time.time() - t1)
        _save(os.path.basename(out_path), rec)
    print(f"sigmahat {args.inst} k{k}: R with sigma_hat {rec['R_sh']:.2f} (known sigma {rec['R_known']:.2f})", flush=True)


def sigma_hat_vectors(S, rec, models, th0, X):
    """Per-row sigma_hat from a stage_sigmahat record (the method's sigma under R3)."""
    sig = {}
    for o in S.outputs:
        e = rec["sigma_hat"][o]
        if "phi" in e:
            sig[o] = e["phi"] * np.sqrt(np.maximum(models[o].predict(X, th0[o]), 1.0))
        else:
            sig[o] = np.full(len(X), e["sigma"])
    return sig


def _load(S, k):
    P = _paths(S.name, k)
    if not os.path.exists(P["fit_json"]) or "R" not in json.load(open(P["fit_json"])):
        raise SystemExit(f"run --stage fit --redraw {k} first")
    meta = json.load(open(P["fit_json"]))
    ch = {o: (tuple(meta["models"][o]["hidden"]), meta["models"][o]["alpha"]) for o in S.fitted}
    X, labels, clean, obj = S.data(k)
    ys = dict(labels, **({OBJ: obj} if S.learned_obj else {}))
    models = {o: S.model(X, ys[o], *ch[o]) for o in S.fitted}
    z = np.load(P["fits"])
    th0 = {o: z[f"theta0_{o}"] for o in S.outputs}
    thc = {o: z[f"clean_{o}"] for o in S.outputs}
    obj_fit = (models[OBJ], z[f"theta_{OBJ}"]) if S.learned_obj else None
    return meta, ch, X, ys, clean, models, th0, thc, obj_fit


# --------------------------------------------------------------------------
# Per redraw: every method
# --------------------------------------------------------------------------
def stage_run(args):
    import torch
    from probe_focp import _incumbent_log
    from probe_rc_ridge import CONF_ALPHAS
    from src.methods.cmicl import conformal_quantile
    torch.set_num_threads(args.threads)
    S = Multi(args.inst)
    k = args.redraw
    meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
    P = _paths(args.inst, k)
    path = P["run"]
    rec = json.load(open(path)) if os.path.exists(path) else {"inst": args.inst, "redraw": k, "rows": []}
    rec.update(limits=S.limit, sense=S.sense, sd=S.sd, R=meta["R"], R_gap=meta.get("R_gap"))
    if args.redo_limit_hit:
        # (2026-12-03) the grid's C-MICL solves ran at the 300-s default, before the
        # 1-hour, 6-core budget; rerun the ones that hit it, at --mip-limit. Rows already
        # rerun at this limit carry mip_limit and are kept, so a requeued task does not
        # redo them. The replaced rows are kept under "superseded".
        kinds = set(args.redo_limit_hit.split(","))
        thr = int(os.environ.get("GRB_THREADS", "1") or 1)

        def under_budget(r_):
            # (2026-12-04) the wrapper ran at --time-limit 3600 s but on one core: a
            # wrapper row is redone when it ran on fewer threads than GRB_THREADS
            if r_["kind"].startswith("wrapper"):
                return r_.get("grb_threads", 1) < thr
            return r_.get("mip_limit") != args.mip_limit
        old = [r_ for r_ in rec["rows"] if r_["kind"] in kinds and r_.get("status") == GRB.TIME_LIMIT
               and under_budget(r_)]
        if old:
            rec.setdefault("superseded", []).extend(old)
            rec["rows"] = [r_ for r_ in rec["rows"] if not any(r_ is o_ for o_ in old)]
    sig = {o: S.sigma(o, clean) for o in S.outputs}
    tau = {o: 0.05 * S.sd[o] for o in S.outputs}
    n = len(X)
    if args.sigma_hat:
        # R3: FO-CP with the estimated sigma (stage sigmahat): the ellipsoid, radius (c)
        # and tau all use sigma_hat; rows <kind>_sh; judged exactly as the others.
        sh = json.load(open(P["fit_json"].replace("_fit.json", "_sigmahat.json")))
        sig = sigma_hat_vectors(S, sh, models, th0, X)
        tau = {o: 0.05 * S.sd[o] * sh["ratio_hat"][o] for o in S.outputs}
        meta = dict(meta, R=sh["R_sh"])
    if args.radius_eps is not None:
        # a second target level (2026-12-04): radius (c) at radius_eps, read off the
        # stored joint draws (*_W.npz, max over outputs per draw; no new draws),
        # checked against the stored R at the fit's eps; rows <kind>_e<eps>
        zW = np.load(P["W"])
        Wj = np.sort(np.max([zW[o] for o in S.outputs], axis=0))
        kq = lambda e: min(int(np.ceil((len(Wj) + 1) * (1 - e))), len(Wj))
        assert abs(Wj[kq(meta.get("eps", 0.1)) - 1] - meta["R"]) < 1e-9, "stored draws do not reproduce R"
        meta = dict(meta, R=float(Wj[kq(args.radius_eps) - 1]))

    def save():
        _save(os.path.basename(path), rec)

    def judge(xx):
        out = {"x": xx.tolist(), "true_obj": S.true_obj(xx), "per": {}}
        T = S.inst.truth(xx)
        for o in S.outputs:
            c = float(models[o].predict(xx[None], thc[o])[0])
            t = float(T[o][0])
            out["per"][o] = {"h": float(models[o].predict(xx[None], th0[o])[0]), "clean": c, "truth": t,
                             "truth_ok": bool(S.sense[o] * (t - S.limit[o]) >= 0),
                             "clean_ok": bool(S.sense[o] * (c - S.limit[o]) >= -1e-9)}
        out["truth_ok"] = all(v["truth_ok"] for v in out["per"].values())
        out["clean_ok"] = all(v["clean_ok"] for v in out["per"].values())
        return out
    done = {(r_["kind"], r_["param"]) for r_ in rec["rows"]}

    def add(kind, param, res, **extra):
        row = {"kind": kind, "param": param, "status": res["status"], "time_s": res["time_s"],
               "prescribed": res["x"] is not None, "obj": res.get("obj"), "mip_gap": res.get("mip_gap")}
        if res["x"] is not None:
            row.update(judge(res["x"]))
        row.update(extra)
        rec["rows"].append(row)
        done.add((kind, param))
        save()

    def net_master(shift=0.0, cuts=None, start=None, limit=TIME_LIMIT, shifts=None):
        m, x, u = S.master(obj_fit, limit=limit)
        for o in S.outputs:
            S.con(m, o, models[o].gurobi_out(m, u, th0[o]), shift * S.sd[o] if shifts is None else shifts[o])
            for th in (cuts or {}).get(o, []):
                S.con(m, o, models[o].gurobi_out(m, u, th), tau[o])
        if start is not None:              # a partial MIP start on x; Gurobi completes the rest
            for v, val in zip(x, start):
                v.Start = float(val)
        return S.solve(m, x)

    def model_obj(xx):
        if S.learned_obj:
            mo, tho = obj_fit
            return float(mo.predict(xx[None], tho)[0])
        return float(np.dot(S.inst.known_obj(), xx))

    def best_start(cands, cuts_on):
        """MIP start (2026-12-01): among decisions already in hand, the best by the
        model objective that satisfies every nominal constraint and every cut in the
        master (checked by evaluating the networks); None if none does."""
        best, bv = None, -np.inf
        for xx in cands:
            ok = all(S.sense[o] * (float(models[o].predict(xx[None], th0[o])[0]) - S.limit[o]) >= 0
                     for o in S.outputs)
            ok = ok and all(S.sense[o] * (float(models[o].predict(xx[None], th)[0]) - S.limit[o]) >= tau[o]
                            for o in S.outputs for th in cuts_on[o])
            if ok and model_obj(xx) > bv:
                best, bv = xx, model_obj(xx)
        return best

    if args.sigma_hat and not args.skip_baselines:
        raise SystemExit("--sigma-hat runs FO-CP only: pass --skip-baselines (and --gap-scales with no values)")
    if ("nominal", 0.0) not in done:
        add("nominal", 0.0, net_master(limit=args.mip_limit))
    for mg in MARGINS:
        if ("margin", mg) not in done:
            add("margin", mg, net_master(shift=mg, limit=args.mip_limit))

    def focp(sc, kind="focp", keep=0, mip_start=False, budget=0.0, inter=TIME_LIMIT):
        """FO-CP at s x R (kind focp) or s x R_gap (focp_gap). keep = K > 0: the cut
        pool (2026-12-01, pricing's masters timed out as cut networks piled up).
        Each master holds, per output, only the K cuts with the least slack at the
        previous x plus the cuts just added; the rest wait in a pool. Before any
        separation, every pooled cut is evaluated at the new x (one network
        evaluation each); violated ones are reactivated and the master re-solved.
        So the returned x satisfies EVERY cut, as without the pool.
        budget > 0 (2026-12-02; every method gets the same wall-clock budget per
        decision): the loop (masters and separation) stops at `budget` seconds, with
        no round cap. Masters before convergence only supply a point to separate at,
        so they stop at `inter` seconds with their incumbent. When separation finds
        no violation at a master that was not proved optimal, that master is solved
        again with the rest of the budget (MIP start: the incumbent); separation at
        its answer either certifies it (converged) or adds cuts and the loop goes on.
        Feasibility comes from separation at the final x, optimality from the final
        master's status, as before."""
        base = "focp_gap" if kind.startswith("focp_gap") else "focp"
        R = (meta["R_gap"] if base == "focp_gap" else meta["R"]) * sc
        tag = f"{kind}_s{sc:g}"
        ck = P["cuts"].format(tag=tag)
        loop = rec.setdefault("loops", {}).setdefault(tag, [])
        cuts, zs = {o: [] for o in S.outputs}, {o: [] for o in S.outputs}
        if os.path.exists(ck) and loop:
            zc = np.load(ck)
            for o in S.outputs:
                cuts[o], zs[o] = list(zc[f"cuts_{o}"]), list(zc[f"zs_{o}"])
        rng = np.random.default_rng([args.seed, k, 13, len(loop), int(round(100 * sc))])
        active = {o: set(range(len(cuts[o]))) for o in S.outputs}
        statuses = [i["status"] for i in loop]

        def slack(o, j, x):          # sense (h_cut - b) - tau: >= 0 satisfied
            return S.sense[o] * (float(models[o].predict(x[None], cuts[o][j])[0]) - S.limit[o]) - tau[o]
        t_loop, conv, res = time.time(), False, None
        n_masters = 0
        cands = [np.array(r_["x"]) for r_ in rec["rows"] if r_["kind"] == "margin" and r_["prescribed"]]
        n_started = 0
        used0 = loop[-1].get("wall", 0.0) if loop else 0.0     # budget used before a preemption
        final = False

        def used():
            return used0 + time.time() - t_loop
        while (len(loop) < args.max_iter and n_masters < 3 * args.max_iter) if not budget else used() < budget:
            cuts_on = {o: [cuts[o][j] for j in sorted(active[o])] for o in S.outputs}
            st = best_start(cands, cuts_on) if mip_start else None
            n_started += st is not None
            lim = TIME_LIMIT if not budget else max(1.0, budget - used()) if final else min(inter, budget - used())
            res = net_master(cuts=cuts_on, start=st, limit=lim)
            n_masters += 1
            statuses.append(res["status"])
            if res["x"] is None:
                if budget and not final and res["status"] == 9 and used() < budget - 1:
                    final = True                                  # no incumbent in `inter`: give it the rest
                    continue
                break
            x = res["x"]
            cands.append(x)
            if keep:
                back = {o: [j for j in range(len(cuts[o])) if j not in active[o]
                            and slack(o, j, x) < -1e-3 * S.sd[o]] for o in S.outputs}
                if any(back.values()):
                    for o in S.outputs:
                        active[o].update(back[o])
                    print(f"{args.inst} k{k} {tag}: {sum(map(len, back.values()))} pooled cuts violated, reactivated "
                          f"(master {res['time_s']:.1f}s)", flush=True)
                    continue
            it = {"obj": res["obj"], "master_s": res["time_s"], "status": res["status"], "worst": {}, "sep_s": {},
                  "n_cuts": {o: len(cuts[o]) for o in S.outputs}, "n_active": {o: len(active[o]) for o in S.outputs},
                  "n_masters": n_masters, "final": final}
            added = 0
            for o in S.outputs:
                sgn = -S.sense[o]                     # the adversary lowers a floor, raises a cap
                starts = [("zero", np.zeros(n))]
                one = args.sep == "one"             # review 2026-12-16: the linearized step alone
                if cuts[o] and not one:
                    hs = [sgn * float(models[o].predict(x[None], th)[0]) for th in cuts[o]]
                    starts.append(("warm", zs[o][int(np.argmax(hs))]))
                for j in range(0 if one else 4):
                    g = rng.standard_normal(n)
                    starts.append((f"random{j}", R * g / np.linalg.norm(g)))
                t1 = time.time()
                best = ascend(models[o], x, ys[o], sig[o], R, th0[o], starts, None, sign=sgn,
                              max_steps=1 if one else 20, box=S.box)
                worst = float(models[o].predict(x[None], best["theta"])[0])
                it["worst"][o], it["sep_s"][o] = worst, time.time() - t1
                if S.sense[o] * (worst - S.limit[o]) < 0:
                    cuts[o].append(best["theta"])
                    zs[o].append(best["z"])
                    added += 1
            if keep:                  # prune: the K least-slack old cuts per output, plus the new ones
                for o in S.outputs:
                    old = sorted(active[o], key=lambda j: slack(o, j, x))
                    new = {j for j in range(len(cuts[o])) if j not in active[o] and j >= it["n_cuts"][o]}
                    active[o] = set(old[:keep]) | new
            else:
                for o in S.outputs:
                    active[o] = set(range(len(cuts[o])))
            it["wall"] = used()
            loop.append(it)
            print(f"{args.inst} k{k} {tag} iter {len(loop)}: obj {res['obj']:.3f} cuts +{added} "
                  + " ".join(f"{o} {S.sense[o] * (it['worst'][o] - S.limit[o]) / S.sd[o]:+.2f}sd" for o in S.outputs)
                  + f" (master {res['time_s']:.1f}s, sep {sum(it['sep_s'].values()):.0f}s)", flush=True)
            if added == 0:
                loop[-1]["cert_x"] = x.tolist()   # separation certifies this decision
                save()
                if budget and res["status"] != 2 and not final and used() < budget - 1:
                    final = True                  # certified incumbent: now solve this master properly
                    continue
                conv = True
                break
            final = False
            np.savez(ck, **{f"cuts_{o}": np.array(cuts[o]).reshape(len(cuts[o]), models[o].p) for o in S.outputs},
                     **{f"zs_{o}": np.array(zs[o]).reshape(len(zs[o]), n) for o in S.outputs})
            save()
        if res is not None and res["x"] is not None:
            x, att = res["x"], {}
            for o in S.outputs:
                sgn = -S.sense[o]
                starts = [("zero", np.zeros(n))] + [(f"random{j}", R * g / np.linalg.norm(g))
                                                    for j, g in enumerate(rng.standard_normal((args.attack_starts, n)))]
                a = ascend(models[o], x, ys[o], sig[o], R, th0[o], starts, None, sign=sgn,
                           max_steps=args.attack_steps, halvings=8, box=S.box)
                aw = float(models[o].predict(x[None], a["theta"])[0])
                att[o] = {"worst": aw, "gap_sd": S.sense[o] * (aw - S.limit[o]) / S.sd[o]}
            add(kind, sc, dict(res, time_s=used()), R=R, iters=len(loop), converged=conv,
                budget=budget, inter=inter if budget else None, grb_threads=int(os.environ.get("GRB_THREADS", "1")),
                attack=att, n_cuts={o: len(cuts[o]) for o in S.outputs},
                master_statuses=statuses, keep=keep, n_masters=n_masters, mip_start=mip_start, n_started=n_started,
                all_cuts_ok=bool(all(slack(o, j, x) >= -1e-3 * S.sd[o] for o in S.outputs for j in range(len(cuts[o])))))
        else:
            add(kind, sc, {"status": res["status"] if res else -1, "time_s": used(), "x": None},
                R=R, iters=len(loop), converged=False,
                abstained=bool(res is not None and res["status"] in (3, 4)))
        if budget:
            # Certified fallback (2026-12-02): under the budget, the decision to report
            # is the best (model objective) one separation certified at any round:
            # the converged one if the loop converged, else an earlier incumbent that
            # passed separation before a proper master solve moved on. Row <kind>c.
            cert = [i for i in loop if "cert_x" in i]
            if cert:
                b = max(cert, key=lambda i: i["obj"])
                add(kind + "c", sc, {"status": b["status"], "time_s": used(), "x": np.array(b["cert_x"]),
                                     "obj": b["obj"]}, R=R, iters=len(loop), converged=True, from_round=loop.index(b) + 1,
                    loop_converged=conv, budget=budget, inter=inter)
            else:
                add(kind + "c", sc, {"status": -1, "time_s": used(), "x": None}, R=R, converged=False,
                    loop_converged=conv, budget=budget, inter=inter)

    def cmargin(sc, kind):
        """Certified margins (2026-12-02; option A of the speed-up list). FO-CP's
        separation and certificate, but the master holds no cut networks: it is the
        nominal problem with one margin m_o per output. When separation at the
        master's x finds output o violated, its margin rises to the adverse change
        found there plus tau, m_o <- max(m_o, d_o + tau), d_o = sense-adverse
        (h_cut(x) - h0(x)); margins only grow, so the loop ends. The decision is
        certified exactly as a converged FO-CP decision is (separation at x finds
        no violation at radius R). Under --budget the loop stops at the budget."""
        R = (meta["R_gap"] if kind.endswith("_gap") else meta["R"]) * sc
        tag = f"{kind}_s{sc:g}"
        loop = rec.setdefault("loops", {}).setdefault(tag, [])
        mg = dict(loop[-1]["margins"]) if loop else {o: 0.0 for o in S.outputs}
        rng = np.random.default_rng([args.seed, k, 17, len(loop), int(round(100 * sc))])
        used0 = loop[-1].get("wall", 0.0) if loop else 0.0
        t_loop, conv, res = time.time(), False, None
        budget = args.budget or 3600.0

        def used():
            return used0 + time.time() - t_loop
        while used() < budget and len(loop) < 200:
            res = net_master(shifts=mg, limit=max(1.0, budget - used()))
            if res["x"] is None:
                break
            x = res["x"]
            it = {"obj": res["obj"], "master_s": res["time_s"], "status": res["status"], "worst": {}, "sep_s": {},
                  "margins": dict(mg)}
            new = dict(mg)
            for o in S.outputs:
                sgn = -S.sense[o]
                starts = [("zero", np.zeros(n))] + [(f"random{j}", R * g / np.linalg.norm(g))
                                                    for j, g in enumerate(rng.standard_normal((5, n)))]
                t1 = time.time()
                best = ascend(models[o], x, ys[o], sig[o], R, th0[o], starts, None, sign=sgn, max_steps=20, box=S.box)
                worst = float(models[o].predict(x[None], best["theta"])[0])
                it["worst"][o], it["sep_s"][o] = worst, time.time() - t1
                if S.sense[o] * (worst - S.limit[o]) < 0:
                    d = -S.sense[o] * (worst - float(models[o].predict(x[None], th0[o])[0]))
                    new[o] = max(mg[o], d + tau[o])
            it["wall"] = used()
            loop.append(it)
            print(f"{args.inst} k{k} {tag} iter {len(loop)}: obj {res['obj']:.3f} margins "
                  + " ".join(f"{o} {mg[o] / S.sd[o]:.2f}sd" for o in S.outputs)
                  + f" (master {res['time_s']:.1f}s, sep {sum(it['sep_s'].values()):.0f}s)", flush=True)
            if new == mg:
                conv = True
                break
            mg = new
            save()
        if res is not None and res["x"] is not None:
            add(kind, sc, dict(res, time_s=used()), R=R, iters=len(loop), converged=conv,
                margins_sd={o: mg[o] / S.sd[o] for o in S.outputs}, budget=budget,
                master_statuses=[i["status"] for i in loop] or [res["status"]])
        else:
            add(kind, sc, {"status": res["status"] if res else -1, "time_s": used(), "x": None}, R=R,
                iters=len(loop), converged=False, margins_sd={o: mg[o] / S.sd[o] for o in S.outputs},
                abstained=bool(res is not None and res["status"] in (3, 4)))

    def separate(x, R, cuts, zs, rng):
        """FO-CP's separation at x for every output: (worst per output, the violating
        (theta, z) per output, seconds)."""
        worst, viol, t1 = {}, {}, time.time()
        for o in S.outputs:
            sgn = -S.sense[o]
            starts = [("zero", np.zeros(n))]
            if cuts[o]:
                hs = [sgn * float(models[o].predict(x[None], th)[0]) for th in cuts[o]]
                starts.append(("warm", zs[o][int(np.argmax(hs))]))
            for j in range(4):
                g = rng.standard_normal(n)
                starts.append((f"random{j}", R * g / np.linalg.norm(g)))
            best = ascend(models[o], x, ys[o], sig[o], R, th0[o], starts, None, sign=sgn, max_steps=20, box=S.box)
            worst[o] = float(models[o].predict(x[None], best["theta"])[0])
            if S.sense[o] * (worst[o] - S.limit[o]) < 0:
                viol[o] = (best["theta"], best["z"])
        return worst, viol, time.time() - t1

    def focp_io(sc, kind, core_kind):
        """In-out FO-CP with a certified core (2026-12-02; option B). The core is a
        decision separation has certified (initially the certified-margin row
        core_kind at the same radius). Each round: the master (cut networks, MIP
        start, --inter-limit seconds) gives x_m; separation runs at
        x_s = lam x_m + (1 - lam) core. A violation adds its cuts and halves lam's
        step back (lam <- max(0.25, lam - 0.25)); no violation makes x_s the new core
        if its model objective is better, and moves lam toward 1. At lam = 1 a
        certified x_m whose master was not proved optimal is re-solved with the
        rest of the budget, as in the budget loop. The row reports the core: always
        certified (anytime). converged = the master's own optimum was certified."""
        R = (meta["R_gap"] if kind.endswith("_gap") else meta["R"]) * sc
        tag = f"{kind}_s{sc:g}"
        cr = next((r_ for r_ in rec["rows"] if r_["kind"] == core_kind and r_["param"] == sc), None)
        core = np.array(cr["x"]) if cr and cr.get("prescribed") and cr.get("converged") else None
        core_obj = model_obj(core) if core is not None else -np.inf
        loop = rec.setdefault("loops", {}).setdefault(tag, [])
        cuts, zs = {o: [] for o in S.outputs}, {o: [] for o in S.outputs}
        rng = np.random.default_rng([args.seed, k, 19, int(round(100 * sc))])
        budget = args.budget or 3600.0
        t_loop, conv, lam, final, res = time.time(), False, (0.5 if core is not None else 1.0), False, None
        cands = [core] if core is not None else []
        n_core = 0

        def used():
            return time.time() - t_loop
        while used() < budget:
            st = best_start(cands, cuts)
            lim = max(1.0, budget - used()) if final else min(args.inter_limit, budget - used())
            res = net_master(cuts=cuts, start=st, limit=max(1.0, lim))
            if res["x"] is None:
                if not final and res["status"] == 9 and used() < budget - 1:
                    final = True
                    continue
                break
            xm = res["x"]
            cands.append(xm)
            xs = xm if (core is None or lam >= 1.0) else lam * xm + (1 - lam) * core
            worst, viol, ts = separate(xs, R, cuts, zs, rng)
            it = {"obj": res["obj"], "master_s": res["time_s"], "status": res["status"], "lam": lam, "sep_s": ts,
                  "n_viol": len(viol), "final": final, "core_obj": core_obj}
            loop.append(it)
            print(f"{args.inst} k{k} {tag} iter {len(loop)}: master obj {res['obj']:.3f} lam {lam:.2f} "
                  f"violated {sorted(viol)} core obj {core_obj:.3f} (master {res['time_s']:.1f}s, sep {ts:.0f}s)",
                  flush=True)
            if viol:
                for o, (th, z) in viol.items():
                    cuts[o].append(th)
                    zs[o].append(z)
                lam = max(0.25, lam - 0.25) if core is not None else 1.0
                final = False
                continue
            if model_obj(xs) > core_obj:
                core, core_obj = xs.copy(), model_obj(xs)
                n_core += 1
                cands.append(core)
            if lam >= 1.0:
                if res["status"] == 2 or final:
                    conv = res["status"] == 2
                    break
                final = True
            lam = min(1.0, lam + 0.25)
        it_n = len(loop)
        if core is not None:
            add(kind, sc, {"status": res["status"] if res else -1, "time_s": used(), "x": core, "obj": core_obj},
                R=R, iters=it_n, converged=True, master_optimum_certified=conv, n_core_updates=n_core,
                budget=budget, inter=args.inter_limit, n_cuts={o: len(cuts[o]) for o in S.outputs},
                master_statuses=[i["status"] for i in loop])
        else:
            add(kind, sc, {"status": res["status"] if res else -1, "time_s": used(), "x": None}, R=R,
                iters=it_n, converged=False)

    for sc in args.cmargin_scales:
        if ("cmargin", sc) not in done:
            cmargin(sc, "cmargin")
    for sc in args.cmargin_gap_scales:
        if meta.get("R_gap") is not None and ("cmargin_gap", sc) not in done:
            cmargin(sc, "cmargin_gap")
    for sc in args.io_scales:
        if ("focp_io", sc) not in done:
            focp_io(sc, "focp_io", "cmargin")
    for sc in args.io_gap_scales:
        if meta.get("R_gap") is not None and ("focp_io_gap", sc) not in done:
            focp_io(sc, "focp_io_gap", "cmargin_gap")
    # Plain radius under the budget (2026-12-02: plain radius (c) is FO-CP's prescribed
    # radius): rows focp<s><b..> and focp<s><b..>c; without --budget/--mip-start, the old rows focp.
    pk = ("focp" + ("s" if args.mip_start else "") + (f"b{args.inter_limit:g}" if args.budget else "")
          + ("_sh" if args.sigma_hat else "") + (f"_e{args.radius_eps:g}" if args.radius_eps is not None else "")
          + ("_one" if args.sep == "one" else ""))
    for sc in args.scales:
        if (pk, sc) not in done:
            if pk == "focp":
                focp(sc)
            else:
                focp(sc, pk, mip_start=args.mip_start, budget=args.budget, inter=args.inter_limit)
    gk = ("focp_gap" + (f"_cm{args.cut_keep}" if args.cut_keep else "") + ("s" if args.mip_start else "")
          + (f"b{args.inter_limit:g}" if args.budget else ""))
    for sc in args.gap_scales:
        if meta.get("R_gap") is not None and (gk, sc) not in done:
            focp(sc, gk, keep=args.cut_keep, mip_start=args.mip_start, budget=args.budget, inter=args.inter_limit)

    if not args.skip_baselines:
        # split conformal and C-MICL per output, on the redraw's h80 and u
        zb = np.load(P["base"])
        cal, tr = zb["cal"], zb["tr"]
        hm, um, th_h, th_u, scores = {}, {}, {}, {}, {}
        for o in S.outputs:
            y, s_ = ys[o], S.sense[o]
            hm[o] = S.model(X[tr], y[tr], *ch[o])
            th_h[o], th_u[o] = zb[f"h_{o}"], zb[f"u_{o}"]
            resid = np.abs(y[tr] - hm[o].predict(X[tr], th_h[o]))
            um[o] = MLPModel(X[tr], S.lb, S.ub_s, resid, alpha=0.01)       # width net: (32, 32), mu 0, sd 1
            um[o].mu, um[o].sd = 0.0, 1.0
            h_cal, u_cal = hm[o].predict(X[cal], th_h[o]), um[o].predict(X[cal], th_u[o])
            adv = s_ * (h_cal - y[cal])                                      # adverse residual: model too optimistic
            with np.errstate(divide="ignore", invalid="ignore"):
                r2, r1 = np.abs(y[cal] - h_cal) / u_cal, adv / u_cal
            scores[o] = {"conformal2": np.abs(y[cal] - h_cal), "conformal1": adv,
                         "cmicl2": np.where(np.isnan(r2) | (u_cal <= 0), np.inf, r2),
                         "cmicl1": np.where(np.isnan(r1) | (u_cal <= 0), np.inf, r1)}
        for a in CONF_ALPHAS:
            for kind in ("conformal2", "conformal1", "cmicl2", "cmicl1"):
                if (kind, a) in done:
                    continue
                q = {o: float(conformal_quantile(scores[o][kind], a)) for o in S.outputs}
                if not all(np.isfinite(v) for v in q.values()):
                    add(kind, a, {"status": -1, "time_s": 0.0, "x": None}, q=q)
                    continue
                m, x, u = S.master(obj_fit, limit=args.mip_limit)
                for o in S.outputs:
                    he = hm[o].gurobi_out(m, u, th_h[o])
                    if kind.startswith("conformal"):
                        m.addConstr(S.sense[o] * he - q[o] >= S.sense[o] * S.limit[o])
                    else:
                        ue = um[o].gurobi_out(m, u, th_u[o])
                        m.addConstr(S.sense[o] * he - q[o] * ue >= S.sense[o] * S.limit[o])
                        m.addConstr(ue >= 0.0)
                add(kind, a, S.solve(m, x), q=q, mip_limit=args.mip_limit)

        # the wrapper: P bootstrap networks per output, at least ceil((1 - a) P) satisfied
        zw = np.load(P["wrap"])
        bms = {o: [(S.model(X[zw[f"ix_{o}_{p}"]], ys[o][zw[f"ix_{o}_{p}"]], *ch[o]), zw[f"{o}_{p}"])
                   for p in range(WRAP_P_MAX)] for o in S.outputs}
        for Pn, alphas in ((WRAP_P, WRAP_ALPHAS), (WRAP_P_MAX, [0.0])):
            for a in alphas:
                key = ("wrapper" if Pn == WRAP_P else f"wrapper_P{Pn}", a)
                if key in done:
                    continue
                need = int(np.ceil((1 - a) * Pn - 1e-9))
                m, x, u = S.master(obj_fit, limit=args.time_limit)
                for o in S.outputs:
                    s_, b_ = S.sense[o], S.limit[o]
                    if need == Pn:
                        for bm, th in bms[o][:Pn]:
                            m.addConstr(s_ * bm.gurobi_out(m, u, th) >= s_ * b_)
                    else:
                        zv = m.addVars(Pn, vtype=GRB.BINARY)
                        for p, (bm, th) in enumerate(bms[o][:Pn]):
                            m.addConstr((zv[p] == 1) >> (s_ * bm.gurobi_out(m, u, th) >= s_ * b_))
                        m.addConstr(zv.sum() >= need)
                cb, log = _incumbent_log(m)
                res = S.solve(m, x, cb)
                add(key[0], a, res, need=need, P=Pn, time_limit=args.time_limit, incumbents=log,
                    bound=float(m.ObjBound) if m.SolCount > 0 else None,
                    grb_threads=int(os.environ.get("GRB_THREADS", "1") or 1))
    if args.cmicl_scaled:
        # C-MICL with standardized residuals (2026-12-03). As published, the width net u
        # is fitted on the raw absolute residuals (sklearn, no target scaling). On the
        # grid the residuals are about 0.005 pu and u comes out <= 0 at calibration points
        # in most redraws, so the score quantile is infinite and C-MICL cannot prescribe
        # (pricing2: 20% of solves). Here u is fitted on resid / sd(resid) and scaled
        # back; everything else is C-MICL as above. Rows cmicl2s / cmicl1s.
        from probe_focp import width_net
        from probe_rc_ridge import CONF_ALPHAS
        from src.methods.cmicl import conformal_quantile
        zb = np.load(P["base"])
        cal, tr = zb["cal"], zb["tr"]
        upath = P["base"].replace("_fitsbase.npz", "_fitsbase_us.npz")
        zu = dict(np.load(upath)) if os.path.exists(upath) else {}
        hm, um, th_h, th_u, sc_u, scores = {}, {}, {}, {}, {}, {}
        for o in S.outputs:
            y, s_ = ys[o], S.sense[o]
            hm[o] = S.model(X[tr], y[tr], *ch[o])
            th_h[o] = zb[f"h_{o}"]
            resid = np.abs(y[tr] - hm[o].predict(X[tr], th_h[o]))
            if f"u_{o}" not in zu:
                zu[f"sc_{o}"] = np.array(float(resid.std()))
                zu[f"u_{o}"] = width_net(X[tr], resid / zu[f"sc_{o}"], S.lb, S.ub_s, seed=k)[1]
                np.savez(upath, **zu)
            sc_u[o], th_u[o] = float(zu[f"sc_{o}"]), zu[f"u_{o}"]
            um[o] = MLPModel(X[tr], S.lb, S.ub_s, resid, alpha=0.01)
            um[o].mu, um[o].sd = 0.0, 1.0
            h_cal, u_cal = hm[o].predict(X[cal], th_h[o]), sc_u[o] * um[o].predict(X[cal], th_u[o])
            adv = s_ * (h_cal - y[cal])
            with np.errstate(divide="ignore", invalid="ignore"):
                r2, r1 = np.abs(y[cal] - h_cal) / u_cal, adv / u_cal
            scores[o] = {"cmicl2s": np.where(np.isnan(r2) | (u_cal <= 0), np.inf, r2),
                         "cmicl1s": np.where(np.isnan(r1) | (u_cal <= 0), np.inf, r1)}
        for a in CONF_ALPHAS:
            for kind in ("cmicl2s", "cmicl1s"):
                if (kind, a) in done:
                    continue
                q = {o: float(conformal_quantile(scores[o][kind], a)) for o in S.outputs}
                if not all(np.isfinite(v) for v in q.values()):
                    add(kind, a, {"status": -1, "time_s": 0.0, "x": None}, q=q)
                    continue
                m, x, u = S.master(obj_fit, limit=args.mip_limit)
                for o in S.outputs:
                    he = hm[o].gurobi_out(m, u, th_h[o])
                    ue = um[o].gurobi_out(m, u, th_u[o])
                    m.addConstr(S.sense[o] * he - q[o] * sc_u[o] * ue >= S.sense[o] * S.limit[o])
                    m.addConstr(ue >= 0.0)
                add(kind, a, S.solve(m, x), q=q, u_scale=sc_u, mip_limit=args.mip_limit)
    rec["done"] = True
    save()
    rows = {(r_["kind"], r_["param"]): r_ for r_ in rec["rows"]}
    print(f"{args.inst} k{k} done: " + "; ".join(
        f"{kd} {pm:g}: {'none' if not r_['prescribed'] else ('ok' if r_['truth_ok'] else 'VIOL')}"
        for (kd, pm), r_ in rows.items() if kd in ("nominal", "focp", "margin")), flush=True)


# --------------------------------------------------------------------------
# The first-order step (read-only check, 2026-12-01)
# --------------------------------------------------------------------------
def stage_firstorder(args):
    """Radius (c)'s argument (plain or gap-aware) reads FO-CP's certificate at its
    decision x* to first order: slack g(x*) = sense (h0(x*) - b) >= R ||sigma s(x*)||.
    FO-CP itself only embeds cuts. Per redraw and output, at x* of each FO-CP row:
    g / (R ||sigma s||) (>= 1: the step holds), and the a posteriori attack's
    retrained worst change over the linear one, adv / (R ||sigma s||). Writes
    multi_<tag>_firstorder.json."""
    import torch
    torch.set_num_threads(args.threads)
    S = Multi(args.inst)
    out = []
    for k in range(args.first, args.first + args.n):
        path = _paths(args.inst, k)["run"]
        if not os.path.exists(path):
            continue
        rec = json.load(open(path))
        meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
        sig = {o: S.sigma(o, clean) for o in S.outputs}
        sens = {o: Sensitivity(models[o], th0[o], ys[o]) for o in S.outputs}
        for row in rec["rows"]:
            if not (row["kind"].startswith("focp") and row["prescribed"] and row.get("attack")):
                continue
            x = np.array(row["x"])
            for o in S.outputs:
                sn = float(np.linalg.norm(sig[o] * sens[o].dh_dy(x[None], None)[:, 0]))
                h0 = float(models[o].predict(x[None], th0[o])[0])
                g = S.sense[o] * (h0 - S.limit[o])
                adv = -S.sense[o] * (row["attack"][o]["worst"] - h0)
                out.append({"k": k, "kind": row["kind"], "param": row["param"], "output": o, "R": row["R"],
                            "snorm": sn, "g": g, "adv": adv, "g_ratio": g / (row["R"] * sn),
                            "adv_ratio": adv / (row["R"] * sn), "truth_ok": row["per"][o]["truth_ok"]})
        print(f"firstorder {args.inst} k{k}: {len(out)} rows so far", flush=True)
    _save(f"multi_{_tag(args.inst)}_firstorder{args.fo_suffix}.json", out)


def stage_lincheck(args):
    """Can FO-CP's master hold linearized cuts? (2026-12-02.) A cut network
    h(x; theta_k), retrained from theta0, is replaced to first order in the weights by
    h(x; theta0) + grad_theta h(x; theta0) . (theta_k - theta0): a tangent network on
    theta0's activation pattern, which needs no binaries beyond theta0's. Per redraw,
    output and saved cut of the FO-CP row --check-tag, on the domain sample:
      err = h_k - h_lin (sd units), the share of the change d = h_k - h0 it misses;
      near-boundary agreement: among nominally feasible points (sense (h0 - b) >= 0),
        the points the cut excludes (sense (h_k - b) < tau) that the linear cut also
        excludes ("caught"), and the points the linear cut excludes that the cut keeps;
      activation flips: hidden units whose sign differs from theta0's;
      cut similarity: PCA of the changes d over the cuts of one output.
    And at x* of that row: err and the linear cut's slack. Writes
    multi_<tag>_lincheck_<check-tag>.json."""
    import torch
    torch.set_num_threads(args.threads)
    S = Multi(args.inst)
    Xs = S.domain_sample(args.n_sample, args.seed)
    out = []
    for k in range(args.first, args.first + args.n):
        P = _paths(args.inst, k)
        ck = P["cuts"].format(tag=args.check_tag)
        if not (os.path.exists(P["run"]) and os.path.exists(ck)):
            continue
        rec = json.load(open(P["run"]))
        row = next((r_ for r_ in rec["rows"] if f"{r_['kind']}_s{r_['param']:g}" == args.check_tag), None)
        meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
        zc = np.load(ck)
        sig = {o: S.sigma(o, clean) for o in S.outputs}
        for o in S.outputs:
            mo, t0 = models[o], torch.tensor(th0[o])
            cuts = zc[f"cuts_{o}"]
            if len(cuts) == 0:
                continue
            # the implicit (first order in the labels) direction of each cut: the
            # weights' response to its relabeling, d theta = -(H + lam I)^-1 L_theta_y dy
            sv = Sensitivity(mo, th0[o], ys[o])
            lam = sv.auto_lam_rel() * sv.trace_p
            imp = []
            for zz in zc[f"zs_{o}"]:
                dy = _clip(ys[o] + sig[o] * zz, S.box) - ys[o]
                imp.append(-sv.Q @ ((sv.Q.T @ (sv.Lty @ dy)) / (sv.w + lam)))
            pts = [("sample", Xs)] + ([("xstar", np.array(row["x"])[None])] if row and row.get("x") else [])
            for nm, XX in pts:
                Z = mo.features_t(XX)
                f = lambda th: mo.pred_t(Z, th)
                h0 = f(t0).detach().numpy()
                acts0 = _acts(mo, Z, t0)
                D, L = [], []
                for j, th in enumerate(cuts):
                  tk = torch.tensor(th)
                  hk = f(tk).detach().numpy()
                  for var, dth in (("theta", tk - t0), ("implicit", torch.tensor(imp[j]))):
                    _, lin = torch.func.jvp(f, (t0,), (dth,))
                    lin = lin.detach().numpy()
                    d, err = hk - h0, hk - h0 - lin
                    sd, sg, b, tau = S.sd[o], S.sense[o], S.limit[o], 0.05 * S.sd[o]
                    r = {"k": k, "output": o, "cut": j, "at": nm, "var": var,
                         "theta_rel": float(np.linalg.norm(th - th0[o]) / np.linalg.norm(th0[o])),
                         "flip": float(np.mean([np.mean((a0 > 0) != (a1 > 0)) for a0, a1 in zip(acts0, _acts(mo, Z, tk))]))}
                    if nm == "sample":
                        feas = sg * (h0 - b) >= 0
                        cut_out = feas & (sg * (hk - b) < tau)
                        lin_out = feas & (sg * (h0 + lin - b) < tau)
                        r.update(err_med=float(np.median(np.abs(err)) / sd), err_p95=float(np.quantile(np.abs(err), 0.95)) / sd,
                                 d_med=float(np.median(np.abs(d)) / sd), miss=float(np.sum(err ** 2) / max(np.sum(d ** 2), 1e-30)),
                                 adv_under=float(np.quantile(-sg * err, 0.95)) / sd,
                                 n_cut_out=int(cut_out.sum()),
                                 caught=float((cut_out & lin_out).sum() / max(cut_out.sum(), 1)),
                                 extra=float((lin_out & ~cut_out).sum() / max(lin_out.sum(), 1)))
                        if var == "theta":
                            D.append(d)
                    else:
                        r.update(err=float(err[0]) / sd, d=float(d[0]) / sd,
                                 slack_cut=float(sg * (hk[0] - b) - tau) / sd, slack_lin=float(sg * (h0[0] + lin[0] - b) - tau) / sd)
                    out.append(r)
                if nm == "sample" and len(D) > 1:
                    sv = np.linalg.svd(np.array(D) - 0, compute_uv=False) ** 2
                    C = np.corrcoef(np.array(D))
                    out.append({"k": k, "output": o, "at": "pca", "n_cuts": len(D),
                                "rank99": int(np.searchsorted(np.cumsum(sv) / sv.sum(), 0.99) + 1),
                                "rank90": int(np.searchsorted(np.cumsum(sv) / sv.sum(), 0.90) + 1),
                                "corr_med": float(np.median(C[np.triu_indices(len(D), 1)]))})
        print(f"lincheck {args.inst} k{k}: {len(out)} rows so far", flush=True)
    _save(f"multi_{_tag(args.inst)}_lincheck_{args.check_tag}.json", out)
    import pandas as pd
    df = pd.DataFrame(out)
    for var in ("theta", "implicit"):
        _lin_report(args, df[(df["var"] == var) | (df["at"] == "pca")], var)


def _lin_report(args, df, var):
    sm = df[df["at"] == "sample"]
    print(f"[{var}] {args.inst} {args.check_tag}: {len(sm)} cuts on {sm.k.nunique()} redraws; ||theta_k - theta0|| / ||theta0|| median "
          f"{sm.theta_rel.median():.3f}; activation flips median {sm.flip.median():.3f}")
    print(f"  |err| median {sm.err_med.median():.3f} sd (p95 over points, median over cuts {sm.err_p95.median():.3f} sd) vs "
          f"|change| median {sm.d_med.median():.3f} sd; share of the change missed median {sm.miss.median():.3f}; "
          f"adverse under-prediction p95 {sm.adv_under.median():.3f} sd")
    w = sm[sm.n_cut_out > 0]
    print(f"  near the boundary ({len(w)} cuts that exclude feasible points): caught median {w.caught.median():.3f} "
          f"(p10 {w.caught.quantile(0.1):.3f}); extra exclusions median {w.extra.median():.3f}")
    xs = df[df["at"] == "xstar"]
    if len(xs):
        print(f"  at x*: |err| median {xs.err.abs().median():.3f} sd, p95 {xs.err.abs().quantile(0.95):.3f}; cut slack >= 0 "
              f"{(xs.slack_cut >= -1e-3).mean():.2f}, linear slack >= 0 {(xs.slack_lin >= -1e-3).mean():.2f}")
    pc = df[df["at"] == "pca"]
    if len(pc):
        print(f"  cut similarity per output: cuts median {pc.n_cuts.median():.0f}, components for 90% / 99% of the change "
              f"median {pc.rank90.median():.0f} / {pc.rank99.median():.0f}; pairwise corr median {pc.corr_med.median():.2f}")


def _acts(mo, Z, th):
    """Hidden pre-activations of mo at Z under th (one array per hidden layer)."""
    import torch
    parts = mo.unpack(th)
    a, outs = Z, []
    with torch.no_grad():
        for j in range(0, len(parts) - 2, 2):
            a = a @ parts[j] + parts[j + 1]
            outs.append(a.numpy().copy())
            a = torch.relu(a)
    return outs


# --------------------------------------------------------------------------
# Summary, frontier, time-limit rule
# --------------------------------------------------------------------------
def _interp(points, lvl):
    """points: (rate, cost) from loosest to strictest setting (frontier_wfp.py)."""
    r = np.array([p[0] for p in points])
    c = np.array([p[1] for p in points])
    if (r >= lvl).sum() == 0:
        return None
    i = int(np.argmax(r >= lvl))
    if i == 0:
        return c[0]
    w = (lvl - r[i - 1]) / (r[i] - r[i - 1])
    return c[i - 1] + w * (c[i] - c[i - 1])


def stage_summary(args):
    inst = _tag(args.inst)
    fits = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"multi_{inst}_k[0-9][0-9][0-9]_fit.json")))]
    fits = [f for f in fits if "R" in f]
    if fits:
        f0 = fits[0]
        print(f"{inst}: models " + ", ".join(f"{o} {arch_tag(v['hidden'])} a{v['alpha']:g}" for o, v in f0["models"].items()))
        Rs = np.array([f["R"] for f in fits])
        print(f"{len(fits)} redraws fitted; radius (c) median {np.median(Rs):.2f} (range {Rs.min():.2f} to {Rs.max():.2f}); "
              f"Bonferroni median {np.median([f['R_bonferroni'] for f in fits]):.2f}; by output median "
              + ", ".join(f"{o} {np.median([f['R_by_output'][o] for f in fits]):.2f}" for o in f0["R_by_output"]))
        if all("R_gap" in f for f in fits):
            Rg = np.array([f["R_gap"] for f in fits])
            print(f"gap-aware R_gap median {np.median(Rg):.2f} (range {Rg.min():.2f} to {Rg.max():.2f}); by output median "
                  + ", ".join(f"{o} {np.median([f['R_gap_by_output'][o] for f in fits]):.2f}" for o in f0["R_by_output"]))
        print("polish: eigmin_out median " + ", ".join(
            f"{o} {np.median([f['polish'][o]['eigmin_out'] for f in fits if 'polish' in f]):.1e}" for o in f0["R_by_output"]))
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"multi_{inst}_k[0-9][0-9][0-9].json")))]
    recs = [r for r in recs if any(x["kind"] == "nominal" for x in r["rows"])]
    print(f"{len(recs)} runs")
    rows = []
    for r in recs:
        nom = next(x for x in r["rows"] if x["kind"] == "nominal")
        for x in r["rows"]:
            kind, prm = x["kind"], x["param"]
            if kind == "wrapper_P50":
                kind, prm = "wrapper", -1.0                 # P = 50 at a = 0: stricter than any P = 20 setting
            st = x["status"]
            if kind.startswith(("focp", "cmargin")) and x.get("master_statuses"):
                st = x["master_statuses"][-1]
            rows.append({"k": r["redraw"], "method": kind, "p": prm, "presc": x["prescribed"],
                         "t": bool(x.get("truth_ok")), "c": bool(x.get("clean_ok")), "status": st,
                         "loss": (100 * (nom["true_obj"] - x["true_obj"]) / abs(nom["true_obj"])
                                  if x["prescribed"] and nom["prescribed"] else np.nan),
                         "time": x["time_s"], "iters": x.get("iters"), "conv": x.get("converged")})
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        return

    def se(g, col):
        m = g.groupby("k")[col].mean()
        return float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else np.nan
    print("method param | runs | prescribed | joint truth (se) | joint clean (se) | objective lost % (truth) | "
          "proved optimal or infeasible | time median")
    tab = []
    for (mth, prm), g in df.groupby(["method", "p"]):
        pr = g[g.presc]
        okf = float(np.mean(np.isin(g.status, SOLVED)))
        tab.append({"method": mth, "p": prm, "truth": pr.t.mean() if len(pr) else np.nan,
                    "clean": pr.c.mean() if len(pr) else np.nan, "cost": pr.loss.mean(), "presc": g.presc.mean()})
        print(f"{mth:11s} {prm:6g} | {len(g):3d} | {g.presc.mean():.2f} | {pr.t.mean() if len(pr) else np.nan:.2f} "
              f"({se(pr, 't') if len(pr) else np.nan:.2f}) | {pr.c.mean() if len(pr) else np.nan:.2f} "
              f"({se(pr, 'c') if len(pr) else np.nan:.2f}) | {pr.loss.mean():+.2f} | {okf:.2f}"
              f"{'' if okf >= 0.95 else ' FAILS the time rule'} | {g.time.median():.1f}s")
    fo = df[df.method.str.startswith("focp")]
    if len(fo):
        print("FO-CP loop: iterations median " + ", ".join(
            f"{m_} s {s:g}: {g.iters.median():.0f} (converged {np.mean(g.conv.astype(bool)):.2f})"
            for (m_, s), g in fo.groupby(["method", "p"])))
    tab = pd.DataFrame(tab)
    order = {"focp": True, "focp_gap": True, "margin": True, "conformal1": False, "conformal2": False, "cmicl1": False,
             "cmicl2": False, "wrapper": False}
    for ref, lab in (("clean", "clean-label model"), ("truth", "truth")):
        for lvl in (0.9, 0.95):
            out = []
            for mth in sorted(set(tab.method)):
                if (mth.startswith("focp") or mth.startswith("cmargin")) and mth not in order:
                    order[mth] = True
            for mth, asc in order.items():
                t = tab[(tab.method == mth) & tab[ref].notna()].sort_values("p", ascending=asc)
                if t.empty:
                    continue
                c = _interp(list(zip(t[ref], t.cost)), lvl)
                out.append(f"{mth} " + (f"{c:.2f}%" if c is not None else "never"))
            print(f"at equal feasibility vs the {lab}, {lvl}: " + "; ".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", choices=["grid", "pricing", "pricing2"], required=True)
    ap.add_argument("--stage", choices=["screen", "cv", "fit", "run", "summary", "firstorder", "lincheck", "sigmahat"],
                    required=True)
    ap.add_argument("--first", type=int, default=0, help="firstorder: first redraw")
    ap.add_argument("--fo-suffix", default="", help="firstorder: output suffix (e.g. _proto, the single protocol's rows)")
    ap.add_argument("--n", type=int, default=100, help="firstorder: number of redraws")
    ap.add_argument("--arch", default="16x16")
    ap.add_argument("--output", default=None, help="cv: one output only")
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sep", choices=["multi", "one"], default="multi",
                    help="run: FO-CP separation by multistart ascent (the method) or the linearized step "
                         "alone (review ablation, 2026-12-16; rows <kind>_one, own cuts files)")
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--n-sample", type=int, default=5000)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--scales", type=float, nargs="*", default=SCALES)
    ap.add_argument("--gap-scales", type=float, nargs="*", default=[0.75, 1.0, 1.5], help="run: FO-CP at s x R_gap")
    ap.add_argument("--cut-keep", type=int, default=0,
                    help="run: FO-CP at R_gap with a cut pool, K active cuts per output (rows focp_gap_cm<K>)")
    ap.add_argument("--mip-start", action="store_true",
                    help="run: FO-CP masters get a MIP start (best decision in hand feasible for every cut; rows ...s)")
    ap.add_argument("--check-tag", default="focp_gaps_s1", help="lincheck: the FO-CP row whose cuts are checked")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="run: FO-CP wall-clock budget per decision, seconds (0: the old 20-round loop, 300 s masters); "
                         "rows focp_gap...b<inter>")
    ap.add_argument("--inter-limit", type=float, default=60.0, help="run, with --budget: intermediate master limit")
    ap.add_argument("--io-scales", type=float, nargs="*", default=[],
                    help="run: in-out FO-CP with a certified core at s x R (rows focp_io; core = the cmargin row)")
    ap.add_argument("--io-gap-scales", type=float, nargs="*", default=[],
                    help="run: the same at s x R_gap (rows focp_io_gap; core = cmargin_gap)")
    ap.add_argument("--cmargin-scales", type=float, nargs="*", default=[],
                    help="run: certified margins at s x R (rows cmargin)")
    ap.add_argument("--cmargin-gap-scales", type=float, nargs="*", default=[],
                    help="run: certified margins at s x R_gap (rows cmargin_gap)")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--cmicl-scaled", action="store_true",
                    help="run: C-MICL with the width net fitted on standardized residuals (rows cmicl2s, cmicl1s)")
    ap.add_argument("--sigma-hat", action="store_true",
                    help="run: FO-CP with the estimated sigma of stage sigmahat (R3; rows <kind>_sh)")
    ap.add_argument("--attack-starts", type=int, default=5)
    ap.add_argument("--attack-steps", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--time-limit", type=float, default=3600.0, help="wrapper: Gurobi limit, seconds")
    ap.add_argument("--mip-limit", type=float, default=TIME_LIMIT,
                    help="run: Gurobi limit for the single-MIP methods (nominal, margins, conformal, C-MICL); "
                         "3600 under the 1-hour budget per decision")
    ap.add_argument("--redo-limit-hit", default="",
                    help="run: comma-separated row kinds (e.g. cmicl2,cmicl1,cmicl2s,cmicl1s) whose solves hit "
                         "the time limit at a different --mip-limit; rerun them at --mip-limit")
    ap.add_argument("--radius-eps", type=float, default=None,
                    help="run: FO-CP at radius (c) for this eps from the stored draws (rows <kind>_e<eps>); "
                         "with --skip-baselines --gap-scales (no values)")
    ap.add_argument("--rule", choices=["argmin", "1se"], default="argmin", help="model choice rule")
    args = ap.parse_args()
    RULE = args.rule
    {"screen": stage_screen, "cv": stage_cv, "fit": stage_fit, "run": stage_run,
     "summary": stage_summary, "firstorder": stage_firstorder, "lincheck": stage_lincheck,
     "sigmahat": stage_sigmahat}[args.stage](args)
