"""SS2 (paper/paper_plan.md, Chemotherapy, "Third example"; confirmed by JS
2026-11-30): FO-CP with five learned toxicity constraints on semi-synthetic
chemotherapy, arm (ii). I19. A probe for Paper A: it imports no runner and
writes only under results/paper_a/prelim/.

Instance, truth, labels, limits, objective and decision space are P2-net's
(probe_p2net.py): truth = a (10, 5) network per toxicity outcome fitted to all
416 arms (p2net_truth_10x5.*), labels Binomial(N_i, p*_k(x_i)) / N_i at the
real arm sizes with P2-net's seeds (redraw k has P2-net run k's labels),
b_k = the raw rate at the 0.6 percentile rank, the protocol's survival model as
objective (fixed), at most 3 drugs in the convex hull of the training
regimens, context fixed to the test cohort.

DESIGN (JS, 2026-11-30): as the protocol uses it, ONE set of models per noise
redraw k prescribes for EVERY test cohort c (only the context changes). Stage fit
does the per-redraw work once (theta0, the baselines' fits, radius (c) over the
union of all cohorts' slices and per cohort); stage run does one (k, c). The unit
of independent noise is the redraw, so standard errors are by redraw. (The first
pilot, job 31077338, paired redraw r with cohort r and its saddle theta0
inflated the radius; superseded.)

Models: one network per outcome, architecture by the nominal MIO screen
(all five networks embedded, the nominal problem on SCREEN_RUNS cohorts within
SCREEN_LIMIT s) and architecture x alpha by 5-fold CV on P2-net's pilot draw,
per outcome (stages screen, cv; probe_focp.screen_net's rule).

FO-CP (stage run):
  set       one ellipsoid per outcome, ||Sigma_k^{-1/2} Delta y_k|| <= R, with the
            KNOWN binomial sigma_ik = sqrt(p*_k (1 - p*_k) / N_i) (as sigma = 2 is
            known on the reactor; the plug-in from the noisy rate is T2's row)
  radius    (c), joint over the five outcomes: per draw i, e'_k = sigma_k * N(0, I)
            for every k, W_ik = max over the cohort's slice of
            [h_k(x; T(y_k + e'_k)) - h_k(x; theta0_k)] / ||sigma_k * dh_k/dy||,
            W_i = max_k W_ik; R = the ceil((N+1)(1-eps))-th smallest W_i. One R for
            all five sets (not Bonferroni). MAIN: the max over the UNION of the
            96 cohorts' slices (one radius holds for every cohort at once); beside
            it, R_cohort[c] over cohort c's slice alone. A slice is sampled:
            the cohort's context with every training regimen, and with mixes of
            training regimens that use the same drugs (inside the hull, <= 3 drugs)
  theta0    the cold fit POLISHED to a local minimum (probe_focp.polish; saddle
            fix A, JS 2026-11-30)
  box       relabelings are clipped into [0, 1] (rates)
  loop      master: all five nominal constraints, and h_k(x; theta) <= b_k - tau_k
            for every cut theta of outcome k (tau_k = 0.05 x median sigma_k);
            separation per outcome at x (multistart ascent of +h_k: zero, warm,
            4 random; probe_focp.ascend with sigma a per-row vector); a cut for
            each outcome whose worst retrained prediction exceeds b_k; stop when
            no outcome gets a cut, or after MAX_ITER master solves. An infeasible
            master = no regimen certified at R: the cohort is ABSTAINED
  attack    a posteriori, per outcome: zero + 5 random starts, 20 steps
On the same theta0: the nominal and a margin on each constraint (m x the
outcome's median sigma). Judged per outcome against the truth p*_k and the
clean-label model T_k(p*_k); joint = all five.

    python experiments/probe_ss2.py --stage screen --arch 10x5
    python experiments/probe_ss2.py --stage cv --arch 10x5 [--outcome gi]
    python experiments/probe_ss2.py --stage fit --redraw 0
    python experiments/probe_ss2.py --stage run --redraw 0 --cohort 5
    python experiments/probe_ss2.py --stage summary
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import gurobipy as gp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_focp import WORKERS, MLPModel, Sensitivity, _pool, _save, arch_tag, ascend, cv_net, parse_arch  # noqa: E402
from probe_p2net import P_CLIP, TOX, setup  # noqa: E402
from src.methods.nominal import (add_problem_constraints, build_and_set_objective,  # noqa: E402
                                 build_decision_vars, embed_constraints,
                                 train_constraint_models)

OUT_DIR = os.path.join("results", "paper_a", "prelim")
TRUTH_HID = (10, 5)
ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
MARGINS = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]          # x each outcome's median sigma
TIME_LIMIT = 300
SCREEN_RUNS, SCREEN_LIMIT = 5, 60.0
N_MIX = 2000
SOLVED = (2, 3, 4)                                 # optimal, infeasible, infeasible or unbounded


class SS2:
    def __init__(self):
        self.inst, self.lb, self.ub_s, self.N, _, self.b = setup(None)
        inst = self.inst
        self.X = inst.X_train
        self.n = len(self.X)
        trained = train_constraint_models(inst)                      # the protocol's CV picks
        self.obj_only = [[e for e in row if e[2] != 0.0] for row in trained]   # survival only
        hid = arch_tag(TRUTH_HID)
        meta = json.load(open(os.path.join(OUT_DIR, f"p2net_truth_{hid}.json")))
        thz = np.load(os.path.join(OUT_DIR, f"p2net_truth_{hid}.npz"))
        self.truth_m, self.p, self.sig = {}, {}, {}
        for t in TOX:
            Xa, ya = inst.gt_eval_data[t]["X"], np.asarray(inst.gt_eval_data[t]["y"], float)
            mt = MLPModel(Xa, self.lb, self.ub_s, ya, alpha=meta["truth"][t]["alpha"], hidden=TRUTH_HID)
            self.truth_m[t] = (mt, thz[t])
            self.p[t] = np.clip(mt.predict(self.X, thz[t]), P_CLIP, 1 - P_CLIP)
            self.sig[t] = np.sqrt(self.p[t] * (1 - self.p[t]) / self.N)
        self.treat = np.array([j for j in range(inst.n_features) if j not in set(inst.context_var_indices)])
        self.ind = np.array([j for j, f in enumerate(inst.feature_names) if f.endswith("_Ind")])

    def truth(self, t, X):
        mt, th = self.truth_m[t]
        return mt.predict(np.atleast_2d(X), th)

    def labels(self, r, t):
        """P2-net's draw for run r (pilot: r = 999)."""
        return np.random.default_rng([7, r, TOX.index(t)]).binomial(self.N.astype(int), self.p[t]) / self.N

    def model(self, t, y, hidden, alpha):
        return MLPModel(self.X, self.lb, self.ub_s, y, alpha=alpha, hidden=hidden)

    def master(self, r, limit=TIME_LIMIT):
        inst = self.inst
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = limit
        m.Params.Threads = int(os.environ.get("GRB_THREADS", "1"))
        x = build_decision_vars(m, inst)
        _, _, obj_terms = embed_constraints(m, x, inst, self.obj_only, name_prefix="ss2")
        add_problem_constraints(m, x, inst)
        build_and_set_objective(m, x, inst, obj_terms)
        for k in inst.context_var_indices:
            x[k].LB = x[k].UB = float(inst.X_test[r, k])
        u = [2.0 * (x[j] - self.lb[j]) / (self.ub_s[j] - self.lb[j]) - 1.0 for j in range(len(x))]
        return m, x, u

    @staticmethod
    def solve(m, x):
        t0 = time.time()
        m.optimize()
        out = {"status": int(m.Status), "time_s": time.time() - t0, "x": None}
        if m.SolCount > 0:
            out.update(x=np.array([v.X for v in x]), obj=float(m.ObjVal), mip_gap=float(m.MIPGap))
        return out

    def slice_points(self, r, seed, n_mix=None):
        """Cohort r's decision slice, sampled: its context with every training
        regimen, and with N_MIX mixes of two training regimens on the same drugs."""
        ctx = list(self.inst.context_var_indices)
        V = self.X.copy()
        V[:, ctx] = self.inst.X_test[r, ctx]
        key = [tuple(np.round(row[self.ind], 6)) for row in self.X]
        groups = {}
        for i, kk in enumerate(key):
            groups.setdefault(kk, []).append(i)
        pairs = [g for g in groups.values() if len(g) > 1]
        rng = np.random.default_rng([seed, r, 17])
        mix = []
        if pairs:
            for _ in range(N_MIX if n_mix is None else n_mix):
                g = pairs[rng.integers(len(pairs))]
                i, j = rng.choice(g, 2, replace=False)
                lam = rng.random()
                mix.append(lam * V[i] + (1 - lam) * V[j])
        return np.vstack([V] + ([np.array(mix)] if mix else []))


# --------------------------------------------------------------------------
# Model choice: nominal MIO screen, then CV per outcome
# --------------------------------------------------------------------------
def stage_screen(args):
    s = SS2()
    hidden = parse_arch(args.arch)
    t0 = time.time()
    fits = {}
    for t in TOX:
        y = s.labels(999, t)
        mm = s.model(t, y, hidden, 1.0)
        fits[t] = (mm, mm.cold_fit(y, seed=0)[0])
    times, status = [], []
    for r in range(SCREEN_RUNS):
        m, x, u = s.master(r, limit=SCREEN_LIMIT)
        for t in TOX:
            mm, th = fits[t]
            m.addConstr(mm.gurobi_out(m, u, th) <= s.b[t])
        res = s.solve(m, x)
        times.append(res["time_s"])
        status.append(res["status"])
        if res["status"] not in SOLVED or res["time_s"] > SCREEN_LIMIT:
            break
    ok = len(times) == SCREEN_RUNS and all(v in SOLVED for v in status) and max(times) <= SCREEN_LIMIT
    out = {"hidden": list(hidden), "ok": bool(ok), "n_relu": int(sum(hidden)), "max_time": max(times),
           "median_time": float(np.median(times)), "status": status, "problem": "nominal, five networks",
           "limit_s": SCREEN_LIMIT, "cohorts": SCREEN_RUNS, "wall_s": time.time() - t0}
    _save(f"ss2_net_screen_{arch_tag(hidden)}.json", out)
    print(f"ss2 screen {arch_tag(hidden)}: {'ok' if ok else 'OUT'}, max {max(times):.1f}s, statuses {status}",
          flush=True)


def stage_cv(args):
    s = SS2()
    hidden = parse_arch(args.arch)
    sp = os.path.join(OUT_DIR, f"ss2_net_screen_{arch_tag(hidden)}.json")
    if not (os.path.exists(sp) and json.load(open(sp))["ok"]):
        print(f"{arch_tag(hidden)} did not pass the screen (or has not run): no CV")
        return
    for t in ([args.outcome] if args.outcome else TOX):
        y = s.labels(999, t)

        def make_model(h, a, Xt, yt):
            return MLPModel(Xt, s.lb, s.ub_s, yt, alpha=a, hidden=h)
        cv_net(hidden, make_model, s.X, y, ALPHAS, f"ss2_net_cv_{t}_{arch_tag(hidden)}.json")


def chosen(t):
    """(hidden, alpha) for outcome t: argmin CV MSE over the screened architectures."""
    ok = {tuple(json.load(open(p))["hidden"]) for p in glob.glob(os.path.join(OUT_DIR, "ss2_net_screen_*.json"))
          if json.load(open(p))["ok"]}
    rows = []
    for p in glob.glob(os.path.join(OUT_DIR, f"ss2_net_cv_{t}_*.json")):
        f = json.load(open(p))
        if tuple(f["hidden"]) in ok:
            rows += [dict(r, hidden=tuple(f["hidden"])) for r in f["rows"]]
    if not rows:
        raise SystemExit(f"no CV rows for {t}: run --stage screen and --stage cv first")
    best = min(rows, key=lambda r: r["cv_mse"])
    return best["hidden"], best["alpha"]


# --------------------------------------------------------------------------
# Per redraw: fits (theta0 polished, fix A), baseline fits, radius draws
# --------------------------------------------------------------------------
def _radius_draw(model, y, th0, Xs, cid, n_coh, h0, snorm, sig, seed):
    """One draw for one outcome (module level, for the worker pool): the max of
    [h(x; T(y + e')) - h(x; theta0)] / ||s(x)|| over each cohort's slice."""
    e = sig * np.random.default_rng(list(seed)).standard_normal(len(y))
    th, _ = model.train(y + e, th0)
    ratio = (model.predict(Xs, th) - h0) / snorm
    out = np.full(n_coh, -np.inf)
    np.maximum.at(out, cid, ratio)
    return out


def _paths(k):
    return {"fits": os.path.join(OUT_DIR, f"ss2_fits_k{k:03d}.npz"),
            "base": os.path.join(OUT_DIR, f"ss2_fitsbase_k{k:03d}.npz"),
            "wrap": os.path.join(OUT_DIR, f"ss2_wrapfits_k{k:03d}.npz"),
            "W": os.path.join(OUT_DIR, f"ss2_W_k{k:03d}.npz"),
            "fit_json": os.path.join(OUT_DIR, f"ss2_fit_k{k:03d}.json"),
            "run": lambda c: os.path.join(OUT_DIR, f"ss2_k{k:03d}_c{c:03d}.json")}


def stage_fit(args):
    """Redraw k: labels for every outcome (P2-net's seeds, run k), theta0 = the
    chosen network's cold fit POLISHED to a local minimum (probe_focp.polish, fix
    A), the clean-label reference T(p*) from it; the baselines' own fits (h80 and
    C-MICL's width net on a random 80 / 20 split; P bootstrap networks per outcome,
    default fits); radius (c) draws e'_k = sigma_k N(0, I), each retrain evaluated
    on the union of all cohorts' slices, storing the per-cohort maxima W[i, c] per
    outcome. R_union = quantile over draws of the max over (outcome, cohort);
    R_cohort[c] = quantile of the max over outcomes on cohort c alone. Resumable
    (W saved per block of 20 draws)."""
    import torch
    from probe_focp import WRAP_FRAC, polish, width_net
    from probe_rc_ridge import CAL_FRAC
    torch.set_num_threads(args.threads)
    s = SS2()
    k = args.redraw
    P = _paths(k)
    meta = json.load(open(P["fit_json"])) if os.path.exists(P["fit_json"]) else {"redraw": k}

    def save():
        _save(os.path.basename(P["fit_json"]), meta)

    ch = {t: chosen(t) for t in TOX}
    meta["models"] = {t: {"hidden": list(ch[t][0]), "alpha": ch[t][1]} for t in TOX}
    ys = {t: s.labels(k, t) for t in TOX}
    models = {t: s.model(t, ys[t], *ch[t]) for t in TOX}
    if os.path.exists(P["fits"]):
        z = np.load(P["fits"])
        th0 = {t: z[f"theta0_{t}"] for t in TOX}
    else:
        th0, store, meta["polish"] = {}, {}, {}
        for t in TOX:
            raw, info = models[t].cold_fit(ys[t], seed=k)
            th0[t], pinfo = polish(models[t], ys[t], raw)
            thc, _ = models[t].train(s.p[t], th0[t])
            store.update({f"theta0_{t}": th0[t], f"clean_{t}": thc, f"raw_{t}": raw})
            meta["polish"][t] = dict(pinfo, dead_retries=info["dead_retries"])
            print(f"fit k{k} {t}: eigmin {pinfo['eigmin_in']:.2e} -> {pinfo['eigmin_out']:.2e}, "
                  f"lam_rel {pinfo['lam_rel_in']:.3f} -> {pinfo['lam_rel_out']:.3f}", flush=True)
        np.savez(P["fits"], **store)
        save()
    # the baselines' own fits, once per redraw
    if not os.path.exists(P["base"]):
        perm = np.random.default_rng([args.seed, k, 5]).permutation(s.n)
        n_cal = int(round(CAL_FRAC * s.n))
        cal, tr = np.sort(perm[:n_cal]), np.sort(perm[n_cal:])
        store = {"cal": cal, "tr": tr}
        for t in TOX:
            hm = MLPModel(s.X[tr], s.lb, s.ub_s, ys[t][tr], alpha=ch[t][1], hidden=ch[t][0])
            store[f"h_{t}"] = hm.cold_fit(ys[t][tr], seed=k)[0]
            resid = np.abs(ys[t][tr] - hm.predict(s.X[tr], store[f"h_{t}"]))
            store[f"u_{t}"] = width_net(s.X[tr], resid, s.lb, s.ub_s, seed=k)[1]
        np.savez(P["base"], **store)
    if not os.path.exists(P["wrap"]):
        store = {}
        for t in TOX:
            for p in range(args.wrap_p):
                ix = np.random.default_rng([args.seed, k, 3, TOX.index(t), p]).choice(
                    s.n, int(round(WRAP_FRAC * s.n)), replace=True)
                bm = MLPModel(s.X[ix], s.lb, s.ub_s, ys[t][ix], alpha=ch[t][1], hidden=ch[t][0])
                store[f"{t}_{p}"] = bm.cold_fit(ys[t][ix], seed=1000 * k + p)[0]
                store[f"ix_{t}_{p}"] = ix
        np.savez(P["wrap"], **store)
    # radius (c) on the union of the cohorts' slices
    if "R_union" not in meta:
        n_coh = len(s.inst.X_test)
        parts = [s.slice_points(c, args.seed, n_mix=args.n_mix) for c in range(n_coh)]
        Xs = np.vstack(parts)
        cid = np.concatenate([np.full(len(q), c) for c, q in enumerate(parts)])
        snorm, h0 = {}, {}
        for t in TOX:
            sens = Sensitivity(models[t], th0[t], ys[t])
            snorm[t] = np.concatenate([np.linalg.norm(s.sig[t][:, None] * sens.dh_dy(Xs[i:i + 2000], args.lam_rel),
                                                      axis=0) for i in range(0, len(Xs), 2000)])
            h0[t] = models[t].predict(Xs, th0[t])
        W = dict(np.load(P["W"])) if os.path.exists(P["W"]) else {t: np.zeros((0, n_coh)) for t in TOX}
        t1 = time.time()
        for i0 in range(len(W[TOX[0]]), args.n_draws, 20):
            block = range(i0, min(i0 + 20, args.n_draws))
            jobs = [(t, i) for i in block for t in TOX]
            argl = [(models[t], ys[t], th0[t], Xs, cid, n_coh, h0[t], snorm[t], s.sig[t],
                     (args.seed, k, 11, i, TOX.index(t))) for t, i in jobs]
            out = (list(_pool(WORKERS).map(_radius_draw, *zip(*argl))) if WORKERS > 1
                   else [_radius_draw(*a) for a in argl])
            for t in TOX:
                W[t] = np.vstack([W[t]] + [o[None] for (tt, _), o in zip(jobs, out) if tt == t])
            np.savez(P["W"], **W)
            print(f"fit k{k} radius: {block[-1] + 1}/{args.n_draws} draws on {len(Xs)} points, "
                  f"{(time.time() - t1) / 60:.1f} min", flush=True)
        N = args.n_draws
        kk = min(int(np.ceil((N + 1) * (1 - args.eps))), N)
        kb = min(int(np.ceil((N + 1) * (1 - args.eps / len(TOX)))), N)
        Wu = np.max([W[t].max(axis=1) for t in TOX], axis=0)                 # per draw, union
        Wc = np.max([W[t] for t in TOX], axis=0)                              # per draw and cohort
        meta.update(R_union=float(np.sort(Wu)[kk - 1]),
                    R_union_by_outcome={t: float(np.sort(W[t].max(axis=1))[kk - 1]) for t in TOX},
                    R_union_bonferroni=float(max(np.sort(W[t].max(axis=1))[kb - 1] for t in TOX)),
                    R_cohort=[float(np.sort(Wc[:, c])[kk - 1]) for c in range(n_coh)],
                    n_points=int(len(Xs)), n_mix=args.n_mix, n_draws=N, eps=args.eps,
                    radius_s=time.time() - t1)
        save()
    byo = ", ".join(f"{t} {v:.2f}" for t, v in meta["R_union_by_outcome"].items())
    print(f"fit k{k}: R_union {meta['R_union']:.2f} (by outcome {byo}; Bonferroni "
          f"{meta['R_union_bonferroni']:.2f}); per-cohort R median {np.median(meta['R_cohort']):.2f} "
          f"(range {min(meta['R_cohort']):.2f} to {max(meta['R_cohort']):.2f})", flush=True)


def _load_redraw(s, k):
    P = _paths(k)
    if not os.path.exists(P["fit_json"]) or "R_union" not in json.load(open(P["fit_json"])):
        raise SystemExit(f"run --stage fit --redraw {k} first")
    meta = json.load(open(P["fit_json"]))
    ch = {t: (tuple(meta["models"][t]["hidden"]), meta["models"][t]["alpha"]) for t in TOX}
    ys = {t: s.labels(k, t) for t in TOX}
    models = {t: s.model(t, ys[t], *ch[t]) for t in TOX}
    z = np.load(P["fits"])
    th0 = {t: z[f"theta0_{t}"] for t in TOX}
    thc = {t: z[f"clean_{t}"] for t in TOX}
    return meta, ch, ys, models, th0, thc


# --------------------------------------------------------------------------
# Per (redraw, cohort): FO-CP at both radii, the nominal, margins, baselines
# --------------------------------------------------------------------------
def stage_run(args):
    """Redraw k, cohort c, on the redraw's stored fits. Rows: nominal; margins
    (m x the outcome's median sigma); FO-CP at s x R_union (kind focp) and at
    s x R_cohort[c] (kind focp_cohort), the relabelings kept in [0, 1]; split
    conformal and C-MICL per outcome (two- and one-sided, CONF_ALPHAS); the
    wrapper (P bootstrap networks per outcome, --wrap-alphas, --time-limit,
    incumbents logged). One JSON per (k, c), resumable per row and per FO-CP
    iteration."""
    import torch
    from gurobipy import GRB
    from probe_focp import _incumbent_log
    from probe_rc_ridge import CONF_ALPHAS
    from src.methods.cmicl import conformal_quantile
    torch.set_num_threads(args.threads)
    s = SS2()
    k, c = args.redraw, args.cohort
    meta, ch, ys, models, th0, thc = _load_redraw(s, k)
    P = _paths(k)
    path = P["run"](c)
    rec = json.load(open(path)) if os.path.exists(path) else {"redraw": k, "cohort": c, "rows": []}
    rec.update(b=s.b, R_union=meta["R_union"], R_cohort=meta["R_cohort"][c],
               sigma_median={t: float(np.median(s.sig[t])) for t in TOX})

    def save():
        _save(os.path.basename(path), rec)
    tau = {t: 0.05 * float(np.median(s.sig[t])) for t in TOX}

    def judge(xx):
        out = {"x": xx.tolist(), "outcomes": {}}
        for t in TOX:
            out["outcomes"][t] = {"h": float(models[t].predict(xx[None], th0[t])[0]),
                                  "clean": float(models[t].predict(xx[None], thc[t])[0]),
                                  "truth": float(s.truth(t, xx)[0])}
        out["truth_ok"] = all(out["outcomes"][t]["truth"] <= s.b[t] for t in TOX)
        out["clean_ok"] = all(out["outcomes"][t]["clean"] <= s.b[t] + 1e-9 for t in TOX)
        return out
    done = {(row["kind"], row["param"]) for row in rec["rows"]}

    def add(kind, param, res, **extra):
        row = {"kind": kind, "param": param, "status": res["status"], "time_s": res["time_s"],
               "prescribed": res["x"] is not None, "obj": res.get("obj"), "mip_gap": res.get("mip_gap")}
        if res["x"] is not None:
            row.update(judge(res["x"]))
        row.update(extra)
        rec["rows"].append(row)
        done.add((kind, param))
        save()

    def net_master(shift=None, cuts=None):
        m, x, u = s.master(c)
        for t in TOX:
            m.addConstr(models[t].gurobi_out(m, u, th0[t]) <= s.b[t] - (shift or {}).get(t, 0.0))
            for th in (cuts or {}).get(t, []):
                m.addConstr(models[t].gurobi_out(m, u, th) <= s.b[t] - tau[t])
        return s.solve(m, x)

    if ("nominal", 0.0) not in done:
        add("nominal", 0.0, net_master())
    for mg in MARGINS:
        if ("margin", mg) not in done:
            add("margin", mg, net_master(shift={t: mg * float(np.median(s.sig[t])) for t in TOX}))

    def focp(kind, R0, sc):
        R = R0 * sc
        tag = f"{kind}_s{sc:g}"
        ck = path.replace(".json", f"_{tag}_cuts.npz")
        loop = rec.setdefault("loops", {}).setdefault(tag, {"iters": []})
        cuts, zs = {t: [] for t in TOX}, {t: [] for t in TOX}
        if os.path.exists(ck) and loop["iters"]:
            z_ = np.load(ck)
            for t in TOX:
                cuts[t], zs[t] = list(z_[f"cuts_{t}"]), list(z_[f"zs_{t}"])
        rng = np.random.default_rng([args.seed, k, c, 13, len(loop["iters"])])
        t_loop, conv, res = time.time(), False, None
        while len(loop["iters"]) < args.max_iter:
            res = net_master(cuts=cuts)
            if res["x"] is None:
                break
            x = res["x"]
            it = {"obj": res["obj"], "master_s": res["time_s"], "status": res["status"],
                  "n_cuts": {t: len(cuts[t]) for t in TOX}, "worst": {}, "sep_s": {}}
            added = 0
            for t in TOX:
                starts = [("zero", np.zeros(s.n))]
                if cuts[t]:
                    hs = [float(models[t].predict(x[None], th)[0]) for th in cuts[t]]
                    starts.append(("warm", zs[t][int(np.argmax(hs))]))
                for j in range(4):
                    g = rng.standard_normal(s.n)
                    starts.append((f"random{j}", R * g / np.linalg.norm(g)))
                t1 = time.time()
                best = ascend(models[t], x, ys[t], s.sig[t], R, th0[t], starts, args.lam_rel,
                              sign=1.0, max_steps=20, box=(0.0, 1.0))
                worst = float(models[t].predict(x[None], best["theta"])[0])
                it["worst"][t], it["sep_s"][t] = worst, time.time() - t1
                if worst > s.b[t]:
                    cuts[t].append(best["theta"])
                    zs[t].append(best["z"])
                    added += 1
            loop["iters"].append(it)
            print(f"ss2 k{k} c{c} {tag} iter {len(loop['iters'])}: obj {res['obj']:.3f} cuts +{added} worst-b "
                  + " ".join(f"{t} {it['worst'][t] - s.b[t]:+.4f}" for t in TOX)
                  + f" (master {res['time_s']:.0f}s, sep {sum(it['sep_s'].values()):.0f}s)", flush=True)
            if added == 0:
                conv = True
                break
            np.savez(ck, **{f"cuts_{t}": np.array(cuts[t]).reshape(len(cuts[t]), models[t].p) for t in TOX},
                     **{f"zs_{t}": np.array(zs[t]).reshape(len(zs[t]), s.n) for t in TOX})
            save()
        if res is not None and res["x"] is not None:
            x, att = res["x"], {}
            for t in TOX:
                starts = [("zero", np.zeros(s.n))] + [
                    (f"random{j}", R * g / np.linalg.norm(g))
                    for j, g in enumerate(rng.standard_normal((args.attack_starts, s.n)))]
                a = ascend(models[t], x, ys[t], s.sig[t], R, th0[t], starts, args.lam_rel, sign=1.0,
                           max_steps=args.attack_steps, halvings=8, box=(0.0, 1.0))
                aw = float(models[t].predict(x[None], a["theta"])[0])
                att[t] = {"worst": aw, "gap_sigma": (s.b[t] - aw) / float(np.median(s.sig[t]))}
            add(kind, sc, dict(res, time_s=time.time() - t_loop), R=R, iters=len(loop["iters"]),
                converged=conv, attack=att, n_cuts={t: len(cuts[t]) for t in TOX})
        else:      # infeasible master: abstained (or a time-out with no incumbent)
            add(kind, sc, {"status": res["status"] if res else -1, "time_s": time.time() - t_loop, "x": None},
                R=R, iters=len(loop["iters"]), converged=False,
                abstained=bool(res is not None and res["status"] in (3, 4)))

    for sc in args.scales:
        if ("focp", sc) not in done:
            focp("focp", meta["R_union"], sc)
        if ("focp_cohort", sc) not in done:
            focp("focp_cohort", meta["R_cohort"][c], sc)

    # Certified fallback (plan, "Infeasibility on chemotherapy", layer 2; JS 2026-11-30):
    # a descending ladder of radii r, starting at the cohort's own radius (c) (eps =
    # args.eps) and continuing down --fallback; stop at the first r where FO-CP
    # converges and prescribes. Each rung carries its own level eps_hat(r) = P(W_c > r)
    # from the redraw's stored draws (W_c = max over outcomes on cohort c's slice).
    if args.fallback:
        zW = np.load(P["W"])
        Wc = np.max([zW[t][:, c] for t in TOX], axis=0)
        ladder = [meta["R_cohort"][c]] + [r for r in sorted(args.fallback, reverse=True) if r < meta["R_cohort"][c]]
        rec["fallback_ladder"] = ladder
        for r in ladder:
            key = ("focp_fb", round(r, 6))
            if key not in done:
                focp("focp_fb", 1.0, round(r, 6))
                row = rec["rows"][-1]
                row["eps_hat"] = float(np.mean(Wc > r))
                save()
            row = next(x for x in rec["rows"] if (x["kind"], x["param"]) == key)
            if row["prescribed"] and row.get("converged"):
                rec["certified"] = {"r": r, "eps_hat": row["eps_hat"], "truth_ok": row.get("truth_ok"),
                                    "clean_ok": row.get("clean_ok"), "obj": row.get("obj")}
                break
        else:
            rec["certified"] = None
        save()

    if args.skip_baselines:
        rec["done"] = True
        save()
        return
    # split conformal and C-MICL per outcome, on the redraw's h80 and u
    zb = np.load(P["base"])
    cal, tr = zb["cal"], zb["tr"]
    hm, um, th_h, th_u, scores = {}, {}, {}, {}, {}
    for t in TOX:
        y = ys[t]
        hm[t] = MLPModel(s.X[tr], s.lb, s.ub_s, y[tr], alpha=ch[t][1], hidden=ch[t][0])
        th_h[t], th_u[t] = zb[f"h_{t}"], zb[f"u_{t}"]
        resid = np.abs(y[tr] - hm[t].predict(s.X[tr], th_h[t]))
        um[t] = MLPModel(s.X[tr], s.lb, s.ub_s, resid, alpha=0.01)       # width net: (32, 32), mu 0, sd 1
        um[t].mu, um[t].sd = 0.0, 1.0
        h_cal, u_cal = hm[t].predict(s.X[cal], th_h[t]), um[t].predict(s.X[cal], th_u[t])
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.abs(y[cal] - h_cal) / u_cal
            r1 = (y[cal] - h_cal) / u_cal
        scores[t] = {"conformal2": np.abs(y[cal] - h_cal), "conformal1": y[cal] - h_cal,
                     "cmicl2": np.where(np.isnan(r2) | (u_cal <= 0), np.inf, r2),
                     "cmicl1": np.where(np.isnan(r1) | (u_cal <= 0), np.inf, r1)}
    for a in CONF_ALPHAS:
        for kind in ("conformal2", "conformal1", "cmicl2", "cmicl1"):
            if (kind, a) in done:
                continue
            q = {t: float(conformal_quantile(scores[t][kind], a)) for t in TOX}
            if not all(np.isfinite(v) for v in q.values()):
                add(kind, a, {"status": -1, "time_s": 0.0, "x": None}, q=q)
                continue
            m, x, u = s.master(c)
            for t in TOX:
                he = hm[t].gurobi_out(m, u, th_h[t])
                if kind.startswith("conformal"):
                    m.addConstr(he + q[t] <= s.b[t])
                else:
                    ue = um[t].gurobi_out(m, u, th_u[t])
                    m.addConstr(he + q[t] * ue <= s.b[t])
                    m.addConstr(ue >= 0.0)
            add(kind, a, s.solve(m, x), q=q)

    # the wrapper
    zw = np.load(P["wrap"])
    Pn = args.wrap_p
    bms = {t: [(MLPModel(s.X[zw[f"ix_{t}_{p}"]], s.lb, s.ub_s, ys[t][zw[f"ix_{t}_{p}"]],
                         alpha=ch[t][1], hidden=ch[t][0]), zw[f"{t}_{p}"]) for p in range(Pn)] for t in TOX}
    for a in args.wrap_alphas:
        if ("wrapper", a) in done:
            continue
        need = int(np.ceil((1 - a) * Pn - 1e-9))
        m, x, u = s.master(c, limit=args.time_limit)
        for t in TOX:
            if need == Pn:
                for bm, th in bms[t]:
                    m.addConstr(bm.gurobi_out(m, u, th) <= s.b[t])
            else:
                zv = m.addVars(Pn, vtype=GRB.BINARY)
                for p, (bm, th) in enumerate(bms[t]):
                    m.addConstr((zv[p] == 1) >> (bm.gurobi_out(m, u, th) <= s.b[t]))
                m.addConstr(zv.sum() >= need)
        cb, log = _incumbent_log(m)
        t0 = time.time()
        m.optimize(cb)
        res = {"status": int(m.Status), "time_s": time.time() - t0,
               "x": np.array([v.X for v in x]) if m.SolCount > 0 else None,
               "obj": float(m.ObjVal) if m.SolCount > 0 else None,
               "mip_gap": float(m.MIPGap) if m.SolCount > 0 else None}
        add("wrapper", a, res, need=need, P=Pn, time_limit=args.time_limit, incumbents=log,
            bound=float(m.ObjBound) if m.SolCount > 0 else None)
    rec["done"] = True
    save()
    rows = {(row["kind"], row["param"]): row for row in rec["rows"]}
    print(f"ss2 k{k} c{c} done: " + "; ".join(
        f"{kd} {pm:g}: {'abstain' if not r_['prescribed'] else ('ok' if r_['truth_ok'] else 'VIOL')}"
        for (kd, pm), r_ in rows.items() if kd in ("nominal", "focp", "focp_cohort")), flush=True)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def stage_summary(args):
    """Per method and setting over the (redraw, cohort) runs: fraction prescribed,
    joint truth / clean-label feasibility over the prescribed runs (standard
    errors by redraw, the unit of independent noise), predicted survival given up
    against the nominal (the objective is minus survival, in months), the
    fraction optimal or proved infeasible (the time-limit rule), time; the radii."""
    fits = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, "ss2_fit_k[0-9][0-9][0-9].json")))]
    for f in fits:
        if "R_union" in f:
            byo = ", ".join(f"{t} {v:.2f}" for t, v in f["R_union_by_outcome"].items())
            pol = ", ".join(f"{t} {f['polish'][t]['eigmin_in']:.1e}->{f['polish'][t]['eigmin_out']:.1e}"
                            for t in TOX if t in f.get("polish", {}))
            print(f"redraw {f['redraw']}: R_union {f['R_union']:.2f} (Bonferroni {f['R_union_bonferroni']:.2f}; "
                  f"by outcome {byo}); per-cohort R median {np.median(f['R_cohort']):.2f} "
                  f"({min(f['R_cohort']):.2f} to {max(f['R_cohort']):.2f}); polish eigmin {pol}")
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, "ss2_k[0-9][0-9][0-9]_c[0-9][0-9][0-9].json")))]
    print(f"{len(recs)} (redraw, cohort) runs over {len({x['redraw'] for x in recs})} redraws")
    by = {}
    for x in recs:
        rows = {(row["kind"], row["param"]): row for row in x["rows"]}
        nom = rows.get(("nominal", 0.0))
        for key, row in rows.items():
            by.setdefault(key, []).append(
                {"k": x["redraw"], "presc": row["prescribed"], "truth": row.get("truth_ok"),
                 "clean": row.get("clean_ok"), "opt": row["status"] in (2, 3, 4),
                 "loss": (row["obj"] - nom["obj"]) if (row["prescribed"] and nom and nom["prescribed"]) else None,
                 "time": row["time_s"]})

    def se_by_redraw(vals, ks):
        if len(set(ks)) < 2:
            return float("nan")
        g = {}
        for v, kk in zip(vals, ks):
            g.setdefault(kk, []).append(v)
        means = [np.mean(v) for v in g.values()]
        return float(np.std(means, ddof=1) / np.sqrt(len(means)))
    cert = [x for x in recs if "certified" in x]
    if cert:
        got = [x["certified"] for x in cert if x["certified"]]
        print(f"certified fallback: {len(got)} of {len(cert)} cohorts certified at some radius; "
              f"radius median {np.median([g['r'] for g in got]) if got else float('nan'):.2f}, "
              f"eps_hat median {np.median([g['eps_hat'] for g in got]) if got else float('nan'):.2f} "
              f"(quartiles {np.percentile([g['eps_hat'] for g in got], [25, 75]).round(2).tolist() if got else []}); "
              f"truth-feasible {np.mean([bool(g['truth_ok']) for g in got]) if got else float('nan'):.2f}, "
              f"clean {np.mean([bool(g['clean_ok']) for g in got]) if got else float('nan'):.2f}")
        for x in cert:
            g = x["certified"]
            print(f"  k{x['redraw']} c{x['cohort']}: " + (f"r {g['r']:.2f}, eps_hat {g['eps_hat']:.2f}, truth_ok {g['truth_ok']}"
                                                         if g else "none (abstained at every rung)"))
    print("method param | runs | prescribed | joint truth (se by redraw) | joint clean | survival lost (months) | "
          "optimal or proved infeasible | time median")
    for key in sorted(by, key=lambda kk: (kk[0], kk[1])):
        d = by[key]
        pr = [e for e in d if e["presc"]]
        tr = [float(e["truth"]) for e in pr]
        loss = [e["loss"] for e in pr if e["loss"] is not None]
        print(f"{key[0]:11s} {key[1]:5g} | {len(d):4d} | {np.mean([e['presc'] for e in d]):.2f} | "
              f"{np.mean(tr) if tr else float('nan'):.2f} ({se_by_redraw(tr, [e['k'] for e in pr]):.2f}) | "
              f"{np.mean([float(e['clean']) for e in pr]) if pr else float('nan'):.2f} | "
              f"{np.mean(loss) if loss else float('nan'):+.3f} | {np.mean([e['opt'] for e in d]):.2f} | "
              f"{np.median([e['time'] for e in d]):.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "cv", "fit", "run", "summary"], required=True)
    ap.add_argument("--arch", default="10x5")
    ap.add_argument("--outcome", choices=TOX, default=None)
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--cohort", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--n-mix", type=int, default=300, help="fit: same-drug mixes per cohort slice")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--lam-rel", type=float, default=None)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--scales", type=float, nargs="*", default=[1.0], help="run: FO-CP radius scales")
    ap.add_argument("--fallback", type=float, nargs="*", default=[],
                    help="run: certified-fallback ladder of radii below the cohort's own (e.g. 4 3 2 1.5 1 0.5)")
    ap.add_argument("--skip-baselines", action="store_true", help="run: FO-CP rows only")
    ap.add_argument("--attack-starts", type=int, default=5)
    ap.add_argument("--attack-steps", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--wrap-p", type=int, default=20)
    ap.add_argument("--wrap-alphas", type=float, nargs="*", default=[0.0, 0.1, 0.2])
    ap.add_argument("--time-limit", type=float, default=3600.0, help="wrapper: Gurobi limit, seconds")
    args = ap.parse_args()
    {"screen": stage_screen, "cv": stage_cv, "fit": stage_fit, "run": stage_run,
     "summary": stage_summary}[args.stage](args)
