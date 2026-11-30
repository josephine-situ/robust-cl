"""SS2 (paper/paper_plan.md, Chemotherapy, "Third example"; confirmed by JS
2026-11-30): FO-CP with five learned toxicity constraints on semi-synthetic
chemotherapy, arm (ii). I19. A probe for Paper A: it imports no runner and
writes only under results/paper_a/prelim/.

Instance, truth, labels, limits, objective and decision space are P2-net's
(probe_p2net.py): truth = a (10, 5) network per toxicity outcome fitted to all
416 arms (p2net_truth_10x5.*), labels Binomial(N_i, p*_k(x_i)) / N_i at the
real arm sizes with P2-net's seeds (so run r has P2-net run r's labels),
b_k = the raw rate at the 0.6 percentile rank, the protocol's survival model as
objective (fixed), at most 3 drugs in the convex hull of the training
regimens, context fixed to test cohort r. Run r = noise redraw r with cohort r.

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
            all five sets (not Bonferroni). The slice is sampled: cohort r's
            context with every training regimen, and with mixes of training
            regimens that use the same drugs (inside the hull, at most 3 drugs)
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
    python experiments/probe_ss2.py --stage run --run 0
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

    def slice_points(self, r, seed):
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
            for _ in range(N_MIX):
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
# One run: radius (c), nominal, margins, FO-CP, attack
# --------------------------------------------------------------------------
def _radius_draw(model, y, th0, Xs, h0, snorm, sig, seed):
    """One W_ik (module level, for the worker pool)."""
    e = sig * np.random.default_rng(list(seed)).standard_normal(len(y))
    th, _ = model.train(y + e, th0)
    return float(((model.predict(Xs, th) - h0) / snorm).max())


def stage_run(args):
    import torch
    torch.set_num_threads(args.threads)
    s = SS2()
    r = args.run
    path = os.path.join(OUT_DIR, f"ss2_r{r:03d}{args.suffix}.json")
    rec = json.load(open(path)) if os.path.exists(path) else {"run": r, "cohort": r, "rows": []}
    dkey = f"done_s{args.r_scale:g}"
    if rec.get(dkey):
        print(f"run {r} at s = {args.r_scale:g} done")
        return

    def save():
        _save(os.path.basename(path), rec)

    ch = {t: chosen(t) for t in TOX}
    rec.update(b=s.b, models={t: {"hidden": list(ch[t][0]), "alpha": ch[t][1]} for t in TOX},
               sigma_median={t: float(np.median(s.sig[t])) for t in TOX})
    ys = {t: s.labels(r, t) for t in TOX}
    models = {t: s.model(t, ys[t], *ch[t]) for t in TOX}
    fpath = os.path.join(OUT_DIR, f"ss2_fits_r{r:03d}{args.suffix}.npz")   # stored once, never refit
    if os.path.exists(fpath):
        z = np.load(fpath)
        th0 = {t: z[f"theta0_{t}"] for t in TOX}
        thc = {t: z[f"clean_{t}"] for t in TOX}
    else:
        th0, thc = {}, {}
        for t in TOX:
            th0[t], info = models[t].cold_fit(ys[t], seed=r)
            thc[t], _ = models[t].train(s.p[t], th0[t])
            rec.setdefault("fit", {})[t] = {"ok": bool(info["ok"]), "nit": info["nit"]}
        np.savez(fpath, **{f"theta0_{t}": th0[t] for t in TOX}, **{f"clean_{t}": thc[t] for t in TOX})
    tau = {t: 0.05 * float(np.median(s.sig[t])) for t in TOX}

    # radius (c), joint over the outcomes
    rad = rec.setdefault("radius", {"W": {t: [] for t in TOX}})
    if "R" not in rad:
        Xs = s.slice_points(r, args.seed)
        snorm, h0 = {}, {}
        for t in TOX:
            sens = Sensitivity(models[t], th0[t], ys[t])
            snorm[t] = np.concatenate([np.linalg.norm(s.sig[t][:, None] * sens.dh_dy(Xs[i:i + 2000], args.lam_rel),
                                                      axis=0) for i in range(0, len(Xs), 2000)])
            h0[t] = models[t].predict(Xs, th0[t])
        rad["n_slice"] = int(len(Xs))
        t1 = time.time()
        # draws in blocks of 20, the (draw, outcome) retrains in parallel (FOCP_WORKERS)
        for i0 in range(len(rad["W"][TOX[0]]), args.n_draws, 20):
            block = range(i0, min(i0 + 20, args.n_draws))
            jobs = [(t, i) for i in block for t in TOX]
            argl = [(models[t], ys[t], th0[t], Xs, h0[t], snorm[t], s.sig[t], (args.seed, r, 11, i, TOX.index(t)))
                    for t, i in jobs]
            if WORKERS > 1:
                Ws = list(_pool(WORKERS).map(_radius_draw, *zip(*argl)))
            else:
                Ws = [_radius_draw(*a) for a in argl]
            for (t, i), wv in zip(jobs, Ws):
                rad["W"][t].append(wv)
            save()
            print(f"run {r} radius: {block[-1] + 1}/{args.n_draws} draws, {(time.time() - t1) / 60:.1f} min", flush=True)
        Wj = np.max(np.array([rad["W"][t] for t in TOX]), axis=0)
        kk = min(int(np.ceil((args.n_draws + 1) * (1 - args.eps))), args.n_draws)
        rad["R"] = float(np.sort(Wj)[kk - 1])
        rad["R_by_outcome"] = {t: float(np.sort(rad["W"][t])[kk - 1]) for t in TOX}
        kb = min(int(np.ceil((args.n_draws + 1) * (1 - args.eps / len(TOX)))), args.n_draws)
        rad["R_bonferroni"] = float(max(np.sort(rad["W"][t])[kb - 1] for t in TOX))
        rad["time_s"] = time.time() - t1
        save()
    R = rad["R"] * args.r_scale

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
        m, x, u = s.master(r)
        for t in TOX:
            m.addConstr(models[t].gurobi_out(m, u, th0[t]) <= s.b[t] - (shift or {}).get(t, 0.0))
            for th in (cuts or {}).get(t, []):
                m.addConstr(models[t].gurobi_out(m, u, th) <= s.b[t] - tau[t])
        return s.solve(m, x)

    if args.r_scale == 1.0:
        if ("nominal", 0.0) not in done:
            add("nominal", 0.0, net_master())
        for mg in MARGINS:
            if ("margin", mg) not in done:
                add("margin", mg, net_master(shift={t: mg * float(np.median(s.sig[t])) for t in TOX}))

    if ("focp", args.r_scale) not in done:
        ck = os.path.join(OUT_DIR, f"ss2_r{r:03d}{args.suffix}_s{args.r_scale:g}_cuts.npz")
        loop = rec.setdefault(f"loop_s{args.r_scale:g}", {"iters": []})
        cuts, zs = {t: [] for t in TOX}, {t: [] for t in TOX}
        if os.path.exists(ck) and loop["iters"]:
            z_ = np.load(ck)
            for t in TOX:
                cuts[t], zs[t] = list(z_[f"cuts_{t}"]), list(z_[f"zs_{t}"])
        rng = np.random.default_rng([args.seed, r, 13, len(loop["iters"])])
        t_loop, conv, res = time.time(), False, None
        while len(loop["iters"]) < args.max_iter:
            res = net_master(cuts=cuts)
            if res["x"] is None:
                break
            x = res["x"]
            it = {"obj": res["obj"], "master_s": res["time_s"], "status": res["status"],
                  "n_cuts": {t: len(cuts[t]) for t in TOX}, "worst": {}, "sep_s": {}, "starts": {}}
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
                              sign=1.0, max_steps=20)
                worst = float(models[t].predict(x[None], best["theta"])[0])
                it["worst"][t], it["sep_s"][t] = worst, time.time() - t1
                it["starts"][t] = best["starts"]
                if worst > s.b[t]:
                    cuts[t].append(best["theta"])
                    zs[t].append(best["z"])
                    added += 1
            loop["iters"].append(it)
            print(f"ss2 r{r} s{args.r_scale:g} iter {len(loop['iters'])}: obj {res['obj']:.3f} cuts +{added} "
                  f"worst-b " + " ".join(f"{t} {it['worst'][t] - s.b[t]:+.4f}" for t in TOX)
                  + f" (master {res['time_s']:.0f}s, sep {sum(it['sep_s'].values()):.0f}s)", flush=True)
            if added == 0:
                conv = True
                break
            np.savez(ck, **{f"cuts_{t}": np.array(cuts[t]).reshape(len(cuts[t]), models[t].p) for t in TOX},
                     **{f"zs_{t}": np.array(zs[t]).reshape(len(zs[t]), s.n) for t in TOX})
            save()
        if res is not None and res["x"] is not None:
            x = res["x"]
            att = {}
            for t in TOX:
                starts = [("zero", np.zeros(s.n))] + [
                    (f"random{j}", R * g / np.linalg.norm(g))
                    for j, g in enumerate(rng.standard_normal((args.attack_starts, s.n)))]
                a = ascend(models[t], x, ys[t], s.sig[t], R, th0[t], starts, args.lam_rel, sign=1.0,
                           max_steps=args.attack_steps, halvings=8)
                aw = float(models[t].predict(x[None], a["theta"])[0])
                att[t] = {"worst": aw, "gap_sigma": (s.b[t] - aw) / float(np.median(s.sig[t]))}
            add("focp", args.r_scale, dict(res, time_s=time.time() - t_loop), R=R, iters=len(loop["iters"]),
                converged=conv, attack=att, n_cuts={t: len(cuts[t]) for t in TOX})
        else:      # infeasible master: abstained (or a time-out with no incumbent)
            add("focp", args.r_scale, {"status": res["status"] if res else -1, "time_s": time.time() - t_loop,
                                       "x": None}, R=R, iters=len(loop["iters"]), converged=False,
                abstained=bool(res is not None and res["status"] in (3, 4)))   # infeasible / inf-or-unbd
    rec[dkey] = True
    save()
    rows = {(row["kind"], row["param"]): row for row in rec["rows"]}
    nom, fo = rows.get(("nominal", 0.0), {}), rows[("focp", args.r_scale)]
    print(f"ss2 r{r}: R {R:.2f} (Bonferroni {rad['R_bonferroni']:.2f}); nominal truth_ok {nom.get('truth_ok')}; "
          f"focp prescribed {fo['prescribed']} truth_ok {fo.get('truth_ok')} clean_ok {fo.get('clean_ok')} "
          f"obj {fo.get('obj')} vs nominal {nom.get('obj')} ({fo['time_s']:.0f}s)", flush=True)


# --------------------------------------------------------------------------
# Baselines on the same labels: split conformal and C-MICL per outcome, the wrapper
# --------------------------------------------------------------------------
def _stored(s, r, suffix=""):
    """The run's chosen models, labels and stored fits (stage run writes them)."""
    fpath = os.path.join(OUT_DIR, f"ss2_fits_r{r:03d}{suffix}.npz")
    if not os.path.exists(fpath):
        raise SystemExit(f"{fpath} missing: run --stage run first (fits are never refit)")
    ch = {t: chosen(t) for t in TOX}
    ys = {t: s.labels(r, t) for t in TOX}
    models = {t: s.model(t, ys[t], *ch[t]) for t in TOX}
    z = np.load(fpath)
    th0 = {t: z[f"theta0_{t}"] for t in TOX}
    thc = {t: z[f"clean_{t}"] for t in TOX}

    def judge(xx):
        out = {"x": xx.tolist(), "outcomes": {}}
        for t in TOX:
            out["outcomes"][t] = {"h": float(models[t].predict(xx[None], th0[t])[0]),
                                  "clean": float(models[t].predict(xx[None], thc[t])[0]),
                                  "truth": float(s.truth(t, xx)[0])}
        out["truth_ok"] = all(out["outcomes"][t]["truth"] <= s.b[t] for t in TOX)
        out["clean_ok"] = all(out["outcomes"][t]["clean"] <= s.b[t] + 1e-9 for t in TOX)
        return out
    return ch, ys, models, th0, thc, judge


def stage_base(args):
    """Split conformal and C-MICL per outcome (the same alpha on every outcome; the
    frontier reads it with the oracle), each on h80 = the outcome's chosen network
    fitted cold on a random 80% of the training arms, calibrated on the other 20%
    (the reactor's split, Ovalle et al.'s cmicl.py); C-MICL's width net u on h80's
    in-sample |residuals| (probe_focp.width_net). Scores: two-sided |y - h80|
    (conformal2) and |y - h80| / u (cmicl2), as published, and one-sided h80 - y
    style signed scores (conformal1, cmicl1; probe_focp.one_sided_scores; the
    upper-limit constraint's direction is the label above the fit, so the scores
    are y - h80 here). Constraints h80_k + q_k <= b_k, or h80_k + q_k u_k <= b_k
    and u_k >= 0. Fits stored (ss2_fitsbase_r*.npz)."""
    import torch
    from probe_focp import width_net
    from probe_rc_ridge import CAL_FRAC, CONF_ALPHAS
    from src.methods.cmicl import conformal_quantile
    torch.set_num_threads(args.threads)
    s = SS2()
    r = args.run
    ch, ys, models, th0, thc, judge = _stored(s, r, args.suffix)
    path = os.path.join(OUT_DIR, f"ss2_base_r{r:03d}{args.suffix}.json")
    rec = json.load(open(path)) if os.path.exists(path) else {"run": r, "rows": []}
    perm = np.random.default_rng([args.seed, r, 5]).permutation(s.n)
    n_cal = int(round(CAL_FRAC * s.n))
    cal, tr = np.sort(perm[:n_cal]), np.sort(perm[n_cal:])
    bpath = os.path.join(OUT_DIR, f"ss2_fitsbase_r{r:03d}{args.suffix}.npz")
    store = dict(np.load(bpath)) if os.path.exists(bpath) else {}
    hm, um, th_h, th_u, sc = {}, {}, {}, {}, {}
    for t in TOX:
        y = ys[t]
        hm[t] = MLPModel(s.X[tr], s.lb, s.ub_s, y[tr], alpha=ch[t][1], hidden=ch[t][0])
        if f"h_{t}" not in store:
            store[f"h_{t}"] = hm[t].cold_fit(y[tr], seed=r)[0]
        th_h[t] = store[f"h_{t}"]
        resid = np.abs(y[tr] - hm[t].predict(s.X[tr], th_h[t]))
        um[t], th_u[t] = width_net(s.X[tr], resid, s.lb, s.ub_s, seed=r)
        if f"u_{t}" in store:          # the stored width net wins (refits differ across nodes)
            th_u[t] = store[f"u_{t}"]
        store[f"u_{t}"] = th_u[t]
        h_cal, u_cal = hm[t].predict(s.X[cal], th_h[t]), um[t].predict(s.X[cal], th_u[t])
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.abs(y[cal] - h_cal) / u_cal
            r1 = (y[cal] - h_cal) / u_cal
        sc[t] = {"conformal2": np.abs(y[cal] - h_cal), "conformal1": y[cal] - h_cal,
                 "cmicl2": np.where(np.isnan(r2) | (u_cal <= 0), np.inf, r2),
                 "cmicl1": np.where(np.isnan(r1) | (u_cal <= 0), np.inf, r1)}
    np.savez(bpath, **store)
    rec.update(n_cal=n_cal, n_train=int(len(tr)))
    done = {(row["kind"], row["param"]) for row in rec["rows"]}
    for a in CONF_ALPHAS:
        for kind in ("conformal2", "conformal1", "cmicl2", "cmicl1"):
            if (kind, a) in done:
                continue
            q = {t: float(conformal_quantile(sc[t][kind], a)) for t in TOX}
            row = {"kind": kind, "param": a, "q": q}
            if not all(np.isfinite(v) for v in q.values()):
                row.update(status=-1, time_s=0.0, prescribed=False, obj=None)
            else:
                m, x, u = s.master(r)
                for t in TOX:
                    he = hm[t].gurobi_out(m, u, th_h[t])
                    if kind.startswith("conformal"):
                        m.addConstr(he + q[t] <= s.b[t])
                    else:
                        ue = um[t].gurobi_out(m, u, th_u[t])
                        m.addConstr(he + q[t] * ue <= s.b[t])
                        m.addConstr(ue >= 0.0)
                res = s.solve(m, x)
                row.update(status=res["status"], time_s=res["time_s"], prescribed=res["x"] is not None,
                           obj=res.get("obj"), mip_gap=res.get("mip_gap"))
                if res["x"] is not None:
                    row.update(judge(res["x"]))
            rec["rows"].append(row)
            _save(os.path.basename(path), rec)
    rec["done"] = True
    _save(os.path.basename(path), rec)
    print(f"ss2 base r{r}: {len(rec['rows'])} rows", flush=True)


def stage_wrapper(args):
    """OptiCL's wrapper per outcome: P bootstrap networks of the outcome's chosen
    class (cold fits on half samples with replacement, Maragno et al. 4.4.1), at
    least ceil((1 - a) P) of each outcome's P models below b_k (indicators; a plain
    conjunction at a = 0); a in --wrap-alphas, limit --time-limit, every incumbent
    logged. Bootstrap fits stored (ss2_wrapfits_r*.npz)."""
    import torch
    from gurobipy import GRB
    from probe_focp import WRAP_FRAC, _incumbent_log
    torch.set_num_threads(args.threads)
    s = SS2()
    r = args.run
    ch, ys, models, th0, thc, judge = _stored(s, r, args.suffix)
    P = args.wrap_p
    tl = float(args.time_limit)
    path = os.path.join(OUT_DIR, f"ss2_wrap_r{r:03d}{args.suffix}_P{P}_tl{tl:g}.json")
    rec = json.load(open(path)) if os.path.exists(path) else {"run": r, "P": P, "time_limit": tl, "rows": []}
    bpath = os.path.join(OUT_DIR, f"ss2_wrapfits_r{r:03d}{args.suffix}.npz")
    store = dict(np.load(bpath)) if os.path.exists(bpath) else {}
    bms = {}
    for t in TOX:
        bms[t] = []
        for p in range(P):
            ix = np.random.default_rng([args.seed, r, 3, TOX.index(t), p]).choice(s.n, int(round(WRAP_FRAC * s.n)),
                                                                                replace=True)
            bm = MLPModel(s.X[ix], s.lb, s.ub_s, ys[t][ix], alpha=ch[t][1], hidden=ch[t][0])
            key = f"{t}_{p}"
            if key not in store:
                store[key] = bm.cold_fit(ys[t][ix], seed=1000 * r + p)[0]
            bms[t].append((bm, store[key]))
        np.savez(bpath, **store)
    done = {row["param"] for row in rec["rows"]}
    for a in args.wrap_alphas:
        if a in done:
            continue
        need = int(np.ceil((1 - a) * P - 1e-9))
        m, x, u = s.master(r, limit=tl)
        for t in TOX:
            if need == P:
                for bm, th in bms[t]:
                    m.addConstr(bm.gurobi_out(m, u, th) <= s.b[t])
            else:
                zv = m.addVars(P, vtype=GRB.BINARY)
                for p, (bm, th) in enumerate(bms[t]):
                    m.addConstr((zv[p] == 1) >> (bm.gurobi_out(m, u, th) <= s.b[t]))
                m.addConstr(zv.sum() >= need)
        cb, log = _incumbent_log(m)
        t0 = time.time()
        m.optimize(cb)
        row = {"kind": "wrapper", "param": a, "need": need, "status": int(m.Status), "time_s": time.time() - t0,
               "prescribed": m.SolCount > 0, "obj": float(m.ObjVal) if m.SolCount > 0 else None,
               "bound": float(m.ObjBound) if m.SolCount > 0 else None,
               "mip_gap": float(m.MIPGap) if m.SolCount > 0 else None, "incumbents": log}
        if m.SolCount > 0:
            row.update(judge(np.array([v.X for v in x])))
        rec["rows"].append(row)
        _save(os.path.basename(path), rec)
        print(f"ss2 wrapper r{r} P{P} a={a}: status {row['status']} truth_ok {row.get('truth_ok')} "
              f"({row['time_s']:.0f}s)", flush=True)
    rec["done"] = True
    _save(os.path.basename(path), rec)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def stage_summary(args):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"ss2_r[0-9][0-9][0-9]{args.suffix}.json")))]
    recs = [x for x in recs if x.get("rows")]
    print(f"{len(recs)} runs")
    if not recs:
        return
    Rs = [x["radius"]["R"] for x in recs if "R" in x.get("radius", {})]
    Rb = [x["radius"]["R_bonferroni"] for x in recs if "R" in x.get("radius", {})]
    print(f"radius (c), joint: median {np.median(Rs):.2f} (range {min(Rs):.2f} to {max(Rs):.2f}); "
          f"Bonferroni would be {np.median(Rb):.2f}")
    by = {}
    for x in recs:
        rows = {(row["kind"], row["param"]): row for row in x["rows"]}
        extra = glob.glob(os.path.join(OUT_DIR, f"ss2_base_r{x['run']:03d}{args.suffix}.json"))
        extra += glob.glob(os.path.join(OUT_DIR, f"ss2_wrap_r{x['run']:03d}{args.suffix}_P*_tl*.json"))
        for q in extra:
            e = json.load(open(q))
            tag = f"wrapper P{e['P']} {e['time_limit']:g}s" if "P" in e else None
            for row in e["rows"]:
                rows[(tag or row["kind"], row["param"])] = row
        nom = rows.get(("nominal", 0.0))
        for key, row in rows.items():
            d = by.setdefault(key, {"n": 0, "presc": [], "truth": [], "clean": [], "loss": [], "time": []})
            d["n"] += 1
            d["presc"].append(row["prescribed"])
            d["time"].append(row["time_s"])
            if row["prescribed"]:
                d["truth"].append(row["truth_ok"])
                d["clean"].append(row["clean_ok"])
                if nom and nom["prescribed"]:
                    d["loss"].append(row["obj"] - nom["obj"])
    # the objective is minimized and equals minus the predicted survival (months), so
    # "objective - nominal" is the predicted survival given up against the nominal
    print("method param | runs | prescribed | joint truth | joint clean | survival lost vs nominal (months) | time median")
    for key in sorted(by, key=lambda k: (k[0], k[1])):
        d = by[key]
        print(f"{key[0]:8s} {key[1]:5g} | {d['n']:3d} | {np.mean(d['presc']):.2f} | "
              f"{np.mean(d['truth']) if d['truth'] else float('nan'):.2f} | "
              f"{np.mean(d['clean']) if d['clean'] else float('nan'):.2f} | "
              f"{np.mean(d['loss']) if d['loss'] else float('nan'):+.3f} | {np.median(d['time']):.0f}s")
    for sc in sorted({row["param"] for x in recs for row in x["rows"] if row["kind"] == "focp"}, reverse=True):
        fo = [row for x in recs for row in x["rows"] if row["kind"] == "focp" and row["param"] == sc]
        print(f"FO-CP s = {sc:g}: converged {np.mean([r_.get('converged', False) for r_ in fo]):.2f}, iterations "
              f"median {np.median([r_.get('iters', 0) for r_ in fo]):.0f}, abstained "
              f"{np.mean([r_.get('abstained', False) for r_ in fo]):.2f}")
    # the certified fallback (plan, "Infeasibility on chemotherapy", layer 2) on the grid:
    # per run, the largest s at which FO-CP prescribes, and its level eps_hat = P(W > s R)
    # from the run's own joint draws W_i = max_k W_ik
    print("run | largest s certified (prescribed and converged) | eps_hat at it | truth_ok | clean_ok")
    for x in recs:
        rad = x.get("radius", {})
        if "R" not in rad:
            continue
        Wj = np.max(np.array([rad["W"][t] for t in TOX]), axis=0)
        fo = sorted([row for row in x["rows"] if row["kind"] == "focp" and row["prescribed"] and row.get("converged")],
                    key=lambda row: -row["param"])
        if fo:
            top = fo[0]
            print(f"{x['run']} | {top['param']:g} | {np.mean(Wj > top['param'] * rad['R']):.2f} | "
                  f"{top['truth_ok']} | {top['clean_ok']}")
        else:
            print(f"{x['run']} | none | - | - | -")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "cv", "run", "base", "wrapper", "summary"], required=True)
    ap.add_argument("--arch", default="10x5")
    ap.add_argument("--outcome", choices=TOX, default=None)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--lam-rel", type=float, default=None)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--r-scale", type=float, default=1.0, help="run: FO-CP at s x radius (c); s != 1 skips the baselines")
    ap.add_argument("--attack-starts", type=int, default=5)
    ap.add_argument("--attack-steps", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--wrap-p", type=int, default=20)
    ap.add_argument("--wrap-alphas", type=float, nargs="*", default=[0.0, 0.1, 0.2])
    ap.add_argument("--time-limit", type=float, default=3600.0, help="wrapper: Gurobi limit, seconds")
    args = ap.parse_args()
    {"screen": stage_screen, "cv": stage_cv, "run": stage_run, "base": stage_base, "wrapper": stage_wrapper,
     "summary": stage_summary}[args.stage](args)
