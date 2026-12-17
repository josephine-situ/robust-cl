"""WFP palatable diet as a semi-synthetic REGRESSION instance (paper_plan.md, E3),
on Ovalle et al.'s design, with the RC on tree surrogates and FO-CP on the network.

A probe for Paper A: it imports no runner and writes only under
results/paper_a/prelim/. Data in data/wfp/ (SOURCE.md; gitignored, copied to the
cluster by hand).

INSTANCE (the diet problem of OptiCL's notebook and of Ovalle et al.'s
classification.py):
    x_k, 25 commodities in units of 100 g per person per day, within the
    training data's bounds; salt 0.05 and sugar 0.2 fixed
    min c'x  s.t.  sum_k nutval_kl x_k >= req_l (12 nutrients),
                   learned palatability >= T = 0.5
TRUTH: the palatability function recovered exactly from the public labels
(SOURCE.md). The true optimum is an SOCP, solved per cost vector as the reference.

DESIGN (Ovalle et al.'s classification.py, 2026-11-28), except where noted:
    split      the 5,000 rows shuffled (their shuffle is unseeded; ours seed 0),
               half set aside ("unseen", unused), the other 2,500 ("rest") split
               92/8 into 2,300 train and 200 calibration (train_test_split,
               random_state 42, as theirs)
    models     nominal, RC and FO-CP models on the 2,500 rest rows (their MICL's
               rows); C-MICL and split conformal: h on the 2,300, calibrated on
               the 200 (their C-MICL's rows)
    bounds     min and max of the rest rows per commodity (their ensembles'; their
               C-MICL uses the 2,300's, nearly identical); no trust region
    costs      their 100 vectors exactly: np.random.seed(0), then per run
               uniform(0.1, 4) per commodity, rounded to 0.01
    OURS       regression on the exact h (theirs: 4-class classification judged by
               a fitted MLP oracle), and labels h(x) + N(0, SIGMA^2) redrawn per
               run (theirs: noise-free)

Stages:
    --stage trees  Ovalle et al.'s RF / GBM / LinearDT as in probe_rc_trees.py
                   (linear maps of the labels for fixed splits): nominal, the RC at
                   Theorem 1's simulated radius and on a grid, margins, C-MICL with
                   the family's h, split conformal at alpha 0.1
    --stage cv     the network's L2 penalty by 5-fold CV on one noisy draw, one
                   alpha per call (as probe_focp's cv_alpha)
    --stage focp   the (32, 32) network trained end to end: radius (c), the FO-CP
                   loop (multistart separation, tau = 0.05 sigma, cap 20), a light a
                   posteriori attack, and on the same theta0: nominal, margins,
                   C-MICL with the network as h, split conformal at alpha 0.1

    python experiments/probe_wfp.py --stage trees --family rf --first 0 --n-redraws 10
    python experiments/probe_wfp.py --stage cv --alpha 1
    python experiments/probe_wfp.py --stage focp --redraw 0
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_rc_trees import (OVALLE, SCREEN_COSTS, SCREEN_LIMIT, SIZE_GRID,  # noqa: E402
                            TreeMap, admissible_configs, build_map, check_map, cv_trees,
                            fit_family, load_params, screen_sizes, sim_radius)
from src.methods.cmicl import conformal_quantile  # noqa: E402

OUT_DIR = os.path.join("results", "paper_a", "prelim")
DATA = os.path.join("data", "wfp")
T_PAL = 0.5
SIGMA = 0.05
TIME_LIMIT = 120
RC_GRID = [0.5, 0.75, 1.0, 1.25, 1.5]
MARGINS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2]
CONF_ALPHAS = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02]
CV_ALPHAS = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0]

GROUPS = {
    "cereals": (["Bulgur", "Maize", "Maize meal", "Rice", "Sorghum", "Wheat", "Wheat flour"], 400.0, 1.0),
    "pulses": (["Beans", "Lentils", "Chickpeas", "Dates"], 65.0, 5.7),
    "oil": (["Oil"], 27.0, 16.6),
    "mixed": (["CSB", "WSB", "Soya-fortified bulgur wheat", "Soya-fortified maize meal",
               "Soya-fortified sorghum grits", "Soya-fortified wheat flour"], 45.0, 4.4),
    "mfd": (["Cheese", "Fish", "Meat", "DSM", "Milk"], 30.0, 6.6),
}
H_A, H_B = 1.19314169, 0.0026836779


class WFP:
    def __init__(self):
        from sklearn.model_selection import train_test_split
        df = pd.read_csv(os.path.join(DATA, "WFP_dataset.csv"))
        self.foods = [c for c in df.columns if c != "label"]
        self.X_all = df[self.foods].to_numpy(float)
        self.label = df["label"].to_numpy(float)
        nv = pd.read_csv(os.path.join(DATA, "nutr_val.csv")).set_index("Food")
        assert set(nv.index) == set(self.foods), "nutrient table and dataset name different foods"
        self.nutval = nv.loc[self.foods].to_numpy(float)          # 25 x 12, per 100 g
        self.req = pd.read_csv(os.path.join(DATA, "nutr_req.csv"))[nv.columns].to_numpy(float)[0]
        fc = pd.read_csv(os.path.join(DATA, "FoodCost.csv")).set_index("Supplier")
        self.cost_order = list(fc.columns)
        self.d = len(self.foods)
        self.G = np.zeros((len(GROUPS), self.d))                   # group sums, in grams
        self.opt, self.gam = np.zeros(len(GROUPS)), np.zeros(len(GROUPS))
        for i, (foods, o, g) in enumerate(GROUPS.values()):
            for f in foods:
                self.G[i, self.foods.index(f)] = 100.0
            self.opt[i], self.gam[i] = o, g
        err = np.abs(self.truth(self.X_all) - self.label).max()
        assert err < 1e-5, f"recovered palatability misses the public labels by {err:.1e}"
        # Ovalle et al.'s split, on a seeded shuffle
        order = np.random.default_rng(0).permutation(len(df))
        _, self.rest = train_test_split(order, test_size=0.5, random_state=42)
        self.train, self.cal = train_test_split(self.rest, test_size=0.08, random_state=42)
        Xr = self.X_all[self.rest]
        self.lb, self.ub = Xr.min(axis=0), Xr.max(axis=0)
        self.fixed = self.lb == self.ub                            # salt, sugar
        self.ub_s = np.where(self.fixed, self.lb + 1.0, self.ub)   # scaling bounds for the network

    def truth(self, X):
        X = np.atleast_2d(X)
        D = np.linalg.norm(self.gam * (X @ self.G.T - self.opt), axis=1)
        return H_A - H_B * D

    def costs(self, n):
        rs = np.random.RandomState(0)                              # their np.random.seed(0)
        out = []
        for _ in range(n):
            v = dict(zip(self.cost_order, rs.uniform(0.1, 4, size=len(self.cost_order)).round(2)))
            out.append(np.array([v[f] for f in self.foods]))
        return np.array(out)

    def domain_sample(self, n, seed=0):
        """Uniform points in the bounds that meet the nutrient requirements."""
        rng = np.random.default_rng(seed)
        out, have = [], 0
        while have < n:
            Z = self.lb + (self.ub - self.lb) * rng.random((4 * n, self.d))
            Z = Z[(Z @ self.nutval >= self.req).all(axis=1)]
            out.append(Z)
            have += len(Z)
        return np.vstack(out)[:n]

    def master(self, hull=None):
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = TIME_LIMIT
        if os.environ.get("GRB_THREADS"):
            m.Params.Threads = int(os.environ["GRB_THREADS"])
        x = [m.addVar(lb=self.lb[j], ub=self.ub[j]) for j in range(self.d)]
        for l in range(len(self.req)):
            m.addConstr(gp.quicksum(float(self.nutval[j, l]) * x[j] for j in range(self.d)) >= self.req[l])
        if hull is not None:
            lam = m.addVars(len(hull), lb=0.0)
            m.addConstr(lam.sum() == 1)
            for j in range(self.d):
                if not self.fixed[j]:
                    m.addConstr(x[j] == gp.quicksum(float(hull[i, j]) * lam[i]
                                                    for i in range(len(hull)) if hull[i, j] != 0))
        return m, x

    def u_of(self, x):
        """The network's scaled inputs as expressions in x (in [-1, 1] on the bounds)."""
        return [2.0 * (x[j] - self.lb[j]) / (self.ub_s[j] - self.lb[j]) - 1.0 for j in range(self.d)]

    def solve(self, m, x, cost):
        m.setObjective(gp.quicksum(float(cost[j]) * x[j] for j in range(self.d)), GRB.MINIMIZE)
        t0 = time.time()
        m.optimize()
        out = {"status": int(m.Status), "time_s": time.time() - t0, "x": None}
        if m.SolCount > 0:
            out["x"] = np.clip(np.array([v.X for v in x]), self.lb, self.ub)
            if m.IsMIP:
                out["mip_gap"] = float(m.MIPGap)
        return out

    def true_opt(self, cost):
        m, x = self.master()
        r = (H_A - T_PAL) / H_B
        v = m.addVars(len(GROUPS), lb=-GRB.INFINITY)
        for i in range(len(GROUPS)):
            m.addConstr(v[i] == self.gam[i] * (gp.quicksum(float(self.G[i, j]) * x[j]
                                                           for j in range(self.d)) - self.opt[i]))
        m.addConstr(gp.quicksum(v[i] * v[i] for i in range(len(GROUPS))) <= r * r)
        res = self.solve(m, x, cost)
        return {"obj": float(cost @ res["x"]) if res["x"] is not None else None,
                "status": res["status"],
                "truth": float(self.truth(res["x"])[0]) if res["x"] is not None else None}


def labels(w, rows, seed, k):
    """Noisy labels for redraw k on the rest rows (one stream over all 5,000)."""
    ystar = w.truth(w.X_all)
    yb = ystar + SIGMA * np.random.default_rng([seed, k]).standard_normal(len(ystar))
    return yb[rows], ystar[rows]


class Recorder:
    def __init__(self, tag, header):
        self.tag, self.path = tag, os.path.join(OUT_DIR, tag + ".json")
        self.out = json.load(open(self.path)) if os.path.exists(self.path) else {"runs": {}}
        self.out.update(header)

    def run(self, k):
        return self.out["runs"].setdefault(str(k), {"rows": []})

    def save(self):
        _save(self.tag + ".json", self.out)


def rows_adder(rec, store, judge, k):
    done = {(r["kind"], r["param"]) for r in rec["rows"]}

    def add(kind, param, res, **extra):
        row = {"kind": kind, "param": param, "status": res["status"], "time_s": res["time_s"],
               "obj": float("nan"), "mip_gap": res.get("mip_gap")}
        if res["x"] is not None:
            row.update(judge(res["x"]))
        row.update(extra)
        rec["rows"].append(row)
        done.add((kind, param))
        store.save()
    return done, add


# --------------------------------------------------------------------------
# Trees
# --------------------------------------------------------------------------
def stage_trees(args):
    from probe_focp import width_net
    w = WFP()
    X = w.X_all[w.rest]
    n = len(X)
    last = args.first + args.n_redraws
    costs = w.costs(last)
    Xs = np.vstack([X, w.domain_sample(args.n_sample)])
    hull = X if args.trust_region else None
    params = OVALLE[args.family] if args.hp == "ovalle" else load_params(f"wfp_trees_hpcv_{args.family}_{args.variant}.json")
    hp_tag = "_cv" if args.hp == "cv" else ""
    st = Recorder(f"wfp_{args.family}_{args.variant}{'_tr' if args.trust_region else ''}{hp_tag}_{args.first:03d}",
                  dict(family=args.family, variant=args.variant, sigma=SIGMA, T=T_PAL, n_rows=n,
                       design="ovalle", trust_region=bool(args.trust_region), hp=args.hp, params=params))
    pos = {r: i for i, r in enumerate(w.rest)}
    tr_i, cal_i = np.array([pos[r] for r in w.train]), np.array([pos[r] for r in w.cal])
    for k in range(args.first, last):
        rec = st.run(k)
        if rec.get("done"):
            continue
        ybar, ystar = labels(w, w.rest, args.seed, k)
        cost = costs[k]
        t0 = time.time()
        tm = build_map(args.family, args.variant, X, ybar, args.seed, k, params=params)
        if args.variant == "standard":
            rec["map_check"] = check_map(tm, X, ybar)
        yR, ysR = ybar[tm.rows], ystar[tm.rows]
        if "R" not in rec:
            rec["R"], rec["n_cells"] = sim_radius(tm, Xs, args.seed, k, args.n_draws, args.eps)
        if "true_opt" not in rec:
            rec["true_opt"] = w.true_opt(cost)
        R = rec["R"]

        def judge(xx):
            return {"x": xx.tolist(), "obj": float(cost @ xx), "h": float(tm.predict(xx, yR)[0]),
                    "clean": float(tm.predict(xx, ysR)[0]), "truth": float(w.truth(xx)[0])}
        done, add = rows_adder(rec, st, judge, k)

        def solve_tree(tmap, yy, shift=0.0, g=0.0, prefix="h", extra=None):
            m, x = w.master(hull)
            f, t = tmap.embed(m, x, w.lb, w.ub, yy, need_norm=g > 0, prefix=prefix)
            lhs = f - g * R * SIGMA * t if g > 0 else f
            if extra is not None:
                lhs = extra(m, x, lhs)
            m.addConstr(lhs >= T_PAL + shift)
            return w.solve(m, x, cost)

        if ("nominal", 0.0) not in done:
            add("nominal", 0.0, solve_tree(tm, yR))
        for g in RC_GRID:
            if ("rc", g) not in done:
                add("rc", g, solve_tree(tm, yR, g=g), R=R)
        for mg in MARGINS:
            if ("margin", mg) not in done:
                add("margin", mg, solve_tree(tm, yR, shift=mg))
        if args.variant == "standard":
            Xt, yt = X[tr_i], ybar[tr_i]
            hmap = TreeMap(args.family, fit_family(args.family, Xt, yt, args.seed, params), X[tr_i], np.arange(len(tr_i)))
            r_cal = np.abs(ybar[cal_i] - hmap.predict(X[cal_i], yt))
            resid = np.abs(yt - hmap.predict(Xt, yt))
            um, th_u = width_net(Xt, resid, w.lb, w.ub_s, seed=k)
            u_cal = um.predict(X[cal_i], th_u)
            with np.errstate(divide="ignore", invalid="ignore"):
                scores = np.where(np.isnan(r_cal / u_cal), np.inf, r_cal / u_cal)
            for a in CONF_ALPHAS:
                if ("cmicl", a) in done:
                    continue
                q = conformal_quantile(scores, a)

                def with_u(m, x, lhs, q=q):
                    ue = um.gurobi_out(m, w.u_of(x), th_u)
                    m.addConstr(ue >= 0.0)
                    return lhs - q * ue
                res = (solve_tree(hmap, yt, prefix="c", extra=with_u) if np.isfinite(q)
                       else {"status": -1, "time_s": 0.0, "x": None})
                ux = float(um.predict(res["x"][None], th_u)[0]) if res["x"] is not None else None
                add("cmicl", a, res, q=q, u_at_x=ux)
            if ("conformal", 0.1) not in done:
                q = conformal_quantile(r_cal, 0.1)
                add("conformal", 0.1, solve_tree(hmap, yt, shift=q, prefix="c"), q=q)
        rec.update(done=True, fit_s=time.time() - t0)
        st.save()
        _report(st.tag, k, rec)


def stage_tree_screen(args):
    """The trees' MIO screen (probe_rc_trees.screen_sizes) on the pilot draw:
    the nominal problem on the first SCREEN_COSTS cost vectors."""
    w = WFP()
    X = w.X_all[w.rest]
    y, _ = labels(w, w.rest, 1, 9999)
    costs = w.costs(SCREEN_COSTS)

    def fit_map(p):
        return TreeMap(args.family, fit_family(args.family, X, y, args.seed, p), X, np.arange(len(X)))

    def solve(tm, j):
        m, x = w.master()
        m.Params.TimeLimit = SCREEN_LIMIT
        f, _ = tm.embed(m, x, w.lb, w.ub, y[tm.rows], need_norm=False)
        m.addConstr(f >= T_PAL)
        return w.solve(m, x, costs[j])
    for d in args.depths or SIZE_GRID[args.family]["max_depth"]:
        screen_sizes(args.family, d, fit_map, solve, f"wfp_trees_screen_{args.family}_d{d}.json")


def stage_tree_cv(args):
    """The trees' hyperparameters by 5-fold CV on the network's CV draw, over
    the sizes that pass the screen; --stage trees --hp cv uses the choice."""
    w = WFP()
    X = w.X_all[w.rest]
    y, _ = labels(w, w.rest, 1, 9999)
    cv_trees(args.family, args.variant, X, y, args.seed, f"wfp_trees_hpcv_{args.family}_{args.variant}.json",
             admissible_configs(args.family, f"wfp_trees_screen_{args.family}"))


# --------------------------------------------------------------------------
# The network: CV, FO-CP and its baselines
# --------------------------------------------------------------------------
def stage_cv(args):
    from probe_focp import MLPModel
    w = WFP()
    X = w.X_all[w.rest]
    y, _ = labels(w, w.rest, 1, 9999)                 # one fixed draw for the choice
    folds = np.array_split(np.random.default_rng(2026).permutation(len(X)), 5)
    mse = []
    for f, te in enumerate(folds):
        trn = np.setdiff1d(np.arange(len(X)), te)
        m = MLPModel(X[trn], w.lb, w.ub_s, y[trn], alpha=args.alpha)
        th, info = m.cold_fit(y[trn], seed=f)
        mse.append(float(np.mean((m.predict(X[te], th) - y[te]) ** 2)))
        print(f"alpha {args.alpha:g} fold {f}: MSE {mse[-1]:.5f} ({info['time']:.0f}s)", flush=True)
    _save(f"wfp_cv_a{args.alpha:g}.json", {"alpha": args.alpha, "cv_mse": float(np.mean(mse)),
                                            "fold_mse": mse, "sigma2": SIGMA ** 2})


def stage_net_screen(args):
    """The network architecture's MIO screen (probe_focp.screen_net) on the pilot
    draw: the nominal problem, first SCREEN_COSTS costs."""
    from probe_focp import MLPModel, arch_tag, parse_arch, screen_net
    w = WFP()
    X = w.X_all[w.rest]
    y, _ = labels(w, w.rest, 1, 9999)
    costs = w.costs(SCREEN_COSTS)

    def make_model(hidden, alpha):
        return MLPModel(X, w.lb, w.ub_s, y, alpha=alpha, hidden=hidden)

    def solve(model, theta, j):
        m, x = w.master()
        m.Params.TimeLimit = SCREEN_LIMIT
        m.addConstr(model.gurobi_out(m, w.u_of(x), theta) >= T_PAL)
        return w.solve(m, x, costs[j])
    hidden = parse_arch(args.arch)
    screen_net(hidden, make_model, y, solve, f"wfp_net_screen_{arch_tag(hidden)}.json")


def stage_net_cv(args):
    """Architecture x alpha by 5-fold CV on the pilot draw (stage_cv's folds and
    seeds), for an architecture that passed the screen."""
    from probe_focp import MLPModel, arch_tag, cv_net, parse_arch
    w = WFP()
    X = w.X_all[w.rest]
    y, _ = labels(w, w.rest, 1, 9999)
    hidden = parse_arch(args.arch)
    sp = os.path.join(OUT_DIR, f"wfp_net_screen_{arch_tag(hidden)}.json")
    if not (os.path.exists(sp) and json.load(open(sp))["ok"]):
        print(f"{arch_tag(hidden)} did not pass the MIO screen (or has not run): no CV")
        return

    def make_model(h, a, Xt, yt):
        return MLPModel(Xt, w.lb, w.ub_s, yt, alpha=a, hidden=h)
    cv_net(hidden, make_model, X, y, CV_ALPHAS, f"wfp_net_cv_{arch_tag(hidden)}.json")


def chosen_alpha_wfp():
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(OUT_DIR, "wfp_cv_a*.json"))]
    if len(rows) < len(CV_ALPHAS):
        raise SystemExit(f"run --stage cv for every alpha in {CV_ALPHAS} first ({len(rows)} done)")
    return min(rows, key=lambda r: r["cv_mse"])["alpha"]


def stage_focp(args):
    import torch
    from probe_focp import MLPModel, Sensitivity, arch_tag, ascend, chosen_net, sigma_hat_for, width_net
    from probe_rc_ridge import NET_HIDDEN
    torch.set_num_threads(args.threads)
    w = WFP()
    if args.net == "cv":    # architecture and alpha by the MIO screen + CV (wfp_net_*)
        hidden, alpha, _ = chosen_net("wfp_net")
        sfx = f"_{arch_tag(hidden)}"
    else:                   # (32, 32), alpha by wfp_cv_a* (the first round; untagged files)
        hidden, alpha, sfx = NET_HIDDEN, chosen_alpha_wfp(), ""
    X = w.X_all[w.rest]
    n = len(X)
    k = args.redraw
    ybar, ystar = labels(w, w.rest, args.seed, k)
    cost = w.costs(k + 1)[k]
    model = MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
    # --sigma-hat (recipe step 1): the METHOD's sigma from 5-fold OOF residuals of the
    # same network; the data keep SIGMA. FO-CP and the nominal only, tags _sh, on the
    # stored theta0 (the fit file is shared, so it must exist).
    sh = bool(getattr(args, "sigma_hat", False))
    # --r-scale s (frontier): FO-CP at s x the stored radius (c) of the base run,
    # true sigma; FO-CP and the nominal only, tags _s<s>, on the stored theta0
    rs = getattr(args, "r_scale", None)
    # --radius-eps e (2026-12-04, a second target level): radius (c) at e read off the
    # base run's stored draws (no new draws); FO-CP and the nominal only, tags _e<e>
    re_ = getattr(args, "radius_eps", None)
    gap = getattr(args, "radius", "plain") == "gap"     # the gap-aware radius (JS, 2026-12-02)
    if rs is not None and sh:
        raise SystemExit("--r-scale and --sigma-hat are separate runs")
    sig_m = (sigma_hat_for(sfx.strip("_") or "32x32", k, alpha, X, w.lb, w.ub_s, ybar, hidden=hidden, prefix="wfp_")
             if sh else SIGMA)
    vsfx = "_sh" if sh else (f"_s{rs:g}" if rs is not None else "")
    if re_ is not None:
        vsfx += f"_e{re_:g}"
    if gap:
        vsfx = "_gap" + vsfx
    # --mip-start (JS, 2026-12-04): the uniform FO-CP protocol, probe_multi's focp() with
    # --budget --inter-limit --mip-start; FO-CP and the nominal only, new files _sb<inter>,
    # rows focpsb<inter> (last master) and focpsb<inter>c (the certified decision)
    proto = bool(getattr(args, "mip_start", False))
    vsfx_src = vsfx
    if proto:
        if not args.budget:
            raise SystemExit("--mip-start is the budgeted protocol: pass --budget 3600")
        vsfx += f"_sb{args.inter_limit:g}"
    vsfx += getattr(args, "suffix", "")       # R4 (2026-12-03): budget reruns write beside the originals
    st = Recorder(f"wfp_focp_r{k}{sfx}_a{alpha:g}" + vsfx,
                  dict(redraw=k, alpha=alpha, hidden=list(hidden), sigma=SIGMA, sigma_method=sig_m,
                       T=T_PAL, n_rows=n, design="ovalle"))
    rec = st.run(k)
    # fits, stored once (the cold fit is not reproducible across nodes)
    fpath = os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz")
    if (sh or rs is not None or gap or re_ is not None or proto) and not os.path.exists(fpath):
        raise SystemExit(f"{fpath} missing: --sigma-hat / --r-scale / --radius gap run on the stored theta0")
    if rs is not None and not gap and "radius" not in rec:      # reuse the base run's radius (c)
        base = json.load(open(os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}.json")))["runs"][str(k)]
        rec["radius"] = {"R": base["radius"]["R"], "from": "base run", "W": []}
    if re_ is not None and "radius" not in rec:
        rb = json.load(open(os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}.json")))["runs"][str(k)]["radius"]
        Wb = np.sort(rb["W"])
        kq = lambda e: min(int(np.ceil((len(Wb) + 1) * (1 - e))), len(Wb))
        assert abs(Wb[kq(args.eps) - 1] - rb["R"]) < 1e-9, "stored draws do not reproduce the base run's R"
        rec["radius"] = {"R": float(Wb[kq(re_) - 1]), "from": "base run draws", "eps": re_, "W": []}
    if proto and not gap and "radius" not in rec:    # the protocol run reuses its original's radius, never redraws
        src = os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}{vsfx_src}.json")
        rs_ = json.load(open(src))["runs"][str(k)].get("radius", {}) if os.path.exists(src) else {}
        if "R" not in rs_:
            raise SystemExit(f"{src}: no stored radius (the protocol run never redraws)")
        rec["radius"] = dict(rs_, **{"from": os.path.basename(src), "W": []})
    sfx_run = getattr(args, "suffix", "")
    if sfx_run and "radius" not in rec:     # a rerun (_b) reuses its original's radius, never redraws
        src = os.path.join(OUT_DIR, st.tag[:-len(sfx_run)] + ".json")
        if os.path.exists(src):
            rs_ = json.load(open(src))["runs"][str(k)].get("radius", {})
            if "R" in rs_:
                rec["radius"] = dict(rs_, **{"from": os.path.basename(src)})
    if os.path.exists(fpath):
        z = np.load(fpath)
        theta0, th_clean = z["theta0"], z["th_clean"]
    else:
        theta0, info0 = model.cold_fit(ybar, seed=k)
        th_clean, _ = model.train(ystar, theta0)
        np.savez(fpath, theta0=theta0, th_clean=th_clean)
        rec["theta0_fit"] = {k_: info0[k_] for k_ in ("nit", "ok", "time")}
    if "true_opt" not in rec:
        rec["true_opt"] = w.true_opt(cost)

    # radius (c): W = max over the domain of [h(x; T(ybar + e')) - h(x; theta0)] / ||s(x)||
    Xs = np.vstack([X, w.domain_sample(args.n_sample)])
    if gap and "radius" not in rec:
        # Gap-aware radius (c) (probe_multi.py has the argument): the base run's
        # draws (seeds [seed, k, 11, i], stored theta0, so W must match the base
        # run's), and W_gap = the max of g / ||s|| over the points whose adverse
        # change a = h(x; T(ybar + e')) - h0 exceeds the slack g = h0 - T >= 0.
        # Shared by the scales of one redraw: wfp_radius_gap_r<k><sfx>_a<alpha>.json.
        gtag = f"wfp_radius_gap_r{k}{sfx}_a{alpha:g}"
        gpath = os.path.join(OUT_DIR, gtag + ".json")
        G = json.load(open(gpath)) if os.path.exists(gpath) else {"W": [], "W_gap": [], "n_hit": []}
        if "R_gap" not in G:
            sens = Sensitivity(model, theta0, ybar)
            snorm = np.concatenate([sig_m * np.linalg.norm(sens.dh_dy(Xs[i:i + 2000], args.lam_rel), axis=0)
                                    for i in range(0, len(Xs), 2000)])
            h0 = model.predict(Xs, theta0)
            g = h0 - T_PAL
            for i in range(len(G["W"]), args.n_draws):
                e = sig_m * np.random.default_rng([args.seed, k, 11, i]).standard_normal(n)
                th, _ = model.train(ybar + e, theta0)
                a = model.predict(Xs, th) - h0
                G["W"].append(float((a / snorm).max()))
                hit = (g >= 0) & (a > g)
                G["W_gap"].append(float((g[hit] / snorm[hit]).max()) if hit.any() else 0.0)
                G["n_hit"].append(int(hit.sum()))
                if (i + 1) % 20 == 0:
                    _save(gtag + ".json", G)
                    print(f"radius_gap: {i + 1}/{args.n_draws} draws", flush=True)
            kk = min(int(np.ceil((args.n_draws + 1) * (1 - args.eps))), args.n_draws)
            G["R"] = float(np.sort(G["W"])[kk - 1])
            G["R_gap"] = float(np.sort(G["W_gap"])[kk - 1])
            bpath = os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}.json")
            if os.path.exists(bpath):
                Wb = json.load(open(bpath))["runs"][str(k)]["radius"]["W"]
                n_ = min(len(Wb), len(G["W"]))
                G["W_match_maxabs"] = float(np.max(np.abs(np.array(Wb[:n_]) - np.array(G["W"][:n_]))))
            _save(gtag + ".json", G)
            print(f"radius_gap r{k}: R {G['R']:.3f}, R_gap {G['R_gap']:.3f}, W vs base max |diff| "
                  f"{G.get('W_match_maxabs', float('nan')):.2e}", flush=True)
        rec["radius"] = {"R": G["R_gap"], "R_plain": G["R"], "from": gtag, "W": []}
        st.save()
    rad = rec.setdefault("radius", {"W": []})
    if "R" not in rad:
        sens = Sensitivity(model, theta0, ybar)
        snorm = np.concatenate([sig_m * np.linalg.norm(sens.dh_dy(Xs[i:i + 2000], args.lam_rel), axis=0)
                                for i in range(0, len(Xs), 2000)])
        h0 = model.predict(Xs, theta0)
        t0 = time.time()
        for i in range(len(rad["W"]), args.n_draws):
            e = sig_m * np.random.default_rng([args.seed, k, 11, i]).standard_normal(n)
            th, _ = model.train(ybar + e, theta0)
            rad["W"].append(float(((model.predict(Xs, th) - h0) / snorm).max()))
            if (i + 1) % 20 == 0:
                st.save()
                print(f"radius: {i + 1}/{args.n_draws} draws, {(time.time() - t0) / 60:.1f} min", flush=True)
        kk = int(np.ceil((args.n_draws + 1) * (1 - args.eps)))
        rad["R"] = float(np.sort(rad["W"])[min(kk, args.n_draws) - 1])
        rad["snorm_median"] = float(np.median(snorm))
        st.save()
    R = rad["R"] * (rs if rs is not None else 1.0)
    tau = 0.05 * sig_m

    def judge(xx):
        return {"x": xx.tolist(), "obj": float(cost @ xx), "h": float(model.predict(xx[None], theta0)[0]),
                "clean": float(model.predict(xx[None], th_clean)[0]), "truth": float(w.truth(xx)[0])}
    done, add = rows_adder(rec, st, judge, k)

    def net_master(shift=0.0, cuts=(), limit=TIME_LIMIT, start=None):
        m, x = w.master()
        m.Params.TimeLimit = limit
        u = w.u_of(x)
        m.addConstr(model.gurobi_out(m, u, theta0) >= T_PAL + shift)
        for th in cuts:
            m.addConstr(model.gurobi_out(m, u, th) >= T_PAL + tau)
        if start is not None:          # a partial MIP start on x (probe_multi's net_master)
            for v_, val in zip(x, start):
                v_.Start = float(val)
        return w.solve(m, x, cost)

    if ("nominal", 0.0) not in done:
        add("nominal", 0.0, net_master())
    for mg in ([] if (sh or rs is not None or gap or re_ is not None or proto) else MARGINS):
        if ("margin", mg) not in done:
            add("margin", mg, net_master(shift=mg))

    # FO-CP loop (multistart separation), checkpointed per iteration
    if args.redo_cmicl:     # drop C-MICL / conformal rows (they used the wrong h before the fix)
        rec["rows"] = [r for r in rec["rows"] if r["kind"] not in ("cmicl", "conformal")]
        rec.pop("done", None)
        done.difference_update({d for d in list(done) if d[0] in ("cmicl", "conformal")})
        st.save()
    pk = f"focpsb{args.inter_limit:g}" if proto else None
    if proto and (pk + "c", 1.0) not in done:
        _focp_protocol(args, rec, st, add, net_master, model, theta0, ybar, sig_m, R, tau, cost, n, k, pk,
                       os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}{vsfx}_cuts.npz"),
                       os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}.json"), re_)
    if ("focp", 1.0) not in done and not proto:
        ck = os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}{vsfx}_cuts.npz")
        loop = rec.setdefault("loop", {"iters": []})
        cuts, zs = [], []
        if os.path.exists(ck) and loop["iters"]:
            z_ = np.load(ck)
            cuts, zs = list(z_["cuts"]), list(z_["zs"])
        rng = np.random.default_rng([args.seed, k, 13])
        t_loop, conv, res = time.time(), False, None
        # budget > 0 (2026-12-02): one wall-clock budget per decision for the loop
        # (masters and separation); each master gets the rest; --max-iter a guard
        used0 = loop["iters"][-1].get("wall", 0.0) if loop["iters"] else 0.0

        def used():
            return used0 + time.time() - t_loop
        while len(loop["iters"]) < args.max_iter and (not args.budget or used() < args.budget):
            res = net_master(cuts=cuts, limit=TIME_LIMIT if not args.budget else max(1.0, args.budget - used()))
            if res["x"] is None:
                break
            x = res["x"]
            starts = [("zero", np.zeros(n))]
            if cuts:
                hs = [float(model.predict(x[None], th)[0]) for th in cuts]
                starts.append(("warm", zs[int(np.argmin(hs))]))
            for j in range(4):
                g = rng.standard_normal(n)
                starts.append((f"random{j}", R * g / np.linalg.norm(g)))
            t1 = time.time()
            best = ascend(model, x, ybar, sig_m, R, theta0, starts, args.lam_rel, max_steps=20)
            worst = float(model.predict(x[None], best["theta"])[0])
            loop["iters"].append({"obj": float(cost @ x), "worst": worst, "master_s": res["time_s"],
                                  "sep_s": time.time() - t1, "status": res["status"], "n_cuts": len(cuts),
                                  "starts": best["starts"], "wall": used()})
            print(f"focp r{k} iter {len(loop['iters'])}: obj {cost @ x:.2f} h "
                  f"{model.predict(x[None], theta0)[0]:.4f} worst {worst:.4f} "
                  f"(sep {time.time() - t1:.0f}s)", flush=True)
            if worst >= T_PAL:
                conv = True
                break
            cuts.append(best["theta"])
            zs.append(best["z"])
            np.savez(ck, cuts=np.array(cuts), zs=np.array(zs))
            st.save()
        if res is not None and res["x"] is not None:
            x = res["x"]
            starts = [("zero", np.zeros(n))] + [
                (f"random{j}", R * g / np.linalg.norm(g))
                for j, g in enumerate(rng.standard_normal((args.attack_starts, n)))]
            att = ascend(model, x, ybar, sig_m, R, theta0, starts, args.lam_rel,
                         max_steps=args.attack_steps, halvings=8)
            a_worst = float(model.predict(x[None], att["theta"])[0])
            res = dict(res, time_s=time.time() - t_loop)
            add("focp", 1.0, res, R=R, iters=len(loop["iters"]), converged=conv, budget=args.budget,
                grb_threads=int(os.environ.get("GRB_THREADS", "1") or 1), radius_eps=re_,
                attack_worst=a_worst, attack_gap=(T_PAL - a_worst) / SIGMA)
        else:
            add("focp", 1.0, {"status": res["status"] if res else -1, "time_s": time.time() - t_loop,
                              "x": None}, R=R, converged=False)

    # C-MICL with the network as h (Ovalle et al.'s 2,300 / 200), split conformal
    pos = {r: i for i, r in enumerate(w.rest)}
    tr_i, cal_i = np.array([pos[r] for r in w.train]), np.array([pos[r] for r in w.cal])
    if not (sh or rs is not None or gap or re_ is not None or proto) and not {("cmicl", a) for a in CONF_ALPHAS} | {("conformal", 0.1)} <= done:
        # the same architecture as FO-CP's (one model per comparison); before
        # 2026-11-28 this used the default (32, 32) and an untagged fit file
        hm = MLPModel(X[tr_i], w.lb, w.ub_s, ybar[tr_i], alpha=alpha, hidden=hidden)
        hpath = os.path.join(OUT_DIR, f"wfp_fits_h80_r{k}{sfx}_a{alpha:g}.npz")
        if os.path.exists(hpath):
            th_h = np.load(hpath)["th_h"]
        else:
            th_h, _ = hm.cold_fit(ybar[tr_i], seed=k)
            np.savez(hpath, th_h=th_h)
        resid = np.abs(ybar[tr_i] - hm.predict(X[tr_i], th_h))
        um, th_u = width_net(X[tr_i], resid, w.lb, w.ub_s, seed=k)
        u_cal = um.predict(X[cal_i], th_u)
        r_cal = np.abs(ybar[cal_i] - hm.predict(X[cal_i], th_h))
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where(np.isnan(r_cal / u_cal), np.inf, r_cal / u_cal)
        for a in CONF_ALPHAS:
            if ("cmicl", a) in done:
                continue
            q = conformal_quantile(scores, a)
            if np.isfinite(q):
                m, x = w.master()
                u = w.u_of(x)
                he, ue = hm.gurobi_out(m, u, th_h), um.gurobi_out(m, u, th_u)
                m.addConstr(he - q * ue >= T_PAL)
                m.addConstr(ue >= 0.0)
                res = w.solve(m, x, cost)
            else:
                res = {"status": -1, "time_s": 0.0, "x": None}
            ux = float(um.predict(res["x"][None], th_u)[0]) if res["x"] is not None else None
            add("cmicl", a, res, q=q, u_at_x=ux)
        if ("conformal", 0.1) not in done:
            q = conformal_quantile(r_cal, 0.1)
            m, x = w.master()
            m.addConstr(hm.gurobi_out(m, w.u_of(x), th_h) >= T_PAL + q)
            add("conformal", 0.1, w.solve(m, x, cost), q=q)
    rec["done"] = True
    st.save()
    _report(st.tag, k, rec)


def _focp_protocol(args, rec, st, add, net_master, model, theta0, ybar, sig_m, R, tau, cost, n, k, kind, ck,
                   base_path, re_):
    """The uniform FO-CP protocol (JS, 2026-12-04) on WFP: probe_multi's focp() with
    --budget --inter-limit --mip-start. One wall-clock budget per decision (masters
    and separation), no round cap; masters before convergence stop at --inter-limit
    seconds with their incumbent (one with no incumbent gets the rest of the
    budget); a certified master that was not proved optimal is solved again with
    the rest of the budget; MIP start: the cheapest decision in hand (the redraw's
    margin decisions and every earlier master's) that meets the nominal constraint
    and every cut. Rows <kind> (the last master's decision) and <kind>c (the
    cheapest decision separation certified at any round, with its master's
    status). Checkpointed per round."""
    from probe_focp import ascend
    from gurobipy import GRB as _GRB
    budget, inter = float(args.budget), float(args.inter_limit)
    loop = rec.setdefault("loop", {"iters": []})
    cuts, zs = [], []
    if os.path.exists(ck) and loop["iters"]:
        z_ = np.load(ck)
        cuts, zs = list(z_["cuts"]), list(z_["zs"])
    rng = np.random.default_rng([args.seed, k, 13, len(loop["iters"])])
    cands = []
    if os.path.exists(base_path):
        cands = [np.array(r["x"]) for r in json.load(open(base_path))["runs"][str(k)]["rows"]
                 if r["kind"] == "margin" and r.get("x") is not None]
    statuses = [i["status"] for i in loop["iters"] if "status" in i]
    n_started, n_masters = 0, 0
    used0 = loop["iters"][-1].get("wall", 0.0) if loop["iters"] else 0.0     # budget used before a preemption
    t_loop, conv, res, final = time.time(), False, None, False

    def used():
        return used0 + time.time() - t_loop

    def best_start():
        best, bv = None, np.inf
        for xx in cands:
            ok = float(model.predict(xx[None], theta0)[0]) >= T_PAL
            ok = ok and all(float(model.predict(xx[None], th)[0]) >= T_PAL + tau for th in cuts)
            if ok and float(cost @ xx) < bv:
                best, bv = xx, float(cost @ xx)
        return best
    while used() < budget:
        stx = best_start()
        n_started += stx is not None
        lim = max(1.0, budget - used()) if final else min(inter, budget - used())
        res = net_master(cuts=cuts, limit=lim, start=stx)
        n_masters += 1
        statuses.append(res["status"])
        if res["x"] is None:
            if not final and res["status"] == _GRB.TIME_LIMIT and used() < budget - 1:
                final = True                                  # no incumbent in `inter`: give it the rest
                continue
            break
        x = res["x"]
        cands.append(x)
        starts = [("zero", np.zeros(n))]
        one = getattr(args, "sep", "multi") == "one"    # review 2026-12-16: the linearized step alone
        if cuts and not one:
            hs = [float(model.predict(x[None], th)[0]) for th in cuts]
            starts.append(("warm", zs[int(np.argmin(hs))]))
        for j in range(0 if one else 4):
            g = rng.standard_normal(n)
            starts.append((f"random{j}", R * g / np.linalg.norm(g)))
        t1 = time.time()
        best = ascend(model, x, ybar, sig_m, R, theta0, starts, args.lam_rel, max_steps=1 if one else 20)
        worst = float(model.predict(x[None], best["theta"])[0])
        it = {"obj": float(cost @ x), "worst": worst, "master_s": res["time_s"], "sep_s": time.time() - t1,
              "status": res["status"], "n_cuts": len(cuts), "starts": best["starts"], "final": final,
              "n_masters": n_masters, "mip_start": stx is not None}
        loop["iters"].append(it)
        print(f"{kind} r{k} iter {len(loop['iters'])}: obj {cost @ x:.3f} h {model.predict(x[None], theta0)[0]:.4f} "
              f"worst {worst:.4f} (master {res['time_s']:.0f}s st {res['status']}{' final' if final else ''}, "
              f"sep {time.time() - t1:.0f}s)", flush=True)
        if worst >= T_PAL:
            it["cert_x"] = x.tolist()        # separation certifies this decision
            it["wall"] = used()
            st.save()
            if res["status"] != _GRB.OPTIMAL and not final and used() < budget - 1:
                final = True                 # certified incumbent: now solve this master properly
                continue
            conv = True
            break
        final = False
        cuts.append(best["theta"])
        zs.append(best["z"])
        it["wall"] = used()
        np.savez(ck, cuts=np.array(cuts), zs=np.array(zs))
        st.save()
    thr = int(os.environ.get("GRB_THREADS", "1") or 1)
    common = dict(R=R, budget=budget, inter=inter, grb_threads=thr, radius_eps=re_, mip_start=True)
    if res is not None and res["x"] is not None:
        add(kind, 1.0, dict(res, time_s=used()), iters=len(loop["iters"]), converged=conv,
            master_statuses=statuses, n_masters=n_masters, n_started=n_started, **common)
    else:
        add(kind, 1.0, {"status": res["status"] if res else -1, "time_s": used(), "x": None},
            iters=len(loop["iters"]), converged=False, master_statuses=statuses, **common)
    cert = [i for i in loop["iters"] if "cert_x" in i]
    if cert:
        b = min(cert, key=lambda i: i["obj"])
        xc = np.array(b["cert_x"])
        starts = [("zero", np.zeros(n))] + [
            (f"random{j}", R * g / np.linalg.norm(g)) for j, g in enumerate(rng.standard_normal((args.attack_starts, n)))]
        att = ascend(model, xc, ybar, sig_m, R, theta0, starts, args.lam_rel, max_steps=args.attack_steps, halvings=8)
        a_worst = float(model.predict(xc[None], att["theta"])[0])
        add(kind + "c", 1.0, {"status": b["status"], "time_s": used(), "x": xc, "mip_gap": None},
            converged=True, from_round=loop["iters"].index(b) + 1, loop_converged=conv,
            attack_worst=a_worst, attack_gap=(T_PAL - a_worst) / SIGMA, **common)
    else:
        add(kind + "c", 1.0, {"status": -1, "time_s": used(), "x": None}, converged=False,
            loop_converged=conv, **common)


def stage_wrapper(args):
    """W2 (paper_plan.md, "Wrapper reruns"): OptiCL's wrapper on WFP with the
    network FO-CP embeds (the screen + CV choice, wfp_net_*): P = 20 networks
    of that architecture and alpha, each a cold fit on a bootstrap half sample
    of the rest rows, with replacement (Maragno et al., Sec. 4.4.1); at least
    ceil((1 - a) P) of them >= T (indicator constraints; a plain conjunction at
    a = 0), on the same master as FO-CP (no trust region). theta0 and the
    clean-label fit come from stage focp's wfp_fits_*.npz and are never refit;
    the bootstrap fits are stored once. Time limit --time-limit (default
    3600 s), every incumbent logged."""
    import torch
    from probe_focp import WRAP_ALPHAS, WRAP_FRAC, WRAP_P, MLPModel, _incumbent_log, arch_tag, chosen_net
    torch.set_num_threads(args.threads)
    w = WFP()
    hidden, alpha, _ = chosen_net("wfp_net")
    sfx = f"_{arch_tag(hidden)}"
    X = w.X_all[w.rest]
    n = len(X)
    k = args.redraw
    ybar, ystar = labels(w, w.rest, args.seed, k)
    cost = w.costs(k + 1)[k]
    model = MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
    fpath = os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz")
    if not os.path.exists(fpath):
        raise SystemExit(f"{fpath} missing: run --stage focp --net cv first (fits are never refit)")
    z = np.load(fpath)
    theta0, th_clean = z["theta0"], z["th_clean"]
    P = args.wrap_p        # W3: more models (P > 20); the first 20 bootstrap draws are W2's
    boot = [np.random.default_rng([args.seed, k, 3, p]).choice(n, int(round(WRAP_FRAC * n)), replace=True)
            for p in range(P)]
    bms = [MLPModel(X[ix], w.lb, w.ub_s, ybar[ix], alpha=alpha, hidden=hidden) for ix in boot]
    psfx = "" if P == WRAP_P else f"_P{P}"
    bpath = os.path.join(OUT_DIR, f"wfp_wrapfits_r{k}{sfx}_a{alpha:g}{psfx}.npz")
    if os.path.exists(bpath):
        th_b = list(np.load(bpath)["th_b"])
    else:
        t0 = time.time()
        base = os.path.join(OUT_DIR, f"wfp_wrapfits_r{k}{sfx}_a{alpha:g}.npz")
        th_b = list(np.load(base)["th_b"])[:P] if (psfx and os.path.exists(base)) else []
        th_b += [bms[p].cold_fit(ybar[boot[p]], seed=1000 * k + p)[0] for p in range(len(th_b), P)]
        np.savez(bpath, th_b=np.array(th_b))
        print(f"wrapper r{k}: {P} bootstrap fits in {(time.time() - t0) / 60:.1f} min", flush=True)
    tl = float(args.time_limit)
    st = Recorder(f"wfp_wrap_r{k}{sfx}_a{alpha:g}_tl{tl:g}{psfx}",
                  dict(redraw=k, alpha=alpha, hidden=list(hidden), sigma=SIGMA, T=T_PAL, n_rows=n,
                       P=P, boot_frac=WRAP_FRAC, time_limit=tl, design="ovalle"))
    rec = st.run(k)
    done = {r["param"] for r in rec["rows"]}
    for a in (WRAP_ALPHAS if P == WRAP_P else [0.0]):
        if a in done:
            continue
        need = int(np.ceil((1 - a) * P - 1e-9))
        m, x = w.master()
        m.Params.TimeLimit = tl
        u = w.u_of(x)
        zv = m.addVars(P, vtype=GRB.BINARY)
        for p, (bm, th) in enumerate(zip(bms, th_b)):
            if need == P:
                m.addConstr(bm.gurobi_out(m, u, th) >= T_PAL)
            else:
                m.addConstr((zv[p] == 1) >> (bm.gurobi_out(m, u, th) >= T_PAL))
        if need < P:
            m.addConstr(zv.sum() >= need)
        m.setObjective(gp.quicksum(float(cost[j]) * x[j] for j in range(w.d)), GRB.MINIMIZE)
        cb, log = _incumbent_log(m)
        t0 = time.time()
        m.optimize(cb)
        row = {"kind": "wrapper", "param": a, "need": need, "status": int(m.Status),
               "time_s": time.time() - t0, "obj": float("nan"), "incumbents": log,
               "bound": float(m.ObjBound) if m.SolCount > 0 else None,
               "mip_gap": float(m.MIPGap) if m.SolCount > 0 else None}
        if m.SolCount > 0:
            xs = np.clip(np.array([v.X for v in x]), w.lb, w.ub)
            row.update({"x": xs.tolist(), "obj": float(cost @ xs),
                        "h": float(model.predict(xs[None], theta0)[0]),
                        "clean": float(model.predict(xs[None], th_clean)[0]),
                        "truth": float(w.truth(xs)[0]),
                        "held": int(sum(bm.predict(xs[None], th)[0] >= T_PAL - 1e-6
                                        for bm, th in zip(bms, th_b)))})
        rec["rows"].append(row)
        st.save()
        print(f"wfp wrapper r{k} a={a}: status {row['status']} obj {row['obj']:.3f} gap {row['mip_gap']} "
              f"clean {row.get('clean', float('nan')):.4f} truth {row.get('truth', float('nan')):.4f} "
              f"({row['time_s']:.0f}s, {len(log)} incumbents)", flush=True)
    rec["done"] = True
    st.save()


def stage_wrapfix(args):
    """Dead bootstrap fits (2026-11-30, check_dead_fits.py: 39 of 6,930 WFP
    bootstrap networks constant on the training rows). For redraw k: refit every
    dead network of the P = 20 and P = 50 files with the guarded cold_fit (same
    bootstrap sample, same first seed; the P = 50 file's first 20 are the P = 20
    file's, so both get the same refit), and if any was dead move the redraw's
    wrapper results to superseded_dead_theta0/ so stage wrapper reruns them."""
    import shutil
    import torch
    from probe_focp import WRAP_FRAC, MLPModel, arch_tag, chosen_net
    torch.set_num_threads(args.threads)
    w = WFP()
    hidden, alpha, _ = chosen_net("wfp_net")
    sfx = f"_{arch_tag(hidden)}"
    X = w.X_all[w.rest]
    n = len(X)
    k = args.redraw
    ybar, _ = labels(w, w.rest, args.seed, k)
    paths = {P: os.path.join(OUT_DIR, f"wfp_wrapfits_r{k}{sfx}_a{alpha:g}{'' if P == 20 else f'_P{P}'}.npz")
             for P in (20, 50)}
    fits = {P: list(np.load(p)["th_b"]) for P, p in paths.items() if os.path.exists(p)}
    refit, fixed = {}, {}
    for P, th_b in fits.items():
        for p, th in enumerate(th_b):
            ix = np.random.default_rng([args.seed, k, 3, p]).choice(n, int(round(WRAP_FRAC * n)), replace=True)
            bm = MLPModel(X[ix], w.lb, w.ub_s, ybar[ix], alpha=alpha, hidden=hidden)
            if np.ptp(bm.predict_scaled(th)) > 1e-6 * bm.sd:
                continue
            if p not in refit:
                refit[p] = bm.cold_fit(ybar[ix], seed=1000 * k + p)
            th_b[p] = refit[p][0]
            fixed.setdefault(P, []).append(p)
    if not fixed:
        print(f"wrapfix r{k}: no dead bootstrap fits", flush=True)
        return
    dst = os.path.join(OUT_DIR, "superseded_dead_theta0")
    os.makedirs(dst, exist_ok=True)
    for P, idx in fixed.items():
        shutil.copy(paths[P], os.path.join(dst, os.path.basename(paths[P])))
        np.savez(paths[P], th_b=np.array(fits[P]))
        res = os.path.join(OUT_DIR, f"wfp_wrap_r{k}{sfx}_a{alpha:g}_tl3600{'' if P == 20 else f'_P{P}'}.json")
        if os.path.exists(res):
            shutil.move(res, os.path.join(dst, os.path.basename(res)))
    print(f"wrapfix r{k}: refit {fixed} (retries {[refit[p][1]['dead_retries'] for p in refit]})", flush=True)


def stage_conf1(args):
    """One-sided split conformal and C-MICL on WFP (JS, 2026-11-29), with the CV
    network ((10, 5) at alpha 3): h80 from stage focp's stored
    wfp_fits_h80_*.npz (never refit), C-MICL's width net refit as stage focp fits
    it (it was not stored), Ovalle et al.'s train / cal split. For every alpha of
    CONF_ALPHAS: conformal1 / cmicl1 (signed scores h80 - y, (h80 - y) / u;
    probe_focp.one_sided_scores) and, on the SAME u, the published two-sided
    conformal2 / cmicl2, so each one-sided row has an exactly paired two-sided
    one. theta0 and the clean fit from wfp_fits_*.npz. Limit TIME_LIMIT."""
    import torch
    from probe_focp import MLPModel, arch_tag, chosen_net, one_sided_scores, width_net
    torch.set_num_threads(args.threads)
    w = WFP()
    hidden, alpha, _ = chosen_net("wfp_net")
    sfx = f"_{arch_tag(hidden)}"
    X = w.X_all[w.rest]
    k = args.redraw
    ybar, ystar = labels(w, w.rest, args.seed, k)
    cost = w.costs(k + 1)[k]
    model = MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
    fpath = os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz")
    hpath = os.path.join(OUT_DIR, f"wfp_fits_h80_r{k}{sfx}_a{alpha:g}.npz")
    for f in (fpath, hpath):
        if not os.path.exists(f):
            raise SystemExit(f"{f} missing: run --stage focp --net cv first (fits are never refit)")
    z = np.load(fpath)
    theta0, th_clean = z["theta0"], z["th_clean"]
    pos = {r: i for i, r in enumerate(w.rest)}
    tr_i, cal_i = np.array([pos[r] for r in w.train]), np.array([pos[r] for r in w.cal])
    hm = MLPModel(X[tr_i], w.lb, w.ub_s, ybar[tr_i], alpha=alpha, hidden=hidden)
    th_h = np.load(hpath)["th_h"]
    resid = np.abs(ybar[tr_i] - hm.predict(X[tr_i], th_h))
    um, th_u = width_net(X[tr_i], resid, w.lb, w.ub_s, seed=k)
    h_cal, u_cal = hm.predict(X[cal_i], th_h), um.predict(X[cal_i], th_u)
    y_cal = ybar[cal_i]
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.abs(y_cal - h_cal) / u_cal
    scores = {"conformal1": one_sided_scores(h_cal, y_cal), "cmicl1": one_sided_scores(h_cal, y_cal, u_cal),
              "conformal2": np.abs(y_cal - h_cal), "cmicl2": np.where(np.isnan(r2), np.inf, r2)}
    st = Recorder(f"wfp_conf1_r{k}{sfx}_a{alpha:g}",
                  dict(redraw=k, alpha=alpha, hidden=list(hidden), sigma=SIGMA, T=T_PAL,
                       n_cal=int(len(cal_i)), design="ovalle"))
    rec = st.run(k)
    rec["n_neg_u"] = int((u_cal <= 0).sum())
    old = json.load(open(os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}.json")))["runs"][str(k)]
    q_old = {(r["kind"], r["param"]): r["q"] for r in old["rows"] if r["kind"] in ("cmicl", "conformal")}
    rec["pairing_check"] = {"conformal_0.1": [conformal_quantile(scores["conformal2"], 0.1), q_old.get(("conformal", 0.1))],
                            "cmicl_0.1": [conformal_quantile(scores["cmicl2"], 0.1), q_old.get(("cmicl", 0.1))]}

    def judge(xx):
        return {"x": xx.tolist(), "obj": float(cost @ xx), "h": float(model.predict(xx[None], theta0)[0]),
                "clean": float(model.predict(xx[None], th_clean)[0]), "truth": float(w.truth(xx)[0])}
    # compute matching (2026-12-04): rerun the solves that stopped at the 120-s, 1-core
    # limit under --mip-limit on GRB_THREADS cores (probe_focp.redo_limit_hit)
    redo = {}
    if getattr(args, "redo_limit_hit", ""):
        from probe_focp import redo_limit_hit
        redo = redo_limit_hit(rec, set(args.redo_limit_hit.split(",")), TIME_LIMIT, 120.0, 1)
        if redo:
            rec.pop("done", None)
    done, add = rows_adder(rec, st, judge, k)
    for a in CONF_ALPHAS:
        for kind in ("conformal1", "cmicl1", "conformal2", "cmicl2"):
            if (kind, a) in done:
                continue
            q = conformal_quantile(scores[kind], a)
            if (kind, a) in redo:
                # the width net is refit here (it was not stored): the rerun is paired
                # only if it gives the superseded row's quantile
                assert abs(float(q) - float(redo[(kind, a)]["q"])) < 1e-8, \
                    f"redo {kind} {a}: q {q} vs superseded {redo[(kind, a)]['q']}"
            if not np.isfinite(q):
                add(kind, a, {"status": -1, "time_s": 0.0, "x": None}, q=q)
                continue
            m, x = w.master()
            uu = w.u_of(x)
            he = hm.gurobi_out(m, uu, th_h)
            if kind.startswith("conformal"):
                m.addConstr(he >= T_PAL + q)
            else:
                ue = um.gurobi_out(m, uu, th_u)
                m.addConstr(he - q * ue >= T_PAL)
                m.addConstr(ue >= 0.0)
            extra = ({"mip_limit": float(TIME_LIMIT), "threads": int(os.environ.get("GRB_THREADS", "1") or 1),
                      "rerun_of_limit_hit": True} if (kind, a) in redo else {})
            add(kind, a, w.solve(m, x, cost), q=q, **extra)
    rec["done"] = True
    st.save()
    print(f"wfp conf1 r{k}: pairing {rec['pairing_check']}", flush=True)


def _report(tag, k, rec):
    rows = {(r["kind"], r["param"]): r for r in rec["rows"]}
    nom = rows.get(("nominal", 0.0), {})
    main = rows.get(("focp", 1.0)) or rows.get(("rc", 1.0)) or rows.get(("focpsb60c", 1.0)) or {}
    to = rec.get("true_opt", {})
    print(f"{tag} redraw {k}: true opt {to.get('obj', float('nan')):.2f}; nominal obj "
          f"{nom.get('obj', float('nan')):.2f} truth {nom.get('truth', float('nan')):.3f}; "
          f"{main.get('kind', '?')} obj {main.get('obj', float('nan')):.2f} clean "
          f"{main.get('clean', float('nan')):.3f} truth {main.get('truth', float('nan')):.3f}", flush=True)


def _save(name, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name), "w") as fh:
        json.dump(obj, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["trees", "tree_screen", "tree_cv", "cv", "net_screen", "net_cv", "focp", "wrapper", "wrapfix", "conf1"], required=True)
    ap.add_argument("--hp", choices=["ovalle", "cv"], default="ovalle",
                    help="trees: Ovalle et al.'s fixed settings or the tree_cv choice (tags _cv)")
    ap.add_argument("--family", choices=["rf", "gbm", "lineardt"], default="rf")
    ap.add_argument("--variant", choices=["standard", "honest"], default="standard")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n-redraws", type=int, default=10)
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--n-sample", type=int, default=15000)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0, help="cv: the L2 penalty to score")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--lam-rel", type=float, default=None)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--radius", choices=["plain", "gap"], default="plain",
                    help="focp: the gap-aware radius R_gap (tags _gap; FO-CP and the nominal only, stored theta0)")
    ap.add_argument("--suffix", default="", help="focp: appended to the output tag (R4 budget reruns: _b)")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="focp: wall-clock budget per decision, seconds (0: --max-iter rounds of TIME_LIMIT masters)")
    ap.add_argument("--time-limit", type=float, default=3600.0, help="wrapper: Gurobi limit, seconds")
    ap.add_argument("--wrap-p", type=int, default=20, help="wrapper: number of bootstrap models (W3: 50, a = 0 only)")
    ap.add_argument("--r-scale", type=float, default=None,
                    help="focp: radius = s x the base run's radius (c); FO-CP + nominal only, tags _s<s>")
    ap.add_argument("--sigma-hat", action="store_true",
                    help="focp: the method's sigma from 5-fold OOF residuals; FO-CP + nominal only, tags _sh")
    ap.add_argument("--attack-starts", type=int, default=5)
    ap.add_argument("--attack-steps", type=int, default=20)
    ap.add_argument("--trust-region", action="store_true", help="trees: OptiCL's convex hull")
    ap.add_argument("--depths", type=int, nargs="*", default=None, help="tree_screen: these depths only")
    ap.add_argument("--redo-cmicl", action="store_true",
                    help="focp: recompute the C-MICL and conformal rows (and nothing else)")
    ap.add_argument("--net", choices=["fixed", "cv"], default="fixed",
                    help="focp: fixed = (32, 32) at the wfp_cv_a* alpha; cv = screen + CV choice (wfp_net_*)")
    ap.add_argument("--arch", default="32x32", help="net_screen, net_cv: hidden sizes, e.g. 64x64x64")
    ap.add_argument("--redo-limit-hit", default="",
                    help="conf1: comma-separated kinds whose solves stopped at the 120-s, 1-core limit; "
                         "rerun at --mip-limit on GRB_THREADS cores (compute matching)")
    ap.add_argument("--mip-limit", type=float, default=None, help="Gurobi limit for single solves (default 120 s)")
    ap.add_argument("--radius-eps", type=float, default=None,
                    help="focp: radius (c) at this eps from the base run's stored draws (tags _e<eps>)")
    ap.add_argument("--mip-start", action="store_true",
                    help="focp, with --budget: the uniform FO-CP protocol (probe_multi's focp with --mip-start "
                         "--inter-limit); rows focpsb<inter>, focpsb<inter>c in new files _sb<inter>")
    ap.add_argument("--inter-limit", type=float, default=60.0, help="focp, with --mip-start: intermediate master limit")
    ap.add_argument("--sep", choices=["multi", "one"], default="multi",
                    help="focp, with --mip-start: separation by multistart ascent (the method) or the "
                         "linearized step alone (review ablation, 2026-12-16; pair with --suffix _one)")
    args = ap.parse_args()
    if args.mip_limit is not None:
        TIME_LIMIT = args.mip_limit
    {"trees": stage_trees, "tree_screen": stage_tree_screen, "tree_cv": stage_tree_cv, "cv": stage_cv, "net_screen": stage_net_screen, "net_cv": stage_net_cv,
     "focp": stage_focp, "wrapper": stage_wrapper, "wrapfix": stage_wrapfix, "conf1": stage_conf1}[args.stage](args)
