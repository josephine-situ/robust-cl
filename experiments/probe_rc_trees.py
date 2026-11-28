"""The RC on Ovalle et al.'s tree surrogates (SS1, both arms), beside its baselines.

A probe for Paper A: it imports no runner and writes only under
results/paper_a/prelim/. Same SS1 redraws, noise stream, cost vectors and judges
as probe_focp.py's F2 (redraw k uses Ovalle et al.'s cost vector k).

Families. --hp cv (the default to report): hyperparameters chosen by 5-fold CV
(--stage screen, then --stage cv; SIZE_GRID, OTHER_GRID). --hp ovalle: Ovalle et al.'s fixed settings, "as published"
(src/methods/cmicl.py, DIFFERENCES #2):
    lineardt  linear-tree's LinearTreeRegressor(LinearRegression), depth 5,
              min_samples_split 10, max_bins 40 (other settings: the package's)
    rf        RandomForestRegressor, 15 trees, depth 5, min_samples_split 3,
              max_features 0.6
    gbm       GradientBoostingRegressor, 15 trees, learning rate 0.2, depth 5,
              min_samples_split 5, max_features 0.6
Trees are fit on the physical inputs (they are invariant to Ovalle et al.'s /100
scaling up to tie-breaking).

WHY THE RC APPLIES. With its splits fixed, each family predicts LINEARLY in the
labels it is fitted to, f(x) = s(x)'y:
    rf        leaf value = (bootstrap-weighted) mean of the leaf's labels; the
              forest averages its trees
    gbm       init = mean label; stage t's leaf value = mean residual in the leaf,
              and the residuals y - F_{t-1} are linear in y (squared loss)
    lineardt  leaf prediction = [1, x]'beta_l, beta_l the leaf's least squares
The maps are rebuilt here and checked against the library's own predictions.

Split variants:
    standard  splits and leaves fitted to the same noisy labels (as practitioners
              fit them); Theorem 1 ignores the splits' dependence on the noise,
              as for the network's standard fit (R3)
    honest    splits fitted on a random half A, leaves refitted on the other
              half B (Theorem 1 holds exactly given the splits)

Per (family, variant, arm, redraw):
    nominal      f(x) >= 50
    rc g         f(x) - g R sigma ||s(x)|| >= 50, R = Theorem 1's simulated radius
                 (enumeration, radius_c's noise stream, N = 200, eps = 0.1;
                 understated where small cells are missed), g in RC_GRID
    margin m     f(x) >= 50 + m over probe_rc_ridge's frontier grid
    cmicl a      (standard only) Ovalle et al.'s C-MICL with this family's h on
                 a random 80% and the config's width net u: h - q u >= 50, u >= 0
    conformal    (standard only) split conformal at alpha = 0.1 (as prescribed)
Judged against the clean-label model (the same splits, leaves refitted on the
noise-free labels y*) and the arm's truth.

    python experiments/probe_rc_trees.py --family rf --variant standard --arm ode --first 0 --n-redraws 10
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_rc_ridge import (CAL_FRAC, CONF_ALPHAS, FRONTIER_MARGIN, OUT_DIR,  # noqa: E402
                            cost_vectors, domain_sample, setup)
from probe_focp import (MLPModel, _master, _solve, arm_truth, width_net)  # noqa: E402
from src.data.dma_mr import PRODUCT_FLOOR  # noqa: E402
from src.methods.cmicl import conformal_quantile  # noqa: E402
from src.models.embed import SPLIT_EPS, _embed_leaves  # noqa: E402

RC_GRID = [0.5, 0.75, 1.0, 1.25, 1.5]
LDT_EPS = 1e-6        # band on each side of a LinearDT split, relative to the span


# --------------------------------------------------------------------------
# Split edges that survive the libraries' float32 routing
# --------------------------------------------------------------------------
# sklearn and linear-tree cast x to float32 and send float32(x) <= thr left. The
# shared embedding (src/models/embed.py) bands each split by +/- SPLIT_EPS = 1e-5,
# sized for scaled features; the reactor's trees split on raw inputs (450-1500 K,
# pressures to 1350), where float32's spacing is ~6e-5, so the MIP's x = thr + 1e-5
# rounds back onto thr and the library routes it LEFT. Measured 2026-11-28: 40-60%
# of RF and GBM nominal solutions (Ovalle et al.'s settings) misrouted in 1-3 trees,
# up to 5 units of product below the floor. So the right edge is at least the first
# float32 above thr, and the left edge at most the last float32 at or below thr.
# Second, SPLIT_EPS is in SCALED units (embed.py's note): the reactor master's
# variables are u in [-1, 1] with x = lb + (ub - lb)(u + 1)/2, and Gurobi's 1e-6
# tolerance on u is up to 5e-4 in x (one residual case: x one float32 step,
# 6e-5, inside the excluded band). So the band is SPLIT_EPS times the half-span
# of the feature, about 5e-3 on the reactor's temperatures.
def _f32_above(thr):
    r = np.float32(thr)
    if float(r) <= thr:
        r = np.nextafter(r, np.float32(np.inf))
    return float(r)


def _f32_at_or_below(thr):
    v = np.float32(thr)
    if float(v) > thr:
        v = np.nextafter(v, np.float32(-np.inf))
    return float(v)


def _tree_leaves(tr, half_span):
    """Leaf boxes of an sklearn tree, as src.models.embed._extract_tree_structure
    (no data clamp) but with float32-safe split edges and a band of SPLIT_EPS in
    scaled units (half_span: (ub - lb) / 2 per feature)."""
    band = SPLIT_EPS * np.maximum(np.asarray(half_span, float), 1.0)
    t = tr.tree_
    leaves = []

    def rec(node, lo, hi):
        if t.children_left[node] == t.children_right[node]:
            leaves.append({"id": node, "value": t.value[node].flatten()[0],
                           "bounds_lower": lo.copy(), "bounds_upper": hi.copy()})
            return
        f, thr = t.feature[node], float(t.threshold[node])
        hl = hi.copy()
        hl[f] = min(hl[f], thr - band[f], _f32_at_or_below(thr))
        rec(t.children_left[node], lo, hl)
        lr = lo.copy()
        lr[f] = max(lr[f], thr + band[f], _f32_above(thr))
        rec(t.children_right[node], lr, hi)

    rec(0, np.full(t.n_features, -np.inf), np.full(t.n_features, np.inf))
    return leaves


# --------------------------------------------------------------------------
# Fitting, with the label map rebuilt for fixed splits
# --------------------------------------------------------------------------
def _lineartree():
    """linear-tree 0.3.5 calls BaseEstimator._validate_data (removed in sklearn
    1.6) with force_all_finite (renamed ensure_all_finite): route both."""
    import lineartree
    from sklearn.utils.validation import validate_data

    def _vd(self, *a, **k):
        if "force_all_finite" in k:
            k["ensure_all_finite"] = k.pop("force_all_finite")
        return validate_data(self, *a, **k)
    lineartree.LinearTreeRegressor._validate_data = _vd
    return lineartree.LinearTreeRegressor


OVALLE = {      # Ovalle et al.'s fixed settings ("as published"; --hp ovalle)
    "rf": dict(n_estimators=15, max_depth=5, min_samples_split=3, max_features=0.6),
    "gbm": dict(n_estimators=15, learning_rate=0.2, max_depth=5, min_samples_split=5,
                max_features=0.6),
    "lineardt": dict(max_depth=5, min_samples_split=10, max_bins=40),
}
# --hp cv: what a practitioner would do. The ranges cover what Ovalle et al.
# used (one point per family, OVALLE) and Maragno et al.'s grids (OptiCL's
# run_MLmodels.py; their WFP: rf 10-25 trees depth 2-4, gbm 20 trees lr
# 0.01-0.2 depth 2-5, cart depth 3-10; their gastric: gbm 250-500 trees depth
# 5-8). Two steps, both on the pilot draw (k = CV_DRAW, outside the redraws):
#   1. MIO screen (--stage screen): a size point (trees, depth) is admissible if,
#      fit at SCREEN_AT (its largest-leaf member), the NOMINAL problem solves to
#      optimality (or is proved infeasible: SOLVED) within SCREEN_LIMIT s on each
#      of the first SCREEN_COSTS cost vectors. Nominal only: the model is chosen
#      before, and independently of, the robust method (one model for every
#      method); the methods' own solve times are results, not a filter.
#   2. 5-fold CV (--stage cv) over the admissible sizes x OTHER_GRID, argmin of
#      the CV MSE (the rule used for the network's alpha).
SIZE_GRID = {
    "rf": dict(n_estimators=[10, 15, 25, 50, 100, 250, 500], max_depth=[2, 3, 4, 5, 6, 8]),
    "gbm": dict(n_estimators=[15, 20, 50, 100, 250, 500], max_depth=[2, 3, 4, 5, 6, 8]),
    "lineardt": dict(max_depth=[1, 2, 3, 4, 5, 6, 8]),
}
OTHER_GRID = {
    "rf": dict(min_samples_leaf=[1, 5], max_features=[0.6, 1.0]),
    "gbm": dict(learning_rate=[0.01, 0.05, 0.1, 0.2], min_samples_leaf=[1, 5]),
    "lineardt": dict(min_samples_leaf=[0.02, 0.05, 0.1], max_bins=[40]),
}
SCREEN_AT = {"rf": dict(min_samples_leaf=1, max_features=1.0),
             "gbm": dict(learning_rate=0.1, min_samples_leaf=1),
             "lineardt": dict(min_samples_leaf=0.02, max_bins=40)}
SCREEN_COSTS, SCREEN_LIMIT = 5, 60.0
SOLVED = (GRB.OPTIMAL, GRB.INFEASIBLE)   # solved to completion: an optimum or a proof of infeasibility
CV_FOLDS, CV_DRAW = 5, 9999     # the pilot noise draw: k = 9999, outside the redraws


def fit_family(family, X, y, seed, params=None):
    p = dict(OVALLE[family] if params is None else params)
    if family == "rf":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(**p, random_state=seed)
    elif family == "gbm":
        from sklearn.ensemble import GradientBoostingRegressor
        m = GradientBoostingRegressor(**p, random_state=seed)
    else:
        from sklearn.linear_model import LinearRegression
        m = _lineartree()(base_estimator=LinearRegression(), **p)
    return m.fit(X, y)


def _size(family, p):
    """Leaf-count bound (the MIP's size): trees x 2^depth."""
    return int(p.get("n_estimators", 1) * 2 ** p["max_depth"])


def _n_leaves(tm):
    if tm.family == "lineardt":
        return len(tm.leaves)
    return int(sum(tr.tree_.n_leaves for tr in tm.trees))


def screen_sizes(family, depth, fit_map, solve, name):
    """Step 1 at one depth: the trees go up and stop at the first failure (a
    larger ensemble at the same depth is a harder MIP). fit_map(params) -> the
    TreeMap on the pilot draw; solve(tm, j) -> _solve's dict for the nominal
    problem at cost j.
    Resumable; one file per (family, depth) so the depths run in parallel."""
    path = os.path.join(OUT_DIR, name)
    out = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    out.update(family=family, max_depth=depth, limit_s=SCREEN_LIMIT, costs=SCREEN_COSTS,
               problem="nominal", at=SCREEN_AT[family])
    done = {r["n_estimators"] for r in out["rows"]}
    failed = any(not r["ok"] for r in out["rows"])
    for nt in SIZE_GRID[family].get("n_estimators", [1]):
        if nt in done:
            continue
        row = {"n_estimators": nt, "max_depth": depth}
        if failed:
            row.update(ok=False, skipped="a smaller ensemble at this depth failed")
        else:
            p = dict(SCREEN_AT[family], max_depth=depth)
            if family != "lineardt":
                p["n_estimators"] = nt
            t0 = time.time()
            tm = fit_map(p)
            times, status = [], []
            for j in range(SCREEN_COSTS):
                res = solve(tm, j)
                times.append(res["time_s"])
                status.append(res["status"])
                if res["status"] not in SOLVED or res["time_s"] > SCREEN_LIMIT:
                    break
            ok = (len(times) == SCREEN_COSTS and all(s in SOLVED for s in status)
                  and max(times) <= SCREEN_LIMIT)
            row.update(ok=bool(ok), n_leaves=_n_leaves(tm), max_time=max(times),
                       median_time=float(np.median(times)), status=status, wall_s=time.time() - t0)
            failed = not ok
        out["rows"].append(row)
        _save(name, out)
        print(f"{name} trees {nt}: {'ok' if row['ok'] else 'OUT'} {row.get('n_leaves', '-')} leaves, "
              f"max {row.get('max_time', float('nan')):.1f}s", flush=True)
    return out


def admissible_configs(family, prefix):
    """Step 2's grid: every admissible size point x OTHER_GRID."""
    import glob
    files = [json.load(open(p)) for p in glob.glob(os.path.join(OUT_DIR, f"{prefix}_d*.json"))]
    missing = sorted(set(SIZE_GRID[family]["max_depth"]) - {f["max_depth"] for f in files})
    if missing:
        raise SystemExit(f"screen incomplete for {prefix}: depths {missing} missing")
    sizes = sorted({(r["n_estimators"], r["max_depth"]) for f in files for r in f["rows"] if r["ok"]})
    keys = list(OTHER_GRID[family])
    out = []
    for nt, d in sizes:
        for v in itertools.product(*OTHER_GRID[family].values()):
            p = dict(zip(keys, v), max_depth=d)
            if family != "lineardt":
                p["n_estimators"] = nt
            out.append(p)
    return out


def cv_trees(family, variant, X, y, seed, name, configs):
    """Step 2: 5-fold CV of the whole fitting pipeline (build_map: the splits,
    and for honest the half-sample leaf refit) over configs; resumable per
    setting. Writes the table and the choice (argmin; the 1-SE choice too)."""
    path = os.path.join(OUT_DIR, name)
    out = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    out.update(family=family, variant=variant, n=len(X), folds=CV_FOLDS, n_configs=len(configs))
    keys = {json.dumps(c, sort_keys=True) for c in configs}
    done = {json.dumps(r["params"], sort_keys=True) for r in out["rows"]}
    folds = np.array_split(np.random.default_rng(2026).permutation(len(X)), CV_FOLDS)
    for p in configs:
        if json.dumps(p, sort_keys=True) in done:
            continue
        t0, mse = time.time(), []
        for f, te in enumerate(folds):
            trn = np.setdiff1d(np.arange(len(X)), te)
            tm = build_map(family, variant, X[trn], y[trn], seed, f, params=p)
            mse.append(float(np.mean((tm.predict(X[te], y[trn][tm.rows]) - y[te]) ** 2)))
        out["rows"].append({"params": p, "cv_mse": float(np.mean(mse)), "fold_mse": mse,
                            "se": float(np.std(mse, ddof=1) / np.sqrt(CV_FOLDS)),
                            "size": _size(family, p), "time_s": time.time() - t0})
        _save(name, out)
        print(f"{name} {p}: MSE {np.mean(mse):.4g} ({time.time() - t0:.0f}s)", flush=True)
    rows = [r for r in out["rows"] if json.dumps(r["params"], sort_keys=True) in keys]
    best = min(rows, key=lambda r: r["cv_mse"])
    one_se = min((r for r in rows if r["cv_mse"] <= best["cv_mse"] + best["se"]),
                 key=lambda r: (r["size"], r["cv_mse"]))
    out["chosen"], out["chosen_1se"] = best["params"], one_se["params"]
    # the screen binds if no admissible config has more trees or more depth
    out["at_screen_boundary"] = not any(
        c["max_depth"] > best["params"]["max_depth"]
        or c.get("n_estimators", 1) > best["params"].get("n_estimators", 1) for c in configs)
    # the size grid's own end (the range, not the screen, binds)
    out["size_grid_edge"] = sorted(k for k, v in SIZE_GRID[family].items() if best["params"][k] == max(v))
    out["on_edge"] = sorted(k for k in OTHER_GRID[family] if len(OTHER_GRID[family][k]) > 2
                            and best["params"][k] in (OTHER_GRID[family][k][0], OTHER_GRID[family][k][-1]))
    _save(name, out)
    print(f"{name}: chosen {best['params']} (MSE {best['cv_mse']:.4g}); 1-SE {one_se['params']}; "
          f"largest admissible: {out['at_screen_boundary']}; other grid edge: {out['on_edge'] or 'none'}",
          flush=True)
    return out


def load_params(name):
    path = os.path.join(OUT_DIR, name)
    if not os.path.exists(path) or "chosen" not in json.load(open(path)):
        raise SystemExit(f"run the CV first: {name} has no choice")
    return json.load(open(path))["chosen"]


class TreeMap:
    """A fitted tree surrogate with its splits frozen, as a map from the labels
    y_R of the leaf rows R to predictions: f(x) = s(x)' y_R.

    Constant-leaf ensembles (rf, gbm): s(x) = c0 + sum_t A_t[leaf_t(x)].
    lineardt: s(x) = G_l' [1, x] in leaf l."""

    def __init__(self, family, model, X, rows, Xsplit_rows=None):
        self.family, self.model = family, model
        self.rows = np.asarray(rows)
        self.nR = len(self.rows)
        XR = X[self.rows]
        if family == "lineardt":
            self.leaves = []
            for key, leaf in model._leaves.items():
                mask = self._in_leaf(XR, leaf.threshold)
                Z = np.c_[np.ones(mask.sum()), XR[mask]]
                G = np.zeros((Z.shape[1], self.nR))
                if mask.sum() > 0:
                    # least squares on centred, scaled columns (raw T ~ 1000 is
                    # ill-conditioned), mapped back to [1, x]
                    mu, sd = Z[:, 1:].mean(axis=0), Z[:, 1:].std(axis=0)
                    sd = np.where(sd < 1e-9, 1.0, sd)            # constant columns (WFP's salt, sugar)
                    Zs = np.c_[np.ones(len(Z)), (Z[:, 1:] - mu) / sd]
                    Gs = np.linalg.pinv(Zs)                      # coefficients on Zs
                    G[1:, mask] = Gs[1:] / sd[:, None]
                    G[0, mask] = Gs[0] - (mu / sd) @ Gs[1:]
                self.leaves.append({"thr": leaf.threshold, "G": G, "n": int(mask.sum())})
            self.empty = sum(lf["n"] == 0 for lf in self.leaves)
            return
        trees = model.estimators_ if family == "rf" else [e[0] for e in model.estimators_]
        self.trees = trees
        T = len(trees)
        self.c0 = np.zeros(self.nR)
        self.A = []          # per tree: {node id: a (nR,)}
        self.empty = 0
        if family == "rf":
            for tr in trees:
                leaf_of = tr.apply(XR.astype(np.float32))
                if Xsplit_rows is None:
                    w = _bootstrap_counts(tr.random_state, self.nR, model.max_samples)
                else:
                    w = np.ones(self.nR)                  # honest leaves: rows of B, unweighted
                amap = {}
                for node in np.flatnonzero(tr.tree_.children_left == -1):
                    ww = w * (leaf_of == node)
                    if ww.sum() > 0:
                        amap[node] = ww / ww.sum() / T
                    else:
                        amap[node] = np.full(self.nR, 1.0 / self.nR / T)
                        self.empty += 1
                self.A.append(amap)
        else:   # gbm, squared loss, subsample 1: leaf value = mean residual
            lr = model.learning_rate
            self.c0 = np.full(self.nR, 1.0 / self.nR)
            P = np.tile(self.c0, (self.nR, 1))                # in-sample prediction map
            for tr in trees:
                leaf_of = tr.apply(XR.astype(np.float32))
                Rres = np.eye(self.nR) - P                     # residual map
                amap = {}
                for node in np.flatnonzero(tr.tree_.children_left == -1):
                    msk = leaf_of == node
                    if msk.any():
                        v = Rres[msk].mean(axis=0)
                    else:
                        v = np.zeros(self.nR)
                        self.empty += 1
                    amap[node] = lr * v
                    P[msk] += lr * v
                self.A.append(amap)

    @staticmethod
    def _in_leaf(X, thr):
        """linear-tree routes in float32 (its _validate_data casts X), so do the same."""
        X = np.asarray(X, dtype=np.float32)
        mask = np.ones(len(X), bool)
        for f, side, t in thr:
            mask &= (X[:, f] <= t) if side == "L" else (X[:, f] > t)
        return mask

    def S(self, Xq):
        """s(x) for each row of Xq: m x nR."""
        Xq = np.atleast_2d(Xq)
        if self.family == "lineardt":
            out = np.zeros((len(Xq), self.nR))
            Z = np.c_[np.ones(len(Xq)), Xq]
            for lf in self.leaves:
                msk = self._in_leaf(Xq, lf["thr"])
                if msk.any():
                    out[msk] = Z[msk] @ lf["G"]
            return out
        out = np.tile(self.c0, (len(Xq), 1))
        for tr, amap in zip(self.trees, self.A):
            leaf_of = tr.apply(Xq.astype(np.float32))
            for node in np.unique(leaf_of):
                out[leaf_of == node] += amap[node]
        return out

    def predict(self, Xq, yR):
        return self.S(Xq) @ yR

    # ---- MIP --------------------------------------------------------------
    def embed(self, m, x, lb, ub, yR, need_norm, prefix="h"):
        """Add the surrogate to model m over the expressions x. Returns (f, t):
        f an expression with f <= f(x) (exact for constant leaves), t a variable
        with t >= ||s(x)|| (None unless need_norm). Fine for constraints of the
        form f - c t >= rhs."""
        if self.family == "lineardt":
            return self._embed_ldt(m, x, lb, ub, yR, need_norm, prefix)
        cols, coef = [self.c0], [float(self.c0 @ yR)]
        zs = []
        for i, (tr, amap) in enumerate(zip(self.trees, self.A)):
            leaves = _tree_leaves(tr, 0.5 * (np.asarray(ub) - np.asarray(lb)))
            _embed_leaves(m, leaves, x, lb, ub, name_prefix=f"{prefix}{i}")
            m.update()
            for l, leaf in enumerate(leaves):
                z = m.getVarByName(f"{prefix}{i}_z{l}")
                if z is None:
                    continue
                a = amap[leaf["id"]]
                zs.append(z)
                cols.append(a)
                coef.append(float(a @ yR))
        f = coef[0] + gp.quicksum(c * z for c, z in zip(coef[1:], zs))
        t = None
        if need_norm:
            M = np.column_stack(cols)                        # nR x (1 + L)
            Rq = np.linalg.qr(M, mode="r")
            Rq = Rq[np.abs(Rq).sum(axis=1) > 1e-12]
            v = m.addVars(Rq.shape[0], lb=-GRB.INFINITY)
            for r in range(Rq.shape[0]):
                m.addConstr(v[r] == Rq[r, 0] + gp.quicksum(float(Rq[r, j + 1]) * zs[j]
                                                           for j in range(len(zs)) if Rq[r, j + 1] != 0))
            t = m.addVar(lb=0.0)
            m.addConstr(gp.quicksum(v[r] * v[r] for r in range(Rq.shape[0])) <= t * t)
        return f, t

    def _embed_ldt(self, m, x, lb, ub, yR, need_norm, prefix):
        d = len(lb)
        span = ub - lb
        z = m.addVars(len(self.leaves), vtype=GRB.BINARY)
        m.addConstr(z.sum() == 1)
        m.Params.IntFeasTol = 1e-9
        preds, lo, hi = [], [], []
        for l, lf in enumerate(self.leaves):
            for f_, side, thr in lf["thr"]:
                if side == "L":   # float32(x) <= thr when z = 1 (see _f32_above)
                    e = min(thr - LDT_EPS * span[f_], _f32_at_or_below(thr))
                    m.addConstr(x[f_] <= e + (ub[f_] - e) * (1 - z[l]))
                else:             # float32(x) > thr when z = 1
                    e = max(thr + LDT_EPS * span[f_], _f32_above(thr))
                    m.addConstr(x[f_] >= e - (e - lb[f_]) * (1 - z[l]))
            beta = lf["G"] @ yR                              # [intercept, coef]
            preds.append(beta)
            lo.append(beta[0] + np.minimum(beta[1:] * lb, beta[1:] * ub).sum())
            hi.append(beta[0] + np.maximum(beta[1:] * lb, beta[1:] * ub).sum())
        fv = m.addVar(lb=-GRB.INFINITY, ub=max(hi))
        for l, beta in enumerate(preds):
            pl = beta[0] + gp.quicksum(float(beta[j + 1]) * x[j] for j in range(d))
            m.addConstr(fv <= pl + (max(hi) - lo[l]) * (1 - z[l]))
        t = None
        if need_norm:
            t = m.addVar(lb=0.0)
            xmax = np.maximum(np.abs(lb), np.abs(ub))
            for l, lf in enumerate(self.leaves):
                K = np.linalg.cholesky(lf["G"] @ lf["G"].T + 1e-12 * np.eye(d + 1)).T  # K'K = G G'
                N = np.linalg.norm(K[:, 0]) + sum(xmax[j] * np.linalg.norm(K[:, j + 1]) for j in range(d))
                v = m.addVars(d + 1, lb=-GRB.INFINITY)
                for r in range(d + 1):
                    m.addConstr(v[r] == float(K[r, 0]) + gp.quicksum(float(K[r, j + 1]) * x[j] for j in range(d)))
                u_ = m.addVar(lb=0.0)
                m.addConstr(u_ == t + N * (1 - z[l]))
                m.addConstr(gp.quicksum(v[r] * v[r] for r in range(d + 1)) <= u_ * u_)
        return fv, t


def _bootstrap_counts(random_state, n, max_samples):
    """How often each row is in a forest tree's bootstrap sample (sklearn's own
    private helpers; their signatures gained sample_weight in sklearn 1.9)."""
    import inspect
    from sklearn.ensemble._forest import _generate_sample_indices, _get_n_samples_bootstrap
    extra = ([None] if "sample_weight" in inspect.signature(_get_n_samples_bootstrap).parameters else [])
    nb = _get_n_samples_bootstrap(n, max_samples, *extra)
    extra = ([None] if "sample_weight" in inspect.signature(_generate_sample_indices).parameters else [])
    idx = _generate_sample_indices(random_state, n, nb, *extra)
    return np.bincount(idx, minlength=n).astype(float)


def build_map(family, variant, X, ybar, seed, k, params=None):
    """(TreeMap, the rows whose labels it uses)."""
    n = len(ybar)
    if variant == "standard":
        model = fit_family(family, X, ybar, seed, params)
        tm = TreeMap(family, model, X, np.arange(n))
    else:
        perm = np.random.default_rng([seed, k, 1]).permutation(n)
        A, B = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
        model = fit_family(family, X[A], ybar[A], seed, params)
        tm = TreeMap(family, model, X, B, Xsplit_rows=A)
    return tm


def check_map(tm, X, ybar):
    """Standard fit: the rebuilt map must reproduce the library's predictions."""
    ours, lib = tm.predict(X, ybar[tm.rows]), tm.model.predict(X)
    err = float(np.abs(ours - lib).max())
    if tm.family != "lineardt":
        assert err < 1e-6, f"{tm.family}: rebuilt map disagrees with the library by {err:.2e}"
        return err      # rf, gbm: exact (~1e-14)
    # lineardt: same routing, but linear-tree fits its leaves in float32 (~1e-4
    # to 1e-3 apart, more with small leaves). The rebuilt leaves are exact least
    # squares, so check (a) agreement relative to the labels' scale and (b) that
    # the rebuilt fit is no worse than the library's (to 1e-6 relative: pinv drops
    # near-zero singular values of ill-conditioned leaves, ~1e-7 of the SSE).
    rel = err / float(np.std(ybar))
    sse_ours, sse_lib = float(np.sum((ours - ybar) ** 2)), float(np.sum((lib - ybar) ** 2))
    assert rel < 1e-3 and sse_ours <= sse_lib * (1 + 1e-6), \
        f"lineardt: rebuilt map off by {err:.2e} ({rel:.1e} of sd(y)); SSE {sse_ours:.6g} vs {sse_lib:.6g}"
    return err


# --------------------------------------------------------------------------
# Radius (Theorem 1, simulated) by enumeration
# --------------------------------------------------------------------------
def sim_radius(tm, Xs, seed, k, n_draws, eps):
    S = tm.S(Xs)
    S, idx = np.unique(np.round(S, 12), axis=0, return_index=True)  # one row per cell (constant leaves)
    sn = np.linalg.norm(S, axis=1)
    keep = sn > 0
    S, sn = S[keep], sn[keep]
    W = []
    for i in range(n_draws):
        e = np.random.default_rng([seed, k, 11, i]).standard_normal(tm.nR)
        W.append(float((S @ e / sn).max()))
    kk = int(np.ceil((n_draws + 1) * (1 - eps)))
    return float(np.sort(W)[min(kk, n_draws) - 1]), int(len(S))


# --------------------------------------------------------------------------
# One (family, variant, arm) chunk of redraws
# --------------------------------------------------------------------------
def run(args):
    inst, md, sigma = setup()
    lb, ub = inst.variable_lb, inst.variable_ub
    X = md.X_train
    n = len(X)
    ystar, truth = arm_truth(args.arm, inst, md)
    cv_name = f"trees_hpcv_{args.family}_{args.variant}_{args.arm}.json"
    screen = f"trees_screen_{args.family}"          # the reactor's screen, on arm ode
    if args.stage in ("screen", "cv"):
        y = ystar + sigma * np.random.default_rng([args.seed, CV_DRAW]).standard_normal(n)
    if args.stage == "screen":
        scosts = cost_vectors("paper", SCREEN_COSTS, inst)

        def fit_map(p):
            return TreeMap(args.family, fit_family(args.family, X, y, args.seed, p), X, np.arange(n))

        def solve(tm, j):
            m, u, x = _master(inst, lb, ub)
            m.Params.TimeLimit = SCREEN_LIMIT
            f, _ = tm.embed(m, x, lb, ub, y[tm.rows], need_norm=False)
            m.addConstr(f >= PRODUCT_FLOOR)
            return _solve(m, u, x, scosts[j], lb, ub)
        for d in args.depths or SIZE_GRID[args.family]["max_depth"]:
            screen_sizes(args.family, d, fit_map, solve, f"{screen}_d{d}.json")
        return
    if args.stage == "cv":
        cv_trees(args.family, args.variant, X, y, args.seed, cv_name,
                 admissible_configs(args.family, screen))
        return
    params = OVALLE[args.family] if args.hp == "ovalle" else load_params(cv_name)
    last = args.first + args.n_redraws
    costs = cost_vectors("paper", last, inst)
    Xs = domain_sample(lb, ub, inst, args.n_sample, seed=0)
    hp_tag = "_cv" if args.hp == "cv" else ""
    tag = f"trees_{args.family}_{args.variant}_{args.arm}{hp_tag}_{args.first:03d}"
    path = os.path.join(OUT_DIR, tag + ".json")
    out = json.load(open(path)) if os.path.exists(path) else {"runs": {}}
    out.update(family=args.family, variant=args.variant, arm=args.arm, sigma=sigma, eps=args.eps,
               hp=args.hp, params=params)

    for k in range(args.first, last):
        rec = out["runs"].get(str(k), {"rows": []})
        if rec.get("done"):
            continue
        done = {(r["kind"], r["param"]) for r in rec["rows"]}
        ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(n)
        cost = costs[k]
        obj_range = float(np.abs(cost) @ (ub - lb))
        t0 = time.time()
        tm = build_map(args.family, args.variant, X, ybar, args.seed, k, params=params)
        if args.variant == "standard":
            rec["map_check"] = check_map(tm, X, ybar)
        yR, ysR = ybar[tm.rows], ystar[tm.rows]
        if "R" not in rec:
            rec["R"], rec["n_cells"] = sim_radius(tm, Xs, args.seed, k, args.n_draws, args.eps)
        rec.update(obj_range=obj_range, empty_leaves=int(tm.empty), fit_s=time.time() - t0)
        R = rec["R"]

        def judge(xx):
            return {"x": xx.tolist(), "obj": float(cost @ xx),
                    "h": float(tm.predict(xx, yR)[0]),
                    "clean": float(tm.predict(xx, ysR)[0]),
                    "snorm": float(np.linalg.norm(tm.S(xx)[0])),
                    "truth": float(truth(xx))}

        def add(kind, param, res, **extra):
            row = {"kind": kind, "param": param, "status": res["status"], "time_s": res["time_s"],
                   "obj": float("nan"), "mip_gap": res.get("mip_gap")}
            if res["x"] is not None:
                row.update(judge(res["x"]))
            row.update(extra)
            rec["rows"].append(row)
            done.add((kind, param))
            out["runs"][str(k)] = rec
            _save(tag + ".json", out)

        def solve_tree(shift=0.0, g=0.0):
            m, u, x = _master(inst, lb, ub)
            f, t = tm.embed(m, x, lb, ub, yR, need_norm=g > 0)
            m.addConstr((f - g * R * sigma * t if g > 0 else f) >= PRODUCT_FLOOR + shift)
            return _solve(m, u, x, cost, lb, ub)

        if ("nominal", 0.0) not in done:
            add("nominal", 0.0, solve_tree())
        for g in RC_GRID:
            if ("rc", g) not in done:
                add("rc", g, solve_tree(g=g), R=R)
        for mg in FRONTIER_MARGIN:
            if ("margin", mg) not in done:
                add("margin", mg, solve_tree(shift=mg))

        if args.variant == "standard":
            perm = np.random.default_rng([args.seed, k, 2]).permutation(n)
            n_cal = int(round(CAL_FRAC * n))
            cal, tr = perm[:n_cal], perm[n_cal:]
            hmap = TreeMap(args.family, fit_family(args.family, X[tr], ybar[tr], args.seed, params), X, tr)
            yT = ybar[tr]
            resid = np.abs(ybar[tr] - hmap.predict(X[tr], yT))
            um, th_u = width_net(X[tr], resid, lb, ub, seed=k)
            u_cal = um.predict(X[cal], th_u)
            r_cal = np.abs(ybar[cal] - hmap.predict(X[cal], yT))
            with np.errstate(divide="ignore", invalid="ignore"):
                scores = np.where(np.isnan(r_cal / u_cal), np.inf, r_cal / u_cal)
            rec["cmicl_info"] = {"n_neg_u": int((u_cal <= 0).sum()), "mean_u": float(u_cal.mean()),
                                 "cal_mae": float(r_cal.mean())}
            for a in CONF_ALPHAS:
                if ("cmicl", a) in done:
                    continue
                q = conformal_quantile(scores, a)
                if np.isfinite(q):
                    m, u, x = _master(inst, lb, ub)
                    f, _ = hmap.embed(m, x, lb, ub, yT, need_norm=False, prefix="c")
                    ue = um.gurobi_out(m, u, th_u)
                    m.addConstr(f - q * ue >= PRODUCT_FLOOR)
                    m.addConstr(ue >= 0.0)
                    res = _solve(m, u, x, cost, lb, ub)
                else:
                    res = {"status": -1, "time_s": 0.0, "x": None}
                ux = float(um.predict(res["x"][None], th_u)[0]) if res["x"] is not None else None
                add("cmicl", a, res, q=q, u_at_x=ux)
            if ("conformal", 0.1) not in done:
                q = conformal_quantile(r_cal, 0.1)
                m, u, x = _master(inst, lb, ub)
                f, _ = hmap.embed(m, x, lb, ub, yT, need_norm=False, prefix="c")
                m.addConstr(f >= PRODUCT_FLOOR + q)
                add("conformal", 0.1, _solve(m, u, x, cost, lb, ub), q=q)
        rec["done"] = True
        out["runs"][str(k)] = rec
        _save(tag + ".json", out)
        nom = next(r for r in rec["rows"] if r["kind"] == "nominal")
        rc1 = next(r for r in rec["rows"] if r["kind"] == "rc" and r["param"] == 1.0)
        print(f"{tag} redraw {k}: R {R:.2f} sigma ({rec['n_cells']} cells), nominal clean "
              f"{nom.get('clean', np.nan):.2f} truth {nom.get('truth', np.nan):.2f}; RC clean "
              f"{rc1.get('clean', np.nan):.2f} truth {rc1.get('truth', np.nan):.2f} cost "
              f"{100 * (rc1['obj'] - nom['obj']) / obj_range:+.2f}% ({rc1['time_s']:.0f}s); "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)


def _save(name, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name), "w") as fh:
        json.dump(obj, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["rf", "gbm", "lineardt"], required=True)
    ap.add_argument("--variant", choices=["standard", "honest"], required=True)
    ap.add_argument("--arm", choices=["ode", "net"], default="ode")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n-redraws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--stage", choices=["run", "screen", "cv"], default="run",
                    help="screen: the nominal MIO screen of the size grid (arm ode); cv: choose the "
                         "hyperparameters among the admissible (one per family x variant x arm)")
    ap.add_argument("--depths", type=int, nargs="*", default=None, help="screen: these depths only")
    ap.add_argument("--hp", choices=["ovalle", "cv"], default="ovalle",
                    help="ovalle: their fixed settings; cv: the CV choice (tags _cv)")
    run(ap.parse_args())
