"""FO-CP machinery (I11, I12) and probe F0 (paper/paper_plan.md, "FO-CP").

A probe for Paper A: it imports no runner and writes only under
results/paper_a/prelim/. Reactor data, network architecture, noise stream and
cost vectors are probe_rc_ridge.py's, so redraw k here is redraw k there.

I11, the training map T(y). The (32, 32) ReLU network of probe_rc_ridge.py,
trained END TO END on its exact sklearn objective

    L(theta; y) = 0.5 mean_i (f(u_i; theta) - (y_i - mu)/sd)^2
                  + 0.5 alpha sum ||W||^2 / n,

by scipy's L-BFGS-B to a GRADIENT tolerance (gtol 1e-7, ftol 0: no stop on a
small loss change), always from one fixed theta0, with mu and sd fixed from
ybar so that T is a function of the labels alone. theta0 is sklearn's cold
fit on ybar, polished by the same L-BFGS-B, so T(ybar) = theta0. Gradients,
the Hessian and the mixed derivative d(grad_theta L)/dy come from torch
autograd on that same objective (float64).

I12, the separation. The implicit gradient of the retrained prediction in the
labels,

    d h(x; T(y)) / dy = - L_theta_y' (H + lam I)^{-1} grad_theta h(x; theta),

with lam = lam_rel * tr(H)/p, and monotone projected gradient ascent over the
whitened label ball ||z|| <= R, Delta y = sigma z.

The reactor constraint is a LOWER bound (F_C6H6 >= 50), so the separation
pushes the retrained prediction DOWN: it ascends sign * h with sign = -1.

Stages:
    --stage f0_affine  F0(i). Ridge on fixed features (cubic, net_frozen): the
                       generic implicit gradient must equal s(x), one ascent
                       step from zero must move the prediction by exactly
                       R sigma ||s(x)||, and no further step may be accepted.
    --stage f0_grad    F0(ii). End-to-end network: the implicit gradient
                       against central finite differences of retraining, row by
                       row, at the nominal decision, a tightened decision and
                       random points near the boundary, for a grid of lam_rel.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB
import torch
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_rc_ridge import (NET_ALPHA, NET_HIDDEN, LAM, OUT_DIR, TIME_LIMIT,  # noqa: E402
                            NetFeatures, build, cost_vectors, domain_sample,
                            frozen_labels, ode_flow, setup)
from src.data.dma_mr import PRODUCT_FLOOR  # noqa: E402

torch.set_default_dtype(torch.float64)

GTOL = 1e-7
MAX_ITER = 20000
MAX_FUN = 50000
LAM_GRID = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]   # x tr(H)/p
SIGN = -1.0            # lower-bound constraint: the adversary lowers h


def scale(X, lb, ub):
    return 2.0 * (np.atleast_2d(X) - lb) / (ub - lb) - 1.0


def noisy_labels(md, sigma, seed, k):
    """Redraw k's labels: probe_rc_ridge.stage_redraw's stream."""
    rng = np.random.default_rng([seed, k])
    return md.y_true + sigma * rng.standard_normal(len(md.y_true))


# --------------------------------------------------------------------------
# Models: train(y, theta_init), loss_t(theta, y), pred_t(Z, theta)
# --------------------------------------------------------------------------
class MLPModel:
    """The end-to-end (32, 32) ReLU network; theta packs [W1, b1, W2, b2, W3, b3]."""

    def __init__(self, X, lb, ub, ybar, alpha=NET_ALPHA, hidden=NET_HIDDEN):
        self.lb, self.ub, self.alpha = lb, ub, alpha
        self.U = scale(X, lb, ub)
        self.n, self.d = self.U.shape
        self.mu, self.sd = float(np.mean(ybar)), float(np.std(ybar))
        self.hidden = tuple(hidden)
        self.sizes = [self.d, *self.hidden, 1]
        self.shapes = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.shapes += [(a, b), (b,)]
        self.p = int(sum(np.prod(s) for s in self.shapes))
        self.U_t = torch.tensor(self.U)

    def unpack(self, theta):
        out, i = [], 0
        for s in self.shapes:
            k = int(np.prod(s))
            out.append(theta[i:i + k].reshape(s))
            i += k
        return out

    def pack(self, Ws, bs):
        return np.concatenate([a.ravel() for W, b in zip(Ws, bs) for a in (W, b)])

    def net_t(self, U_t, theta_t):
        parts = self.unpack(theta_t)
        a = U_t
        for j in range(0, len(parts), 2):
            a = a @ parts[j] + parts[j + 1]
            if j < len(parts) - 2:
                a = torch.relu(a)
        return a[:, 0]

    def loss_t(self, theta_t, y_t):
        ys = (y_t - self.mu) / self.sd
        r = self.net_t(self.U_on(theta_t.device), theta_t) - ys
        parts = self.unpack(theta_t)
        l2 = sum((parts[j] ** 2).sum() for j in range(0, len(parts), 2))
        return 0.5 * (r ** 2).mean() + 0.5 * self.alpha * l2 / self.n

    def features_t(self, X):
        return torch.tensor(scale(X, self.lb, self.ub))

    def pred_t(self, Z_t, theta_t):
        return self.mu + self.sd * self.net_t(Z_t, theta_t)

    def predict(self, X, theta):
        with torch.no_grad():
            return self.pred_t(self.features_t(X), torch.tensor(theta)).numpy()

    def U_on(self, device):
        """The scaled training inputs on device (cached; CPU is self.U_t)."""
        if device.type == "cpu":
            return self.U_t
        if device.type == "cuda" and device.index is None:   # "cuda" and "cuda:0" share one copy
            device = torch.device("cuda", torch.cuda.current_device())
        cache = self.__dict__.setdefault("_U_dev", {})
        if str(device) not in cache:
            cache[str(device)] = self.U_t.detach().to(device).clone()
        return cache[str(device)]

    def __getstate__(self):          # worker processes rebuild their own device copies
        st = dict(self.__dict__)
        st.pop("_U_dev", None)
        return st

    def lty_closed(self, theta_t):
        """d(grad_theta L)/dy for loss_t, in closed form: -J' / (n sd), p x n."""
        J = torch.func.vmap(torch.func.grad(lambda t, u: self.net_t(u[None], t)[0]),
                            in_dims=(None, 0))(theta_t, self.U_on(theta_t.device))
        return -J.T / (self.n * self.sd)

    def train(self, y, theta_init):
        """T(y): L-BFGS-B from theta_init until the loss stops decreasing.

        A ReLU network's minimizer typically sits on a kink (training points
        pinned at a unit's activation boundary), where no one-sided gradient
        vanishes: max |grad| stalls near 1e-3 while the loss is flat to 8
        digits (diagnosed 2026-11-19). So the stop is scipy's relative loss
        change (ftol, default) or GTOL, never the iteration cap; a fit that
        hits the cap is flagged."""
        y_t = torch.tensor(y)

        def fg(th):
            t = torch.tensor(th, requires_grad=True)
            loss = self.loss_t(t, y_t)
            (g,) = torch.autograd.grad(loss, t)
            return float(loss.detach()), g.numpy().copy()

        t0 = time.time()
        res = minimize(fg, theta_init, jac=True, method="L-BFGS-B",
                       options={"maxiter": MAX_ITER, "maxfun": MAX_FUN, "gtol": GTOL})
        gmax = float(np.abs(fg(res.x)[1]).max())
        info = {"nit": int(res.nit), "gmax": gmax, "ok": bool(res.status == 0),
                "msg": str(res.message), "time": time.time() - t0,
                "pinned": self.pinned(res.x)}
        return res.x, info

    def pinned(self, theta, tol=1e-8):
        """Number of (training row, hidden unit) pre-activations within tol of 0."""
        with torch.no_grad():
            parts = self.unpack(torch.tensor(theta))
            a, k = self.U_t, 0
            for j in range(0, len(parts) - 2, 2):
                z = a @ parts[j] + parts[j + 1]
                k += int((z.abs() < tol).sum())
                a = torch.relu(z)
        return k

    def cold_fit(self, ybar, seed, tries=5):
        """sklearn's fit (probe_rc_ridge's settings), polished to GTOL: theta0.

        Dead-fit guard (2026-11-30): a fit that is constant on every training row
        (all hidden units dead; WFP redraw 91's theta0, 2 of 500 sigma-hat fold
        fits) is rejected and refit from the next seed (seed + 7919 j), up to
        `tries` seeds; info["dead_retries"] counts the rejections. A fit that is
        not dead is accepted on the first try exactly as before, so every stored
        fit is unchanged."""
        from sklearn.neural_network import MLPRegressor
        for j in range(tries):
            net = MLPRegressor(hidden_layer_sizes=self.hidden, activation="relu",
                               solver="lbfgs", alpha=self.alpha, max_iter=2000,
                               random_state=seed + 7919 * j)
            net.fit(self.U, (ybar - self.mu) / self.sd)
            theta = self.pack(net.coefs_, [b.ravel() for b in net.intercepts_])
            theta, info = self.train(ybar, theta)
            pred = self.predict_scaled(theta)
            if np.ptp(pred) > 1e-6 * self.sd:
                break
        info["dead_retries"] = j
        return theta, info

    def predict_scaled(self, theta):
        """h on the training rows."""
        with torch.no_grad():
            return self.pred_t(self.U_t, torch.tensor(theta)).numpy()

    def gurobi_out(self, m, u, theta):
        """h(x) for the embedded network, as a linear expression in the MIP."""
        parts = self.unpack(theta)
        Ws = [parts[j] for j in range(0, len(parts), 2)]
        bs = [parts[j + 1] for j in range(0, len(parts), 2)]
        a = _Hidden(self.d, Ws[:-1], bs[:-1]).gurobi(m, u)
        out = float(bs[-1][0]) + gp.quicksum(float(Ws[-1][j, 0]) * a[j]
                                             for j in range(len(a)))
        return self.mu + self.sd * out


class _Hidden(NetFeatures):
    """probe_rc_ridge's big-M ReLU embedding, for given hidden-layer weights."""

    def __init__(self, d, Ws, bs):
        self.d, self.Ws, self.bs = d, Ws, bs


class RidgeModel:
    """Ridge on a fixed feature map (probe_rc_ridge.FeatureRidge), written as a
    generic model so F0(i) runs the SAME implicit-gradient and ascent code."""

    def __init__(self, cr, X):
        self.cr = cr
        self.n, self.p = cr.n, cr.p + 1
        self.Zc_t = torch.tensor(cr.features(X) - cr.phibar)

    def loss_t(self, theta_t, y_t):
        r = y_t - theta_t[0] - self.Zc_t @ theta_t[1:]
        return 0.5 * (r ** 2).sum() + 0.5 * LAM * (theta_t[1:] ** 2).sum()

    def features_t(self, X):
        return torch.tensor(self.cr.features(X) - self.cr.phibar)

    def pred_t(self, Z_t, theta_t):
        return theta_t[0] + Z_t @ theta_t[1:]

    def predict(self, X, theta):
        return self.cr.predict(X, (theta[0], theta[1:]))

    def train(self, y, theta_init=None):
        b0, beta = self.cr.fit(y)
        return np.concatenate([[b0], beta]), {"ok": True, "nit": 0, "gmax": 0.0,
                                              "time": 0.0}


# --------------------------------------------------------------------------
# I12: implicit gradient and projected ascent
# --------------------------------------------------------------------------
# S2 (paper_plan.md, "Speed-ups"): FOCP_LTY=closed computes the mixed derivative
# of the network's loss in closed form, L_theta_y = -J' / (n sd) with J the
# per-row output gradients (0.02 s against 0.95 s for autograd's jacrev; equal
# to 5e-20 at scale 2e-4). Rounding differs, so paths diverge as across nodes;
# the paired F2 check (job 30997446, 20 redraws per arm, with S1) left every
# rate unchanged, so it is the default since 2026-11-29. FOCP_LTY=autograd
# restores the route of every run before that date.
LTY = os.environ.get("FOCP_LTY", "closed")
# GPU (2026-11-29): FOCP_DEVICE=cuda computes the Hessian, its eigendecomposition
# and L_theta_y on the GPU (34-91x faster than one CPU thread in a benchmark,
# equal to 4e-15), and leaves retraining on the CPU (no faster on a GPU: each of
# L-BFGS-B's few hundred small loss calls is latency-bound). Default cpu.
DEVICE = os.environ.get("FOCP_DEVICE", "cpu")


class Sensitivity:
    """Everything at one theta that does not depend on lam or x: the Hessian's
    eigendecomposition and the mixed derivative L_theta_y (p x n)."""

    def __init__(self, model, theta, y):
        dev = torch.device(DEVICE if hasattr(model, "U_on") else "cpu")
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        th = torch.tensor(theta, device=dev)
        y_t = torch.tensor(y, device=dev)
        if dev.type != "cpu":
            # the device copy must exist BEFORE any torch.func transform: one first
            # created inside hessian() and reused in a later transform trips
            # functorch's "wrapper == nullptr" assert (jobs 31005856, 31007354:
            # the key was "cuda" outside the transform but "cuda:0" inside)
            with torch.no_grad():
                model.U_on(dev)
        t0 = time.time()
        H = torch.func.hessian(lambda t: model.loss_t(t, y_t))(th)
        if LTY == "closed" and hasattr(model, "lty_closed"):
            Lty = model.lty_closed(th)                             # S2: p x n, closed form
        else:
            gfun = torch.func.grad(lambda t, yy: model.loss_t(t, yy), argnums=0)
            Lty = torch.func.jacrev(gfun, argnums=1)(th, y_t)    # p x n
        if dev.type == "cpu":
            self.w, self.Q = np.linalg.eigh(H.numpy())
            self.trace_p = float(np.trace(H.numpy())) / len(theta)
        else:
            w, Q = torch.linalg.eigh(H)
            self.w, self.Q = w.cpu().numpy(), Q.cpu().numpy()
            self.trace_p = float(torch.trace(H)) / len(theta)
        self.Lty = Lty.cpu().numpy()
        self.model, self.theta = model, theta
        self.time = time.time() - t0

    def grad_h(self, X):
        """grad_theta h(x; theta) for each row of X: m x p."""
        th = torch.tensor(self.theta)
        Z = self.model.features_t(X)
        return torch.func.jacrev(lambda t: self.model.pred_t(Z, t))(th).numpy()

    def auto_lam_rel(self):
        """Twice the damping that makes H + lam I positive definite (H is
        indefinite at a network's theta0), and at least 1e-8: F0's choice."""
        return max(1e-8, -2.0 * self.w.min() / self.trace_p)

    def dh_dy(self, X, lam_rel):
        """d h(x; T(y)) / dy for each row of X: n x m, at damping lam_rel
        (None: auto_lam_rel)."""
        if lam_rel is None:
            lam_rel = self.auto_lam_rel()
        lam = lam_rel * self.trace_p
        Gx = self.grad_h(X)                                    # m x p
        V = self.Q @ ((self.Q.T @ Gx.T) / (self.w + lam)[:, None])
        return -self.Lty.T @ V


# Saddle fix A (JS, 2026-11-30): theta0 must be a local minimum for the implicit
# gradient and radius (c) to hold. On SS2's larger networks (n = 320) L-BFGS-B's
# default stop left theta0 on a flat saddle (Hessian eigenvalue -0.26 against
# trace/p 0.17), the damping 2|lambda_min| shrank the sensitivity about 3x and
# radius (c) inflated 10x. polish() continues L-BFGS-B with tight tolerances, then
# tries to leave any remaining negative curvature along the most negative
# eigenvector (steps d in POLISH_STEPS, both signs), keeping the lowest loss.
# FOCP_POLISH=1 applies it to the reactor's theta0 (fits_*_pol.npz, tags _pol).
POLISH = os.environ.get("FOCP_POLISH", "0") == "1"
POLISH_OPTS = {"maxiter": 20000, "maxfun": 40000, "ftol": 1e-14, "gtol": 1e-10}
POLISH_STEPS = (1e-1, 1.0)
POLISH_LAM = 0.1          # escape only if the damping 2|lambda_min| / (tr H / p) stays above this


def polish(model, y, theta, rounds=1):
    """theta0 -> a local minimum of model.loss_t on labels y (see above)."""
    y_t = torch.tensor(y)

    def fg(th):
        t = torch.tensor(th, requires_grad=True)
        loss = model.loss_t(t, y_t)
        (g,) = torch.autograd.grad(loss, t)
        return float(loss.detach()), g.numpy().copy()
    info = {"loss_in": fg(theta)[0]}
    s0 = Sensitivity(model, theta, y)
    info["eigmin_in"], info["trace_p"] = float(s0.w.min()), s0.trace_p
    best = minimize(fg, theta, jac=True, method="L-BFGS-B", options=POLISH_OPTS)
    for _ in range(rounds):
        sv = Sensitivity(model, best.x, y)
        if sv.auto_lam_rel() <= POLISH_LAM:
            break
        q, cand = sv.Q[:, 0], best
        for d in POLISH_STEPS:
            for sg in (1.0, -1.0):
                r2 = minimize(fg, best.x + sg * d * q, jac=True, method="L-BFGS-B", options=POLISH_OPTS)
                if r2.fun < cand.fun:
                    cand = r2
        if cand is best:
            break
        best = cand
    s1 = Sensitivity(model, best.x, y)
    info.update(loss_out=float(best.fun), eigmin_out=float(s1.w.min()), n_neg_out=int((s1.w < -1e-6 * s1.trace_p).sum()),
                lam_rel_in=s0.auto_lam_rel(), lam_rel_out=s1.auto_lam_rel())
    return best.x, info


def _box(z, ybar, sigma, box):
    """Clip the relabeling ybar + sigma z into the labels' bounds box = (lo, hi).
    ybar is inside the box, so each coordinate of z only shrinks toward 0 and z
    stays in the ball. box None: unchanged."""
    if box is None:
        return z
    return (np.clip(ybar + sigma * z, box[0], box[1]) - ybar) / sigma


def _ascend_start(model, X, ybar, sigma, R, theta0, name, z0, lam_rel, sign,
                  max_steps, halvings, min_gain, box=None, warm=True):
    """One start of ascend (module level, so a worker process can run it).
    warm=True (every protocol run): each trial retrains from the current
    iterate's parameters, so iterates are the ends of a continuation path.
    warm=False: each trial retrains from theta0, the training map T of the
    paper (separation audit, 2026-12-22)."""
    t_start = time.time()
    z = _box(np.array(z0, dtype=float), ybar, sigma, box)
    if np.linalg.norm(z) == 0:
        theta, info = theta0, {"ok": True}
    else:
        theta, info = model.train(ybar + sigma * z, theta0)
    val = sign * float(model.predict(X, theta)[0])
    path = [{"step": 0, "val": val, "norm_z": float(np.linalg.norm(z)),
             "ok": info["ok"]}]
    first_theta = theta
    for step in range(1, max_steps + 1):
        g = sign * sigma * Sensitivity(model, theta, ybar + sigma * z).dh_dy(X, lam_rel)[:, 0]
        d = g / np.linalg.norm(g)
        accepted = False
        for ell in [np.inf] + [R / 2 ** j for j in range(halvings + 1)]:
            zn = R * d if np.isinf(ell) else z + ell * d
            nz = np.linalg.norm(zn)
            if nz > R:
                zn = zn * (R / nz)
            zn = _box(zn, ybar, sigma, box)
            tn, info = model.train(ybar + sigma * zn, theta if warm else theta0)
            if not info["ok"]:
                continue
            vn = sign * float(model.predict(X, tn)[0])
            # sigma may be a per-row vector (SS2's binomial sigma; the step and the
            # whitening are elementwise): the acceptance gain uses its median
            # (np.median of a scalar is the scalar, so scalar runs are unchanged)
            if vn >= val + min_gain * float(np.median(sigma)):
                z, theta, val, accepted = zn, tn, vn, True
                if step == 1:
                    first_theta = theta
                path.append({"step": step, "ell": float(ell), "val": val,
                             "norm_z": float(np.linalg.norm(z))})
                break
        if not accepted:
            break
    return {"start": name, "val": val, "z": z, "theta": theta, "path": path,
            "first_theta": first_theta, "time_s": time.time() - t_start}


# S1 (paper_plan.md, "Speed-ups"): ascend's starts in parallel, one process per
# start at ONE torch thread (multi-threaded torch slowed retrains 33-120x on
# some nodes). FOCP_WORKERS = 1 (default) runs them serially in this process.
# Each start runs the same operations either way, so on one machine the result
# is bit-identical; the best start is picked in the same order.
WORKERS = int(os.environ.get("FOCP_WORKERS", "1"))
_POOL = None


def _worker_init():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)


def _pool(n):
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"),
                                    initializer=_worker_init)
    return _POOL


def ascend(model, x, ybar, sigma, R, theta0, starts, lam_rel, sign=SIGN,
           max_steps=20, halvings=5, min_gain=1e-3, log=None, workers=None, box=None, warm=True):
    """Monotone projected gradient ascent of sign * h(x; T(ybar + sigma z)) over
    ||z|| <= R. Steps: z' = Proj(z + l d), l = inf (the jump R d), R, R/2, ...;
    accept the first z' whose value beats the current by min_gain * sigma.
    Starts run in parallel when workers (default FOCP_WORKERS) > 1. box = (lo, hi)
    keeps the relabeled labels in their bounds (SS2's rates in [0, 1])."""
    X = np.atleast_2d(x)
    workers = WORKERS if workers is None else workers
    common = (lam_rel, sign, max_steps, halvings, min_gain, box, warm)
    if workers > 1 and len(starts) > 1:
        futs = [_pool(workers).submit(_ascend_start, model, X, ybar, sigma, R, theta0, name, z0, *common)
                for name, z0 in starts]
        recs = [f.result() for f in futs]
    else:
        recs = [_ascend_start(model, X, ybar, sigma, R, theta0, name, z0, *common)
                for name, z0 in starts]
    best = None
    for rec in recs:
        if log is not None:
            log(rec)
        if best is None or rec["val"] > best["val"]:
            best = rec
    best["starts"] = [[r["start"], r["val"], r["time_s"], len(r["path"]) - 1] for r in recs]
    return best


# --------------------------------------------------------------------------
# The nominal problem with the end-to-end network embedded (part of I13)
# --------------------------------------------------------------------------
def solve_nominal(inst, model, theta, cost, shift=0.0, cuts=(), tau=0.0, limit=TIME_LIMIT, hull=None, start=None):
    """min c'x s.t. h(x; theta) >= 50 + shift and, for each cut model,
    h(x; theta_cut) >= 50 + tau (the reactor's floor, restricted by tau).
    hull: rows (original scale) whose convex hull x must lie in (OptiCL's trust
    region: x = sum_i lam_i X_i, lam >= 0, sum lam = 1)."""
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = limit
    if os.environ.get("GRB_THREADS"):
        m.Params.Threads = int(os.environ["GRB_THREADS"])
    d = len(model.lb)
    u = m.addVars(d, lb=-1.0, ub=1.0)
    span = model.ub - model.lb
    x = [model.lb[i] + 0.5 * span[i] * (u[i] + 1.0) for i in range(d)]
    for dc in inst.domain_constraints:
        m.addConstr(gp.quicksum(float(dc.coeffs[i]) * x[i] for i in range(d)) <= dc.rhs)
    m.addConstr(model.gurobi_out(m, u, theta) >= PRODUCT_FLOOR + shift)
    for th in cuts:
        m.addConstr(model.gurobi_out(m, u, th) >= PRODUCT_FLOOR + tau)
    if hull is not None:
        lam = m.addVars(len(hull), lb=0.0)
        m.addConstr(lam.sum() == 1.0)
        for i in range(d):
            m.addConstr(x[i] == gp.quicksum(float(hull[j, i]) * lam[j] for j in range(len(hull))))
    m.setObjective(gp.quicksum(float(cost[i]) * x[i] for i in range(d)), GRB.MINIMIZE)
    if start is not None:              # a partial MIP start on the decision (probe_multi's net_master)
        us = 2.0 * (np.asarray(start) - model.lb) / span - 1.0
        for i in range(d):
            u[i].Start = float(us[i])
    m.optimize()
    if m.SolCount == 0:
        return None, int(m.Status)
    uu = np.clip(np.array([u[i].X for i in range(d)]), -1, 1)
    return model.lb + 0.5 * span * (uu + 1.0), int(m.Status)


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_f0_affine(args):
    """F0(i): on ridge with fixed features the machinery must reproduce the RC."""
    inst, md, sigma = setup()
    ybar = noisy_labels(md, sigma, args.seed, args.redraw)
    Xs = domain_sample(inst.variable_lb, inst.variable_ub, inst, 2000, seed=0)
    pts = Xs[np.random.default_rng(1).choice(len(Xs), 5, replace=False)]
    out = []
    for name in ("cubic", "net_frozen"):
        cr = build(name, inst, md, sigma, frozen_labels(md, sigma))
        model = RidgeModel(cr, md.X_train)
        theta0, _ = model.train(ybar)
        sens = Sensitivity(model, theta0, ybar)
        G = sens.dh_dy(pts, 0.0)                                # n x 5
        dphi = cr.features(pts) - cr.phibar
        S = 1.0 / cr.n + (dphi @ cr.H).T                         # s(x), n x 5
        rel = float(np.abs(G - S).max() / np.abs(S).max())
        print(f"{name}: max |implicit - s(x)| / max |s(x)| = {rel:.2e} "
              f"(Hessian {sens.time:.1f}s)", flush=True)
        R = args.R
        for j, x in enumerate(pts):
            snorm = float(cr.snorm(x)[0])
            best = ascend(model, x, ybar, sigma, R, theta0, [("zero", np.zeros(cr.n))],
                          lam_rel=0.0)
            h0 = float(model.predict(x[None], theta0)[0])
            drop = h0 - float(model.predict(x[None], best["theta"])[0])
            steps = len(best["path"]) - 1
            row = {"model": name, "point": j, "R_sigma": R, "rel_grad_err": rel,
                   "drop": drop, "rc_margin": R * sigma * snorm,
                   "drop_minus_margin": drop - R * sigma * snorm,
                   "accepted_steps": steps,
                   "first_ell": best["path"][1]["ell"] if steps else None}
            out.append(row)
            print(f"  point {j}: drop {drop:.6f}  R*sigma*||s|| {R*sigma*snorm:.6f}  "
                  f"diff {drop - R*sigma*snorm:.2e}  accepted steps {steps}", flush=True)
    _save(f"f0_affine_r{args.redraw}.json", out)


def stage_f0_grad(args):
    """F0(ii): implicit gradient against finite differences of retraining."""
    inst, md, sigma = setup()
    ybar = noisy_labels(md, sigma, args.seed, args.redraw)
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=args.alpha)
    theta0, info0 = model.cold_fit(ybar, seed=args.redraw)
    print(f"theta0: p={model.p}, nit {info0['nit']}, max|grad| {info0['gmax']:.1e}, "
          f"ok {info0['ok']}, pinned {info0['pinned']}, {info0['time']:.1f}s "
          f"({info0['msg']})", flush=True)
    if not info0["ok"]:
        raise SystemExit("theta0: L-BFGS-B hit its iteration cap")

    cost = cost_vectors("paper", args.redraw + 1, inst)[args.redraw]
    x_nom, st = solve_nominal(inst, model, theta0, cost)
    x_tight, st2 = solve_nominal(inst, model, theta0, cost, shift=args.tighten)
    Xs = domain_sample(inst.variable_lb, inst.variable_ub, inst, 20000, seed=0)
    hs = model.predict(Xs, theta0)
    near = Xs[np.abs(hs - PRODUCT_FLOOR) < 1.0]
    rnd = near[np.random.default_rng(2).choice(len(near), 3, replace=False)]
    pts = np.vstack([x_nom, x_tight, rnd])
    labels = ["nominal", f"tightened_{args.tighten:g}", "near_1", "near_2", "near_3"]
    print(f"nominal status {st}, h={model.predict(x_nom[None], theta0)[0]:.3f}, "
          f"ODE {ode_flow(inst, x_nom):.3f}; tightened status {st2}", flush=True)

    sens = Sensitivity(model, theta0, ybar)
    print(f"Hessian + mixed derivative {sens.time:.1f}s; eigenvalues min "
          f"{sens.w.min():.2e}, max {sens.w.max():.2e}, tr/p {sens.trace_p:.2e}, "
          f"# below 1e-10*max: {(sens.w < 1e-10 * sens.w.max()).sum()}", flush=True)
    G = {lr: sens.dh_dy(pts, lr) for lr in LAM_GRID if (sens.w + lr * sens.trace_p).min() > 0}

    rows = np.sort(np.random.default_rng(3).choice(model.n, args.fd_rows, replace=False)) \
        if args.fd_rows < model.n else np.arange(model.n)
    FD = np.zeros((len(rows), len(pts)))
    times, bad = [], 0
    for a, i in enumerate(rows):
        vals = []
        for s in (+1, -1):
            y = ybar.copy()
            y[i] += s * args.h
            th, info = model.train(y, theta0)
            times.append(info["time"])
            bad += not info["ok"]
            vals.append(model.predict(pts, th))
        FD[a] = (vals[0] - vals[1]) / (2 * args.h)
        if (a + 1) % 50 == 0:
            print(f"  FD {a+1}/{len(rows)} rows, {np.mean(times):.2f}s per fit, "
                  f"{bad} fits above tolerance", flush=True)

    res = {"redraw": args.redraw, "h": args.h, "fd_rows": len(rows), "p": model.p,
           "theta0": info0, "fit_time_mean": float(np.mean(times)),
           "fits_above_tol": bad, "eig_min": float(sens.w.min()),
           "eig_max": float(sens.w.max()), "trace_over_p": sens.trace_p,
           "points": labels, "x": pts.tolist(), "lam": []}
    print(f"\nh = {args.h} flow units, {len(rows)} rows; cosine / norm ratio "
          f"(implicit / FD) per point")
    for lr, Gl in G.items():
        Gs = Gl[rows]
        cos = [float(Gs[:, j] @ FD[:, j] / (np.linalg.norm(Gs[:, j]) * np.linalg.norm(FD[:, j])))
               for j in range(len(pts))]
        ratio = [float(np.linalg.norm(Gs[:, j]) / np.linalg.norm(FD[:, j]))
                 for j in range(len(pts))]
        ok = all(c >= 0.99 for c in cos) and all(abs(r - 1) <= 0.05 for r in ratio)
        res["lam"].append({"lam_rel": lr, "cos": cos, "ratio": ratio, "pass": ok})
        print(f"  lam_rel {lr:7.0e}: cos " + " ".join(f"{c:.4f}" for c in cos)
              + " | ratio " + " ".join(f"{r:.3f}" for r in ratio) + f"  {'PASS' if ok else ''}")
    res["fd_norm"] = [float(np.linalg.norm(FD[:, j])) for j in range(len(pts))]
    _save(f"f0_grad_r{args.redraw}_h{args.h:g}_n{len(rows)}.json", res)
    np.savez(os.path.join(OUT_DIR, f"f0_grad_r{args.redraw}_h{args.h:g}_n{len(rows)}.npz"),
             rows=rows, FD=FD, theta0=theta0,
             **{f"G_{lr:g}": Gl[rows] for lr, Gl in G.items()})


def stage_f0_dir(args):
    """F0(ii), directional form. Per-row finite differences are below the
    training map's own noise (one label of 1,000 moves h less than retraining
    on the SAME labels does), so test the implicit gradient where the ascent
    uses it: retrain along the direction that should lower h(x*) fastest, at
    whitened steps t (Delta y = sigma t d), against -t sigma ||g||, and along
    random directions at t = R."""
    inst, md, sigma = setup()
    ybar = noisy_labels(md, sigma, args.seed, args.redraw)
    cost = cost_vectors("paper", args.redraw + 1, inst)[args.redraw]
    cr = build("net_frozen", inst, md, sigma, frozen_labels(md, sigma))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=args.alpha)
    theta0, info0 = model.cold_fit(ybar, seed=args.redraw)
    x, st = solve_nominal(inst, model, theta0, cost)
    X = x[None]
    h0 = float(model.predict(X, theta0)[0])
    tz, _ = model.train(ybar, theta0)
    sens = Sensitivity(model, theta0, ybar)
    lam_rel = max(1e-8, -2.0 * sens.w.min() / sens.trace_p)   # smallest that makes H + lam I PD, x2
    g = sens.dh_dy(X, lam_rel)[:, 0]
    d = -g / np.linalg.norm(g)
    res = {"redraw": args.redraw, "alpha": args.alpha, "theta0": info0, "x": x.tolist(),
           "h0": h0, "ode": ode_flow(inst, x), "drift": float(model.predict(X, tz)[0]) - h0,
           "eig_min": float(sens.w.min()), "lam_rel": lam_rel,
           "sigma_gnorm": float(sigma * np.linalg.norm(g)),
           "frozen_rc_margin_R": float(args.R * sigma * cr.snorm(x)[0]),
           "along": [], "random": []}
    print(f"alpha {args.alpha}: h(x*) {h0:.3f}, ODE {res['ode']:.3f}, drift {res['drift']:+.4f}, "
          f"eig min {res['eig_min']:.1e}, sigma||g|| {res['sigma_gnorm']:.4f}, "
          f"frozen-net RC margin {res['frozen_rc_margin_R']:.4f}", flush=True)
    for t in [0.5, 1.0, 2.0, args.R]:
        th, inf = model.train(ybar + sigma * t * d, theta0)
        dh = float(model.predict(X, th)[0]) - h0
        res["along"].append({"t": t, "dh": dh, "linear": -t * res["sigma_gnorm"], "ok": inf["ok"]})
        print(f"  along -g, t={t}: dh {dh:+.4f}, linear {-t * res['sigma_gnorm']:+.4f}", flush=True)
    rng = np.random.default_rng(5)
    for _ in range(6):
        v = rng.standard_normal(model.n)
        th, _ = model.train(ybar + sigma * args.R * v / np.linalg.norm(v), theta0)
        res["random"].append(float(model.predict(X, th)[0]) - h0)
    print(f"  random directions, t={args.R}: " + " ".join(f"{v:+.4f}" for v in res["random"]))
    _save(f"f0_dir_r{args.redraw}_a{args.alpha:g}.json", res)


def chosen_alpha():
    path = os.path.join(OUT_DIR, "cv_alpha.json")
    if not os.path.exists(path):
        raise SystemExit("run --stage cv_alpha first (the network's alpha is chosen by CV)")
    return float(json.load(open(path))["chosen"])


def stage_f1(args):
    """F1: does ascent beyond the first step find worse relabelings?

    End-to-end network at the CV-chosen alpha, one redraw, at the nominal
    decision x0 and at one robust iterate x1 (the master with the cut from
    x0's separation). At each point, the drop of h(x) in sigma units under:
      linearized  one step from zero, z = R d (d from the implicit gradient)
      ascent      I12 from zero + 4 random starts on the sphere
      bank        the worst of B random relabelings on the sphere ||z|| = R
      true        retraining on the clean labels, Delta y = -e (outside the
                  ball: ||e||/sigma ~ sqrt(n)), the noise's actual effect
      cold        sklearn cold fits with other seeds on the same labels:
                  training randomness, against which the rest is read
    plus d_eff, the numerical rank of the linearized sensitivities over the
    domain. Resumable per point."""
    inst, md, sigma = setup()
    alpha = args.alpha if args.alpha_set else chosen_alpha()
    torch.set_num_threads(args.threads)
    k = args.redraw
    ybar = noisy_labels(md, sigma, args.seed, k)
    cost = cost_vectors("paper", k + 1, inst)[k]
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
    theta0, info0 = model.cold_fit(ybar, seed=k)
    tag = f"f1_r{k}_a{alpha:g}"
    path = os.path.join(OUT_DIR, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {"points": []}
    res.update(redraw=k, alpha=alpha, R=args.R, B=args.bank, theta0=info0)
    R, tau = args.R, 0.05 * sigma
    rng = np.random.default_rng([args.seed, k, 7])

    def drop(x, th):
        return (float(model.predict(x[None], theta0)[0])
                - float(model.predict(x[None], th)[0])) / sigma

    x0, st0 = solve_nominal(inst, model, theta0, cost)
    xs, best0 = [("x0", x0)], None
    done = {p["name"] for p in res["points"]}
    for name in ("x0", "x1"):
        if name == "x1":
            if best0 is None:      # x0 came from the file: redo its separation from zero
                best0 = ascend(model, x0, ybar, sigma, R, theta0,
                               [("zero", np.zeros(model.n))], args.lam_rel)
                res["x1_cut_from"] = "zero start only (resumed run)"
            x1, st1 = solve_nominal(inst, model, theta0, cost, cuts=[best0["theta"]], tau=tau)
            if x1 is None:
                res["x1_status"] = st1
                break
            xs.append(("x1", x1))
        x = dict(xs)[name]
        if name in done:
            continue
        t0 = time.time()
        p = {"name": name, "x": x.tolist(), "h": float(model.predict(x[None], theta0)[0]),
             "ode": ode_flow(inst, x)}
        log = []
        starts = [("zero", np.zeros(model.n))]
        for j in range(args.n_random):
            v = rng.standard_normal(model.n)
            starts.append((f"random{j}", R * v / np.linalg.norm(v)))
        best = ascend(model, x, ybar, sigma, R, theta0, starts, args.lam_rel, max_steps=args.max_steps,
                      log=lambda r: log.append(r))
        zero = next(r for r in log if r["start"] == "zero")
        # from zero the first accepted step is always the jump z = R d0
        p["linearized"] = drop(x, zero["first_theta"])
        p["ascent"] = drop(x, best["theta"])
        p["starts"] = [{"start": r["start"], "drop": drop(x, r["theta"]),
                        "steps": len(r["path"]) - 1} for r in log]
        if name == "x0":
            best0 = best
        bank = []
        for _ in range(args.bank):
            v = rng.standard_normal(model.n)
            th, inf = model.train(ybar + sigma * R * v / np.linalg.norm(v), theta0)
            if inf["ok"]:
                bank.append(drop(x, th))
        p["bank_max"] = float(np.max(bank))
        p["bank_q"] = np.quantile(bank, [0.5, 0.9, 0.99]).tolist()
        th_true, _ = model.train(md.y_true, theta0)
        p["true"] = drop(x, th_true)
        p["true_norm_sigma"] = float(np.linalg.norm(md.y_true - ybar) / sigma)
        p["cold"] = []
        for s in range(1, args.cold + 1):
            th_c, _ = model.cold_fit(ybar, seed=k + 1000 * s)
            p["cold"].append(drop(x, th_c))
        p["time_s"] = time.time() - t0
        res["points"].append(p)
        print(f"{tag} {name}: h {p['h']:.2f} ODE {p['ode']:.2f} | drop/sigma: linearized "
              f"{p['linearized']:.3f}, ascent {p['ascent']:.3f}, bank max {p['bank_max']:.3f}, "
              f"true {p['true']:.3f}, cold {np.round(p['cold'], 3)} ({p['time_s']/60:.0f} min)",
              flush=True)
        _save(tag + ".json", res)
    if "d_eff" not in res:
        Xs = domain_sample(inst.variable_lb, inst.variable_ub, inst, 5000, seed=0)[:500]
        S = Sensitivity(model, theta0, ybar).dh_dy(Xs, args.lam_rel)     # n x 500
        sv = np.linalg.svd(S, compute_uv=False)
        res["d_eff_rank"] = int((sv > 1e-6 * sv[0]).sum())
        res["d_eff"] = float(sv.sum() ** 2 / (sv ** 2).sum())   # participation ratio
        res["d_eff_90"] = int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.9) + 1)
        print(f"{tag}: d_eff rank {res['d_eff_rank']}, participation {res['d_eff']:.1f}, "
              f"90% energy {res['d_eff_90']}", flush=True)
    _save(tag + ".json", res)


def stage_f0_loop(args):
    """F0(iii): the cutting-plane loop on ridge with fixed features. Separation
    is exact in one step there (F0(i)) and each cut is linear in phi(x), so as
    tau -> 0 the loop's decision and objective must converge to the RC's own
    cone solution at the same radius. Master: the nominal row h(x) >= 50 and
    every cut h(x; theta_cut) >= 50 + tau (restriction); separation tests
    against 50; cuts accumulate; at most 100 master solves."""
    from probe_rc_ridge import base_model, solve_rc, _x_of
    inst, md, sigma = setup()
    k = args.redraw
    ybar = noisy_labels(md, sigma, args.seed, k)
    cost = cost_vectors("paper", k + 1, inst)[k]
    R = args.R
    out = []
    for name in ("net_frozen", "cubic"):
        cr = build(name, inst, md, sigma, frozen_labels(md, sigma))
        model = RidgeModel(cr, md.X_train)
        theta0, _ = model.train(ybar)
        rc = solve_rc(cr, inst, (theta0[0], theta0[1:]), R * sigma, cost)
        print(f"{name}: RC at R={R} sigma: obj {rc['obj']:.5f} status {rc['status']}", flush=True)
        for tau_s in [0.5, 0.2, 0.05, 0.01, 0.001]:
            tau = tau_s * sigma
            cuts, it, t0 = [], 0, time.time()
            while it < 100:
                it += 1
                m, u, xv, dphi, _ = base_model(cr, inst)
                lin = lambda th: th[0] + gp.quicksum(float(th[1 + j]) * dphi[j] for j in range(cr.p))
                m.addConstr(lin(theta0) >= PRODUCT_FLOOR)
                for th in cuts:
                    m.addConstr(lin(th) >= PRODUCT_FLOOR + tau)
                m.setObjective(gp.quicksum(float(cost[i]) * xv[i] for i in range(cr.d)), GRB.MINIMIZE)
                m.optimize()
                if m.SolCount == 0:
                    break
                x = _x_of(cr, u)
                best = ascend(model, x, ybar, sigma, R, theta0, [("zero", np.zeros(cr.n))],
                              lam_rel=0.0)
                worst = float(model.predict(x[None], best["theta"])[0])
                if worst >= PRODUCT_FLOOR - 1e-9:
                    break
                cuts.append(best["theta"])
            obj = float(cost @ x)
            rc_slack = float(model.predict(x[None], theta0)[0] - R * sigma * cr.snorm(x)[0]) - PRODUCT_FLOOR
            row = {"model": name, "redraw": k, "R_sigma": R, "tau_sigma": tau_s, "iters": it,
                   "cuts": len(cuts), "obj": obj, "obj_rc": rc["obj"],
                   "rel_obj_gap": (obj - rc["obj"]) / abs(rc["obj"]),
                   "x_dist": float(np.linalg.norm((x - rc["x"]) / (inst.variable_ub - inst.variable_lb))),
                   "rc_slack_at_x": rc_slack, "time_s": time.time() - t0}
            out.append(row)
            print(f"  tau {tau_s:g} sigma: {it} solves, {len(cuts)} cuts, obj {obj:.5f} "
                  f"(gap {row['rel_obj_gap']:+.2e}), |x - x_RC| {row['x_dist']:.2e}, "
                  f"RC slack at x {rc_slack:+.4f}", flush=True)
    _save(f"f0_loop_r{k}.json", out)


TRUTH_NET = os.path.join(OUT_DIR, "ss1_truth_net.npz")
TRUTH_SEED = 12345


class TruthNet:
    """SS1 arm (ii)'s truth: a (32, 32) network fitted once to the noise-free
    ODE labels, at the model's alpha, so the model class contains the truth."""

    def __init__(self, inst, md):
        z = np.load(TRUTH_NET)
        self.model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, md.y_true,
                              alpha=float(z["alpha"]))
        self.model.mu, self.model.sd = float(z["mu"]), float(z["sd"])
        self.theta = z["theta"]

    def __call__(self, X):
        return self.model.predict(np.atleast_2d(X), self.theta)


def stage_truth_net(args):
    """I14 (SS1 arm ii): fit and save the truth network."""
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    m = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, md.y_true, alpha=alpha)
    theta, info = m.cold_fit(md.y_true, seed=TRUTH_SEED)
    pred = m.predict(md.X_train, theta)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(TRUTH_NET, theta=theta, mu=m.mu, sd=m.sd, alpha=alpha, seed=TRUTH_SEED)
    Xs = domain_sample(inst.variable_lb, inst.variable_ub, inst, 2000, seed=0)
    ode = np.array([ode_flow(inst, x) for x in Xs[:300]])
    print(f"truth net (alpha {alpha:g}): train RMSE vs ODE {np.sqrt(np.mean((pred - md.y_true)**2)):.3f}, "
          f"domain RMSE vs ODE (300 pts) {np.sqrt(np.mean((m.predict(Xs[:300], theta) - ode)**2)):.3f}, "
          f"{info['msg']}", flush=True)


def arm_truth(arm, inst, md):
    """(clean training labels y*, truth function x -> flow) for SS1's arm."""
    if arm == "ode":
        return md.y_true, lambda x: ode_flow(inst, x)
    t = TruthNet(inst, md)
    return t(md.X_train), lambda x: float(t(x)[0])


def fits_for(model, arm, k, ybar, ystar):
    """theta0 = cold fit on ybar, the clean-label reference T(y*) from theta0 and a
    cold-start clean fit, computed once per (arm, redraw) and stored. The cold fit
    is not reproducible across cluster nodes (BLAS kernels; chaotic L-BFGS-B
    paths), so a restarted task, or a later stage on the same redraw, must reload
    them rather than refit: job 30384811 refit theta0 after preemption and 9
    runs mixed two nominal networks."""
    path = os.path.join(OUT_DIR, f"fits_{arm}_r{k}_a{model.alpha:g}.npz")
    if POLISH:      # fix A on the stored theta0: polished copy, clean fit from it
        ppath = path.replace(".npz", "_pol.npz")
        if os.path.exists(ppath):
            z = np.load(ppath)
            return z["theta0"], z["th_clean"], z["th_cold"]
        if not os.path.exists(path):
            raise SystemExit(f"{path} missing: FOCP_POLISH polishes the stored theta0")
        z = np.load(path)
        theta0, info = polish(model, ybar, z["theta0"])
        th_clean, _ = model.train(ystar, theta0)
        np.savez(ppath, theta0=theta0, th_clean=th_clean, th_cold=z["th_cold"],
                 info=json.dumps(info), job=os.environ.get("SLURM_JOB_ID", "local"))
        print(f"polish {arm} r{k}: {info}", flush=True)
        return theta0, th_clean, z["th_cold"]
    if os.path.exists(path):
        z = np.load(path)
        return z["theta0"], z["th_clean"], z["th_cold"]
    import socket
    theta0, _ = model.cold_fit(ybar, seed=k)
    th_clean, _ = model.train(ystar, theta0)            # the guarantee's reference
    th_cold, _ = model.cold_fit(ystar, seed=k + 500)    # beside it: a cold-start clean fit
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(path, theta0=theta0, th_clean=th_clean, th_cold=th_cold,
             host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID", "local"))
    return theta0, th_clean, th_cold


def stage_radius_c(args):
    """Radius (c) by ENUMERATION (a lower bound on each draw's maximum).

    For N noise draws e' ~ N(0, sigma^2 I): retrain on ybar + e' from theta0 and
    W = max over a domain sample of [h(x; T(ybar + e')) - h(x; theta0)] / ||s(x)||,
    s(x) = sigma * d h(x) / dy at theta0 (whitened linearized sensitivity). R is
    the ceil((N+1)(1-eps))-th smallest W. The sign is "noisy minus clean": the
    direction in which an RC-feasible decision violates the clean-label model of
    a lower-bound constraint. Resumable per draw; the Gurobi bound on a few
    draws (enumeration gap) is a separate stage."""
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    k = args.redraw
    ystar, _ = arm_truth(args.arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(len(ystar))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
    theta0, _, _ = fits_for(model, args.arm, k, ybar, ystar)
    sfx = ""
    if getattr(args, "sigma_hat", False):    # the method's sigma: estimated (recipe step 1)
        sigma = sigma_hat_for(args.arm, k, alpha, md.X_train, inst.variable_lb, inst.variable_ub, ybar)
        sfx = "_sh"
    sfx += "_pol" if POLISH else ""
    Xs = domain_sample(inst.variable_lb, inst.variable_ub, inst, args.n_sample, seed=0)
    sens = Sensitivity(model, theta0, ybar)
    snorm = np.concatenate([sigma * np.linalg.norm(sens.dh_dy(Xs[i:i + 2000], args.lam_rel), axis=0)
                            for i in range(0, len(Xs), 2000)])
    h0 = model.predict(Xs, theta0)
    tag = f"radius_c_{args.arm}_r{k}_a{alpha:g}{sfx}"
    path = os.path.join(OUT_DIR, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {"W": [], "argmax": [], "fit": []}
    res.update(arm=args.arm, redraw=k, alpha=alpha, n_sample=len(Xs), eps=args.eps, sigma=sigma,
               snorm_median=float(np.median(snorm)), snorm_max=float(snorm.max()),
               lam_rel=sens.auto_lam_rel() if args.lam_rel is None else args.lam_rel)
    t0 = time.time()
    for i in range(len(res["W"]), args.n_draws):
        e = sigma * np.random.default_rng([args.seed, k, 11, i]).standard_normal(model.n)
        th, info = model.train(ybar + e, theta0)
        ratio = (model.predict(Xs, th) - h0) / snorm
        j = int(np.argmax(ratio))
        res["W"].append(float(ratio[j]))
        res["argmax"].append(Xs[j].tolist())
        res["fit"].append({"nit": info["nit"], "ok": info["ok"], "time": info["time"]})
        if (i + 1) % 10 == 0 or i + 1 == args.n_draws:
            _save(tag + ".json", res)
            print(f"{tag}: {i+1}/{args.n_draws} draws, {(time.time()-t0)/60:.1f} min", flush=True)
    W = np.sort(res["W"])
    kk = int(np.ceil((len(W) + 1) * (1 - args.eps)))
    res["R"] = float(W[min(kk, len(W)) - 1])
    _save(tag + ".json", res)
    print(f"{tag}: R = {res['R']:.3f} sigma from {len(W)} draws (median W {np.median(W):.3f}); "
          f"||s|| median {res['snorm_median']:.3f}", flush=True)


def stage_radius_gap(args):
    """Gap-aware radius (c) (adopted, JS 2026-12-02; probe_multi.py has the
    argument). The same draws as radius_c (seeds [seed, k, 11, i], deterministic
    retrains from theta0), so W is recomputed and must match the committed
    radius_c file; and W_gap = the max of g(x) / ||s(x)|| over the domain points
    where the draw's adverse change a(x) = h(x; T(ybar + e')) - h0(x) (radius_c's
    "noisy minus clean" sign) exceeds the slack g(x) = h0(x) - 50 >= 0 of the
    floor (0 if none). Writes radius_c_<arm>_r<k>_a<alpha><sfx>_gap.json with W,
    W_gap, R and R_gap."""
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    k = args.redraw
    ystar, _ = arm_truth(args.arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(len(ystar))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
    theta0, _, _ = fits_for(model, args.arm, k, ybar, ystar)
    sfx = ""
    if getattr(args, "sigma_hat", False):
        sigma = sigma_hat_for(args.arm, k, alpha, md.X_train, inst.variable_lb, inst.variable_ub, ybar)
        sfx = "_sh"
    sfx += "_pol" if POLISH else ""
    Xs = domain_sample(inst.variable_lb, inst.variable_ub, inst, args.n_sample, seed=0)
    sens = Sensitivity(model, theta0, ybar)
    snorm = np.concatenate([sigma * np.linalg.norm(sens.dh_dy(Xs[i:i + 2000], args.lam_rel), axis=0)
                            for i in range(0, len(Xs), 2000)])
    h0 = model.predict(Xs, theta0)
    g = h0 - PRODUCT_FLOOR
    tag = f"radius_c_{args.arm}_r{k}_a{alpha:g}{sfx}_gap"
    path = os.path.join(OUT_DIR, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {"W": [], "W_gap": [], "n_hit": []}
    res.update(arm=args.arm, redraw=k, alpha=alpha, n_sample=len(Xs), eps=args.eps, sigma=sigma,
               n_feasible=int((g >= 0).sum()))
    t0 = time.time()
    for i in range(len(res["W"]), args.n_draws):
        e = sigma * np.random.default_rng([args.seed, k, 11, i]).standard_normal(model.n)
        th, info = model.train(ybar + e, theta0)
        a = model.predict(Xs, th) - h0
        res["W"].append(float((a / snorm).max()))
        hit = (g >= 0) & (a > g)
        res["W_gap"].append(float((g[hit] / snorm[hit]).max()) if hit.any() else 0.0)
        res["n_hit"].append(int(hit.sum()))
        if (i + 1) % 20 == 0 or i + 1 == args.n_draws:
            _save(tag + ".json", res)
            print(f"{tag}: {i+1}/{args.n_draws} draws, {(time.time()-t0)/60:.1f} min", flush=True)
    kk = min(int(np.ceil((len(res["W"]) + 1) * (1 - args.eps))), len(res["W"]))
    res["R"] = float(np.sort(res["W"])[kk - 1])
    res["R_gap"] = float(np.sort(res["W_gap"])[kk - 1])
    old = os.path.join(OUT_DIR, f"radius_c_{args.arm}_r{k}_a{alpha:g}{sfx}.json")
    if os.path.exists(old):
        Wo = json.load(open(old))["W"]
        n_ = min(len(Wo), len(res["W"]))
        res["W_match_maxabs"] = float(np.max(np.abs(np.array(Wo[:n_]) - np.array(res["W"][:n_]))))
    _save(tag + ".json", res)
    print(f"{tag}: R {res['R']:.3f}, R_gap {res['R_gap']:.3f} (W vs committed: max |diff| "
          f"{res.get('W_match_maxabs', float('nan')):.2e})", flush=True)


def stage_radius_refine(args):
    """How much does enumeration understate radius (c)? For the draws ranked
    highest by enumeration (the order statistic R is their 20th largest at
    N = 200, eps = 0.1), retrain on the same noise and maximize the ratio over
    x by local search (SLSQP on the scaled design with the domain constraints,
    from the 10 best enumerated points), then recompute R. A better LOWER
    bound, not a certificate: it measures the gap enumeration leaves."""
    from scipy.optimize import minimize as sp_min
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    k = args.redraw
    tag = f"radius_c_{args.arm}_r{k}_a{alpha:g}"
    rad = json.load(open(os.path.join(OUT_DIR, tag + ".json")))
    ystar, _ = arm_truth(args.arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(len(ystar))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
    theta0, _, _ = fits_for(model, args.arm, k, ybar, ystar)
    sens = Sensitivity(model, theta0, ybar)
    lam = (sens.auto_lam_rel() if args.lam_rel is None else args.lam_rel) * sens.trace_p
    # whitened sensitivity s(x) = sigma * A grad_theta h(x), A = -L_ty' (H + lam I)^-1
    A = -sigma * (sens.Lty.T @ sens.Q) / (sens.w + lam)[None, :] @ sens.Q.T     # n x p
    lb, ub = inst.variable_lb, inst.variable_ub
    th0_t = torch.tensor(theta0)
    cons = [{"type": "ineq", "fun": (lambda u, dc=dc: dc.rhs - dc.coeffs @ (lb + 0.5 * (ub - lb) * (u + 1)))}
            for dc in inst.domain_constraints]
    Xs = domain_sample(lb, ub, inst, rad["n_sample"], seed=0)
    h0 = model.predict(Xs, theta0)
    snorm_all = np.concatenate([sigma * np.linalg.norm(sens.dh_dy(Xs[i:i + 2000], args.lam_rel), axis=0)
                                for i in range(0, len(Xs), 2000)])

    def ratio_fn(theta_e):
        the_t = torch.tensor(theta_e)

        def f(u):
            x = lb + 0.5 * (ub - lb) * (np.clip(u, -1, 1) + 1)
            Z = model.features_t(x[None])
            num = float(model.pred_t(Z, the_t)[0] - model.pred_t(Z, th0_t)[0])
            g = torch.func.jacrev(lambda t: model.pred_t(Z, t))(th0_t).numpy()[0]
            return -num / np.linalg.norm(A @ g)
        return f

    W = np.array(rad["W"])
    top = np.argsort(-W)[:args.refine_top]
    refined = W.copy()
    rows = []
    for i in top:
        e = sigma * np.random.default_rng([args.seed, k, 11, int(i)]).standard_normal(model.n)
        th, _ = model.train(ybar + e, theta0)
        r_all = (model.predict(Xs, th) - h0) / snorm_all
        f = ratio_fn(th)
        best = -np.inf
        for j in np.argsort(-r_all)[:10]:
            u0 = scale(Xs[j], lb, ub)[0]
            out = sp_min(f, u0, method="SLSQP", bounds=[(-1, 1)] * len(lb), constraints=cons,
                         options={"maxiter": 200, "ftol": 1e-10})
            best = max(best, -out.fun if out.success or np.isfinite(out.fun) else -np.inf)
        refined[i] = max(W[i], best)
        rows.append({"draw": int(i), "W_enum": float(W[i]), "W_refined": float(refined[i]),
                     "W_enum_recomputed": float(r_all.max())})
        print(f"{tag} draw {i}: enum {W[i]:.4f} (recomputed {r_all.max():.4f}) -> refined {refined[i]:.4f}",
              flush=True)
    kk = int(np.ceil((len(W) + 1) * (1 - args.eps)))
    R_enum, R_ref = float(np.sort(W)[kk - 1]), float(np.sort(refined)[kk - 1])
    out = {"arm": args.arm, "redraw": k, "R_enum": R_enum, "R_refined": R_ref,
           "gap": R_ref - R_enum, "top": args.refine_top, "rows": rows}
    _save(f"radius_refine_{args.arm}_r{k}_a{alpha:g}.json", out)
    print(f"{tag}: R enum {R_enum:.4f} -> refined {R_ref:.4f} (gap {R_ref - R_enum:+.4f} sigma)", flush=True)


def stage_timing(args):
    """Fixed separation workload (arm ode, redraw 0): one Sensitivity (Hessian
    + mixed derivative), 10 retrains at the radius, one 3-step ascent from zero.
    Run at the thread count given by --threads; prints wall seconds per piece."""
    import socket
    inst, md, sigma = setup()
    torch.set_num_threads(args.threads)
    ystar, _ = arm_truth("ode", inst, md)
    ybar = ystar + sigma * np.random.default_rng([0, 0]).standard_normal(len(ystar))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=chosen_alpha())
    theta0, _ = model.cold_fit(ybar, seed=0)
    x, _ = solve_nominal(inst, model, theta0, cost_vectors("paper", 1, inst)[0])
    t0 = time.time(); Sensitivity(model, theta0, ybar); t_sens = time.time() - t0
    t0 = time.time()
    for j in range(10):
        g = np.random.default_rng([5, j]).standard_normal(model.n)
        model.train(ybar + sigma * 4.65 * g / np.linalg.norm(g), theta0)
    t_ret = (time.time() - t0) / 10
    t0 = time.time()
    ascend(model, x, ybar, sigma, 4.65, theta0, [("zero", np.zeros(model.n))], None, max_steps=3)
    t_asc = time.time() - t0
    print(f"TIMING host {socket.gethostname()} threads {args.threads} torch {torch.get_num_threads()} "
          f"OMP {os.environ.get('OMP_NUM_THREADS')}: sensitivity {t_sens:.1f}s, retrain {t_ret:.2f}s, "
          f"ascent(3 steps) {t_asc:.1f}s", flush=True)


def sigma_hat_for(arm, k, alpha, X, lb, ub, ybar, hidden=None, folds=5, prefix=""):
    """Recipe step 1 (paper_plan.md): sigma estimated from the out-of-fold
    residuals of the SAME network class (architecture, alpha), 5-fold, on the
    noisy labels: sqrt(mean squared OOF residual). Each fold is a cold fit
    (seed k + fold), so the estimate is stored once per (arm, redraw) and never
    refit (cold fits are not reproducible across nodes)."""
    path = os.path.join(OUT_DIR, f"{prefix}sigmahat_{arm}_r{k}_a{alpha:g}.json")
    if os.path.exists(path):
        return float(json.load(open(path))["sigma_hat"])
    from sklearn.model_selection import KFold
    oof = np.empty(len(ybar))
    kw = {} if hidden is None else {"hidden": hidden}
    for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=k).split(X)):
        mf = MLPModel(X[tr], lb, ub, ybar[tr], alpha=alpha, **kw)
        th, _ = mf.cold_fit(ybar[tr], seed=k + 100 * f)
        oof[te] = ybar[te] - mf.predict(X[te], th)
    sh = float(np.sqrt(np.mean(oof ** 2)))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"arm": arm, "redraw": k, "alpha": alpha, "folds": folds, "sigma_hat": sh,
                   "oof_mean": float(oof.mean()), "job": os.environ.get("SLURM_JOB_ID", "local")}, fh, indent=1)
    return sh


def radius_for(arm, k, alpha, sfx=""):
    path = os.path.join(OUT_DIR, f"radius_c_{arm}_r{k}_a{alpha:g}{sfx}.json")
    if not os.path.exists(path):
        raise SystemExit(f"no radius for arm {arm} redraw {k}: run --stage radius_c first")
    r = json.load(open(path))
    if "R" not in r:
        raise SystemExit(f"{path} is incomplete ({len(r['W'])} draws)")
    return float(r["R"])


def stage_f2(args):
    """F2 (pilot): the FO-CP loop on SS1 with the end-to-end network.

    Per (arm, redraw): radius (c) from radius_c (per redraw, enumeration),
    tau = 0.05 sigma, cuts enforced at 50 + tau and separation against 50
    (restriction of the right-hand side), cuts cumulative, at most 20 master
    solves, then the a posteriori attack (zero + 20 random starts, 50 steps,
    step down to R/256). Two separations: "multi" (zero, warm start from the
    tightest cut's relabeling, 4 random starts) and "one" (the linearized step
    alone). The final decision and the nominal one are judged against
    the clean-label model T(y*) from theta0 (the guarantee's reference), a
    cold-start clean fit (training randomness), and the arm's truth.
    Checkpointed per iteration (cuts saved), for mit_preemptable --requeue."""
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    k, arm = args.redraw, args.arm
    rsfx = ("_sh" if args.sigma_hat else "") + ("_pol" if POLISH else "")
    gsfx = "_gap" if args.radius == "gap" else ""
    if not args.R_set:
        rpath = os.path.join(OUT_DIR, f"radius_c_{arm}_r{k}_a{alpha:g}{rsfx}{gsfx}.json")
        if not os.path.exists(rpath) or "R" not in json.load(open(rpath)):
            (stage_radius_gap if gsfx else stage_radius_c)(args)     # resumable
    if args.R_set:
        R = args.R
    elif gsfx:
        R = float(json.load(open(os.path.join(OUT_DIR, f"radius_c_{arm}_r{k}_a{alpha:g}{rsfx}_gap.json")))["R_gap"])
    else:
        R = radius_for(arm, k, alpha, rsfx)
    if args.radius_eps is not None:     # a second target (2026-12-04): radius (c) at this eps,
        # read off the SAME stored draws (no new draws); checked against the stored R at 0.1
        rr = json.load(open(os.path.join(OUT_DIR, f"radius_c_{arm}_r{k}_a{alpha:g}{rsfx}.json")))
        W = np.sort(rr["W"])
        kq = lambda e: min(int(np.ceil((len(W) + 1) * (1 - e))), len(W))
        assert abs(W[kq(rr["eps"]) - 1] - rr["R"]) < 1e-9, "stored draws do not reproduce the stored R"
        R = float(W[kq(args.radius_eps) - 1])
    if args.r_scale is not None:        # radius grid (frontier): s x radius (c)
        R *= args.r_scale
    ystar, truth = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(len(ystar))   # data: true sigma
    sig_m = (sigma_hat_for(arm, k, alpha, md.X_train, inst.variable_lb, inst.variable_ub, ybar)
             if args.sigma_hat else sigma)                                  # the method's sigma
    tau = 0.05 * sig_m
    cost = cost_vectors("paper", k + 1, inst)[k]
    obj_range = float(np.abs(cost) @ (inst.variable_ub - inst.variable_lb))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
    theta0, th_clean, th_cold = fits_for(model, arm, k, ybar, ystar)
    # Model bias (B, 2026-12-02): the guarantee covers the clean-label model only.
    # (i) --bias-margin: the floor is raised by B = sqrt(max(0, sigma_hat^2 - sigma^2)),
    # the RMS of the 5-fold out-of-fold residuals beyond the KNOWN noise (sigma_hat is
    # recipe step 1's stored estimate), in the master, the cuts and the separation, so
    # FO-CP certifies h_clean >= 50 + B. (ii) --trust hull: the master keeps x in the
    # convex hull of the training designs (OptiCL's trust region).
    bias = 0.0
    if args.bias_margin:
        sh = sigma_hat_for(arm, k, alpha, md.X_train, inst.variable_lb, inst.variable_ub, ybar)
        bias = float(np.sqrt(max(0.0, sh ** 2 - sigma ** 2)))
    hull = md.X_train if args.trust == "hull" else None
    floor = PRODUCT_FLOOR + bias
    tag = f"f2_{arm}_r{k}_a{alpha:g}"
    if args.r_scale is not None:
        tag += f"_s{args.r_scale:g}"
    if args.radius_eps is not None:
        tag += f"_e{args.radius_eps:g}"
    tag += rsfx + gsfx + ("_bias" if args.bias_margin else "") + ("_hull" if hull is not None else "")
    if args.mip_start:                  # the uniform FO-CP protocol (JS, 2026-12-04): new files, _sb<inter>
        if not args.budget:
            raise SystemExit("--mip-start is the budgeted protocol: pass --budget 3600")
        tag += f"_sb{args.inter_limit:g}"
    tag += args.suffix
    path = os.path.join(OUT_DIR, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {"variants": {}}
    res.update(arm=arm, redraw=k, alpha=alpha, R=R, tau=tau, obj_range=obj_range,
               r_scale=args.r_scale, workers=WORKERS, lty=LTY, sigma_method=sig_m,
               device=DEVICE, radius=args.radius, budget=args.budget, bias_margin=bias, trust=args.trust,
               radius_eps=args.radius_eps, grb_threads=int(os.environ.get("GRB_THREADS", "1") or 1))

    def judge(x):
        return {"x": x.tolist(), "obj": float(cost @ x),
                "h": float(model.predict(x[None], theta0)[0]),
                "clean": float(model.predict(x[None], th_clean)[0]),
                "clean_cold": float(model.predict(x[None], th_cold)[0]),
                "truth": float(truth(x))}

    x_nom, st = solve_nominal(inst, model, theta0, cost)
    res["nominal"] = judge(x_nom)
    if bias or hull is not None:        # the fix alone, without FO-CP (nominal + margin B, in the hull)
        x_fx, st_fx = solve_nominal(inst, model, theta0, cost, shift=bias, hull=hull)
        res["nominal_fix"] = judge(x_fx) if x_fx is not None else {"status": st_fx}
    rng = np.random.default_rng([args.seed, k, 13])
    if args.mip_start:
        for variant in args.variants.split(","):
            _f2_protocol(args, res, tag, variant, inst, model, theta0, cost, ybar, sig_m, R, tau, bias, hull,
                         floor, judge, rng, arm, k, alpha)
        return
    for variant in args.variants.split(","):
        v = res["variants"].get(variant, {"iters": [], "done": False})
        if v["done"]:
            continue
        ck = os.path.join(OUT_DIR, f"{tag}_{variant}_cuts.npz")
        cuts, zs = [], []
        if os.path.exists(ck) and v["iters"]:
            z_ = np.load(ck)
            cuts, zs = list(z_["cuts"]), list(z_["zs"])
        x = None
        if len(v["iters"]) >= args.max_iter and not v["iters"][-1].get("infeasible"):
            # preempted after the last master solve but before the attack: re-solve
            # that master with the cuts it had (the checkpoint holds one more)
            x, _ = solve_nominal(inst, model, theta0, cost, shift=bias, cuts=cuts[:v["iters"][-1]["n_cuts"]],
                                 tau=tau + bias, hull=hull)
        # budget > 0 (2026-12-02, every method gets the same wall clock per
        # decision): the loop stops once masters and separation have used it, each
        # master gets the rest of it, and --max-iter is only a guard.
        used0 = v["iters"][-1].get("wall", 0.0) if v["iters"] else 0.0
        t_loop = time.time()
        while len(v["iters"]) < args.max_iter and (not args.budget or used0 + time.time() - t_loop < args.budget):
            t0 = time.time()
            lim = TIME_LIMIT if not args.budget else max(1.0, args.budget - (used0 + time.time() - t_loop))
            x, st = solve_nominal(inst, model, theta0, cost, shift=bias, cuts=cuts, tau=tau + bias, limit=lim,
                                  hull=hull)
            t_master = time.time() - t0
            if x is None:
                v["iters"].append({"status": st, "infeasible": True})
                break
            starts = [("zero", np.zeros(model.n))]
            if variant == "multi":
                if cuts:
                    hs = [float(model.predict(x[None], th)[0]) for th in cuts]
                    starts.append(("warm", zs[int(np.argmin(hs))]))
                for j in range(4):
                    g = rng.standard_normal(model.n)
                    starts.append((f"random{j}", R * g / np.linalg.norm(g)))
            t1 = time.time()
            best = ascend(model, x, ybar, sig_m, R, theta0, starts, args.lam_rel,
                          max_steps=1 if variant == "one" else 20)
            worst = float(model.predict(x[None], best["theta"])[0])
            it = {"master_s": t_master, "sep_s": time.time() - t1, "obj": float(cost @ x),
                  "h": float(model.predict(x[None], theta0)[0]), "worst": worst,
                  "best_start": best["start"], "n_cuts": len(cuts), "master_status": st,
                  "starts": best["starts"], "workers": WORKERS, "wall": used0 + time.time() - t_loop}
            v["iters"].append(it)
            print(f"{tag} {variant} iter {len(v['iters'])}: obj {it['obj']:.4f} h {it['h']:.3f} "
                  f"worst {worst:.3f} (master {t_master:.0f}s, sep {it['sep_s']:.0f}s)", flush=True)
            if worst >= floor:
                v["converged"] = True
                break
            cuts.append(best["theta"])
            zs.append(best["z"])
            np.savez(ck, cuts=np.array(cuts), zs=np.array(zs))
            res["variants"][variant] = v
            _save(tag + ".json", res)
        v.setdefault("converged", False)
        if x is not None:
            v["final"] = judge(x)
        if x is not None and not args.no_attack:
            t2 = time.time()
            starts = [("zero", np.zeros(model.n))]
            for j in range(args.attack_starts):
                g = rng.standard_normal(model.n)
                starts.append((f"random{j}", R * g / np.linalg.norm(g)))
            att = ascend(model, x, ybar, sig_m, R, theta0, starts, args.lam_rel,
                         max_steps=args.attack_steps, halvings=8)
            a_worst = float(model.predict(x[None], att["theta"])[0])
            last = v["iters"][-1]["worst"] if v["iters"] else np.nan
            v["attack"] = {"worst": a_worst, "violation_gap": (PRODUCT_FLOOR - a_worst) / sigma,
                           "separation_gap": (last - a_worst) / sigma, "time_s": time.time() - t2}
            print(f"{tag} {variant}: final obj {v['final']['obj']:.4f}, clean {v['final']['clean']:.3f}, "
                  f"truth {v['final']['truth']:.3f}; attack worst {a_worst:.3f} "
                  f"({v['attack']['time_s']/60:.0f} min)", flush=True)
        v["done"] = True
        res["variants"][variant] = v
        _save(tag + ".json", res)


def _f2_protocol(args, res, tag, variant, inst, model, theta0, cost, ybar, sig_m, R, tau, bias, hull, floor,
                 judge, rng, arm, k, alpha):
    """The uniform FO-CP protocol (JS, 2026-12-04), probe_multi's focp() with
    --budget --inter-limit --mip-start, on the reactor. One wall-clock budget per
    decision (masters and separation), no round cap. Masters before convergence
    only supply a point to separate at, so they stop at --inter-limit seconds with
    their incumbent; a master that finds no incumbent in that time is given the
    rest of the budget. When separation finds no violation at a master that was
    not proved optimal, that master is solved again with the rest of the budget;
    separation at its answer either certifies it (converged) or adds cuts and the
    loop goes on. Every master gets a MIP start: the cheapest decision in hand
    (the redraw's margin decisions from f2_base and every earlier master's) that
    meets the nominal constraint and every cut. v["final"]: the last master's
    decision; v["cert"]: the cheapest decision separation certified at any round,
    with its master's status (the reported decision, probe_multi's row ..c).
    Checkpointed per round (cuts saved, wall clock carried over a preemption)."""
    v = res["variants"].get(variant, {"iters": [], "done": False})
    if v["done"]:
        return
    budget, inter = float(args.budget), float(args.inter_limit)
    ck = os.path.join(OUT_DIR, f"{tag}_{variant}_cuts.npz")
    cuts, zs = [], []
    if os.path.exists(ck) and v["iters"]:
        z_ = np.load(ck)
        cuts, zs = list(z_["cuts"]), list(z_["zs"])
    base = os.path.join(OUT_DIR, f"f2base_{arm}_r{k}_a{alpha:g}.json")
    cands = [np.array(r["x"]) for r in json.load(open(base))["rows"]
             if r["kind"] == "margin" and r.get("x") is not None] if os.path.exists(base) else []
    statuses = v.setdefault("statuses", [])
    n_started, n_masters = v.get("n_started", 0), v.get("n_masters", 0)
    used0 = v["iters"][-1].get("wall", 0.0) if v["iters"] else 0.0      # budget used before a preemption
    t_loop, conv, x, st, final = time.time(), False, None, None, False

    def used():
        return used0 + time.time() - t_loop

    def best_start():
        best, bv = None, np.inf
        for xx in cands:
            ok = float(model.predict(xx[None], theta0)[0]) >= floor
            ok = ok and all(float(model.predict(xx[None], th)[0]) >= PRODUCT_FLOOR + tau + bias for th in cuts)
            if ok and float(cost @ xx) < bv:
                best, bv = xx, float(cost @ xx)
        return best
    while used() < budget:
        stx = best_start()
        n_started += stx is not None
        lim = max(1.0, budget - used()) if final else min(inter, budget - used())
        t0 = time.time()
        x, st = solve_nominal(inst, model, theta0, cost, shift=bias, cuts=cuts, tau=tau + bias, limit=lim,
                              hull=hull, start=stx)
        t_master = time.time() - t0
        n_masters += 1
        statuses.append(st)
        if x is None:
            if not final and st == GRB.TIME_LIMIT and used() < budget - 1:
                final = True                                  # no incumbent in `inter`: give it the rest
                continue
            v["iters"].append({"status": st, "infeasible": True, "wall": used()})
            break
        cands.append(x)
        starts = [("zero", np.zeros(model.n))]
        if variant == "multi":
            if cuts:
                hs = [float(model.predict(x[None], th)[0]) for th in cuts]
                starts.append(("warm", zs[int(np.argmin(hs))]))
            for j in range(4):
                g = rng.standard_normal(model.n)
                starts.append((f"random{j}", R * g / np.linalg.norm(g)))
        t1 = time.time()
        best = ascend(model, x, ybar, sig_m, R, theta0, starts, args.lam_rel,
                      max_steps=1 if variant == "one" else 20)
        worst = float(model.predict(x[None], best["theta"])[0])
        it = {"master_s": t_master, "sep_s": time.time() - t1, "obj": float(cost @ x),
              "h": float(model.predict(x[None], theta0)[0]), "worst": worst,
              "best_start": best["start"], "n_cuts": len(cuts), "master_status": st, "final": final,
              "n_masters": n_masters, "mip_start": stx is not None, "starts": best["starts"], "workers": WORKERS}
        v["iters"].append(it)
        print(f"{tag} {variant} iter {len(v['iters'])}: obj {it['obj']:.4f} h {it['h']:.3f} worst {worst:.3f} "
              f"(master {t_master:.0f}s st {st}{' final' if final else ''}, sep {it['sep_s']:.0f}s)", flush=True)
        if worst >= floor:
            it["cert_x"] = x.tolist()        # separation certifies this decision
            it["wall"] = used()
            v.update(n_started=n_started, n_masters=n_masters)
            res["variants"][variant] = v
            _save(tag + ".json", res)
            if st != GRB.OPTIMAL and not final and used() < budget - 1:
                final = True                 # certified incumbent: now solve this master properly
                continue
            conv = True
            break
        final = False
        cuts.append(best["theta"])
        zs.append(best["z"])
        it["wall"] = used()
        np.savez(ck, cuts=np.array(cuts), zs=np.array(zs))
        v.update(n_started=n_started, n_masters=n_masters)
        res["variants"][variant] = v
        _save(tag + ".json", res)
    v.update(converged=conv, n_started=n_started, n_masters=n_masters, budget=budget, inter=inter,
             time_s=used(), mip_start=True)
    if x is not None:
        v["final"] = judge(x)
    cert = [i for i in v["iters"] if "cert_x" in i]
    if cert:
        b = min(cert, key=lambda i: i["obj"])
        v["cert"] = dict(judge(np.array(b["cert_x"])), master_status=b["master_status"],
                         from_round=v["iters"].index(b) + 1, loop_converged=conv)
    else:
        v["cert"] = None                      # nothing certified within the budget: no decision
    if v.get("cert") and not args.no_attack:
        xc = np.array(v["cert"]["x"])
        starts = [("zero", np.zeros(model.n))] + [
            (f"random{j}", R * g / np.linalg.norm(g)) for j, g in enumerate(rng.standard_normal((args.attack_starts, model.n)))]
        att = ascend(model, xc, ybar, sig_m, R, theta0, starts, args.lam_rel, max_steps=args.attack_steps, halvings=8)
        a_worst = float(model.predict(xc[None], att["theta"])[0])
        v["attack"] = {"worst": a_worst, "violation_gap": (PRODUCT_FLOOR - a_worst) / sig_m}
    v["done"] = True
    res["variants"][variant] = v
    _save(tag + ".json", res)
    c = v["cert"]
    print(f"{tag} {variant}: {'converged' if conv else 'budget out'} after {len(v['iters'])} rounds, "
          f"{used():.0f}s; certified: " + (f"obj {c['obj']:.4f} clean {c['clean']:.3f} truth {c['truth']:.3f} "
                                          f"(master status {c['master_status']}, round {c['from_round']})"
                                          if c else "none"), flush=True)


# --------------------------------------------------------------------------
# F2 baselines (stage f2_base)
# --------------------------------------------------------------------------
WRAP_P = 20                 # Maragno et al.'s P (solve_wrapper's default)
WRAP_FRAC = 0.5             # their bootstrap proportion, with replacement (Sec. 4.4.1)
WRAP_ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
WIDTH_PARAMS = {"hidden_layer_sizes": (32, 32), "alpha": 0.01, "max_iter": 2000,
                "batch_size": 32}     # C-MICL's width model, config.yaml (2026-09-23)


def _master(inst, lb, ub):
    """Empty master over the scaled design u in [-1, 1]^d, with the domain."""
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = TIME_LIMIT
    if os.environ.get("GRB_THREADS"):
        m.Params.Threads = int(os.environ["GRB_THREADS"])
    d = len(lb)
    u = m.addVars(d, lb=-1.0, ub=1.0)
    x = [lb[i] + 0.5 * (ub[i] - lb[i]) * (u[i] + 1.0) for i in range(d)]
    for dc in inst.domain_constraints:
        m.addConstr(gp.quicksum(float(dc.coeffs[i]) * x[i] for i in range(d)) <= dc.rhs)
    return m, u, x


def _solve(m, u, x, cost, lb, ub):
    m.setObjective(gp.quicksum(float(cost[i]) * x[i] for i in range(len(lb))), GRB.MINIMIZE)
    t0 = time.time()
    m.optimize()
    out = {"status": int(m.Status), "time_s": time.time() - t0, "x": None}
    if m.SolCount > 0:
        uu = np.clip(np.array([u[i].X for i in range(len(lb))]), -1, 1)
        out["x"] = lb + 0.5 * (ub - lb) * (uu + 1.0)
        if m.IsMIP:
            out["mip_gap"] = float(m.MIPGap)
    return out


def width_net(X, resid, lb, ub, seed):
    """C-MICL's width model u: train_model's Pipeline(StandardScaler, MLP) on the
    absolute residuals, exactly as cmicl.calibrate_conformal_model fits it, then
    the scaler folded into the first layer so u is an MLPModel on the scaled
    design (mu = 0, sd = 1) and embeds with the same big-M code as h."""
    from src.models.train import train_model
    pipe = train_model(X, resid, "mlp", {**WIDTH_PARAMS, "random_state": seed})
    sc, net = pipe.named_steps["scaler"], pipe.named_steps["model"]
    a = 0.5 * (ub - lb) / sc.scale_
    c = (lb + 0.5 * (ub - lb) - sc.mean_) / sc.scale_
    Ws = [w.copy() for w in net.coefs_]
    bs = [b.copy() for b in net.intercepts_]
    bs[0] = bs[0] + c @ Ws[0]
    Ws[0] = a[:, None] * Ws[0]
    um = MLPModel(X, lb, ub, resid, alpha=WIDTH_PARAMS["alpha"])
    um.mu, um.sd = 0.0, 1.0
    th = um.pack(Ws, bs)
    err = float(np.abs(um.predict(X, th) - pipe.predict(X)).max())
    assert err < 1e-8, f"width net fold: max error {err}"
    return um, th


def stage_f2_base(args):
    """F2's baselines on the SAME redraw, cost vector and judges as stage f2.

    End-to-end network (theta0, T(y*) and the cold clean fit from fits_for):
      nominal          h(x; theta0) >= 50
      margin m         h(x; theta0) >= 50 + m, m over probe_rc_ridge's frontier
                       grid (flow units); no rule picks m
      wrapper a        P = 20 networks, each the cold fit on a bootstrap half
                       sample (with replacement); at least ceil((1 - a) P) of
                       them >= 50 (indicator constraints)
      cmicl a          h80 = the same network class fit on a random 80%, u =
                       C-MICL's width net on h80's in-sample |residuals|,
                       q = s_(k) of |y - h80| / u on the other 20%;
                       h80 - q u >= 50 and u >= 0 (Ovalle et al.; cmicl.py)
      conformal a      h80 >= 50 + q, q from |y - h80| on the 20% (u = 1)
      nominal80        h80 >= 50
    Frozen network (probe_rc_ridge's net_frozen, R2; affine in the labels):
      frozen_nominal, frozen_rc at radius (c) (= Theorem 1's simulated radius,
      by enumeration with radius_c's noise stream, no inflation), and
      frozen_focp: the F2 loop (tau = 0.05 sigma, cap 20) at the same radius,
      one-step separation (exact for affine models, F0(i)).
    Every decision is judged against the end-to-end T(y*) and cold clean fit,
    the frozen network's clean-label fit, and the arm's truth. Fits are stored
    (fits_*.npz, f2base_*_fits.npz) and rows saved as they finish, so a
    requeued task resumes on the same models.

    --stage f2_extra (step 1 of 2026-11-27), into f2extra_*.json, on the SAME
    stored theta0: the nominal (cost baseline) and the frozen network rebuilt as
    frozen_prep's (alpha = the end-to-end alpha, hidden layers on an independent
    noisy draw of the ARM's own truth labels), kinds frozen1_nominal / _rc /
    _focp, with frozen_clean its own clean-label fit. No other baselines."""
    from probe_rc_ridge import (CAL_FRAC, CONF_ALPHAS, FRONTIER_MARGIN, FeatureRidge,
                                base_model, solve_rc, _x_of)
    from src.methods.cmicl import conformal_quantile
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    k, arm = args.redraw, args.arm
    lb, ub = inst.variable_lb, inst.variable_ub
    X = md.X_train
    ystar, truth = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(len(ystar))
    cost = cost_vectors("paper", k + 1, inst)[k]
    obj_range = float(np.abs(cost) @ (ub - lb))
    model = MLPModel(X, lb, ub, ybar, alpha=alpha)
    theta0, th_clean, th_cold = fits_for(model, arm, k, ybar, ystar)
    n = model.n
    extra = args.stage == "f2_extra"
    tag = f"f2{'extra' if extra else 'base'}_{arm}_r{k}_a{alpha:g}"
    path = os.path.join(OUT_DIR, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    res.update(arm=arm, redraw=k, alpha=alpha, obj_range=obj_range, sigma=sigma)
    redo = (redo_limit_hit(res, set(args.redo_limit_hit.split(",")), TIME_LIMIT, 120.0, 1)
            if args.redo_limit_hit else {})
    done = {(r["kind"], r["param"]) for r in res["rows"]}

    # frozen network: its own clean-label fit, for the frozen rows' guarantee
    if extra:
        fw = np.load(frozen_path(arm, alpha))
        feat = NetFeatures(scale(X, lb, ub), None, 0, ([fw["W0"], fw["W1"]], [fw["b0"], fw["b1"]]))
        cr = FeatureRidge(feat, X, lb, ub)
        res["frozen_model"] = os.path.basename(frozen_path(arm, alpha))
        fz = "frozen1_"
    else:
        cr = build("net_frozen", inst, md, sigma, frozen_labels(md, sigma))
        fz = "frozen_"
    rm = RidgeModel(cr, X)
    fz0, _ = rm.train(ybar)
    fz_clean, _ = rm.train(ystar)

    def judge(x):
        return {"x": x.tolist(), "obj": float(cost @ x),
                "h": float(model.predict(x[None], theta0)[0]),
                "clean": float(model.predict(x[None], th_clean)[0]),
                "clean_cold": float(model.predict(x[None], th_cold)[0]),
                "frozen_clean": float(rm.predict(x[None], fz_clean)[0]),
                "truth": float(truth(x))}

    def add(kind, param, out, **extra):
        row = {"kind": kind, "param": param, "status": out["status"],
               "time_s": out["time_s"], "obj": float("nan"), "mip_gap": out.get("mip_gap")}
        if out["x"] is not None:
            row.update(judge(out["x"]))
        row.update(extra)
        _redo_stamp(redo, kind, param, row, TIME_LIMIT)
        res["rows"].append(row)
        done.add((kind, param))
        _save(tag + ".json", res)
        print(f"{tag} {kind} {param}: status {row['status']} obj {row['obj']:.4f} "
              f"clean {row.get('clean', float('nan')):.3f} truth {row.get('truth', float('nan')):.3f} "
              f"({row['time_s']:.0f}s)", flush=True)

    def nominal_like(th, shift):
        m, u, x = _master(inst, lb, ub)
        m.addConstr(model.gurobi_out(m, u, th) >= PRODUCT_FLOOR + shift)
        return _solve(m, u, x, cost, lb, ub)

    # ---- nominal and the constant margin on theta0 -------------------------
    if ("nominal", 0.0) not in done:
        add("nominal", 0.0, nominal_like(theta0, 0.0))
    f2p = os.path.join(OUT_DIR, f"f2_{arm}_r{k}_a{alpha:g}.json")
    if os.path.exists(f2p):
        nom = next(r for r in res["rows"] if r["kind"] == "nominal")
        f2nom = json.load(open(f2p))["nominal"]
        res["f2_nominal_obj"] = f2nom["obj"]
        res["paired_with_f2"] = bool(abs(nom["obj"] - f2nom["obj"]) < 1e-6
                                     and np.allclose(nom["x"], f2nom["x"], atol=1e-6))
    for mg in ([] if extra else FRONTIER_MARGIN):
        if ("margin", mg) not in done:
            add("margin", mg, nominal_like(theta0, mg))

    if not extra:   # f2_extra: no C-MICL, conformal or wrapper
        # ---- stored baseline fits: h80, u, the P bootstrap networks ------------
        perm = np.random.default_rng([args.seed, k, 2]).permutation(n)
        n_cal = int(round(CAL_FRAC * n))
        cal, tr = perm[:n_cal], perm[n_cal:]
        boot = [np.random.default_rng([args.seed, k, 3, p]).choice(n, int(round(WRAP_FRAC * n)), replace=True)
                for p in range(WRAP_P)]
        hm = MLPModel(X[tr], lb, ub, ybar[tr], alpha=alpha)
        bms = [MLPModel(X[ix], lb, ub, ybar[ix], alpha=alpha) for ix in boot]
        fpath = os.path.join(OUT_DIR, tag + "_fits.npz")
        if os.path.exists(fpath):
            z = np.load(fpath)
            th_h, th_u, th_b = z["th_h"], z["th_u"], list(z["th_b"])
            resid_tr = np.abs(ybar[tr] - hm.predict(X[tr], th_h))
            um = MLPModel(X[tr], lb, ub, resid_tr, alpha=WIDTH_PARAMS["alpha"])
            um.mu, um.sd = 0.0, 1.0
        else:
            t0 = time.time()
            th_h, _ = hm.cold_fit(ybar[tr], seed=k)
            resid_tr = np.abs(ybar[tr] - hm.predict(X[tr], th_h))
            um, th_u = width_net(X[tr], resid_tr, lb, ub, seed=k)
            th_b = [bm.cold_fit(ybar[ix], seed=1000 * k + p)[0] for p, (bm, ix) in enumerate(zip(bms, boot))]
            np.savez(fpath, th_h=th_h, th_u=th_u, th_b=np.array(th_b))
            print(f"{tag}: baseline fits {(time.time() - t0) / 60:.1f} min", flush=True)

        # ---- C-MICL, split conformal, nominal80 --------------------------------
        u_cal = um.predict(X[cal], th_u)
        r_cal = np.abs(ybar[cal] - hm.predict(X[cal], th_h))
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where(np.isnan(r_cal / u_cal), np.inf, r_cal / u_cal)
        res["cmicl_info"] = {"n_cal": int(n_cal), "n_neg_u": int((u_cal <= 0).sum()),
                             "mean_u": float(u_cal.mean()), "cal_mae": float(r_cal.mean())}
        if ("nominal80", 0.0) not in done:
            add("nominal80", 0.0, _h80(inst, lb, ub, hm, th_h, 0.0, cost))
        for a in CONF_ALPHAS:
            if ("cmicl", a) not in done:
                q = conformal_quantile(scores, a)
                if np.isfinite(q):
                    m, u, x = _master(inst, lb, ub)
                    he, ue = hm.gurobi_out(m, u, th_h), um.gurobi_out(m, u, th_u)
                    m.addConstr(he - q * ue >= PRODUCT_FLOOR)
                    m.addConstr(ue >= 0.0)
                    out = _solve(m, u, x, cost, lb, ub)
                else:
                    out = {"status": -1, "time_s": 0.0, "x": None}
                ux = float(um.predict(out["x"][None], th_u)[0]) if out["x"] is not None else None
                add("cmicl", a, out, q=q, u_at_x=ux)
            if ("conformal", a) not in done:
                q = conformal_quantile(r_cal, a)
                out = (_h80(inst, lb, ub, hm, th_h, q, cost) if np.isfinite(q)
                       else {"status": -1, "time_s": 0.0, "x": None})
                add("conformal", a, out, q=q)

        # ---- wrapper ------------------------------------------------------------
        for a in WRAP_ALPHAS:
            if ("wrapper", a) in done:
                continue
            need = int(np.ceil((1 - a) * WRAP_P - 1e-9))
            m, u, x = _master(inst, lb, ub)
            zv = m.addVars(WRAP_P, vtype=GRB.BINARY)
            for p, (bm, th) in enumerate(zip(bms, th_b)):
                if need == WRAP_P:
                    m.addConstr(bm.gurobi_out(m, u, th) >= PRODUCT_FLOOR)
                else:
                    m.addConstr((zv[p] == 1) >> (bm.gurobi_out(m, u, th) >= PRODUCT_FLOOR))
            if need < WRAP_P:
                m.addConstr(zv.sum() >= need)
            out = _solve(m, u, x, cost, lb, ub)
            held = (int(sum(bm.predict(out["x"][None], th)[0] >= PRODUCT_FLOOR - 1e-6
                            for bm, th in zip(bms, th_b))) if out["x"] is not None else None)
            add("wrapper", a, out, need=need, held=held)

    # ---- frozen network: nominal, RC and FO-CP at radius (c) ---------------
    if not {(fz + "nominal", 0.0), (fz + "rc", 0.0), (fz + "focp", 0.0)} <= done:
        Xs = domain_sample(lb, ub, inst, args.n_sample, seed=0)
        sn, dF = cr.snorm(Xs), cr.features(Xs) - cr.phibar
        W = []
        for i in range(args.n_draws):     # radius_c's noise stream; s(x)'e / ||s(x)||
            e = np.random.default_rng([args.seed, k, 11, i]).standard_normal(n)
            W.append(float(((e.mean() + dF @ (cr.H @ e)) / sn).max()))
        kk = int(np.ceil((len(W) + 1) * (1 - args.eps)))
        Rf = float(np.sort(W)[min(kk, len(W)) - 1])
        res[fz + "R"] = Rf
        coef0 = (fz0[0], fz0[1:])
        if (fz + "nominal", 0.0) not in done:
            r = solve_rc(cr, inst, coef0, 0.0, cost)
            add(fz + "nominal", 0.0, {"status": r["status"], "time_s": r["time"], "x": r["x"]})
        if (fz + "rc", 0.0) not in done:
            r = solve_rc(cr, inst, coef0, Rf * sigma, cost)
            add(fz + "rc", 0.0, {"status": r["status"], "time_s": r["time"], "x": r["x"]}, R=Rf)
        if (fz + "focp", 0.0) not in done:
            tau, cuts, it, t0, x = 0.05 * sigma, [], 0, time.time(), None
            conv, st = False, None
            while it < args.max_iter:
                it += 1
                m, u, xv, dphi, _ = base_model(cr, inst)
                lin = lambda th: th[0] + gp.quicksum(float(th[1 + j]) * dphi[j] for j in range(cr.p))
                m.addConstr(lin(fz0) >= PRODUCT_FLOOR)
                for th in cuts:
                    m.addConstr(lin(th) >= PRODUCT_FLOOR + tau)
                m.setObjective(gp.quicksum(float(cost[i]) * xv[i] for i in range(cr.d)), GRB.MINIMIZE)
                m.optimize()
                st = int(m.Status)
                if m.SolCount == 0:
                    x = None
                    break
                x = _x_of(cr, u)
                best = ascend(rm, x, ybar, sigma, Rf, fz0, [("zero", np.zeros(n))], lam_rel=0.0, max_steps=1)
                if float(rm.predict(x[None], best["theta"])[0]) >= PRODUCT_FLOOR - 1e-9:
                    conv = True
                    break
                cuts.append(best["theta"])
            add(fz + "focp", 0.0, {"status": st, "time_s": time.time() - t0, "x": x},
                R=Rf, iters=it, converged=conv)
    res["done"] = True
    _save(tag + ".json", res)


def _incumbent_log(m, xvars=None):
    """Callback recording (seconds, incumbent, bound) at every new incumbent, so
    the result under any shorter time limit can be read off afterwards; with
    xvars, the incumbent's values of those variables are appended to sols."""
    log, sols = [], []

    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            log.append([model.cbGet(GRB.Callback.RUNTIME), model.cbGet(GRB.Callback.MIPSOL_OBJ),
                        model.cbGet(GRB.Callback.MIPSOL_OBJBND)])
            if xvars is not None:
                sols.append(model.cbGetSolution(xvars))
    cb.sols = sols
    return cb, log


def redo_limit_hit(res, kinds, limit, default_limit, default_threads):
    """Compute matching (2026-12-04): every method gets one hour on six cores per
    decision, but some single solves ran under a lower limit or on fewer cores.
    Drop the rows of `kinds` whose solve stopped at its time limit (status 9) under
    a limit below `limit` or on fewer Gurobi threads than GRB_THREADS, so the stage
    solves them again on the same stored fits; the dropped rows, stamped with the
    limit and threads they ran under, go to res["superseded"]. Rows already rerun
    carry mip_limit and threads, so a requeued task does not redo them. Returns the
    dropped rows by (kind, param)."""
    thr = int(os.environ.get("GRB_THREADS", "1") or 1)
    old = [r for r in res["rows"] if r["kind"] in kinds and r.get("status") == GRB.TIME_LIMIT
           and (r.get("mip_limit", default_limit) < limit or r.get("threads", default_threads) < thr)]
    for r in old:
        r.setdefault("mip_limit", default_limit)
        r.setdefault("threads", default_threads)
    if old:
        res.setdefault("superseded", []).extend(old)
        res["rows"] = [r for r in res["rows"] if not any(r is o for o in old)]
        res.pop("done", None)
    return {(r["kind"], r["param"]): r for r in old}


def _redo_stamp(redo, kind, param, row, limit):
    """A rerun row records its limit and threads; its conformal quantile must equal
    the superseded row's (same stored fits), or the rerun is not paired."""
    if (kind, param) not in redo:
        return
    row.update(mip_limit=float(limit), threads=int(os.environ.get("GRB_THREADS", "1") or 1), rerun_of_limit_hit=True)
    q0, q1 = redo[(kind, param)].get("q"), row.get("q")
    if q0 is not None and q1 is not None:
        assert abs(float(q0) - float(q1)) < 1e-8, f"redo {kind} {param}: q {q1} vs superseded {q0}"


def stage_f2_wrap(args):
    """W1 (paper_plan.md, "Wrapper reruns"): the wrapper of stage f2_base at a
    longer time limit (--time-limit, default 3600 s), on the SAME stored fits:
    theta0 and the clean fits from fits_*.npz and the P = 20 bootstrap networks
    from f2base_*_fits.npz (job 30532214). Nothing is refit: a missing fit file
    is an error. Each row records every incumbent (time, objective, bound), the
    final bound and gap, so the rate under any shorter limit can be read off.
    Rows are saved as they finish (resumable under --requeue)."""
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    k, arm = args.redraw, args.arm
    lb, ub = inst.variable_lb, inst.variable_ub
    X = md.X_train
    n = len(X)
    for f in (f"fits_{arm}_r{k}_a{alpha:g}.npz", f"f2base_{arm}_r{k}_a{alpha:g}_fits.npz"):
        if not os.path.exists(os.path.join(OUT_DIR, f)):
            raise SystemExit(f"{f} missing: f2_wrap reuses stored fits and never refits")
    ystar, truth = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(len(ystar))
    cost = cost_vectors("paper", k + 1, inst)[k]
    obj_range = float(np.abs(cost) @ (ub - lb))
    model = MLPModel(X, lb, ub, ybar, alpha=alpha)
    theta0, th_clean, th_cold = fits_for(model, arm, k, ybar, ystar)
    # --wrap-p P > 20 (R2, 2026-12-03: one wrapper protocol on every instance, P = 50
    # at a = 0 as on WFP, the grid and pricing2): networks 20 .. P-1 are fitted here
    # exactly as f2_base fits the first 20 (bootstrap rng [seed, k, 3, p], cold fit
    # seed 1000 k + p) and stored in f2wrap_<arm>_r<k>_a1_P<P>_fits.npz; a = 0 only.
    Pn = max(WRAP_P, args.wrap_p)
    boot = [np.random.default_rng([args.seed, k, 3, p]).choice(n, int(round(WRAP_FRAC * n)), replace=True)
            for p in range(Pn)]
    bms = [MLPModel(X[ix], lb, ub, ybar[ix], alpha=alpha) for ix in boot]
    th_b = list(np.load(os.path.join(OUT_DIR, f"f2base_{arm}_r{k}_a{alpha:g}_fits.npz"))["th_b"])
    if Pn > WRAP_P:
        fx = os.path.join(OUT_DIR, f"f2wrap_{arm}_r{k}_a{alpha:g}_P{Pn}_fits.npz")
        if os.path.exists(fx):
            th_b += list(np.load(fx)["th_b"])
        else:
            t0 = time.time()
            extra_b = [bms[p].cold_fit(ybar[boot[p]], seed=1000 * k + p)[0] for p in range(WRAP_P, Pn)]
            np.savez(fx, th_b=np.array(extra_b))
            th_b += extra_b
            print(f"f2wrap {arm} r{k}: {Pn - WRAP_P} more bootstrap fits {(time.time() - t0) / 60:.1f} min", flush=True)
    tl = float(args.time_limit)
    tag = f"f2wrap_{arm}_r{k}_a{alpha:g}_tl{tl:g}" + (f"_P{Pn}" if Pn > WRAP_P else "")
    path = os.path.join(OUT_DIR, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    redo = (redo_limit_hit(res, {"wrapper"}, tl, float(res.get("time_limit", tl)), int(res.get("grb_threads") or 1))
            if args.redo_limit_hit else {})
    res.update(arm=arm, redraw=k, alpha=alpha, obj_range=obj_range, sigma=sigma, time_limit=tl,
               P=Pn, boot_frac=WRAP_FRAC, grb_threads=int(os.environ.get("GRB_THREADS", "0") or 0))
    done = {r["param"] for r in res["rows"]}
    for a in (WRAP_ALPHAS if Pn == WRAP_P else [0.0]):
        if a in done:
            continue
        need = int(np.ceil((1 - a) * Pn - 1e-9))
        m, u, x = _master(inst, lb, ub)
        m.Params.TimeLimit = tl
        zv = m.addVars(Pn, vtype=GRB.BINARY)
        for p, (bm, th) in enumerate(zip(bms, th_b)):
            if need == Pn:
                m.addConstr(bm.gurobi_out(m, u, th) >= PRODUCT_FLOOR)
            else:
                m.addConstr((zv[p] == 1) >> (bm.gurobi_out(m, u, th) >= PRODUCT_FLOOR))
        if need < Pn:
            m.addConstr(zv.sum() >= need)
        m.setObjective(gp.quicksum(float(cost[i]) * x[i] for i in range(len(lb))), GRB.MINIMIZE)
        uvars = [u[i] for i in range(len(lb))]
        cb, log = _incumbent_log(m, uvars)
        t0 = time.time()
        m.optimize(cb)
        t_solve = time.time() - t0
        for ent, us in zip(log, cb.sols):      # judge every incumbent: [t, obj, bound, clean, truth]
            xi = lb + 0.5 * (ub - lb) * (np.clip(np.array(us), -1, 1) + 1.0)
            ent += [float(model.predict(xi[None], th_clean)[0]), float(truth(xi))]
        row = {"kind": "wrapper", "param": a, "need": need, "P": Pn, "status": int(m.Status),
               "time_s": t_solve, "obj": float("nan"), "incumbents": log,
               "bound": float(m.ObjBound) if m.SolCount > 0 else None,
               "mip_gap": float(m.MIPGap) if m.SolCount > 0 else None}
        if m.SolCount > 0:
            uu = np.clip(np.array([u[i].X for i in range(len(lb))]), -1, 1)
            xs = lb + 0.5 * (ub - lb) * (uu + 1.0)
            row.update({"x": xs.tolist(), "obj": float(cost @ xs),
                        "h": float(model.predict(xs[None], theta0)[0]),
                        "clean": float(model.predict(xs[None], th_clean)[0]),
                        "clean_cold": float(model.predict(xs[None], th_cold)[0]),
                        "truth": float(truth(xs)),
                        "held": int(sum(bm.predict(xs[None], th)[0] >= PRODUCT_FLOOR - 1e-6
                                        for bm, th in zip(bms, th_b)))})
        _redo_stamp(redo, "wrapper", a, row, tl)
        res["rows"].append(row)
        _save(tag + ".json", res)
        print(f"{tag} wrapper a={a}: status {row['status']} obj {row['obj']:.4f} "
              f"gap {row['mip_gap']} clean {row.get('clean', float('nan')):.3f} "
              f"truth {row.get('truth', float('nan')):.3f} ({row['time_s']:.0f}s, "
              f"{len(log)} incumbents)", flush=True)
    res["done"] = True
    _save(tag + ".json", res)


def one_sided_scores(h_cal, y_cal, u_cal=None):
    """Signed split-conformal scores for a LOWER-bound constraint h >= b: only
    y below h can violate it, so the score is h - y (C-MICL: (h - y) / u, with
    a non-finite ratio set to inf as cmicl.py does for |h - y| / u). The
    quantile then guarantees P(y >= h - q u) >= 1 - alpha on the binding side,
    with a smaller q than the two-sided |h - y| (Ovalle et al., App. B.2, uses
    only the binding side)."""
    s = h_cal - y_cal
    if u_cal is None:
        return s
    with np.errstate(divide="ignore", invalid="ignore"):
        r = s / u_cal
    return np.where(np.isfinite(r), r, np.inf)


def stage_f2_conf1(args):
    """One-sided split conformal and C-MICL (JS, 2026-11-29) on F2's stored
    baseline fits (h80 and C-MICL's width net u from f2base_*_fits.npz, job
    30532214; theta0 and the clean fits from fits_*.npz), the same split,
    redraw, cost vector and judges as f2_base. Rows conformal1 (h80 >= 50 + q,
    q from h80 - y on the 20%) and cmicl1 (h80 - q u >= 50, u >= 0, q from
    (h80 - y) / u) for every alpha of CONF_ALPHAS. The published two-sided q at
    alpha = 0.1 is recomputed and checked against f2base's rows, so the pairing
    is verified rather than assumed. The time limit is f2_base's (120 s), so
    the rows compare with the two-sided ones on equal terms."""
    from probe_rc_ridge import CAL_FRAC, CONF_ALPHAS
    from src.methods.cmicl import conformal_quantile
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    k, arm = args.redraw, args.arm
    lb, ub = inst.variable_lb, inst.variable_ub
    X = md.X_train
    n = len(X)
    bpath = os.path.join(OUT_DIR, f"f2base_{arm}_r{k}_a{alpha:g}_fits.npz")
    for f in (os.path.join(OUT_DIR, f"fits_{arm}_r{k}_a{alpha:g}.npz"), bpath):
        if not os.path.exists(f):
            raise SystemExit(f"{f} missing: f2_conf1 reuses stored fits and never refits")
    ystar, truth = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([args.seed, k]).standard_normal(len(ystar))
    cost = cost_vectors("paper", k + 1, inst)[k]
    model = MLPModel(X, lb, ub, ybar, alpha=alpha)
    theta0, th_clean, th_cold = fits_for(model, arm, k, ybar, ystar)
    perm = np.random.default_rng([args.seed, k, 2]).permutation(n)
    n_cal = int(round(CAL_FRAC * n))
    cal, tr = perm[:n_cal], perm[n_cal:]
    z = np.load(bpath)
    th_h, th_u = z["th_h"], z["th_u"]
    hm = MLPModel(X[tr], lb, ub, ybar[tr], alpha=alpha)
    resid_tr = np.abs(ybar[tr] - hm.predict(X[tr], th_h))
    um = MLPModel(X[tr], lb, ub, resid_tr, alpha=WIDTH_PARAMS["alpha"])
    um.mu, um.sd = 0.0, 1.0
    h_cal, u_cal = hm.predict(X[cal], th_h), um.predict(X[cal], th_u)
    tag = f"f2conf1_{arm}_r{k}_a{alpha:g}"
    path = os.path.join(OUT_DIR, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    res.update(arm=arm, redraw=k, alpha=alpha, sigma=sigma, n_cal=int(n_cal),
               obj_range=float(np.abs(cost) @ (ub - lb)), n_neg_u=int((u_cal <= 0).sum()))
    base = json.load(open(os.path.join(OUT_DIR, f"f2base_{arm}_r{k}_a{alpha:g}.json")))
    q2 = {r["kind"]: r["q"] for r in base["rows"] if r["param"] == 0.1 and r["kind"] in ("conformal", "cmicl")}
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.abs(ybar[cal] - h_cal) / u_cal
    chk = {"conformal": conformal_quantile(np.abs(ybar[cal] - h_cal), 0.1),
           "cmicl": conformal_quantile(np.where(np.isnan(r2), np.inf, r2), 0.1)}
    res["pairing_check"] = {kk: [chk[kk], q2.get(kk)] for kk in chk}
    for kk in chk:
        assert q2.get(kk) is not None and abs(chk[kk] - q2[kk]) < 1e-8, f"pairing: {kk} q {chk[kk]} vs {q2.get(kk)}"
    s1, c1 = one_sided_scores(h_cal, ybar[cal]), one_sided_scores(h_cal, ybar[cal], u_cal)
    redo = (redo_limit_hit(res, set(args.redo_limit_hit.split(",")), TIME_LIMIT, 120.0, 1)
            if args.redo_limit_hit else {})
    done = {(r["kind"], r["param"]) for r in res["rows"]}
    for a in CONF_ALPHAS:
        for kind in ("conformal1", "cmicl1"):
            if (kind, a) in done:
                continue
            q = conformal_quantile(s1 if kind == "conformal1" else c1, a)
            if not np.isfinite(q):
                out = {"status": -1, "time_s": 0.0, "x": None}
            elif kind == "conformal1":
                out = _h80(inst, lb, ub, hm, th_h, q, cost)
            else:
                m, u, x = _master(inst, lb, ub)
                he, ue = hm.gurobi_out(m, u, th_h), um.gurobi_out(m, u, th_u)
                m.addConstr(he - q * ue >= PRODUCT_FLOOR)
                m.addConstr(ue >= 0.0)
                out = _solve(m, u, x, cost, lb, ub)
            row = {"kind": kind, "param": a, "q": q, "status": out["status"], "time_s": out["time_s"],
                   "obj": float("nan"), "mip_gap": out.get("mip_gap")}
            if out["x"] is not None:
                xs = out["x"]
                row.update({"x": xs.tolist(), "obj": float(cost @ xs),
                            "h": float(model.predict(xs[None], theta0)[0]),
                            "clean": float(model.predict(xs[None], th_clean)[0]),
                            "clean_cold": float(model.predict(xs[None], th_cold)[0]),
                            "truth": float(truth(xs))})
            _redo_stamp(redo, kind, a, row, TIME_LIMIT)
            res["rows"].append(row)
            _save(tag + ".json", res)
            print(f"{tag} {kind} {a}: q {q:.3f} status {row['status']} obj {row['obj']:.4f} "
                  f"clean {row.get('clean', float('nan')):.3f} truth {row.get('truth', float('nan')):.3f}", flush=True)
    res["done"] = True
    _save(tag + ".json", res)


def frozen_path(arm, alpha):
    return os.path.join(OUT_DIR, f"net_frozen_{arm}_a{alpha:g}_weights.npz")


def stage_frozen_prep(args):
    """The frozen network for f2_extra, one per SS1 arm: the end-to-end network
    (same class, same alpha, same cold fit) trained on an INDEPENDENT noisy draw
    of the arm's own truth labels (probe_rc_ridge.frozen_labels' seed), keeping
    its two hidden layers. R2's frozen network instead used alpha = 0.01 and ODE
    labels on both arms. Run once, before the f2_extra array."""
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    torch.set_num_threads(args.threads)
    for arm in ("net", "ode"):
        ystar, _ = arm_truth(arm, inst, md)
        y_struct = ystar + sigma * np.random.default_rng(987654321).standard_normal(len(ystar))
        m = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, y_struct, alpha=alpha)
        th, info = m.cold_fit(y_struct, seed=987)
        parts = m.unpack(th)
        np.savez(frozen_path(arm, alpha), W0=parts[0], b0=parts[1], W1=parts[2], b1=parts[3],
                 alpha=alpha, arm=arm, fit_ok=info["ok"], nit=info["nit"])
        print(f"frozen {arm}: alpha {alpha:g}, nit {info['nit']}, ok {info['ok']}, "
              f"{info['time']:.0f}s -> {frozen_path(arm, alpha)}", flush=True)


def _h80(inst, lb, ub, hm, th_h, shift, cost):
    m, u, x = _master(inst, lb, ub)
    m.addConstr(hm.gurobi_out(m, u, th_h) >= PRODUCT_FLOOR + shift)
    return _solve(m, u, x, cost, lb, ub)


CV_ALPHAS = [1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def stage_cv_alpha(args):
    """Choose the end-to-end network's L2 penalty once, before any robust run:
    5-fold CV on the dataset's own noisy labels (md.y_train, not a redraw),
    each fit by the training map's procedure (sklearn, then L-BFGS-B to loss
    convergence), alpha = argmin held-out MSE. The error against the clean
    labels is recorded as a diagnostic only; it plays no part in the choice."""
    inst, md, sigma = setup()
    n = len(md.y_train)
    folds = np.array_split(np.random.default_rng(2026).permutation(n), 5)
    rows = []
    for a in CV_ALPHAS:
        mse, clean, nits = [], [], []
        for f, te in enumerate(folds):
            tr = np.setdiff1d(np.arange(n), te)
            m = MLPModel(md.X_train[tr], inst.variable_lb, inst.variable_ub,
                         md.y_train[tr], alpha=a)
            th, info = m.cold_fit(md.y_train[tr], seed=f)
            pred = m.predict(md.X_train[te], th)
            mse.append(float(np.mean((pred - md.y_train[te]) ** 2)))
            clean.append(float(np.mean((pred - md.y_true[te]) ** 2)))
            nits.append(info["nit"])
        rows.append({"alpha": a, "cv_mse": float(np.mean(mse)),
                     "cv_se": float(np.std(mse, ddof=1) / np.sqrt(len(mse))),
                     "clean_mse_diag": float(np.mean(clean)), "fold_mse": mse,
                     "mean_nit": float(np.mean(nits))})
        print(f"alpha {a:7g}: CV MSE {rows[-1]['cv_mse']:.3f} (se {rows[-1]['cv_se']:.3f})  "
              f"[diag: MSE vs clean {rows[-1]['clean_mse_diag']:.3f}]", flush=True)
    best = min(rows, key=lambda r: r["cv_mse"])
    print(f"chosen alpha = {best['alpha']:g} (noise variance sigma^2 = {sigma**2:g})")
    _save("cv_alpha.json", {"rows": rows, "chosen": best["alpha"], "folds": 5,
                            "labels": "md.y_train", "rule": "argmin CV MSE"})


# --------------------------------------------------------------------------
# Architecture by MIO screen + CV (shared with probe_wfp)
# --------------------------------------------------------------------------
# The range covers Ovalle et al. ((32, 32) on the reactor, 3 x 64 on WFP) and
# Maragno et al. (OptiCL's default (10,), (20,), (50,), (100,); their WFP
# picked (50,); their gastric grid (5,), (10,), (20,), (10, 5), (20, 5)).
NN_ARCHS = [(5,), (10,), (20,), (50,), (100,), (10, 5), (20, 5), (32, 32), (64, 64), (64, 64, 64)]


def arch_tag(hidden):
    return "x".join(str(h) for h in hidden)


def parse_arch(s):
    return tuple(int(v) for v in s.split("x"))


def screen_net(hidden, make_model, y, solve, name, seed=0):
    """MIO screen of one architecture (the trees' rule, probe_rc_trees): fit at
    alpha = 1 on the pilot labels y; the NOMINAL problem must solve to optimality
    (or be proved infeasible) within SCREEN_LIMIT s on each of the first
    SCREEN_COSTS cost vectors. Nominal only, so the model does not depend on the
    robust method; FO-CP's master solve times are a result. solve(model, theta, j)."""
    from probe_rc_trees import SCREEN_COSTS, SCREEN_LIMIT, SOLVED
    t0 = time.time()
    model = make_model(hidden, 1.0)
    th0, _ = model.cold_fit(y, seed=seed)
    times, status = [], []
    for j in range(SCREEN_COSTS):
        res = solve(model, th0, j)
        times.append(res["time_s"])
        status.append(res["status"])
        if res["status"] not in SOLVED or res["time_s"] > SCREEN_LIMIT:
            break
    ok = (len(times) == SCREEN_COSTS and all(s in SOLVED for s in status)
          and max(times) <= SCREEN_LIMIT)
    out = {"hidden": list(hidden), "ok": bool(ok), "n_params": int(model.p),
           "n_relu": int(sum(hidden)), "max_time": max(times), "median_time": float(np.median(times)),
           "status": status, "problem": "nominal", "limit_s": SCREEN_LIMIT,
           "costs": SCREEN_COSTS, "wall_s": time.time() - t0}
    _save(name, out)
    print(f"{name}: {'ok' if ok else 'OUT'} ({sum(hidden)} ReLUs), max {max(times):.1f}s, "
          f"median {np.median(times):.1f}s", flush=True)
    return out


def cv_net(hidden, make_model, X, y, alphas, name):
    """5-fold CV of one architecture over alphas (the folds and seeds of
    stage_cv_alpha, so (32, 32) reproduces it). Resumable per alpha."""
    path = os.path.join(OUT_DIR, name)
    out = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    out.update(hidden=list(hidden), folds=5)
    done = {r["alpha"] for r in out["rows"]}
    folds = np.array_split(np.random.default_rng(2026).permutation(len(y)), 5)
    for a in alphas:
        if a in done:
            continue
        t0, mse = time.time(), []
        for f, te in enumerate(folds):
            tr = np.setdiff1d(np.arange(len(y)), te)
            m = make_model(hidden, a, X[tr], y[tr])
            th, _ = m.cold_fit(y[tr], seed=f)
            mse.append(float(np.mean((m.predict(X[te], th) - y[te]) ** 2)))
        out["rows"].append({"alpha": a, "cv_mse": float(np.mean(mse)), "fold_mse": mse,
                            "cv_se": float(np.std(mse, ddof=1) / np.sqrt(5)), "time_s": time.time() - t0})
        _save(name, out)
        print(f"{name} alpha {a:g}: CV MSE {np.mean(mse):.5g} ({time.time() - t0:.0f}s)", flush=True)
    return out


def chosen_net(prefix):
    """(hidden, alpha, table): argmin CV MSE over the admissible architectures."""
    import glob
    ok = {tuple(json.load(open(p))["hidden"]) for p in glob.glob(os.path.join(OUT_DIR, f"{prefix}_screen_*.json"))
          if json.load(open(p))["ok"]}
    rows = []
    for p in glob.glob(os.path.join(OUT_DIR, f"{prefix}_cv_*.json")):
        f = json.load(open(p))
        if tuple(f["hidden"]) in ok:
            rows += [dict(r, hidden=tuple(f["hidden"])) for r in f["rows"]]
    if not rows:
        raise SystemExit(f"no CV rows for admissible architectures under {prefix}")
    best = min(rows, key=lambda r: r["cv_mse"])
    return best["hidden"], best["alpha"], rows


def stage_screen_net(args):
    inst, md, sigma = setup()
    lb, ub = inst.variable_lb, inst.variable_ub
    from probe_rc_trees import SCREEN_COSTS, SCREEN_LIMIT
    costs = cost_vectors("paper", SCREEN_COSTS, inst)

    def make_model(hidden, alpha):
        return MLPModel(md.X_train, lb, ub, md.y_train, alpha=alpha, hidden=hidden)

    def solve(model, theta, j):
        m, u, x = _master(inst, lb, ub)
        m.Params.TimeLimit = SCREEN_LIMIT
        m.addConstr(model.gurobi_out(m, u, theta) >= PRODUCT_FLOOR)
        return _solve(m, u, x, costs[j], lb, ub)
    hidden = parse_arch(args.arch)
    screen_net(hidden, make_model, md.y_train, solve, f"net_screen_{arch_tag(hidden)}.json")


def stage_cv_net(args):
    """The reactor network's architecture and alpha: CV on md.y_train (the labels
    stage_cv_alpha used), over CV_ALPHAS, for an architecture that passed the screen."""
    inst, md, sigma = setup()
    lb, ub = inst.variable_lb, inst.variable_ub
    hidden = parse_arch(args.arch)
    sp = os.path.join(OUT_DIR, f"net_screen_{arch_tag(hidden)}.json")
    if not (os.path.exists(sp) and json.load(open(sp))["ok"]):
        print(f"{arch_tag(hidden)} did not pass the MIO screen (or has not run): no CV")
        return

    def make_model(h, a, X, y):
        return MLPModel(X, lb, ub, y, alpha=a, hidden=h)
    cv_net(hidden, make_model, md.X_train, md.y_train, CV_ALPHAS, f"net_cv_{arch_tag(hidden)}.json")


def _save(name, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name), "w") as fh:
        json.dump(obj, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["f0_affine", "f0_grad", "f0_dir", "cv_alpha", "f1", "f0_loop",
                             "truth_net", "radius_c", "f2", "radius_refine", "timing", "f2_base",
                             "f2_extra", "frozen_prep", "screen_net", "cv_net", "f2_wrap", "f2_conf1",
                             "radius_gap"])
    ap.add_argument("--arch", default="32x32", help="screen_net, cv_net: hidden sizes, e.g. 64x64x64")
    ap.add_argument("--alpha", type=float, default=None,
                    help="network L2 penalty (f1 default: the CV choice; else NET_ALPHA)")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (f1)")
    ap.add_argument("--n-random", type=int, default=4, help="f1: random ascent starts")
    ap.add_argument("--bank", type=int, default=200, help="f1: random-bank size B")
    ap.add_argument("--cold", type=int, default=5, help="f1: cold restarts")
    ap.add_argument("--max-steps", type=int, default=20, help="f1: accepted steps per start")
    ap.add_argument("--arm", choices=["ode", "net"], default="ode", help="SS1 arm: truth = ODE or truth net")
    ap.add_argument("--n-draws", type=int, default=200, help="radius_c: noise draws N")
    ap.add_argument("--n-sample", type=int, default=20000, help="radius_c: domain points")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--refine-top", type=int, default=40, help="radius_refine: draws refined")
    ap.add_argument("--max-iter", type=int, default=20, help="f2: master solves")
    ap.add_argument("--attack-starts", type=int, default=20, help="f2: random starts of the a posteriori attack")
    ap.add_argument("--attack-steps", type=int, default=50, help="f2: steps per attack start")
    ap.add_argument("--lam-rel", type=float, default=None,
                    help="damping x tr(H)/p; default: auto (2x the smallest PD value)")
    ap.add_argument("--r-scale", type=float, default=None,
                    help="f2: radius = this x radius (c); tags the output _s<scale>")
    ap.add_argument("--variants", default="one,multi", help="f2: separations to run")
    ap.add_argument("--time-limit", type=float, default=3600.0, help="f2_wrap: Gurobi limit, seconds")
    ap.add_argument("--wrap-p", type=int, default=20, help="f2_wrap: bootstrap networks (50: a = 0 only, R2)")
    ap.add_argument("--suffix", default="", help="f2: appended to the output tag (e.g. _fast)")
    ap.add_argument("--radius", choices=["plain", "gap"], default="plain",
                    help="f2: radius (c) or the gap-aware R_gap (radius_gap stage; tags _gap)")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="f2: wall-clock budget per decision, seconds (0: 20 rounds of TIME_LIMIT masters)")
    ap.add_argument("--no-attack", action="store_true", help="f2: skip the a posteriori attack")
    ap.add_argument("--mip-start", action="store_true",
                    help="f2, with --budget: the uniform FO-CP protocol (probe_multi's focp with --mip-start "
                         "--inter-limit): MIP starts, --inter-limit intermediate masters, certified fallback; "
                         "tags _sb<inter>")
    ap.add_argument("--inter-limit", type=float, default=60.0, help="f2, with --mip-start: intermediate master limit")
    ap.add_argument("--bias-margin", action="store_true",
                    help="f2: raise the floor by the OOF residual RMS beyond sigma (output suffix _bias)")
    ap.add_argument("--trust", choices=["none", "hull"], default="none",
                    help="f2: trust region, the convex hull of the training designs (suffix _hull)")
    ap.add_argument("--sigma-hat", action="store_true",
                    help="radius_c, f2: the method's sigma from 5-fold OOF residuals (tags _sh)")
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--redo-limit-hit", default="",
                    help="f2_base, f2_conf1: comma-separated kinds (cmicl, cmicl1, ...) whose solves stopped at a "
                         "lower --mip-limit or on fewer cores; f2_wrap: any value, the wrapper rows (compute matching)")
    ap.add_argument("--mip-limit", type=float, default=None,
                    help="Gurobi limit for single solves (default probe_rc_ridge's TIME_LIMIT, 120 s)")
    ap.add_argument("--radius-eps", type=float, default=None,
                    help="f2: radius (c) at this eps from the stored draws (tags _e<eps>); a second target level")
    ap.add_argument("--R", type=float, default=None, help="radius, sigma units (f2 default: radius_c)")
    ap.add_argument("--h", type=float, default=0.5, help="FD step, flow units")
    ap.add_argument("--fd-rows", type=int, default=1000)
    ap.add_argument("--tighten", type=float, default=2.0,
                    help="flow units added to the floor for the tightened point")
    args = ap.parse_args()
    if args.mip_limit is not None:
        TIME_LIMIT = args.mip_limit
    args.alpha_set = args.alpha is not None
    args.R_set = args.R is not None
    if args.R is None:
        args.R = 3.59
    if args.alpha is None:
        args.alpha = NET_ALPHA
    {"f0_affine": stage_f0_affine, "f0_grad": stage_f0_grad,
     "f0_dir": stage_f0_dir, "cv_alpha": stage_cv_alpha, "f1": stage_f1, "f0_loop": stage_f0_loop,
     "truth_net": stage_truth_net, "radius_c": stage_radius_c, "f2": stage_f2, "radius_gap": stage_radius_gap,
     "radius_refine": stage_radius_refine, "timing": stage_timing,
     "f2_base": stage_f2_base, "f2_extra": stage_f2_base,
     "frozen_prep": stage_frozen_prep, "screen_net": stage_screen_net,
     "cv_net": stage_cv_net, "f2_wrap": stage_f2_wrap, "f2_conf1": stage_f2_conf1}[args.stage](args)
