"""Go / no-go probes for a third multi-constraint example (JS, 2026-11-30: new and
practical, OR or ML, not routing, not the reactor). A probe for Paper A: it
imports no runner and writes only under results/paper_a/prelim/.

Each instance supplies a decision box, linear side constraints, the TRUE output
functions (so every decision is judged exactly), a noise model for the observed
labels, and the learned constraints' senses and limits. The harness, per noise
redraw k: draws the historical data, fits one network per learned constraint
and one for the objective (the objective stays nominal, as on SS2), solves the
nominal MIP and margins m x (the output's noise sd at its limit) on every
constraint, and judges each decision against the truth.

Go if the nominal meets every limit against the truth in at most 85% of runs,
at least two constraints bind in a fair share of runs, and a margin keeps most
runs feasible (headroom, unlike SS2).

INSTANCES
  pricing   Price J = 4 products (Ferreira, Lee & Simchi-Levi 2016; Ito & Fujimaki
            2017): maximize learned revenue s.t. LEARNED demand d_j(p) <= C_j for
            each product (capacity / inventory). Truth: multinomial logit with
            market size M; history: n periods of random prices, sales
            ~ Poisson(d_j(p)) (heteroscedastic counts, sd sqrt(d)). C_j = 0.8 x the
            demand at the unconstrained revenue-optimal prices, so all bind.
  rec       Feed composition for a recommendation platform, learned from A/B
            experiments: x = shares of K = 5 content categories (simplex) and ad
            load a in [0, 0.3]. Maximize learned ad revenue s.t. LEARNED retention
            >= 0.70, complaint rate <= 0.04, small-creator click share >= 0.40. Truth: a
            closed-form user-response model; history: n experiments with N_i users
            each, outcomes Binomial(N_i, rate)/N_i (heteroscedastic, as SS2).

    python experiments/probe_newinst.py --inst pricing --stage truth
    python experiments/probe_newinst.py --inst pricing --stage nominal --first 0 --n 5
    python experiments/probe_newinst.py --inst pricing --stage summary
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT_DIR = os.path.join("results", "paper_a", "prelim")


# --------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------
class Pricing:
    name = "pricing"
    J = 4
    A = np.array([3.0, 2.6, 2.2, 2.8])          # MNL attractiveness
    B = np.array([0.25, 0.20, 0.18, 0.22])      # price sensitivity
    M = 100.0                                   # customers per period
    lb, ub = np.full(4, 2.0), np.full(4, 40.0)
    n = 500

    def __init__(self):
        from scipy.optimize import minimize
        best = None
        for s in range(20):
            p0 = np.random.default_rng(s).uniform(self.lb, self.ub)
            r = minimize(lambda p: -self.revenue(p[None])[0], p0, bounds=list(zip(self.lb, self.ub)))
            if best is None or r.fun < best.fun:
                best = r
        self.p_unc = best.x
        self.C = 0.8 * self.demand(self.p_unc[None])[0]
        self.outputs = [f"d{j}" for j in range(self.J)]
        self.sense = {o: -1.0 for o in self.outputs}        # demand <= capacity
        self.limit = {f"d{j}": float(self.C[j]) for j in range(self.J)}
        self.noise_sd_at_limit = {f"d{j}": float(np.sqrt(self.C[j])) for j in range(self.J)}

    def demand(self, P):
        u = np.exp(self.A[None] - self.B[None] * P)
        return self.M * u / (1.0 + u.sum(axis=1, keepdims=True))

    def revenue(self, P):
        return (P * self.demand(P)).sum(axis=1)

    def truth(self, X):
        D = self.demand(np.atleast_2d(X))
        return {f"d{j}": D[:, j] for j in range(self.J)}

    def history(self, k):
        rng = np.random.default_rng([41, k])
        X = rng.uniform(self.lb, self.ub, size=(self.n, self.J))
        D = self.demand(X)
        Y = rng.poisson(D).astype(float)
        labels = {f"d{j}": Y[:, j] for j in range(self.J)}
        obj = (X * Y).sum(axis=1)                            # observed revenue
        return X, labels, {f"d{j}": D[:, j] for j in range(self.J)}, obj

    def side(self, m, x):
        pass

    obj_sense = "max"


class PricingBand(Pricing):
    """Pricing redesigned (JS, 2026-12-02; tag pricing2). The first version's
    certificate cost 40 to 55% of revenue: with M = 100 the Poisson noise is about 27%
    of each capacity, and history prices on [2, 40] put 24 to 38% of rows at demand
    below 1. Two changes, nothing else: M = 1000 customers per period (noise about 9%
    of capacity), and history prices and the decision box in a band of +/-50% around
    each product's unconstrained revenue-optimal price (about [7, 25]). The same MNL
    truth, 4 products, capacity 0.8 x the demand at that optimum."""
    name = "pricing2"
    M = 1000.0
    BAND = 0.5

    def __init__(self):
        super().__init__()                         # p_unc on the wide box (interior there)
        self.lb = (1 - self.BAND) * self.p_unc
        self.ub = (1 + self.BAND) * self.p_unc


class Rec:
    name = "rec"
    K = 5
    lb = np.array([0.0] * 5 + [0.0])
    ub = np.array([1.0] * 5 + [0.3])
    n = 400
    # category effects: engagement, retention, complaints, small-creator share
    ENG = np.array([1.0, 0.8, 1.3, 0.6, 0.9])
    RET = np.array([0.6, 0.9, -0.2, 0.7, 0.4])
    CMP = np.array([0.2, -0.3, 1.2, -0.4, 0.1])
    SMALL = np.array([0.15, 0.55, 0.20, 0.60, 0.30])

    def __init__(self):
        self.outputs = ["retention", "complaint", "small"]
        self.sense = {"retention": 1.0, "complaint": -1.0, "small": 1.0}
        self.limit = {"retention": 0.70, "complaint": 0.04, "small": 0.40}
        self.n_users = (200, 2000)
        self.noise_sd_at_limit = {o: float(np.sqrt(v * (1 - v) / 600)) for o, v in self.limit.items()}

    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(-z))

    def rates(self, X):
        X = np.atleast_2d(X)
        s, a = X[:, :5], X[:, 5]
        div = 1.0 - (s ** 2).sum(axis=1)                      # diversity (Gini-Simpson)
        eng = s @ self.ENG * (1 - 0.8 * a) + 0.3 * div
        ret = self._sig(0.2 + s @ self.RET + 1.2 * div - 4.0 * a)
        cmp_ = self._sig(-3.6 + s @ self.CMP + 6.0 * a - 1.0 * div)
        clicks = s * self.ENG[None]
        small = (clicks * self.SMALL[None]).sum(axis=1) / clicks.sum(axis=1).clip(1e-9)
        return {"retention": ret, "complaint": cmp_, "small": small, "revenue": a * eng}

    def truth(self, X):
        r = self.rates(X)
        return {o: r[o] for o in self.outputs}

    def history(self, k):
        rng = np.random.default_rng([43, k])
        S = rng.dirichlet(np.ones(5), size=self.n)
        a = rng.uniform(0, 0.3, size=self.n)
        X = np.column_stack([S, a])
        N = rng.integers(*self.n_users, size=self.n)
        R = self.rates(X)
        labels = {o: rng.binomial(N, np.clip(R[o], 1e-4, 1 - 1e-4)) / N for o in self.outputs}
        obj = R["revenue"] + rng.normal(0, 0.01, size=self.n)   # revenue per user, noisy
        return X, labels, {o: R[o] for o in self.outputs}, obj

    def side(self, m, x):
        import gurobipy as gp
        m.addConstr(gp.quicksum(x[j] for j in range(5)) == 1.0)

    obj_sense = "max"


class Grid:
    """Two-period EV-and-PV dispatch on the Baran & Wu (1989) 33-bus feeder
    (data/grid/case33bw.json, from pandapower), after Panagi, Spanias & Aristidou
    (2026). Substation at 1.03 pu. Midday (35% of the feeder load): EV charging at
    buses 17, 32, 28 (<= 0.3 MW each: few EVs plugged in) and PV output at buses
    14, 30, 24 (<= 3 MW). Evening (50% load): EV charging at the same buses
    (<= 1.5 MW), each bus's total charging <= 1.5 MWh. Known linear value: 1 per MWh
    charged, 0.6 per MWh of PV used. LEARNED voltage limits, from noisy voltage
    measurements (sd 0.005 pu) at 300 historical operating points: midday v14,
    v30 <= 1.05 (PV pushes them up), evening v17, v32 >= 0.95 (charging pulls them
    down). At the true optimum all four bind. Truth: exact AC power flow by
    backward-forward sweep (radial; reproduces the feeder's textbook minimum 0.9131
    pu at bus 17 under the base load and a 1.00 pu substation)."""
    name = "grid"
    EV, PV = (17, 32, 28), (14, 30, 24)
    V0, LOAD_NOON, LOAD_EVE, CAP = 1.03, 0.35, 0.5, 1.5
    lb = np.zeros(9)
    ub = np.array([0.3, 0.3, 0.3, 3.0, 3.0, 3.0, 1.5, 1.5, 1.5])
    W = np.array([1.0, 1.0, 1.0, 0.6, 0.6, 0.6, 1.0, 1.0, 1.0])
    n = 300
    SD = 0.005

    def __init__(self):
        c = json.load(open(os.path.join("data", "grid", "case33bw.json")))
        self.nb = 33
        zb = c["vn_kv"] ** 2 / 1.0
        self.parent = np.full(self.nb, -1)
        self.zl = np.zeros(self.nb, complex)
        for l in c["lines"]:
            if l["in_service"]:
                self.parent[l["to"]] = l["from"]
                self.zl[l["to"]] = (l["r_ohm"] + 1j * l["x_ohm"]) / zb
        ch = {i: [] for i in range(self.nb)}
        for i in range(self.nb):
            if self.parent[i] >= 0:
                ch[self.parent[i]].append(i)
        self.order, q = [0], [0]
        while q:
            b = q.pop(0)
            for cc in ch[b]:
                self.order.append(cc)
                q.append(cc)
        self.S0 = np.zeros(self.nb, complex)
        for ld in c["loads"]:
            self.S0[ld["bus"]] += ld["p_mw"] + 1j * ld["q_mvar"]
        self.outputs = ["v14", "v30", "v17", "v32"]
        self.sense = {"v14": -1.0, "v30": -1.0, "v17": 1.0, "v32": 1.0}
        self.limit = {"v14": 1.05, "v30": 1.05, "v17": 0.95, "v32": 0.95}
        self.noise_sd_at_limit = {o: self.SD for o in self.outputs}

    def _pf(self, load, ev, pv):
        S = load * self.S0.copy()
        for j, b in enumerate(self.EV):
            S[b] += ev[j]
        for j, b in enumerate(self.PV):
            S[b] -= pv[j]
        V = np.full(self.nb, self.V0, complex)
        for _ in range(200):
            Ib = np.conj(S / V)
            for b in reversed(self.order[1:]):
                Ib[self.parent[b]] += Ib[b]
            Vn = V.copy()
            Vn[0] = self.V0
            for b in self.order[1:]:
                Vn[b] = Vn[self.parent[b]] - self.zl[b] * Ib[b]
            if np.abs(Vn - V).max() < 1e-12:
                break
            V = Vn
        return np.abs(Vn)

    def truth(self, X):
        out = {o: [] for o in self.outputs}
        for x in np.atleast_2d(X):
            vn = self._pf(self.LOAD_NOON, x[:3], x[3:6])
            ve = self._pf(self.LOAD_EVE, x[6:9], np.zeros(3))
            out["v14"].append(vn[14]); out["v30"].append(vn[30])
            out["v17"].append(ve[17]); out["v32"].append(ve[32])
        return {o: np.array(v) for o, v in out.items()}

    def history(self, k):
        rng = np.random.default_rng([47, k])
        X = rng.uniform(self.lb, self.ub, size=(self.n, 9))
        T = self.truth(X)
        labels = {o: T[o] + self.SD * rng.standard_normal(self.n) for o in self.outputs}
        return X, labels, T, None

    def side(self, m, x):
        for i in range(3):
            m.addConstr(x[i] + x[6 + i] <= self.CAP)

    def known_obj(self):
        return self.W

    def true_obj(self, x):
        return float(self.W @ x)

    obj_sense = "max"


INSTANCES = {"pricing": Pricing, "pricing2": PricingBand, "rec": Rec, "grid": Grid}


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------
def stage_truth(args):
    inst = INSTANCES[args.inst]()
    rng = np.random.default_rng(0)
    X = rng.uniform(inst.lb, inst.ub, size=(2000 if args.inst == "grid" else 20000, len(inst.lb)))
    if args.inst == "rec":
        X[:, :5] = rng.dirichlet(np.ones(5), size=len(X))
    T = inst.truth(X)
    out = {"inst": args.inst, "limits": inst.limit, "sense": inst.sense,
           "feasible_share_joint": float(np.mean(np.all([inst.sense[o] * (T[o] - inst.limit[o]) >= 0
                                                         for o in inst.outputs], axis=0))),
           "feasible_share": {o: float(np.mean(inst.sense[o] * (T[o] - inst.limit[o]) >= 0)) for o in inst.outputs},
           "pct": {o: np.percentile(T[o], [5, 25, 50, 75, 95]).round(4).tolist() for o in inst.outputs}}
    if args.inst.startswith("pricing"):
        out.update(p_unc=inst.p_unc.tolist(), C=inst.C.tolist())
    print(json.dumps(out, indent=1))
    with open(os.path.join(OUT_DIR, f"newinst_{args.inst}_truth.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def stage_nominal(args):
    import torch
    import gurobipy as gp
    from gurobipy import GRB
    from probe_focp import MLPModel
    torch.set_num_threads(1)
    inst = INSTANCES[args.inst]()
    hidden = tuple(int(v) for v in args.hidden.split("x"))
    lb, ub = inst.lb, np.where(inst.ub > inst.lb, inst.ub, inst.lb + 1)
    for k in range(args.first, args.first + args.n):
        path = os.path.join(OUT_DIR, f"newinst_{args.inst}_r{k:03d}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        X, labels, clean, obj = inst.history(k)
        fits = {}
        learned_obj = not hasattr(inst, "known_obj")
        for o in inst.outputs + (["_obj"] if learned_obj else []):
            y = obj if o == "_obj" else labels[o]
            mm = MLPModel(X, lb, ub, y, alpha=args.alpha, hidden=hidden)
            th, info = mm.cold_fit(y, seed=k)
            thc = mm.train(clean[o], th)[0] if o != "_obj" else None
            fits[o] = (mm, th, thc)
        rec = {"inst": args.inst, "run": k, "limits": inst.limit, "rows": [],
               "fit_rmse": {o: float(np.sqrt(np.mean((fits[o][0].predict(X, fits[o][1]) - clean[o]) ** 2)))
                            for o in inst.outputs}}
        for mg in [0.0] + list(args.margins):
            m = gp.Model()
            m.Params.OutputFlag = 0
            m.Params.TimeLimit = 300
            m.Params.Threads = 1
            x = [m.addVar(lb=float(inst.lb[j]), ub=float(inst.ub[j])) for j in range(len(inst.lb))]
            inst.side(m, x)
            u = [2.0 * (x[j] - lb[j]) / (ub[j] - lb[j]) - 1.0 for j in range(len(x))]
            for o in inst.outputs:
                mm, th, _ = fits[o]
                e = mm.gurobi_out(m, u, th)
                m.addConstr(inst.sense[o] * e >= inst.sense[o] * inst.limit[o] + mg * inst.noise_sd_at_limit[o])
            if learned_obj:
                mo, tho, _ = fits["_obj"]
                oexpr = mo.gurobi_out(m, u, tho)
            else:
                oexpr = gp.quicksum(float(cj) * x[j] for j, cj in enumerate(inst.known_obj()))
            m.setObjective(oexpr, GRB.MAXIMIZE if inst.obj_sense == "max" else GRB.MINIMIZE)
            ts = time.time()
            m.optimize()
            row = {"margin": mg, "status": int(m.Status), "time_s": time.time() - ts, "feasible": m.SolCount > 0}
            if m.SolCount > 0:
                xs = np.clip(np.array([v.X for v in x]), inst.lb, inst.ub)
                T = inst.truth(xs)
                row.update(x=xs.tolist(), obj_model=float(m.ObjVal), per={})
                for o in inst.outputs:
                    mm, th, thc = fits[o]
                    h, c, t = float(mm.predict(xs[None], th)[0]), float(mm.predict(xs[None], thc)[0]), float(T[o][0])
                    row["per"][o] = {"h": h, "clean": c, "truth": t,
                                     "truth_ok": bool(inst.sense[o] * (t - inst.limit[o]) >= 0),
                                     "clean_ok": bool(inst.sense[o] * (c - inst.limit[o]) >= -1e-9),
                                     "binding": bool(abs(inst.sense[o] * (h - inst.limit[o])
                                                         - mg * inst.noise_sd_at_limit[o]) < 1e-3 * inst.noise_sd_at_limit[o] + 1e-6)}
                row["truth_ok"] = all(v["truth_ok"] for v in row["per"].values())
                row["clean_ok"] = all(v["clean_ok"] for v in row["per"].values())
                if args.inst.startswith("pricing"):
                    row["true_revenue"] = float(inst.revenue(xs[None])[0])
                elif args.inst == "rec":
                    row["true_revenue"] = float(inst.rates(xs)["revenue"][0])
                else:
                    row["true_revenue"] = inst.true_obj(xs)
            rec["rows"].append(row)
        rec["time_s"] = time.time() - t0
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1)
        r0 = rec["rows"][0]
        print(f"{args.inst} r{k}: nominal truth_ok {r0.get('truth_ok')} binding "
              f"{[o for o, v in r0.get('per', {}).items() if v['binding']]}; margins "
              + ", ".join(f"{r_['margin']:g}: {'infeas' if not r_['feasible'] else r_['truth_ok']}" for r_ in rec["rows"][1:])
              + f" ({rec['time_s']:.0f}s)", flush=True)


def stage_summary(args):
    R = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"newinst_{args.inst}_r*.json")))]
    print(f"{args.inst}: {len(R)} runs; fit RMSE vs clean labels "
          + ", ".join(f"{o} {np.mean([r['fit_rmse'][o] for r in R]):.4g}" for o in R[0]["fit_rmse"]))
    outs = list(R[0]["limits"])
    for i, mg in enumerate([r_["margin"] for r_ in R[0]["rows"]]):
        rows = [r["rows"][i] for r in R]
        f = [x for x in rows if x["feasible"]]
        base = [r["rows"][0].get("true_revenue") for r in R]
        loss = [100 * (b - x["true_revenue"]) / b for x, b in zip(rows, base) if x["feasible"] and b]
        print(f"margin {mg:g}: feasible {len(f)}/{len(rows)}, joint truth {np.mean([x['truth_ok'] for x in f]):.2f}, "
              f"joint clean {np.mean([x['clean_ok'] for x in f]):.2f}, per output truth "
              + ", ".join(f"{o} {np.mean([x['per'][o]['truth_ok'] for x in f]):.2f}" for o in outs)
              + f", true objective lost {np.mean(loss) if loss else float('nan'):.2f}%")
    nb = [sum(v["binding"] for v in r["rows"][0].get("per", {}).values()) for r in R]
    print(f"binding constraints at the nominal: {np.bincount(nb).tolist()} (count of runs with 0, 1, 2, ...)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", choices=list(INSTANCES), required=True)
    ap.add_argument("--stage", choices=["truth", "nominal", "summary"], required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--hidden", default="16x16")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--margins", type=float, nargs="*", default=[0.5, 1.0, 2.0])
    args = ap.parse_args()
    {"truth": stage_truth, "nominal": stage_nominal, "summary": stage_summary}[args.stage](args)
