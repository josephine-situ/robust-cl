"""Tree probes: re-solve nominal and RC (g = 1, R = 3.4) on the reactor and check that the
library-routed prediction meets the MIP constraint. Usage: verify_tree_routing.py rf,gbm,lineardt 16
Result 2026-11-28 after the float32 / scaled-band fix: 0/128 below (rf, gbm), lineardt exact."""
import sys, numpy as np
sys.path.insert(0, "experiments")
import probe_rc_trees as P
from probe_rc_ridge import setup, cost_vectors
from probe_focp import arm_truth, _master, _solve
from src.data.dma_mr import PRODUCT_FLOOR
inst, md, sigma = setup()
lb, ub = inst.variable_lb, inst.variable_ub
X = md.X_train; n = len(X)
ystar, _ = arm_truth("ode", inst, md)
costs = cost_vectors("paper", 20, inst)
fams = sys.argv[1].split(",")
K = int(sys.argv[2])
for fam in fams:
    for var in ("standard", "honest"):
        worst = []
        for k in range(K):
            ybar = ystar + sigma * np.random.default_rng([0, k]).standard_normal(n)
            tm = P.build_map(fam, var, X, ybar, 0, k, params=P.OVALLE[fam])
            yR = ybar[tm.rows]
            for g in (0.0, 1.0):
                m, u, x = _master(inst, lb, ub)
                f, t = tm.embed(m, x, lb, ub, yR, need_norm=g > 0)
                m.addConstr((f - g * 3.4 * sigma * t if g > 0 else f) >= PRODUCT_FLOOR)
                res = _solve(m, u, x, costs[k], lb, ub)
                xx = res["x"][None]
                lhs = tm.predict(xx, yR)[0] - g * 3.4 * sigma * np.linalg.norm(tm.S(xx)[0])
                worst.append(lhs - PRODUCT_FLOOR)
        w = np.array(worst)
        print(f"{fam:8s} {var:8s}: {K} redraws x (nominal, RC): judged lhs - floor min {w.min():+.2e}, "
              f"below -1e-6: {(w < -1e-6).sum()}/{len(w)}", flush=True)
