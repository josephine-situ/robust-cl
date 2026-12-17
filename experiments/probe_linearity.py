"""How nearly linear is each Paper A constraint? (2026-12-16.)

"Curved" vs "nearly linear" was inferred from outcomes (the one-step ablation); this
measures it, on the stored nominal fit theta0 and radius (c) of each setting, per
redraw and constraint output, on the setting's own decision-domain sample:

  1. In the labels (what one-step separation assumes). At points x_j near the nominal
     boundary, take the first-order worst relabeling on the separation ellipsoid,
     dy_j = R sigma^2 s(x_j) / ||sigma s(x_j)|| (adverse sign), retrain from theta0,
     at 0.1, 0.25, 0.5 and 1 x R, and compare the actual move of h(x_j) with the linear one:
       ratio_t = actual / linear at t x R; curv = ratio_1 / ratio_0.5 (1 = straight
       along the worst direction; the small-scale ratios absorb the damping of the implicit
       gradient and any kink at theta0); and over the whole sample, for the retrained
       change d = h(.; T(ybar + dy)) - h(.; theta0) and the linear prediction
       lin = s(.)' dy: miss_t = ||d - lin||^2 / ||lin||^2 and corr_t = corr(d, lin).
  2. In the decision: held-out R^2 of a least-squares affine fit of h(x; theta0).
  3. Sensitivity spread: ||sigma s(x)|| over the sample (CV, p95/p5), which sets how
     unevenly the robust counterpart's protection falls over decisions.

No refit: theta0 and R are read from the stored files (the cold fit is not
reproducible across nodes). Writes results/paper_a/prelim/linearity_<setting>_r<k>.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join("results", "paper_a", "prelim")
SETTINGS = ("ode", "net", "wfp", "grid", "pricing2")
SCALES = (0.1, 0.25, 0.5, 1.0)      # fractions of R along the first-order worst relabeling


def snorm_of(sens, X, sig, lam_rel=None):
    """||sigma s(x)|| per row of X and the n x m sensitivity s."""
    S = np.concatenate([sens.dh_dy(X[i:i + 2000], lam_rel) for i in range(0, len(X), 2000)], axis=1)
    sig = np.broadcast_to(np.asarray(sig, float), (S.shape[0],))
    return np.linalg.norm(sig[:, None] * S, axis=0), S


def r2_affine(X, h, seed):
    """Held-out R^2 of an affine least-squares fit (fit on half, test on the rest)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    a, b = idx[: len(X) // 2], idx[len(X) // 2:]
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A[a], h[a], rcond=None)
    res = h[b] - A[b] @ coef
    return float(1 - np.sum(res ** 2) / np.sum((h[b] - h[b].mean()) ** 2))


def measure(model, theta0, ybar, sig, R, Xs, b, sense, n_pts, seed, box=None):
    """sense = +1 for a lower bound h >= b (the adversary lowers h)."""
    t0 = time.time()
    from probe_focp import Sensitivity
    sens = Sensitivity(model, theta0, ybar)
    sn, S = snorm_of(sens, Xs, sig)
    h0 = model.predict(Xs, theta0)
    sig_v = np.broadcast_to(np.asarray(sig, float), (len(ybar),))
    # points near the nominal boundary, on the feasible side (where separation is run)
    slack = sense * (h0 - b)
    feas = np.where(slack >= 0)[0]
    near = feas[np.argsort(slack[feas])[: max(n_pts, len(feas) // 20)]]
    pts = np.random.default_rng(seed).choice(near, size=min(n_pts, len(near)), replace=False)
    out = []
    for j in pts:
        u = -sense * R * sig_v ** 2 * S[:, j] / sn[j]
        o = {}
        for t in SCALES:
            y = ybar + t * u if box is None else np.clip(ybar + t * u, box[0], box[1])
            dy = y - ybar
            th, info = model.train(y, theta0)
            d = model.predict(Xs, th) - h0
            lin = S.T @ dy
            o[f"ratio_{t:g}"] = float(d[j] / lin[j])
            o[f"miss_{t:g}"] = float(np.sum((d - lin) ** 2) / max(np.sum(lin ** 2), 1e-30))
            o[f"corr_{t:g}"] = float(np.corrcoef(d, lin)[0, 1])
            o[f"clipped_{t:g}"] = bool(not np.allclose(dy, t * u))
        o["lin_sd"] = float(R * sn[j])
        o["curv"] = o["ratio_1"] / o["ratio_0.5"]     # 1 = straight along the worst direction (0.1 R is near the training tolerance)
        out.append(o)
    med = lambda key: float(np.median([o[key] for o in out]))
    return {"R": float(R), "n_sample": int(len(Xs)), "n_pts": len(out),
            "snorm_cv": float(sn.std() / sn.mean()), "snorm_p95_p5": float(np.quantile(sn, .95) / np.quantile(sn, .05)),
            "snorm_max_med": float(sn.max() / np.median(sn)), "r2_affine_x": r2_affine(Xs, h0, seed),
            **{f"{key}_med": med(key) for key in out[0] if key != "lin_sd" and not key.startswith("clipped")},
            "curv_min": float(min(o["curv"] for o in out)), "curv_max": float(max(o["curv"] for o in out)),
            "pts": out, "time_s": time.time() - t0}


def run(setting, k, n_pts, seed):
    import torch
    torch.set_num_threads(1)
    res = {"setting": setting, "redraw": k, "outputs": {}}
    if setting in ("ode", "net"):
        from probe_focp import (MLPModel, PRODUCT_FLOOR, arm_truth, chosen_alpha, domain_sample,
                                fits_for, radius_for, setup)
        inst, md, sigma = setup()
        alpha = chosen_alpha()
        ystar, _ = arm_truth(setting, inst, md)
        ybar = ystar + sigma * np.random.default_rng([0, k]).standard_normal(len(ystar))
        model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
        theta0, _, _ = fits_for(model, setting, k, ybar, ystar)
        Xs = domain_sample(inst.variable_lb, inst.variable_ub, inst, 20000, seed=0)
        res["outputs"]["flow"] = measure(model, theta0, ybar, sigma, radius_for(setting, k, alpha), Xs,
                                         PRODUCT_FLOOR, +1, n_pts, seed)
    elif setting == "wfp":
        from probe_focp import MLPModel, arch_tag, chosen_net
        from probe_wfp import SIGMA, T_PAL, WFP, labels
        w = WFP()
        hidden, alpha, _ = chosen_net("wfp_net")
        sfx = f"_{arch_tag(hidden)}"
        X = w.X_all[w.rest]
        ybar, _ = labels(w, w.rest, 0, k)
        model = MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
        theta0 = np.load(os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz"))["theta0"]
        R = json.load(open(os.path.join(OUT_DIR, f"wfp_focp_r{k}{sfx}_a{alpha:g}.json")))["runs"][str(k)]["radius"]["R"]
        Xs = np.vstack([X, w.domain_sample(n=15000)])
        res["outputs"]["palatability"] = measure(model, theta0, ybar, SIGMA, R, Xs, T_PAL, +1, n_pts, seed)
    else:
        from probe_multi import Multi, _load, _paths
        S = Multi(setting)
        meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
        R = meta["R"]
        Xs = S.domain_sample(5000, 0)
        for o in S.outputs:
            res["outputs"][o] = measure(models[o], th0[o], ys[o], S.sigma(o, clean), R, Xs,
                                        S.limit[o], S.sense[o], n_pts, seed, box=S.box)
    return res


def summary():
    import glob
    print(f"{'setting':9s} {'output':10s} {'runs':>4s} {'ratio@R/2':>10s} {'ratio@R':>8s} {'curv med [min,max]':>20s} "
          f"{'miss@R':>7s} {'corr@R':>7s} {'R2(x)':>6s} {'sn CV':>6s} {'p95/p5':>7s}")
    for s in SETTINGS:
        fs = sorted(glob.glob(os.path.join(OUT_DIR, f"linearity_{s}_r*.json")))
        if not fs:
            continue
        recs = [json.load(open(f)) for f in fs]
        for o in recs[0]["outputs"]:
            rr = [r["outputs"][o] for r in recs if o in r["outputs"]]
            g = lambda key: np.median([x[key] for x in rr])
            print(f"{s:9s} {o:10s} {len(rr):4d} {g('ratio_0.5_med'):10.2f} {g('ratio_1_med'):8.2f} {g('curv_med'):8.2f} "
                  f"[{min(x['curv_min'] for x in rr):4.2f},{max(x['curv_max'] for x in rr):4.2f}] {g('miss_1_med'):7.3f} "
                  f"{g('corr_1_med'):7.3f} {g('r2_affine_x'):6.3f} {g('snorm_cv'):6.2f} {g('snorm_p95_p5'):7.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=SETTINGS)
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--n-pts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
        sys.exit()
    path = os.path.join(OUT_DIR, f"linearity_{a.setting}_r{a.redraw}.json")
    if os.path.exists(path):
        print(f"{path} exists"); sys.exit()
    r = run(a.setting, a.redraw, a.n_pts, a.seed)
    r["job"] = os.environ.get("SLURM_JOB_ID", "local")
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(r, open(path, "w"), indent=1)
    for o, v in r["outputs"].items():
        print(f"{a.setting} r{a.redraw} {o}: ratio@0.1R {v['ratio_0.1_med']:.2f} @R {v['ratio_1_med']:.2f} curv "
              f"{v['curv_med']:.2f} [{v['curv_min']:.2f},{v['curv_max']:.2f}] miss@R {v['miss_1_med']:.3f} "
              f"corr@R {v['corr_1_med']:.3f} R2x {v['r2_affine_x']:.3f} snCV {v['snorm_cv']:.2f} ({v['time_s']:.0f}s)")
