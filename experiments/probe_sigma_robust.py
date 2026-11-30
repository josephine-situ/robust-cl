"""Robust sigma-hat for recipe step 1 (paper_plan.md, item 4; JS 2026-11-30).
The current estimator (probe_focp.sigma_hat_for: pooled 5-fold out-of-fold
RMSE, one cold fit per fold) doubled on 2 of 100 WFP redraws, where one fold's
cold fit landed in a poor minimum. Candidates, per (instance, redraw), on the
same labels and folds (KFold(5, shuffle, random_state=k), fold seeds k + 100 f):

  pooled     the current estimator, recomputed (cold fits are not reproducible
             across nodes, so the stored value is reported beside it)
  median     the median over folds of each fold's OOF RMSE
  best3      pooled OOF RMSE, each fold the best (lowest training loss) of 3
             cold fits (seeds k + 100 f, + 1000, + 2000)
  df         in-sample, degrees-of-freedom corrected, on the stored theta0:
             ||ybar - h(theta0)||^2 / (n - tr S), S = d h(X_train) / d y at theta0
             (the implicit derivative FO-CP uses, auto damping); no refits

Also the realized noise sd ||ybar - y*|| / sqrt(n) and the true sigma.
Instances: reactor arms net and ode ((32, 32), alpha by cv_alpha.json, stored
fits_<arm>_r<k>_a<alpha>.npz) and WFP ((10, 5), alpha 3, wfp_fits_r<k>_10x5_a3.npz).
Writes sigrob_<inst>_r<k>.json. Read-only on everything else.

    python experiments/probe_sigma_robust.py --inst wfp --first 0 --n 5
    python experiments/probe_sigma_robust.py --summary
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_focp import MLPModel, Sensitivity, _save  # noqa: E402

OUT_DIR = os.path.join("results", "paper_a", "prelim")


def problem(inst, k):
    """(X, lb, ub, ybar, ystar, sigma, hidden, alpha, theta0, stored sigma-hat)."""
    if inst == "wfp":
        from probe_wfp import SIGMA, WFP, labels
        w = WFP()
        X = w.X_all[w.rest]
        ybar, ystar = labels(w, w.rest, 0, k)
        z = np.load(os.path.join(OUT_DIR, f"wfp_fits_r{k}_10x5_a3.npz"))
        sp = os.path.join(OUT_DIR, f"wfp_sigmahat_10x5_r{k}_a3.json")
        return X, w.lb, w.ub_s, ybar, ystar, SIGMA, (10, 5), 3.0, z["theta0"], sp
    from probe_focp import arm_truth, chosen_alpha, setup
    i, md, sigma = setup()
    ystar, _ = arm_truth(inst, i, md)
    ybar = ystar + sigma * np.random.default_rng([0, k]).standard_normal(len(ystar))
    alpha = chosen_alpha()
    z = np.load(os.path.join(OUT_DIR, f"fits_{inst}_r{k}_a{alpha:g}.npz"))
    sp = os.path.join(OUT_DIR, f"sigmahat_{inst}_r{k}_a{alpha:g}.json")
    from probe_rc_ridge import NET_HIDDEN
    return md.X_train, i.variable_lb, i.variable_ub, ybar, ystar, sigma, NET_HIDDEN, alpha, z["theta0"], sp


def one(inst, k):
    path = os.path.join(OUT_DIR, f"sigrob_{inst}_r{k}.json")
    if os.path.exists(path):
        return
    from sklearn.model_selection import KFold
    t0 = time.time()
    X, lb, ub, ybar, ystar, sigma, hidden, alpha, theta0, sp = problem(inst, k)
    n = len(ybar)
    out = {"inst": inst, "redraw": k, "sigma": sigma, "realized": float(np.std(ybar - ystar)),
           "stored": json.load(open(sp))["sigma_hat"] if os.path.exists(sp) else None, "folds": []}
    oof1, oofb = np.empty(n), np.empty(n)
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=k).split(X)):
        mf = MLPModel(X[tr], lb, ub, ybar[tr], alpha=alpha, hidden=hidden)
        fits = []
        for extra in (0, 1000, 2000):
            th, _ = mf.cold_fit(ybar[tr], seed=k + 100 * f + extra)
            loss = float(mf.loss_t(torch.tensor(th), torch.tensor(ybar[tr])))
            fits.append((loss, th))
        r1 = ybar[te] - mf.predict(X[te], fits[0][1])
        rb = ybar[te] - mf.predict(X[te], min(fits, key=lambda a: a[0])[1])
        oof1[te], oofb[te] = r1, rb
        out["folds"].append({"rmse": float(np.sqrt(np.mean(r1 ** 2))), "rmse_best3": float(np.sqrt(np.mean(rb ** 2))),
                             "train_loss": [a[0] for a in fits]})
    out["pooled"] = float(np.sqrt(np.mean(oof1 ** 2)))
    out["median"] = float(np.median([f["rmse"] for f in out["folds"]]))
    out["best3"] = float(np.sqrt(np.mean(oofb ** 2)))
    model = MLPModel(X, lb, ub, ybar, alpha=alpha, hidden=hidden)
    sens = Sensitivity(model, theta0, ybar)
    trS = float(sum(np.trace(sens.dh_dy(X[i:i + 500], None)[i:i + 500]) for i in range(0, n, 500)))
    rss = float(np.sum((ybar - model.predict(X, theta0)) ** 2))
    out.update(df=float(np.sqrt(rss / (n - trS))), trS=trS, in_sample=float(np.sqrt(rss / n)),
               time_s=time.time() - t0, job=os.environ.get("SLURM_JOB_ID", "local"))
    _save(os.path.basename(path), out)
    print(f"{inst} r{k}: sigma {sigma}; stored {out['stored']}; pooled {out['pooled']:.4g} median {out['median']:.4g} "
          f"best3 {out['best3']:.4g} df {out['df']:.4g} (tr S {trS:.0f} of n {n}) ({out['time_s']:.0f}s)", flush=True)


def summary():
    for inst in ("net", "ode", "wfp"):
        rs = [json.load(open(p)) for p in glob.glob(os.path.join(OUT_DIR, f"sigrob_{inst}_r*.json"))]
        if not rs:
            continue
        sig = rs[0]["sigma"]
        print(f"== {inst}: {len(rs)} redraws, true sigma {sig}; ratio to the true sigma: "
              "mean, sd, min, max, # over 1.5x")
        for key in ("realized", "stored", "pooled", "median", "best3", "df", "in_sample"):
            v = np.array([r[key] for r in rs if r.get(key) is not None]) / sig
            if len(v):
                print(f"  {key:9s} {v.mean():.3f} {v.std():.3f} {v.min():.3f} {v.max():.3f} {(v > 1.5).sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", choices=["net", "ode", "wfp"], default="wfp")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary()
    else:
        torch.set_num_threads(1)
        for k in range(args.first, args.first + args.n):
            one(args.inst, k)
