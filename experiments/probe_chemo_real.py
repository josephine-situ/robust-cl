"""Real-chemotherapy pilot for FO-CP (R5; JS 2026-12-04, "go ahead with the
chemotherapy pilot"). A go/no-go, not a paper result: does FO-CP prescribe at
all on the REAL gastric data, and how do its decisions fare under the protocol's
judge? (The semi-synthetic SS2 instance, probe_ss2.py, was dropped on 2026-12-01
because FO-CP abstained at eps = 0.1 on every cohort.) A probe for Paper A: it
imports no runner and writes only results/paper_a/prelim/chemo_real_*.

Instance (probe_p2net.setup(None), as SS2): Maragno et al.'s gastric instance, 320
training arms and 96 held-out test cohorts. The five toxicity outcomes (TOX) are
learned constraints h_k(x) <= b_k on the RAW rate, b_k = the raw rate at the 0.6
percentile rank of the training rates; the objective is the protocol's survival
model (its CV pick, fixed); at most 3 drugs in the convex hull of the training
regimens; the context is fixed to the test cohort.

Labels: the REAL training-arm rates (no simulation, one data realization).
Judge: the protocol's ground-truth ensemble fitted to all retained arms
(inst.gt_constraints, on the percentile scale against rhs = 0.6 with the
protocol's 1e-4 tolerance; inst.gt_objective for survival), per outcome and
jointly. The embedded networks never judge.

Noise model: binomial sampling of an arm's rate, sigma_ik = sqrt(p~ (1 - p~) / N_i),
p~ = the 5-fold out-of-fold prediction of the chosen network (folds of
probe_focp.cv_net), clipped to [P_CLIP, 1 - P_CLIP]. This is a PLUG-IN estimate of
the sampling noise; it ignores between-trial heterogeneity (a larger noise level
would only raise the radius).

Networks: architectures that passed SS2's solve-time screen (ss2_net_screen_*;
label-independent, reused), architecture x alpha by 5-fold CV on the real labels
per outcome (stage cv, SS2's ALPHAS). theta0 = the cold fit polished to a local
minimum (probe_focp.polish), stored once (stage fit) and reloaded, never refit.

Cohorts: 10 of the 96 fixed in advance, c = 0, 10, ..., 90 (COHORTS).

Radius (c) at eps = 0.1, N = 200 draws, joint over the five outcomes: per draw i,
e'_k = sigma_k N(0, I), W_ik = max over a slice of [h_k(x; T(y_k + e'_k)) -
h_k(x; theta0_k)] / ||sigma_k dh_k/dy||, W_i = max_k W_ik; R = the
ceil((N+1)(1-eps))-th smallest. R_union: the max over the UNION of the 10 cohorts'
slices (SS2.slice_points: the cohort's context with every training regimen and
same-drug mixes); R_cohort[c] over cohort c's slice alone, beside it.

Per cohort (stage run), every row under the 1-hour, 6-core budget:
  nominal       the five networks at b_k
  margin m      h_k <= b_k - m x median(sigma_k), m in SS2's MARGINS
  focp / focpc  FO-CP at R_union, the paper's one protocol (probe_multi's focp()
                with --budget 3600 --inter-limit 60 --mip-start): no round cap,
                60-s intermediate masters (one with no incumbent at 60 s retries with
                the rest of the hour), a MIP start from the best decision in hand that
                meets every cut, a master whose answer separation certifies but that
                was not proved optimal re-solved with the rest of the budget; separation
                per outcome by probe_focp.ascend, zero + warm + 4 random starts, 20
                steps, relabelings boxed in [0, 1]; tau_k = 0.05 median sigma_k).
                focp = the loop's last decision; focpc = the best decision
                separation certified in any round, with its master's status (abstain
                if none). Nominal and margins: one solve each, 1 hour on 6 cores
  focp_cohort / focp_cohortc   the same at R_cohort[c]
For every decision (x stored): per-outcome model value, GT percentile, GT feasibility,
joint GT feasibility, survival as the GT ensemble predicts it (gt_os, months; the
paper's objective metric, reported as survival lost against the nominal) and the
embedded survival model's objective (obj = -model survival; secondary); its certified radius
r_hat(x) = min_k (b_k - h_k(x)) / ||sigma_k dh_k/dy(x)|| (first order) and level
eps_hat = P(W > r_hat) over the stored draws, read against cohort c's W (eps_hat)
and the union's (eps_hat_union).

    python experiments/probe_chemo_real.py --stage cv --arch 10x5
    python experiments/probe_chemo_real.py --stage fit
    python experiments/probe_chemo_real.py --stage run --cohort 0 [--budget 3600]
    python experiments/probe_chemo_real.py --stage summary
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_focp import (WORKERS, MLPModel, Sensitivity, _pool, _save, arch_tag, ascend,  # noqa: E402
                        cv_net, parse_arch)
from probe_p2net import P_CLIP, TOX, setup  # noqa: E402
from probe_ss2 import ALPHAS, MARGINS, SS2, _radius_draw  # noqa: E402
from src.methods.nominal import train_constraint_models  # noqa: E402

OUT_DIR = os.path.join("results", "paper_a", "prelim")
PFX = "chemo_real"
COHORTS = list(range(0, 96, 10))         # fixed in advance: 0, 10, ..., 90
INTER = 60.0                             # intermediate master limit, s
GT_TOL = 1e-4                            # the protocol's violation tolerance (src/evaluation/metrics.py)


class Real(SS2):
    """SS2's instance, master and slices, with the REAL labels and no truth network."""

    def __init__(self):
        self.inst, self.lb, self.ub_s, self.N, raw, self.b = setup(None)
        inst = self.inst
        self.X = inst.X_train
        self.n = len(self.X)
        trained = train_constraint_models(inst)                      # the protocol's CV picks
        self.obj_only = [[e for e in row if e[2] != 0.0] for row in trained]   # survival only
        self.y = {t: np.asarray(raw[t], float) for t in TOX}
        self.js = {t: next(i for i, c in enumerate(inst.constraints) if c.name == f"{t}_constraint") for t in TOX}
        self.treat = np.array([j for j in range(inst.n_features) if j not in set(inst.context_var_indices)])
        self.ind = np.array([j for j, f in enumerate(inst.feature_names) if f.endswith("_Ind")])

    def model(self, t, hidden, alpha):
        return MLPModel(self.X, self.lb, self.ub_s, self.y[t], alpha=alpha, hidden=hidden)

    def gt(self, x):
        """The protocol's judge (the GT ensemble on all retained arms)."""
        out = {}
        for t in TOX:
            j = self.js[t]
            v = float(np.asarray(self.inst.gt_constraints[j](x)).flat[0])
            rhs = float(self.inst.constraints[j].rhs)
            out[t] = {"gt_pct": v, "gt_ok": bool(v - rhs <= GT_TOL)}
        os_ = -float(np.asarray(self.inst.gt_objective(x)).flat[0])
        return out, os_


def stage_cv(args):
    s = Real()
    hidden = parse_arch(args.arch)
    sp = os.path.join(OUT_DIR, f"ss2_net_screen_{arch_tag(hidden)}.json")
    if not (os.path.exists(sp) and json.load(open(sp))["ok"]):
        print(f"{arch_tag(hidden)} did not pass SS2's screen: no CV")
        return
    for t in ([args.outcome] if args.outcome else TOX):
        def make_model(h, a, Xt, yt):
            return MLPModel(Xt, s.lb, s.ub_s, yt, alpha=a, hidden=h)
        cv_net(hidden, make_model, s.X, s.y[t], ALPHAS, f"{PFX}_net_cv_{t}_{arch_tag(hidden)}.json")


def chosen(t):
    ok = {tuple(json.load(open(p))["hidden"]) for p in glob.glob(os.path.join(OUT_DIR, "ss2_net_screen_*.json"))
          if json.load(open(p))["ok"]}
    rows = []
    for p in glob.glob(os.path.join(OUT_DIR, f"{PFX}_net_cv_{t}_*.json")):
        f = json.load(open(p))
        if tuple(f["hidden"]) in ok:
            rows += [dict(r, hidden=tuple(f["hidden"])) for r in f["rows"]]
    if not rows:
        raise SystemExit(f"no CV rows for {t}: run --stage cv first")
    best = min(rows, key=lambda r: r["cv_mse"])
    return best["hidden"], best["alpha"], best["cv_mse"], best["cv_se"]


P_FITS = os.path.join(OUT_DIR, f"{PFX}_fits.npz")
P_W = os.path.join(OUT_DIR, f"{PFX}_W.npz")
P_FIT = os.path.join(OUT_DIR, f"{PFX}_fit.json")


def stage_fit(args):
    """Chosen networks, out-of-fold p~ and sigma, theta0 (polished), radius (c)
    over the 10 cohorts' slices. Resumable (W saved per block of 20 draws)."""
    import torch
    from probe_focp import polish
    torch.set_num_threads(args.threads)
    s = Real()
    meta = json.load(open(P_FIT)) if os.path.exists(P_FIT) else {}
    ch = {t: chosen(t) for t in TOX}
    meta["models"] = {t: {"hidden": list(ch[t][0]), "alpha": ch[t][1], "cv_mse": ch[t][2], "cv_se": ch[t][3]}
                      for t in TOX}
    meta.update(cohorts=COHORTS, b=s.b, label_var={t: float(s.y[t].var()) for t in TOX})
    models = {t: s.model(t, *ch[t][:2]) for t in TOX}
    if os.path.exists(P_FITS):
        z = np.load(P_FITS)
        th0 = {t: z[f"theta0_{t}"] for t in TOX}
        sig = {t: z[f"sigma_{t}"] for t in TOX}
    else:
        th0, sig, store, meta["polish"], meta["oof"] = {}, {}, {}, {}, {}
        folds = np.array_split(np.random.default_rng(2026).permutation(s.n), 5)   # cv_net's folds
        for t in TOX:
            hid, a = ch[t][:2]
            y = s.y[t]
            poof = np.zeros(s.n)
            for f, te in enumerate(folds):
                tr = np.setdiff1d(np.arange(s.n), te)
                mf = MLPModel(s.X[tr], s.lb, s.ub_s, y[tr], alpha=a, hidden=hid)
                thf, _ = mf.cold_fit(y[tr], seed=f)
                poof[te] = mf.predict(s.X[te], thf)
            p = np.clip(poof, P_CLIP, 1 - P_CLIP)
            sig[t] = np.sqrt(p * (1 - p) / s.N)
            raw, info = models[t].cold_fit(y, seed=0)
            th0[t], pinfo = polish(models[t], y, raw)
            store.update({f"theta0_{t}": th0[t], f"raw_{t}": raw, f"poof_{t}": poof, f"sigma_{t}": sig[t]})
            meta["polish"][t] = dict(pinfo, dead_retries=info["dead_retries"])
            resid = y - poof
            meta["oof"][t] = {"mse": float(np.mean(resid ** 2)), "clipped": int(np.sum((poof < P_CLIP) | (poof > 1 - P_CLIP))),
                              "sigma_median": float(np.median(sig[t])),
                              "sigma_range": [float(sig[t].min()), float(sig[t].max())],
                              # Pearson dispersion of the binomial plug-in: ~1 if sampling noise explains the residuals
                              "pearson_dispersion": float(np.mean(resid ** 2 / sig[t] ** 2))}
            print(f"fit {t}: {arch_tag(hid)} alpha {a:g}; OOF MSE {meta['oof'][t]['mse']:.5f}, sigma median "
                  f"{meta['oof'][t]['sigma_median']:.4f}, Pearson dispersion {meta['oof'][t]['pearson_dispersion']:.2f}; "
                  f"polish eigmin {pinfo['eigmin_in']:.2e} -> {pinfo['eigmin_out']:.2e}", flush=True)
        np.savez(P_FITS, **store)
        _save(os.path.basename(P_FIT), meta)
    if "R_union" not in meta:
        parts = [s.slice_points(c, args.seed, n_mix=args.n_mix) for c in COHORTS]
        Xs = np.vstack(parts)
        cid = np.concatenate([np.full(len(q), i) for i, q in enumerate(parts)])
        n_coh = len(COHORTS)
        snorm, h0 = {}, {}
        for t in TOX:
            sens = Sensitivity(models[t], th0[t], s.y[t])
            snorm[t] = np.concatenate([np.linalg.norm(sig[t][:, None] * sens.dh_dy(Xs[i:i + 2000], args.lam_rel),
                                                      axis=0) for i in range(0, len(Xs), 2000)])
            h0[t] = models[t].predict(Xs, th0[t])
        W = dict(np.load(P_W)) if os.path.exists(P_W) else {t: np.zeros((0, n_coh)) for t in TOX}
        t1 = time.time()
        for i0 in range(len(W[TOX[0]]), args.n_draws, 20):
            block = range(i0, min(i0 + 20, args.n_draws))
            jobs = [(t, i) for i in block for t in TOX]
            argl = [(models[t], s.y[t], th0[t], Xs, cid, n_coh, h0[t], snorm[t], sig[t],
                     (args.seed, 0, 11, i, TOX.index(t))) for t, i in jobs]
            out = (list(_pool(WORKERS).map(_radius_draw, *zip(*argl))) if WORKERS > 1
                   else [_radius_draw(*a) for a in argl])
            for t in TOX:
                W[t] = np.vstack([W[t]] + [o[None] for (tt, _), o in zip(jobs, out) if tt == t])
            np.savez(P_W, **W)
            print(f"fit radius: {block[-1] + 1}/{args.n_draws} draws on {len(Xs)} points, "
                  f"{(time.time() - t1) / 60:.1f} min", flush=True)
        N = args.n_draws
        kk = min(int(np.ceil((N + 1) * (1 - args.eps))), N)
        Wu = np.max([W[t].max(axis=1) for t in TOX], axis=0)
        Wc = np.max([W[t] for t in TOX], axis=0)
        meta.update(R_union=float(np.sort(Wu)[kk - 1]),
                    R_union_by_outcome={t: float(np.sort(W[t].max(axis=1))[kk - 1]) for t in TOX},
                    R_cohort={str(c): float(np.sort(Wc[:, i])[kk - 1]) for i, c in enumerate(COHORTS)},
                    n_points=int(len(Xs)), n_mix=args.n_mix, n_draws=N, eps=args.eps,
                    radius_s=time.time() - t1, job=os.environ.get("SLURM_JOB_ID", "local"))
        _save(os.path.basename(P_FIT), meta)
    byo = ", ".join(f"{t} {v:.2f}" for t, v in meta["R_union_by_outcome"].items())
    rc = list(meta["R_cohort"].values())
    print(f"fit: R_union {meta['R_union']:.2f} (by outcome {byo}); R_cohort {min(rc):.2f} to {max(rc):.2f}", flush=True)


def stage_run(args):
    import torch
    torch.set_num_threads(args.threads)
    s = Real()
    c = args.cohort
    ci = COHORTS.index(c)
    meta = json.load(open(P_FIT))
    if "R_union" not in meta:
        raise SystemExit("run --stage fit first")
    ch = {t: (tuple(meta["models"][t]["hidden"]), meta["models"][t]["alpha"]) for t in TOX}
    models = {t: s.model(t, *ch[t]) for t in TOX}
    z = np.load(P_FITS)
    th0 = {t: z[f"theta0_{t}"] for t in TOX}
    sig = {t: z[f"sigma_{t}"] for t in TOX}
    zW = np.load(P_W)
    Wc = np.max([zW[t][:, ci] for t in TOX], axis=0)
    Wu = np.max([zW[t].max(axis=1) for t in TOX], axis=0)
    sens = {t: Sensitivity(models[t], th0[t], s.y[t]) for t in TOX}
    sd = {t: float(np.median(sig[t])) for t in TOX}
    tau = {t: 0.05 * sd[t] for t in TOX}
    budget = args.budget
    path = os.path.join(OUT_DIR, f"{PFX}_c{c:03d}.json")
    rec = json.load(open(path)) if os.path.exists(path) else {"cohort": c, "rows": []}
    rec.update(b=s.b, R_union=meta["R_union"], R_cohort=meta["R_cohort"][str(c)], sigma_median=sd,
               budget=budget, inter=INTER, grb_threads=int(os.environ.get("GRB_THREADS", "1")), workers=WORKERS)
    rec.setdefault("jobs", [])
    jid = os.environ.get("SLURM_JOB_ID", "local")
    if jid not in rec["jobs"]:
        rec["jobs"].append(jid)

    def save():
        _save(os.path.basename(path), rec)

    def judge(x):
        gt, os_ = s.gt(x)
        out = {"x": x.tolist(), "outcomes": {}, "gt_os": os_}
        rhat = np.inf
        for t in TOX:
            h = float(models[t].predict(x[None], th0[t])[0])
            sn = float(np.linalg.norm(sig[t] * sens[t].dh_dy(x[None], args.lam_rel)[:, 0]))
            r_t = (s.b[t] - h) / sn if sn > 0 else (np.inf if h <= s.b[t] else -np.inf)
            rhat = min(rhat, r_t)
            out["outcomes"][t] = dict(gt[t], h=h, rhat=float(r_t))
        out["gt_ok"] = all(gt[t]["gt_ok"] for t in TOX)
        out["rhat"] = float(rhat)
        out["eps_hat"] = float(np.mean(Wc > rhat))
        out["eps_hat_union"] = float(np.mean(Wu > rhat))
        return out
    done = {(r["kind"], r["param"]) for r in rec["rows"]}

    def add(kind, param, res, **extra):
        row = {"kind": kind, "param": param, "status": res["status"], "time_s": res["time_s"],
               "prescribed": res["x"] is not None, "obj": res.get("obj"), "mip_gap": res.get("mip_gap")}
        if res["x"] is not None:
            row.update(judge(np.asarray(res["x"])))
        row.update(extra)
        rec["rows"].append(row)
        done.add((kind, param))
        save()

    def net_master(shift=None, cuts=None, limit=None, start=None):
        m, x, u = s.master(c, limit=limit if limit is not None else budget)
        if start is not None:                 # a partial MIP start on x; Gurobi completes the rest
            for v, val in zip(x, start):
                v.Start = float(val)
        for t in TOX:
            m.addConstr(models[t].gurobi_out(m, u, th0[t]) <= s.b[t] - (shift or {}).get(t, 0.0))
            for th in (cuts or {}).get(t, []):
                m.addConstr(models[t].gurobi_out(m, u, th) <= s.b[t] - tau[t])
        return s.solve(m, x)

    if ("nominal", 0.0) not in done:
        add("nominal", 0.0, net_master())
    for mg in MARGINS:
        if ("margin", mg) not in done:
            add("margin", mg, net_master(shift={t: mg * sd[t] for t in TOX}))

    def best_start(cands, cuts):
        """probe_multi's MIP start: among decisions in hand (x, model objective), the
        best that satisfies every nominal constraint and every cut; None if none does."""
        best, bv = None, np.inf
        for xx, ob in cands:
            ok = all(float(models[t].predict(xx[None], th0[t])[0]) <= s.b[t] for t in TOX)
            ok = ok and all(float(models[t].predict(xx[None], th)[0]) <= s.b[t] - tau[t]
                            for t in TOX for th in cuts[t])
            if ok and ob < bv:
                best, bv = xx, ob
        return best

    def focp(kind, R):
        """probe_multi's focp() under --budget 3600 --inter-limit 60 --mip-start (the
        paper's one FO-CP protocol, JS 2026-12-04), all five outcomes capped."""
        ck = path.replace(".json", f"_{kind}_cuts.npz")
        loop = rec.setdefault("loops", {}).setdefault(kind, [])
        cuts, zs = {t: [] for t in TOX}, {t: [] for t in TOX}
        if os.path.exists(ck) and loop:
            zc = np.load(ck)
            for t in TOX:
                cuts[t], zs[t] = list(zc[f"cuts_{t}"]), list(zc[f"zs_{t}"])
        rng = np.random.default_rng([args.seed, c, 13, len(loop), 0 if kind == "focp" else 1])
        used0 = loop[-1].get("wall", 0.0) if loop else 0.0
        t_loop, conv, res, final = time.time(), False, None, False
        statuses = rec.setdefault("statuses", {}).setdefault(kind, [])
        cands = [(np.array(r_["x"]), r_["obj"]) for r_ in rec["rows"] if r_["kind"] == "margin" and r_["prescribed"]]
        cands += [(np.array(i["x"]), i["obj"]) for i in loop if "x" in i]
        n_started = 0

        def used():
            return used0 + time.time() - t_loop
        while used() < budget:
            lim = max(1.0, budget - used()) if final else min(INTER, budget - used())
            st = best_start(cands, cuts)
            n_started += st is not None
            res = net_master(cuts=cuts, limit=lim, start=st)
            statuses.append(res["status"])
            if res["x"] is None:
                if not final and res["status"] == 9 and used() < budget - 1:
                    final = True                       # no incumbent in INTER: give it the rest
                    continue
                break
            x = res["x"]
            cands.append((x, res["obj"]))
            it = {"obj": res["obj"], "master_s": res["time_s"], "status": res["status"], "final": final,
                  "n_cuts": {t: len(cuts[t]) for t in TOX}, "worst": {}, "sep_s": {}, "x": x.tolist()}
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
                best = ascend(models[t], x, s.y[t], sig[t], R, th0[t], starts, args.lam_rel,
                              sign=1.0, max_steps=20, box=(0.0, 1.0))
                worst = float(models[t].predict(x[None], best["theta"])[0])
                it["worst"][t], it["sep_s"][t] = worst, time.time() - t1
                if worst > s.b[t]:
                    cuts[t].append(best["theta"])
                    zs[t].append(best["z"])
                    added += 1
            it["wall"] = used()
            loop.append(it)
            print(f"chemo c{c} {kind} iter {len(loop)}: obj {res['obj']:.3f} cuts +{added} worst-b "
                  + " ".join(f"{t} {(it['worst'][t] - s.b[t]) / sd[t]:+.2f}sd" for t in TOX)
                  + f" (master {res['time_s']:.0f}s st {res['status']}, sep {sum(it['sep_s'].values()):.0f}s, "
                    f"wall {it['wall']:.0f}s)", flush=True)
            if added == 0:
                it["cert_x"] = x.tolist()             # separation certifies this decision
                save()
                if res["status"] != 2 and not final and used() < budget - 1:
                    final = True                      # certified incumbent: now solve this master properly
                    continue
                conv = True
                break
            final = False
            np.savez(ck, **{f"cuts_{t}": np.array(cuts[t]).reshape(len(cuts[t]), models[t].p) for t in TOX},
                     **{f"zs_{t}": np.array(zs[t]).reshape(len(zs[t]), s.n) for t in TOX})
            save()
        if res is None and loop:                       # requeued after the budget ran out: the last master
            last = loop[-1]
            res = {"status": last["status"], "time_s": 0.0, "x": np.array(last["x"]), "obj": last["obj"]}
        if res is not None and res["x"] is not None:
            add(kind, 1.0, dict(res, time_s=used()), R=R, iters=len(loop), converged=conv,
                n_cuts={t: len(cuts[t]) for t in TOX}, master_statuses=list(statuses), n_started=n_started)
        else:
            add(kind, 1.0, {"status": res["status"] if res else -1, "time_s": used(), "x": None},
                R=R, iters=len(loop), converged=False, master_statuses=list(statuses),
                abstained=bool(res is not None and res["status"] in (3, 4)))

    def certified_row(kind, R):
        """<kind>c: the best decision separation certified in any round (abstain if none)."""
        loop = rec.get("loops", {}).get(kind, [])
        conv = bool(next((r["converged"] for r in rec["rows"] if (r["kind"], r["param"]) == (kind, 1.0)), False))
        used = loop[-1]["wall"] if loop else 0.0
        cert = [i for i in loop if "cert_x" in i]
        if cert:
            b_ = min(cert, key=lambda i: i["obj"])     # minimization: the best certified decision
            add(kind + "c", 1.0, {"status": b_["status"], "time_s": used, "x": np.array(b_["cert_x"]),
                                  "obj": b_["obj"]}, R=R, converged=True, from_round=loop.index(b_) + 1,
                loop_converged=conv)
        else:
            add(kind + "c", 1.0, {"status": -1, "time_s": used, "x": None}, R=R, converged=False,
                abstained=True, loop_converged=conv)

    for kind, R in [("focp", meta["R_union"])] + ([] if args.union_only else
                                                   [("focp_cohort", meta["R_cohort"][str(c)])]):
        if (kind, 1.0) not in done:
            focp(kind, R)
        if (kind + "c", 1.0) not in done:
            certified_row(kind, R)
    rec["done"] = True
    save()
    rows = {(r["kind"], r["param"]): r for r in rec["rows"]}
    print(f"chemo c{c} done: " + "; ".join(
        f"{kd} {pm:g}: " + ("abstain" if not r_["prescribed"] else
                            f"{'ok' if r_['gt_ok'] else 'VIOL'} eps_hat {r_['eps_hat']:.2f} OS {r_['gt_os']:.2f}")
        for (kd, pm), r_ in rows.items()), flush=True)


def stage_summary(args):
    meta = json.load(open(P_FIT))
    print("models: " + "; ".join(f"{t} {arch_tag(v['hidden'])} a{v['alpha']:g} CV MSE {v['cv_mse']:.5f} "
                                 f"(label var {meta['label_var'][t]:.5f})" for t, v in meta["models"].items()))
    if "oof" in meta:
        print("sigma: " + "; ".join(f"{t} median {v['sigma_median']:.4f} dispersion {v['pearson_dispersion']:.2f}"
                                    for t, v in meta["oof"].items()))
    rc = list(meta["R_cohort"].values())
    print(f"R_union {meta['R_union']:.2f} (by outcome " + ", ".join(f"{t} {v:.2f}" for t, v in
                                                                 meta["R_union_by_outcome"].items())
          + f"); R_cohort {min(rc):.2f} to {max(rc):.2f}, median {np.median(rc):.2f}")
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"{PFX}_c[0-9][0-9][0-9].json")))]
    print(f"{len(recs)} cohorts")

    def cell(r):
        if r is None:
            return "-"
        if not r["prescribed"]:
            return "abstain" if r.get("abstained", r["status"] in (3, 4)) else f"none(st {r['status']})"
        return f"{'ok' if r['gt_ok'] else 'VIOL'} OS {r['gt_os']:.2f} eh {r['eps_hat']:.2f}"
    for x in recs:
        rows = {(r["kind"], r["param"]): r for r in x["rows"]}
        nom = rows.get(("nominal", 0.0))
        line = f"c{x['cohort']:02d} R_c {x['R_cohort']:.2f} | nominal {cell(nom)}"
        for k in ("focpc", "focp_cohortc"):
            r = rows.get((k, 1.0))
            loss = (nom["gt_os"] - r["gt_os"]) if (r and r["prescribed"] and nom and nom["prescribed"]) else None
            line += f" | {k} {cell(r)}" + (f" dOS {loss:+.2f}" if loss is not None else "")
        print(line)
    by = {}
    for x in recs:
        rows = {(r["kind"], r["param"]): r for r in x["rows"]}
        nom = rows.get(("nominal", 0.0))
        for key, r in rows.items():
            by.setdefault(key, []).append((r, nom))
    print("method param | cohorts | prescribed | GT joint feasible | per-outcome GT feasible | "
          "survival lost vs nominal, GT ensemble (months) | [model survival lost] | eps_hat median | optimal")
    for key in sorted(by, key=lambda kk: (kk[0], kk[1])):
        d = by[key]
        pr = [r for r, _ in d if r["prescribed"]]
        loss = [n["gt_os"] - r["gt_os"] for r, n in d if r["prescribed"] and n and n["prescribed"]]
        mloss = [r["obj"] - n["obj"] for r, n in d if r["prescribed"] and n and n["prescribed"]]   # obj = -model OS
        per = " ".join(f"{t[:4]} {np.mean([r['outcomes'][t]['gt_ok'] for r in pr]):.2f}" for t in TOX) if pr else ""
        print(f"{key[0]:13s} {key[1]:5g} | {len(d):2d} | {len(pr) / len(d):.2f} | "
              f"{np.mean([r['gt_ok'] for r in pr]) if pr else float('nan'):.2f} | {per} | "
              f"{np.mean(loss) if loss else float('nan'):+.2f} | [{np.mean(mloss) if mloss else float('nan'):+.2f}] | "
              f"{np.median([r['eps_hat'] for r in pr]) if pr else float('nan'):.2f} | "
              f"{np.mean([r['status'] in (2, 3, 4) for r, _ in d]):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cv", "fit", "run", "summary"], required=True)
    ap.add_argument("--arch", default="10x5")
    ap.add_argument("--outcome", choices=TOX, default=None)
    ap.add_argument("--cohort", type=int, default=0, choices=COHORTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--n-mix", type=int, default=300)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--lam-rel", type=float, default=None)
    ap.add_argument("--budget", type=float, default=3600.0, help="run: wall clock per decision, s")
    ap.add_argument("--union-only", action="store_true", help="run: skip FO-CP at the cohort's own radius")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    {"cv": stage_cv, "fit": stage_fit, "run": stage_run, "summary": stage_summary}[args.stage](args)
