"""A robust objective on pricing2 (JS, 2026-12-04: "try the robust objective. I'm not
sure if objective as feasibility is the right way to frame it"). A probe for Paper A:
it imports probe_multi and probe_focp without modifying them, reloads pricing2's
stored fits (never refits), and writes only results/paper_a/prelim/robobj_pricing2_*.

Framing (the coordinator's recommendation to JS). The robust objective is not a
feasibility; it is the optimizer's curse on the objective. Pricing2's revenue is a
network r(x; theta) fitted to noisy observed revenue, and the nominal maximizes it, so
the revenue it predicts (its "promise") overstates the revenue it gets. The robust
objective, in epigraph form,

    max t   s.t.   t <= r(x; T(ybar_r + Delta))  for every Delta in the ellipsoid of radius R
                   (plus the learned demand constraints, nominal or FO-CP-protected),

(a) returns a promised value t* that is a certified lower bound: by radius (c)'s
    argument it holds against the clean-label model with probability >= 1 - eps;
(b) moves the decision only through the x-dependence of the margin (a constant shift of
    the objective changes nothing): it trades predicted revenue for revenue that is
    less sensitive to the labels.
So every decision is reported three ways, side by side: its TRUE revenue (lost against
the nominal under the true MNL, as the paper reports pricing); its promise gap
(promised value minus true revenue, and minus clean-model revenue); and whether the
promise is kept (true / clean-model revenue >= promise). The nominal's promise is its
predicted revenue. The question is whether the robust objective changes TRUE revenue
or only makes the promise honest.

Methods per redraw k (pricing2's 100 redraws):
  nominal    the stored nominal row (probe_multi), its promise = predicted revenue
  focp_con   the stored FO-CP row on the constraints only (focpsb60c, s = 1, radius (c)
             over the 4 demands), promise = predicted revenue
  nominal_p  the nominal re-solved with the polished revenue network theta0_r (the
             network every robust row embeds; a check that the polish moves nothing)
  rboth      FO-CP on the constraints AND the objective at s x R_joint, s in
             {0.5, 0.75, 1}; R_joint = radius (c) JOINT over the 4 demands and revenue
  robj       the robust objective alone (demand constraints nominal) at R_obj, radius
             (c) of the revenue network alone
  Rows <kind>c: the certified-best fallback, the reported decision (as probe_multi).

Noise. Observed revenue is sum_j p_j Y_j with Y_j the Poisson sales that are also the
demand labels, so revenue noise is a linear function of the demand noise, not
independent of it. Radius (c)'s draw i reuses EXACTLY probe_multi's demand draws (seeds
(seed, k, 11, i, j), e_j = sqrt(d_j) N(0, I), labels clipped at 0; the stored W_ij are
reused, not recomputed) and recomputes revenue from the same relabeled sales,
y'_r = sum_j p_j clip(y_j + e_j, 0); W_ir = the max over probe_multi's domain sample of
the adverse (downward) change of r over ||sigma_r s_r(x)||, sigma_r = sqrt(sum_j p_j^2
d_j) (the Poisson sd of observed revenue). R_joint = the ceil((N+1)(1-eps))-th smallest
of max(W_i,d0..d3, W_ir); R_obj the same over W_ir alone; eps = 0.1, N = 200.

theta0_r. probe_multi stores the revenue network as a cold fit (theta__obj), not
polished; separation's implicit gradient needs a local minimum, so theta0_r = polish
(theta__obj) (probe_focp.polish, fix A), stored with its prediction change; the
clean-model revenue network T(clean revenue) is trained from theta0_r.

FO-CP protocol (the one protocol of the paper; probe_multi.focp's semantics with
--budget 3600 --inter-limit 60 --mip-start): 1 hour on GRB_THREADS cores per decision;
intermediate masters stop at 60 s, one without an incumbent gets the rest of the hour;
no round cap; MIP start = the best decision in hand (by the robust model objective
min(r0, cuts - tau_r)) that meets every nominal constraint and every constraint cut;
separation starts in parallel (FOCP_WORKERS); a certified incumbent not proved optimal
is re-solved with the rest of the hour; the certified-best fallback. The objective's
cuts are t <= r(x; theta_cut) - tau_r, tau_r = 0.05 x the median sigma_r (the
constraints' tau = 0.05 sd); a revenue cut is added when separation finds
r(x; T(ybar_r + sigma_r z)) < t* at the master's x.

    python experiments/probe_robobj.py --stage fit --redraw 0
    python experiments/probe_robobj.py --stage run --redraw 0
    python experiments/probe_robobj.py --stage summary
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from gurobipy import GRB

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_focp import WORKERS, Sensitivity, _pool, ascend  # noqa: E402
from probe_multi import OBJ, Multi, _load, _paths  # noqa: E402

OUT_DIR = os.path.join("results", "paper_a", "prelim")
INST = "pricing2"
SCALES = [1.0, 0.75, 0.5]                # rboth; the order they run in (s = 1 first)
CON_ROW = ("focpsb60c", 1.0)             # probe_multi's FO-CP on the constraints, under the protocol


def _paths_r(k):
    b = os.path.join(OUT_DIR, f"robobj_{INST}_k{k:03d}")
    return {"fit_json": b + "_fit.json", "fits": b + "_fits.npz", "run": b + ".json", "cuts": b + "_{tag}_cuts.npz"}


def _save(path, obj):
    """Atomic: a reader never sees a half-written file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def _read_json(path, tries=20):
    """probe_multi's files are rewritten in place by running jobs: retry a torn read."""
    for i in range(tries):
        try:
            with open(path) as fh:
                return json.load(fh)
        except json.JSONDecodeError:
            time.sleep(3)
    raise RuntimeError(f"could not read {path}")


def _rev_labels(X, Y):
    return (X * Y).sum(axis=1)


def _w_obj_draw(model, X, Ylab, Sig, th0, Xs, h0, snorm, seeds, box):
    """Radius (c) draw for revenue (module level, for the worker pool): the demand
    relabeling of probe_multi._w_draw for each product (its exact seeds), revenue
    recomputed from it, the revenue network retrained from theta0_r; W = the max over
    the domain sample of the downward change over ||sigma_r s_r(x)||."""
    Yp = np.empty_like(Ylab)
    for j, sd in enumerate(seeds):
        e = Sig[:, j] * np.random.default_rng(list(sd)).standard_normal(len(Ylab))
        Yp[:, j] = np.clip(Ylab[:, j] + e, box[0], box[1])
    th, _ = model.train(_rev_labels(X, Yp), th0)
    adv = -(model.predict(Xs, th) - h0)
    return float((adv / snorm).max())


# --------------------------------------------------------------------------
# Per redraw: theta0_r, the clean revenue network, radius (c) for revenue
# --------------------------------------------------------------------------
def stage_fit(args):
    import torch
    from probe_focp import polish
    from probe_multi import _w_draw
    torch.set_num_threads(args.threads)
    S = Multi(INST)
    k = args.redraw
    PR, PM = _paths_r(k), _paths(INST, k)
    meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
    Ylab = np.stack([ys[o] for o in S.outputs], axis=1)
    assert np.allclose(_rev_labels(X, Ylab), ys[OBJ]), "observed revenue is not sum_j p_j Y_j"
    Dc = np.stack([clean[o] for o in S.outputs], axis=1)
    Sig = np.sqrt(np.maximum(Dc, 1e-6))                     # probe_multi's sigma per demand
    sig_r = np.sqrt((X ** 2 * Dc).sum(axis=1))              # Poisson sd of observed revenue
    mr, th_cold = obj_fit
    fit = _read_json(PR["fit_json"]) if os.path.exists(PR["fit_json"]) else {"inst": INST, "redraw": k}
    Xs = S.domain_sample(args.n_sample, args.seed)
    if os.path.exists(PR["fits"]):
        z = np.load(PR["fits"])
        th0_r, thc_r = z["theta0_r"], z["thetac_r"]
    else:
        th0_r, pinfo = polish(mr, ys[OBJ], th_cold)
        thc_r = mr.train(_rev_labels(X, Dc), th0_r)[0]
        dp = mr.predict(Xs, th0_r) - mr.predict(Xs, th_cold)
        fit.update(polish=pinfo, polish_change={"max_abs": float(np.abs(dp).max()),
                                                "max_rel": float(np.abs(dp).max() / np.abs(mr.predict(Xs, th_cold)).mean())},
                   sigma_r_median=float(np.median(sig_r)), tau_r=float(0.05 * np.median(sig_r)))
        np.savez(PR["fits"], theta0_r=th0_r, thetac_r=thc_r, sigma_r=sig_r)
        _save(PR["fit_json"], fit)
        print(f"fit k{k}: polish eigmin {pinfo['eigmin_in']:.2e} -> {pinfo['eigmin_out']:.2e}; "
              f"prediction change max {fit['polish_change']['max_abs']:.2f} "
              f"({100 * fit['polish_change']['max_rel']:.3f}% of mean revenue)", flush=True)
    if "R_joint" not in fit:
        zW = np.load(PM["W"])
        Wd = np.stack([zW[o] for o in S.outputs], axis=1)   # stored demand draws, N x 4
        N = Wd.shape[0]
        kk = min(int(np.ceil((N + 1) * (1 - meta.get("eps", 0.1)))), N)
        assert abs(np.sort(Wd.max(axis=1))[kk - 1] - meta["R"]) < 1e-9, "stored draws do not reproduce R"
        # seed check: draw 0 of d0 recomputed with probe_multi's own _w_draw
        sens0 = Sensitivity(models[S.outputs[0]], th0[S.outputs[0]], ys[S.outputs[0]])
        o0 = S.outputs[0]
        sn0 = np.concatenate([np.linalg.norm(Sig[:, [0]] * sens0.dh_dy(Xs[i:i + 2000], None), axis=0)
                              for i in range(0, len(Xs), 2000)])
        w00 = _w_draw(models[o0], ys[o0], th0[o0], Xs, models[o0].predict(Xs, th0[o0]), sn0, Sig[:, 0],
                      S.sense[o0], S.box, (args.seed, k, 11, 0, 0))
        sens = Sensitivity(mr, th0_r, ys[OBJ])
        snorm = np.concatenate([np.linalg.norm(sig_r[:, None] * sens.dh_dy(Xs[i:i + 2000], None), axis=0)
                                for i in range(0, len(Xs), 2000)])
        h0 = mr.predict(Xs, th0_r)
        t1 = time.time()
        argl = [(mr, X, Ylab, Sig, th0_r, Xs, h0, snorm, [(args.seed, k, 11, i, j) for j in range(len(S.outputs))],
                 S.box) for i in range(N)]
        Wr = np.array(list(_pool(WORKERS).map(_w_obj_draw, *zip(*argl))) if WORKERS > 1
                      else [_w_obj_draw(*a) for a in argl])
        Wj = np.maximum(Wd.max(axis=1), Wr)
        fit.update(R_con=float(meta["R"]), R_obj=float(np.sort(Wr)[kk - 1]), R_joint=float(np.sort(Wj)[kk - 1]),
                   eps=meta.get("eps", 0.1), n_draws=N, radius_s=time.time() - t1,
                   joint_binding_obj=int((Wr > Wd.max(axis=1)).sum()),
                   corr_Wr_Wdmax=float(np.corrcoef(Wr, Wd.max(axis=1))[0, 1]),
                   seed_check_d0_draw0={"recomputed": w00, "stored": float(zW[o0][0])})
        np.savez(PR["fits"], theta0_r=th0_r, thetac_r=thc_r, sigma_r=sig_r, W_r=Wr)
        _save(PR["fit_json"], fit)
    print(f"fit k{k}: R_con {fit['R_con']:.2f}, R_obj {fit['R_obj']:.2f}, R_joint {fit['R_joint']:.2f} "
          f"(revenue's W is the max in {fit['joint_binding_obj']} of {fit['n_draws']} draws); seed check d0 draw 0: "
          f"{fit['seed_check_d0_draw0']['recomputed']:.4f} vs stored {fit['seed_check_d0_draw0']['stored']:.4f}",
          flush=True)


# --------------------------------------------------------------------------
# Per redraw: the methods
# --------------------------------------------------------------------------
def stage_run(args):
    import torch
    torch.set_num_threads(args.threads)
    S = Multi(INST)
    k = args.redraw
    PR, PM = _paths_r(k), _paths(INST, k)
    meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
    fit = _read_json(PR["fit_json"])
    if "R_joint" not in fit:
        raise SystemExit(f"run --stage fit --redraw {k} first")
    z = np.load(PR["fits"])
    th0_r, thc_r, sig_r = z["theta0_r"], z["thetac_r"], z["sigma_r"]
    mr, th_cold = obj_fit
    multi = _read_json(PM["run"])
    rec = _read_json(PR["run"]) if os.path.exists(PR["run"]) else {"inst": INST, "redraw": k, "rows": []}
    rec.update(R_con=fit["R_con"], R_obj=fit["R_obj"], R_joint=fit["R_joint"], tau_r=fit["tau_r"])
    sig = {o: S.sigma(o, clean) for o in S.outputs}
    tau = {o: 0.05 * S.sd[o] for o in S.outputs}
    tau_r, sd_r = fit["tau_r"], fit["sigma_r_median"]
    n = len(X)
    ys_r = ys[OBJ]

    def save():
        _save(PR["run"], rec)

    def judge(xx, promise):
        out = {"x": xx.tolist(), "true_rev": S.true_obj(xx), "per": {}}
        T = S.inst.truth(xx)
        for o in S.outputs:
            c = float(models[o].predict(xx[None], thc[o])[0])
            t = float(T[o][0])
            out["per"][o] = {"h": float(models[o].predict(xx[None], th0[o])[0]), "clean": c, "truth": t,
                             "truth_ok": bool(S.sense[o] * (t - S.limit[o]) >= 0),
                             "clean_ok": bool(S.sense[o] * (c - S.limit[o]) >= -1e-9)}
        out["truth_ok"] = all(v["truth_ok"] for v in out["per"].values())
        out["clean_ok"] = all(v["clean_ok"] for v in out["per"].values())
        out.update(clean_rev=float(mr.predict(xx[None], thc_r)[0]), pred_rev=float(mr.predict(xx[None], th0_r)[0]),
                   pred_rev_cold=float(mr.predict(xx[None], th_cold)[0]), promise=float(promise))
        out.update(gap_truth=out["promise"] - out["true_rev"], gap_clean=out["promise"] - out["clean_rev"],
                   kept_truth=bool(out["true_rev"] >= out["promise"]),
                   kept_clean=bool(out["clean_rev"] >= out["promise"] - 1e-9))
        return out
    done = {(r_["kind"], r_["param"]) for r_ in rec["rows"]}

    def add(kind, param, res, promise=None, **extra):
        row = {"kind": kind, "param": param, "status": res["status"], "time_s": res["time_s"],
               "prescribed": res["x"] is not None, "obj": res.get("obj"), "mip_gap": res.get("mip_gap")}
        if res["x"] is not None:
            row.update(judge(np.asarray(res["x"]), res.get("obj") if promise is None else promise))
        row.update(extra)
        rec["rows"].append(row)
        done.add((kind, param))
        save()

    # the stored rows, re-judged (promise = the predicted revenue they maximized)
    srows = {(r_["kind"], r_["param"]): r_ for r_ in multi["rows"]}
    for (kd, pm), name in ((("nominal", 0.0), "nominal"), (CON_ROW, "focp_con")):
        if (name, 1.0 if name == "focp_con" else 0.0) in done:
            continue
        r0 = srows.get((kd, pm))
        if r0 is None:
            raise SystemExit(f"k{k}: probe_multi row {kd} {pm} missing")
        res = {"status": r0["status"], "time_s": r0["time_s"], "x": r0.get("x"), "obj": r0.get("obj"),
               "mip_gap": r0.get("mip_gap")}
        add(name, pm, res, from_multi=[kd, pm], true_obj_multi=r0.get("true_obj"),
            **{f: r0.get(f) for f in ("converged", "loop_converged", "from_round", "iters", "budget", "inter")})

    def master(cuts=None, cuts_r=(), protect_con=True, start=None, limit=60.0):
        m, x, u = S.master((mr, th0_r), limit=limit)
        m.update()
        r0 = m.getObjective()                 # the revenue network's output, r(x; theta0_r)
        t = m.addVar(lb=-GRB.INFINITY)
        m.addConstr(t <= r0)
        for th in cuts_r:
            m.addConstr(t <= mr.gurobi_out(m, u, th) - tau_r)
        m.setObjective(t, GRB.MAXIMIZE)
        for o in S.outputs:
            S.con(m, o, models[o].gurobi_out(m, u, th0[o]), 0.0)
            for th in ((cuts or {}).get(o, []) if protect_con else []):
                S.con(m, o, models[o].gurobi_out(m, u, th), tau[o])
        if start is not None:
            for v, val in zip(x, start):
                v.Start = float(val)
        return S.solve(m, x)

    if ("nominal_p", 0.0) not in done:
        add("nominal_p", 0.0, master(limit=args.mip_limit))

    def robust_val(xx, cuts_r):
        return min([float(mr.predict(xx[None], th0_r)[0])]
                   + [float(mr.predict(xx[None], th)[0]) - tau_r for th in cuts_r])

    def best_start(cands, cuts_on, cuts_r):
        best, bv = None, -np.inf
        for xx in cands:
            ok = all(S.sense[o] * (float(models[o].predict(xx[None], th0[o])[0]) - S.limit[o]) >= 0
                     for o in S.outputs)
            ok = ok and all(S.sense[o] * (float(models[o].predict(xx[None], th)[0]) - S.limit[o]) >= tau[o]
                            for o in S.outputs for th in cuts_on[o])
            if ok and robust_val(xx, cuts_r) > bv:
                best, bv = xx, robust_val(xx, cuts_r)
        return best

    def focp(sc, kind, protect_con, budget, inter):
        """probe_multi.focp under --budget --inter-limit --mip-start, with the revenue
        network as one more protected output in epigraph form."""
        Rbase = fit["R_joint"] if protect_con else fit["R_obj"]
        R = Rbase * sc
        tag = f"{kind}_s{sc:g}"
        ck = PR["cuts"].format(tag=tag)
        loop = rec.setdefault("loops", {}).setdefault(tag, [])
        cons = list(S.outputs) if protect_con else []
        cuts, zs = {o: [] for o in S.outputs}, {o: [] for o in S.outputs}
        cuts_r, zs_r = [], []
        if os.path.exists(ck) and loop:
            zc = np.load(ck)
            for o in cons:
                cuts[o], zs[o] = list(zc[f"cuts_{o}"]), list(zc[f"zs_{o}"])
            cuts_r, zs_r = list(zc["cuts_r"]), list(zc["zs_r"])
        rng = np.random.default_rng([args.seed, k, 17, len(loop), int(round(100 * sc)), int(protect_con)])
        statuses = [i["status"] for i in loop]
        t_loop, conv, res = time.time(), False, None
        n_masters, n_started = 0, 0
        cands = [np.array(r_["x"]) for r_ in multi["rows"] if r_["kind"] == "margin" and r_["prescribed"]]
        used0 = loop[-1].get("wall", 0.0) if loop else 0.0
        final = False

        def used():
            return used0 + time.time() - t_loop
        while used() < budget:
            cuts_on = {o: cuts[o] for o in S.outputs}
            st = best_start(cands, cuts_on, cuts_r)
            n_started += st is not None
            lim = max(1.0, budget - used()) if final else min(inter, budget - used())
            res = master(cuts=cuts_on, cuts_r=cuts_r, protect_con=protect_con, start=st, limit=lim)
            n_masters += 1
            statuses.append(res["status"])
            if res["x"] is None:
                if not final and res["status"] == 9 and used() < budget - 1:
                    final = True
                    continue
                break
            x, tstar = res["x"], res["obj"]
            cands.append(x)
            it = {"obj": tstar, "master_s": res["time_s"], "status": res["status"], "worst": {}, "sep_s": {},
                  "n_cuts": {o: len(cuts[o]) for o in cons}, "n_cuts_r": len(cuts_r), "n_masters": n_masters,
                  "final": final}
            added = 0
            for o in cons:
                sgn = -S.sense[o]
                starts = [("zero", np.zeros(n))]
                if cuts[o]:
                    hs = [sgn * float(models[o].predict(x[None], th)[0]) for th in cuts[o]]
                    starts.append(("warm", zs[o][int(np.argmax(hs))]))
                for j in range(4):
                    g = rng.standard_normal(n)
                    starts.append((f"random{j}", R * g / np.linalg.norm(g)))
                t1 = time.time()
                best = ascend(models[o], x, ys[o], sig[o], R, th0[o], starts, None, sign=sgn, max_steps=20, box=S.box)
                worst = float(models[o].predict(x[None], best["theta"])[0])
                it["worst"][o], it["sep_s"][o] = worst, time.time() - t1
                if S.sense[o] * (worst - S.limit[o]) < 0:
                    cuts[o].append(best["theta"])
                    zs[o].append(best["z"])
                    added += 1
            # the objective: the adversary lowers revenue at x; a cut when it drops below t*
            starts = [("zero", np.zeros(n))]
            if cuts_r:
                hs = [-float(mr.predict(x[None], th)[0]) for th in cuts_r]
                starts.append(("warm", zs_r[int(np.argmax(hs))]))
            for j in range(4):
                g = rng.standard_normal(n)
                starts.append((f"random{j}", R * g / np.linalg.norm(g)))
            t1 = time.time()
            best = ascend(mr, x, ys_r, sig_r, R, th0_r, starts, None, sign=-1.0, max_steps=20, box=S.box)
            worst = float(mr.predict(x[None], best["theta"])[0])
            it["worst"][OBJ], it["sep_s"][OBJ] = worst, time.time() - t1
            if worst < tstar:
                cuts_r.append(best["theta"])
                zs_r.append(best["z"])
                added += 1
            it["wall"] = used()
            loop.append(it)
            print(f"robobj k{k} {tag} iter {len(loop)}: t* {tstar:.1f} cuts +{added} "
                  + " ".join(f"{o} {S.sense[o] * (it['worst'][o] - S.limit[o]) / S.sd[o]:+.2f}sd" for o in cons)
                  + f" rev {(it['worst'][OBJ] - tstar) / sd_r:+.2f}sd_r"
                  + f" (master {res['time_s']:.1f}s, sep {sum(it['sep_s'].values()):.0f}s)", flush=True)
            if added == 0:
                loop[-1]["cert_x"] = x.tolist()
                save()
                if res["status"] != 2 and not final and used() < budget - 1:
                    final = True
                    continue
                conv = True
                break
            final = False
            np.savez(ck, cuts_r=np.array(cuts_r).reshape(len(cuts_r), mr.p),
                     zs_r=np.array(zs_r).reshape(len(zs_r), n),
                     **{f"cuts_{o}": np.array(cuts[o]).reshape(len(cuts[o]), models[o].p) for o in cons},
                     **{f"zs_{o}": np.array(zs[o]).reshape(len(zs[o]), n) for o in cons})
            save()
        common = dict(R=R, R_base=Rbase, protect_con=protect_con, budget=budget, inter=inter,
                      grb_threads=int(os.environ.get("GRB_THREADS", "1")), master_statuses=statuses,
                      n_masters=n_masters, n_started=n_started, n_cuts={o: len(cuts[o]) for o in cons},
                      n_cuts_r=len(cuts_r))
        if res is not None and res["x"] is not None:
            x, att = res["x"], {}
            for o in cons:
                sgn = -S.sense[o]
                st_ = [("zero", np.zeros(n))] + [(f"random{j}", R * g / np.linalg.norm(g))
                                                 for j, g in enumerate(rng.standard_normal((args.attack_starts, n)))]
                a = ascend(models[o], x, ys[o], sig[o], R, th0[o], st_, None, sign=sgn,
                           max_steps=args.attack_steps, halvings=8, box=S.box)
                aw = float(models[o].predict(x[None], a["theta"])[0])
                att[o] = {"worst": aw, "gap_sd": S.sense[o] * (aw - S.limit[o]) / S.sd[o]}
            st_ = [("zero", np.zeros(n))] + [(f"random{j}", R * g / np.linalg.norm(g))
                                             for j, g in enumerate(rng.standard_normal((args.attack_starts, n)))]
            a = ascend(mr, x, ys_r, sig_r, R, th0_r, st_, None, sign=-1.0, max_steps=args.attack_steps,
                       halvings=8, box=S.box)
            aw = float(mr.predict(x[None], a["theta"])[0])
            att[OBJ] = {"worst": aw, "gap_sd_r": (aw - res["obj"]) / sd_r}
            add(kind, sc, dict(res, time_s=used()), iters=len(loop), converged=conv, attack=att, **common)
        else:
            add(kind, sc, {"status": res["status"] if res else -1, "time_s": used(), "x": None},
                iters=len(loop), converged=False, abstained=bool(res is not None and res["status"] in (3, 4)),
                **common)
        cert = [i for i in loop if "cert_x" in i]
        if cert:
            b = max(cert, key=lambda i: i["obj"])
            add(kind + "c", sc, {"status": b["status"], "time_s": used(), "x": np.array(b["cert_x"]), "obj": b["obj"]},
                converged=True, from_round=loop.index(b) + 1, loop_converged=conv, iters=len(loop), **common)
        else:
            add(kind + "c", sc, {"status": -1, "time_s": used(), "x": None}, converged=False,
                loop_converged=conv, iters=len(loop), **common)

    plan = [("rboth", 1.0, True), ("robj", 1.0, False)] + [("rboth", s, True) for s in SCALES if s != 1.0]
    for kind, sc, pc in plan:
        if sc in args.scales and (kind + "c", sc) not in done:
            if (kind, sc) in done:            # a row without its fallback row: preempted in between; redo both
                rec["rows"] = [r_ for r_ in rec["rows"] if (r_["kind"], r_["param"]) != (kind, sc)]
                done.discard((kind, sc))
            focp(sc, kind, pc, args.budget, args.inter_limit)
    rec["done"] = True
    save()
    rows = {(r_["kind"], r_["param"]): r_ for r_ in rec["rows"]}
    for key in [("nominal", 0.0), ("nominal_p", 0.0), ("focp_con", 1.0)] + [(kd + "c", s) for kd, s, _ in plan]:
        r_ = rows.get(key)
        if r_ and r_["prescribed"]:
            print(f"k{k} {key[0]} {key[1]:g}: true {r_['true_rev']:.1f} clean {r_['clean_rev']:.1f} promise "
                  f"{r_['promise']:.1f} (kept truth {r_['kept_truth']}, clean {r_['kept_clean']}); demand truth "
                  f"{r_['truth_ok']} clean {r_['clean_ok']}; status {r_['status']} {r_['time_s']:.0f}s", flush=True)
        elif r_:
            print(f"k{k} {key[0]} {key[1]:g}: no decision (status {r_['status']})", flush=True)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def stage_summary(args):
    recs = [_read_json(p) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"robobj_{INST}_k[0-9][0-9][0-9].json")))]
    fits = [_read_json(p) for p in sorted(glob.glob(os.path.join(OUT_DIR, f"robobj_{INST}_k[0-9][0-9][0-9]_fit.json")))]
    fits = [f for f in fits if "R_joint" in f]
    out = {"n_redraws": len(recs), "radius": {}}
    if fits:
        for key in ("R_con", "R_obj", "R_joint"):
            v = np.array([f[key] for f in fits])
            out["radius"][key] = {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
        out["radius"]["joint_over_con_median"] = float(np.median([f["R_joint"] / f["R_con"] for f in fits]))
        out["polish_max_rel_change_max"] = float(max(f["polish_change"]["max_rel"] for f in fits))
        print(f"{len(fits)} fits: " + "; ".join(f"{k_} median {v['median']:.2f} ({v['min']:.2f} to {v['max']:.2f})"
                                                for k_, v in out["radius"].items() if isinstance(v, dict))
              + f"; R_joint / R_con median {out['radius']['joint_over_con_median']:.3f}")
    by = {}
    for x in recs:
        rows = {(r_["kind"], r_["param"]): r_ for r_ in x["rows"]}
        nom = rows.get(("nominal", 0.0))
        for key, r_ in rows.items():
            e = {"k": x["redraw"], "presc": r_["prescribed"], "opt": r_["status"] in (2, 3, 4),
                 "time": r_["time_s"], "fallback": bool(r_.get("loop_converged") is False and r_["prescribed"])}
            if r_["prescribed"]:
                e.update(truth=r_["truth_ok"], clean=r_["clean_ok"], gap_t=r_["gap_truth"], gap_c=r_["gap_clean"],
                         kept_t=r_["kept_truth"], kept_c=r_["kept_clean"], rev=r_["true_rev"],
                         loss=(100 * (nom["true_rev"] - r_["true_rev"]) / abs(nom["true_rev"])
                               if nom and nom["prescribed"] else None))
            by.setdefault(key, []).append(e)
    out["methods"] = {}
    hdr = ("method s | runs | presc | true rev lost % (se) | promise - truth | promise - clean | kept truth / clean"
           " | demand truth / clean | optimal | fallback | time med / max")
    print(hdr)
    for key in sorted(by, key=lambda kk_: (kk_[0], -kk_[1])):
        g = by[key]
        p = [e for e in g if e["presc"]]
        if not p:
            print(f"{key[0]} {key[1]:g} | {len(g)} | 0")
            continue

        def mean(f):
            v = np.array([e[f] for e in p if e.get(f) is not None], dtype=float)
            return (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0) if len(v) else (None, None)
        r = {"runs": len(g), "prescribed": len(p) / len(g), "loss_pct": mean("loss"), "gap_truth": mean("gap_t"),
             "gap_clean": mean("gap_c"), "kept_truth": mean("kept_t")[0], "kept_clean": mean("kept_c")[0],
             "demand_truth": mean("truth")[0], "demand_clean": mean("clean")[0],
             "optimal": float(np.mean([e["opt"] for e in g])), "fallback": int(sum(e["fallback"] for e in g)),
             "time_median": float(np.median([e["time"] for e in g])), "time_max": float(max(e["time"] for e in g))}
        out["methods"][f"{key[0]} {key[1]:g}"] = r
        print(f"{key[0]} {key[1]:g} | {r['runs']} | {r['prescribed']:.2f} | {r['loss_pct'][0]:+.2f} ({r['loss_pct'][1]:.2f})"
              f" | {r['gap_truth'][0]:+.1f} ({r['gap_truth'][1]:.1f}) | {r['gap_clean'][0]:+.1f} ({r['gap_clean'][1]:.1f})"
              f" | {r['kept_truth']:.2f} / {r['kept_clean']:.2f} | {r['demand_truth']:.2f} / {r['demand_clean']:.2f}"
              f" | {r['optimal']:.2f} | {r['fallback']} | {r['time_median']:.0f} / {r['time_max']:.0f}")
    _save(os.path.join(OUT_DIR, f"robobj_{INST}_summary.json"), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "run", "summary"], required=True)
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="probe_multi's --seed (its draws are reused)")
    ap.add_argument("--n-sample", type=int, default=5000, help="probe_multi's domain sample size")
    ap.add_argument("--scales", type=float, nargs="*", default=SCALES)
    ap.add_argument("--budget", type=float, default=3600.0)
    ap.add_argument("--inter-limit", type=float, default=60.0)
    ap.add_argument("--mip-limit", type=float, default=3600.0, help="nominal_p's Gurobi limit")
    ap.add_argument("--attack-starts", type=int, default=5)
    ap.add_argument("--attack-steps", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    {"fit": stage_fit, "run": stage_run, "summary": stage_summary}[args.stage](args)
