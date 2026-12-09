"""The check at the final decision (outline Section 3, "[to build]"; JS 2026-12-02,
item C): retrain on FRESH noise draws and estimate the violation rate at a decision
x directly, to report beside FO-CP's first-order guarantee. A probe for Paper A: it
imports no runner, reads the stored fits and decisions, and writes only
results/paper_a/prelim/posterior_<inst>_r<k>.json.

Per redraw k: N draws e'_i ~ N(0, I) (seeds [seed, k, 31, i], disjoint from the
radius draws' 11), labels ybar + sigma e'_i (kept in their bounds), retrained from the
stored theta0 by the same training map T. The retrains do not depend on x, so one set
scores every stored decision of the redraw (nominal, margins, FO-CP at each radius,
conformal, C-MICL, the wrapper). For a decision x and output o, d_io = h_o(x;
T(ybar + sigma e'_i)) - h_o(x; theta0). The bootstrap principle (T(y*) is to T(ybar) as
T(ybar) is to T(ybar + sigma e')) gives the clean-label value h_o(x; T(y*)) ~ h0 - d_io:

    v(x) = (1/N) sum_i 1{ some o: sense_o (h0_o(x) - d_io - b_o) < 0 }     (reflected)

also v_retrain(x) with h0 + d_io (the share of fresh retrains that violate; equal to
first order since d is symmetric), and a one-sided 95% Clopper-Pearson upper bound on v.
Stored beside each decision: its clean-label and truth outcome, so the summary can
calibrate the check (mean v by method and setting against the observed violation
rate over redraws). The check conditions on x; it does not correct for x having been
chosen with the same data, which is what the summary's calibration measures.

    python experiments/probe_posterior.py --inst reactor --arm ode --redraw 0
    python experiments/probe_posterior.py --inst wfp --redraw 0
    python experiments/probe_posterior.py --inst grid --redraw 0      # also pricing, pricing2
    python experiments/probe_posterior.py --inst reactor --arm ode --stage summary
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT_DIR = os.path.join("results", "paper_a", "prelim")


def _cp_upper(v, n, conf=0.95):
    from scipy.stats import beta
    x = int(round(v * n))
    return 1.0 if x >= n else float(beta.ppf(conf, x + 1, n - x))


# --------------------------------------------------------------------------
# Loaders: per instance, (outputs, {o: (model, theta0, ybar, sigma_rows, box,
# sense, limit)}, decisions = [{name, kind, param, x, clean_ok, truth_ok, cost}])
# --------------------------------------------------------------------------
def load_reactor(arm, k, seed=0):
    from probe_focp import MLPModel, arm_truth, chosen_alpha, fits_for
    from probe_rc_ridge import setup
    from src.data.dma_mr import PRODUCT_FLOOR
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    ystar, _ = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([seed, k]).standard_normal(len(ystar))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
    theta0, _, _ = fits_for(model, arm, k, ybar, ystar)       # stored; never refit
    outs = {"F": (model, theta0, ybar, np.full(len(ybar), sigma), None, 1.0, PRODUCT_FLOOR)}
    dec = []
    for p in sorted(glob.glob(os.path.join(OUT_DIR, f"f2_{arm}_r{k}_a{alpha:g}_s*.json"))):
        mt = re.search(r"_s([0-9.]+)((?:_gap|_bias|_hull)*)\.json$", p)
        if not mt:
            continue
        g = json.load(open(p))
        if g["nominal"].get("x") is not None and not any(d["kind"] == "nominal" for d in dec):
            dec.append(_dec_reactor("nominal", 0.0, g["nominal"], g))
        if "nominal_fix" in g and g["nominal_fix"].get("x") is not None:
            dec.append(_dec_reactor("nominal" + mt.group(2), 0.0, g["nominal_fix"], g))
        f = g["variants"].get("multi", {}).get("final")
        if f is not None:
            dec.append(_dec_reactor("focp" + mt.group(2), float(mt.group(1)), f, g))
    return outs, dec


PROTO_RE = r"_a1(?:_s([0-9.]+))?(_e0\.05)?(_sh)?((?:_gap|_bias|_hull)*)_sb60\.json$"


def load_reactor_proto(arm, k, seed=0):
    """--protocol (2026-12-07): FO-CP's decisions under the single protocol (files
    f2_<arm>_r<k>_a1[_s<s>][_e0.05][_sh][_gap|_bias|_hull]_sb60.json, the certified
    decision v["cert"]); the nominal and the bias / hull nominal fixes from the same files."""
    outs, _ = _reactor_model(arm, k, seed)
    dec = []
    for p in sorted(glob.glob(os.path.join(OUT_DIR, f"f2_{arm}_r{k}_a1*_sb60.json"))):
        mt = re.search(PROTO_RE, p)
        if not mt:
            continue
        g = json.load(open(p))
        v = g["variants"].get("multi", {})
        if not v.get("done"):
            continue
        fx = mt.group(4)
        if g["nominal"].get("x") is not None and not any(d["kind"] == "nominal" for d in dec):
            dec.append(_dec_reactor("nominal", 0.0, g["nominal"], g))
        if fx and "nominal_fix" in g and g["nominal_fix"].get("x") is not None \
                and not any(d["kind"] == "nominal" + fx for d in dec):
            dec.append(_dec_reactor("nominal" + fx, 0.0, g["nominal_fix"], g))
        if v.get("cert") is not None:
            kind = "focp" + ("_e05" if mt.group(2) else "") + ("_sh" if mt.group(3) else "") + fx
            dec.append(_dec_reactor(kind, float(mt.group(1) or 1.0), v["cert"], g))
    return outs, dec


def _reactor_model(arm, k, seed=0):
    from probe_focp import MLPModel, arm_truth, chosen_alpha, fits_for
    from probe_rc_ridge import setup
    from src.data.dma_mr import PRODUCT_FLOOR
    inst, md, sigma = setup()
    alpha = chosen_alpha()
    ystar, _ = arm_truth(arm, inst, md)
    ybar = ystar + sigma * np.random.default_rng([seed, k]).standard_normal(len(ystar))
    model = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
    theta0, _, _ = fits_for(model, arm, k, ybar, ystar)       # stored; never refit
    return {"F": (model, theta0, ybar, np.full(len(ybar), sigma), None, 1.0, PRODUCT_FLOOR)}, None


def _dec_reactor(kind, param, f, g):
    return {"kind": kind, "param": param, "x": f["x"], "clean_ok": bool(f["clean"] >= 50.0 - 1e-6),
            "truth_ok": bool(f["truth"] >= 50.0),
            "cost": 100 * (f["obj"] - g["nominal"]["obj"]) / g["obj_range"]}


def load_wfp(k, seed=0):
    from probe_focp import MLPModel, arch_tag, chosen_net
    from probe_wfp import SIGMA, T_PAL, WFP, labels
    w = WFP()
    hidden, alpha, _ = chosen_net("wfp_net")
    sfx = f"_{arch_tag(hidden)}"
    X = w.X_all[w.rest]
    ybar, ystar = labels(w, w.rest, seed, k)
    model = MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
    z = np.load(os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz"))
    outs = {"pal": (model, z["theta0"], ybar, np.full(len(ybar), SIGMA), None, 1.0, T_PAL)}
    dec = []
    base = f"wfp_focp_r{k}{sfx}_a{alpha:g}"
    for p in sorted(glob.glob(os.path.join(OUT_DIR, base + "*.json"))):
        v = os.path.basename(p)[len(base):-5]
        mt = re.fullmatch(r"(_gap)?(?:_s([0-9.]+))?", v)
        if not mt:                       # _sh (estimated sigma) and other variants: not scored
            continue
        rec = json.load(open(p))["runs"][str(k)]
        nom = next((r for r in rec["rows"] if r["kind"] == "nominal"), None)
        if nom is None:
            continue
        for r in rec["rows"]:
            if "x" not in r or r.get("clean") is None:
                continue
            kind, prm = r["kind"], r["param"]
            if kind == "nominal" and any(d["kind"] == "nominal" for d in dec):
                continue
            if kind == "focp":
                kind, prm = "focp" + (mt.group(1) or ""), float(mt.group(2) or 1.0)
            elif v:                       # radius-grid files repeat only the nominal
                continue
            dec.append({"kind": kind, "param": prm, "x": r["x"], "clean_ok": bool(r["clean"] >= T_PAL - 1e-9),
                        "truth_ok": bool(r["truth"] >= T_PAL), "cost": 100 * (r["obj"] - nom["obj"]) / nom["obj"]})
    return outs, dec


def load_wfp_proto(k, seed=0):
    """--protocol: the base run's non-FO-CP decisions (nominal, margins, C-MICL,
    conformal), and FO-CP's certified decisions under the single protocol
    (wfp_focp_r<k>_..._<variant>_sb60.json, row focpsb60c)."""
    from probe_focp import arch_tag, chosen_net
    from probe_wfp import T_PAL
    outs, dec = load_wfp(k, seed)
    dec = [d for d in dec if not d["kind"].startswith("focp")]
    hidden, alpha, _ = chosen_net("wfp_net")
    base = f"wfp_focp_r{k}_{arch_tag(hidden)}_a{alpha:g}"
    nom = json.load(open(os.path.join(OUT_DIR, base + ".json")))["runs"][str(k)]
    nom = next(r for r in nom["rows"] if r["kind"] == "nominal")
    for vs, kind, prm in (("", "focp", 1.0), ("_s0.5", "focp", 0.5), ("_s0.75", "focp", 0.75),
                          ("_e0.05", "focp_e05", 1.0), ("_sh", "focp_sh", 1.0), ("_gap_s1", "focp_gap", 1.0)):
        p = os.path.join(OUT_DIR, f"{base}{vs}_sb60.json")
        if not os.path.exists(p):
            continue
        r = next((r for r in json.load(open(p))["runs"][str(k)]["rows"] if r["kind"] == "focpsb60c"), None)
        if r is None or r.get("x") is None or r.get("clean") is None:
            continue
        dec.append({"kind": kind, "param": prm, "x": r["x"], "clean_ok": bool(r["clean"] >= T_PAL - 1e-9),
                    "truth_ok": bool(r["truth"] >= T_PAL), "cost": 100 * (r["obj"] - nom["obj"]) / nom["obj"]})
    return outs, dec


PROTO_MULTI = {"focpsb60c": "focp", "focpsb60_e0.05c": "focp_e05", "focpsb60_shc": "focp_sh",
               "focp_gapsb60c": "focp_gap"}


def load_multi(name, k, seed=0, protocol=False):
    from probe_multi import Multi, _load, _paths
    S = Multi(name)
    meta, ch, X, ys, clean, models, th0, thc, obj_fit = _load(S, k)
    outs = {o: (models[o], th0[o], ys[o], S.sigma(o, clean), S.box, S.sense[o], S.limit[o]) for o in S.outputs}
    rec = json.load(open(_paths(name, k)["run"]))
    nom = next(r for r in rec["rows"] if r["kind"] == "nominal")
    dec = [{"kind": r["kind"], "param": r["param"], "x": r["x"], "clean_ok": bool(r["clean_ok"]),
            "truth_ok": bool(r["truth_ok"]),
            "cost": 100 * (nom["true_obj"] - r["true_obj"]) / abs(nom["true_obj"])}
           for r in rec["rows"] if r.get("prescribed") and r.get("x") is not None]
    if protocol:      # FO-CP: only the single protocol's certified rows, renamed
        out = []
        for d in dec:
            if d["kind"] in PROTO_MULTI:
                out.append(dict(d, kind=PROTO_MULTI[d["kind"]]))
            elif not d["kind"].startswith("focp"):
                out.append(d)
        dec = out
    return outs, dec


def stored_W(inst, arm, k):
    """The redraw's radius-(c) draws W_i (joint over the outputs) on the stored theta0,
    or None: reactor radius_c_<arm>_r<k>_a1_gap.json (recomputed on the stored theta0),
    WFP the base run's radius, the multi-constraint instances multi_<inst>_k<k>_W.npz."""
    if inst == "reactor":
        for f in (f"radius_c_{arm}_r{k}_a1_gap.json", f"radius_c_{arm}_r{k}_a1.json"):
            p = os.path.join(OUT_DIR, f)
            if os.path.exists(p):
                return np.array(json.load(open(p))["W"]), f
        return None, None
    if inst == "wfp":
        from probe_focp import arch_tag, chosen_net
        hidden, alpha, _ = chosen_net("wfp_net")
        f = f"wfp_focp_r{k}_{arch_tag(hidden)}_a{alpha:g}.json"
        return np.array(json.load(open(os.path.join(OUT_DIR, f)))["runs"][str(k)]["radius"]["W"]), f
    from probe_multi import _paths
    p = _paths(inst, k)["W"]
    if not os.path.exists(p):
        return None, None
    z = np.load(p)
    return np.max([z[o] for o in z.files], axis=0), os.path.basename(p)


# --------------------------------------------------------------------------
def _retrain(model, y, sig, box, th0, seed):
    e = sig * np.random.default_rng(list(seed)).standard_normal(len(y))
    yy = y + e if box is None else np.clip(y + e, box[0], box[1])
    return model.train(yy, th0)[0]


def stage_check(args):
    import torch
    torch.set_num_threads(1)
    if args.inst == "reactor":
        outs, dec = (load_reactor_proto if args.protocol else load_reactor)(args.arm, args.redraw, args.seed)
        tag = f"posterior_reactor_{args.arm}_r{args.redraw}"
    elif args.inst == "wfp":
        outs, dec = (load_wfp_proto if args.protocol else load_wfp)(args.redraw, args.seed)
        tag = f"posterior_wfp_r{args.redraw}"
    else:
        outs, dec = load_multi(args.inst, args.redraw, args.seed, protocol=args.protocol)
        tag = f"posterior_{args.inst}_r{args.redraw}"
    if not dec:
        raise SystemExit(f"{tag}: no stored decisions")
    # the retrains live in the redraw's npz, shared by both versions (no new retrains);
    # --protocol writes its scores beside the old ones, <tag>_proto.json
    path = os.path.join(OUT_DIR, tag + ".npz")
    if args.protocol:
        tag += "_proto"
    Xd = np.array([d["x"] for d in dec], dtype=float)
    # retrains, resumable: D[o] is (N, n_decisions) of h_o(x; theta_i); stored with the
    # decisions they were evaluated at, so a later run with more decisions re-evaluates
    # the stored thetas rather than retraining
    store = dict(np.load(path)) if os.path.exists(path) else {}
    t0 = time.time()
    from probe_focp import WORKERS, _pool
    D, h0 = {}, {}
    for j, (o, (model, th0, y, sig, box, sense, lim)) in enumerate(outs.items()):
        TH = list(store.get(f"theta_{o}", np.zeros((0, model.p))))
        todo = list(range(len(TH), args.n_draws))
        argl = [(model, y, sig, box, th0, (args.seed, args.redraw, 31, i, j)) for i in todo]
        if argl:
            new = list(_pool(WORKERS).map(_retrain, *zip(*argl))) if WORKERS > 1 else [_retrain(*a) for a in argl]
            TH += new
            store[f"theta_{o}"] = np.array(TH)
            np.savez(path, **store)
        h0[o] = model.predict(Xd, th0)
        D[o] = np.array([model.predict(Xd, th) for th in TH]) - h0[o][None]
    N = args.n_draws
    viol_r = np.zeros((N, len(dec)), bool)
    viol_t = np.zeros((N, len(dec)), bool)
    per = {}
    for o, (model, th0, y, sig, box, sense, lim) in outs.items():
        vr = sense * (h0[o][None] - D[o] - lim) < 0
        vt = sense * (h0[o][None] + D[o] - lim) < 0
        viol_r |= vr
        viol_t |= vt
        per[o] = (vr.mean(0), sense * (h0[o] - lim), D[o].std(0))
    # Certified level (outline Section 3): rhat(x) = min_o sense (h0 - b) / ||sigma s_o(x)||,
    # level = P_W(W > rhat) over the stored radius draws. Violation implies W > rhat(x*)
    # (first order), however x* was chosen, so unlike v it is not fooled by selection.
    from probe_focp import Sensitivity
    W, wsrc = stored_W(args.inst, args.arm, args.redraw)
    rhat = np.full(len(dec), np.inf)
    for o, (model, th0, y, sig, box, sense, lim) in outs.items():
        sn = np.linalg.norm(sig[:, None] * Sensitivity(model, th0, y).dh_dy(Xd, None), axis=0)
        rhat = np.minimum(rhat, sense * (h0[o] - lim) / sn)
    rows = []
    for i, d in enumerate(dec):
        v = float(viol_r[:, i].mean())
        rows.append(dict({k_: d[k_] for k_ in ("kind", "param", "clean_ok", "truth_ok", "cost")},
                         v=v, v_ub=_cp_upper(v, N), v_retrain=float(viol_t[:, i].mean()),
                         rhat=float(rhat[i]), level=(float(np.mean(W > rhat[i])) if W is not None else None),
                         per={o: {"v": float(p[0][i]), "slack": float(p[1][i]), "sd_d": float(p[2][i])}
                              for o, p in per.items()}))
    out = {"inst": args.inst, "arm": args.arm if args.inst == "reactor" else None, "redraw": args.redraw,
           "n_draws": N, "seed_tag": 31, "W_source": wsrc, "rows": rows, "time_s": time.time() - t0,
           "job": os.environ.get("SLURM_JOB_ID", "local")}
    with open(os.path.join(OUT_DIR, tag + ".json"), "w") as fh:
        json.dump(out, fh, indent=1)
    fo = [r for r in rows if r["kind"].startswith("focp")]
    print(f"{tag}: {len(rows)} decisions, {N} retrains ({out['time_s'] / 60:.1f} min); "
          + "; ".join(f"{r['kind']} {r['param']:g}: v {r['v']:.3f} (ub {r['v_ub']:.3f}), clean_ok {r['clean_ok']}"
                      for r in fo[:6]), flush=True)


def stage_summary(args):
    import pandas as pd
    pat = (f"posterior_reactor_{args.arm}_r*.json" if args.inst == "reactor" else f"posterior_{args.inst}_r*.json")
    R = [json.load(open(p)) for p in glob.glob(os.path.join(OUT_DIR, pat))]
    df = pd.DataFrame([dict(r_, k=r["redraw"]) for r in R for r_ in r["rows"]])
    if df.empty:
        print("no posterior files")
        return
    df["kind"] = df.kind.str.replace("wrapper_P50", "wrapper50")
    print(f"{args.inst}{' ' + args.arm if args.inst == 'reactor' else ''}: {df.k.nunique()} redraws; "
          f"estimated violation rate v at x (mean over redraws) against the observed violation rate")
    if "level" not in df:
        df["level"] = np.nan
    df["level"] = df.level.astype(float)
    print("method param | runs | mean v | mean v_retrain | share v_ub <= 0.1 | mean certified level | "
          "observed clean viol. | observed truth viol.")
    for (m, p), g in df.groupby(["kind", "param"]):
        print(f"{m:16s} {p:6g} | {len(g):3d} | {g.v.mean():.3f} | {g.v_retrain.mean():.3f} | "
              f"{(g.v_ub <= 0.1).mean():.2f} | {g.level.mean():.3f} | {1 - g.clean_ok.mean():.3f} | {1 - g.truth_ok.mean():.3f}")
    # calibration over every decision: bins of v against the observed clean violation
    df["bin"] = pd.cut(df.v, [-0.01, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0])
    print("calibration (all decisions): v bin | n | mean v | observed clean viol. | observed truth viol.")
    for b, g in df.groupby("bin", observed=True):
        print(f"  {str(b):14s} | {len(g):4d} | {g.v.mean():.3f} | {1 - g.clean_ok.mean():.3f} | {1 - g.truth_ok.mean():.3f}")
    if df.level.notna().any():
        df["lbin"] = pd.cut(df.level, [-0.01, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0])
        print("calibration of the certified level: level bin | n | mean level | observed clean viol. | observed truth viol.")
        for b, g in df.groupby("lbin", observed=True):
            print(f"  {str(b):14s} | {len(g):4d} | {g.level.mean():.3f} | {1 - g.clean_ok.mean():.3f} | "
                  f"{1 - g.truth_ok.mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", choices=["reactor", "wfp", "grid", "pricing", "pricing2"], required=True)
    ap.add_argument("--stage", choices=["check", "summary"], default="check")
    ap.add_argument("--arm", choices=["net", "ode"], default="ode")
    ap.add_argument("--redraw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--protocol", action="store_true",
                    help="score FO-CP's decisions under the single protocol (*_sb60, focpsb60*c); writes <tag>_proto.json")
    args = ap.parse_args()
    if args.inst in ("grid", "pricing", "pricing2"):
        import probe_multi
        probe_multi.RULE = "argmin"
    {"check": stage_check, "summary": stage_summary}[args.stage](args)
