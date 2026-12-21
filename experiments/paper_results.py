"""Paper A: every table, figure and quoted number of the experiments section, from
the stored results (results/paper_a/prelim/). Read-only on the results; writes
paper/tables/*.tex, paper/figures/*.pdf and paper/numbers.json.

One tidy table of runs (instance, redraw, method, setting) is built from each
instance's files, then aggregated per setting. Conventions (paper Section 6):
  - feasibility: the decision meets every learned limit, judged by the truth
    (ODE, palatability function, AC power flow, MNL demand) and by the clean-label
    model T(y*); a mean over the runs that prescribe, with the share prescribed;
  - cost: the instance's own unit, against the same redraw's nominal decision
    (reactor: % of the cost vector's objective range; WFP: % of the nominal diet
    cost; grid: % of the nominal objective; pricing2: % of nominal true revenue);
  - the time-limit rule: a setting enters a table or a frontier only if at least
    95% of its runs are proved optimal or proved infeasible (FO-CP: the master that
    produced the reported decision); failing settings are drawn hollow;
  - equal feasibility: linear interpolation of cost along each method's own
    parameter, read with the oracle (a comparison device, not a tuning rule).

    python experiments/paper_results.py [--no-figures]
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

D = "results/paper_a/prelim"
OUT_T, OUT_F = "paper/tables", "paper/figures"
PASS = 0.95
SOLVED = (2, 3, 4)
INSTS = ["reactor_ode", "reactor_net", "wfp", "grid", "pricing2"]
LABEL = {"reactor_ode": "Reactor, ODE truth", "reactor_net": "Reactor, network truth", "wfp": "WFP diet",
         "grid": "Distribution grid", "pricing2": "Pricing"}
COST_UNIT = {"reactor_ode": "% of objective range", "reactor_net": "% of objective range",
             "wfp": "% of nominal cost", "grid": "% of nominal objective", "pricing2": "% of nominal revenue"}
# loosest -> strictest: True = ascending parameter
ASC = {"focp": True, "focp_one": True, "focp_sh": True, "focp_e05": True, "focp_gap": True, "focp_bias": True, "focp_hull": True, "focp_old": True, "focp_sh_old": True, "margin": True, "conformal1": False, "conformal2": False, "cmicl1": False,
       "cmicl2": False, "cmicl1s": False, "cmicl2s": False, "wrapper": False}
USE_BUDGET_RERUNS = True       # R4: replace the 10 runs where the old protocol could bind by their _b reruns
# Compute matching (2026-12-04, job 31602xxx): single solves that stopped at a lower
# limit or on fewer cores were rerun at 3,600 s on 6 cores; a rerun row records its
# mip_limit and threads (wrapper rows: grb_threads), which override the defaults below.
# FO-CP at eps = 0.05 (radius (c) at the 191st of the 200 stored draws): method focp_e05.
# One FO-CP protocol (JS, 2026-12-04): every prescribed FO-CP decision (eps = 0.1, known
# and estimated sigma; eps = 0.05) is the certified row of probe_multi's budgeted loop
# (--budget 3600 --inter-limit 60 --mip-start; files _sb60, rows focpsb60*c). The old
# rows (every scale s) stay as focp_old / focp_sh_old, for the comparison line only; the
# frontier and the equal-feasibility interpolation use protocol rows only (reactor and WFP
# _s<s>_sb60 files; grid and pricing focpsb60c at each s). conv = the loop converged within the hour; fallback =
# the budget ran out and the cheapest certified decision was reported.


def _lim_thr(x, limit, threads):
    return (int(x.get("mip_limit", limit)), int(x.get("threads", x.get("grb_threads", threads))))


def J(p):
    return json.load(open(p))


def rid(p):
    return int(re.search(r"_r(\d+)_", os.path.basename(p)).group(1))


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------
def load_reactor(arm):
    inst = f"reactor_{arm}"
    rows = []
    for p in sorted(glob.glob(f"{D}/f2base_{arm}_r*_a1.json")):
        r = J(p)
        k, rng_ = r["redraw"], r["obj_range"]
        nom = next(x for x in r["rows"] if x["kind"] == "nominal")["obj"]

        def add(method, param, x, status, time_s, **kw):
            ok = x is not None and x.get("obj") == x.get("obj") and x.get("obj") is not None
            if x is not None and "limit" in kw:
                kw["limit"], kw["threads"] = _lim_thr(x, kw["limit"], kw["threads"])
            rows.append(dict(inst=inst, k=k, method=method, p=float(param), presc=ok,
                             truth=bool(ok and x["truth"] >= 50.0), clean=bool(ok and x["clean"] >= 50.0 - 1e-6),
                             cost=100 * (x["obj"] - nom) / rng_ if ok else np.nan, status=status, time=time_s, **kw))
        for x in r["rows"]:
            if x["kind"] in ("nominal", "margin"):
                add(x["kind"], x["param"], x, x["status"], x["time_s"], limit=120, threads=1)
            elif x["kind"] in ("conformal", "cmicl"):
                add(x["kind"] + "2", x["param"], x, x["status"], x["time_s"], limit=120, threads=1)
        q = f"{D}/f2conf1_{arm}_r{k}_a1.json"
        if os.path.exists(q):
            for x in J(q)["rows"]:
                add(x["kind"], x["param"], x, x["status"], x["time_s"], limit=120, threads=1)
        q = f"{D}/f2wrap_{arm}_r{k}_a1_tl3600.json"
        if os.path.exists(q):
            for x in J(q)["rows"]:
                add("wrapper", x["param"], x, x["status"], x["time_s"], limit=3600, threads=1, P=20)
        q = f"{D}/f2wrap_{arm}_r{k}_a1_tl3600_P50.json"
        if os.path.exists(q):
            w = J(q)
            for x in w["rows"]:
                add("wrapper", -1.0, x, x["status"], x["time_s"], limit=3600, threads=w.get("grb_threads", 6), P=50)
        def focp_file(method, p_, q, qb, budgeted=False, **kw):
            rerun = USE_BUDGET_RERUNS and os.path.exists(qb) and J(qb)["variants"].get("multi", {}).get("done")
            if rerun:
                q = qb
            if not os.path.exists(q):
                return
            g = J(q)
            v = g["variants"].get("multi", {})
            if "final" not in v or (budgeted and not v.get("done")):
                return
            f = v["final"]
            loop = sum(i.get("master_s", 0) + i.get("sep_s", 0) for i in v["iters"])
            st = v["iters"][-1].get("master_status", -1)
            ok = f["obj"] == f["obj"]
            b = bool(rerun or budgeted)
            rows.append(dict(inst=inst, k=k, method=method, p=float(p_), presc=ok, truth=f["truth"] >= 50.0,
                             clean=f["clean"] >= 50.0 - 1e-6, cost=100 * (f["obj"] - g["nominal"]["obj"]) / g["obj_range"],
                             status=st, time=loop, conv=bool(v["converged"]), iters=len(v["iters"]),
                             limit=3600 if b else 120, threads=int(g.get("grb_threads") or (6 if b else 1)),
                             rerun=bool(rerun), R=g["R"], **kw))
        for s in ("0.5", "0.75", "1"):
            focp_file("focp_old", s, f"{D}/f2_{arm}_r{k}_a1_s{s}.json", f"{D}/f2_{arm}_r{k}_a1_s{s}_b.json")
        # estimated sigma, old protocol (120-s masters, 20 rounds, GPU derivatives, one Gurobi thread)
        g0 = f"{D}/f2_{arm}_r{k}_a1_sh_gpu.json"
        if os.path.exists(g0):
            focp_file("focp_sh_old", 1.0, g0, "", sigma_hat=J(g0).get("sigma_method"))

        def proto_file(method, q, p_=1.0, var="multi"):
            if not os.path.exists(q):
                return
            g = J(q)
            v = g["variants"].get(var, {})
            if not v.get("done"):
                return
            c = v.get("cert")
            ok = c is not None
            rows.append(dict(inst=inst, k=k, method=method, p=float(p_), presc=ok,
                             truth=bool(ok and c["truth"] >= 50.0), clean=bool(ok and c["clean"] >= 50.0 - 1e-6),
                             cost=100 * (c["obj"] - g["nominal"]["obj"]) / g["obj_range"] if ok else np.nan,
                             # no certified decision: the loop's last master (proved infeasible: FO-CP abstains)
                             status=c["master_status"] if ok else int(v["iters"][-1].get("master_status",
                                                                     v["iters"][-1].get("status", -1))),
                             time=v.get("time_s"),
                             conv=bool(v.get("converged")), fallback=bool(ok and not v.get("converged")),
                             iters=len(v["iters"]), limit=3600, threads=int(g.get("grb_threads") or 6), R=g["R"]))
        proto_file("focp", f"{D}/f2_{arm}_r{k}_a1_sb60.json")
        for s in (0.5, 0.75):
            proto_file("focp", f"{D}/f2_{arm}_r{k}_a1_s{s:g}_sb60.json", s)
        proto_file("focp_sh", f"{D}/f2_{arm}_r{k}_a1_sh_sb60.json")
        proto_file("focp_e05", f"{D}/f2_{arm}_r{k}_a1_e0.05_sb60.json")
        # gap-aware radius and the model-bias additions, under the protocol (jobs 32133135-36, 32133139-40)
        proto_file("focp_gap", f"{D}/f2_{arm}_r{k}_a1_s1_gap_sb60.json")
        for s in (0.5, 0.75, 1.0):
            proto_file("focp_bias", f"{D}/f2_{arm}_r{k}_a1_s{s:g}_bias_sb60.json", s)
        proto_file("focp_hull", f"{D}/f2_{arm}_r{k}_a1_s1_hull_sb60.json")
        # one-step separation ablation (review, 2026-12-16; jobs 33348036-37)
        proto_file("focp_one", f"{D}/f2_{arm}_r{k}_a1_sb60_one.json", var="one")
    return rows


def load_wfp():
    rows = []
    TAG = "10x5_a3"
    for p in sorted(glob.glob(f"{D}/wfp_focp_r*_{TAG}.json")):
        base = J(p)
        k, T = base["redraw"], base["T"]
        run = base["runs"][str(k)]
        rr = {(x["kind"], x["param"]): x for x in run["rows"]}
        if ("nominal", 0.0) not in rr:
            continue
        nom = rr[("nominal", 0.0)]["obj"]

        def add(method, param, x, **kw):
            ok = x.get("obj") == x.get("obj") and x.get("obj") is not None
            rows.append(dict(inst="wfp", k=k, method=method, p=float(param), presc=ok,
                             truth=bool(ok and x["truth"] >= T), clean=bool(ok and x["clean"] >= T - 1e-9),
                             cost=100 * (x["obj"] - nom) / nom if ok else np.nan, status=x.get("status"),
                             time=x.get("time_s"), **kw))
        for (kind, prm), x in rr.items():
            if kind in ("nominal", "margin"):
                add(kind, prm, x, limit=120, threads=1)
        for method, vs, p_ in (("focp", "", 1.0), ("focp_sh", "_sh", 1.0), ("focp_e05", "_e0.05", 1.0),
                               ("focp", "_s0.5", 0.5), ("focp", "_s0.75", 0.75),
                               ("focp_gap", "_gap_s1", 1.0),     # the protocol (gap-aware: job 32133137)
                               ("focp_one", "_sb60_one", 1.0)):  # one-step ablation (job 33348088)
            q = f"{D}/wfp_focp_r{k}_{TAG}{vs if vs.startswith('_sb60') else vs + '_sb60'}.json"
            if not os.path.exists(q):
                continue
            g = {(x["kind"], x["param"]): x for x in J(q)["runs"][str(k)]["rows"]}
            if ("focpsb60c", 1.0) in g:
                x = g[("focpsb60c", 1.0)]
                ok = x.get("obj") == x.get("obj") and x.get("obj") is not None
                if not ok and ("focpsb60", 1.0) in g:    # abstained: the last master's status
                    x = dict(x, status=g[("focpsb60", 1.0)]["status"])
                add(method, p_, x, conv=bool(x.get("loop_converged")), fallback=bool(ok and not x.get("loop_converged")),
                    iters=g[("focpsb60", 1.0)].get("iters") if ("focpsb60", 1.0) in g else None, R=x.get("R"),
                    limit=3600, threads=int(x.get("grb_threads") or 6))
        for s in (0.5, 0.75, 1.0):
            q = f"{D}/wfp_focp_r{k}_{TAG}_s{s:g}.json" if s < 1 else p
            qb = f"{D}/wfp_focp_r{k}_{TAG}_s{s:g}_b.json"
            rerun = USE_BUDGET_RERUNS and os.path.exists(qb) and ("focp", 1.0) in {
                (x["kind"], x["param"]) for x in J(qb)["runs"][str(k)]["rows"]}
            if rerun:
                q = qb
            if not os.path.exists(q):
                continue
            g = {(x["kind"], x["param"]): x for x in J(q)["runs"][str(k)]["rows"]}
            if ("focp", 1.0) in g:
                x = g[("focp", 1.0)]
                add("focp_old", s, x, conv=bool(x.get("converged")), iters=x.get("iters"),
                    R=x.get("R"), limit=3600 if rerun else 120, threads=6 if rerun else 1, rerun=bool(rerun))
        q = f"{D}/wfp_focp_r{k}_{TAG}_sh.json"           # estimated sigma, old protocol
        if os.path.exists(q):
            g = {(x["kind"], x["param"]): x for x in J(q)["runs"][str(k)]["rows"]}
            if ("focp", 1.0) in g:
                x = g[("focp", 1.0)]
                add("focp_sh_old", 1.0, x, conv=bool(x.get("converged")), R=x.get("R"), limit=120, threads=1)
        q = f"{D}/wfp_conf1_r{k}_{TAG}.json"
        if os.path.exists(q):
            for x in J(q)["runs"][str(k)]["rows"]:
                lim, thr = _lim_thr(x, 120, 1)
                add(x["kind"], x["param"], x, limit=lim, threads=thr)
        q = f"{D}/wfp_wrap_r{k}_{TAG}_tl3600.json"
        if os.path.exists(q):
            for x in J(q)["runs"][str(k)]["rows"]:
                add("wrapper", x["param"], x, limit=3600, threads=1, P=20)
        q = f"{D}/wfp_wrap_r{k}_{TAG}_tl3600_P50.json"
        if os.path.exists(q):
            for x in J(q)["runs"][str(k)]["rows"]:
                add("wrapper", -1.0, x, limit=3600, threads=1, P=50)
    return rows


MULTI_KIND = {"grid": {"focp": "focp_old", "focp_sh": "focp_sh_old", "focpsb60c": "focp", "focpsb60_shc": "focp_sh",
                       "focpsb60_e0.05c": "focp_e05", "focp_gapsb60c": "focp_gap", "focpsb60_onec": "focp_one"},
              "pricing2": {"focpsb60c": "focp", "focpsb60_shc": "focp_sh", "focpsb60_e0.05c": "focp_e05",
                           "focpsb60_onec": "focp_one"}}


def load_multi(inst):
    rows = []
    for p in sorted(glob.glob(f"{D}/multi_{inst}_k[0-9][0-9][0-9].json")):
        r = J(p)
        nomr = [x for x in r["rows"] if x["kind"] == "nominal"]
        if not nomr:
            continue
        nom = nomr[0]
        byk = {(x["kind"], float(x["param"])): x for x in r["rows"]}
        for x in r["rows"]:
            kind, prm = x["kind"], float(x["param"])
            raw = kind
            if kind == "wrapper_P50":
                kind, prm, P = "wrapper", -1.0, 50
            else:
                P = 20 if kind == "wrapper" else None
            if kind.startswith("focp"):
                if kind not in MULTI_KIND[inst]:
                    continue
                kind = MULTI_KIND[inst][kind]
            if kind not in ASC and kind != "nominal":
                continue
            st = x["status"]
            if kind.startswith("focp") and x.get("master_statuses") and inst == "grid":
                st = x["master_statuses"][-1]
            ok = bool(x["prescribed"]) and bool(nom["prescribed"])
            budgeted = inst == "pricing2"     # the grid's single-problem baselines, C-MICL std. included (--mip-limit 300), ran at 300 s
            lim = (3600 if (kind == "wrapper" or budgeted or kind.startswith("focp")) else 300)
            thr = 6 if inst == "pricing2" else 1
            if x.get("mip_limit") is not None:     # rows that record their limit (C-MICL; grid limit-hit solves rerun at 3600 s, 6 cores, job 31528557)
                lim = int(x["mip_limit"])
                thr = 6 if lim == 3600 else thr
            # rows that record their Gurobi threads (wrapper reruns; budgeted FO-CP, whose
            # certified row ..c takes them from its loop's row)
            src = byk.get((raw[:-1], prm), x) if raw.startswith("focp") and raw.endswith("c") else x
            if src is not x and not x["prescribed"]:
                st = src["status"]           # nothing certified: the loop's last master (infeasible: abstains)
            if src.get("grb_threads") is not None:
                thr = int(src["grb_threads"])
            if raw.startswith("focpsb"):
                lim = 3600
            rows.append(dict(inst=inst, k=r["redraw"], method=kind, p=prm, presc=bool(x["prescribed"]),
                             truth=bool(x.get("truth_ok")), clean=bool(x.get("clean_ok")),
                             cost=(100 * (nom["true_obj"] - x["true_obj"]) / abs(nom["true_obj"]) if ok else np.nan),
                             status=st, time=x["time_s"],
                             conv=(x.get("loop_converged") if raw.startswith("focpsb") else x.get("converged")),
                             fallback=(bool(x["prescribed"]) and not x.get("loop_converged")
                                       if raw.startswith("focpsb") and raw.endswith("c") else None),
                             iters=x.get("iters"), R=x.get("R"), P=P,
                             limit=lim, threads=thr))
    return rows


def load_all():
    rows = load_reactor("ode") + load_reactor("net") + load_wfp() + load_multi("grid") + load_multi("pricing2")
    return add_bootcal(pd.DataFrame(rows))


BOOTCAL_EPS = (0.1, 0.05)


def add_bootcal(df):
    """Simulation-calibrated margin (probe_bootcal.py): per redraw, the margin m_hat
    chosen by the parametric bootstrap for target 1 - eps, and its decision = the
    redraw's existing margin row at m_hat (method margin_cal, p = 1 - eps). If no
    margin on the grid reaches the target in simulation, the largest one is used
    (counted in 'cal_fallback')."""
    add = []
    for p in sorted(glob.glob(f"{D}/bootcal_*_r*.json")):
        b = J(p)
        if not b.get("done"):
            continue
        inst, k = b["inst"], b["redraw"]
        mg = df[(df.inst == inst) & (df.k == k) & (df.method == "margin")]
        for eps in BOOTCAL_EPS:
            mh = b["m_hat"].get(str(eps))
            fb = mh is None
            if fb:
                mh = max(b["margins"])
            r = mg[np.isclose(mg.p, mh)]
            if r.empty:
                continue
            row = r.iloc[0].to_dict()
            row.update(method="margin_cal", p=1 - eps, m_hat=mh, cal_fallback=fb)
            add.append(row)
    return pd.concat([df, pd.DataFrame(add)], ignore_index=True) if add else df


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def _se(g, col):
    v = g[col].astype(float)
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


def settings(df):
    out = []
    for (inst, m, p), g in df.groupby(["inst", "method", "p"]):
        pr = g[g.presc]
        st = g.status.fillna(-1).astype(int)
        out.append(dict(inst=inst, method=m, p=p, n=len(g), presc=g.presc.mean(),
                        n_presc=int(len(pr)), truth_k=int(pr.truth.sum()), clean_k=int(pr.clean.sum()),
                        truth=pr.truth.mean() if len(pr) else np.nan, truth_se=_se(pr, "truth") if len(pr) else np.nan,
                        clean=pr.clean.mean() if len(pr) else np.nan, clean_se=_se(pr, "clean") if len(pr) else np.nan,
                        cost=pr.cost.mean(), cost_se=_se(pr, "cost") if len(pr) else np.nan,
                        opt=float(np.isin(st, SOLVED).mean()), time_med=float(g.time.median()),
                        time_max=float(g.time.max()), limit=g["limit"].max() if "limit" in g else np.nan,
                        threads=g["threads"].max() if "threads" in g else np.nan,
                        conv=float(g.conv.dropna().astype(bool).mean()) if "conv" in g and g.conv.notna().any() else np.nan,
                        fallback=(float(g.fallback.dropna().astype(bool).sum())
                                  if "fallback" in g and g.fallback.notna().any() else np.nan)))
    S = pd.DataFrame(out)
    S["passes"] = S.opt >= PASS
    return S


def interp(t, ref, lvl):
    """t: settings of one method, loosest -> strictest. Cost at feasibility lvl."""
    r, c = t[ref].values, t.cost.values
    if (r >= lvl).sum() == 0:
        return None
    i = int(np.argmax(r >= lvl))
    if i == 0:
        return float(c[0])
    w = (lvl - r[i - 1]) / (r[i] - r[i - 1])
    return float(c[i - 1] + w * (c[i] - c[i - 1]))


def ordered(S, inst, m, rule=True, e05=False):
    """A method's settings, loosest -> strictest. e05: FO-CP's frontier also takes its
    95% prescription (radius (c) at eps = 0.05) as the strictest setting. It is read off
    the same 200 draws per run as eps = 0.1, so it is at least radius (c) in every run
    (ratio 1.03 to 1.10 on all five settings, checked 2026-12-21): the family stays
    ordered run by run (Codex review, 2026-12-21)."""
    t = S[(S.inst == inst) & (S.method == m) & S[["truth"]].notna().all(axis=1)]
    if m == "focp" and e05:
        t = pd.concat([t, S[(S.inst == inst) & (S.method == "focp_e05") & S[["truth"]].notna().all(axis=1)]])
    if rule:
        t = t[t.passes]
    if m == "wrapper":           # a descending, then P = 50 at a = 0 (p = -1) as the strictest
        t = t.assign(_o=np.where(t.p < 0, 9.0, -t.p)).sort_values("_o")
    elif m == "focp" and e05:
        t = t.assign(_o=np.where(t.method == "focp_e05", 9.0, t.p)).sort_values("_o")
    else:
        t = t.sort_values("p", ascending=ASC.get(m, True))
    return t


EQ_METHODS = ["focp", "margin", "wrapper", "cmicl2", "cmicl2s", "conformal1"]


def equal_feas(S):
    out = []
    for inst in INSTS:
        for ref in ("truth", "clean"):
            for lvl in (0.9, 0.95):
                for m in EQ_METHODS:
                    t = ordered(S, inst, m, e05=True)
                    if t.empty:
                        continue
                    out.append(dict(inst=inst, ref=ref, lvl=lvl, method=m, cost=interp(t, ref, lvl)))
    return pd.DataFrame(out)


EQ_PAIRED = ["margin", "wrapper", "cmicl2"]


def equal_paired(df, S, B=2000, seed=0):
    """NOT IN THE PAPER (dropped after the Codex review, 2026-12-21): a resample counts only
    where both curves reach the level (78% of resamples for the wrapper on the ODE arm at
    0.95, 81% for C-MICL on pricing), so the percentile interval conditions on an
    outcome. Kept for reference; main() no longer calls it.
    Review 2026-12-16: FO-CP's cost minus each baseline's at equal feasibility
    against the truth, with a 95% percentile interval from resampling the 100 runs
    (redraws), shared by every method of an instance, so the comparison is paired.
    The settings that enter (the time-limit rule) are fixed from the full sample; in
    each resample a method's feasibility and cost per setting are recomputed and
    interpolated as in equal_feas. 'defined' is the share of resamples in which both
    methods reach the level."""
    rng = np.random.default_rng(seed)
    out = []
    for inst in INSTS:
        ks = np.sort(df[df.inst == inst].k.unique())
        w = rng.multinomial(len(ks), np.full(len(ks), 1 / len(ks)), size=B).astype(float)   # B x K
        curves = {}
        for m in ["focp"] + EQ_PAIRED:
            t = ordered(S, inst, m)
            if t.empty:
                continue
            F, C = [], []
            for _, s in t.iterrows():
                g = df[(df.inst == inst) & (df.method == m) & np.isclose(df.p, s.p)].set_index("k").reindex(ks)
                pr = g.presc.fillna(False).astype(bool).values.astype(float)
                tr = np.nan_to_num(g.truth.astype(float).values) * pr
                co = np.nan_to_num(g.cost.astype(float).values) * pr
                den = w @ pr
                with np.errstate(invalid="ignore", divide="ignore"):
                    F.append((w @ tr) / den)
                    C.append((w @ co) / den)
            curves[m] = (np.array(F), np.array(C))            # settings x B
        for lvl in (0.9, 0.95):
            def at(m, b):
                F, C = curves[m]
                return interp(pd.DataFrame({"truth": F[:, b], "cost": C[:, b]}), "truth", lvl)
            if "focp" not in curves:
                continue
            fo = [at("focp", b) for b in range(B)]
            for m in EQ_PAIRED:
                if m not in curves:
                    continue
                d = np.array([np.nan if (a is None or c is None) else a - c
                              for a, c in zip(fo, (at(m, b) for b in range(B)))])
                ok = ~np.isnan(d)
                full = E_point(S, inst, "focp", lvl), E_point(S, inst, m, lvl)
                out.append(dict(inst=inst, lvl=lvl, method=m,
                                diff=(None if None in full else full[0] - full[1]),
                                lo=float(np.percentile(d[ok], 2.5)) if ok.mean() > 0.5 else None,
                                hi=float(np.percentile(d[ok], 97.5)) if ok.mean() > 0.5 else None,
                                defined=float(ok.mean())))
    return pd.DataFrame(out)


def onestep(df, S, B=2000, seed=0):
    """Review ablation (2026-12-16): FO-CP with one-step separation (focp_one) against
    multistart separation (focp), both under the protocol at radius (c) for eps = 0.1
    on the same redraws, fits and radius. Rates are over the runs that prescribe (as in
    the prescribed table); the paired differences (multistart minus one step) are over
    the runs where both prescribe, with a 95% percentile interval from resampling those
    runs (B resamples). Cost saved > 0: one step is cheaper."""
    rng = np.random.default_rng(seed)
    out = []
    for inst in INSTS:
        a = df[(df.inst == inst) & (df.method == "focp") & np.isclose(df.p, 1.0)].set_index("k")
        b = df[(df.inst == inst) & (df.method == "focp_one") & np.isclose(df.p, 1.0)].set_index("k")
        if b.empty:
            continue
        ks = a.index.intersection(b.index)
        a, b = a.loc[ks], b.loc[ks]
        both = (a.presc & b.presc).values
        dt = (a.truth.astype(float) - b.truth.astype(float)).values[both]
        dc = (a.cost - b.cost).values[both]
        idx = rng.integers(0, len(dt), size=(B, len(dt)))
        mt, mc = dt[idx].mean(axis=1), dc[idx].mean(axis=1)
        sa = S[(S.inst == inst) & (S.method == "focp") & np.isclose(S.p, 1.0)].iloc[0]
        sb = S[(S.inst == inst) & (S.method == "focp_one") & np.isclose(S.p, 1.0)].iloc[0]
        out.append(dict(inst=inst, n=len(ks), n_both=int(both.sum()),
                        presc_multi=int(a.presc.sum()), presc_one=int(b.presc.sum()),
                        truth_multi=sa.truth, truth_one=sb.truth, clean_multi=sa.clean, clean_one=sb.clean,
                        truth_diff=float(dt.mean()), truth_lo=float(np.percentile(mt, 2.5)),
                        truth_hi=float(np.percentile(mt, 97.5)),
                        cost_saved=float(dc.mean()), cost_lo=float(np.percentile(mc, 2.5)),
                        cost_hi=float(np.percentile(mc, 97.5)), cost_saved_median=float(np.median(dc)),
                        opt_multi=sa.opt, opt_one=sb.opt, time_multi=sa.time_med, time_one=sb.time_med))
    return pd.DataFrame(out)


def table_onestep(O, path):
    """One-step against multistart separation (onestep)."""
    L = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Truth} & \\multicolumn{2}{c}{Clean} & & \\multicolumn{2}{c}{Time (s)} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(l){8-9}",
         "Instance & Multistart & One step & Difference & Multistart & One step & Cost saved"
         " & Multistart & One step \\\\", "\\midrule"]
    for _, x in O.iterrows():
        dag = "" if x.opt_one >= PASS else "$^\\dagger$"
        L.append(f"{LABEL[x.inst]} & {f2(x.truth_multi)} & {f2(x.truth_one)}{dag} & "
                 f"{x.truth_diff:+.2f} [{x.truth_lo:+.2f}, {x.truth_hi:+.2f}] & "
                 f"{f2(x.clean_multi)} & {f2(x.clean_one)} & "
                 f"{x.cost_saved:+.1f} [{x.cost_lo:+.1f}, {x.cost_hi:+.1f}] & "
                 f"{x.time_multi:.0f} & {x.time_one:.0f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def E_point(S, inst, m, lvl):
    t = ordered(S, inst, m)
    return None if t.empty else interp(t, "truth", lvl)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def f2(v, d=2):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def pm(v, se, d=2):
    if v is None or np.isnan(v):
        return "--"
    return f"{v:.{d}f}" + (f" ({se:.{d}f})" if se == se else "")


PRESCRIBED = [("nominal", 0.0, "Nominal"),
              ("focp", 1.0, "FO-CP, radius (c), known $\\sigma$"),
              ("focp_sh", 1.0, "FO-CP, radius (c), estimated $\\sigma$"),
              ("conformal1", 0.1, "Split conformal, $\\alpha = 0.1$"),
              # ("margin_cal", 0.9, "Margin, simulation-calibrated, 90\\% target"),  # held out of the paper until JS decides (2026-12-03)
              ("cmicl2", 0.1, "C-MICL, $\\alpha = 0.1$"),
              ("cmicl2s", 0.1, "C-MICL, standardized width, $\\alpha = 0.1$"),
              ("wrapper", 0.0, "Wrapper, $P = 20$, $a = 0$ (no rule)"),
              ("wrapper", -1.0, "Wrapper, $P = 50$, $a = 0$ (no rule)")]


# the second target level (2026-12-04): every method set for 95%
PRESCRIBED95 = [("nominal", 0.0, "Nominal"),
                ("focp_e05", 1.0, "FO-CP, radius (c) at $\\epsilon = 0.05$, known $\\sigma$"),
                ("conformal1", 0.05, "Split conformal, $\\alpha = 0.05$"),
                ("cmicl2", 0.05, "C-MICL, $\\alpha = 0.05$"),
                ("cmicl2s", 0.05, "C-MICL, standardized width, $\\alpha = 0.05$")]


def exact_ci(k, n, level=0.95):
    """Clopper-Pearson interval for k successes in n trials."""
    from scipy.stats import beta
    if n == 0:
        return np.nan, np.nan
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def rate_ci(k, n):
    if n == 0:
        return "--"
    lo, hi = exact_ci(k, n)
    return f"{k / n:.2f} [{lo:.2f}, {hi:.2f}]"


def table_prescribed(S, path, spec=PRESCRIBED):
    # Review 2026-12-16: exact 95% intervals in place of standard errors (which read
    # 0.00 at 1.00), and feasible decisions over all runs beside the rate over the
    # runs that prescribe, so abstentions show in the denominator.
    L = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
         "Instance & Method & Truth & Clean & Feasible/runs & Cost & Prescribed & Optimal \\\\", "\\midrule"]
    for j, inst in enumerate(INSTS):
        first = True
        for m, p, lab in spec:
            t = S[(S.inst == inst) & (S.method == m) & (np.isclose(S.p, p))]
            if t.empty:
                continue
            x = t.iloc[0]
            flag = "" if x.passes else "$^\\dagger$"
            L.append(f"{LABEL[inst] if first else ''} & {lab}{flag} & {rate_ci(x.truth_k, x.n_presc)} & "
                     f"{rate_ci(x.clean_k, x.n_presc)} & {x.truth_k}/{x.n} & {pm(x.cost, x.cost_se, 1)} & "
                     f"{f2(x.presc)} & {f2(x.opt)} \\\\")
            first = False
        if j < len(INSTS) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def table_equal(E, path):
    names = {"focp": "FO-CP", "margin": "Margin", "wrapper": "Wrapper", "cmicl2": "C-MICL",
             "cmicl2s": "C-MICL, std.", "conformal1": "Conformal"}
    ms = ["focp", "margin", "wrapper", "cmicl2"]
    L = ["\\begin{tabular}{@{}l" + "cccc" * 2 + "@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{Truth feasibility 0.90} & \\multicolumn{4}{c}{Truth feasibility 0.95} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "Instance & " + " & ".join(names[m] for m in ms) + " & " + " & ".join(names[m] for m in ms) + " \\\\",
         "\\midrule"]
    for inst in INSTS:
        cells = []
        for lvl in (0.9, 0.95):
            vals = {}
            for m in ms:
                e = E[(E.inst == inst) & (E.ref == "truth") & (E.lvl == lvl) & (E.method == m)]
                c = e.cost.iloc[0] if len(e) else None
                c = None if (c is None or c != c) else float(c)
                vals[m] = c
            # C-MICL with the standardized width (ours) in parentheses beside the
            # published one, where it was run (decided 2026-12-03)
            std = None
            if inst in ("grid", "pricing2"):
                e2 = E[(E.inst == inst) & (E.ref == "truth") & (E.lvl == lvl) & (E.method == "cmicl2s")]
                c2 = e2.cost.iloc[0] if len(e2) else None
                std = "never" if (c2 is None or c2 != c2) else f"{float(c2):.1f}"
            best = min([v for v in vals.values() if v is not None], default=None)
            for m in ms:
                v = vals[m]
                s = "never" if v is None else f"{v:.1f}"
                if v is not None and best is not None and abs(v - best) < 1e-9:
                    s = "\\textbf{" + s + "}"
                if m == "cmicl2" and std is not None:
                    s += f" ({std})"
                cells.append(s)
        L.append(f"{LABEL[inst]} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def table_equal_paired(EP, path):
    """FO-CP's cost minus each baseline's at equal feasibility against the truth, with
    the paired 95% interval over runs (equal_paired)."""
    names = {"margin": "Margin", "wrapper": "Wrapper", "cmicl2": "C-MICL"}
    L = ["\\begin{tabular}{@{}l" + "ccc" * 2 + "@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Truth feasibility 0.90} & \\multicolumn{3}{c}{Truth feasibility 0.95} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
         "Instance & " + " & ".join(names[m] for m in EQ_PAIRED) + " & "
         + " & ".join(names[m] for m in EQ_PAIRED) + " \\\\", "\\midrule"]
    for inst in INSTS:
        cells = []
        for lvl in (0.9, 0.95):
            for m in EQ_PAIRED:
                e = EP[(EP.inst == inst) & (EP.lvl == lvl) & (EP.method == m)]
                if e.empty or e["diff"].iloc[0] is None or e["diff"].iloc[0] != e["diff"].iloc[0]:
                    cells.append("--")
                    continue
                x = e.iloc[0]
                ci = "" if x.lo is None or x.lo != x.lo else f" [{x.lo:+.1f}, {x.hi:+.1f}]"
                cells.append(f"{x['diff']:+.1f}{ci}")
        L.append(f"{LABEL[inst]} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def table_compute(S, df, path):
    """R4: the protocol behind every reported setting."""
    names = {"nominal": "Nominal", "focp": "FO-CP", "focp_sh": "FO-CP, est. $\\sigma$",
             "focp_e05": "FO-CP, $\\epsilon = 0.05$", "margin": "Margin",
             "conformal1": "Split conformal", "conformal2": "Split conformal (two-sided)", "cmicl1": "C-MICL (one-sided)",
             "cmicl2": "C-MICL", "cmicl1s": "C-MICL, std. (one-sided)", "cmicl2s": "C-MICL, std.", "wrapper": "Wrapper"}
    L = ["\\begin{tabular}{@{}llrrrrl@{}}", "\\toprule",
         "Instance & Method & Limit (s) & Cores & Median (s) & Max (s) & Settings failing the rule \\\\", "\\midrule"]
    for j, inst in enumerate(INSTS):
        first = True
        for m in ["nominal", "focp", "focp_sh", "focp_e05", "margin", "conformal1", "cmicl2", "cmicl2s", "wrapper"]:
            g = df[(df.inst == inst) & (df.method == m)]
            if g.empty:
                continue
            s = S[(S.inst == inst) & (S.method == m)]
            sym = {"focp": "s", "focp_sh": "s", "focp_e05": "s", "margin": "m"}.get(m, r"\alpha")
            fails = ", ".join((f"$a={x.p:g}$" if x.p >= 0 else "$P=50$") if m == "wrapper" else f"${sym}={x.p:g}$"
                              for x in s[~s.passes].itertuples())
            lim = sorted(set(int(v) for v in g["limit"].dropna()))
            thr = sorted(set(int(v) for v in g["threads"].dropna()))
            L.append(f"{LABEL[inst] if first else ''} & {names[m]} & {'/'.join(map(str, lim))} & "
                     f"{'/'.join(map(str, thr))} & {g.time.median():.0f} & {g.time.max():.0f} & {fails or '--'} \\\\")
            first = False
        if j < len(INSTS) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def protocol_summary(S, df):
    """One FO-CP protocol (2026-12-04): per setting and target level, the prescribed
    FO-CP rows' feasibility, cost, converged / proved optimal shares, fallbacks and
    wall time; and, against the old rows (focp_old, focp_sh_old), how many decisions
    moved (cost changed) and the feasibility and mean cost before and after."""
    out, cmp_ = [], []
    for inst in INSTS:
        for m in ("focp", "focp_e05", "focp_sh"):
            g = df[(df.inst == inst) & (df.method == m) & np.isclose(df.p, 1.0)]
            t = S[(S.inst == inst) & (S.method == m) & np.isclose(S.p, 1.0)]
            if g.empty:
                continue
            x = t.iloc[0]
            out.append(dict(inst=inst, method=m, n=len(g), presc=x.presc, truth=x.truth, clean=x.clean, cost=x.cost,
                            conv=x.conv, opt=x.opt, fallback=x.fallback, time_med=float(g.time.median()),
                            time_max=float(g.time.max())))
        pairs = [("focp", "focp_old", p_) for p_ in sorted(set(df[(df.inst == inst) & (df.method == "focp_old")].p))]
        for m, mo, p_ in pairs + [("focp_sh", "focp_sh_old", 1.0)]:
            a = df[(df.inst == inst) & (df.method == mo) & np.isclose(df.p, p_)].set_index("k")
            b = df[(df.inst == inst) & (df.method == m) & np.isclose(df.p, p_)].set_index("k")
            ks = a.index.intersection(b.index)
            if not len(ks):
                continue
            a, b = a.loc[ks], b.loc[ks]
            moved = int((~np.isclose(a.cost.astype(float), b.cost.astype(float), rtol=0, atol=1e-6)
                         | (a.presc != b.presc)).sum())
            cmp_.append(dict(inst=inst, method=m, s=p_, n=len(ks), moved=moved,
                             truth_old=float(a[a.presc].truth.mean()), truth_new=float(b[b.presc].truth.mean()),
                             clean_old=float(a[a.presc].clean.mean()), clean_new=float(b[b.presc].clean.mean()),
                             cost_old=float(a.cost.mean()), cost_new=float(b.cost.mean()),
                             opt_old=float(np.isin(a.status.fillna(-1).astype(int), SOLVED).mean()),
                             opt_new=float(np.isin(b.status.fillna(-1).astype(int), SOLVED).mean())))
    P, C = pd.DataFrame(out), pd.DataFrame(cmp_)
    print(P.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(C.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    return P.to_dict(orient="records"), C.to_dict(orient="records")


def gap_bias_summary(S, df):
    """The gap-aware radius (s = 1) and the reactor's model-bias additions (out-of-fold
    margin at s = 0.5, 0.75, 1; hull at s = 1), all under the protocol, against FO-CP at
    s = 1 on the same redraws; and the cost of the radius-plus-margin curve at 0.9 and
    0.95 feasibility against the truth, beside FO-CP's own frontier."""
    out = {"settings": [], "interp": []}
    for inst in INSTS:
        base = df[(df.inst == inst) & (df.method == "focp") & np.isclose(df.p, 1.0)].set_index("k")
        for m in ("focp_gap", "focp_bias", "focp_hull"):
            for p_ in sorted(set(df[(df.inst == inst) & (df.method == m)].p)):
                g = df[(df.inst == inst) & (df.method == m) & np.isclose(df.p, p_)].set_index("k")
                t = S[(S.inst == inst) & (S.method == m) & np.isclose(S.p, p_)].iloc[0]
                ks = g.index.intersection(base.index)
                d = (g.loc[ks].cost - base.loc[ks].cost).astype(float)
                out["settings"].append(dict(inst=inst, method=m, s=p_, n=len(g), presc=t.presc, truth=t.truth,
                                            clean=t.clean, cost=t.cost, opt=t.opt, fallback=t.fallback,
                                            time_med=t.time_med, d_cost_vs_focp=float(d.mean()),
                                            R_med=float(g.R.astype(float).median()) if "R" in g else None))
        for m in ("focp", "focp_bias"):
            t = ordered(S, inst, m)
            if t.empty:
                continue
            for lvl in (0.9, 0.95):
                out["interp"].append(dict(inst=inst, method=m, lvl=lvl, cost=interp(t, "truth", lvl)))
    print(pd.DataFrame(out["settings"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(pd.DataFrame(out["interp"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    return out


# --------------------------------------------------------------------------
# Radii, sigma-hat, certified level
# --------------------------------------------------------------------------
def radii():
    out = {}
    for arm in ("ode", "net"):
        Rs = [J(p)["R"] for p in glob.glob(f"{D}/f2_{arm}_r*_a1_s1.json")]
        Rg = [J(p)["R"] for p in glob.glob(f"{D}/f2_{arm}_r*_a1_s1_gap.json")]
        sh = [J(p)["sigma_hat"] for p in glob.glob(f"{D}/sigmahat_{arm}_r*_a1.json")]
        out[f"reactor_{arm}"] = dict(R=Rs, R_gap=Rg, sigma_hat_ratio=[v / 2.0 for v in sh])
    Rs, Rg = [], []
    for p in glob.glob(f"{D}/wfp_focp_r*_10x5_a3.json"):
        r = J(p)
        x = [x for x in r["runs"][str(r["redraw"])]["rows"] if x["kind"] == "focp"]
        if x:
            Rs.append(x[0]["R"])
    for p in glob.glob(f"{D}/wfp_focp_r*_10x5_a3_gap_s1.json"):
        r = J(p)
        x = [x for x in r["runs"][str(r["redraw"])]["rows"] if x["kind"] == "focp"]
        if x:
            Rg.append(x[0]["R"])
    sh = [J(p)["sigma_hat"] for p in glob.glob(f"{D}/wfp_sigmahat_10x5_r*_a3.json")]
    out["wfp"] = dict(R=Rs, R_gap=Rg, sigma_hat_ratio=[v / 0.05 for v in sh] if sh else [])
    for inst in ("grid", "pricing2"):
        fits = [J(p) for p in glob.glob(f"{D}/multi_{inst}_k[0-9][0-9][0-9]_fit.json")]
        shs = [J(p) for p in glob.glob(f"{D}/multi_{inst}_k[0-9][0-9][0-9]_sigmahat.json")]
        out[inst] = dict(R=[f["R"] for f in fits if "R" in f], R_gap=[f["R_gap"] for f in fits if "R_gap" in f],
                         sigma_hat_ratio=[float(np.mean(list(s["ratio_hat"].values()))) for s in shs if "ratio_hat" in s],
                         sigma_df_ratio=[float(np.mean(list(s["ratio_df"].values()))) for s in shs if "ratio_df" in s],
                         R_sh=[s["R_sh"] for s in shs if "R_sh" in s])
    return out


def posterior():
    rows = []
    for inst in INSTS:
        # protocol decisions only (probe_posterior --protocol, jobs 32133141-32133145)
        pat = (f"posterior_reactor_{inst.split('_')[1]}_r*_proto.json" if inst.startswith("reactor")
               else f"posterior_{inst}_r*_proto.json")
        for p in glob.glob(f"{D}/{pat}"):
            r = J(p)
            for x in r["rows"]:
                rows.append(dict(inst=inst, k=r["redraw"], kind=x["kind"], p=x["param"], v=x["v"],
                                 level=x.get("level"), clean_ok=bool(x["clean_ok"]), truth_ok=bool(x["truth_ok"])))
    P = pd.DataFrame(rows)
    # Review 2026-12-16: the stored level is the raw exceedance fraction #{W_i > rhat}/N.
    # Proposition 3's finite-sample level is (1 + #{W_i >= rhat})/(N + 1); ties have
    # probability zero, so it is (1 + N level)/(N + 1). N = 200 radius draws per redraw.
    P["level_rc"] = (1 + N_RADIUS * P.level.astype(float)) / (N_RADIUS + 1)
    return P


N_RADIUS = 200
ALPHAS = np.round(np.arange(0, 0.2001, 0.005), 3)


def calib_joint(Pd, B=2000, seed=0):
    """Review 2026-12-16: what Proposition 3 bounds, the joint rate
    P(clean-label violation and stated level <= alpha), against alpha, pooled over
    every method's decisions (each method is one selection rule, so the pooled rate
    is an average of rates each bounded by alpha). 95% band from resampling redraws,
    since the decisions of one redraw share its noise."""
    rng = np.random.default_rng(seed)
    out = []
    for inst in INSTS:
        g = Pd[Pd.inst == inst]
        ks = np.sort(g.k.unique())
        w = rng.multinomial(len(ks), np.full(len(ks), 1 / len(ks)), size=B).astype(float)
        n_k = g.groupby("k").size().reindex(ks).values.astype(float)
        for est in ("level_rc", "v"):
            viol = ~g.clean_ok.values
            e = np.array([[((g.k.values == k) & viol & (g[est].values.astype(float) <= a + 1e-12)).sum()
                           for a in ALPHAS] for k in ks], float)                     # K x A
            boot = (w @ e) / (w @ n_k)[:, None]
            for i, a in enumerate(ALPHAS):
                out.append(dict(inst=inst, est=est, alpha=float(a), joint=float(e[:, i].sum() / n_k.sum()),
                                lo=float(np.percentile(boot[:, i], 2.5)), hi=float(np.percentile(boot[:, i], 97.5))))
    return pd.DataFrame(out)


BINS = [-1e-9, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0]


def calib(Pd):
    out = []
    for inst in INSTS:
        g = Pd[Pd.inst == inst]
        for col in ("level", "v"):
            b = pd.cut(g[col].astype(float), BINS)
            for iv, h in g.groupby(b, observed=True):
                out.append(dict(inst=inst, est=col, lo=iv.left, hi=iv.right, n=len(h), mean=float(h[col].mean()),
                                obs_clean=1 - h.clean_ok.mean(), obs_truth=1 - h.truth_ok.mean()))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
COL = {"focp": "#257de0", "margin": "#f47230", "wrapper": "#00b894", "cmicl2": "#f2a600"}
MRK = {"focp": "o", "margin": "s", "wrapper": "^", "cmicl2": "D"}
NAME = {"focp": "FO-CP ($s \\times R$)", "margin": "Constant margin", "wrapper": "Wrapper", "cmicl2": "C-MICL"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=7, width=0.6, length=2.5)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_frontiers(S, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(len(INSTS), 2, figsize=(6.5, 8.6), constrained_layout=True)
    for i, inst in enumerate(INSTS):
        for j, ref in enumerate(("truth", "clean")):
            ax = axes[i, j]
            _style(ax)
            ax.axvline(0.9, color=INK2, lw=0.6, ls=(0, (2, 2)))
            ax.axvline(0.95, color=INK2, lw=0.6, ls=(0, (2, 2)))
            ymax = 0
            for m in ("focp", "margin", "wrapper", "cmicl2"):
                mm = "cmicl2s" if (m == "cmicl2" and inst == "grid") else m
                t_all = ordered(S, inst, mm, rule=False, e05=(m == "focp"))
                t_all = t_all[t_all[ref].notna()]
                if t_all.empty:
                    continue
                t_ok = t_all[t_all.passes]
                xs, ys = t_ok[ref].values, t_ok.cost.values
                keep = (xs >= 0.5)
                ax.plot(xs[keep], ys[keep], color=COL[m], lw=1.2, zorder=2)
                # FO-CP's eps = 0.05 point ends its line and is drawn below as a star
                keep = keep & (t_ok.method.values != "focp_e05")
                t_all = t_all[t_all.method != "focp_e05"]
                ax.scatter(xs[keep], ys[keep], s=20, marker=MRK[m], color=COL[m], edgecolor="white", linewidth=0.6,
                           zorder=3, label=NAME[m] if (i == 0 and j == 0) else None)
                bad = t_all[~t_all.passes]
                bad = bad[bad[ref] >= 0.5]
                ax.scatter(bad[ref], bad.cost, s=20, marker=MRK[m], facecolor="white", edgecolor=COL[m],
                           linewidth=0.8, zorder=3)
                ymax = max(ymax, np.nanmax(np.r_[ys[keep], bad.cost.values, 0]))
                if m == "focp":
                    x1 = t_all[(t_all.method == "focp") & np.isclose(t_all.p, 1.0)]
                    ax.scatter(x1[ref], x1.cost, s=70, marker="o", facecolor="none", edgecolor=INK, linewidth=1.0,
                               zorder=4, label="FO-CP as prescribed, $\\epsilon = 0.1$" if (i == 0 and j == 0) else None)
                    # the second target level: radius (c) at eps = 0.05 (2026-12-04); hollow if it fails the rule
                    e5 = S[(S.inst == inst) & (S.method == "focp_e05") & np.isclose(S.p, 1.0)]
                    e5 = e5[e5[ref].notna()]
                    if len(e5):
                        ok5 = bool(e5.passes.iloc[0])
                        ax.scatter(e5[ref], e5.cost, s=34, marker="*", color=COL[m] if ok5 else "white",
                                   edgecolor=INK if ok5 else COL[m], linewidth=0.6, zorder=5,
                                   label="FO-CP as prescribed, $\\epsilon = 0.05$" if (i == 0 and j == 0) else None)
                        ymax = max(ymax, float(e5.cost.iloc[0]))
            ax.set_xlim(0.5, 1.01)
            # y range: 1.6x FO-CP's prescribed cost, so the low-cost region is readable; a curve
            # that leaves the top is the method paying more than that for the last few points
            c1 = ordered(S, inst, "focp", rule=False)
            c1 = float(c1[np.isclose(c1.p, 1.0)].cost.iloc[0])
            ax.set_ylim(0, min(max(1.6 * c1, 6.0), ymax * 1.08 + 0.2, 16))
            if i == 0:
                ax.set_title("against the truth" if ref == "truth" else "against the clean-label model",
                             fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(f"{LABEL[inst]}\ncost ({COST_UNIT[inst]})", fontsize=7, color=INK)
            if i == len(INSTS) - 1:
                ax.set_xlabel("feasibility", fontsize=7, color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_calib(C, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
    # Review 2026-12-16: the joint rate P(violation and level <= alpha) against alpha,
    # which is what Proposition 3 bounds, not the violation rate within bins of the level.
    fig, axes = plt.subplots(1, len(INSTS), figsize=(6.5, 1.9), sharey=True, constrained_layout=True)
    amax = float(ALPHAS.max())
    for ax, inst in zip(axes, INSTS):
        _style(ax)
        ax.plot([0, amax], [0, amax], color=INK2, lw=0.6, ls=(0, (2, 2)))
        for est, col, lab in (("level_rc", "#257de0", "certified level $\\hat\\epsilon_N$ (empirical for networks)"),
                              ("v", "#f47230", "fresh-retrain estimate")):
            c = C[(C.inst == inst) & (C.est == est)].sort_values("alpha")
            ax.fill_between(c.alpha, c.lo, c.hi, color=col, alpha=0.2, lw=0, zorder=1)
            ax.plot(c.alpha, c.joint, color=col, lw=1.2, zorder=2, label=lab if inst == INSTS[0] else None)
        ax.set_xlim(0, amax)
        ax.set_ylim(0, amax)
        ax.set_title(LABEL[inst], fontsize=7, color=INK)
        ax.set_xlabel("threshold $\\alpha$", fontsize=7, color=INK)
    axes[0].set_ylabel("P(violation and\nlevel $\\leq \\alpha$)", fontsize=7, color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_T, exist_ok=True)
    os.makedirs(OUT_F, exist_ok=True)
    df = load_all()
    S = settings(df)
    E = equal_feas(S)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(S[["inst", "method", "p", "n", "presc", "truth", "clean", "cost", "opt", "time_med", "conv"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(E.pivot_table(index=["inst", "ref", "lvl"], columns="method", values="cost").to_string(
        float_format=lambda v: f"{v:.2f}"))
    table_prescribed(S, f"{OUT_T}/prescribed.tex")
    table_prescribed(S, f"{OUT_T}/prescribed95.tex", PRESCRIBED95)
    table_equal(E, f"{OUT_T}/equal.tex")
    table_compute(S, df, f"{OUT_T}/compute.tex")
    Rd = radii()
    Pd = posterior()
    C = calib(Pd)
    print(C.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    CJ = calib_joint(Pd)
    print(CJ[np.isin(CJ.alpha, [0.005, 0.01, 0.05, 0.1, 0.15, 0.2])].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    O = onestep(df, S)
    print(O.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    table_onestep(O, f"{OUT_T}/onestep.tex")
    # certified level at FO-CP's prescribed decisions
    fo = Pd[Pd.kind.isin(["focp", "focp_e05"]) & np.isclose(Pd.p.astype(float), 1.0)]
    lev = fo.groupby(["inst", "kind"]).agg(n=("level", "size"), level=("level", "mean"),
                                           level_rc=("level_rc", "mean"), v=("v", "mean"),
                                           obs_clean=("clean_ok", lambda s: 1 - s.mean()),
                                           obs_truth=("truth_ok", lambda s: 1 - s.mean())).reset_index()
    print(lev.to_string(index=False))
    nums = {"settings": S.to_dict(orient="records"), "equal": E.to_dict(orient="records"),
            "radii": {k: {kk: (dict(median=float(np.median(v)), lo=float(np.min(v)), hi=float(np.max(v)), n=len(v))
                               if len(v) else None) for kk, v in d.items()} for k, d in Rd.items()},
            "calibration": C.to_dict(orient="records"), "level_at_focp": lev.to_dict(orient="records"),
            "calibration_joint": CJ.to_dict(orient="records"),
            "onestep": O.to_dict(orient="records"),
            "budget_reruns": df[df.get("rerun", pd.Series(False, index=df.index)).fillna(False).astype(bool)][
                ["inst", "k", "method", "p", "truth", "clean", "cost", "time", "conv"]].to_dict(orient="records")}
    nums["protocol"], nums["protocol_vs_old"] = protocol_summary(S, df)
    nums["gap_bias"] = gap_bias_summary(S, df)
    json.dump(nums, open("paper/numbers.json", "w"), indent=1, default=float)
    print(json.dumps(nums["radii"], indent=1))
    if not args.no_figures:
        fig_frontiers(S, f"{OUT_F}/frontiers.pdf")
        fig_calib(CJ, f"{OUT_F}/calibration.pdf")


if __name__ == "__main__":
    main()
