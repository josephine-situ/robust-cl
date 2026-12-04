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
ASC = {"focp": True, "focp_sh": True, "margin": True, "conformal1": False, "conformal2": False, "cmicl1": False,
       "cmicl2": False, "cmicl1s": False, "cmicl2s": False, "wrapper": False}
USE_BUDGET_RERUNS = True       # R4: replace the 10 runs where the old protocol could bind by their _b reruns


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
        for s in ("0.5", "0.75", "1"):
            q = f"{D}/f2_{arm}_r{k}_a1_s{s}.json"
            qb = f"{D}/f2_{arm}_r{k}_a1_s{s}_b.json"
            rerun = USE_BUDGET_RERUNS and os.path.exists(qb) and J(qb)["variants"].get("multi", {}).get("done")
            if rerun:
                q = qb
            if not os.path.exists(q):
                continue
            g = J(q)
            v = g["variants"]["multi"]
            if "final" not in v:
                continue
            f = v["final"]
            loop = sum(i.get("master_s", 0) + i.get("sep_s", 0) for i in v["iters"])
            st = v["iters"][-1].get("master_status", -1)
            ok = f["obj"] == f["obj"]
            rows.append(dict(inst=inst, k=k, method="focp", p=float(s), presc=ok, truth=f["truth"] >= 50.0,
                             clean=f["clean"] >= 50.0 - 1e-6, cost=100 * (f["obj"] - g["nominal"]["obj"]) / g["obj_range"],
                             status=st, time=loop, conv=bool(v["converged"]), iters=len(v["iters"]),
                             limit=3600 if rerun else 120, threads=6 if rerun else 1, rerun=bool(rerun), R=g["R"]))
        q = f"{D}/f2_{arm}_r{k}_a1_sh_gpu.json"
        if os.path.exists(q):
            g = J(q)
            v = g["variants"].get("multi", {})
            if "final" in v:
                f = v["final"]
                rows.append(dict(inst=inst, k=k, method="focp_sh", p=1.0, presc=True, truth=f["truth"] >= 50.0,
                                 clean=f["clean"] >= 50.0 - 1e-6,
                                 cost=100 * (f["obj"] - g["nominal"]["obj"]) / g["obj_range"],
                                 status=v["iters"][-1].get("master_status", -1),
                                 time=sum(i.get("master_s", 0) + i.get("sep_s", 0) for i in v["iters"]),
                                 conv=bool(v["converged"]), limit=120, threads=6, sigma_hat=g.get("sigma_method"),
                                 R=g["R"]))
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
                add("focp", s, x, conv=bool(x.get("converged")), iters=x.get("iters"), R=x.get("R"),
                    limit=3600 if rerun else 120, threads=6 if rerun else 1, rerun=bool(rerun))
        q = f"{D}/wfp_focp_r{k}_{TAG}_sh.json"
        if os.path.exists(q):
            g = {(x["kind"], x["param"]): x for x in J(q)["runs"][str(k)]["rows"]}
            if ("focp", 1.0) in g:
                x = g[("focp", 1.0)]
                add("focp_sh", 1.0, x, conv=bool(x.get("converged")), R=x.get("R"), limit=120, threads=6)
        q = f"{D}/wfp_conf1_r{k}_{TAG}.json"
        if os.path.exists(q):
            for x in J(q)["runs"][str(k)]["rows"]:
                add(x["kind"], x["param"], x, limit=120, threads=1)
        q = f"{D}/wfp_wrap_r{k}_{TAG}_tl3600.json"
        if os.path.exists(q):
            for x in J(q)["runs"][str(k)]["rows"]:
                add("wrapper", x["param"], x, limit=3600, threads=1, P=20)
        q = f"{D}/wfp_wrap_r{k}_{TAG}_tl3600_P50.json"
        if os.path.exists(q):
            for x in J(q)["runs"][str(k)]["rows"]:
                add("wrapper", -1.0, x, limit=3600, threads=1, P=50)
    return rows


MULTI_KIND = {"grid": {"focp": "focp", "focp_sh": "focp_sh"},
              "pricing2": {"focpsb60c": "focp", "focpsb60_shc": "focp_sh"}}


def load_multi(inst):
    rows = []
    for p in sorted(glob.glob(f"{D}/multi_{inst}_k[0-9][0-9][0-9].json")):
        r = J(p)
        nomr = [x for x in r["rows"] if x["kind"] == "nominal"]
        if not nomr:
            continue
        nom = nomr[0]
        for x in r["rows"]:
            kind, prm = x["kind"], float(x["param"])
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
            rows.append(dict(inst=inst, k=r["redraw"], method=kind, p=prm, presc=bool(x["prescribed"]),
                             truth=bool(x.get("truth_ok")), clean=bool(x.get("clean_ok")),
                             cost=(100 * (nom["true_obj"] - x["true_obj"]) / abs(nom["true_obj"]) if ok else np.nan),
                             status=st, time=x["time_s"], conv=x.get("converged", x.get("loop_converged")),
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
                        truth=pr.truth.mean() if len(pr) else np.nan, truth_se=_se(pr, "truth") if len(pr) else np.nan,
                        clean=pr.clean.mean() if len(pr) else np.nan, clean_se=_se(pr, "clean") if len(pr) else np.nan,
                        cost=pr.cost.mean(), cost_se=_se(pr, "cost") if len(pr) else np.nan,
                        opt=float(np.isin(st, SOLVED).mean()), time_med=float(g.time.median()),
                        time_max=float(g.time.max()), limit=g["limit"].max() if "limit" in g else np.nan,
                        threads=g["threads"].max() if "threads" in g else np.nan,
                        conv=float(g.conv.dropna().astype(bool).mean()) if "conv" in g and g.conv.notna().any() else np.nan))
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


def ordered(S, inst, m, rule=True):
    t = S[(S.inst == inst) & (S.method == m) & S[["truth"]].notna().all(axis=1)]
    if rule:
        t = t[t.passes]
    if m == "wrapper":           # a descending, then P = 50 at a = 0 (p = -1) as the strictest
        t = t.assign(_o=np.where(t.p < 0, 9.0, -t.p)).sort_values("_o")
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
                    t = ordered(S, inst, m)
                    if t.empty:
                        continue
                    out.append(dict(inst=inst, ref=ref, lvl=lvl, method=m, cost=interp(t, ref, lvl)))
    return pd.DataFrame(out)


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


def table_prescribed(S, path):
    L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
         "Instance & Method & Truth & Clean & Cost & Prescribed & Optimal \\\\", "\\midrule"]
    for j, inst in enumerate(INSTS):
        first = True
        for m, p, lab in PRESCRIBED:
            t = S[(S.inst == inst) & (S.method == m) & (np.isclose(S.p, p))]
            if t.empty:
                continue
            x = t.iloc[0]
            flag = "" if x.passes else "$^\\dagger$"
            L.append(f"{LABEL[inst] if first else ''} & {lab}{flag} & {pm(x.truth, x.truth_se)} & "
                     f"{pm(x.clean, x.clean_se)} & {pm(x.cost, x.cost_se, 1)} & {f2(x.presc)} & {f2(x.opt)} \\\\")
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


def table_compute(S, df, path):
    """R4: the protocol behind every reported setting."""
    names = {"nominal": "Nominal", "focp": "FO-CP", "focp_sh": "FO-CP, est. $\\sigma$", "margin": "Margin",
             "conformal1": "Split conformal", "conformal2": "Split conformal (two-sided)", "cmicl1": "C-MICL (one-sided)",
             "cmicl2": "C-MICL", "cmicl1s": "C-MICL, std. (one-sided)", "cmicl2s": "C-MICL, std.", "wrapper": "Wrapper"}
    L = ["\\begin{tabular}{@{}llrrrrl@{}}", "\\toprule",
         "Instance & Method & Limit (s) & Cores & Median (s) & Max (s) & Settings failing the rule \\\\", "\\midrule"]
    for j, inst in enumerate(INSTS):
        first = True
        for m in ["nominal", "focp", "focp_sh", "margin", "conformal1", "cmicl2", "cmicl2s", "wrapper"]:
            g = df[(df.inst == inst) & (df.method == m)]
            if g.empty:
                continue
            s = S[(S.inst == inst) & (S.method == m)]
            sym = {"focp": "s", "focp_sh": "s", "margin": "m"}.get(m, r"\alpha")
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
        pat = (f"posterior_reactor_{inst.split('_')[1]}_r*.json" if inst.startswith("reactor")
               else f"posterior_{inst}_r*.json")
        for p in glob.glob(f"{D}/{pat}"):
            r = J(p)
            for x in r["rows"]:
                rows.append(dict(inst=inst, k=r["redraw"], kind=x["kind"], p=x["param"], v=x["v"],
                                 level=x.get("level"), clean_ok=bool(x["clean_ok"]), truth_ok=bool(x["truth_ok"])))
    return pd.DataFrame(rows)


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
                t_all = ordered(S, inst, mm, rule=False)
                t_all = t_all[t_all[ref].notna()]
                if t_all.empty:
                    continue
                t_ok = t_all[t_all.passes]
                xs, ys = t_ok[ref].values, t_ok.cost.values
                keep = (xs >= 0.5)
                ax.plot(xs[keep], ys[keep], color=COL[m], lw=1.2, zorder=2)
                ax.scatter(xs[keep], ys[keep], s=20, marker=MRK[m], color=COL[m], edgecolor="white", linewidth=0.6,
                           zorder=3, label=NAME[m] if (i == 0 and j == 0) else None)
                bad = t_all[~t_all.passes]
                bad = bad[bad[ref] >= 0.5]
                ax.scatter(bad[ref], bad.cost, s=20, marker=MRK[m], facecolor="white", edgecolor=COL[m],
                           linewidth=0.8, zorder=3)
                ymax = max(ymax, np.nanmax(np.r_[ys[keep], bad.cost.values, 0]))
                if m == "focp":
                    x1 = t_all[np.isclose(t_all.p, 1.0)]
                    ax.scatter(x1[ref], x1.cost, s=70, marker="o", facecolor="none", edgecolor=INK, linewidth=1.0,
                               zorder=4, label="FO-CP as prescribed" if (i == 0 and j == 0) else None)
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
    fig, axes = plt.subplots(1, len(INSTS), figsize=(6.5, 1.9), sharey=True, constrained_layout=True)
    for ax, inst in zip(axes, INSTS):
        _style(ax)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=(0, (2, 2)))
        for est, col, mk, lab in (("level", "#257de0", "o", "certified level $G(\\hat r(x^\\star))$"),
                                  ("v", "#f47230", "s", "fresh-retrain estimate")):
            c = C[(C.inst == inst) & (C.est == est) & (C.n >= 20)]
            ax.plot(c["mean"], c.obs_clean, color=col, lw=1.2, zorder=2)
            ax.scatter(c["mean"], c.obs_clean, s=14, marker=mk, color=col, edgecolor="white", linewidth=0.5,
                       zorder=3, label=lab if inst == INSTS[0] else None)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(LABEL[inst], fontsize=7, color=INK)
        ax.set_xlabel("stated level", fontsize=7, color=INK)
    axes[0].set_ylabel("observed violation\n(clean-label model)", fontsize=7, color=INK)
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
    table_equal(E, f"{OUT_T}/equal.tex")
    table_compute(S, df, f"{OUT_T}/compute.tex")
    Rd = radii()
    Pd = posterior()
    C = calib(Pd)
    print(C.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    # certified level at FO-CP's prescribed decisions
    fo = Pd[Pd.kind.isin(["focp", "focpsb60c"]) & np.isclose(Pd.p.astype(float), 1.0)]
    lev = fo.groupby("inst").agg(level=("level", "mean"), v=("v", "mean"),
                                 obs_clean=("clean_ok", lambda s: 1 - s.mean())).reset_index()
    print(lev.to_string(index=False))
    nums = {"settings": S.to_dict(orient="records"), "equal": E.to_dict(orient="records"),
            "radii": {k: {kk: (dict(median=float(np.median(v)), lo=float(np.min(v)), hi=float(np.max(v)), n=len(v))
                               if len(v) else None) for kk, v in d.items()} for k, d in Rd.items()},
            "calibration": C.to_dict(orient="records"), "level_at_focp": lev.to_dict(orient="records"),
            "budget_reruns": df[df.get("rerun", pd.Series(False, index=df.index)).fillna(False).astype(bool)][
                ["inst", "k", "method", "p", "truth", "clean", "cost", "time", "conv"]].to_dict(orient="records")}
    json.dump(nums, open("paper/numbers.json", "w"), indent=1, default=float)
    print(json.dumps(nums["radii"], indent=1))
    if not args.no_figures:
        fig_frontiers(S, f"{OUT_F}/frontiers.pdf")
        fig_calib(C, f"{OUT_F}/calibration.pdf")


if __name__ == "__main__":
    main()
