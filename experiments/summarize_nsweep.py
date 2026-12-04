"""Training-size sweep (experiments/probe_nsweep.py; JS, 2026-12-04): per instance and
n, the nominal's failure, FO-CP at its prescribed radius, the conformal methods and the
wrapper, and the cost at 0.9 truth feasibility for FO-CP and the constant margin. The
base n comes from the paper's own runs (paper_results.load_all, read-only), so each
instance has three n. The sweep's runs are read with paper_results' own loaders,
pointed at the sweep's files; the conventions (feasibility, cost unit, the time-limit
rule, interpolation) are paper_results'.

FO-CP protocol (JS, 2026-12-04: one protocol for every FO-CP decision): 1 hour on 6
cores, 60-s intermediate masters, MIP start, no round cap, certified-best fallback: the
rows focpsb60c (WFP: files _sb60), method "focp" here, at every n where they exist.
Every earlier FO-CP row is method "focp_old" and enters only where the protocol rows
are missing at the base n (until its protocol reruns land: fewer than 95 redraws),
flagged in the table and recorded in the "protocol" field of the json. At the sweep's n
only the protocol rows count (the legacy loop's rows are never read).

Writes paper/tables/nsweep.tex and paper/numbers_nsweep.json.

    python experiments/summarize_nsweep.py
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_results as PR  # noqa: E402

N_SWEEP = {"wfp": [1250, 5000], "grid": [150, 600]}
N_BASE = {"wfp": 2500, "grid": 300}
LIMIT, THREADS = 3600, 6


def check_stamps(paths):
    """Every sweep row ran at the 1-hour limit on 6 cores (probe_nsweep.stamp)."""
    bad = 0
    for p in paths:
        d = json.load(open(p))
        recs = [d] if "rows" in d else list(d.get("runs", {}).values())
        for r in recs:
            for row in r.get("rows", []):
                bad += row.get("mip_limit") != LIMIT or row.get("grb_threads") != THREADS
    return bad


def wfp_protocol(D, n):
    """FO-CP under the uniform protocol on WFP: row focpsb60c of the _sb60 files
    (s = 1: wfp_focp_r<k>_<tag>_sb60.json; s < 1: ..._s<s>_sb60.json), judged as
    paper_results.load_wfp judges FO-CP (cost against the redraw's nominal)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(D, "wfp_focp_r*_10x5_a3*_sb60.json"))):
        m = re.fullmatch(r"wfp_focp_r(\d+)_10x5_a3(?:_s([0-9.]+))?_sb60\.json", os.path.basename(p))
        if not m:
            continue                      # _e0.05, _sh: other settings
        k, s = int(m.group(1)), float(m.group(2) or 1.0)
        bp = os.path.join(D, f"wfp_focp_r{k}_10x5_a3.json")
        if not os.path.exists(bp):
            continue
        b = json.load(open(bp))
        nom = {(x["kind"], x["param"]): x for x in b["runs"][str(k)]["rows"]}.get(("nominal", 0.0))
        g = {(x["kind"], x["param"]): x for x in json.load(open(p))["runs"][str(k)]["rows"]}
        x = g.get(("focpsb60c", 1.0))
        if nom is None or x is None:
            continue
        T, ok = b["T"], x.get("obj") is not None and x.get("obj") == x.get("obj")
        rows.append(dict(inst="wfp", k=k, method="focp", p=s, presc=ok, truth=bool(ok and x["truth"] >= T),
                         clean=bool(ok and x["clean"] >= T - 1e-9),
                         cost=100 * (x["obj"] - nom["obj"]) / nom["obj"] if ok else np.nan,
                         status=x.get("status"), time=x.get("time_s"), conv=bool(x.get("converged")),
                         R=x.get("R"), limit=LIMIT, threads=int(x.get("grb_threads") or THREADS), n_train=n))
    return rows


def grid_protocol(name, n):
    """Rows focpsb60c of multi_<name>_k*.json as method focp (paper_results.load_multi)."""
    keep = PR.MULTI_KIND.get(name)
    PR.MULTI_KIND[name] = {"focpsb60c": "focp"}
    try:
        return [dict(r, inst="grid", n_train=n) for r in PR.load_multi(name) if r["method"] == "focp"]
    finally:
        if keep is None:
            del PR.MULTI_KIND[name]
        else:
            PR.MULTI_KIND[name] = keep


def load_sweep():
    rows, bad, nfiles = [], 0, 0
    D0 = PR.D
    try:
        for n in N_SWEEP["wfp"]:
            PR.D = os.path.join(D0, f"nsweep_wfp_n{n}")
            fs = glob.glob(os.path.join(PR.D, "wfp_*_r*.json"))
            nfiles += len(fs)
            bad += check_stamps(fs)
            for r in PR.load_wfp():      # its FO-CP rows are the legacy loop's: kept out of the table
                rows.append(dict(r, n_train=n, limit=LIMIT, threads=THREADS,
                                 method="focp_legacy" if r["method"] == "focp" else r["method"]))
            rows += wfp_protocol(PR.D, n)
        PR.D = D0
        for n in N_SWEEP["grid"]:
            name = f"grid_n{n}"
            fs = glob.glob(os.path.join(D0, f"multi_{name}_k[0-9][0-9][0-9].json"))
            nfiles += len(fs)
            bad += check_stamps(fs)
            PR.MULTI_KIND[name] = {}          # every row but FO-CP's
            rows += [dict(r, inst="grid", n_train=n) for r in PR.load_multi(name)]
            del PR.MULTI_KIND[name]
            rows += grid_protocol(name, n)
    finally:
        PR.D = D0
    return pd.DataFrame(rows), bad, nfiles


def radius(df, inst, n, method="focp"):
    t = df[(df.inst == inst) & (df.n_train == n) & (df.method == method) & np.isclose(df.p, 1.0)]
    R = t.R.dropna().astype(float)
    return (float(R.median()), float(R.quantile(0.1)), float(R.quantile(0.9))) if len(R) else (np.nan,) * 3


def cost_at(S, inst, m, lvl=0.9):
    """Cost at truth feasibility lvl by interpolation along m's own settings (the
    time-limit rule applied); '<=' when the loosest setting already reaches it."""
    t = PR.ordered(S, inst, m)
    if t.empty:
        return None, ""
    c = PR.interp(t, "truth", lvl)
    if c is None:
        return None, "never"
    return c, ("<=" if t.truth.values[0] >= lvl else "")


def main():
    base = PR.load_all()
    base = base[base.inst.isin(["wfp", "grid"])].assign(n_train=lambda d: d.inst.map(N_BASE))
    sw, bad, nfiles = load_sweep()
    base.loc[base.method == "focp", "method"] = "focp_old"      # the base n's pre-protocol FO-CP rows
    df = pd.concat([base, sw[sw.method != "focp_legacy"]], ignore_index=True)
    proto = pd.DataFrame(wfp_protocol(PR.D, N_BASE["wfp"]) + grid_protocol("grid", N_BASE["grid"]))
    df = pd.concat([df, proto], ignore_index=True)
    # FO-CP per (instance, n, s): the protocol rows where they cover >= 95 redraws, else the
    # old rows (flagged); the sweep's scales at every n (the base grid also ran 0.25, 0.35)
    used, parts = {}, [df[~df.method.isin(["focp", "focp_old"])]]
    for (inst, n), d in df[df.method.isin(["focp", "focp_old"])].groupby(["inst", "n_train"]):
        for s_ in (0.5, 0.75, 1.0):
            new = d[(d.method == "focp") & np.isclose(d.p, s_)]
            old = d[(d.method == "focp_old") & np.isclose(d.p, s_)]
            # the sweep's n: protocol rows only; the base n: old rows until the protocol rerun lands
            pick = new if (new.k.nunique() >= 95 or n != N_BASE[inst]) else old.assign(method="focp")
            used[(inst, int(n), s_)] = ("protocol (focpsb60c)" if pick is new else
                                        f"pre-protocol (protocol rows on {new.k.nunique()} redraws)")
            parts.append(pick)
    df = pd.concat(parts, ignore_index=True)
    out, L = [], []
    for inst in ("wfp", "grid"):
        for n in sorted(df[df.inst == inst].n_train.unique()):
            d = df[(df.inst == inst) & (df.n_train == n)]
            S = PR.settings(d)

            def get(m, p):
                t = S[(S.method == m) & np.isclose(S.p, p)]
                return t.iloc[0].to_dict() if len(t) else None
            rec = {"inst": inst, "n": int(n), "base": bool(n == N_BASE[inst]),
                   "redraws": int(d[d.method == "nominal"].k.nunique())}
            for key, (m, p) in {"nominal": ("nominal", 0.0), "focp": ("focp", 1.0),
                                "conformal1": ("conformal1", 0.1),
                                "conformal2": ("conformal2", 0.1), "cmicl2": ("cmicl2", 0.1),
                                "cmicl1": ("cmicl1", 0.1), "cmicl2s": ("cmicl2s", 0.1),
                                "wrapper": ("wrapper", 0.0)}.items():
                g = get(m, p)
                if g is not None:
                    rec[key] = {k_: g[k_] for k_ in ("n", "presc", "truth", "truth_se", "clean", "clean_se", "cost",
                                                     "cost_se", "opt", "passes", "time_med", "limit", "threads")}
            rec["R_median"], rec["R_p10"], rec["R_p90"] = radius(d, inst, n)
            rec["protocol"] = {f"focp_s{s_:g}": used.get((inst, int(n), s_)) for s_ in (0.5, 0.75, 1.0)}
            rec["protocol"]["focp_limit_threads"] = [d[d.method == "focp"]["limit"].max(),
                                                     d[d.method == "focp"]["threads"].max()]
            for m in ("focp", "margin"):
                c, fl = cost_at(S, inst, m)
                rec[f"cost90_{m}"], rec[f"cost90_{m}_flag"] = c, fl
            # the frontier points behind the interpolation
            rec["frontier"] = {m: S[S.method == m].sort_values("p")[["p", "truth", "cost", "opt"]].to_dict(orient="records")
                               for m in ("focp", "margin")}
            out.append(rec)
    nums = {"note": "training-size sweep (probe_nsweep.py); base n from paper_results.load_all",
            "rows_off_budget": int(bad), "sweep_files": int(nfiles), "by_n": out}
    json.dump(nums, open("paper/numbers_nsweep.json", "w"), indent=1, default=float)

    def cell(r, key, field="truth", d=2):
        x = r.get(key)
        if x is None or x.get(field) is None or (isinstance(x[field], float) and np.isnan(x[field])):
            return "--"
        v = PR.f2(x[field], d)
        return v + ("$^\\dagger$" if field == "truth" and not x.get("passes", True) else "")

    def c90(r, m):
        c, fl = r[f"cost90_{m}"], r[f"cost90_{m}_flag"]
        return "never" if fl == "never" else ("--" if c is None else ("$\\le$" if fl == "<=" else "") + f"{c:.1f}")
    def pre(r, scales):     # double dagger: FO-CP from pre-protocol rows at any of these scales
        return "$^\\ddagger$" if any(not str(r["protocol"].get(f"focp_s{s_:g}")).startswith("protocol")
                                     for s_ in scales) else ""
    L = ["\\begin{tabular}{@{}lrcccccccccccc@{}}", "\\toprule",
         " & & Nominal & \\multicolumn{5}{c}{FO-CP, radius (c)} & \\multicolumn{2}{c}{Split conformal}"
         " & \\multicolumn{2}{c}{C-MICL} & \\multicolumn{2}{c}{Cost at 0.9} \\\\",
         "\\cmidrule(lr){3-3}\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\\cmidrule(l){13-14}",
         "Instance & $n$ & Truth & Truth & Clean & Cost & Optimal & $R$ & Truth & Cost & Truth & Cost"
         " & FO-CP & Margin \\\\", "\\midrule"]
    for i, r in enumerate(out):
        lab = PR.LABEL[r["inst"]] if (i == 0 or out[i - 1]["inst"] != r["inst"]) else ""
        if lab and i:
            L.append("\\midrule")
        L.append(f"{lab} & {r['n']:,}{'*' if r['base'] else ''} & {cell(r, 'nominal')} & {cell(r, 'focp')}{pre(r, [1.0])} & "
                 f"{cell(r, 'focp', 'clean')} & {cell(r, 'focp', 'cost', 1)} & {cell(r, 'focp', 'opt')} & "
                 f"{PR.f2(r['R_median'], 1)} & {cell(r, 'conformal1')} & {cell(r, 'conformal1', 'cost', 1)} & "
                 f"{cell(r, 'cmicl2')} & {cell(r, 'cmicl2', 'cost', 1)} & {c90(r, 'focp')}{pre(r, [0.5, 0.75, 1.0])} & {c90(r, 'margin')} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs("paper/tables", exist_ok=True)
    open("paper/tables/nsweep.tex", "w").write("\n".join(L) + "\n")
    # console summary, wrapper and the grid's extra rows included
    for r in out:
        f = lambda k, fld="truth": PR.f2((r.get(k) or {}).get(fld), 2)
        print(f"{r['inst']:4s} n={r['n']:5d} ({r['redraws']} redraws): nominal {f('nominal')} | FO-CP truth {f('focp')} "
              f"clean {f('focp', 'clean')} cost {f('focp', 'cost')} opt {f('focp', 'opt')} R {r['R_median']:.2f} "
              f"[{r['R_p10']:.2f}, {r['R_p90']:.2f}] | "
              f"conf1 {f('conformal1')} / {f('conformal1', 'cost')} | cmicl2 {f('cmicl2')} / {f('cmicl2', 'cost')} "
              f"presc {f('cmicl2', 'presc')} | cmicl2s {f('cmicl2s')} / {f('cmicl2s', 'cost')} presc {f('cmicl2s', 'presc')} | "
              f"wrapper {f('wrapper')} / {f('wrapper', 'cost')} | cost@0.9 FO-CP {c90(r, 'focp')} margin {c90(r, 'margin')}")
    print(f"sweep files {nfiles}; rows not at {LIMIT} s / {THREADS} cores: {bad}")


if __name__ == "__main__":
    main()
