"""F2 frontier: cost (% of the objective range over each run's nominal) at which FO-CP
(radius grid, f2_*_s<scale>.json), the constant margin, split conformal and C-MICL
(f2base_*.json) and the wrapper at 3,600 s
(f2wrap_*_tl3600.json) reach a feasibility level against the clean-label model or the truth,
by linear interpolation along each method's parameter. The parameter is read with the
oracle for EVERY method (the "at equal feasibility" device of the outline), and the
run time and convergence of each FO-CP radius. Read-only.

    python experiments/frontier_f2.py
"""
import json, glob, os, re, numpy as np, pandas as pd
D = "results/paper_a/prelim"
def interp(t, ref, lvl):
    t = t.sort_values("p")
    v, c, p = t[ref].values, t.cost.values, t.p.values
    if (v >= lvl).sum() == 0: return None
    i = int(np.argmax(v >= lvl))
    if i == 0: return c[0], p[0]
    w = (lvl - v[i-1]) / (v[i] - v[i-1])
    return c[i-1] + w * (c[i] - c[i-1]), p[i-1] + w * (p[i] - p[i-1])
for arm in ("net", "ode"):
    rows = []
    for p in glob.glob(f"{D}/f2base_{arm}_r*_a1.json"):
        r = json.load(open(p)); k = r["redraw"]
        nom = next(x for x in r["rows"] if x["kind"] == "nominal")["obj"]
        for x in r["rows"]:
            if x["kind"] in ("margin", "conformal", "cmicl") and x.get("obj") == x.get("obj"):
                rows.append((x["kind"], x["param"], x["clean"] >= 50 - 1e-6, x["truth"] >= 50, 100 * (x["obj"] - nom) / r["obj_range"]))
        wq = f"{D}/f2wrap_{arm}_r{k}_a1_tl3600.json"     # W1: the wrapper at 3,600 s (job 31000623)
        if os.path.exists(wq):
            for x in json.load(open(wq))["rows"]:
                if x.get("obj") == x.get("obj"):
                    rows.append(("wrapper", x["param"], x["clean"] >= 50 - 1e-6, x["truth"] >= 50,
                                 100 * (x["obj"] - nom) / r["obj_range"]))
        for q in glob.glob(f"{D}/f2_{arm}_r{k}_a1_s*.json"):
            mt = re.search(r"_s([0-9.]+)(_gap)?\.json$", q)      # radius grid only (not _sh_gpu etc.)
            if not mt:
                continue
            g = json.load(open(q)); v = g["variants"]["multi"]
            if "final" not in v:
                continue
            f = v["final"]       # focp_gap: s x the gap-aware radius (2026-12-02)
            rows.append(("focp_gap" if mt.group(2) else "focp", g["r_scale"], f["clean"] >= 50, f["truth"] >= 50,
                         100 * (f["obj"] - g["nominal"]["obj"]) / g["obj_range"]))
    df = pd.DataFrame(rows, columns=["k", "p", "c", "t", "cost"]).groupby(["k", "p"]).mean().reset_index()
    print(f"== arm {arm}")
    for ref in ("c", "t"):
        for lvl in (0.9, 0.95):
            out = []
            for k in ("focp", "focp_gap", "margin", "conformal", "cmicl", "wrapper"):
                t = df[df.k == k]
                if k in ("conformal", "cmicl", "wrapper"): t = t.assign(p=-t.p)  # smaller alpha / a = more conservative
                r = interp(t, ref, lvl)
                out.append(f"{k} " + (f"{r[0]:.2f}% (param {abs(r[1]):.3g})" if r else "never"))
            print(f"  vs {'clean' if ref=='c' else 'truth'} at {lvl}: " + "; ".join(out))
    # convergence and time per scale
    for s, gs in [(s, gs) for gs in ("", "_gap") for s in (0.5, 0.75, 1.0)]:
        its, conv, wall, att = [], 0, [], 0
        fs = [q for q in glob.glob(f"{D}/f2_{arm}_r*_a1_s{s:g}{gs}.json")
              if json.load(open(q))["variants"].get("multi", {}).get("done")]
        if not fs:
            continue
        for q in fs:
            v = json.load(open(q))["variants"]["multi"]
            its.append(len(v["iters"])); conv += v["converged"]
            wall.append(sum(i["master_s"] + i["sep_s"] for i in v["iters"]) + v["attack"]["time_s"])
            att += v["attack"]["worst"] < 50
        print(f"  s={s}{gs}: n {len(fs)}, converged {conv}, iters mean {np.mean(its):.1f}, run median {np.median(wall)/60:.0f} min (max {max(wall)/60:.0f}), attack flags {att}")
