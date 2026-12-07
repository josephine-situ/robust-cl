"""Compute-matching audit (2026-12-04): which reported solves could the protocol
have bound below the 1-hour, 6-core budget per decision?

Single solves (nominal, margin, conformal, C-MICL, wrapper): the solve stopped at
its time limit (Gurobi status 9) and ran with a limit under 3,600 s or on fewer
than 6 cores. FO-CP loops (R4's test): a master stopped at its limit, the loop
reached the 20-round cap without converging, or it ran over 3,600 s, unless the
run already has a budget rerun (_b). Prints one line per finding and a summary
by (instance, method); --json writes the list for the rerun scripts.

    python experiments/audit_limits.py [--json results/paper_a/prelim/audit_limits.json]
"""
import argparse
import glob
import json
import os
import re
from collections import Counter

D = "results/paper_a/prelim"
TL = 9


def J(p):
    return json.load(open(p))


def rid(p):
    return int(re.search(r"_r(\d+)", os.path.basename(p)).group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = []

    def hit(inst, method, k, param, src, why, **kw):
        out.append(dict(inst=inst, method=method, k=k, param=param, src=os.path.basename(src), why=why, **kw))

    def loop_test(iters, converged, statuses, wall):
        why = []
        if any(s == TL for s in statuses):
            why.append("master at limit")
        if not converged and len(iters) >= 20:
            why.append("20-round cap")
        if wall > 3600:
            why.append("over the hour")
        return ", ".join(why)

    # ---- reactor (both arms)
    for arm in ("ode", "net"):
        inst = f"reactor_{arm}"
        for p in sorted(glob.glob(f"{D}/f2base_{arm}_r*_a1.json")):
            k = rid(p)
            for x in J(p)["rows"]:
                if x["kind"] in ("nominal", "margin", "conformal", "cmicl") and x["status"] == TL \
                        and x.get("mip_limit", 120) < 3600:
                    hit(inst, x["kind"], k, x["param"], p, "single solve at 120 s, 1 core")
        for p in sorted(glob.glob(f"{D}/f2conf1_{arm}_r*_a1.json")):
            k = rid(p)
            for x in J(p)["rows"]:
                if x["status"] == TL and x.get("mip_limit", 120) < 3600:
                    hit(inst, x["kind"], k, x["param"], p, "single solve at 120 s, 1 core")
        for p in sorted(glob.glob(f"{D}/f2wrap_{arm}_r*_a1_tl3600*.json")):
            if p.endswith("_fits.npz"):
                continue
            w, k = J(p), rid(p)
            for x in w["rows"]:
                thr = x.get("threads", w.get("grb_threads") or 1)
                if x["status"] == TL and thr < 6:
                    hit(inst, "wrapper", k, x["param"], p, f"3600 s on {thr} core(s)", P=w.get("P", 20))
        files = [p for p in sorted(glob.glob(f"{D}/f2_{arm}_r*_a1_s*.json"))
                 if re.search(r"_a1_s[0-9.]+\.json$", p)] + sorted(glob.glob(f"{D}/f2_{arm}_r*_a1_sh_gpu.json"))
        for p in files:
            g = J(p)
            v = g["variants"].get("multi")
            if not v or "final" not in v:
                continue
            b = p.replace("_sh_gpu.json", "_sh_b.json") if "_sh_gpu" in p else p.replace(".json", "_b.json")
            if os.path.exists(b) and J(b)["variants"].get("multi", {}).get("done"):
                continue
            it = v["iters"]
            wall = sum(i.get("master_s", 0) + i.get("sep_s", 0) for i in it)
            why = loop_test(it, bool(v.get("converged")), [i.get("master_status") for i in it], wall)
            if why:
                m = "focp_sh" if "_sh" in p else "focp"
                s = re.search(r"_s([0-9.]+)\.json", p)
                hit(inst, m, rid(p), float(s.group(1)) if s else 1.0, p, why)

    # ---- WFP
    TAG = "10x5_a3"
    for p in sorted(glob.glob(f"{D}/wfp_focp_r*_{TAG}.json")):
        k = rid(p)
        for x in J(p)["runs"][str(k)]["rows"]:
            if x["kind"] in ("nominal", "margin") and x.get("status") == TL and x.get("mip_limit", 120) < 3600:
                hit("wfp", x["kind"], k, x["param"], p, "single solve at 120 s, 1 core")
    for p in sorted(glob.glob(f"{D}/wfp_conf1_r*_{TAG}.json")):
        k = rid(p)
        for x in J(p)["runs"][str(k)]["rows"]:
            if x.get("status") == TL and x.get("mip_limit", 120) < 3600:
                hit("wfp", x["kind"], k, x["param"], p, "single solve at 120 s, 1 core")
    for p in sorted(glob.glob(f"{D}/wfp_wrap_r*_{TAG}_tl3600*.json")):
        w, k = J(p), rid(p)
        for x in w["runs"][str(k)]["rows"]:
            thr = x.get("threads", 1)
            if x.get("status") == TL and thr < 6:
                hit("wfp", "wrapper", k, x["param"], p, f"3600 s on {thr} core(s)", P=w.get("P", 20))
    for p in sorted(glob.glob(f"{D}/wfp_focp_r*_{TAG}*.json")):
        b = os.path.basename(p)
        if b.endswith("_b.json") or "_gap" in b or "_cuts" in b:
            continue
        scaled = re.search(r"_s[0-9.]+\.json$", b) or b.endswith("_sh.json")
        bb = p.replace(".json", "_b.json") if scaled else p.replace(".json", "_s1_b.json")
        if os.path.exists(bb):
            continue
        k = rid(p)
        r = J(p)["runs"][str(k)]
        x = next((x for x in r["rows"] if x["kind"] == "focp"), None)
        if x is None:
            continue
        it = r.get("loop", {}).get("iters", [])
        wall = it[-1].get("wall", sum(i.get("master_s", 0) + i.get("sep_s", 0) for i in it)) if it else 0
        why = loop_test(it, bool(x.get("converged")), [i.get("status") for i in it], wall)
        if why:
            s = re.search(r"_s([0-9.]+)\.json", b)
            hit("wfp", "focp_sh" if b.endswith("_sh.json") else "focp", k, float(s.group(1)) if s else 1.0, p, why)

    # ---- grid (single-problem baselines at 300 s, 1 core; FO-CP and the wrapper on 1 core)
    for p in sorted(glob.glob(f"{D}/multi_grid_k???.json")):
        r = J(p)
        k = r["redraw"]
        for x in r["rows"]:
            kind = x["kind"]
            lim = x.get("mip_limit")
            thr = x.get("threads", 6 if lim == 3600 and kind.startswith("cmicl") else 1)
            if x.get("status") != TL:
                continue
            if kind.startswith("cmicl") and lim == 3600:
                continue                         # rerun under the budget (job 31528557)
            if kind in ("focp", "focp_sh") and x.get("master_statuses"):
                continue                         # handled below
            if thr < 6 or (lim or 3600) < 3600:
                hit("grid", kind, k, x.get("param"), p, f"limit {lim or 'default'} on {thr} core(s)")
        for x in r["rows"]:
            if x["kind"] in ("focp", "focp_sh") and x.get("master_statuses"):
                if any(s == TL for s in x["master_statuses"]):
                    hit("grid", x["kind"], k, x.get("param"), p, "FO-CP master at limit (1 core)")

    for f in out:
        print(f"{f['inst']:12s} {f['method']:10s} r{f['k']:<3d} {str(f['param']):6s} {f['why']}  [{f['src']}]")
    print()
    for (i, m), n in sorted(Counter((f["inst"], f["method"]) for f in out).items()):
        print(f"{i:12s} {m:10s} {n}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
