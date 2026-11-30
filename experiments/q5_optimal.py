"""Q5's time-limit rule (agreed with JS 2026-11-30): a method's setting enters a
final table only where at least 95% of its runs are PROVED optimal (Gurobi status
2; a proved-infeasible run, status 3, counts as finished), at the stated limit.
Incumbents of unfinished runs are counted separately. This lists, per instance,
method and setting: runs, fraction proved optimal / infeasible / unfinished, the
limit, and whether the setting passes. FO-CP's row is its last master solve; the
loop's earlier masters are listed as the fraction of iterations solved to
optimality. Read-only.

    python experiments/q5_optimal.py
"""
import glob
import json
from collections import defaultdict

import numpy as np

D = "results/paper_a/prelim"
PASS = 0.95
rows = defaultdict(list)      # (instance, method, param, limit) -> statuses

for arm in ("net", "ode"):
    for p in glob.glob(f"{D}/f2base_{arm}_r*_a1.json"):
        for x in json.load(open(p))["rows"]:
            rows[(f"reactor {arm}", x["kind"], x["param"], 120)].append(x["status"])
    for p in glob.glob(f"{D}/f2wrap_{arm}_r*_a1_tl3600.json"):
        for x in json.load(open(p))["rows"]:
            rows[(f"reactor {arm}", "wrapper", x["param"], 3600)].append(x["status"])
    for s in ("0.5", "0.75", "1"):
        for p in glob.glob(f"{D}/f2_{arm}_r*_a1_s{s}.json"):
            it = json.load(open(p))["variants"]["multi"]["iters"]
            rows[(f"reactor {arm}", "focp (last master)", float(s), 120)].append(it[-1].get("master_status", -1))
            rows[(f"reactor {arm}", "focp (all masters)", float(s), 120)].extend(i.get("master_status", -1) for i in it)

for p in glob.glob(f"{D}/wfp_focp_r*_10x5_a3.json") + glob.glob(f"{D}/wfp_focp_r*_10x5_a3_s*.json"):
    s = p.rsplit("_s", 1)[1][:-5] if "_a3_s" in p else "1"
    if s == "h":          # the estimated-sigma runs (_sh) are not a setting
        continue
    run = next(iter(json.load(open(p))["runs"].values()))
    for x in run["rows"]:
        if x["kind"] == "focp":
            rows[("wfp", "focp (last master)", float(s), 120)].append(x["status"])
        elif s == "1":
            rows[("wfp", x["kind"], x["param"], 120)].append(x["status"])
for p in glob.glob(f"{D}/wfp_conf1_r*_10x5_a3.json"):
    for x in next(iter(json.load(open(p))["runs"].values()))["rows"]:
        rows[("wfp", x["kind"], x["param"], 120)].append(x["status"])
for p in glob.glob(f"{D}/wfp_wrap_r*_10x5_a3_tl3600*.json"):
    P = "P50" if p.endswith("_P50.json") else "P20"
    for x in next(iter(json.load(open(p))["runs"].values()))["rows"]:
        rows[("wfp", f"wrapper {P}", x["param"], 3600)].append(x["status"])

print("instance | method | param | limit s | runs | optimal | infeasible | unfinished | passes")
fails = []
for key in sorted(rows, key=lambda k: (k[0], k[1], k[2])):
    st = np.array(rows[key])
    opt, inf = np.mean(st == 2), np.mean(np.isin(st, (3, 4)))
    ok = opt + inf >= PASS
    print(f"{key[0]} | {key[1]} | {key[2]:g} | {key[3]} | {len(st)} | {opt:.2f} | {inf:.2f} | {1 - opt - inf:.2f} | "
          f"{'yes' if ok else 'NO'}")
    if not ok:
        fails.append(key)
print(f"\n{len(fails)} of {len(rows)} settings fail the rule:")
for f in fails:
    print("  ", f)
