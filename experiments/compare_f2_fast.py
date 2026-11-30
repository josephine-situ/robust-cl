"""Paired check of the FO-CP speed-ups S1 + S2 (paper_plan.md, "Speed-ups"):
f2_<arm>_r<k>_a1_fast.json (6 parallel starts, closed-form L_theta_y, job
30997446) against the stored F2 run f2_<arm>_r<k>_a1_s1.json (serial, autograd; the
frontier run at s = 1, made on the stored theta0. The original f2_*.json of
some redraws used a different theta0: pilot redraws 0-9 and requeued tasks),
same theta0, radius and cost vector. Per arm: feasibility against the
clean-label model and the truth, cost over nominal (% of the objective range),
iterations, loop wall time (master + separation), and the per-redraw objective
difference. Read-only.

    python experiments/compare_f2_fast.py [--new _fast] [--ref _s1]
    python experiments/compare_f2_fast.py --new _gpu --ref _fast    # GPU test
"""
import argparse
import glob
import json

import numpy as np

D = "results/paper_a/prelim"
ap = argparse.ArgumentParser()
ap.add_argument("--new", default="_fast")
ap.add_argument("--ref", default="_s1")
args = ap.parse_args()
for arm in ("net", "ode"):
    rows = []
    for p in sorted(glob.glob(f"{D}/f2_{arm}_r*_a1{args.new}.json")):
        fast = json.load(open(p))
        k = fast["redraw"]
        old = json.load(open(f"{D}/f2_{arm}_r{k}_a1{args.ref}.json"))   # _s1: s = 1 on the stored theta0 (frontier jobs)
        if not fast["variants"].get("multi", {}).get("done"):
            continue
        same_R = abs(fast["R"] - old["R"]) < 1e-12
        out = []
        for g in (old, fast):
            v = g["variants"]["multi"]
            f = v["final"]
            out.append({"clean": f["clean"] >= 50, "truth": f["truth"] >= 50,
                        "cost": 100 * (f["obj"] - g["nominal"]["obj"]) / g["obj_range"],
                        "iters": len(v["iters"]), "conv": v["converged"],
                        "loop_s": sum(i["master_s"] + i["sep_s"] for i in v["iters"]),
                        "sep_s": sum(i["sep_s"] for i in v["iters"]), "obj": f["obj"]})
        rows.append((k, same_R, abs(fast["nominal"]["obj"] - old["nominal"]["obj"]) < 1e-9, *out))
    if not rows:
        continue
    n = len(rows)
    print(f"== arm {arm}: {n} paired redraws; same R in {sum(r[1] for r in rows)}, "
          f"same nominal in {sum(r[2] for r in rows)}")
    for j, lab in ((3, f"reference {args.ref}"), (4, f"new {args.new}")):
        c = np.array([r[j]["clean"] for r in rows]); t = np.array([r[j]["truth"] for r in rows])
        cost = np.array([r[j]["cost"] for r in rows]); it = [r[j]["iters"] for r in rows]
        loop = np.array([r[j]["loop_s"] for r in rows])
        print(f"  {lab}: clean {c.mean():.2f}, truth {t.mean():.2f}, cost {cost.mean():.2f}% "
              f"(se {cost.std() / np.sqrt(n):.2f}), iters {np.mean(it):.1f}, converged "
              f"{sum(r[j]['conv'] for r in rows)}/{n}, loop median {np.median(loop) / 60:.1f} min "
              f"(max {loop.max() / 60:.1f})")
    d = np.array([r[4]["cost"] - r[3]["cost"] for r in rows])
    ratio = np.array([r[3]["loop_s"] / r[4]["loop_s"] for r in rows])
    agree = sum(r[3]["clean"] == r[4]["clean"] and r[3]["truth"] == r[4]["truth"] for r in rows)
    ident = sum(abs(r[3]["obj"] - r[4]["obj"]) < 1e-6 for r in rows)
    print(f"  paired: cost difference mean {d.mean():+.2f} points (sd {d.std():.2f}); same decision "
          f"(objective within 1e-6) in {ident}/{n}; same feasibility verdicts in {agree}/{n}; "
          f"loop speed-up median {np.median(ratio):.1f}x (range {ratio.min():.1f} to {ratio.max():.1f})")
