"""W1 under shorter time limits (open question Q5): from each reactor wrapper
solve's incumbent log (f2wrap_*_tl3600.json; entries [t, obj, bound, clean,
truth]) the incumbent a run would have returned at a limit L in {120, 600,
3600} s, its feasibility against the clean-label model and the truth, the
fraction of runs with any incumbent by L (solved) and proved optimal by L.
The pilot's redraws 0-9 (job 30996628) logged no judgements, so they count
only where the final solution came before L. Read-only.

    python experiments/wrap_limits.py
"""
import glob
import json

import numpy as np

D = "results/paper_a/prelim"
LIMITS = [120, 600, 3600]
for arm in ("net", "ode"):
    print(f"== arm {arm}")
    for a in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        out = []
        for L in LIMITS:
            solved, opt, cl, tr, n = 0, 0, [], [], 0
            for p in glob.glob(f"{D}/f2wrap_{arm}_r*_a1_tl3600.json"):
                x = next(r for r in json.load(open(p))["rows"] if r["param"] == a)
                inc = [e for e in x["incumbents"] if e[0] <= L]
                done = x["status"] == 2 and x["time_s"] <= L
                if done:
                    c, t = x["clean"] >= 50 - 1e-6, x["truth"] >= 50
                elif inc and len(inc[-1]) == 5:
                    c, t = inc[-1][3] >= 50 - 1e-6, inc[-1][4] >= 50
                elif inc:
                    continue                      # pilot run, unjudged incumbent
                else:
                    n += 1
                    continue                      # nothing by L
                n += 1
                solved += 1
                opt += done
                cl.append(c); tr.append(t)
            out.append(f"{L:>4} s: solved {solved / n:.2f}, optimal {opt / n:.2f}, clean {np.mean(cl):.2f}, truth {np.mean(tr):.2f} (n {n})")
        print(f"  a = {a}: " + " | ".join(out))
