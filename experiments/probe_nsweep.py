"""Training-size sweep (JS, 2026-12-04; paper_plan.md, "Decisions (JS, 2026-12-04)",
item iii). A probe for Paper A: it imports no runner and writes only under
results/paper_a/prelim/.

The question: how the failure of the nominal decision, FO-CP's radius and cost, and the
conformal methods' miss change with the number of training rows n. The literature check
(2026-12-04) found n varied only by Hong, Huang and Lam (2021); no paper varies the noise
level, so the sweep is over n.

Instances and n (the base n is the paper's runs, read from their own files):
  wfp   n in {1250, 5000} (base 2500). The public data have 5,000 rows; the base design
        uses Ovalle et al.'s 2,500 "rest" rows. n = 1250: the first 1,250 of those rows
        (the rest rows are already a random order); n = 5000: all 5,000 rows (rest first,
        then the 2,500 the base design set aside). Labels: the closed-form truth plus
        N(0, 0.05^2) noise, drawn over all 5,000 rows from the stream
        default_rng([seed, k, 7, n]) (the base stream is [seed, k]). Calibration split as
        the base: 8% (train_test_split, random_state 42). The decision box (bounds of the
        base rest rows), the cost vectors and the domain sample are the base run's.
  grid  n in {150, 600} (base 300). Operating points redrawn per redraw, as the base, from
        default_rng([47, k, n]) (the base: [47, k]); exact AC power flow plus
        N(0, 0.005^2). Domain sample, limits, side constraints as the base.

Fixed models: the network (architecture and L2 penalty) chosen by the solve-time screen
and 5-fold CV at the base n, per output (wfp_net_*, multi_grid_screen/cv_*); not re-CVed.

Methods (every method embeds the same network): nominal; the constant margin on the base
grid; FO-CP at radius (c) for eps = 0.1 (N = 200 draws, the base domain sample: WFP
15,000 points plus the training rows, grid 5,000) at s in {0.5, 0.75, 1}; split conformal
(one- and two-sided) and C-MICL (published width, one- and two-sided; on the grid also the
standardized width) at alpha = 0.1; the wrapper, P = 20 at a = 0.
Budget: every decision 1 hour on 6 cores (GRB_THREADS = 6, FOCP_WORKERS = 6). FO-CP's loop:
the paper's single protocol (JS, 2026-12-04): --budget 3600 --inter-limit 60 --mip-start,
no round cap, the certified-best fallback reported (rows focpsb60c; WFP files _sb60). WFP's
base stage also writes the legacy FO-CP row (each master the rest of the hour); it is not
used. Every row carries mip_limit and grb_threads.

Implementation: the existing stages of probe_wfp.py and probe_multi.py, run unmodified
with module attributes rebound (the instance class, the label stream, the output folder,
the time limit and the alpha / wrapper grids). WFP files go to
results/paper_a/prelim/nsweep_wfp_n<n>/ (the base file names inside); grid files are
results/paper_a/prelim/multi_grid_n<n>_k<kkk>*.

    python experiments/probe_nsweep.py --inst wfp --n 1250 --redraw 0
    python experiments/probe_nsweep.py --inst grid --n 600 --redraw 0
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LIMIT = 3600.0
N_BASE = {"wfp": 2500, "grid": 300}


class NS(argparse.Namespace):
    """Arguments for the borrowed stages; a flag they read and we do not set is off."""

    def __getattr__(self, name):
        return None


def wfp_setup(n):
    import probe_focp as PF
    import probe_wfp as PW
    out = os.path.join(PW.OUT_DIR, f"nsweep_wfp_n{n}")
    os.makedirs(out, exist_ok=True)
    PW.OUT_DIR = out
    PW.TIME_LIMIT = LIMIT
    PW.CONF_ALPHAS = [0.1]
    PF.WRAP_ALPHAS = [0.0]
    Base = PW.WFP

    class WFPn(Base):
        def __init__(self):
            super().__init__()
            from sklearn.model_selection import train_test_split
            others = np.setdiff1d(np.arange(len(self.X_all)), self.rest)
            rows = np.concatenate([self.rest, others])[:n]
            assert len(rows) == n
            self.rest = rows
            self.train, self.cal = train_test_split(rows, test_size=0.08, random_state=42)

    def labels(w, rows, seed, k):
        ystar = w.truth(w.X_all)
        yb = ystar + PW.SIGMA * np.random.default_rng([seed, k, 7, n]).standard_normal(len(ystar))
        return yb[rows], ystar[rows]
    PW.WFP = WFPn
    PW.labels = labels
    return PW


def run_wfp(n, k, seed=0):
    PW = wfp_setup(n)
    common = dict(stage="focp", redraw=k, seed=seed, threads=1, net="cv", n_draws=200, n_sample=15000,
                  eps=0.1, lam_rel=None, max_iter=500, budget=LIMIT, attack_starts=5, attack_steps=20,
                  redo_cmicl=False, radius="plain", suffix="", sigma_hat=False)
    if not hasattr(PW, "_focp_protocol"):
        raise SystemExit("probe_wfp.py predates the uniform FO-CP protocol (--mip-start): sync it first")
    # radius (c), nominal, margins, C-MICL / conformal (and the legacy FO-CP row, unused)
    PW.stage_focp(NS(**common, r_scale=None))
    # FO-CP under the uniform protocol (rows focpsb60 / focpsb60c, files _sb60), on the
    # stored theta0 and radius (c)
    for s in (None, 0.5, 0.75):
        PW.stage_focp(NS(**common, r_scale=s, mip_start=True, inter_limit=60.0))
    PW.stage_conf1(NS(stage="conf1", redraw=k, seed=seed, threads=1))
    PW.stage_wrapper(NS(stage="wrapper", redraw=k, seed=seed, threads=1, wrap_p=20, time_limit=LIMIT))
    stamp(glob.glob(os.path.join(PW.OUT_DIR, f"wfp_*_r{k}_*.json")))


def grid_setup(n):
    import probe_multi as PM
    import probe_newinst as PN
    import probe_rc_ridge as PR
    name = f"grid_n{n}"

    class GridN(PN.Grid):
        def history(self, k):
            rng = np.random.default_rng([47, k, n])
            X = rng.uniform(self.lb, self.ub, size=(n, 9))
            T = self.truth(X)
            labels = {o: T[o] + self.SD * rng.standard_normal(n) for o in self.outputs}
            return X, labels, T, None
    GridN.n = n
    PN.INSTANCES[name] = GridN                # the same dict probe_multi imported

    class MultiN(PM.Multi):
        def domain_sample(self, nn, seed):    # the base grid's sample (side constraint kept)
            rng = np.random.default_rng([seed, 23])
            X = rng.uniform(self.inst.lb, self.inst.ub, size=(4 * nn, len(self.inst.lb)))
            X = X[np.all(X[:, :3] + X[:, 6:9] <= self.inst.CAP, axis=1)]
            return X[:nn]
    if not getattr(PM, "_nsweep", False):
        base_chosen = PM.chosen
        PM.chosen = lambda inst, o: base_chosen("grid", o)
        PM.Multi = MultiN
        PM._nsweep = True
    # the wrapper at P = 20, a = 0 only: stage_run loops over (WRAP_P, WRAP_ALPHAS) and
    # (WRAP_P_MAX, [0]); with both P = 20 the second pass is the row ("wrapper", 0)
    PM.WRAP_P_MAX = PM.WRAP_P
    PM.WRAP_ALPHAS = []
    PM.TIME_LIMIT = LIMIT                     # unbudgeted masters (none here) and defaults
    PR.CONF_ALPHAS = [0.1]
    return PM, name


def run_grid(n, k, seed=0):
    PM, name = grid_setup(n)
    PM.stage_fit(NS(stage="fit", inst=name, redraw=k, seed=seed, threads=1, n_draws=200, n_sample=5000,
                    eps=0.1))
    PM.stage_run(NS(stage="run", inst=name, redraw=k, seed=seed, threads=1, eps=0.1, max_iter=20,
                    scales=[0.5, 0.75, 1.0], gap_scales=[], cut_keep=0, mip_start=True, budget=LIMIT,
                    inter_limit=60.0, io_scales=[], io_gap_scales=[], cmargin_scales=[], cmargin_gap_scales=[],
                    skip_baselines=False, cmicl_scaled=True, sigma_hat=False, attack_starts=5,
                    attack_steps=20, time_limit=LIMIT, mip_limit=LIMIT, redo_limit_hit="", n_sample=5000,
                    n_draws=200))
    stamp([os.path.join(PM.OUT_DIR, f"multi_{name}_k{k:03d}.json")])


def stamp(paths):
    """Record the limit and cores on every row (the borrowed stages record them only on
    some rows; every solve here ran at LIMIT on GRB_THREADS cores)."""
    thr = int(os.environ.get("GRB_THREADS", "1"))
    for p in paths:
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        recs = [d] if "rows" in d else list(d.get("runs", {}).values())
        for r in recs:
            for row in r.get("rows", []):
                row.setdefault("mip_limit", LIMIT)
                row.setdefault("grb_threads", thr)
        tmp = p + ".tmp"
        json.dump(d, open(tmp, "w"), indent=1)
        os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", choices=["wfp", "grid"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--redraw", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.n == N_BASE[a.inst]:
        raise SystemExit("the base n is the paper's runs")
    (run_wfp if a.inst == "wfp" else run_grid)(a.n, a.redraw, a.seed)


if __name__ == "__main__":
    main()
