"""Scan every stored network fit for dead fits (all ReLUs inactive on the
training inputs, so the network is constant there): the reactor's theta0, clean
and cold-clean fits, h80 and the wrapper's bootstrap networks; WFP's theta0,
clean fit, h80 and bootstrap networks (P = 20 and 50); SS2's fits if present.
A fit is dead when its output spread over the instance's training inputs is
below 1e-8 (in the network's standardized units). Read-only.

    python experiments/check_dead_fits.py
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_focp import MLPModel  # noqa: E402

D = os.path.join("results", "paper_a", "prelim")


def spread(m, th):
    with torch.no_grad():
        return float(np.ptp(m.net_t(m.U_t, torch.tensor(th)).numpy()))


def scan(label, m, pattern, keys):
    n, dead = 0, []
    for p in sorted(glob.glob(os.path.join(D, pattern))):
        z = np.load(p)
        for key in keys:
            if key not in z.files:
                continue
            arr = z[key]
            for j, th in enumerate(arr if arr.ndim == 2 else [arr]):
                n += 1
                if spread(m, th) < 1e-8:
                    dead.append(f"{os.path.basename(p)}:{key}[{j}]")
    print(f"{label}: {n} fits, {len(dead)} dead" + (": " + ", ".join(dead) if dead else ""), flush=True)


torch.set_num_threads(1)
from probe_focp import setup  # noqa: E402
inst, md, _ = setup()
mr = MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, md.y_train, alpha=1.0)
scan("reactor theta0 / clean / cold", mr, "fits_*_r*_a1.npz", ["theta0", "th_clean", "th_cold"])
scan("reactor h80 / bootstrap", mr, "f2base_*_r*_a1_fits.npz", ["th_h", "th_b"])

from probe_wfp import WFP  # noqa: E402
w = WFP()
X = w.X_all[w.rest]
mw = MLPModel(X, w.lb, w.ub_s, X[:, 0], alpha=3.0, hidden=(10, 5))
scan("WFP theta0 / clean", mw, "wfp_fits_r*_10x5_a3.npz", ["theta0", "th_clean"])
scan("WFP h80", mw, "wfp_fits_h80_r*_10x5_a3.npz", ["th_h"])
scan("WFP bootstrap P20 / P50", mw, "wfp_wrapfits_r*_10x5_a3*.npz", ["th_b"])
