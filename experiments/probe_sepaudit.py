"""Separation audit (review 2026-12-21; paper_plan.md, "Codex review", item (1)).

Question: at a decision FO-CP reported (it passed separation), does a stronger
search find a relabeling within the radius whose retrained network violates the
constraint? The audit isolates the stopping decision: the decision, data, stored
theta0, training map, radius, noise level and tolerances stay exactly those of the
committed protocol run; only the relabeling search changes. No master is solved.

Scope: FO-CP as prescribed (radius (c) at eps = 0.1, known sigma, the protocol:
_sb60 files / focpsb60c rows, multistart separation), the reported (certified)
decision, on the paper's five settings.

    --stage pick     Before any audit outcome is seen: N_PICK redraws per setting,
                     drawn with SEED from the redraws that have a protocol run.
                     Redraws where FO-CP returned no decision are recorded as
                     abstentions (nothing to audit); certified decisions from a
                     loop that did not converge within the hour are flagged as
                     fallbacks. Writes sepaudit_picks.json.
    --stage run      One pick (--setting, --index). Per constraint:
                     (1) reproduction: theta0's prediction at the decision must
                         match the stored one within 1e-3 noise units (pricing's
                         protocol rows differ by up to 3e-4 sd: its fits file was
                         re-polished after them; later rows match exactly), and
                         the zero start of the original separation
                         (20 steps, 5 halvings, deterministic), which must be no
                         more adverse than the original round's best (zero was one
                         of its starts);
                     (2) the audit: the zero start and N_START random starts on
                         the sphere of radius R (new seeds), MAX_STEPS accepted
                         steps, steps down to R / 2^HALVINGS;
                     (3) a hit = the audit's worst crosses the original violation
                         threshold (the limit itself; cuts were enforced at
                         limit + tau). A hit is confirmed by retraining from theta0
                         at the found labels (the ascent warm-starts along its
                         path) and saved (sepaudit_<setting>_k<k>_<o>_z.npz).
                     Writes sepaudit_<setting>_k<k>.json, checkpointed per constraint.
    --stage check    Rebuild the first audited pick of every setting and compare
                     theta0's prediction at the decision with the stored one (a
                     quick test before the array; no ascent).
    --stage summary  Per setting: audited decisions, decisions with a hit (counted
                     once), confirmed hits, the increase in the worst prediction
                     (constraint units and noise units), reproduction failures,
                     extra runtime. Writes sepaudit_summary.json.

--map theta0 (2026-12-22, after job 33894740). The ascent above, like every
protocol run, retrains each trial from the current iterate's parameters, so its
networks are the ends of a continuation path; only 3 of its 59 hits survived
retraining from theta0 at the same labels. The paper defines the training map T as
retraining from theta0. With --map theta0, --stage run audits that map: the same
decision, starts (zero, the same 30 random points) plus the first audit's best
relabeling where it hit, MAX_STEPS steps and HALVINGS halvings, but every trial
retrains from theta0 (ascend(warm=False)). Every iterate is then T at labels inside
the ball, so a hit needs no confirmation. Writes sepaudit0_<setting>_k<k>.json
(and _z.npz); --stage summary --map theta0 writes sepaudit0_summary.json.

The clean-label and truth judgments of each decision are read from the committed
run, since the decision does not change. Finding no hit says something about this
search budget only.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT_DIR = os.path.join("results", "paper_a", "prelim")
SETTINGS = ["reactor_ode", "reactor_net", "wfp", "grid", "pricing2"]
SEED = 20261221
N_PICK = 25
N_START = 30
MAX_STEPS = 50
HALVINGS = 8


def _save(name, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, name)
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(p + ".tmp", p)


# --------------------------------------------------------------------------
# The committed protocol runs: which redraws exist, the reported decision
# --------------------------------------------------------------------------
def _reactor_file(arm, k):
    return os.path.join(OUT_DIR, f"f2_{arm}_r{k}_a1_sb60.json")


def _wfp_file(k):
    return os.path.join(OUT_DIR, f"wfp_focp_r{k}_10x5_a3_sb60.json")


def _multi_file(inst, k):
    return os.path.join(OUT_DIR, f"multi_{inst}_k{k:03d}.json")


def _record(setting, k):
    """The reported decision of redraw k: dict(x, from_round, loop_converged,
    clean_ok, truth_ok) or None (abstained), or False (no protocol run)."""
    if setting.startswith("reactor"):
        p = _reactor_file(setting.split("_")[1], k)
        if not os.path.exists(p):
            return False
        v = json.load(open(p))["variants"].get("multi")
        if not v or not v.get("done"):
            return False
        c = v.get("cert")
        if not c:
            return None
        from src.data.dma_mr import PRODUCT_FLOOR
        return {"x": c["x"], "from_round": c["from_round"], "loop_converged": bool(c["loop_converged"]),
                "clean_ok": c["clean"] >= PRODUCT_FLOOR - 1e-9, "truth_ok": c["truth"] >= PRODUCT_FLOOR}
    if setting == "wfp":
        p = _wfp_file(k)
        if not os.path.exists(p):
            return False
        run = json.load(open(p))["runs"].get(str(k), {})
        rows = [r for r in run.get("rows", []) if r["kind"] == "focpsb60c"]
        if not rows:
            return False
        r = rows[0]
        if r.get("x") is None:
            return None
        return {"x": r["x"], "from_round": r["from_round"], "loop_converged": bool(r["loop_converged"]),
                "clean_ok": r["clean"] >= 0.5 - 1e-9, "truth_ok": r["truth"] >= 0.5}
    p = _multi_file(setting, k)
    if not os.path.exists(p):
        return False
    rows = [r for r in json.load(open(p))["rows"] if r["kind"] == "focpsb60c" and abs(r["param"] - 1.0) < 1e-9]
    if not rows:
        return False
    r = rows[0]
    if not r.get("prescribed") or r.get("x") is None:
        return None
    return {"x": r["x"], "from_round": r["from_round"], "loop_converged": bool(r["loop_converged"]),
            "clean_ok": bool(r["clean_ok"]), "truth_ok": bool(r["truth_ok"])}


def stage_pick(args):
    path = os.path.join(OUT_DIR, "sepaudit_picks.json")
    if os.path.exists(path) and not args.force:
        raise SystemExit(f"{path} exists: the picks are fixed before the audit (--force to redraw)")
    out = {"seed": SEED, "n_pick": N_PICK, "settings": {}}
    for si, s in enumerate(SETTINGS):
        have = [k for k in range(200) if _record(s, k) is not False]
        rng = np.random.default_rng([SEED, si])
        ks = sorted(int(k) for k in rng.choice(have, size=min(N_PICK, len(have)), replace=False))
        recs = {k: _record(s, k) for k in ks}
        out["settings"][s] = {
            "available": len(have), "picked": ks,
            "audit": [k for k in ks if recs[k]],
            "abstained": [k for k in ks if recs[k] is None],
            "fallback": [k for k in ks if recs[k] and not recs[k]["loop_converged"]]}
        e = out["settings"][s]
        print(f"{s}: {len(have)} redraws with a protocol run; picked {ks}; "
              f"abstained {e['abstained']}; fallback {e['fallback']}", flush=True)
    _save("sepaudit_picks.json", out)


# --------------------------------------------------------------------------
# Rebuild one decision's separation problem exactly as the protocol run had it
# --------------------------------------------------------------------------
def _context(setting, k):
    """Per constraint: model, theta0, labels, noise sigma (scalar or per row), R,
    sign (the adversary ascends sign * h), limit, box, the original round's worst,
    the units for reporting; plus the decision and its record."""
    import probe_focp as F
    rec = _record(setting, k)
    if not rec:
        raise SystemExit(f"{setting} k{k}: no reported decision")
    x = np.array(rec["x"], dtype=float)
    cons = []
    if setting.startswith("reactor"):
        arm = setting.split("_")[1]
        from src.data.dma_mr import PRODUCT_FLOOR
        inst, md, sigma = F.setup()
        alpha = F.chosen_alpha()
        res = json.load(open(_reactor_file(arm, k)))
        assert abs(res["alpha"] - alpha) < 1e-12 and res["sigma_method"] == sigma and res["bias_margin"] == 0.0
        v = res["variants"]["multi"]
        ystar, _ = F.arm_truth(arm, inst, md)
        ybar = ystar + sigma * np.random.default_rng([0, k]).standard_normal(len(ystar))
        model = F.MLPModel(md.X_train, inst.variable_lb, inst.variable_ub, ybar, alpha=alpha)
        theta0, _, _ = F.fits_for(model, arm, k, ybar, ystar)
        it = v["iters"][rec["from_round"] - 1]
        cons.append(dict(name="F_C6H6", model=model, theta0=theta0, ybar=ybar, sigma=sigma, R=res["R"],
                         sign=-1.0, limit=PRODUCT_FLOOR, box=None, orig=it["worst"], h_rec=v["cert"]["h"],
                         unit=sigma, unit_name="sigma"))
    elif setting == "wfp":
        import probe_wfp as W
        w = W.WFP()
        hidden, alpha, _ = F.chosen_net("wfp_net")
        sfx = f"_{F.arch_tag(hidden)}"
        assert sfx == "_10x5" and abs(alpha - 3.0) < 1e-12, (sfx, alpha)
        X = w.X_all[w.rest]
        ybar, _ = W.labels(w, w.rest, 0, k)
        model = F.MLPModel(X, w.lb, w.ub_s, ybar, alpha=alpha, hidden=hidden)
        theta0 = np.load(os.path.join(OUT_DIR, f"wfp_fits_r{k}{sfx}_a{alpha:g}.npz"))["theta0"]
        run = json.load(open(_wfp_file(k)))["runs"][str(k)]
        assert run.get("radius", {}).get("R") is not None
        row = [r for r in run["rows"] if r["kind"] == "focpsb60c"][0]
        it = run["loop"]["iters"][rec["from_round"] - 1]
        cons.append(dict(name="palatability", model=model, theta0=theta0, ybar=ybar, sigma=W.SIGMA,
                         R=row["R"], sign=-1.0, limit=W.T_PAL, box=None, orig=it["worst"], h_rec=row["h"],
                         unit=W.SIGMA, unit_name="sigma"))
    else:
        import probe_multi as M
        S = M.Multi(setting)
        meta, ch, X, ys, clean, models, th0, thc, obj_fit = M._load(S, k)
        run = json.load(open(_multi_file(setting, k)))
        row = [r for r in run["rows"] if r["kind"] == "focpsb60c" and abs(r["param"] - 1.0) < 1e-9][0]
        assert abs(row["R"] - meta["R"]) < 1e-9, (row["R"], meta["R"])
        it = run["loops"]["focpsb60_s1"][rec["from_round"] - 1]
        for o in S.outputs:
            cons.append(dict(name=o, model=models[o], theta0=th0[o], ybar=ys[o], sigma=S.sigma(o, clean),
                             R=row["R"], sign=-float(S.sense[o]), limit=float(S.limit[o]), box=S.box,
                             orig=it["worst"][o], h_rec=row["per"][o]["h"], unit=float(S.sd[o]), unit_name="sd"))
    return x, rec, cons


def stage_run(args):
    import torch
    import probe_focp as F
    torch.set_num_threads(1)
    picks = json.load(open(os.path.join(OUT_DIR, "sepaudit_picks.json")))
    e = picks["settings"][args.setting]
    if args.index >= len(e["audit"]):
        print(f"{args.setting}: index {args.index} beyond the {len(e['audit'])} audited picks; nothing to do")
        return
    k = e["audit"][args.index]
    si = SETTINGS.index(args.setting)
    name = f"sepaudit_{args.setting}_k{k}.json"
    path = os.path.join(OUT_DIR, name)
    out = json.load(open(path)) if os.path.exists(path) else {"setting": args.setting, "redraw": k, "cons": {}}
    if out.get("done"):
        print(f"{name}: done")
        return
    x, rec, cons = _context(args.setting, k)
    out.update(x=x.tolist(), from_round=rec["from_round"], loop_converged=rec["loop_converged"],
               clean_ok=rec["clean_ok"], truth_ok=rec["truth_ok"], fallback=not rec["loop_converged"],
               n_start=N_START, max_steps=MAX_STEPS, halvings=HALVINGS, seed=SEED, workers=F.WORKERS,
               job=os.environ.get("SLURM_JOB_ID", "local"))
    for ci, c in enumerate(cons):
        if c["name"] in out["cons"]:
            continue
        m, th0, X1 = c["model"], c["theta0"], x[None]
        sg, lim, u = c["sign"], c["limit"], c["unit"]
        h0 = float(m.predict(X1, th0)[0])
        # (1) reproduction
        t0 = time.time()
        rep = F.ascend(m, x, c["ybar"], c["sigma"], c["R"], th0, [("zero", np.zeros(m.n))], None, sign=sg,
                       max_steps=20, box=c["box"], workers=1)
        w_zero = float(m.predict(X1, rep["theta"])[0])
        t_rep = time.time() - t0
        rep_excess = (sg * (w_zero - c["orig"])) / u      # > 0: the zero start beats the original best
        # (2) the audit
        rng = np.random.default_rng([SEED, si, k, ci])
        starts = [("zero", np.zeros(m.n))] + [
            (f"random{j}", c["R"] * g / np.linalg.norm(g)) for j, g in enumerate(rng.standard_normal((N_START, m.n)))]
        t0 = time.time()
        best = F.ascend(m, x, c["ybar"], c["sigma"], c["R"], th0, starts, None, sign=sg,
                        max_steps=MAX_STEPS, halvings=HALVINGS, box=c["box"])
        t_aud = time.time() - t0
        worst = float(m.predict(X1, best["theta"])[0])
        hit = bool(sg * (worst - lim) > 0)
        r = {"h0": h0, "h_rec": c["h_rec"], "h0_diff": h0 - c["h_rec"], "limit": lim, "sign": sg, "R": c["R"],
             "orig_worst": c["orig"], "zero_worst": w_zero, "rep_excess": rep_excess,
             "rep_fail": bool(rep_excess > 1e-3 or abs(h0 - c["h_rec"]) / u > 1e-3),
             "audit_worst": worst, "best_start": best["start"],
             "increase": sg * (worst - c["orig"]), "increase_units": sg * (worst - c["orig"]) / u,
             "orig_slack_units": -sg * (c["orig"] - lim) / u, "audit_slack_units": -sg * (worst - lim) / u,
             "unit": u, "unit_name": c["unit_name"], "hit": hit, "time_rep_s": t_rep, "time_audit_s": t_aud,
             "starts": best["starts"]}
        # (3) confirm a hit: retrain from theta0 at the found labels, inside the ball
        if hit:
            z = best["z"]
            yz = c["ybar"] + c["sigma"] * z
            th_c, info = m.train(yz, th0)
            hc = float(m.predict(X1, th_c)[0])
            r.update(z_norm=float(np.linalg.norm(z)), confirm_h=hc, confirm_ok=bool(info["ok"]),
                     confirmed=bool(sg * (hc - lim) > 0 and np.linalg.norm(z) <= c["R"] * (1 + 1e-9)))
            np.savez(os.path.join(OUT_DIR, f"sepaudit_{args.setting}_k{k}_{c['name']}_z.npz"), z=z, theta=best["theta"])
        out["cons"][c["name"]] = r
        _save(name, out)
        print(f"{args.setting} k{k} {c['name']}: orig {c['orig']:.4f} zero {w_zero:.4f} audit {worst:.4f} "
              f"(limit {lim:g}; slack {r['orig_slack_units']:+.3f} -> {r['audit_slack_units']:+.3f} {c['unit_name']}) "
              f"{'HIT' + (' confirmed' if r.get('confirmed') else ' NOT confirmed') if hit else 'no hit'} "
              f"[{t_aud / 60:.1f} min]", flush=True)
    out["done"] = True
    out["hit"] = any(r["hit"] for r in out["cons"].values())
    _save(name, out)


def stage_run0(args):
    """The audit under the paper's training map (retraining from theta0)."""
    import torch
    import probe_focp as F
    torch.set_num_threads(1)
    picks = json.load(open(os.path.join(OUT_DIR, "sepaudit_picks.json")))
    e = picks["settings"][args.setting]
    if args.index >= len(e["audit"]):
        print(f"{args.setting}: index {args.index} beyond the {len(e['audit'])} audited picks; nothing to do")
        return
    k = e["audit"][args.index]
    si = SETTINGS.index(args.setting)
    name = f"sepaudit0_{args.setting}_k{k}.json"
    path = os.path.join(OUT_DIR, name)
    out = json.load(open(path)) if os.path.exists(path) else {"setting": args.setting, "redraw": k, "cons": {}}
    if out.get("done"):
        print(f"{name}: done")
        return
    warm_audit = json.load(open(os.path.join(OUT_DIR, f"sepaudit_{args.setting}_k{k}.json")))
    x, rec, cons = _context(args.setting, k)
    out.update(x=x.tolist(), from_round=rec["from_round"], loop_converged=rec["loop_converged"],
               clean_ok=rec["clean_ok"], truth_ok=rec["truth_ok"], fallback=not rec["loop_converged"],
               map="theta0", n_start=N_START, max_steps=MAX_STEPS, halvings=HALVINGS, seed=SEED,
               workers=F.WORKERS, job=os.environ.get("SLURM_JOB_ID", "local"))
    for ci, c in enumerate(cons):
        if c["name"] in out["cons"]:
            continue
        m, th0, X1 = c["model"], c["theta0"], x[None]
        sg, lim, u = c["sign"], c["limit"], c["unit"]
        h0 = float(m.predict(X1, th0)[0])
        rng = np.random.default_rng([SEED, si, k, ci])          # the first audit's random starts
        starts = [("zero", np.zeros(m.n))] + [
            (f"random{j}", c["R"] * g / np.linalg.norm(g)) for j, g in enumerate(rng.standard_normal((N_START, m.n)))]
        zp = os.path.join(OUT_DIR, f"sepaudit_{args.setting}_k{k}_{c['name']}_z.npz")
        if os.path.exists(zp):                                   # the warm audit's hit, as one more start
            starts.append(("audit1", np.load(zp)["z"]))
        t0 = time.time()
        best = F.ascend(m, x, c["ybar"], c["sigma"], c["R"], th0, starts, None, sign=sg,
                        max_steps=MAX_STEPS, halvings=HALVINGS, box=c["box"], warm=False)
        t_aud = time.time() - t0
        worst = float(m.predict(X1, best["theta"])[0])
        hit = bool(sg * (worst - lim) > 0)
        w1 = warm_audit["cons"][c["name"]]
        r = {"h0": h0, "h_rec": c["h_rec"], "limit": lim, "sign": sg, "R": c["R"], "orig_worst": c["orig"],
             "audit_worst": worst, "best_start": best["start"], "z_norm": float(np.linalg.norm(best["z"])),
             "increase": sg * (worst - c["orig"]), "increase_units": sg * (worst - c["orig"]) / u,
             "orig_slack_units": -sg * (c["orig"] - lim) / u, "audit_slack_units": -sg * (worst - lim) / u,
             "warm_audit_worst": w1["audit_worst"], "warm_hit": w1["hit"], "warm_confirmed": w1.get("confirmed"),
             "unit": u, "unit_name": c["unit_name"], "hit": hit, "time_audit_s": t_aud, "starts": best["starts"]}
        if hit:
            np.savez(os.path.join(OUT_DIR, f"sepaudit0_{args.setting}_k{k}_{c['name']}_z.npz"),
                     z=best["z"], theta=best["theta"])
        out["cons"][c["name"]] = r
        _save(name, out)
        print(f"{args.setting} k{k} {c['name']} [theta0 map]: orig {c['orig']:.4f} audit {worst:.4f} "
              f"(limit {lim:g}; slack {r['orig_slack_units']:+.3f} -> {r['audit_slack_units']:+.3f} {c['unit_name']}; "
              f"warm audit {w1['audit_worst']:.4f}) {'HIT' if hit else 'no hit'} via {best['start']} "
              f"[{t_aud / 60:.1f} min]", flush=True)
    out["done"] = True
    out["hit"] = any(r["hit"] for r in out["cons"].values())
    _save(name, out)


def stage_check(args):
    picks = json.load(open(os.path.join(OUT_DIR, "sepaudit_picks.json")))
    bad = 0
    for s in SETTINGS:
        k = picks["settings"][s]["audit"][0]
        x, rec, cons = _context(s, k)
        for c in cons:
            d = float(c["model"].predict(x[None], c["theta0"])[0]) - c["h_rec"]
            bad += abs(d) / c["unit"] > 1e-3
            print(f"{s} k{k} {c['name']}: h0 - stored {d:+.2e} ({d / c['unit']:+.1e} {c['unit_name']}); original worst {c['orig']:.4f}, limit {c['limit']:g}, "
                  f"R {c['R']:.3f}, n {c['model'].n}", flush=True)
    print("check:", "OK" if not bad else f"{bad} mismatches")


def stage_summary(args):
    picks = json.load(open(os.path.join(OUT_DIR, "sepaudit_picks.json")))
    pre = "sepaudit0" if args.map == "theta0" else "sepaudit"
    S = {}
    for s in SETTINGS:
        e = picks["settings"][s]
        recs = []
        for k in e["audit"]:
            p = os.path.join(OUT_DIR, f"{pre}_{s}_k{k}.json")
            if os.path.exists(p) and json.load(open(p)).get("done"):
                recs.append(json.load(open(p)))
        cons = [r for d in recs for r in d["cons"].values()]
        inc = np.array([r["increase_units"] for r in cons]) if cons else np.array([np.nan])
        hits = [d for d in recs if d["hit"]]
        S[s] = {"picked": len(e["picked"]), "abstained": len(e["abstained"]), "fallback": len(e["fallback"]),
                "to_audit": len(e["audit"]), "audited": len(recs),
                "decisions_hit": len(hits),
                "decisions_hit_confirmed": (len(hits) if pre == "sepaudit0" else
                                            sum(any(r.get("confirmed") for r in d["cons"].values()) for d in hits)),
                "hit_redraws": [d["redraw"] for d in hits],
                "hit_clean_ok": sum(d["clean_ok"] for d in hits), "hit_truth_ok": sum(d["truth_ok"] for d in hits),
                "constraints": len(cons), "constraints_hit": sum(r["hit"] for r in cons),
                "unit": cons[0]["unit_name"] if cons else None,
                "increase_median": float(np.median(inc)), "increase_max": float(np.max(inc)),
                "violation_max": float(max([-r["audit_slack_units"] for r in cons if r["hit"]], default=0.0)),
                "rep_fail": sum(r.get("rep_fail", False) for r in cons),
                "audit_min_median": float(np.median([r["time_audit_s"] / 60 for r in cons])) if cons else None}
        print(f"{s}: audited {S[s]['audited']}/{S[s]['to_audit']} (abstained {S[s]['abstained']}, "
              f"fallback {S[s]['fallback']}); hit {S[s]['decisions_hit']} "
              f"(confirmed {S[s]['decisions_hit_confirmed']}); increase median {S[s]['increase_median']:.3f} "
              f"max {S[s]['increase_max']:.3f} {S[s]['unit']}; worst violation {S[s]['violation_max']:.3f}; "
              f"reproduction failures {S[s]['rep_fail']}", flush=True)
    _save(f"{pre}_summary.json", S)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pick", "check", "run", "summary"])
    ap.add_argument("--setting", choices=SETTINGS)
    ap.add_argument("--index", type=int, default=0, help="run: position in the setting's audited picks")
    ap.add_argument("--force", action="store_true", help="pick: redraw the picks")
    ap.add_argument("--map", choices=["warm", "theta0"], default="warm",
                    help="run/summary: the protocol's warm-started ascent, or retraining from theta0")
    args = ap.parse_args()
    if args.stage == "run" and args.map == "theta0":
        stage_run0(args)
    else:
        {"pick": stage_pick, "check": stage_check, "run": stage_run, "summary": stage_summary}[args.stage](args)
