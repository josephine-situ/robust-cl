# Paper A plan

Revised 2026-11-19. Method reference: `paper_outline.md` (v4). Proofs:
`paper_a_guarantee.md` (its Sections 5 and 6 are superseded here). Literature:
`paper_a_literature.md`. Dated results: `notes/progress.md`. No baseline has
been run on the paper's design.

## Finalization (JS, 2026-12-03)

**Theory revision (Codex, 2026-12-21).** See the [audit](../notes/paper_a_theory_audit.md).
The draft adds the Gaussian action example and a scale upper-bound corollary
for the two closed-form radii. The proof review covers singular scale matrices,
exchangeable ranks, the joint certificate and exact affine separation.
JS's hand-check markers remain independent. No changes to the network protocol.

**Section 4 streamlined and novelty repositioned (Claude, 2026-12-21, from Codex's
handover; for JS to confirm).** Codex's mathematical corrections are kept verbatim.
Layout: Section 4 opens with a preview of why the affine case sizes the network
radius; the closed-form corollaries (finite, subspace) are summarized in one paragraph
and stated with their proofs in Appendix A; the unknown-scale corollary and the OLS
example are e-companion Section "An unknown noise scale", with a main-text sentence
that it does not cover the out-of-fold residual estimate; "FO-CP on affine models"
joins radius (c) in Section 4.4 "From affine models to networks"; Section 4.7's
checklist became "Scope of the theory", and the check status moved to the internal
box. Novelty: related work gains "Robust counterfactual explanations" (Carrizosa and
Navas-Orozco, EJOR and EJCO 2026); "The parts of FO-CP" leads with the label-space
adversary and cites PROPLACE (Jiang et al. 2024); "What is new" leads with networks
and disclaims priority for simultaneous inference, conic margins, cutting planes and
refitting on perturbed data; Oztekin et al. is "dynamic constraint learning". One
correction to Codex's notes: EJOR's method is a heuristic (its convergence is
conditional on solving a nonconvex inner problem globally, which its Gaussian VNS does
not guarantee), not exact robustness; the method is in its Sections 4 and 5. Table 2
is back to a normal float: as a page float it pushed Tables 2 and 4 past the
references. Manuscript 29 pages excluding references (OR: at most 30; the e-companion
is separate). The separation audit stays a separate decision for JS.

**Review response (2026-12-16, drafted by Claude from an external review; for JS to
confirm).** (1) Claims for networks are empirical: radius (c), the certified level and
the protected revenue are exact for affine models and *motivated* by the first-order
expansion for networks. The abstract no longer says "holds to first order", because
Prop. 2 needs upper bounds on the scenario suprema and a fixed `s`, and the network
radius uses sampled lower bounds and a fitted `s̃`. (2) Prop. `focp-affine` gives
feasibility, not optimality: with tightening τ the cost lies between the optima of
the RC at `b` and at `b − τ`. Counterexample in the text: `f = (1−x)y`, `ȳ = 0`,
R = 1, b = 0.5. (3) The calibration figure now plots what Prop. 3 bounds, the joint
rate P(violation and level ≤ α) against α, with a 95% band from resampling redraws.
The certified level uses the rank form `(1 + #{W ≥ r̂})/(N+1)`. Binned conditional
rates stay in `numbers.json` ("calibration") and in the prose for the fresh-retrain
estimate only. (4) Prescribed tables: exact (Clopper–Pearson) 95% intervals replace
the standard errors, plus a Feasible/runs column that counts abstentions as failures.
New appendix table `tab:paired`: FO-CP minus each baseline at equal feasibility,
paired by run (2,000 resamples). (5) A "Risk targets" paragraph: on the grid and
pricing, split conformal and C-MICL use α per constraint, while FO-CP's target is
joint. (6) Done (jobs 33348036–33348092; in the paper 2026-12-21, JS): one-step
separation against full multistart FO-CP at the same radius on the same redraws is
Appendix "One-step separation" (`tables/onestep.tex`, paired intervals over runs),
with a sentence in Section "The price of protecting every decision" and a pointer
from "Separation". (F1 in "Probes" measured only the separation values.)

**Format for Operations Research (JS, 2026-12-21).** `paper.tex` uses the INFORMS OR
template (`informs4.cls` v1.02, options `opre,dblanonrev`, 11-point at 1.5 spacing per
OR's rules). Abstract rewritten to OR's 200-word, no-math limit (keeps the network
caveat and the tuned-baseline cost gap). Proofs are the only printed appendix; the
affine case, the 95% table, paired differences, one-step separation and compute moved
to the e-companion, putting the paper at about 27 pages excluding references (Regular
manuscript: at most 30). New "Code and Data Disclosure" section, as OR requires. Open
for JS/DB: area of review, subject classifications and keywords (proposed in the
title-page fields), the anonymized repository link, affiliations.

**Literature, second check (JS, 2026-12-21): cite, no new baseline.** Prompted by
SRC (Thind et al. 2026) and Zhu and Burer (IJOC 2026); evidence in
`paper_a_literature.md`, "Second check". Nothing found does the paper's combination;
the novelty claims stand. In `paper.tex`: SRC's Theorem 1 backs the intro's claim that
conformal coverage does not reach the returned decision; related work adds validity
domains (Shi et al. 2024; Zhu and Burer), the SRC contrast (their guarantee is over
objectives with a noise-free simulator, ours over the label noise for one decision),
Bertsimas and Boucher (2025) in the robust-optimization paragraph, and a selection
sentence (Fannjiang et al. 2022; Jin and Ren 2025). Radius (c) names
Kuzborskij and Abbasi-Yadkori (JMLR 2026) as the nearest theory for networks;
"Separation" names certified-poisoning bounds (Sosnin et al.) as the missing upper
bound; "Approximation error" names SRC as the remedy where a simulator exists and says
the extended hull was not run. C-MICL is now cited as NeurIPS 2025 (content
unchanged from arXiv). SRC is not a baseline: it needs noise-free checks no other
method gets. Possible theory task: a uniform version of Kuzborskij and
Abbasi-Yadkori's bound against the clean-label model would give radius (c) a guarantee
on networks.

**Codex review (2026-12-21), applied; supersedes the paired table in (4) and the
appendix placement in (6).** Review in `paper_a_review.md`, handover in
`notes/paper_a_handover.md`. (a) Equal feasibility is descriptive. `tab:paired` is
dropped: a resample counted only where both curves reached the level (78% of resamples
for the wrapper on the ODE arm at 0.95, 81% for C-MICL on pricing), which conditions
the interval on an outcome. `equal_paired` stays in `paper_results.py`, uncalled. Every
method, FO-CP included, is placed by the truth, so the claim that the comparison
favours the baselines is gone. (b) FO-CP's frontier ends at its eps = 0.05
prescription, which is 1.03 to 1.10 times radius (c) in every run on every setting
(same 200 draws), so the family is ordered run by run. Only one cell moves: the diet
problem at 0.95, FO-CP 4.4% against the margin's 4.3% (was "never"). (c) The one-step
ablation is a main-text subsection ("One-step separation"), with the caveat that it
changes starts and steps together; radius slack is "a plausible explanation". (d)
Budget: a solve proved optimal under a shorter limit finished within the budget, but
with tied optima a six-core rerun could return another optimal decision, so the paper
no longer says the decision is the same. (e) On networks a decision "passes
separation" when the search finds no violating relabeling; "certified" is kept for the
certified level. (f) Abstract: the conformal comparison is restricted to the three
single-constraint settings (five of six cases short, 64% to 76%). (g) Approximation
error: an envelope eta_j(x), justified independently of the data, transfers the
guarantee to the truth by enforcing the robust constraint at b_j - eta_j(x).
Not applied, for JS and DB: (1) the separation audit. **JS approved it on 2026-12-21;
running as job 33894740** (`experiments/probe_sepaudit.py`, `submit_sepaudit.sh`): at
the reported decision of FO-CP as prescribed (radius (c), eps = 0.1, known sigma, the
protocol), 25 redraws per setting drawn with seed 20261221 before any outcome
(`sepaudit_picks.json`; no abstention or fallback among them), the original zero start
replayed, then the zero start and 30 random starts at 50 steps and 8 halvings; no
masters; hits confirmed by retraining from theta0. Rebuild check (job 33894518): every
setting reproduces theta0's stored prediction exactly except pricing, off by at most
3e-4 sd (its fits were re-polished after the protocol rows; later rows match).
Correction: the final-protocol runs DO record an a posteriori attack on the diet, grid
and pricing (5 random starts, 20 steps); only the reactor's ran with --no-attack. At
the reported decisions that attack crosses the limit in 11 of 100 diet decisions
(by 0.003 to 0.41 sigma), 31 of 100 grid decisions (median 0.04 sd, one at 4.1 sd) and
43 of 95 pricing decisions (median 0.05 sd, at most 0.68 sd); every flagged decision
meets the clean-label constraint and all but one diet decision the truth. The earlier
F2 runs (120-s masters, reactor) flagged 27% to 38% by a median 0.03 to 0.06 sigma, none
violating the clean-label model ("Probes", F2).
**Result (job 33894740, 2026-12-22): the separation's training map is not the paper's.**
The ascent (`probe_focp._ascend_start`) retrains each trial from the current iterate's
parameters, so its networks, every protocol cut, and the a posteriori attacks above are
ends of a continuation path, not T_j(ybar + Delta) from theta0 as Section 3.1 states (the
radius, clean-label model and fresh-retrain check do retrain from theta0). Under that
warm-started map the audit crosses the limit at 10/7/9/16/17 of 25 decisions (reactor
ODE, reactor net, diet, grid, pricing), mostly by a few hundredths of a noise unit; only
3 of the 59 hit decisions still violate when retrained from theta0 at the same labels.
The path is rounding-sensitive (the zero start replayed on another node misses the
original round at 24 of 275 constraints). Section 3.1 is wrong as written whatever
follows. **Second audit under the paper's map (JS approved 2026-12-22; job 34022290,
smoke test 34020374):** same picks, starts (plus the warm audit's hit as a start),
50 steps and 8 halvings, but every trial retrains from theta0 (`ascend(warm=False)`,
`--map theta0`; writes `sepaudit0_*`). Smoke test: reactor ODE k4 violates by 0.15 sigma
(the warm audit found nothing there), diet k1 by 0.45 sigma. Its rate decides between
rewriting Section 3.1 to describe continuation and keeping the runs, or switching the
separation to theta0 and rerunning the network experiments (about 3,000 core-hours).
**Result (job 34022290, 2026-12-23):** under the theta0 map the stronger search violates
at 8/11/8/20/8 of 25 decisions (44% overall), median 0.04 to 0.08 noise units, a median
3% of the decision's nominal margin (90th percentile 11%); 5 of 125 exceed 0.25 units.
The warm audit's rate was similar (59 decisions, 37 shared), so the gap is the search's
strength, not the map. Decision pending (JS).
(2) The unknown-sigma corollary (a union bound over an upper confidence bound U on
sigma; exact for OLS with a chi-square U, not for the out-of-fold network estimate) and
the sensitivity-geometry remark, after the proof audit. (3) Optional: conformal at
alpha/4 per constraint on grid and pricing; a radius-scale relabeling of the sweeps.

**Decisions (JS, 2026-12-09).** (1) An FO-CP run that abstains (master proved infeasible) counts as solved, per the stated rule. (2) Real chemotherapy (R5) is dropped. (3) The robust objective is in, as a short Results subsection on pricing (Section "A learned objective"), framed as a worst-case revenue the decision attains, not a feasibility. (4) Keep it simple: the simulation-calibrated and certified margins stay out of the paper. (5) The 95% target stays in the appendix with a paragraph in the results.

**Decisions (JS, 2026-12-04).**
- *Structure.* The paper leads with FO-CP. The affine case (the robust counterpart,
  Theorem 1, the scenario radius, the certified level) is the analysis that sizes
  FO-CP's radius, in a section "Sizing the radius" after FO-CP. The formulations
  appendix (ridge cone, trees, forests) and the directed-cut proposition are dropped;
  the reactor's affine-case numbers stay in a short appendix.
- *Baselines' settings.* Split conformal and C-MICL do supply a setting from the
  data; the claim is that their level holds at a random input and misses at the
  optimizer's decision, not that no procedure exists. Only the wrapper's fraction has
  no procedure.
- *Missing experiments (approved).* Measured against the literature (C-MICL reports
  alpha = 0.1 and 0.05; Hong et al. vary n; OptiCL and C-MICL use real data judged by an
  oracle model; no paper varies the noise level or equalizes compute):
  (i) compute matched: every solve that hit a limit below 1 hour / 6 cores is rerun
  under the budget; (ii) a second target, epsilon = 0.05, with split conformal and
  C-MICL at alpha = 0.05; (iii) a training-size sweep, n halved and doubled, on WFP
  (curved) and the grid (nearly linear); (iv) real chemotherapy (R5) under OptiCL's
  protocol, judged by the ground-truth ensemble, with the noise level estimated.
- *One FO-CP protocol everywhere.* Every FO-CP decision, in every setting and at both
  target levels, runs under the protocol the paper's "Budget" paragraph states (pricing's
  already): 1 hour on 6 cores, 60-s intermediate masters, MIP start, no round cap,
  certified-best fallback. The reactor, WFP and grid rows at epsilon = 0.1 (120-s or
  300-s masters, 20-round cap, 1 core) are rerun under it; the old rows stay only for a
  comparison line. Baselines: after the limit-hit reruns every solve is proved optimal
  or ran the full hour on 6 cores, which is the same footing.
- *Real chemotherapy pilot (R5), 2026-12-07: no-go as designed* (jobs 31603764,
  31604692, 31605147; commit 27de031). On 10 fixed test cohorts:
  - the GT ensemble finds the nominal jointly feasible on all 10, so there is no
    failure to protect against;
  - FO-CP abstains on 10 of 10 at the union radius (6.12) and on 9 of 10 at the
    per-cohort radius (4.5–5.1); every abstention is a master proved infeasible within
    70 s;
  - the networks explain 10–24% of the label variance;
  - the binomial noise plug-in is too small (out-of-fold residuals are 2.2–6.5 times
    it, from variation between trials), and correcting it only widens the set.
  Open: on cohort 50 separation certified the decision at R = 4.68 while its
  first-order r-hat is 0.38. A check of the [0,1] label box is pending before any
  sentence uses it. Decision for JS: drop R5, or keep one limitation sentence (real
  data with a feasible nominal and a tiny decision set leaves nothing to protect).
- *Robust objective (JS, 2026-12-04: try it; framing open).* On pricing2, the one
  learned objective: FO-CP with revenue as an epigraph output (t <= r(x; theta(y+Delta))),
  joint radius over demands and revenue (shared Poisson noise), plus objective-only and a
  scale frontier (`experiments/probe_robobj.py`). Proposed framing: not a feasibility but
  the optimizer's curse on the objective. Report the true revenue, the promise gap
  (promised t* minus true or clean revenue), and how often the promise is kept. Whether
  it changes true revenue or only makes the promise honest decides where it goes in the
  paper.
  **Result (job 31614178, commit 365337d; 100 redraws):** it makes the promise honest
  and leaves true revenue unchanged.
  - Protecting revenue alone leaves the decision in place in 99 of 100 runs; the
    promise drops by about 4% and is kept in 100% (truth) / 99% (clean).
  - The nominal's promise is kept in 50% / 19% of runs.
  - Constraints-only FO-CP promises about 1% too much and keeps it in only 24% / 31%.
  - Protecting both, at s = 1: the promise is kept in 100% / 100%, at 9.27% revenue
    lost against 8.86% for constraints only (+0.55 ± 0.08 paired).
  - The frontier at 0.5 and 0.75 likewise costs 0.15 to 0.3 points more than
    constraints-only.
  - The joint radius is 1.2% above the constraints-only radius.
  - Caveat: at s = 1 only 81% of runs are proved optimal, which fails the time-limit
    rule.
  Proposed for the paper: an optional certified lower bound on a learned objective,
  nearly free on top of FO-CP; one paragraph on pricing, not a fifth feasibility.

**Mode.** Remaining runs, then the paper rewritten from the outline (likely from
scratch). The outline stays the method reference; this section replaces the
"Sequence" for what is left. JS adopted the 2026-12-03 proposals: no bias fix, the
certified level as the a posteriori statement, pricing2 replaces pricing, and the story
below. No further theory time on the wrapper (experiments on it are fine).

**The story.**
1. *Target without tuning.* FO-CP at its prescribed radius (plain radius (c)) is the
   only method that reaches its target against the truth on every instance, at the
   optimizer's own decision. C-MICL and split conformal miss on the reactor and WFP;
   the wrapper's level at a fixed a depends on the instance.
2. *Competitive at equal feasibility, not the cheapest.* The wrapper with a read off
   the oracle is cheaper on the reactor and on pricing2 at 0.95; no theory supplies
   that a (discussion paragraph: scenario theory plus a bootstrap pivot would need
   about 80 to 950 networks in the MIP).
3. *The price of no tuning* is the radius's sup over the domain: small on the reactor
   and WFP, large on the grid and pricing2, where the radius has slack. Only the grid
   is nearly linear (measured, `probe_linearity.py`, 2026-12-16).
4. *The check at x*:* the certified level P(W > r̂(x*)) is valid under selection
   (never below the observed rate in any bin, on any instance) but loose; the
   fresh-retrain estimate is not valid under selection.
5. *Limitations, with evidence:* bias (the bias margin and the hull do not pay;
   a larger radius is cheaper), and conservatism where the radius has slack.

**Numbers behind it** (truth feasibility, cost as each instance reports it;
FO-CP at s = 1 × plain R; equal feasibility interpolated along each method's own
parameter, the wrapper's a read with the oracle):

| instance | FO-CP as prescribed | truth 0.9: FO-CP / best other | truth 0.95: FO-CP / best other |
|---|---|---|---|
| reactor ODE arm | 0.96 at 4.8% | 4.2% / wrapper 3.5% | **4.7%** / wrapper never, margin 7.7% |
| reactor net arm | 0.97 to 0.98 | 3.6% / wrapper 2.5% | 4.4% / wrapper 3.0% |
| WFP | 0.95 at 4.2% | **3.8%** / margin 3.9% | **4.2%** / margin 4.3% |
| grid | 1.00 at **12.3%** | 4.0% / wrapper 4.0% | **4.5%** / margin 4.9% |
| pricing2 | 1.00 at 8.9% | **3.0%** / wrapper 3.05% | 4.3% / wrapper 3.4% |

**Superseded by the paper's tables (2026-12-03, `experiments/paper_results.py`):** the
equal-feasibility numbers now use only settings that pass the time-limit rule, and only
plain-R FO-CP rows. Pricing2's wrapper becomes 3.2% at both 0.9 and 0.95 (its a = 0.05
point fails the rule, so the a = 0 point at 1.00 is the first that reaches either level);
the grid's FO-CP becomes 5.2% at both levels (its s = 0.5 point is already at 0.99; the
s ∈ {0.25, 0.35} fill is R1), with the margin 4.4 / 4.9% and the wrapper 4.0 / 4.9%. The
other rows are unchanged to the first decimal. `paper/tables/equal.tex` is the reference.
**R2 done (job 31483848):** the reactor wrapper with P = 50 at a = 0 reaches 0.96 / 0.99
(ODE arm, truth / clean) and 1.00 / 1.00 (net arm), both at 4.1%, every solve proved
optimal (median 13 to 17 s). So the ODE arm's 0.95 entry becomes **wrapper 4.0%** against
FO-CP 4.7%: the oracle-tuned wrapper is now cheaper on both reactor arms at both levels,
and FO-CP is the cheapest at equal feasibility only on WFP (where the wrapper never reaches
0.9). The story (target without tuning; competitive, not cheapest) stands.

- **Correction (2026-12-03):** the grid's "6.7% as prescribed" quoted earlier is
  FO-CP at R_gap. At the decided plain radius (c) the grid costs 12.3% (1.00 / 1.00),
  and plain-R FO-CP's own frontier stops at s = 0.5 (0.99, 5.2%). The grid's
  equal-feasibility FO-CP numbers above read the R_gap rows as smaller-radius FO-CP
  points (the same algorithm at radius s × R_gap, about 0.6 s × R); R1 makes that clean.
- Grid FO-CP needs no rerun for the budget: median 89 s, every run converged and
  every master proved optimal, so the 1-hour budget never binds.

**Remaining runs** (each small; cluster, preemptable or quicktest per CLAUDE.md):

| # | Run | Why |
|---|---|---|
| R1 | FO-CP frontier fill at plain s × R: pricing2 s ∈ {0.6, 0.65} under the budget settings (`focpsb60c`); grid s ∈ {0.25, 0.35} (or report FO-CP over its radius value, merging the `focp_gap` rows); margin fill on pricing2 (0.75σ) | the 0.95 numbers rest on straight lines between points far apart (pricing2: s = 0.5 gives 0.91, 0.75 gives 0.99); frontier figures need points in the 0.85 to 0.97 range |
| R2 | Wrapper consistency: the same settings on all four instances (P = 20 over a ∈ {0, 0.05, 0.1, 0.2, 0.3}, P = 50 at a = 0, 1-hour limit). Missing: the reactor's P = 50 at a = 0 (W3, both arms) | one wrapper protocol in every table |
| R3 | Estimated σ (recipe step 1) on the grid and pricing2 (the reactor and WFP have it); JS's call on the df-corrected σ̂ | the recipe as a practitioner would run it |
| R4 | Audit: every reported row under the 1-hour, 6-core protocol or shown not to bind; one compute table | the time-limit rule in the paper |
| R5 | Decision first (JS/DB): real chemotherapy (outline 6.3) in or out; if in, networks per outcome and FO-CP with a joint radius are not built | scope |

**Status (2026-12-03, afternoon).** R1 to R4 submitted (jobs in `notes/progress.md`);
also C-MICL with a standardized width on the grid and pricing2 (jobs 31484295/96),
because as published its width net is ≤ 0 at calibration points in 1,096 of 1,200 grid
solves (no prescription). R5 not built (JS's call). `paper.tex` rewritten from scratch
on main: Problem (the robust constraint over the training labels); Section 3, the RC and
its guarantees (Theorem 1, closed-form and scenario radii, joint radius, certified
level); Section 4, FO-CP, radius (c), the recipe, the status of the theory; Sections 5–6,
design and results with tables and figures from `paper_results.py`; Discussion (wrapper
and scenario theory, localized radius, classification); appendix proofs, formulations,
the RC on the reactor, compute. JS's earlier `.tex` edits are on branch
`js-tex-edits-2026-12-03`. Not drawn: Figure 1 (feasible regions).

**R1, R3 and C-MICL standardized width done (jobs 31483841–47, 31484295/96).** All
runs pulled; every new setting has its 100 runs, and the pulled files only add rows to
the committed ones. Equal feasibility against the truth (0.9 / 0.95), from
`paper/tables/equal.tex`:
- Grid: FO-CP 3.7 / 4.5%, margin **3.6 / 3.9%**, wrapper 4.0 / 4.9%, C-MICL never.
- Pricing2: FO-CP 3.0 / 3.7%, margin **2.7 / 2.9%**, wrapper 3.2 / 3.2%, C-MICL 5.0 / 6.9%
  (standardized width 5.1 / 11.4%).
The R1 fill added the margin at m = 0.75 sd on both, and that point makes the margin the
cheapest there. So FO-CP is the cheapest only on WFP. The wrapper is cheapest on the
reactor arms and the margin on the grid and pricing2, with FO-CP 0.1 to 1.4 points
behind. The claim "meets its target without tuning, competitive at equal feasibility"
stands; the abstract and introduction now say a margin or the wrapper, tuned on the
truth, is cheaper on four of five settings.
Estimated σ (R3): σ̂/σ medians 1.05 (grid) and 1.11 (pricing2); FO-CP with σ̂ stays at
1.00 for 13.4% (grid) and 10.1% (pricing2). Both pricing2 FO-CP rows fail the time rule
narrowly (94% and 93% proved optimal).
C-MICL standardized width: it does not repair the grid. The quantile is still infinite
in 574 of 1,200 solves (1,096 as published): every run at α ≤ 0.05, 82 of 100 at
α = 0.1. On pricing2 it is no better than published. The grid's single-problem
baselines ran at 300 s on one core (not the hour); this bound only for C-MICL, and
its 318 solves that reached 300 s (308 standardized, 10 published) were rerun under
the hour on six cores (job 31528557, 2026-12-03): 251 close, 67 still reach the hour.
The standardized width now prescribes in 18 of 100 runs at α = 0.1 (was 9) and passes
the time rule only at α = 0.5 (two-sided); its true feasibility is below 0.5 at every
level, so it never reaches 0.9 and no conclusion changes.

**R4 done (job 31483849).** The ten reactor and diet FO-CP runs where the old
protocol (one core, 120-s masters, 20 rounds) could have bound were rerun under the
1-hour, 6-core budget: nine converge, one (reactor ODE arm, redraw 86, plain radius)
uses the hour and returns its certified fallback, which is feasible against the truth.
No table's feasibility or mean cost moves at the precision reported; the share proved
optimal rises (ODE arm 0.98 → 0.99, network arm 0.99 → 1.00). `paper_results.py` uses
the `_b` reruns (`USE_BUDGET_RERUNS`).

**Decided (JS delegated to Claude, 2026-12-03; JS to review).** (1) Estimated noise
level: the out-of-fold estimate; the df-corrected in-sample estimate stays a
recorded cross-check, not in the paper. (2) C-MICL's standardized-width variant is
reported beside the published one in the prescribed and equal-feasibility tables,
labeled as ours; the published one stays the primary C-MICL row. (3) The RC on
affine models stays in the appendix. (4) No Figure 1: tried a slice of the reactor
(redraw 44, sweep-gas flow × temperature through FO-CP's decision, ODE on a grid).
The violations are a fraction of a benzene unit, both decisions sit on known
constraints, and on the slice the nominal model's cheapest design is feasible against
the truth (50.6), so the slice does not show the failure. The plane through both
decisions is almost entirely outside the known constraints.

**Writing** (rewrite from the outline): Sections 1 to 7 per the outline. Figures
(no Figure 1, see above): one frontier plot per instance (actual
points per method, truth and clean panels); certified-level calibration. Tables:
prescribed settings per instance (clean, truth, cost, time, share proved optimal);
equal feasibility (from the plots). Theory: what is proved (Theorem 1 and
corollaries) vs first order (radius (c) for networks, T8; FO-CP's guarantee) vs
drafted and unchecked (T1, T3, T6, T7); the certified level (T6) carries Section
6.2. Discussion: the wrapper paragraph (verify Campi and Garatti 2008, 2011 and
Campi, Garatti and Ramponi 2018 before citing), a localized radius (sup over the
decisions that cost no more than a known-safe design) as future work, bias,
conservatism where the radius has slack. The first pricing instance is dropped from the paper entirely
(JS, 2026-12-03). The rewrite's structure is the writer's call; the list above is a guide.

## Decisions

Since the meeting with DB (2026-11-16):

- Finalizing (JS, 2026-12-03): remaining runs, then the paper rewritten from the
  outline ("Finalization" above). Until then (DB, 2026-11-16): outline and plan only.
- One paper, two methods. The RC covers models affine in their labels. FO-CP
  (cutting planes with first-order separation; DB's sketch is
  `c:\Users\jsitu\Downloads\robust-cl-cp.jpeg`) covers any model trained by a
  differentiable loss. The paper does not call FO-CP non-parametric, since it
  needs a differentiable training map. The two methods share the constraint
  form, not the radius argument.
- Semi-synthetic instances first, real data last, taken from instances used
  in the optimization literature rather than new constraints on the reactor.
  Order: reactor (SS1); WFP as regression with its closed-form truth; the
  grid and pricing (SS2 dropped, JS 2026-12-01); real chemotherapy. Workload
  dispatching is optional. Classification comes after regression.
- The objective stays nominal; a robust objective (epigraph) is deferred.
- Every part of FO-CP is prior work (bilevel label poisoning, influence
  functions, cutting sets with local oracles); the combination was not found
  (`paper_a_literature.md`, "FO-CP, robust-optimization machinery and
  instances"). The two closest papers, Kinsey et al. 2022 and Zhang, Amin and
  Perakis 2026, were read in full on 2026-11-19: both learn the objective over
  a known feasible set, with no robust constraint.
- Split conformal appears only in the as-prescribed comparison (2026-11-28).
  With its level read by the oracle it is a constant margin on the 80%-row
  model whose size varies run to run, so in the equal-feasibility comparison
  the constant margin stands for both (F2 frontier: within 0.1 to 0.6
  points). The wrapper's rows with a > 0 wait for the final experiments,
  with a longer MIP limit.

From 2026-11-14 and earlier, still in force:

- Experiments lead, at about 40% of the paper. Theory is one section, with
  proofs in the appendix.
- The paper stands alone; C-MICL is one of three baselines, not the frame.
- Each problem's model (class, architecture, hyperparameters) is fixed before
  the pipeline runs. **Changed 2026-11-28:** the hyperparameters are chosen
  as a practitioner would, by 5-fold CV (argmin of the CV MSE) on one pilot
  noise draw outside the redraws, then held fixed across the redraws: the
  network's α (done) and now the tree families' grids (`probe_rc_trees.py
  --stage cv`). We do not copy Ovalle et al.'s fixed settings (they did not
  copy OptiCL's either); their settings stay as an "as published" row.
  **Ranges and an MIO screen (2026-11-28):** the grids cover what Ovalle et
  al. and Maragno et al. used (trees up to 500 × depth 8 for GBM, 100 × 8
  for RF, LinearDT depth ≤ 8; networks (5,) to 3 × 64), and a size or
  architecture enters the CV only if the NOMINAL MIO solves to optimality
  (or is proved infeasible) within 60 s on 5 cost vectors. Nominal only: the
  model is fixed before, and independently of, the robust method, so every
  method embeds the same model; each method's solve time (RC, FO-CP master,
  C-MICL) is a reported result, not a filter. CV picks among the admissible.
- Ovalle et al.'s 100 cost vectors, with the noise redrawn for each. Their
  feasibility rate is over cost vectors, our probability over the noise.
- One model per comparison: each baseline embeds the same model as the
  method it is compared with.
- The guarantee is against the clean-label model. The paper says so in a
  remark, measures the gap to the truth, and gives a Lipschitz margin in an
  appendix if T5 is proved.
- The RC's headline radius is the simulated one (T1).
- Means with standard errors, no formal tests. Feasibility is over solved
  runs, with the fraction solved beside it.

Decided 2026-11-29 (JS): no single lead model for the reactor. The RC is shown
across model families affine in their labels (cubic ridge, trees, frozen
network) and FO-CP across smooth models; this closes the lead-model question
(Results of job 29141177).

**Decided 2026-11-29 (DB, meeting): focus on regression with neural networks
and FO-CP, on three examples**: the reactor, WFP, and a third, chemotherapy or
another instance. This sets the paper's main line and supersedes the JS
decision above for it. Open: the RC's place (FO-CP's closed-form case for
affine models, a supporting section, or an appendix) and whether the tree
results stay as supporting evidence.

**Third example, proposed 2026-11-29 (Claude at JS's request; JS to
confirm): SS2, semi-synthetic chemotherapy, with networks and FO-CP**,
behind a go/no-go probe (P2-net, "Third example" below). If P2-net says
no-go, the fallback is UCI concrete mix. Why chemotherapy: it is the only
candidate that tests what the reactor and WFP do not (five learned
constraints at once, per-arm binomial noise that is heteroscedastic and
non-Gaussian, n = 320, a decision per patient cohort), it is DB's own
application (Bertsimas et al. 2016) and OptiCL's, and its data, protocol and
judge are already in the repo. Concrete would be a third single-constraint,
homoscedastic Gaussian instance; workload dispatching's simulator and the
oil-well data are not public (`paper_a_literature.md`, "Instances").

**SS2 dropped (JS, 2026-12-01)**, after the certified-fallback pilot (job 31094168): the
multi-constraint examples are the grid and pricing.
**Decided 2026-11-30 (JS): SS2 is the third example, on the proposed design**
(P2-net GO; "Third example" below). Also agreed: (a) the time-limit rule
(Q5) for every final table: a setting is reported only where at least 95%
of runs are proved optimal, with the limit stated, and incumbents of
unfinished runs counted separately; (b) a robust σ̂ for recipe step 1 is
worth a look before the final runs (WFP had two failed fold fits).

**Decided 2026-11-30 (JS), SS2 design and the saddle fix.** (a) As the
protocol uses it, one set of models per noise redraw prescribes for every
test cohort (only the context changes): per redraw, one fit and one radius
(c) over the union of all 96 cohorts' slices (main result: one radius holds
for every cohort at once), with each cohort's own radius beside it; standard
errors by redraw. This replaces "redraw k with cohort k". (b) Saddle fix A:
θ₀ is the cold fit polished to a local minimum (tight L-BFGS-B, then a step
off any remaining negative curvature; `probe_focp.polish`), because the
implicit gradient and radius (c) assume a minimum. Checked on the reactor
by a paired rerun (20 redraws per arm, jobs 31085474/80). (c) SS2's
relabelings are kept in [0, 1].

## What the paper has to show

H1 to H3 are the RC's, H4 is FO-CP's. The last column is our own go/no-go
and does not appear in the paper.

| # | Claim | Experiment | No-go |
|---|---|---|---|
| H1 | At its simulated radius for ε = 0.1, the RC reaches 0.9 ground-truth feasibility with no tuning, where the nominal decision does not | E1 | nominal already near 0.9, or the RC below it |
| H2 | At equal ground-truth feasibility, the RC has the best objective among the constant margin, the wrapper and C-MICL | E1 | another method is cheaper at 0.9 |
| H3 | With five learned toxicity constraints, the RC certifies a regimen at the target level for more cohorts than any baseline, gives every other cohort its best-certified regimen (or protects a fraction of the constraints), and names the cohorts no regimen can be certified for. SS2 first (P2), then real data (E2) | P2, E2 | a baseline certifies at least as well at the same level |
| H4 | For a network trained end to end, FO-CP at its prescribed radius reaches the target against the truth on every instance with no tuning (recast 2026-12-03 from "cheapest at equal feasibility": it is competitive there, and the oracle-tuned wrapper is cheaper on the reactor and pricing2) | F2 | radius (c) cannot be computed, or ascent adds nothing beyond the linearized step (F1) |

How the margins differ:

| Method | Varies with `x` | Source of the margin | Models embedded | Rows used to fit |
|---|---|---|---|---|
| Constant margin | no | chosen by the user | 1 | all |
| Split conformal | no | quantile of held-out residuals: one-sided `ĥ − y` (JS 2026-11-29: only `ĥ ≥ b` binds), the published two-sided score beside it. Run 2026-11-29: at α = 0.1 one-sided gives 0.76 against the clean-label model on WFP and 0.76 against the truth on the reactor's ODE arm (two-sided 0.91 and 0.89): its marginal guarantee does not hold at the optimizer's decision | 1 | 80% |
| Wrapper | implicitly | disagreement of P bootstrapped models | P | all (resampled) |
| C-MICL | yes | a second model fitted to the first one's residuals, scaled by a conformal quantile | 2 | 80% |
| RC | yes | computed from the fitted model and training inputs | 1 | all |

C-MICL's margin also varies with x. Ours is computed rather than learned,
holds at `x*`, and needs one model. C-MICL's width can pick up model misfit,
which `‖s(x)‖` cannot.

## FO-CP

### Uncertainty set

One ellipsoid per outcome, as in the RC: `‖Σₖₖ^{-1/2}Δyₖ‖ ≤ Rₖ`, with one
entry of `Δyₖ` per training row of outcome k and `σᵢₖ²` on the diagonal (the
RC is constraint-wise: Ben-Tal, El Ghaoui and Nemirovski 2009, Sec. 1.2). At
equal R this gives the same robust constraints as one ellipsoid over all
outcomes, and the model-free radius is smaller. A constraint containing
several outcomes' models gets one set over those outcomes' labels.

### Algorithm (settled 2026-11-19)

`T(y)` is the training map, `ĥₖ(x; y)` the prediction of `T(y)`, `Cₖ` the
stored cut models for constraint k, and `zₖ ∈ {0, 1}` whether k is protected.

0. Compute the radius R before the loop (Radius, option (c)).
1. Set `Cₖ = ∅`. The first master solve is then the nominal problem.
2. Master: `min cᵀx` s.t. `ĥₖ(x; ȳ) ≤ bₖ` for all k; `ĥ(x; θ) ≤ bₖ − τ`
   for every `θ ∈ Cₖ`, enforced only if `zₖ = 1` (big-M);
   `Σₖ zₖ ≥ ⌈pK⌉`; `x ∈ X`.
3. Separation at `xᵗ`, for each k with `zₖ = 1`: maximize `ĥₖ(xᵗ; ȳ + Δy)`
   over `‖Σₖₖ^{-1/2}Δy‖ ≤ R` by projected gradient ascent (Separation). If
   the maximum exceeds `bₖ`, add `T(ȳ + Δy*)` to `Cₖ`, at most one cut per
   constraint per iteration. Cuts are per constraint rather than DB's
   weighted ReLU sum, because per-constraint cuts are deeper and have no zero
   gradient.
4. Cuts accumulate and are never removed. A constraint the master stops
   protecting keeps its cuts, switched off by big-M. Removing cuts would
   allow cycling, and the convergence argument for discretization
   (Blankenship and Falk 1976; to check) needs a growing cut set. The master
   grows by one embedded network per cut.
5. Stop when an iteration adds no cut, or after 20 master solves (reported
   as not converged). Then attack the final decision a posteriori.

τ uses restriction of the right-hand side (Mitsos 2011; to check): cuts are
enforced at `bₖ − τ` and separation tests against `bₖ`, so exact separation
would certify robust feasibility at `bₖ` after finitely many cuts, given a
point strictly feasible by τ. τ = 0.05σ to start; F0(iii) takes τ → 0. τ
must exceed the noise in evaluating a retrained prediction (F0 measures it);
Gurobi's tolerances are far smaller. The separation is local, so stopping
certifies nothing by itself (Mutapcic and Boyd 2009).

The a posteriori attack uses the zero start plus 20 random starts, up to 50
accepted steps each, with the step length halved down to R/256. It reports,
in σ units, the violation gap `(max ĥₖ − bₖ)/σ` and the separation gap (the
attack's maximum minus the loop's last maximum at the same x).

Protected set (Gorissen et al. 2015, "K out of N", plus the nominal rows):
whichever constraints the master protects, a protected constraint is
violated only if the noise leaves its set (`Wₖ > Rₖ` for the RC's radius,
`‖Σₖₖ^{-1/2}eₖ‖ > Rₖ` for the model-free one). [to prove: short]

### Training map

- Every fit starts from one fixed `θ₀` (the nominal fit), so `T` is a
  function of the labels.
- scipy L-BFGS-B on the exact sklearn objective (`probe_focp.py`), stopped
  by the relative change in the loss (scipy's default ftol), not a gradient
  tolerance: a ReLU network's minimizer sits on kinks, where max|grad|
  stalls near 1e-3 while the loss is flat to 8 digits (F0, 2026-11-19). A
  fit that hits the iteration cap (20,000) is discarded. The map is
  deterministic, but not exact: on the repo's α = 0.01 network, retraining
  on the same labels moves h(x*) by 0.04 flow units (0.002 at α = 1).
- Labels are standardized with constants fixed from `ȳ`. The probe
  standardizes each label vector by its own mean and sd
  (`probe_rc_ridge.py:106`), which is not affine.
- The clean-label reference is `T(y*)`; the cold-start fit on `y*` used in
  R1 to R4 is reported beside it.

### Separation

- Gradient by implicit differentiation,
  `∇_Δy ĥ(xᵗ) = J (H + λI)⁻¹ ∇_θ f(xᵗ; θ)`, one linear solve. Dead ReLUs
  make H singular, hence the damping: start at `λ = 10⁻⁴ tr(H)/p`
  (p weights); F0(ii) keeps the smallest λ in `{10⁻⁶, …, 10⁻³} × tr(H)/p`
  at which the implicit and finite-difference gradients agree (cosine
  ≥ 0.99, norms within 5%).
- Whitened coordinates `z = Σₖₖ^{-1/2}Δy` turn the set into the ball
  `‖z‖ ≤ R`, with gradient `g̃ = Σₖₖ^{1/2} g`.
- Step: try `z′ = Proj_R(z + ℓ g̃/‖g̃‖)` with ℓ = ∞ (the jump to
  `R g̃/‖g̃‖`), then ℓ = R, R/2, …, R/32. Accept the first z′ whose retrained
  prediction exceeds the current one by at least 0.001σ; if none does, the
  start ends. At most 20 accepted steps per start.
- Starts: zero, whose first step is the linearized direction; the stored
  relabeling of k's tightest cut at `xᵗ`, if `Cₖ` is not empty; four random
  points on the sphere `‖z‖ = R`.
- Every iterate is a retrained model, so the cut candidate needs no separate
  confirmation.

For a model affine in its labels the gradient is `s(x)` and the first step
gives `R s(x)/‖s(x)‖`, the RC's cut. On a network the first step is the RC
on the linearized network (Koh and Liang's influence). Retraining the whole
network avoids the honest-fitting problem that broke the last-layer RC under
standard fitting (R3: 0.76 against 0.90). The old random bank becomes an
ablation of the separation (F1).

Cost: starts × steps × (retraining + one linear solve), per protected
constraint, per iteration. Separations depend on `xᵗ`, hence on the cost
vector, so they are not shared across the 100 cost vectors. Each cut on the end-to-end network adds a ReLU embedding
(64 binaries for the (32, 32) network) to a master whose single solve
already takes 15 to 100 seconds. The F2 pilot measures this.

### Speed-ups (planned 2026-11-29)

Separation is 98% of the loop (reactor ODE arm, 659 iterations: master
median 0.7 s, separation 141 s). The model stays the one CV picks (JS). The
reactor's (32, 32) network is the case that needs it; WFP's (10, 5) loop is
131 s median already. Profile of one ascent step (laptop, warm, BLAS and
torch at one thread as on the cluster; redraw 0; p = 1,281, n = 1,000):

| Piece | Time |
|---|---|
| Hessian, `torch.func.hessian` (fastest exact route; reverse over reverse 2.8 s) | 2.2 to 2.6 s |
| mixed derivative `L_θy` by autograd (closed form: 0.02 s) | 0.95 s |
| eigendecomposition | 0.5 s |
| one retrain (jump to the sphere `‖z‖ = R`) | 0.3 s |
| matrix-free alternative: Lanczos for `λ_min`, then CG on `H + λI` | 8.5 s + 1.9 s (gradient cosine 1.0 with the exact one) |

First calls in a process, or BLAS left multi-threaded, measured 5 to 9 s
for the Hessian; a cluster node measured 6.7 to 8.9 s for a cold
Sensitivity. So a step is mostly the Hessian, and a matrix-free solve is no
faster: the damping needs `λ_min`, Lanczos converges slowly on the cluster
of near-zero eigenvalues (dead units), and `H + λI` has condition number
27,000. Four torch threads cut the Hessian to 1.2 s, but on some cluster
nodes four threads made a retrain 33 to 120 times slower (memory
`cluster-torch-and-sync`), so threads are not the route.

| # | Speed-up | Changes the result? | Check |
|---|---|---|---|
| S1 | Starts in parallel, one process per start at one thread (6 cores per task; the attack's 21 starts too) | no: each start runs the same operations; the best start is picked in the same order | **passed 2026-11-29**: bit-identical to the serial code, locally and on a cluster node; 6 starts × 3 steps take 120 s serially and 24 s with a warm pool (5.0×; 32 s with the pool's start-up), job 30996996. 24 GB per task: each worker's vectorized Hessian peaks near 2.5 GB (8 GB was OOM-killed, job 30996724) |
| S2 | Exact derivatives by cheaper routes: `L_θy = −Jᵀ/(n·sd)` in closed form (J the network's output Jacobian on the training rows), the Hessian by the fastest autograd route | to rounding; retraining is chaotic, so paths can diverge as they do across nodes | gradient cosine ≥ 1 − 10⁻¹²: **passed** (1 − cosine ≤ 4·10⁻¹⁶; a warm step 3.6 → 3.1 s). Paired F2 at s = 1 with S1, 20 redraws per arm against the frontier's s = 1 runs on the same θ₀ (job 30997446; `compare_f2_fast.py`): **passed**. Rates unchanged (clean 1.00 / 1.00; truth 1.00 / 0.95 → 1.00), feasibility verdicts agree in 39 of 40, paired cost difference +0.06 and +0.00 points (sd 0.3 to 0.4), decisions differ (chaotic retraining). Loop median 13 to 14 → 2.5 to 2.9 min. Default since then |
| S3 | Gauss-Newton matrix `JᵀJ/n` + the L2 term in place of H in the search direction (PSD, about 1 s per step) | yes: a different direction. Cuts stay valid, since every iterate is a retrained model, but ascent may find milder relabelings | F1's protocol: worst retrained prediction against the exact-Hessian ascent at the same decisions. Only if S1 and S2 leave the reactor loop above 5 minutes |
| S4 | Stop a non-final separation at the first start whose relabeling violates by at least τ; run every start only when none does | yes: weaker cuts, maybe more iterations; the final check is unchanged | paired F2 rerun as for S2 |

**Outcome (2026-11-29):** S1 + S2 bring the reactor loop to a median 2.5 to
2.9 minutes (max 22 to 28) on 6 cores, below the 5-minute bar, so S3 and
S4 are not needed. New FO-CP runs use `FOCP_WORKERS=6` with 24 GB per task
(`submit_f2_fast.sh`). Pairing caution: the original `f2_*.json` of pilot
redraws 0 to 9 and of requeued tasks used another θ₀ (only 6 and 11 of 20
nominals match the stored fits); pair new runs with the `_s1` frontier runs.

**GPU (benchmarked 2026-11-29, jobs 31004888-90).** One step's derivatives
(Hessian, eigendecomposition, `L_θy`, implicit gradient) in float64, against
one CPU thread on the same node:

| GPU | CPU | GPU | Speed-up | One retrain, CPU / GPU |
|---|---|---|---|---|
| A100 | 3.78 s | 0.042 s | 91× | 0.11 / 0.13 s |
| H100 | 1.92 s | 0.028 s | 68× | 0.07 / 0.10 s |
| L40S (`pi_dbertsim`'s type) | 2.47 s | 0.073 s | 34× | 0.08 / 0.08 s |

Agreement with the CPU to 4·10⁻¹⁵ (Hessian), 1 − cosine ≤ 4·10⁻¹⁶
(gradient). Retraining gains nothing: L-BFGS-B makes a few hundred
latency-bound loss calls (1 to 2 ms each on either device). So a GPU removes
the derivative cost and leaves separation bounded by retraining.
`FOCP_DEVICE=cuda` (derivatives on the GPU, retraining on the CPU) needs a
CUDA torch, which `robcl_env` lacks: the test venv `~/gpu_test/.venv` has
torch 2.15.0+cu132 with `robcl_env`'s other versions. **End-to-end (job 31008422, one
L40S, 6 workers sharing it, redraws 0 to 9 per arm):** loop median 0.4 min
(max 1.2 and 1.9) against 2.2 to 2.5 min for 6 CPU workers and 13 to 14 min
for the original serial code (6 to 7× and about 27×). Rates identical
(clean and truth 1.00 on both arms), feasibility verdicts agree in 20 of 20
with the CPU runs, paired cost difference −0.02 and −0.05 points (sd 0.2).
The 20 runs took 11.5 minutes in one job. Two functorch pitfalls, fixed: the
device copy of the inputs must exist before any transform, keyed `cuda:N`
(jobs 31005856, 31007354). **Recommendation:** FO-CP runs on one GPU per
task with 6 workers (`submit_f2_gpu.sh`); `mit_preemptable` had free A100,
H100 and L40S GPUs when `pi_dbertsim`'s two L40S nodes were queued.

Not pursued: fewer starts (a random start gives the worst relabeling in 58
to 61% of iterations), a smaller network (JS), multi-threaded torch (node
slowdowns). Report run time as wall time with the cores used, and CPU time
beside it, so the parallel rows are honest.

### Radius

Theorem 1 does not carry over. The RC's simulated radius (3.6σ on cubic
ridge) is far smaller than a ball containing the noise (`‖e‖ ≈ 32σ`). It
works because an affine model sees the noise only through `s(x)ᵀe`, and
FO-CP has no `s(x)`.

| Option | Radius | Guarantee | Status |
|---|---|---|---|
| (a) Model-free ball | `√χ²(n, 1−ε/K)` per outcome, whitened (union bound) | exact for any model, given exact separation | F−1 (job 29561590): 32.5σ at n = 1,000. Infeasible on cubic ridge in 100 of 100 redraws; on the frozen network 1.00 against the ODE at +15.7% of the objective range (simulated radius: +2.2%). Kept as the conservative reference |
| (b) Linearized subspace | `√χ²(d_eff, 1−ε)`, `Δy` in the linearized map's span | exact for affine maps only | closed-form check in F2 where d_eff is small; ≈ (a) if d_eff ≈ n |
| (c) Sampled W (chosen 2026-11-19) | below | exact for affine models, where it is Theorem 1's simulated radius; first order for networks (a parametric bootstrap) | F2's radius |

Radius (c): for N = 200 noise draws e′ (as for the RC), retrain on
`ȳ + e′` and compute
`W_c = max over x ∈ X of [ĥ(x; ȳ+e′) − ĥ(x; ȳ)] / ‖s̃(x)‖`, with s̃ the
linearized label sensitivity at θ̂ and X the whole domain. R is the
⌈(N+1)(1−ε)⌉-th smallest W_c. R depends on the data through θ̂ and
`s̃`, so with the noise redrawn per cost vector it is not one number for all
100 runs (unlike the RC on fixed features). Decided 2026-11-19: compute R on
the F2 pilot's 10 redraws; if its spread is small, reuse the largest value
for every run, otherwise compute it per redraw. Within a run, one R serves
every iteration. Each W_c is replaced by Gurobi's upper bound from Dinkelbach
iterations, as in `solve_W` (`probe_rc_ridge.py:252`). On the end-to-end
network each iteration is a mixed-integer cone program with two ReLU
embeddings, with `s̃(x)` linearized exactly within each activation pattern.
Enumeration or multistart gradient on x only warm-starts it, since alone
they understate R. The cost per draw is unmeasured (F2 pilot). Scenario
optimization, imposing about 361 retrained models, is not pursued.

### Probes

F−1 to F2 decide whether FO-CP is worth building fully.

| # | Question | Design | Decides |
|---|---|---|---|
| F−1 | Is radius (a) affordable? | `probe_rc_ridge.py --stage modelfree` at R = √χ²(n, 0.9) on `cubic` and `net_frozen`, 100 redraws | Done (job 29561590): no (Radius table) |
| F0 | Is the machinery right? | (i) Affine models: one step gives `R‖s(x)‖`. (ii) End-to-end network: implicit gradient against retraining. (iii) Loop on `net_frozen`: x* and objective converge to the RC's solution as τ → 0; record cuts | (i) passed; (ii) run in directional form; (iii) passed. Results below |
| F1 | Does ascent beyond the first step find worse relabelings? | End-to-end (32, 32), a few redraws, at the nominal x* and one robust iterate. Increase in the retrained prediction, in σ units, at equal R, for: the linearized step, multistart ascent, the random bank (B = 200), the true relabeling `Δy = −e`, cold restarts with other seeds. Also d_eff | Done (job 29667805): ascent adds about 20% over the linearized step; the random bank finds a tenth of either; cold restarts move ĥ about half as much as the worst case. Results below |
| F2 | Does FO-CP deliver on SS1, and at what cost? | Radius (c), with (b) as a check where d_eff is small. Pilot: 10 cost vectors, SS1(ii); then 100 cost vectors, both arms. End-to-end network: FO-CP, nominal, margin, wrapper, C-MICL (one model for all). `net_frozen`: FO-CP beside the last-layer RC. Judged against the clean-label model and the arm's truth | H4. Pilot (job 29709201), FO-CP on 100 redraws per arm (jobs 30384811, 30530397) and baselines with the frozen-network comparison (job 30532214) done: results below. Open: the wrapper at a > 0 (time limits), FO-CP over a radius grid |

## Instances

| # | Instance | Truth | Role |
|---|---|---|---|
| SS1 | Reactor, Ovalle et al.'s 100 cost vectors, σ = 2 | two arms, labels generated by (i) the ODE; (ii) a (32, 32) network fitted to noise-free ODE labels | arm (ii) has almost no model bias, so it tests label-noise protection alone; report the gap `ĥ(y*) − truth` |
| WFP | Palatable diet, regression (OptiCL; the most reused case in constraint learning) | OptiCL App. C.1's closed-form palatability function; its constants are unpublished, so recover them from the public 5,000 rows or ask the authors | second instance, both methods |
| SS2 | Chemotherapy, real covariates, five toxicity constraints | a fixed fitted model per outcome; binomial noise from arm sizes | the third example (proposed 2026-11-29): networks and FO-CP, five constraints, behind P2-net (Chemotherapy, "Third example"). The RC's P2 only if the RC stays in |
| — | Workload dispatching (48 constraints; EML, OptiCL, SurrogateLIB) | thermal simulator, apparently not public | optional |
| — | Student enrollment (JANOS, OptiCL) | fixed logistic model | later, with classification |

## Experiments

The number of displays is fixed once F−1 to F2 have run.

| # | Experiment | Problem | Design | Output | Section |
|---|---|---|---|---|---|
| E1 | Feasibility, cost and the radius | reactor (SS1) | RC on the lead model and FO-CP on the end-to-end network; 100 cost vectors, noise redrawn for each. RC at the pointwise, simulated and closed-form radii for ε ∈ {0.05, 0.1, 0.2} and on a radius grid. Constant margin, wrapper and C-MICL on the same model as the method compared, at their prescribed settings and over their ranges; split conformal at its prescribed α = 0.1 only. Nominal | Table 1, Figures 2–3 | 6.1, 6.2 |
| E3 | Second instance | WFP, regression | as E1, one ε, both methods | Table 3 | 6.4 |
| P2 | Several constraints, known truth | SS2 | RC; certified fallback against protecting a fraction p of the constraints | appendix or 6.3 | 6.3 |
| E2 | Real data | chemotherapy | Maragno et al.'s protocol. RC with the joint radius over the test cohorts' treatment slices, certified fallback where infeasible; margin, wrapper, C-MICL and nominal on the same fixed models, each decision given its certified level | Table 2 | 6.3 |

Appendix, one table each, on the reactor: A1, standard against honest
fitting for a forest; A2, non-Gaussian noise (Student-t, uniform); A3, cubic
ridge, where the theorem holds with no caveat (unless it becomes the lead
model).

### Wrapper reruns (planned 2026-11-29)

The wrapper at a = 0 is the cheapest method at 0.9 against the truth on the
reactor (3.5%, against FO-CP's 4.2% / 3.6%), its a > 0 rows hit the 120 s
limit in 19 to 62% of runs, and it was never run on WFP, which is OptiCL's
own instance. Both reruns use the same network as FO-CP (one model per
comparison) and the same master (no trust region).

| # | Run | Design | Output |
|---|---|---|---|
| W1 | Reactor, a > 0 at a longer limit | `probe_focp.py --stage f2_wrap`: the stored bootstrap fits of job 30532214 (`f2base_*_fits.npz`, never refit), a ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}, limit 3,600 s, a callback logging every incumbent and the bound, so the rate under any shorter limit can be read off one run. Pilot: 10 redraws per arm (`mit_preemptable`); full 100 per arm if the pilot's median solve is under about 20 minutes | the wrapper's curve in the equal-feasibility table; time to optimality against a, which feeds Q5. **Done 2026-11-29 (jobs 30996628, 31000623)**: cheapest at equal feasibility wherever it reaches the level (truth 0.9: 2.5% / 3.5% against FO-CP 3.6% / 4.2%), never 0.95 vs the ODE truth; a read with the oracle (0.09, 0). Q5: short limits inflate feasibility; ≥ 93% optimal at 600 s for a ≤ 0.1 |
| W2 | WFP, new | `probe_wfp.py --stage wrapper`: P = 20 networks of the CV architecture ((10, 5), α = 3), each a cold fit on a bootstrap half sample with replacement (Maragno et al., Sec. 4.4.1), a ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5} (covers OptiCL's {0, 0.1, 0.2, 0.5}), same limit and log, 100 redraws, judged against the clean-label network and the true palatability | **done 2026-11-29 (job 30996678)**: every solve optimal in under 190 s; a = 0 reaches 0.92 against the clean-label model and 0.77 against the truth at 2.6%, so the wrapper never reaches 0.9 against the truth on WFP (FO-CP 0.95 at 4.2%; margin 0.9 at 3.9% in hindsight) |
| W3 | Optional: the wrapper above a = 0 | P = 50 at a = 0 on the reactor, to see whether the wrapper reaches 0.95 against the truth (a = 0 with P = 20 stops at 0.90 on the ODE arm, so it has no point at 0.95) | the 0.95 row; decided after W1. **WFP done 2026-11-29 (job 31014998):** P = 50 at a = 0 reaches 0.97 / 0.89 (clean / truth) at 3.1%, below the margin's 3.9% at 0.9 vs truth. Next: FO-CP on WFP over a radius grid for the equal-feasibility comparison; vary P in the tables After the dead-fit fixes (39 dead bootstrap networks refit, job 31077168): 0.97 / 0.89 at 3.0%; redraw 66 is solved, so every wrapper setting is 100% optimal |

The 3,600 s limit is for measurement. Q5 settled 2026-11-30 (JS): a setting
enters a final table only where at least 95% of its runs are proved optimal
(or proved infeasible) at the stated limit; incumbents of unfinished runs
are counted separately. Applied to every existing result
(`experiments/q5_optimal.py`): 14 of 159 settings fail, all the reactor
wrapper (every a > 0 at 120 s; a ≥ 0.3 at 3,600 s, 84 to 94% optimal).
The equal-feasibility points at 0.9 and 0.95 use a ≤ 0.1, which pass at
3,600 s, so W1's reading stands. FO-CP's masters (98 to 100%), C-MICL at
α = 0.02 (96 to 98%) and every WFP setting pass.

Cut: baselines on two model classes; forest runs on the reactor other than
A1; sample-size, heteroscedastic-noise and cross-validated-ridge checks;
Bonferroni as a reported result (it stays in the theory); the
width-at-the-optimum comparison with C-MICL.

## Results

### Probe F0 (2026-11-19, local)

`experiments/probe_focp.py`; outputs `results/paper_a/prelim/f0_*`. Redraws
0 to 2, Ovalle et al.'s cost vectors 0 to 2, σ = 2, R = 3.59σ.

- F0(i) passes. On cubic ridge and `net_frozen` the generic implicit
  gradient equals `s(x)` (relative error ≤ 4e-14), one ascent step lowers h
  by exactly `R σ ‖s(x)‖`, and no second step is accepted.
- F0(ii) as written (per-row cosine ≥ 0.99 against finite differences) is
  not measurable on the end-to-end network: one label of 1,000 moves h(x*)
  by about 0.005 to 0.05, while retraining on the same labels moves it by up
  to 0.09 (the training map's own drift). Central differences at different
  steps disagree (cosine 0.15 to 0.8). The test was run instead along whole
  directions, which is how the ascent uses the gradient:

| | α = 0.01 (repo) | α = 1 |
|---|---|---|
| Drift of T at x* (same labels) | −0.02 to −0.09 | ≤ 0.002 |
| Drop of h(x*) along −g at t = R | 5.5 to 8.2 | 1.4 to 2.3 |
| Same, as a fraction of the linear prediction | 0.87 to 0.99 | 0.32 to 0.97 |
| Drop along random directions at t = R | ≤ 1.5 | ≤ 0.08 |
| Frozen-network RC margin at the same x | 0.84 to 0.92 | 0.95 to 1.38 |
| ODE at the nominal x* (floor 50) | 39.3 to 42.3 | 48.6 to 50.1 |

- The implicit gradient is a good ascent direction at both α. At α = 1 it
  overstates the change at small steps, consistent with a minimizer on
  ReLU kinks, which the smooth implicit-function formula ignores.
- With α = 0.01 (the synthetic instance's CV pick, not a reactor choice)
  the end-to-end network is so label-sensitive that one step at R lowers
  h by 6 to 9 times the frozen network's RC margin, and its nominal decision
  misses the ODE by 8 to 11. At α = 1 both are of the RC's size.
- F0(iii) passes (redraw 0, R = 3.59σ). On `net_frozen` and cubic ridge the
  loop (cuts at 50 + τ, separation against 50) converges to the RC's cone
  solution as τ → 0: objective gap +2.7% / +1.6% at τ = 0.5σ, +0.005% at
  τ = 0.001σ, with 1 to 2 cuts (frozen) and 2 to 10 (cubic); every loop
  decision is RC-feasible with slack about τ.
- α chosen by 5-fold CV on the noisy labels (`cv_alpha.json`): α = 1, CV
  MSE 4.37 against σ² = 4; α = 0.01 scores 8.97. F1 runs at α = 1 (job
  29664832). The implicit gradient is the derivative of the current piece:
  about 45 (row, unit) pre-activations sit within 1e-4 of a kink, so it
  matters for radius (c)'s denominator, not for the ascent, which uses only
  the direction.

### F2 (jobs 30384811 and 30530397, 2026-11-25/27)

100 redraws per SS1 arm, Ovalle et al.'s cost vector k with redraw k; the
pilot's settings (end-to-end network at α = 1, radius (c) per redraw by
enumeration, τ = 0.05σ, cap 20 master solves). R by enumeration: 3.3 to 5.7σ
(mean 4.3) on arm (ii), 3.4 to 6.4σ (mean 4.5) on arm (i). All 200 runs;
10 are from the rerun job 30530397 (Reproducibility, below). Feasibility
with 95% Wilson intervals; cost as % of the objective range over the nominal
decision. Summary: `experiments/summarize_f2.py`.

| Arm, separation | n | Converged | Master solves | Clean | Cold | Truth | Cost, mean (median) | Attack below 50 |
|---|---|---|---|---|---|---|---|---|
| (ii) truth net, multistart | 100 | 99 | 6.0 (max 20) | 0.98 [0.93, 0.99] | 0.99 | 0.98 [0.93, 0.99] | +4.7% (3.6%) | 27/100, median 0.03σ |
| (ii) truth net, one step | 100 | 100 | 4.0 | 0.93 [0.86, 0.97] | 0.92 | 0.86 [0.78, 0.91] | +3.4% (2.4%) | 88/100, median 0.35σ |
| (i) ODE, multistart | 100 | 99 | 6.6 (max 20) | 0.99 [0.95, 1.00] | 0.97 | 0.96 [0.90, 0.98] | +4.8% (4.2%) | 38/100, median 0.06σ |
| (i) ODE, one step | 100 | 100 | 4.2 | 0.93 [0.86, 0.97] | 0.90 | 0.79 [0.70, 0.86] | +3.4% (2.9%) | 87/100, median 0.45σ |
| Nominal, arm (ii) / (i) | | | | 0.45 / 0.31 | 0.42 / 0.33 | 0.35 / 0.23 | | |

- **FO-CP with multistart separation over-delivers**: 0.98 to 0.99 against
  the clean-label model, where the target is 0.9 and nominal reaches 0.31 to
  0.45, at a mean +4.7 to 4.8% of the objective range (median slack 1.1σ at
  the final decision). Radius (c) is conservative even though enumeration
  understates it by 10 to 17%: it is a quantile of a supremum over the whole
  domain, as the RC's simulated radius is, and the RC's simulated rows were
  also at 1.00 against the clean-label model (job 29141177).
- **Against the truth it holds on both arms** (0.96 to 0.98). The baselines
  (below) show this is not the end-to-end fit alone: the frozen-network RC
  on the same redraws reaches 0.47 to 0.75 against the truth.
- **One-step separation meets 0.9 against the clean-label model but not the
  truth** (0.79 to 0.86), at about 1.4 points less cost. The attack finds a
  violation inside the ball at 87 to 88% of its decisions. It reaches the
  clean-label target only because the radius is conservative; multistart's
  extra slack (1.1σ against 0.7 to 0.8σ) is what absorbs the clean-label
  model's own error (clean minus truth at the final decision: sd 0.3σ on arm
  (ii), 0.5σ on arm (i)). Multistart stays the method.
- **The attack does not predict violations.** None of the 65 multistart
  decisions it flags (gaps of order τ) violates the clean-label model; the 3
  that do were all cleared by the attack. The violations come from real noise
  the ball does not cover at `x*`, not from separation failing.
- **The clean-label reference barely matters here.** At the final multistart
  decisions, `T(y*)` from θ₀ and a cold-start clean fit differ by a median
  0.08 to 0.11σ (90th percentile 0.23 to 0.35σ), a tenth of the slack; they
  disagree on feasibility in 5 of 200 runs.
- Convergence: 198 of 200 within 20 master solves (arm (ii) redraw 18, arm
  (i) redraw 86; both feasible against the clean-label model). In job
  30384811, 31 of 2,077 master solves hit the 120 s limit, in 5 runs
  including those two; iterations now record the Gurobi status.
- Cost to run: separation median 2.5 minutes per iteration (max 24); loop
  plus attack median 23 minutes per run, max 6.2 hours, single-threaded.
- **Reproducibility.** A requeued task refits θ₀ on its new node, and the
  cold fit is not reproducible across nodes (nonconvex training: the same
  seeded start, different floating-point rounding, a different nearby local
  minimum). In 9 of 13 requeued tasks of job 30384811 the nominal objective
  moved (by up to 1.1, 2% of the range), so those runs mixed two nominal
  networks. They, and arm (ii) redraw 86 (crashed on resume at the iteration
  cap; fixed), were set aside (`hybrid_30384811/` on the cluster) and rerun
  in job 30530397 with θ₀, `T(y*)` and the cold clean fit stored per redraw
  (`fits_*.npz`, commit 99aa30a). The rerun changes no rate by more than
  0.01. The pilot's radii (redraws 0 to 9) came from separate jobs, so their
  θ₀ may differ from the F2 run's.

### F2 baselines (job 30532214, 2026-11-27)

`probe_focp.py --stage f2_base`, one task per (arm, redraw), same noise,
cost vector and judges as F2. End-to-end network: nominal; constant margin
over the frontier grid (0.25 to 10 flow units); wrapper, P = 20 networks on
bootstrap half-samples, at least ⌈(1 − a)P⌉ satisfied, a ∈ {0, 0.05, 0.1,
0.2, 0.3, 0.5}; C-MICL with h the same network class on a random 80% and the
config's width net (batch 32), `h − q u ≥ 50`, `u ≥ 0`, α ∈ {0.5, …, 0.02};
split conformal (u = 1) on the same h. Frozen network (R2's): nominal, RC
and FO-CP (one-step, exact for affine) at radius (c), radius_c's noise
stream, no inflation. Ovalle et al.'s cost vectors throughout; this C-MICL
is not theirs (h is our end-to-end network; `src/methods/cmicl.py`,
DIFFERENCES). θ₀ was refit for the 190 redraws without stored fits, so
FO-CP and the baselines share θ₀ in 43 (arm ii) and 60 (arm i) of 100
redraws: the comparison is across redraws, not paired. Cost over each run's
own nominal. Summary: `summarize_f2.py --base`.

| Method (setting) | (ii) clean | (ii) truth | (ii) cost | (i) clean | (i) truth | (i) cost |
|---|---|---|---|---|---|---|
| Nominal | 0.40 | 0.33 | 0 | 0.29 | 0.20 | 0 |
| **FO-CP, multistart (radius (c), no tuning)** | **0.98** | **0.98** | **4.7%** | **0.99** | **0.96** | **4.8%** |
| Margin at FO-CP's clean feasibility (oracle) | 0.98 | | 4.3% | 0.99 | | 4.3% |
| Margin at FO-CP's truth feasibility (oracle) | | 0.98 | 5.0% | | 0.96 | 8.1% |
| Margin, m = 2.5 | 0.99 | 0.95 | 4.5% | 1.00 | 0.76 | 4.4% |
| Split conformal, α = 0.1 (prescribed) | 1.00 | 1.00 | 6.3% | 0.99 | 0.89 | 6.6% |
| C-MICL, α = 0.1 (prescribed) | 0.75 | 0.72 | 3.9% | 0.72 | 0.67 | 3.9% |
| Wrapper, a = 0 (all 20 models) | 1.00 | 0.97 | 3.5% | 0.98 | 0.90 | 3.5% |
| Wrapper, a = 0.1 (time limit in 25 to 37%) | 0.95 | 0.91 | 2.5% | 0.93 | 0.83 | 3.2% |
| Frozen network: RC at radius (c) | 0.59 (own 1.00) | 0.75 | 2.3% | 0.43 (own 1.00) | 0.47 | 1.8% |
| Frozen network: FO-CP | 0.62 (own 1.00) | 0.77 | 2.5% | 0.51 (own 1.00) | 0.55 | 2.0% |

"Clean" is the end-to-end clean-label model `T(y*)`; "own" is the frozen
network's. Cost standard errors are 0.3 to 0.6 points; margin rows at a
feasibility level are interpolated on its grid.

- **At equal feasibility against the truth, FO-CP is as cheap as the
  oracle-tuned margin on arm (ii) and 3.3 points cheaper on the ODE arm**
  (4.8% against 8.1%), with no tuning. Against the clean-label model the
  oracle margin is about 0.4 points cheaper on both arms. On the ODE arm a
  margin that meets the clean-label model (m = 2.5: 1.00) reaches only 0.76
  against the ODE at about FO-CP's cost (FO-CP: 0.96): FO-CP's x-dependent
  margin avoids decisions where the clean-label model and the ODE disagree.
  Our reading, not yet tested: the label-noise sensitivity ‖s̃(x)‖ is large
  where data are sparse, which is also where the fit errs.
- **C-MICL does not reach 0.9 at any α** (0.67 to 0.75 against the truth):
  as α falls, q grows but the optimizer moves to where the width net is
  small (median u(x*) 1.0 at α = 0.5, 0.26 at α = 0.02), so feasibility
  stays flat while cost rises to 6.3 to 6.8%. The failure of 2026-09-23,
  now on the end-to-end network.
- **Split conformal** (a constant margin whose size is the quantile of
  held-out absolute residuals) at its prescribed α = 0.1 reaches 0.89 to 1.00
  against the truth at 6.3 to 6.6%. It covers a fresh noisy label, so it
  carries the label noise (σ = 2) on top of the model error, and is
  conservative for a constraint on the noise-free flow.
- **The wrapper at a = 0 is cheaper than FO-CP** (3.5%), at 0.97 / 0.90
  against the truth where FO-CP has 0.98 / 0.96. Its rows with a > 0 are not
  usable yet: their MIPs (20 networks with indicator constraints) hit the
  120 s limit in 8 to 70% of runs, rising with a (status 9, incumbent kept),
  so their costs are not optima and are not monotone in a. a = 0 (a plain
  conjunction) solved to optimality in every run. To rerun with a longer limit.
- **Frozen network.** The RC at radius (c) holds against its own clean-label
  model exactly (1.00 on both arms, Theorem 1), and FO-CP on the frozen
  network matches it (+0.2 points of cost, the τ restriction). Against the
  truth the frozen network fails (0.47 to 0.75): its clean-label model is
  biased. At the frozen RC's cost (about 2%) the end-to-end margin also
  reaches only 0.4 to 0.6 against the truth, so the end-to-end FO-CP's
  0.96 to 0.98 comes from its larger margin, placed where the model errs,
  not from the end-to-end fit alone.
- FO-CP has one point per arm (its radius), so it cannot yet be compared at
  0.9: the frontier needs FO-CP over a radius grid, which also bears on the
  over-coverage. Done: the frontier below.
- **Frozen network rebuilt at α = 1** (jobs 30745948, 30745955; stage
  `f2_extra`): hidden layers from the end-to-end network's own fit on an
  independent noisy draw of each arm's truth, so it differs from FO-CP's
  model only in what is refit. It does not close the gap; it widens it:

  | Frozen network | R | (ii) own clean / truth / cost | (i) own clean / truth / cost |
  |---|---|---|---|
  | R2's (α = 0.01, ODE labels) | 3.3σ | 1.00 / 0.75 / +2.3% | 1.00 / 0.47 / +1.8% |
  | α = 1, arm's own truth | 2.3 to 2.4σ | 1.00 / 0.42 / +1.2% | 1.00 / 0.48 / +1.5% |
  | (FO-CP, end-to-end) | 4.3 to 4.5σ | 0.98 / 0.98 / +4.7% | 0.99 / 0.96 / +4.8% |

  Theorem 1 holds exactly again (1.00 against its own clean-label model), and
  the smoother features remove most of the frozen model's optimism at the RC
  decision on the ODE arm (own clean minus truth: mean +0.75σ → +0.11σ). But
  the RC's margin shrinks with the features (radius 2.3σ, cost +0.5% over the
  frozen nominal), and the remaining spread between the clean-label model and
  the truth (sd 0.45 to 0.70σ) is no longer covered, so feasibility against
  the truth falls to 0.42 to 0.48. Neither α nor the arm mismatch explains
  the frozen RC's shortfall. A frozen network's hidden layers carry the error
  of the draw they were fit on, which the last-layer RC treats as fixed and
  never protects against; FO-CP's end-to-end sensitivity includes the hidden
  layers, and that is where its larger margin, and its feasibility against
  the truth, come from. For the paper: the last-layer RC is exact but
  protects a small part of a network's error, which argues against the
  frozen network as the RC's lead model.

### F2 frontier (jobs 30746028, 30746799, 30845778; 2026-11-28)

FO-CP with multistart separation at s × radius (c), s ∈ {0.5, 0.75, 1.0},
100 redraws per arm, on the stored θ₀, so paired run by run with the
baselines of job 30532214 (task 367 failed on a Gurobi token-server error and
was rerun as job 30845778). `experiments/frontier_f2.py`.

| s | (ii) clean / truth / cost | (i) clean / truth / cost | Converged | Run, median (max) |
|---|---|---|---|---|
| 0.5 | 0.80 / 0.71 / +2.1% | 0.79 / 0.53 / +2.2% | 200/200 | 8 to 9 min (22) |
| 0.75 | 0.96 / 0.89 / +3.4% | 0.98 / 0.82 / +3.5% | 199/200 | 12 min (51) |
| 1.0 | 0.98 / 0.97 / +4.7% | 0.99 / 0.96 / +4.8% | 199/200 | 23 to 24 min (99) |

Cost at equal feasibility, each method's parameter read with the oracle and
interpolated linearly (FO-CP over s, margin over m, split conformal and
C-MICL over α); cost standard errors 0.2 to 0.4 points:

| Level | FO-CP | Margin | Split conformal | C-MICL |
|---|---|---|---|---|
| (ii), truth, 0.9 | **3.6%** (s 0.78) | 4.1% | 4.2% | never |
| (ii), truth, 0.95 | **4.4%** | 4.5% | 4.7% | never |
| (ii), clean, 0.9 | 2.9% (s 0.66) | 2.7% | **2.5%** | never |
| (i), truth, 0.9 | **4.2%** (s 0.89) | 6.2% | 6.8% | never |
| (i), truth, 0.95 | **4.7%** | 7.7% | 7.8% | never |
| (i), clean, 0.9 | **2.9%** (s 0.65) | 3.4% | 4.0% | never |

- **With the wrapper (W1, 3,600 s, 2026-11-29): the wrapper is the cheapest
  wherever it reaches the level** (truth 0.9: 2.5% / 3.5%; truth 0.95 on arm
  (ii): 3.0%; clean 0.9: 2.1% / 2.6%), never 0.95 against the ODE truth
  (FO-CP 4.7%). Its a was read with the oracle (0.09 on arm (ii), 0 on the
  ODE arm), and at a fixed a its level varies by instance (a = 0: 0.90 to 0.97
  here, 0.77 on WFP). `frontier_f2.py` now includes it.
- **H4, revised: at equal feasibility against the truth FO-CP is the cheapest
  method among the margin, split conformal and C-MICL** (not the wrapper), by 0.1 to 0.6 points on arm (ii) and 1.9 to 3.0 points on
  the ODE arm. Against the clean-label model it is cheapest on the ODE arm
  and 0.2 to 0.5 points dearer than the margin and split conformal on arm
  (ii), within about one standard error.
- **Radius (c) is about 1.5 times too large.** FO-CP reaches 0.9 against the
  clean-label model at s = 0.66 and 0.65 on the two arms, about 2.8 to 2.9σ,
  where radius (c) is 4.3 to 4.5σ and delivers 0.98 to 0.99. The scale is the
  same on both arms, which suggests a systematic source (the supremum over
  the domain in the ratio form) rather than noise; it bears on the open
  question about radius (c)'s ratio form.
- **The guarantee's reference and the user's diverge as s falls**: at s =
  0.5 the clean-label rate is 0.79 to 0.80 but the truth rate 0.53 to 0.71.
  Reaching 0.9 against the truth takes s = 0.78 to 0.89, so on these arms the
  extra margin of radius (c) is mostly absorbing the clean-label model's own
  error, as with the RC's simulated radius.
- Run time grows with the radius (8 → 24 minutes median); the master is
  never the bottleneck.
- s = 1.0 on the stored θ₀ reproduces F2's rates (0.98 / 0.97 against 0.98 /
  0.98 on arm (ii), identical on arm (i)): refitting θ₀ does not move the
  aggregates.

### F2 pilot (job 29709201, 2026-11-19)

Ten cost vectors (redraws 0 to 9) on both SS1 arms; end-to-end network at
α = 1; radius (c) per redraw by enumeration (3.5 to 5.5σ; understated, see
below); τ = 0.05σ; cap 20 master solves. `f2_*_a1.json`. Feasibility of the
final decision against the clean-label model `T(y*)` from θ₀, a cold-start
clean fit, and the arm's truth; cost as % of the objective range over the
nominal decision.

| Arm, separation | Converged | Iterations | Clean | Cold | Truth | Nominal: clean / truth | Cost | Attack below 50 | Separation per iteration |
|---|---|---|---|---|---|---|---|---|---|
| (ii) truth net, multistart | 10/10 | 4.2 (1 to 7) | 0.90 | 1.00 | 0.90 | 0.30 / 0.30 | +3.5% | 3/10, gap 0.04σ | 6 min |
| (ii) truth net, one step | 10/10 | 3.1 | 0.90 | 0.80 | 0.80 | | +2.8% | 9/10, gap 0.38σ | 13 s |
| (i) ODE, multistart | 10/10 | 7.4 (1 to 19) | 1.00 | 1.00 | 0.90 | 0.30 / 0.20 | +3.5% | 3/10, gap 0.06σ | 16 min |
| (i) ODE, one step | 10/10 | 3.6 | 0.90 | 0.90 | 0.90 | | +2.3% | 9/10, gap 0.54σ | 49 s |

- On ten cost vectors FO-CP with multistart separation reaches the 0.9
  target against both the clean-label model and the truth, on both arms,
  where nominal reaches 0.2 to 0.3, at +3.5% of the objective range
  (cubic-ridge RC: +4.2%; frozen-network RC: +2.2%, job 29141177). The
  standard error at n = 10 is about 0.1.
- The ODE arm has no bias problem at α = 1: the end-to-end network's
  decisions meet the ODE as often as the clean-label model.
- One-step separation is cheaper and stops earlier, but the a posteriori
  attack still finds a violation at 9 of 10 final decisions (multistart: 3
  of 10, by 0.04 to 0.06σ). Multistart is the method; one step is an
  ablation.
- Every run converged within the cap, but the ODE arm needed up to 19
  master solves; wall time per task 6 minutes to 7.6 hours.
- The full F2 (100 cost vectors × 2 arms, plus the baselines on the
  end-to-end network) is about 200 tasks of 1 to 8 hours on
  mit_preemptable.

### Radius (c) pilot (jobs 29707708, 29708663, 29709194, 29710101; 2026-11-19)

Enumeration over 20,000 domain points, N = 200 draws, end-to-end network at
α = 1, redraws 0 to 9 on both SS1 arms (`radius_c_*`, `radius_refine_*`).

- R by enumeration: 3.47 to 5.48σ (mean 4.44) on arm (i), 3.75 to 4.63σ
  (mean 4.22) on arm (ii). Its product with the median `‖s(x)‖`, the margin
  actually imposed, is steadier: 1.90 to 2.59 flow units (coefficient of
  variation 0.09) and 1.93 to 2.29 (0.06). Per-redraw R is used (F2 pilot).
- Enumeration understates W badly. Local maximization (SLSQP from the 10
  best sampled points) on the same retrained model raises a draw's W by a
  median 1.0 to 1.6σ, up to 3.6σ; R rises by 0.45 to 0.89σ on the five
  redraws checked (10 to 17%). The maximum sits in narrow regions where the
  linearized sensitivity `‖s(x)‖` is small, which a sample misses, and the
  refined value is still only a lower bound.
- The training map is chaotic for full-size noise draws (‖e′‖ ≈ 32σ):
  retraining after a 1e-10 change to the labels moves the prediction by up
  to 0.8 flow units and one draw's W from 2.19 to 3.48; a change of thread
  count does the same, and recomputing on another cluster node reproduced W
  exactly for only 18 of 125 draws. Small relabelings (F0's drift, 0.002)
  are stable; long L-BFGS paths on a flat landscape end in different nearby
  minima. This applies to the clean-label reference `T(y*)` too
  (‖y* − ȳ‖ ≈ 32σ), so the fixed θ₀ does not make it deterministic.
- Open (for JS and DB): radius (c)'s ratio form and the clean-label
  reference for a network. F2 (job 30384811) bears on both: coverage is
  0.98 to 0.99 with the understated radius, so the understatement does not
  threaten the target here, but the ratio's supremum over the domain is
  where the over-coverage and cost come from; and the two clean-label
  references differ by a tenth of the final slack (F2, above).

### Probe F1 (job 29667805, 2026-11-19)

End-to-end (32, 32) network at α = 1, redraws 0 to 4, Ovalle et al.'s cost
vectors 0 to 4, R = 3.59σ; at the nominal decision x0 and at x1, the master
with one cut. Drop of h(x) in σ units (`f1_r*_a1.json`):

| | Mean | Range |
|---|---|---|
| Linearized step | 1.03 | 0.60 to 1.65 |
| Multistart ascent (zero + 4 random starts) | 1.25 | 0.65 to 1.98 |
| Ascent / linearized | 1.20 (median) | 1.02 to 1.88 |
| Random bank, worst of B = 200 | 0.13 | 0.06 to 0.18 |
| True relabeling (retrain on clean labels; ‖e‖ ≈ 32σ, outside the ball) | 0.27 | −0.57 to 1.01 |
| Cold restarts, largest of 5 seeds (abs.) | 0.68 | 0.30 to 1.50 |

- Ascent beyond the first step finds about 20% worse relabelings, so FO-CP
  does not reduce to one-step separation; a one-step variant would capture
  about 83% of the worst case at a fraction of the cost. Accepted steps per
  start: 1 to 7. The best start was the zero start at 4 of 10 points.
- Random relabelings find a tenth of what ascent finds: the random-bank
  cutting planes of the earlier work could not have found the worst case.
- Training randomness is large. Cold restarts on the same labels move h by
  about half the label-noise worst case, and more than retraining on the
  clean labels does. The guarantee is stated against `T(y*)` from the fixed
  θ₀, which removes seed randomness by definition; the cold-start spread is
  the caveat to report beside it.
- At one point of ten (redraw 4, x1) retraining on the clean labels lowers h
  more than the worst case found in the ball (0.76 against 0.65σ). Whether
  R covers the real noise is radius (c)'s question (F2).
- d_eff: rank 161 to 283, participation ratio 67 to 87, 90% of the energy in
  44 to 57 directions; radius (b) would be about 8 to 18σ.
- ODE at x0: 45.7 to 50.0 (4 of 5 below 50); at x1 46.0 to 50.8. One cut
  does not fix ODE feasibility, as expected from bias and a single cut.
- Cost: 44 to 117 minutes per point with the bank and cold restarts, 2 on
  redraw 0. The split between separation and the extras was not recorded;
  F2's pilot must time the separation alone.

### Results of job 29141177 (2026-11-14)

Reactor, 100 cost vectors, noise redrawn per run, ε = 0.1, σ = 2 known,
`experiments/probe_rc_ridge.py`. Network (32, 32): R2 freezes its hidden
layers on an independent noise draw (the theorem holds exactly), R4 fits
them on half the rows and the last layer on the other half, R3 fits
everything on the same labels (standard fitting). Feasibility against the
clean-label model / the ODE; cost as % of the objective range. Outputs:
`results/paper_a/prelim/redraw_*_paper_eps0.1_*.json`.

| Run | Nominal, ODE | Pointwise | Simulated | Closed-form | Cost, simulated / closed-form |
|---|---|---|---|---|---|
| R1 cubic ridge | 0.66 | 0.90 / 0.80 | 1.00 / 0.95 | 1.00 / 1.00 | 4.2% / 8.6% |
| R2 network, frozen | 0.18 | 0.91 / 0.22 | 1.00 / 0.52 | 1.00 / 0.79 | 2.2% / 3.3% |
| R4 network, sample-split | 0.25 | 0.92 / 0.28 | 1.00 / 0.42 | 1.00 / 0.61 | 3.1% / 5.2% |
| R3 network, standard | 0.23 | 0.42 / 0.29 | 0.76 / 0.33 | 0.98 / 0.45 | 1.9% / 3.6% |

- Cubic ridge: nominal reaches 0.66 against the ODE, the RC 0.95.
- The network misses against the ODE because of bias. At the nominal
  optimum its clean-label model overstates the ODE in 80 to 90% of runs, so
  the optimizer selects on misfit a label-noise margin cannot see.
- Standard fitting breaks the guarantee (R3: 0.76 against 0.90).
- No selection effect at ε = 0.1: the pointwise radius already meets the
  target against the clean-label model, also at ε = 0.05 and 0.2 (jobs
  29142767-8). The simulated radius's extra margin pays for bias spread.
- Enumeration understates W by 0.10 to 0.24σ on the network, so the radius
  must come from the solver.

Proposed to DB, not adopted (open since 2026-11-16):

- Cubic ridge leads on the reactor, and the network becomes the example
  where a label-noise margin is not enough. E1's baselines on cubic ridge,
  plus C-MICL as published on the network.
- The bias margin `B(x)` may need to be more than a remark.
- Try Ovalle et al.'s surrogate families (`regression.py`): LinearDT,
  random forest and gradient boosting, and the (32, 32) MLP. The tree
  families are affine in the labels once splits are fixed. Built (I6), run
  first at Ovalle et al.'s settings (15 trees, depth 5; job 30850123), now
  with screened, CV-chosen settings: reactor screen 30868608, CV 30868610,
  runs 30868613; WFP screen 30868615, CV 30868617 (runs to follow);
  network architecture: reactor 30868619/30868622, WFP 30868623/30868625.
  A first CV round on fixed caps (jobs 30864643-4) is superseded
  (`results/paper_a/prelim/superseded_cv1/`).
  The first results were void (tree embedding misrouted 40-60% of reactor
  RF/GBM solutions: float32 routing on raw inputs; fixed 2cb7488). After the
  fix, at Ovalle et al.'s settings (reactor 30887155 + 30893723; WFP 30855045,
  30890715): the RC at R is always feasible against the clean-label model, costs
  about a hindsight margin at equal feasibility, and nothing reaches 0.9 against
  the truth (reactor 0.2-0.6 at R, WFP <= 0.2): the trees' error is bias. At the
  CV settings the RC hits the time limit on the large ensembles (WFP, final:
  solution in 4-44% of runs; reactor GBM 13-22%, RF honest 1-3%, RF standard
  0-5%; jobs 30887157 + 30932641, final). On the CV-chosen reactor GBM and RF
  honest the margin reaches 0.9 against the truth at 13-20% (Ovalle et al.'s
  settings: 2 of 8 cases, at 33-38%), against 1.3-6.8% for the clean-label
  model; on RF standard it does not (margin 6: 0.69-0.70 at 20-22%).
  Reactor LinearDT at the CV settings (30887157 tasks 0-15, final): RC at R
  feasible against the clean-label model in every run, reaches 0.9 cheaper
  than the margin (3.3-5.8% vs 3.8-9.2%), truth 0.24-0.35: bias again.
  CV choices: reactor network (32, 32), α = 1 (F2 stands); WFP network
  (10, 5), α = 3. WFP FO-CP (job 30882504): 0.95 against the truth at 4.2%,
  about the cost of a margin tuned in hindsight to 0.9 (3.9%); no cost
  advantage on WFP (unlike F2); 30x faster than (32, 32) (job 30855040, final:
  0.96 against the truth at 3.9%). RF's grid extended to 500 trees
  (Maragno et al.); the RF choice did not move (100 × depth 8 reactor, 50 × 8
  WFP; depth 8 binds).

### Cubic ridge at a fixed cost (2026-11-14, local)

Cubic ridge (56 features, fixed penalty, train R² 0.957), the fixed balanced
cost, σ = 2. Outputs in `results/paper_a/prelim/`.

- Gurobi solves the RC (nonconvex, one second-order cone) to proven
  optimality in about 1 s, about 0.1 cheaper than enumeration over 42,000
  sampled points at every radius.
- The solver's simulated radius takes about 43 s per draw (four or five
  global solves), with bounds on W agreeing to 0.001. Enumeration over 1,000
  draws gives 3.59σ at ε = 0.1 (3.84σ at 0.05, 3.37σ at 0.2). On 10 solver
  draws W was 0.03 to 0.15σ above enumeration, and above 0.1σ in six
  (`radius.json`), so adding 0.1σ to an enumerated radius does not cover the
  gap. Closed form 8.36σ, pointwise 1.28σ.

100 noise redraws, ε = 0.1, every run solved:

| Radius | R | Feasible vs clean-label model | Feasible vs ODE | Mean cost | Mean margin at `x*` |
|---|---|---|---|---|---|
| Nominal | 0 | 0.30 | 0.96 | 5.792 | 0 |
| Pointwise | 2.56 | 0.87 | 0.99 | 5.831 | 0.71 |
| Simulated (3.7σ) | 7.40 | 1.00 | 1.00 | 5.902 | 1.91 |
| Closed-form | 16.72 | 1.00 | 1.00 | 6.039 | 4.14 |

- Against the clean-label model: pointwise 0.87 against 0.90, the direction
  selection predicts but within one standard error (0.03); the simulated
  radius had no violations, so it is conservative here.
- Against the ODE nothing fails: the cubic's bias at the optimum is on the
  safe side (about 1.8 flow units on the first draw) and larger than the
  noise effect.
- Cost over nominal: 1.9% at the simulated radius, 4.3% at the closed form.

### Earlier measurements on the network

- Old harness (one balanced cost, 10 folds, ODE judge): nominal feasible in
  0 of 10, C-MICL at alpha = 0.1 in 3 of 10; a tuned margin and a tuned
  wrapper reach 0.9 only when tuned against the truth.
- C-MICL width-model probe (`notes/progress.md`, 2026-09-23; Ovalle et al.'s
  100 cost vectors, one dataset, the repo's network, ODE judge): nominal
  0.00, C-MICL at alpha = 0.1 0.81 (0.83 on the randomized balanced draw).
  The premise likely holds on their costs; E1 has to confirm it with the
  (32, 32) network and redrawn noise. C-MICL's number to beat is about 0.8,
  two to three standard errors below a 0.9 target at 100 runs.

## Open design points from the 2026-11-14 review

1. Hidden layers. E1 trains them on a second noise draw, which a
   practitioner does not have; that makes "uses every training row" and the
   rows-used column unfair to C-MICL. R4 (sample split) is the one-dataset
   alternative. Both claims stay provisional until the lead model is
   settled.
2. Number of redraws. At 100 runs the standard error near 0.85 is 0.036, so
   0.9 against C-MICL's 0.81 is about two standard errors. If the RC lands
   within 0.05 of C-MICL, use 300 redraws for the as-prescribed rows
   (Table 1) and 100 for the sweep (Figure 2).
3. C-MICL as published. Add one row with C-MICL fitted end to end as they
   fit it (their network, width model at batch 32). The shared-model rows
   remain the comparison of margins.
4. Pointwise radius. The Gaussian `σ z(1−ε)` (1.28σ at ε = 0.1) is used
   throughout; `paper_a_guarantee.md`'s sub-Gaussian `√(2 ln(1/ε))` is
   marked as such.
5. Novelty (checked 2026-11-14; outline Section 1.2). Not new: bands over a
   region with a constant simulated by optimizing over it (Liu et al. 2005,
   linear models over a box); validity at the selected point (PoSI,
   inference on winners); the uniform mean + β·sd constraint (safe Bayesian
   optimization; Fiedler et al. 2021 has our noise term for kernel ridge).
   What remains: the clean-label target, with no function-norm bound in the
   radius; a mixed-integer region with each supremum a global MIP; one form
   for ridge, last-layer networks and forests; the band embedded as a
   constraint. Hence the simulated radius uses the solver's bound on each W
   (I4). Fiedler et al.'s noise term bounds the whole noise vector (about
   σ√n), looser than our closed form σ√χ²(d) with d ≪ n; one sentence in
   the paper.

## Honest fitting

A condition of the theorem for models whose structure is learned from the
labels, not of the method. The theorem needs `s(x)` independent of the
noise; structure chosen on the noisy labels chases the noise, so the margin
understates the error.

| Model | Structure learned from labels | Theorem holds with standard fitting |
|---|---|---|
| Ridge, features and penalty fixed in advance | no | yes |
| Last-layer network | hidden layers | only with the hidden layers fitted on separate rows |
| Tree, forest | splits | only with honest fitting |

- Reactor: R2 and R4 meet the theorem against the clean-label model (job
  29141177). If the lead model stays a network, the RC uses one of them, and
  the end-to-end network goes to FO-CP, which needs no honest fitting.
- Chemotherapy: the RC runs on the fitted models with their structure
  frozen, under standard fitting, and the paper calls the guarantee
  empirical there. A1 measures what standard fitting costs in violations
  and honest fitting in accuracy.

## Chemotherapy

### Third example: SS2 with networks (proposed 2026-11-29; confirmed by JS 2026-11-30; DROPPED by JS 2026-12-01)

Semi-synthetic, so that every decision is judged exactly, as on the reactor
and WFP. The design mirrors SS1; each choice below is a proposal.

- **Rows and decisions.** Maragno et al.'s split: 320 training arms, 96
  held-out cohorts. Per noise redraw, one set of fits prescribes for all 96
  cohorts (decided 2026-11-30, replacing "redraw k with cohort k"); the
  radius is taken over the union of the cohorts' slices.
- **Truth, two arms as in SS1.** (ii) per toxicity outcome, a network of
  the class FO-CP embeds, fitted to the observed rates of all 416 arms
  (realizable: label noise alone); (i) the protocol's full-cohort judge
  ensemble (another class: noise and misfit).
- **Noise.** `yᵢₖ ~ Binomial(Nᵢ, pₖ*(xᵢ)) / Nᵢ` with the real arm sizes
  `Nᵢ`, on the raw rate scale: heteroscedastic and non-Gaussian, the noise
  Theorem 1 is about in this application. FO-CP's set uses
  `σᵢₖ² = pₖ*(1 − pₖ*)/Nᵢ` (known σ, as σ = 2 on the reactor); the plug-in
  from the noisy rate is the T2 row.
- **Limits.** Maragno et al.'s limit is the 0.6 percentile rank; on the raw
  scale, `bₖ` = the 60th percentile of outcome k's training rates.
- **Objective.** Survival from one model fitted once to the real data,
  fixed across runs (the objective stays nominal).
- **Models.** One network per outcome, architecture and α by the nominal
  MIO screen and CV on a pilot draw (`screen_net`, `cv_net`).
- **FO-CP.** One ellipsoid per outcome; radius (c) joint over the five
  outcomes (W = max over k), not Bonferroni; separation per violated
  constraint, the five in parallel. A master that turns infeasible means no
  regimen is certified at the radius: the cohort is reported as abstained.
- **Baselines.** Nominal, a margin on each constraint (one m in units of
  each outcome's median σ), split conformal and C-MICL per outcome, the
  wrapper. The ridge RC (P1) as a supporting row if the RC stays in.
- **Measures.** Truth feasibility of all five constraints jointly, fraction
  prescribed, survival, run time.

**P2-net result (2026-11-29, jobs 31014949, 31014952): GO.** 87 of 96 cohorts
nominally feasible; at the nominal decision all five limits hold against the
truth in 0.77 of runs (clean-label model 0.80), GI and blood the weakest;
violated limits sit a median 0.011 below their fitted value's limit, the
reactor's selection effect on several constraints. Networks (10, 5), α = 10
by CV for every outcome; nominal solve 4 s. Details in the progress log.

**P2-net, go/no-go (before building the rest).** Arm (ii), the nominal
network decision for all 96 runs: joint truth feasibility, and how many
constraints bind. No-go if the nominal already meets all five constraints
in at least 85% of runs (nothing to protect; the real-data nominal scored
0.89 to 0.96 under the judge, though that judge is fitted to the same arms),
or if fewer than half the cohorts have a nominally feasible regimen. Then
FO-CP on 5 runs for time. If no-go: UCI concrete mix (1,030 rows, 8 inputs,
one strength constraint; Alcántara and Ruiz 2023, DCL 2026), truth a network
fitted to all rows, Gaussian noise.

### Protocol and models

Maragno et al.'s protocol, already in the repo: fit on the training arms,
prescribe for the 96 held-out arms, judge with the ensemble fitted on all
416 arms, repeat over subsamples of the training rows and report the mean
and the worst.

- Models are fixed before any robust run: a forest for the four outcomes
  where the existing selection picked XGBoost, ridge for the two where it
  picked elastic net, the same for every baseline. The paper reports the
  accuracy given up against the existing picks and states that the choice
  used the labels, a departure from fixing the model first (outline
  Section 6.3).
- σ per arm, binomial, for the main result (2026-11-14):
  `σᵢ = √(pᵢ(1−pᵢ)/n_armᵢ)`, with the weighted norm. It is the sampling
  error of an arm's toxicity rate, the noise the theorem is about. It uses
  the noisy `p`, so T2 must cover the plug-in. The out-of-fold residual sd
  is a second row only, since it mixes misfit into σ.
- Survival is a learned objective with no margin, as for the other methods.
- Measures: the certified level of each method's prescriptions (main), the
  fraction prescribed, toxicity limits met under the judge, survival. The
  judge is itself fitted, so this experiment does not test the theorem; E1
  does.

### Infeasibility on chemotherapy (2026-11-14)

The instance has little headroom: nominal already scores 0.89 to 0.96, and
C-MICL at alpha = 0.1 prescribes for about 6% of cohorts. C-MICL's width is
a prediction interval for a new outcome, covering noise and misfit, and
does not shrink with n. The RC's margin `R σ‖s(x)‖` is a confidence band on
the fitted model and shrinks with n (`‖s(x)‖` ≈ √leverage for ridge,
1/√n_leaf for a tree). A label-noise margin does not see misfit, so the RC
may prescribe often and still miss against the judge; Table 2 reports both.
The random-bank rollback is not carried over (Why the earlier approaches
are not the paper's method).

Three layers, in order:

1. Shrink the radius, keeping the guarantee:
   - the joint simulated radius instead of Bonferroni (T1);
   - W's supremum over the treatment slices of the cohorts prescribed for,
     not the whole box. Over the union of the 96 test cohorts' slices the
     radius holds for all of them at once, at about one MIP per draw (a
     selection variable picks the cohort). Per cohort it is smaller but
     costs 96 times the solves. The main result uses the union;
   - the per-arm weighted norm;
   - an unequal split of ε across the five constraints if one dominates
     (weighted Bonferroni, or the joint radius with per-constraint scaling).
2. The certified fallback. For any decision x,
   `r̂(x) = minⱼ (bⱼ − f̂ⱼ(x)) / ‖Σⱼ^½ sⱼ(x)‖`, with `Σⱼ` the diagonal of
   outcome j's per-arm noise variances. Theorem 1's proof gives violation ⇒
   `W > r̂(x*)`, so `P(violation and r̂(x*) ≥ r) ≤ P(W > r)` for every r,
   however `x*` was chosen, including by maximizing `r̂` (T6). When no
   regimen meets the target radius, solve `max t` s.t.
   `f̂ⱼ(x) + t‖Σⱼ^½ sⱼ(x)‖ ≤ bⱼ` for all j by bisection on t (each step is
   the RC at radius t), prescribe the result and report `ε̂ = P(W > r̂)` from
   the stored draws of W. Every prescription carries its own level. The
   statement is joint, not conditional on reaching `r̂`, and must be worded
   that way.
3. Abstention. A cohort with no regimen certifiable at a useful level is
   reported as such. C-MICL's 94% non-prescription is read the same way.

Table 2 puts every method on one scale, since `r̂(x)` applies to any
decision. Columns: fraction of cohorts certified at ε ∈ {0.05, 0.1, 0.2};
fraction prescribed; toxicity limits met under the judge; predicted
survival; the worst subsample beside each mean. The certified level does not
depend on the judge, whose separation is weak; the judge's verdict stays
beside it as the check against misfit.

### Probe P1 (job 29576766, 2026-11-19)

`experiments/probe_p1_gastric.py`. Ridge (fixed penalty) on the five
toxicity percentile labels. For each of the 96 test cohorts, r̂ by
Dinkelbach over its regimens (domain constraint and trust region); the joint
radius by enumeration over 96 contexts × 282 training regimens, 1,000
draws.

| σ | Median σ (percentile scale) | Joint radius, ε = 0.1 | Certified at ε = 0.05 / 0.1 / 0.2 | Median r̂ | Median level |
|---|---|---|---|---|---|
| Binomial per arm (delta method) | 0.10–0.26 by outcome | 4.29 | 0.43 / 0.50 / 0.61 | 4.31 | 0.09 |
| Out-of-fold residual sd | 0.31–0.33 | 4.19 | 0.00 / 0.00 / 0.00 | 2.73 | 1.00 |

Every cohort is nominally feasible. Ridge fits poorly (training R² 0.37 to
0.48).

- Binomial σ: half the cohorts are certified at ε = 0.1, so H3 stays
  viable. The median r̂ sits on the radius, so the fraction is sensitive to
  it: 0.47 / 0.43 / 0.22 if the radius is 0.1 / 0.2 / 0.5σ larger. E2 needs
  the solver's radius.
- Out-of-fold σ: nothing is certified at any level (best level 0.53). The
  residual sd (0.31) exceeds the label sd (about 0.29), so σ is mostly
  misfit. The binomial σ stays the main result.
- Not yet measured: the baselines' certified levels, and forests in place of
  ridge.

## Theory tasks

| # | Task | Status | Needed for |
|---|---|---|---|
| T1 | Simulated radius: the ⌈(N+1)(1−ε)⌉-th smallest of N simulated W gives level ε by exchangeability, with each W replaced by the solver's upper bound; joint version for several constraints | drafted 2026-11-15 (the joint version held in `paper_a_guarantee_held.tex`); not checked by JS | E1, E2 |
| T2 | Estimated σ: an upper confidence bound and its effect on ε; unequal known `σᵢ`; the binomial plug-in. Alternative: simulate `σ̂/σ` jointly with the noise, as Liu et al. (2005) do | to prove | Section 2; E2 |
| T3 | Directed cuts terminate in at most K iterations | drafted 2026-11-15; not checked by JS | Section 4; E2 |
| T4 | Sub-Gaussian subspace radius | to prove | appendix |
| T5 | Lipschitz bias margin | to prove | appendix, optional |
| T6 | Certified level of any decision, `P(violation and r̂(x*) ≥ r) ≤ P(W > r)` for all r and any choice of `x*`; joint version | drafted 2026-11-15, held in `paper_a_guarantee_held.tex`; not checked by JS | Section 3; E2, Table 2 |
| T7 | FO-CP stopping: with exact separation and the master at `b − τ`, feasibility at `b` after finitely many cuts (Mitsos 2011; cuts discretize the set as in Blankenship and Falk 1976, not Kelley's linearizations); with local separation, only the a posteriori check. The protected-set guarantee for both radius events | to prove | FO-CP, P2 |
| T8 | Radius (c): exact for affine models (reduces to T1), first order for networks; (a) as the reference | to prove | F2 |

Proved: Theorem 1 and its finite, subspace and Bonferroni corollaries.
Dropped: classification, the ridge bias bound, counting K for forests.

## Implementation tasks

| # | Task | Status | Needed for |
|---|---|---|---|
| I1 | RC for ridge: cone on `‖s(x)‖`, polynomial features | done as a probe (`probe_rc_ridge.py`) | A3 |
| I2 | RC for a last-layer network: hidden layers frozen, last layer refit by ridge, ReLU embedding plus one cone | to build | E1 |
| I3 | Redraw harness: cost vector and noise drawn, refit, solve, judge against the clean-label model and the ODE | probe version for a fixed cost | E1 |
| I4 | Simulated radius, single and joint, each maximum solved to a bound, warm-started from enumeration | probe version; slow | E1, E2 |
| I5 | Baselines on the shared network with frozen hidden layers | to check against the existing methods | E1 |
| I6 | Forest with leaf vectors; RC by directed cuts; honest variant | reactor probe built 2026-11-28 (`probe_rc_trees.py`: RF, GBM, LinearDT as linear maps of the labels for fixed splits, exact cone, standard and honest splits; job 30850123); directed cuts and chemotherapy to build | E2, A1 |
| I7 | RC in the chemotherapy runner; per-outcome σ; fixed models | to build | E2 |
| I8 | WFP regression instance with OptiCL App. C.1's truth function | built 2026-11-28 (`probe_wfp.py`; truth recovered exactly, `data/wfp/SOURCE.md`); design to settle (below) | E3 |
| I9 | `r̂(x)` for any decision; the max-t fallback; `ε̂` from the stored W draws | to build | E2, Table 2 |
| I10 | Probe P1 | done (`probe_p1_gastric.py`, job 29576766) | H3 |
| I11 | FO-CP training map; gradients and the Hessian (1,281 weights) by PyTorch autograd on the exact training objective, for correctness (decided 2026-11-19) | to build | F0–F2 |
| I12 | FO-CP separation: implicit gradient, projected ascent, starts, a posteriori attack | to build | F0–F2 |
| I13 | Master of about 200 lines on the probe's embedding, not `cp.py` (`embed_model` handles only sklearn types; `cp.py` carries anchors, rollback and eviction). Hidden layers embedded once when only the last layer changes; `zₖ` big-M | to build | F2 |
| I14 | SS1's realizable truth (arm ii); SS2's generator | SS1 done; SS2 to build (raw-rate binomial, two truth arms) | F2, P2-net |
| I15 | Parallel starts in `ascend` (S1), one process per start (`FOCP_WORKERS`) | done, bit-identical | reactor runs, SS2 |
| I16 | Closed-form `L_θy` (S2; the current Hessian route is already the fastest) | done, default after the paired check |
| I20 | Derivatives on a GPU (`FOCP_DEVICE=cuda`), retraining on the CPU | done; end-to-end 6 to 7× over 6 CPU workers (job 31008422) | reactor runs, SS2 |
| I17 | `probe_focp.py --stage f2_wrap` (W1): the reactor wrapper on the stored bootstrap fits, long limit, every incumbent logged and judged | done; jobs 30996628, 31000623 (`wrap_limits.py` for limits) | equal-feasibility table |
| I18 | `probe_wfp.py --stage wrapper` (W2) | done; job 30996678 (100 redraws) | WFP table |
| I19 | SS2 networks: screen and CV per outcome, the truth networks, FO-CP with five sets and a joint radius (c) | after P2-net | third example |

Everything beyond a probe goes through `sbatch`. E1 is many short solves,
split by method and cost vector into `mit_quicktest` or `mit_normal`
arrays. The simulated radius at 200 draws is a cluster job.

## Data

| Problem | Have | Enough for |
|---|---|---|
| Reactor | ODE oracle; generator for any n and σ; 1,000 cached designs; all baselines; Ovalle et al.'s cost draw | E1 once I2 to I5 exist |
| Chemotherapy | 416 real arms, six outcomes, arm sizes, judge ensemble, subsampling protocol, all baselines | E2 once I6 and I7 exist; no ground truth, so practical claims only |
| WFP | nothing in the repo; OptiCL's public data (5,000 baskets) | E3 once I8 recovers the truth function |
| SS2 | the real arms' covariates and sizes; a fitted model per outcome as truth | P2 once I14 builds the generator |

## Sequence

**Handoff (2026-11-30 evening; for the next session).** JS chose to build
TWO new multi-constraint examples, the grid and pricing (`probe_newinst.py`,
both GO; see progress 2026-11-30 "Three new multi-constraint instances").
Rationale: pricing has the broadest application base and OR readership
(Ferreira, Lee & Simchi-Levi 2016, 751 citations); the grid is where networks
are embedded as constraints today without guarantees (Panagi et al. 2026;
Zeng, Liu & Zhang, IEEE TPWRS 2026 on the same 33-bus feeder; Kody et al.
2022). The recommendation feed is not pursued.
Status 2026-12-01 (overnight): built as `probe_multi.py` (+ `submit_multi.sh`).
GRID DONE (progress 2026-12-01): FO-CP as prescribed (gap-aware radius)
1.00 joint truth at 6.7%, the cheapest method at its nominal level; at equal
feasibility it ties the margin, and the wrapper is cheapest at 0.9.
PRICING WITH THE MIP START DONE (progress 2026-12-02): FO-CP certified (1.00 truth when
converged at R_gap) but the dearest method at equal feasibility after C-MICL (0.95: 29.9% vs
margin 19.2%); masters rarely proved optimal; pricing is the unfavourable case. Grid unchanged
with the start. Earlier status:
PRICING DONE except the wrapper (progress 2026-12-01): FO-CP at 0.75 x R_gap
prescribes on only 59 of 100 because its masters time out as cut networks
accumulate (no abstentions; 0.97 truth when it prescribes); only the margin
and conformal pass the time-limit rule. One-SE model choice tried (jobs
31172298/31172299): masters solve more often but the smaller networks
underfit (truth drops for every method), so not a fix. For JS: dropping
slack cuts from the master (recommended) or a longer master limit.
Tasks, in order, for each of the grid and pricing:
1. Model choice per learned output: nominal MIO screen + 5-fold CV over
   architectures and α on a pilot draw (as `probe_ss2.py` stages screen/cv;
   argmin CV, the rule used everywhere).
2. A per-redraw `fit` stage: polished θ₀ (`probe_focp.polish`, fix A),
   clean-label fits, radius (c) joint over the outputs on a domain sample
   (Gaussian σ for the grid; Poisson σ = sqrt(d) per row for pricing, as
   SS2's per-row binomial σ, labels boxed at 0 for counts), and the
   baselines' own fits.
3. A `run` stage: nominal, margins, FO-CP (one set per output, joint radius,
   a cut per violated output, attack), split conformal and C-MICL per output
   (one- and two-sided), the wrapper (P = 20, a grid; P = 50 at a = 0).
   Reuse `probe_ss2.py`'s run stage and `probe_p3multi.py`'s FO-CP stage
   (both already do multi-constraint FO-CP; P3's 17 runs: joint truth 1.00
   at +6.7% vs a 2σ margin at +21.9%).
4. 100 redraws (CPU, 6 workers; mit_preemptable), summary with the
   equal-feasibility frontier (as `frontier_wfp.py`) and the time-limit rule
   (`q5_optimal.py`).
**Gap-aware radius (c): proposed 2026-12-01, ADOPTED (JS, 2026-12-02).** On pricing, W's
max over the domain sat where a product's demand is near 0 (h0 ≈ 1 to 2
against a capacity of 13), where ‖σ s(x)‖ is small (σ = sqrt(d)) and a
retrain moves h by 2 to 5 units: R = 27 on the pilot redraw. Those points
cannot break a certificate. FO-CP adds no margin: its master is the
nominal constraints plus the cut networks. But to first order, the cuts
enforce max over ‖z‖ ≤ R of h(x; T(ȳ + σz)) = h0(x) + R‖σ s(x)‖ ≤ b, and
radius (c)'s argument rests on that reading (the open step in FO-CP's
guarantee). Given it, a draw can cause a violation at x only if its adverse
change exceeds the slack g(x) = sense (h0 − b) ≥ R‖σ s(x)‖, so
P(violation at x*) ≤ P(W_gap ≥ R) with W_gap = max over {adverse change
> g ≥ 0} of g / ‖σ s‖. That is radius (c)'s argument, and W_gap ≤ W on
every draw. Pilot: R_gap = 5.7 (per output 1.0 to 5.7, against 6 to 27).
`probe_multi.py` runs FO-CP at both (s × R, s ∈ {0.5, 0.75, 1}; s × R_gap,
s ∈ {0.75, 1, 1.5}). If it holds up, it is the as-prescribed radius
everywhere (outline Section 3; the reactor and WFP would need it recomputed).
**DECIDED (JS, 2026-12-02; the radius part REVERSED the same day, see RESULT below): the
gap-aware radius is FO-CP's prescribed radius, and every method gets the same 1-hour
wall-clock budget per decision** (outline Section 6 preamble).
FO-CP's loop under the budget (`probe_multi.py --budget 3600 --inter-limit 60`, Gurobi on the
job's 6 cores): masters before convergence stop at 60 s with their incumbent; a master whose
incumbent separation certifies is re-solved with the rest of the budget; no round cap.
Pilot on pricing redraws 0 to 19 at R_gap and 0.75 × R_gap (job 31337568), then the same
budget with full masters (31337570) to isolate the 60 s trick. Linearized cuts (tangent
networks sharing θ₀'s binaries) ruled out by the check of 2026-12-02 (progress): on pricing
neither weight-space nor label-space linearization tracks the retrained cut networks.
SUBMITTED 2026-12-02: reactor arm net (job 31338598, `submit_f2_gap.sh`: `probe_focp.py
--stage radius_gap`, then F2 `--radius gap --r-scale s --budget 3600`, s ∈ {0.5, 0.75, 1}; arm
ode = tasks 100-199 still to submit, submit cap) and WFP (job 31338937, `submit_wfp.sh
STAGE=focp_gap`). Reactor and WFP masters solve in seconds and every baseline passes the
time-limit rule at its old limit, so the budget changes only FO-CP's round cap there; baselines
are not rerun. Recomputing W with the committed seeds reproduces the committed draws
exactly on only 10 and 8 of 100 reactor redraws (38 of 98 on WFP), but R's median agrees
(net 4.21 vs 4.18, ODE 4.37 vs 4.44): retrains diverge across nodes (chaotic, as documented),
so the radius is reproducible in distribution only. (A local check had suggested a different
θ₀; not confirmed.) θ₀ stays unpolished here, to keep the pairing with the baselines.
**RESULT 2026-12-02 (progress): R_gap under-protects on the reactor and WFP** (clean
0.87 / 0.91 / 0.93, truth 0.74 / 0.64 / 0.63 at s = 1 against a 0.9 target; plain R gives
0.98 to 0.99 and 0.96 to 0.97). R_gap is about 0.6 R, and FO-CP at R_gap sits on the same
frontier as FO-CP at about 0.6 R. The gap argument needs slack ≥ R‖σ s‖ at x*, which FO-CP's
cuts do not give on about a third of binding limits. **DECIDED (JS, 2026-12-02): plain
radius (c) stays prescribed; R_gap is a one-paragraph counterexample; FO-CP under the budget
reports the best certified decision (certified fallback); the appendix stays lean.** Next
(new chat): the pricing redesign (10x volume per row, history prices in a band around the
optimum), a model-bias test on the reactor's ODE arm, and the a posteriori check at x*.
**STARTED 2026-12-02 (progress, "Pricing redesigned; tests of model bias ...").**
(A) `--inst pricing2` (M = 1000; prices and box at ±50% of each product's optimal price):
go on 3 local redraws (nominal 0/3 against the truth, 1σ margin 1.00 at 3.9%); every
architecture passes the screen; CV picks (32, 32) for d0, d2, d3. Pilot of 20 redraws:
fit 31367058, FO-CP at s × plain R under the budget (`--scales 0.5 0.75 1 --budget 3600
--mip-start`, rows `focpsb60c`) 31367060, baselines with every single MIP at 3,600 s
(`--mip-limit 3600`) 31367091. Go to 100 redraws if cost at equal feasibility is in
the range of the 8 to 10% gains in Ferreira et al. (2016) and Ito & Fujimaki (2017).
(B) `submit_f2_bias.sh` (31367421): FO-CP at plain R on both arms with `--bias-margin`
(floor + sqrt(σ̂² − σ²)), `--trust hull` (OptiCL's convex hull) and both; the net arm
is the control. Decisions sit outside the hull (94% nominal, 80% FO-CP) but no farther
from the data than the data's own spacing, so only the hull is tested. (C)
`probe_posterior.py` + `submit_posterior.sh`: 200 fresh retrains per redraw score every
stored decision; calibrated by method against the observed violation rate.
**RESULTS (progress 2026-12-02 night and 2026-12-03 early; proposals for JS).**
(A) pricing2 pilot: FO-CP converges on 20/20 at every radius; at equal feasibility
against the truth every method costs 2.5 to 4.7% (FO-CP 3.0%); extended to 100
redraws (31409736/37/38). (B) No bias fix: the bias margin and the hull each buy the
last 2 to 4 points against the truth at about +1.7 points, but a larger radius buys
the same more cheaply (31367421, 31409800). (C) The fresh-retrain check is not valid
under selection on curved models; the certified level is valid everywhere but loose;
proposed: report the level.
**RESULT (progress 2026-12-03 morning; proposals for JS).** (A) pricing2 at 100 redraws
(31409736/37/38): at equal feasibility against the truth every method but C-MICL costs 3 to
4% (0.9: FO-CP 2.97%, wrapper 3.05%, margin 3.46%; 0.95: wrapper 3.36%, margin 3.79%,
FO-CP 4.31%). The wrapper at a = 0 (P = 20) reaches 1.00 against the truth at 3.25%, proved
optimal on 99/100; FO-CP as prescribed 1.00 at 8.9% (about the literature's 8 to 10% gain),
certified fallback 0.94 proved optimal at s = 1 (just fails the rule). With 100 redraws the
fresh-retrain check reads low by about 2x at small values on pricing2 too; the certified
level stays conservative. Decided: pricing2 replaces pricing, which is dropped entirely (JS, 2026-12-03);
the wrapper's win at full feasibility reported as is.
**Rerun plan for the gap-aware radius (2026-12-01; R_gap accepted 2026-12-02; loop settings
from the budget pilot).**
(1) Reactor: add W_gap to `probe_focp.py stage_radius_c` (floor h >= 50: g = h0 − 50,
adverse change = retrained − θ0 in its convention), written to new `radius_c_*_gap.json`
files (fresh draws; committed radius files untouched); F2 at s × R_gap, s in {0.5, 0.75, 1},
both arms, 100 redraws, through F2's existing `--R` path with a `_gap` suffix. (2) WFP: the
same in `probe_wfp.py stage_focp`'s radius block, then FO-CP at s × R_gap. (3) Every FO-CP
master gets the MIP start (`probe_multi.py --mip-start`; port it to probe_focp/probe_wfp,
harmless where masters already solve). (4) Frontiers and the time-limit rule redone with the
R_gap rows; the plain-R rows kept as the comparison. Cost: about a day of preemptable time.
SS2 certified-fallback pilot DONE (job 31094168; progress 2026-11-30 "SS2's
certified fallback"): 12 of 12 cohorts certified, all truth-feasible, but only
at r = 1 to 3 where ε̂ = 0.96 to 1.00 (vacuous); FO-CP abstains at ε = 0.1 on
every cohort; the nominal is already truth-feasible on 11 of 12. No timeouts.
JS DROPPED SS2 (2026-12-01). Also still open:
JS's call on the df-corrected σ̂ as recipe step 1 (proposed, not rerun).

Revised 2026-11-29 for DB's focus (networks and FO-CP, three examples).
Done: F−1, P1, the FO-CP gate (F0, F1), F2 and its baselines and frontier on
the reactor, WFP with FO-CP and the baselines except the wrapper.

1. Wrapper: I17 and W1's pilot (reactor), I18 and W2 (WFP), in parallel on
   the cluster. Then W1 in full if the pilot allows.
2. Speed-ups: done (S1 + S2; reactor loop about 3 minutes median on 6
   cores). S3 and S4 not needed.
3. Third example: P2-net done, GO (2026-11-29); JS confirmed SS2
   (2026-11-30). I19 built (`probe_ss2.py`: five sets with the known
   binomial σ, joint radius (c) over the cohort's sampled slice, nominal and
   margins on the same θ₀); model choice (screen + CV per outcome, jobs
   31075956/57) and a 5-cohort pilot at s ∈ {1, 0.5, 0.25} (job 31076080)
   queued. A local smoke test abstained at s = 1 (every outcome violated by
   2 to 4 median σ after one round of cuts; a margin of 1.5 median σ was
   already infeasible on that cohort), so the certified fallback (largest
   radius scale per cohort, its own ε̂) may carry SS2. Then conformal,
   C-MICL and the wrapper per outcome. Redesigned 2026-11-30 (JS): one fit
   per redraw for all 96 cohorts, union radius, θ₀ polished (fix A; reactor
   paired check passed, jobs 31089947/31085480), labels boxed in [0, 1].
   Union radius still 8.9 / 14.6 on redraws 0 / 1, so SS2 runs the
   certified fallback (job 31094168, redraw 0, cohorts 0 to 11).
3c. New multi-constraint instance (JS, 2026-11-30: new and practical, OR or
   ML, not routing, not the reactor; P3 dropped). Three go/no-go probes in
   `probe_newinst.py`, all GO: distribution-grid EV/PV dispatch on the
   33-bus feeder with four learned voltage limits (after Panagi et al.
   2026), multi-product pricing with learned demand under capacity
   (Ferreira et al. 2016), and a recommendation feed with learned retention,
   complaint and small-creator limits. Nominal joint truth feasibility 0.00
   / 0.00 / 0.10; margins of 2σ restore 1.00 at 11 / 36 / 37%. JS to pick
   one or two; then screen + CV, FO-CP, baselines.
3b. P3 (dropped 2026-11-30; JS asked for a second multi-constraint, non-chemotherapy problem):
   the reactor with benzene ≥ 50, ethane ≤ 0.055 and H2 recovery ≥ 0.62,
   exact ODE truth (`probe_p3multi.py`). GO (job 31094467): nominal joint
   truth feasibility 0.10, margins of 1 / 2 σ give 0.70 / 1.00 at +7 /
   +22%. Next: FO-CP with three sets and a joint radius, and the baselines.
4. Open FO-CP items that carry over: one-sided split conformal (done
   2026-11-29, misses the target at `x*`; progress); σ from CV (WFP done
   2026-11-30: σ̂ 22% high, FO-CP 0.99 vs truth at +0.8 points; two fold
   fits failed, consider a robust σ̂; reactor done 2026-11-30: σ̂ 7 to 10%
   high, FO-CP 0.98 / 1.00 vs truth at +0.3 / +0.65 points on net / ode, no
   wild estimates; σ̂ becomes the as-prescribed headline; robust σ̂
   compared 2026-11-30: the in-sample df-corrected residual
   `‖ȳ − ĥ‖²/(n − tr S)` is unbiased on the reactor and 9% high on WFP
   against 7 to 25% for out-of-fold estimators, proposed as step 1; WFP
   redraw 91's θ₀ was a dead fit, now guarded in `cold_fit` and rerun, job
   31076799); WFP frontier (done:
   FO-CP cheapest by a hair, ties the margin; refreshed 2026-11-30 after the
   dead-fit fixes, jobs 31076799/31077168: unchanged against the truth, the
   wrapper now cheapest vs the clean-label model at 0.95 by 0.05 points);
   residuals (T2); radius (c) over-coverage (1.5×); Q5's time-limit rule (settled and applied 2026-11-30),
   applied to every method from the incumbent logs.
5. T7 and T8 (FO-CP's stopping and radius), alongside.
6. The RC's place (with DB), then the tree results' place; real
   chemotherapy (E2) only if the RC stays in.
7. Draft the methods, theory and experiments sections in the outline.

## Risks

RC and the reactor:

- The nominal decision may not fail. It did not on cubic ridge at the fixed
  cost (0.96 against the ODE); on Ovalle et al.'s costs it did (0.66 cubic,
  0.18 to 0.25 network; job 29141177).
- The gap between the clean-label model and the truth may dominate, so that
  feasibility against the ODE is decided by bias in either direction. On
  cubic ridge the gap (about 1.8) matched the simulated margin (1.9).
- The radius may overshoot: no violations in 100 redraws at ε = 0.1. The
  result is then the margin's shape at matched feasibility (H2), and the
  guarantee is described as conservative.
- The last-layer RC covers only noise entering through the last layer. If
  most of the network's error comes from the hidden layers, the margin is
  too small against the ODE even though the theorem holds.
- The RC may not be cheapest at matched feasibility, since `‖s(x)‖` misses
  model misfit that C-MICL's width model can pick up.
- The solver's radius is slow: 43 s per draw on cubic ridge; FO-CP's W_c is
  unmeasured.

Chemotherapy:

- Five margins may leave the RC infeasible for many cohorts. Mitigations:
  the binomial σ, the radius over prescribed slices, the certified fallback.
- Under the binomial σ the RC may prescribe and still miss against the judge
  where the models misfit; the judge's verdict is reported beside the
  certified level.
- The judge cannot separate methods: the audit put the 0.9 target inside its
  uncertainty band for most cells. Report orderings and the fraction
  prescribed there, and keep feasibility levels to the reactor.

FO-CP:

- Local separation gives no certificate; the a posteriori attack measures
  the gap but does not close it.
- Radius (c) is first order for networks and guarantees only against a
  resampled model (T8).
- FO-CP sees label noise, not bias, so on the end-to-end network it may miss
  against the ODE as the network RC did. SS1(ii) separates the two.
- The master grows by one embedded network per cut, and separations are not
  shared across cost vectors.
- Referees will ask about convergence and what stopping certifies (T7); a
  scenario-optimization baseline; links to adversarial training (min-max);
  runtime against n and the number of cuts, and against the RC; the
  separation gap; robustness to training randomness; and why an ℓ₂ label
  ball, which contains coherent shifts independent noise does not produce.

WFP:

- Its truth function has unpublished constants. If the public data does not
  recover them, ask OptiCL's authors.

## Why the earlier approaches are not the paper's method

Up to September we compared cutting planes over a random bank, the wrapper,
a right-hand-side margin and C-MICL, each tuned on its own parameter (the
dial sweep). Numbers are from the reactor dial cell (balanced cost, 10
folds, ODE test stage of 2026-09-07) and the gastric cell (2026-09-08).

| Approach | What it did | Why it is not the method | In the paper |
|---|---|---|---|
| Cutting planes over a random bank | Drew 200 relabelings from an ellipsoid of radius rho, retrained on each, cut the worst at `x*`, stopped at tolerance tau. With several constraints, a cut that left a protected cohort infeasible was rolled back | The bank is a finite sample of the set, so stopping shows feasibility for the drawn models only. rho and tau were tied to no violation level and were set against the ground truth; the working rho had to be re-measured per instance (rho = 1 never passed 0.30, rho = 2 delivered), and results depended on the bank's seed. For affine models the worst relabeling has a closed form, `R s(x)/‖s(x)‖`. The rollback gave up robustness wherever it was unaffordable, with no stated level | Out as a method; one sentence in Section 4. FO-CP brings the loop back with optimized separation and a radius set by ε; the bank is its ablation (F1). The rollback's role passes to the certified fallback |
| Right-hand-side margin | Tightened the constraint by a constant m | Same at every x, with no rule for its size: `m* = 4.0` was found only with the oracle. At 0.9 feasibility the most expensive tuned method (6.043, against 5.816 for cutting planes and 5.885 for the wrapper). On gastric a large m makes the problem infeasible (m = 0.75 solved 20% of contexts) | Baseline |
| Wrapper | Embedded 20 bootstrapped models and required a fraction to hold | The fraction is tied to no violation level. At its strictest it reached 0.00 and 0.10 on the two rho columns where cutting planes operated; it embeds 20 models; on gastric it solved 64 to 68% of contexts | Baseline |
| Robust regression | Trained a label-robust model and embedded it nominally | Acts on the learner, not the embedding | Out; Paper B |
| The dial sweep | Tuned each method's parameter against an oracle and compared the tuned points | The paper claims no tuning is needed, which a tuned protocol cannot test. One cost vector and 10 folds, so feasibility moved in steps of 0.1 | Survives as the equal-feasibility comparison (Figure 2), on 100 redraws |
| Analytic synthetic instance | Known `f_true` | The reactor gives an exact truth on an instance from the literature | Out |

The earlier work supplies the motivation in Section 1: nominal was
ODE-feasible in 0 of 10, and every tuned safeguard reached 0.9 only when
tuned against the truth.
