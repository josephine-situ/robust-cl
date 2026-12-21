# Constraint Learning under Label Noise

Target: *Operations Research*. Josephine Situ and Dimitris Bertsimas.
Version 4 (2026-11-16, after the meeting with DB). Version 3 (2026-11-14) is
this file's previous commit; it superseded `paper_outline_v2.md`.
Experiments and sequencing: `paper_plan.md`. Proofs: `paper_a_guarantee.md`.

**What changed from v3 (DB, 2026-11-16).** Exploratory: outline and plan
only, `paper.tex` untouched.

- A second method, for any model trained by a differentiable loss (DB's
  "non-parametric" method): cutting planes whose separation problem is
  solved by first-order methods through the training map (FO-CP; Section
  2.2). One paper, two methods. The RC shares FO-CP's constraint form, not
  its radius argument; FO-CP's radius is **[open]** (Section 3).
- Semi-synthetic instances come first (Section 6.0): the reactor, WFP as
  regression with its closed-form truth, and semi-synthetic chemotherapy.
  Real chemotherapy data (6.3) comes last.
- **Focus (DB, 2026-11-29): regression with neural networks and FO-CP, on
  three examples**: the reactor, WFP and a third (chemotherapy or another).
  This supersedes, for the main line, "no single lead model" (JS, the same
  day: the RC across ridge, trees and the frozen network, FO-CP across smooth
  models). **[open]** the RC's place (FO-CP's closed-form case, a supporting
  section, or an appendix) and the tree results. The multi-constraint
  examples are the distribution grid and pricing (JS, 2026-11-30 evening;
  Section 6.0). SS2 chemotherapy is dropped (JS, 2026-12-01): FO-CP
  abstains at ε = 0.1 on every cohort and its certified fallback is
  vacuous.
- The abstract and contributions 1–4 still describe the RC alone. Rewrite
  them for two methods.
- **Structure (JS, 2026-12-04):** the paper leads with FO-CP; the RC and its
  guarantee are the analysis that sizes FO-CP's radius ("Sizing the radius", after
  FO-CP); the formulations appendix is dropped. This settles the RC's place above.

**What changed from v2 (in v3).**

- The paper is organized around a practical claim, with the theory as its
  justification. Experiments are about 40% of the paper.
- The paper stands on its own: the claim is that the method delivers the
  feasibility it targets, without tuning, at a lower cost than existing
  safeguards. C-MICL, the wrapper and a constant margin are baselines on equal
  footing.
- Theory is one section: one theorem, the radii, several constraints. Proofs go
  to the appendix. The guarantee is against the clean-label model; the gap to
  the truth is measured, and the bias margin is a remark.
- Chemotherapy uses the real data, with Maragno et al.'s evaluation protocol.
- The paper is not tied to the existing dial-sweep experiments. The random-bank
  cutting planes are out.

**Narrowed on 2026-11-14 (late), after a first solver test.**

- Three problems and four displays in the main text. The reactor is one set of
  runs that gives Table 1, Figure 2 and Figure 3.
- The lead model on the reactor is Ovalle et al.'s network with the robust
  counterpart on its last layer, not cubic ridge. With cubic ridge the nominal
  decision was already feasible under the ODE in 96 of 100 redraws, so it does
  not show the failure, and no reference paper embeds that model.
- The reactor uses Ovalle et al.'s 100 cost vectors, with the noise redrawn for
  each. The separate fixed-cost design is dropped.
- Every baseline runs on the same model as the robust counterpart.
- Models are fixed before the pipeline runs, as Ovalle et al. do.
- Forests appear once, on chemotherapy.
- Classification is a paragraph in the discussion, not a section.
- Robustness checks are cut to three appendix tables.
- Results are means with standard errors. No formal hypothesis tests.

Status tags: **[proved]** checked by hand, **[to prove]** believed true and not
written out, **[open]** not known to work, **[to run]** experiment not run.
Nothing in Section 6 has been run on the paper's models. The claims there are
hypotheses, not results.

## Abstract

Draft, with placeholders for the numbers:

> In constraint learning, a constraint with no known form is replaced by a model
> fitted on data and embedded in a mixed-integer optimization problem. When the
> training labels are noisy, the optimizer selects the point where the model
> errs in its favour, so the prescribed decision often violates the true
> constraint. We propose a robust counterpart whose margin `R‖s(x)‖` grows with
> the sensitivity of the prediction at `x` to the training labels. It applies to
> ridge regression, trees and forests, and last-layer networks, uses every
> training row [provisional: false for a network fitted by sample split, see
> R4 in `paper_plan.md`], and is solved as a mixed-integer second-order cone problem or by
> finitely many cuts. We prove that, at any feasible decision, however it was
> chosen, the probability of violating the constraint of the model fitted on
> noise-free labels is at most ε, and size the radius from sampled noise
> scenarios using only the fitted model and the noise level. On a membrane reactor design problem
> with a mechanistic ground truth, the nominal decision is feasible in [N]% of
> runs and the robust counterpart in [X]% at a target of 90%, at [Z]% lower
> cost than a constant margin, the bootstrap wrapper and conformal constraint
> learning at the same feasibility. On chemotherapy regimen design with real
> trial data and five learned toxicity constraints, it certifies a regimen at
> the 90% level for [A]% of cohorts, against [C]% for the best baseline. Every
> other cohort receives the regimen with the highest certified level, or is
> reported as one for which the data support no safe regimen.

## 1. Introduction

- **Open with the failure, in numbers.** On the reactor with the network of
  Ovalle et al., the nominal decision is infeasible under the ODE in most runs.
  **[to run]** on the paper's design; the existing 0 of 10 is for one fixed
  cost in the old harness.
- **Why it happens.** The optimizer searches for the point where the model is
  most optimistic. A bound that holds at a fixed `x` does not hold at `x*`.
- **Why existing safeguards fall short.**
  - A constant margin pays the same everywhere, and nothing says how large to
    make it.
  - The wrapper (Maragno et al.) embeds P bootstrapped models and requires a
    fraction of them to hold; nothing ties that fraction to a violation level.
  - C-MICL (Ovalle et al.) does vary its margin with `x`, through a second
    model trained to predict the size of the first model's error. That width is
    itself learned, so it has errors of its own, and the optimizer can exploit
    a point where the width is underestimated just as it exploits the
    prediction. It also holds out a calibration split and doubles the embedded
    model.
- **What we do.** A margin that varies with the decision and is computed, not
  learned: `R‖s(x)‖` follows exactly from the fitted model and the training
  inputs. It is large where few training labels determine the prediction and
  small where many do, by construction. One model is trained and embedded.
- **What a practitioner gets.** A radius set from the target violation level,
  with no ground truth, no calibration split and no tuning run.

### 1.1 Contributions
1. A robust counterpart for learned constraints under label noise, for every
   model that is affine in its training labels once its structure is fixed.
2. Exact solution methods that keep the problem in a class solvers handle: one
   second-order cone for linear models and last-layer networks, finitely many
   cuts for tree ensembles.
3. A violation guarantee at the optimizer's own choice of `x*`, with a radius
   sized from sampled noise scenarios that is much smaller than the
   closed-form bounds.
4. Experiments on a design problem with a mechanistic ground truth and on two
   case studies from the constraint-learning literature, showing that the
   method reaches its target feasibility without tuning and at lower cost than
   a constant margin, the wrapper and conformal constraint learning. Where the
   **[revised by W1, 2026-11-29: at equal feasibility the wrapper, tuned with
   the oracle, is cheaper than FO-CP on the reactor wherever it reaches the
   level; FO-CP beats the margin, split conformal and C-MICL. The claim
   becomes: FO-CP reaches its target on every instance with no tuning, while
   the wrapper's level at a fixed setting varies by instance (a = 0: 0.90 to
   0.97 on the reactor, 0.77 on WFP) and its setting must be read with the
   oracle.]**
   target cannot be met (several binding constraints), it prescribes with a
   certified level per decision instead of failing. **[to run]**
5. **[added 2026-11-16, open]** A counterpart for models trained by a
   differentiable loss that are not affine in their labels (networks trained
   end to end): cutting planes whose worst-case relabeling is found by
   gradient ascent through retraining. On affine models its cut is the RC's.

### 1.2 Literature (one page)

Checked 2026-11-14. Per-paper notes, quotes and how much of each was read:
`paper_a_literature.md`. Every reference is in `paper_a.bib` and in Zotero
(Robust CL collection).

**Update (2026-12-21, JS): second check, cite only.** New and missed work, now cited
in `paper.tex`: selected-risk calibration (Thind et al. 2026: conformal coverage does
not bound violation at the returned decision; certifies a margin over a distribution
of objectives with a noise-free simulator); validity domains (Shi et al. 2024; Zhu and
Burer 2026); Bertsimas and Boucher (2025, loss-based uncertainty sets for predicted
parameters); feedback covariate shift and selection-conditional coverage (Fannjiang et
al. 2022; Jin and Ren 2025); the nearest network theory for radius (c) (Kuzborskij
and Abbasi-Yadkori, JMLR 2026); certified poisoning bounds (Sosnin et al.). C-MICL is
NeurIPS 2025. No new baseline; novelty unchanged. Evidence: `paper_a_literature.md`,
"Second check".

- **Constraint learning.** Fajemisin et al. (survey); OptiCL (Maragno et al.):
  trust region (convex hull, no probabilistic content) and the bootstrap
  wrapper (α is a conservatism knob; the paper never ties it to a violation
  probability).
- **Conformal.** C-MICL (Ovalle et al.). Its Theorem 4.1 holds for an
  exchangeable test point and reaches the optimum through Assumption 4.1
  (feasibility and coverage conditionally independent), which the authors say
  "could potentially fail" (Sec. 6). Still an arXiv preprint.
- **Other uncertainty-aware constraint learning.** None models the fitted
  model's error under label noise. Alcántara and Ruiz embed an estimated
  conditional quantile (the outcome's own spread; the quantile's estimation
  error is untreated). Cremer et al. tune per-split margins on embedded trees
  against a simulator: a precedent for an x-dependent margin, found
  empirically, and a clean statement of the selection problem (99.9% accurate
  rule, 0% at optimized points). DCL (Oztekin et al., 2026) localizes the
  surrogate and names feasibility certification as open. **Xavier et al. is
  learning-to-optimize, not constraint learning: dropped.**
- **For FO-CP** (checked 2026-11-18; `paper_a_literature.md`). Its
  separation is bilevel label poisoning (Mei and Zhu 2015; Biggio et al.
  2012; Muñoz-González et al. 2017; Jagielski et al. 2018), its first step
  the influence function (Koh and Liang 2017), and its loop a cutting-set
  method with a local pessimizing oracle (Mutapcic and Boyd 2009; Bertsimas,
  Nohadani and Teo 2010). Closest in purpose: poisoning a predict-then-
  optimize decision (Kinsey et al. 2022) and influence of noisy points on
  decisions (Zhang, Amin and Perakis 2026); both read in full 2026-11-19:
  in both the learned quantity is the objective over a known feasible set,
  and neither robustifies a constraint (Kinsey et al. attack; Zhang et al.
  reweight training points against a clean validation set and bound
  regret). **Not claimed:** any of the parts. **Claimed (not found):** adversarially
  retrained models as cuts protecting a learned constraint. Protecting a
  fraction of the constraints is Gorissen et al.'s (2015) "K out of N";
  imposing sampled retrained models is scenario optimization (Campi,
  Garatti and Ramponi 2018 for non-convex problems).
- **Robust optimization.** Bertsimas and den Hertog; Bertsimas, Gupta and
  Kallus; Hong, Huang and Lam (data-splitting guarantees for the optimized
  decision, the closest OR precedent for a guarantee at the optimum). For a
  linear model the label ball is an ellipsoid on the coefficients, so with the
  closed-form radius the RC *is* Goldfarb and Iyengar's ellipsoidal
  counterpart; Hüllen et al. do RO on surrogate parameters. Cutting sets:
  Mutapcic and Boyd; Bertsimas, Dunning and Lubin.
- **Simultaneous inference.** Bands restricted to a region of the covariates
  are classical (Wynn and Bloomfield 1971; Naiman 1987), and Liu et al. (2005)
  already simulate the critical constant by optimizing over the region on each
  draw (a QP over a box): that is our scenario radius for a linear model.
  Liu (2010) surveys it. Sup-t bands: Montiel Olea and Plagborg-Møller.
  Scheffé. Validity at a data-selected point via a simultaneous band is the
  projection argument of PoSI (Berk et al.) and inference on winners
  (Andrews, Kitagawa and McCloskey). Optimizer's curse: Smith and Winkler.
- **Uniform bounds in safe learning.** Safe BO (Srinivas et al.; Sui et al.;
  Berkenkamp et al.) and safe linear bandits (Amani et al.) impose
  "mean + β·sd ≤ b" with β valid over the whole domain. **Closest precedent
  for the margin: Fiedler, Scherer and Trimpe (2021)**, whose noise term for
  kernel ridge is a radius times the same ‖s(x)‖, uniform over the domain. It
  is not constraint learning: the setting is learning-based robust control,
  where a GP learns unknown dynamics and a robust controller is designed
  against the resulting set of models. No paper in the constraint-learning
  literature has the margin. GP chance
  constraints in global optimization (Schweidtmann et al.; Wiebe et al.) have
  the same form with a Bayesian, pointwise probability. Thebelt et al. solve
  mean + κ·sd over tree kernels as an MISOCP with κ a tuning constant.
- **Statistical ingredients.** Honest forests (Wager and Athey); forest
  weights (Meinshausen).
- **What is new, stated against these.** The target is the clean-label model,
  so no bound on the true function's norm enters the radius (and the claim is
  weaker, which we say). The decisions the protection must cover are the
  mixed-integer feasible set, so each sampled scenario's worst-case decision
  problem is a global MIP solved to a bound. One label-space form covers
  ridge, last-layer networks and tree ensembles. The protection is imposed as
  a robust constraint, so the optimizer's choice inherits it. **Not
  claimed:** restricting a confidence band to a region or simulating its
  width by optimization (Liu et al.), the ellipsoidal counterpart for linear
  models, or validity at a selected point from protection that holds at every
  decision.

## 2. Problem and method

Written so that a reader can implement the method from this section alone.

- **Nominal problem.** Embedded model, domain constraints, trust region.
- **Label noise.** `y = y* + ε`, features certain. One sentence per case study
  on where the noise comes from (measurement noise in the reactor, sampling
  error of a trial arm's toxicity rate, survey noise in palatability).
- **Sensitivity vector.** `f(x; θ(y)) = s(x)ᵀy + c(x)`. Table of `s(x)` and
  `‖s(x)‖` per model class: ridge, last-layer network (hidden layers frozen,
  last layer refit by ridge), tree, forest.
- **Robust counterpart.** `f(x; θ̂) + R‖s(x)‖₂ ≤ b`. **[proved]** as the exact
  counterpart of an ℓ₂ ball on the labels. With known unequal noise levels
  (trial arms of different sizes) the norm is weighted by `σᵢ`.
- **Reading the margin.** For a tree, `‖s(x)‖ = 1/√n_leaf`: the margin is a
  standard error. For ridge and a last-layer network it is the square root of
  the leverage. The margin is large exactly where the optimizer is
  extrapolating.
- **Figure 1: dropped (2026-12-03).** A slice of the reactor does not show the
  failure: the violations are a fraction of a benzene unit and the decisions sit
  on known constraints (`paper_plan.md`, Finalization).
- **Choosing R: the recipe.**
  0. Fix the model before looking at the labels: class, architecture and
     hyperparameters. In the experiments the hyperparameters come from
     5-fold CV on one pilot noise draw, as a practitioner would choose
     them, over ranges that cover Ovalle et al.'s and Maragno et al.'s and
     restricted to sizes whose nominal MIO solves in reasonable time (60 s
     to optimality on 5 cost vectors; the robust methods' times are
     results), and stay fixed across the redraws;
     Ovalle et al.'s fixed settings appear only as an "as published" row.
     **[open: a practitioner CVs on the very labels they fit; whether the
     guarantee must cover that selection]** For a
     last-layer network, the hidden layers must not depend on the noise
     `s(x)` is meant to bound. The sample split (R4) meets that with one
     dataset but reached only 0.42 against the ODE; a network trained end to
     end goes to FO-CP instead. **[open: tied to the lead model]**
  1. Estimate σ from out-of-fold residuals (an upper confidence bound). The
     df-corrected in-sample estimate is a recorded cross-check, not in the paper
     (decided 2026-12-03).
  2. Size the radius for the target ε from sampled noise scenarios (Section 3).
  3. Solve. No ground truth and no held-out calibration rows are used.
  - Alternative for a practitioner with a validation oracle: choose `R` on it.

### 2.2 First-order cutting planes (added 2026-11-16) **[open]**

For a model trained by a differentiable loss that is not affine in its
labels. Specification, open choices and probes: `paper_plan.md`, "FO-CP".

- **Robust constraint.** `ĥₖ(x; ȳₖ + Δyₖ) ≤ bₖ` for all
  `‖Σₖₖ^{-1/2}Δyₖ‖ ≤ R`, where `ĥₖ(·; y)` is the model **retrained** on
  labels `y` and `Δyₖ` has one entry per training row of outcome k: one
  ellipsoid per outcome, as in the RC.
- **Loop.** At `x^t`, for each protected constraint, maximize the retrained
  prediction `ĥₖ(x^t; ȳ + Δy)` over the set by projected gradient ascent,
  a step accepted only if the retrained prediction increases (implicit
  differentiation through training, one linear solve per step; settings in
  the plan). If it
  exceeds `bₖ`, add the retrained model as a cut, enforced at `bₖ − τ`;
  cuts accumulate and are never removed; re-solve; stop when no cut is
  added. With exact separation this certifies robust feasibility at `bₖ`
  (restriction of the right-hand side); the separation is local, so the
  final decision is checked a posteriori by a stronger attack.
- **Which constraints are protected.** Binary `zₖ` chosen by the master,
  `Σ zₖ ≥ ⌈pK⌉`; the alternative is the certified fallback (largest feasible
  R).
- **Special case.** For a model affine in its labels, one step gives
  `R s(x)/‖s(x)‖`, the RC's cut. On a network the first step is the RC on
  the linearized network. The radius does not carry over (Section 3).
- **Training map** for nonconvex models: every retraining starts from one
  fixed `θ₀` (the nominal fit), runs lbfgs to a gradient tolerance, and
  standardizes labels with constants fixed from `ȳ`; the implicit gradient
  uses a damped Hessian and is checked against finite differences.

## 3. Guarantee at the optimum

Kept to about four pages. Proofs in the appendix.

- **Theory revision (2026-12-21).** The Gaussian action example motivates
  simultaneous protection. For an unknown isotropic scale, insert an upper
  confidence bound and allocate its failure risk separately [proved in draft].
  In the manuscript the scale is inside the norm and radii are dimensionless.
  Floor scenario radii at zero. Exact affine separation evaluates the full
  step even for arbitrarily small improvements. See the [audit](../notes/paper_a_theory_audit.md).

- **Layout (2026-12-21, Claude, from Codex's handover).** 4.1 affine models, 4.2 the
  guarantee (example, Theorem 1, closed-form radii in one paragraph with the
  corollaries in Appendix A, scenario radius), 4.3 several constraints and the
  certified level, 4.4 from affine models to networks (FO-CP on affine models, radius
  (c), the level for a network), 4.5 the recipe, 4.6 scope. The scale corollary is in
  the e-companion. Details: `paper_plan.md`, "Section 4 streamlined".

- **Theorem 1.** At any RC-feasible `x*`, however chosen, the violation
  probability is at most `P(W > R)`. **[proved]**
- **Radii.** The RC at radius `R` protects against every noise scenario in an
  effective uncertainty set `𝒰_R` (a scenario is in it if no RC-feasible `x`
  is pushed past its margin); `𝒰_R` contains the ball of radius `R` and is
  larger. `W`, the radius the realized noise requires, is the largest
  normalized error of the model over the whole domain, so any `R` that `W`
  exceeds with probability at most ε works. Two
  ways to get one, in one table. (The pointwise value `σ z(1−ε)`, valid at a
  fixed `x` only, is not offered as a radius; it appears once in Section 6.2
  as the control that ignores selection.)
  - **Closed-form:** bound `W` without looking at the problem. Finite case
    `σ√(2 ln(K/ε))` (union bound over the K cells of a tree ensemble); subspace
    case `σ√χ²(d, 1−ε)` (a linear model or last layer with d features).
    **[proved]** These protect against every direction the noise could take in
    the model's parameter space, whether or not any feasible `x` can reach it.
  - **Scenario radius:** size `𝒰_R` so it contains a `1−ε` fraction of
    sampled noise scenarios, as data-driven RO sizes an uncertainty set
    (Hong, Huang and Lam). Smaller, because the feasible decisions reach only
    part of the parameter space. This is the radius the experiments use.
    Rule: sample N noise scenarios, solve each one's worst-case decision
    problem (the radius it requires), take the ⌈(N+1)(1−ε)⌉-th smallest. The
    realized noise and the N scenarios are exchangeable, so the violation
    probability is at most ε with no extra sampling-error term. **[to prove:
    short]** Each worst-case problem maximizes over the domain with the
    scenario fixed (the reverse of a separation problem); it is solved with
    the solver's upper bound, not estimated from a sample of decisions (a
    sample understates the required radius and so the radius). Needs the
    noise distribution up to scale (Gaussian in the main text).
- **Several constraints.** Risk allocation, ε/m per constraint (union bound)
  **[proved]**; the joint scenario radius as the tighter option **[to
  prove]** with the above. The experiments use the joint radius. When the
  decision has fixed context variables (a cohort's characteristics), each
  scenario's worst-case problem is taken over the treatment slices of the
  contexts prescribed for, not the whole box: valid for all of them at once,
  and smaller.
- **Protecting a fraction of the constraints (added 2026-11-16;** Gorissen
  et al. 2015, "K out of N", plus the nominal rows). However the optimizer
  chooses the protected set, a protected constraint is violated only if the
  noise leaves its set: `Wₖ > Rₖ` for the RC's radius,
  `‖Σₖₖ^{-1/2}eₖ‖ > Rₖ` for FO-CP's model-free radius. **[to prove: short]**
  Unprotected constraints carry only their certified level.
- **Remark: a different level per constraint (2026-11-18; remark only, no
  experiment).** With one set per outcome, constraint k can take its own
  radius Rₖ sized for its own εₖ (a severe toxicity stricter than a mild
  one). Sized one constraint at a time, this guarantees each constraint
  separately; with Σₖ εₖ ≤ ε (risk allocation) it guarantees them jointly.
  An unprotected constraint is the case εₖ = 1.
- **Remark: several models in one constraint (2026-11-18; remark only).**
  None of our instances has one as the literature writes them. Such a
  constraint gets one set over the labels of all its models; there the joint
  set is the tighter choice (margin `R‖(s_A, s_B)‖` rather than
  `R‖s_A‖ + R‖s_B‖`).
- **Certified level of any decision.** **[to write: the argument is Theorem
  1's proof]** For a decision `x`, let
  `r̂(x) = minⱼ (bⱼ − f̂ⱼ(x)) / ‖Σⱼ^½ sⱼ(x)‖`. Violation implies `W > r̂(x*)`,
  so `P(violation and r̂(x*) ≥ r) ≤ P(W > r)` for every r, however `x*` was
  chosen. Two uses:
  - It certifies any method's decision on one scale (Section 6.3).
  - It is the fallback when the RC at the target radius is infeasible:
    prescribe the decision with the largest `r̂` and report its level
    `P(W > r̂)`.

  The statement is joint, not conditional on reaching `r̂`; the wording must
  say so. **Its empirical check plots the joint rate P(violation and level ≤ α)
  against α, never the violation rate within bins of the level (review,
  2026-12-16).** With N sampled scenarios the level is
  `(1 + #{W̄ᵢ ≥ r̂})/(N+1)` from upper bounds `W̄ᵢ`; for networks (sampled lower
  bounds, fitted `s̃`) it is an empirical score. This is the principled form of the feasibility rollback in the
  earlier cutting planes, which gave up robustness with no stated level.
- **Estimated σ.** Guarantee with an upper confidence bound. **[to prove]**
- **When the structure is learned from the labels.** For ridge with its
  features and penalty fixed in advance the theorem holds as stated. For trees,
  forests and networks it holds when the structure (splits, hidden layers) is
  chosen on rows whose noise is independent of the rows that set the leaf
  values or last layer (honest fitting). The method itself runs on any fitted
  model with its structure frozen; an appendix table measures what standard
  fitting costs in violations and what honest fitting costs in accuracy.
- **Guarantee for FO-CP. [open, added 2026-11-16]** Theorem 1 does not
  carry over: the RC's simulated radius is not the radius of a ball
  containing the noise (3.6σ against `‖e‖ ≈ 32σ`); it works because an
  affine model sees the noise only through `s(x)ᵀe`. Three options: the
  model-free ball `√χ²(n, 1−ε/K)` per outcome (exact for any model if
  separation were exact; impractical: infeasible on cubic ridge, +15.7% of
  the objective range on the frozen network, `paper_plan.md` F−1); the linearized
  subspace (first order); or **the chosen one (2026-11-19)**, a sampled
  version of the simulated radius: for noise draws e′, retrain on `ȳ + e′`
  and take the quantile of `W_c = max over x ∈ X of [ĥ(x; ȳ+e′) − ĥ(x; ȳ)] /
  ‖s̃(x)‖` (s̃ the linearized sensitivity, X the whole domain), N = 200,
  each maximum replaced by Gurobi's upper bound. R is computed before the
  loop; it depends on the fitted network, so with redrawn noise it is
  computed per dataset or, if F2's pilot finds it stable, reused at its
  largest value. Exact for affine models, where it is the
  simulated radius; for networks motivated by the first-order expansion, with
  no probability claim (review, 2026-12-16: Prop. 2 needs upper bounds and a fixed
  `s`; the network radius has sampled lower bounds and a fitted `s̃`). On affine
  models FO-CP returns an RC-feasible decision whose cost lies between the RC
  optima at `b` and `b − τ`; it does not solve the RC exactly. Separation is local, so stopping certifies nothing for
  a nonlinear model; the final decision gets an a posteriori attack.
  **Gap-aware version (adopted, JS 2026-12-02):** count only points where the
  draw's adverse change exceeds the nominal slack g(x) = sense (h0 − b) ≥ 0,
  `W_gap = max over {adverse change > g ≥ 0} of g / ‖σ s̃(x)‖` (0 if none).
  Same argument, given the first-order reading that FO-CP's cuts leave slack
  ≥ R‖σ s̃(x*)‖ at x* (the open step); `W_gap ≤ W` on every draw. It removes
  points far from any limit that inflated R (pricing: R 15.3 → 5.8 median).
  **But it under-protects on the reactor and WFP (2026-12-02):** at R_gap ≈
  0.6 R, FO-CP reaches 0.87 to 0.93 against the clean-label model and 0.63 to
  0.74 against the truth (target 0.9), because its cuts leave less slack than
  R‖σ s̃‖ on about a third of binding limits. **Decided (JS, 2026-12-02):
  plain radius (c) stays the prescribed radius**; R_gap appears only as a
  one-paragraph counterexample showing why the first-order step matters. An
  a posteriori check at x* (retrain on fresh draws, estimate the violation
  rate there) was built and run (2026-12-02): 200 retrains from θ₀ on
  `ȳ + σe′`, scoring every stored decision. **It is not valid at the
  optimizer's decision**: close on the grid, low by about 2x at
  small values on pricing2, and on the reactor and WFP it understates the violation rate 2 to 30 fold,
  because x* is selected where this draw's noise flatters the model and fresh
  draws do not share that. **Decided (JS, 2026-12-03): report instead the certified
  level P(W > r̂(x*)) (below)**, which held at or above the observed rate in
  every bin on every instance, but is loose at FO-CP's decisions (0.05 to 0.53
  against observed 0.00 to 0.02). The fresh-retrain estimate is a diagnostic,
  with one sentence on selection.
- **Remark: the true function.** The guarantee is against the clean-label
  model. Extending it to `h*` requires an assumption on `h*` (for example
  Lipschitz, or linear in the features), which gives a bound `B(x)` on the
  approximation error to add to the margin. Without such an assumption no
  method can bound the error at a point the data do not cover. Section 6
  measures the gap against the ODE directly. **Tested (2026-12-02):** on the
  reactor's ODE arm, FO-CP at plain R plus (i) a bias margin
  `sqrt(max(0, σ̂² − σ²))` from out-of-fold residuals, or (ii) OptiCL's convex
  hull, closes 0.96 → 1.00 / 0.98 against the truth at +1.7 / +1.8 points; but
  the margin costs as much on the net arm (no bias; it measures estimation
  error), and along the radius it is dominated: plain FO-CP reaches 0.9 / 0.95
  against the truth at 4.25 / 4.70%, with the margin at 4.65 / 5.37%.
  **Decided (JS, 2026-12-03): no fix offered; bias stays a limitation, with these
  numbers.**

## 4. Solving the robust counterpart

- **Linear models and last-layer networks.** Mixed-integer second-order cone
  problem; the cone has the dimension of the feature vector or last hidden
  layer. The hidden layers use the standard ReLU embedding.
- **Trees and forests.** `‖s(x)‖` through the leaf binaries; cut
  `δ* = R s(x)/‖s(x)‖`; at most `K` iterations. **[to prove: short]**
- **Cuts from random relabelings carry no guarantee.** A finite sample of the
  label set approximates it from the inside, so stopping does not imply the
  decision satisfies the RC. Only the directed cut does. (One sentence; this
  is where the earlier random-bank cutting planes are placed. See "Why the
  earlier approaches are not the paper's method" in `paper_plan.md`.)
- **FO-CP's separation (added 2026-11-16).** Gradient ascent on `Δy`, with
  the gradient of the retrained prediction by implicit differentiation, run
  from several starts. Each candidate is checked by full retraining before it
  becomes a cut. Each cut is a retrained model, so the loop discretizes the
  uncertainty set (Blankenship and Falk 1976), not Kelley's linearizations.
  Cuts accumulate; the master enforces them at `b − τ` and the separation
  tests against `b` (restriction of the right-hand side, Mitsos 2011), so
  with exact separation it stops after finitely many cuts at a decision
  feasible at `b`; an iteration cap bounds the run. The tree case's bound
  of K iterations does not apply. The random bank comes
  back here only as an ablation: the same master with sampled rather than
  optimized relabelings.
- **Certifying any decision.** One evaluation of `r̂(x)` (Section 3) gives the
  level at which a decision is certified, whichever method produced it.
- **When the RC is infeasible (maximum-radius fallback).** `max t` subject to
  the RC at radius t, by
  bisection over feasibility problems: the decision with the highest
  certified level. If no t of any use is feasible, report abstention.
- Solve times are reported in Section 6, not analysed here.

## 5. Baselines

- **Nominal.**
- **Constant margin.** The natural comparison: same model, a margin that does
  not depend on `x`.
- **Split conformal** (constant width): the constant margin with a rule for
  its size, `m = q`, the quantile of held-out absolute residuals, on a model
  fit to 80% of the rows. As-prescribed comparison only (decided
  2026-11-28): with its level chosen by the oracle it is a constant margin
  on a slightly different model, with a size that varies run to run, so at
  equal feasibility the margin row stands for both (F2: within 0.1 to 0.6
  points of each other).
  One-sided score `ĥ − y` as the default (JS, 2026-11-29): only `ĥ ≥ b`
  binds, and Ovalle et al.'s proof (App. B.2) uses only that side. **Run
  2026-11-29:** at α = 0.1 the one-sided version reaches only 0.76 against the
  clean-label model on WFP and 0.76 against the truth on the reactor's ODE arm
  (two-sided: 0.91, 0.89). Its 1 − α is marginal coverage at a random input,
  and the optimizer selects the input where `ĥ` is most optimistic; the
  two-sided score met the target only by doubling the tail. A point for
  Section 1's motivation: a published guarantee that does not survive
  selection. C-MICL's published two-sided score stays, with the one-sided as
  a variant (both below 0.8).
- **Wrapper** (OptiCL): P bootstrapped models.
- **C-MICL** (Ovalle et al.): their published settings.
- **One model per comparison.** Every baseline embeds the same model as the
  method it is compared with, so a difference in the results is a difference
  in the margin: the RC's model (the lead model, open) for the RC, the
  network trained end to end for FO-CP. C-MICL also gets one row fitted end
  to end as published, so that the baseline is not handicapped.
- **Conservatism parameter.** Each method has one parameter that trades cost for
  safety: the radius `R` (ours), the margin `m`, the wrapper's violation limit
  α, C-MICL's miscoverage α, split conformal's α. Two comparisons, both
  defined here:
  - *As prescribed:* each method at the setting its authors give for a 90%
    target (C-MICL and split conformal α = 0.1; the RC at its scenario
    radius and FO-CP at radius (c) for ε = 0.1). The margin and the wrapper
    have no such setting, which is part of the result; Table 1 shows them at
    the setting the oracle picks, labelled as such.
  - *At equal feasibility:* each method's parameter is varied over its range,
    and cost is compared at the same ground-truth feasibility. This uses the
    oracle and is a comparison device, not a tuning procedure we propose.
    Methods: the RC or FO-CP, the constant margin, the wrapper and C-MICL;
    split conformal is left out (above).

## 6. Computational experiments

Three problems. Each subsection opens with its question.

**Update (2026-12-21, Codex review).** One-step separation moves into the main text as a Results subsection, with the caveat that it changes starts and steps together. Equal feasibility is reported as point estimates (no paired bootstrap), with every method placed by the truth; FO-CP's frontier ends at its 95% prescription (ordered run by run). Details: `paper_plan.md`, "Codex review".

**Update (2026-12-21, JS).** The one-step separation ablation is an appendix (FO-CP with the linearized step alone vs multistart, paired by run, jobs 33348036–33348092), with one sentence in "The price of protecting every decision" and a pointer from Separation: one step holds the target only where the radius has slack (grid, pricing); multistart is what holds it on the reactor and WFP.

**Update (2026-12-09, JS).** R5 dropped; calibrated/certified margins out; a "learned objective" subsection on pricing (robust objective: same true revenue, reported revenue attained in every run, +0.55 points); abstentions count as solved; the 95% table in the appendix.

**Update (2026-12-07).** Every FO-CP decision now runs under one protocol (1 h on 6 cores, 60-s intermediate masters, MIP start, certified fallback); FO-CP at radius (c) meets its 90% target in every setting (0.94 to 1.00 against the truth; WFP 0.94); a 95% target (eps = 0.05) reaches 0.99 to 1.00 (appendix table); a training-set-size subsection (WFP and grid, n halved and doubled) shows the nominal's failure persists at every n and FO-CP's radius needs no retuning. Robust objective (pricing) and R5 (real chemotherapy, no-go) await JS (`paper_plan.md`).

**The story (adopted by JS, 2026-12-03; numbers in `paper_plan.md`, "Finalization").**
Four instances (reactor, WFP, grid, pricing2), CV-chosen networks. (1) FO-CP at its
prescribed radius reaches its target against the truth on every instance, at the
optimizer's decision, with no tuning; C-MICL and split conformal miss on the reactor
and WFP, and the wrapper's level at a fixed a depends on the instance. (2) At equal
feasibility FO-CP is competitive, not the cheapest: the wrapper with an oracle-read a
is cheaper on the reactor and pricing2 at 0.95, and no theory supplies that a. (3) The
price of no tuning is the radius's sup over the domain: small on the reactor and WFP
(0.95 to 0.96 against the truth at 4.2 to 4.8%), large on the grid and
pricing2 (1.00 at 12.3% and 8.9%), where the radius has slack (half of it gives 0.99
and 0.91). Measured (`probe_linearity.py`, 2026-12-16), only the grid is nearly linear;
pricing2 is as nonlinear as the reactor. (4) The certified level is the a posteriori
statement at x*. (5) Limitations: bias, conservatism where the radius has slack (grid, pricing2). Frontiers are shown
as plotted points per method, not single interpolated numbers.
**Written (2026-12-03):** `paper.tex` follows this story; the equal-feasibility
comparison uses only settings that pass the time-limit rule and only plain-R FO-CP rows
(R_gap appears once, as the counterexample). With all runs in (R1–R4), the wrapper
is the cheapest on the reactor and the constant margin on the grid and pricing2, both
with their setting read off the truth; FO-CP is the cheapest on WFP and 0.1 to 1.4 points
behind elsewhere (`paper_plan.md`, "Finalization"). C-MICL's published width net cannot
prescribe on the grid (≤ 0 at calibration points); a standardized-width variant is
reported beside it in both tables, labeled as ours, not in place of it (decided
2026-12-03), and it does not repair the grid either (feasibility below 0.5 at every
level, with its limit-hit solves rerun under the hour, job 31528557). The RC on affine models stays in the
appendix.

**Compute budget (JS, 2026-12-02):** every method gets the same wall-clock
budget per decision, 1 hour (6 cores): the wrapper's single solve, each
single-MIP baseline (margin, conformal, C-MICL), and FO-CP's whole loop
(masters and separation, no round cap). The time-limit rule applies to each
method's final solve. Earlier runs used 300 s per MIP (3,600 s for the
wrapper), 1 thread, and a 20-round FO-CP cap. **FO-CP under the budget
(JS, 2026-12-02):** intermediate masters stop at 60 s, and FO-CP reports the
best decision separation certified at any round, with whether the master's
optimum was proved (`probe_multi.py --budget 3600 --inter-limit 60`, row
`<kind>c`). On the nearly linear grid FO-CP reduces to a certified margin
(identical decisions; on pricing2 certified margins are infeasible); one remark in the paper.
**Appendix kept lean (JS, 2026-12-02):** engineering dead ends (linearized
cuts, in-out stabilization, full masters under the budget) get at most a
sentence.

### 6.0 Semi-synthetic instances first (added 2026-11-16) **[to build]**
DB is happy to start on semi-synthetic data: real covariates, a known truth,
injected noise.
- **SS1, reactor.** As 6.1, plus a second arm whose labels come from a
  realizable truth: a (32, 32) network fitted to noise-free ODE labels.
  With the truth (nearly) inside the model class, bias, which sank the
  network RC against the ODE, is removed, so the label-noise protection is
  tested by itself. Each arm is judged against its own truth.
- **WFP (6.4), regression.** The most reused instance in constraint
  learning; OptiCL generates its palatability from a closed-form function,
  so it has an exact truth. Both methods.
- **Third example (DB, 2026-11-29: chemotherapy or another).**
  **SS2 dropped (JS, 2026-12-01)**: superseded by the grid and pricing below.
  Confirmed 2026-11-30 (JS): **SS2 with networks and FO-CP**,
  behind the go/no-go probe P2-net. It is the one candidate that adds what
  the reactor and WFP lack: five learned constraints at once, per-arm
  binomial noise (heteroscedastic, non-Gaussian), small n (320), a decision
  per cohort. Two truth arms as in SS1: a network per outcome fitted to all
  416 arms (label noise alone) and the protocol's judge ensemble (noise and
  misfit). Fallback if no-go: UCI concrete mix. Design: `paper_plan.md`,
  Chemotherapy, "Third example".
  **P2-net (2026-11-29): GO.** The nominal network decision meets all five
  limits against the truth in 0.77 of runs (0.80 against the clean-label
  model), with violated limits just under their fitted value: the same
  selection effect as on the reactor, now across several constraints.
  FO-CP for five constraints: one set per outcome with the known binomial
  σ, one radius (c) joint over the five (max over outcomes of each draw's
  W), a cut per violated outcome per iteration; an infeasible master means
  the cohort is abstained. Open: how often it abstains at ε = 0.1 (a smoke
  test on one cohort did, as did split conformal below α = 0.5), and
  whether the certified fallback (each prescription's own level) carries
  the example.
- **Grid and pricing (JS, 2026-11-30 evening) [to run]: the
  multi-constraint examples.** Both passed go / no-go (`probe_newinst.py`):
  the nominal meets every learned limit against the truth in 0 of 20 runs,
  and a 2σ margin restores 1.00 at 11% (grid) and 36% (pricing) of the
  objective, so there is room to price. *Grid*: two-period EV / PV dispatch
  on the 33-bus feeder, four learned voltage limits from noisy measurements
  (Gaussian, sd 0.005 pu, n = 300), exact AC power flow as the truth, known
  linear objective (after Panagi et al. 2026). *Pricing*: four products,
  learned demand ≤ capacity per product from Poisson sales (n = 500), MNL
  truth, learned revenue objective, the same for every method (Ferreira et
  al. 2016). Pipeline (`probe_multi.py`): a network per output by MIO
  screen + CV; per redraw, θ₀ polished, the joint radius (c) over the
  outputs (known σ: 0.005 or sqrt(d) per row, counts boxed at 0); FO-CP at
  s ∈ {0.5, 0.75, 1} × R, margins, split conformal and C-MICL per output,
  the wrapper (P = 20 over a, P = 50 at a = 0); 100 redraws; the
  equal-feasibility frontier and the time-limit rule.
  **Grid (2026-12-01):** FO-CP as prescribed (gap-aware radius) 1.00
  joint truth at 6.7%, cheapest at its nominal level, cheapest at 0.95 at
  equal feasibility. **Pricing (with a MIP start in FO-CP's masters,
  2026-12-02):** FO-CP is certified (1.00 truth when converged at R_gap)
  but the dearest method at equal feasibility after C-MICL (0.95: 29.9% vs
  the margin's 19.2%), and its masters rarely solve to optimality: the
  unfavourable case (heteroscedastic counts, curved demand).
  **Pricing redesigned (2026-12-02; 100 redraws 2026-12-03):** 1,000 customers
  per period (noise 8 to 9% of capacity, was 27%) and prices in ±50% of each
  product's optimal price, as history and as the decision box; nothing else
  changes. Nominal 0.02 against the truth. At equal feasibility every method
  but C-MICL costs 3 to 4% (0.9: FO-CP 2.97%, the cheapest; 0.95: the wrapper
  3.36%, margin 3.79%, FO-CP 4.31%). The wrapper at a = 0 reaches 1.00 at
  3.25% (proved optimal 99/100); FO-CP as prescribed 1.00 at 8.9%, about the
  8 to 10% gains in Ferreira et al. and Ito & Fujimaki: the radius (c) is
  conservative on a near-linear instance. **Decided (JS, 2026-12-03):** pricing2
  replaces pricing; the first version is dropped from the paper entirely.
- **SS2, chemotherapy (RC).** Dropped (JS, 2026-12-01). The real arms' covariates and treatments, one
  fixed model per outcome treated as the truth, binomial noise from the
  real arm sizes. Several constraints against a known truth, and the test
  of infeasibility handling.
- Real data (6.3) last. Workload dispatching (48 learned constraints) is
  optional. Classification comes after regression; student enrollment
  (JANOS, OptiCL; a logistic model, so FO-CP's case) is the candidate.
- The objective stays nominal; a robust objective is a deferred variant.

### 6.1 Membrane reactor design (the lead result)
*Does the method deliver the feasibility it targets, and what does it cost?*
**[to run]**
- Reactor of Carrasco and Lima, as set up by Ovalle et al.: one learned
  constraint, ODE oracle, σ = 2. Chosen because the truth is integrated, not
  fitted, so the training noise can be redrawn and every decision judged exactly.
- Models: the network trained end to end, with FO-CP (DB, 2026-11-29); its
  size from the nominal screen and CV, now (32, 32) at α = 1. The RC on
  families affine in their labels (cubic ridge, Ovalle et al.'s trees, the
  frozen network) is no longer the main line; its place is **[open]**.
  (Earlier evidence: the last-layer RC reached 0.42 to 0.52 against the ODE,
  cubic ridge 0.95; `paper_plan.md`, "Results of job 29141177".)
- Design: Ovalle et al.'s 100 cost vectors, with the training noise redrawn for
  each. The radius does not depend on the cost, so one radius serves all 100.
- **Table 1.** Per method at target 0.9: ground-truth feasibility, cost,
  fraction solved, solve time, training rows used, and the mean shortfall of
  the violating runs. Means with standard errors. Feasibility is over solved
  runs, with the fraction solved beside it. The FO-CP (and RC) rows use the
  estimated σ; the known σ = 2 is a second row. **Preliminary (2026-11-30):**
  σ̂ from CV residuals is 7 to 10% high; FO-CP with it reaches 0.98 / 1.00
  against the truth (net / ode arm) at 0.3 / 0.65 points more than with the
  known σ. Number of redraws: 100, raised to 300 for
  the as-prescribed rows if the RC and C-MICL land within 0.05 of each other.
- **Figure 2.** Cost against ground-truth feasibility as each method's
  conservatism parameter varies. The claim is that the RC curve lies below the
  others.

### 6.2 Is the guarantee tight enough to use?
*How conservative is the radius?* **[to run]** The same runs as Section 6.1,
repeated at three radii and three values of ε.
- **Figure 3.** Violation rate against ε for the pointwise, scenario and
  closed-form radii, against the clean-label model and against the ODE.
- Cost of each radius. Expect the closed-form radius to overpay; the scenario
  radius is the recommendation.
- The pointwise radius is the control: it is what a margin sized to protect a
  fixed `x` gives. If it violates more than ε, that is the direct evidence that selection
  by the optimizer matters. If it does not, the scenario radius is
  conservative on this problem and we say so.
- Gap to the truth at the optimum: clean-label model against the ODE at `x*`,
  beside the margin there. This decides whether the bias margin stays a remark.

### 6.3 Chemotherapy regimen design (real data, five learned constraints)
*When several learned constraints bind and σ has to be estimated, how many
cohorts can the method certify a regimen for, and what does it do with the
rest?* **[to run]** The design is in `paper_plan.md`, "Infeasibility on
chemotherapy".
- Go/no-go (P1, ridge, enumerated radius; not a paper result): under the
  binomial σ, 50% of the 96 test cohorts are certified at ε = 0.1 (43% at
  0.05, 61% at 0.2), with the median cohort on the radius, so E2 needs the
  solver-certified radius; under the out-of-fold σ, none.
- Maragno et al.'s gastric cancer case study on the real trial data: 416 arms,
  five toxicity constraints and overall survival as the objective.
- Their evaluation protocol: prescribe for the 96 held-out arms; judge with an
  ensemble fitted on all arms; repeat over subsamples of the training rows.
- Model per outcome fixed before any robust run: a forest where the existing
  selection picked a tree model, ridge where it picked a linear one. The same
  models for every baseline. This is the paper's test of the tree-ensemble
  formulation. That choice used the labels (the existing selection is on R²),
  which departs from step 0 of the recipe; say so.
- **σ per arm**, the binomial `√(p(1−p)/n_arm)` with the weighted norm: the
  sampling error of a trial arm's toxicity rate, which is the label noise the
  theorem is about. The out-of-fold residual sd, which mixes in misfit, is a
  second row.
- **Infeasibility.** The joint radius is taken over the 96 test cohorts'
  treatment slices. Where the RC is infeasible, the certified fallback
  prescribes the decision with the highest certified level. A cohort with no
  useful level is reported as abstention. The random-bank cutting planes'
  rollback is not used: it had no stated level.
- **Table 2.** Every method's prescriptions are put on one scale by their
  certified level `r̂(x)`. Columns:
  - the fraction of cohorts certified at ε ∈ {0.05, 0.1, 0.2} (the main
    measure, which does not depend on the judge);
  - the fraction prescribed at all;
  - toxicity limits met under the judge (the check against misfit, which no
    label-noise margin sees);
  - predicted survival;
  - the worst subsample beside each mean.
- Stated limits: the judge is a fitted model, so this section shows practical
  behaviour and does not test the theorem. Section 6.2 does that.

### 6.4 World Food Programme diet
*Does the reactor result carry over to a larger problem?*
- The most reused case study in constraint learning (OptiCL and at least
  five later papers as regression; C-MICL as classification). Regression,
  with OptiCL App. C.1's closed-form palatability function as the truth
  (constants recovered from the public data or from the authors), noise
  injected at chosen levels. Both methods.
- **Table 3.** Same columns as Table 1. Instance built (truth recovered
  exactly); CV network (10, 5), α = 3; 100 redraws. **Preliminary
  (2026-11-30, after the dead-fit fixes):** FO-CP at radius (c) reaches
  0.99 / 0.96 (clean / truth) at 4.3% (1.00 against the truth at 5.1% with σ
  estimated out of fold). At equal
  feasibility it is the cheapest against the truth, but only by a hair (ties
  the hindsight margin; the wrapper with 50 models reaches 0.89 against the
  truth at 3.0%, and against the clean-label model at 0.95 the wrapper is
  cheaper by 0.05 points); split conformal and C-MICL never reach 0.9 against the
  truth. So the WFP message is the guarantee without tuning, as on the
  reactor once the tuned wrapper is counted.

## 7. Discussion

- When to use which safeguard: the RC when the model is affine in the labels
  and the noise scale can be bounded; conformal methods when it is not.
- Limitations: the guarantee is against the clean-label model; learned
  structure needs honest fitting for the theorem; models not affine in the
  labels (FO-CP runs on them, but with the guarantee only as strong as the
  answer to Section 3's open question).
- Classification (one paragraph): with Bernoulli labels and a linear
  probability model or classification forest, the same counterpart applies and
  the noise is bounded, so `σ = 1/2` is known. Logistic and softmax models are
  not affine in the labels. Left to future work.
- Future work: feature noise, model selection for embedding, recourse.

## Appendix

**As built (2026-12-21, INFORMS OR template):** one printed appendix, A. Proofs. The
e-companion holds EC.1 the affine case on the reactor, EC.2 a 95% target, EC.3 paired
cost differences, EC.4 one-step separation, EC.5 compute. (Updated 2026-12-21 after the Codex review: EC.1 the affine case, EC.2 a 95% target, EC.3 compute; one-step separation is in the main text and the paired table is gone.) The list below is the
original plan.

- A. Proofs. Sub-Gaussian version of the subspace radius.
- B. Formulations per model class.
- C. The bias margin `B(x)` for Lipschitz `h*` (if proved; otherwise omitted).
- D. Experimental detail, and three checks on the reactor, one table each:
  standard against honest fitting for a forest; non-Gaussian noise; ridge as
  the case where the theorem holds with no caveat.
