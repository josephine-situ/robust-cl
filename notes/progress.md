# Progress log: robust constraint learning

These are notes for weekly advisor updates. The `/weekly-update` skill in
`../research-updates` reads everything dated after the last deck. Decks up to
2026-09-08 are in `../research-updates/`.

Keep entries short: what changed, the evidence (a path, commit, or number), and
what's open. For theory worked out in the Claude.ai project, paste a dated summary
here with the statement, its assumptions, and whether it's proven or conjectured.
The standing thesis plan is in `research_plan.md`; log changes to it here.

## 2026-09-23: C-MICL's coverage gap was the width model's training batch

**Finding.** Our C-MICL fell short of Ovalle et al.'s coverage because of how the
width net `u` is trained, not because of the data or `h`'s architecture. sklearn's
default batch is `min(200, n)`; theirs (Keras) is 32. With the default batch, the
fitted width surface has a dip. The MIP walks into it, `u >= 0` clamps the width
to zero, and the tightening disappears. We adopted `batch_size: 32`. We did not
adopt their other two trainer differences: fixed 2000 epochs measured worse
(0.37), and their `/100` input scaling needs their `h` (nothing solvable).

Reactor probe, N=100 cost draws, alpha=0.1, ground-truth feasibility:

| cost draw | before | after | mean u(x*) | optima with u(x*) < 0.1 |
|---|---|---|---|---|
| `scaled` (randomized `balanced`, what we report), job 23497509 | 0.45 | 0.83 | 0.044 → 1.539 | 98% → 0% |
| `paper` (their draw), job 22854117 | 0.53 | 0.81 | | negative cal widths 9/200 → 0/200 |

`nominal` is 0.00 under both.

**Dial cells re-scored** (commit caa7a15). Only the `cmicl` series changed; every
other series came back bit-identical.
- **Reactor** (job 23500609): the tuning curve now climbs to 0.6 at alpha=0.05
  (it was flat at 0.0–0.1), but there is still no `dial*`. ODE feasibility is
  0.2 → 0.3 at the protocol alpha=0.1 and 0.1 → 0.4 at the best-feasibility cell.
  The probe's 0.83 is a rate over random cost directions, while the cell has one
  fixed direction. Batch 32 helps but doesn't rescue C-MICL on this instance.
- **Gastric** (job 23501706): `dial*` stays at alpha=0.6, feasibility
  0.919 → 0.929 (objective 9.781 → 9.776). The wider `u` makes tight alphas solve
  less: alpha=0.4 0.77 → 0.57, and the protocol alpha=0.1 0.081 → 0.056 of contexts.

**Deferred.** The gastric test stage (job 23579054) has finished, but its results
are not pulled or read yet. Leave them out of this week's deck; the focus is the
research plan (2026-09-28).

## 2026-09-28: Thesis plan and Paper A guarantee (Claude.ai project)

### Thesis plan

Full plan in `research_plan.md`. The organizing question: **where should
robustness live in a constraint-learning pipeline?**
- **Learner** (model class, regularization; can't see x): Paper B.
- **Embedding** (margin around the learned constraint; sees x): Paper A.
- **Domain** (trust region; sees x): Paper A or the synthesis chapter.
- **Recourse** changes how much each location needs: Paper C.

Core tension: the learner reduces average error, but the optimizer travels to
where error is largest.

- **Paper A (first):** probability guarantees for embedding robustness. Construct
  P, Z from model error for at least two model classes, give a priori and
  a posteriori bounds, beat Bonferroni across constraints, and compare against
  C-MICL's assumptions.
- **Paper B:** CV error is the wrong selection criterion for an embedded learner.
  Show a low rank correlation between CV and post-embedding performance, propose
  an optimization-aware criterion, and test whether the best model changes under
  robustification. Needs a model × method grid (linear, XGB, NN, stable
  regression × nominal, wrapper, RC, C-MICL). The current code compares methods
  for a fixed model class only.
- **Paper C:** recourse. What is revealed between stages is the model's error
  (e.g., toxicity after cycle 1). Finite adaptability, with LDRs for linear
  learners as the fallback.

Risks: the NN construction for A may not work (decide early whether to scope to
linear + trees); B could be read as a benchmark if the criterion doesn't
materialize.

**Where the existing work sits in the plan.**
- CP, the wrapper, the margin and C-MICL all robustify the *decision*, so they
  are embedding-location methods (Paper A). CP's random bank approximates the
  exact RC from the inside, and Paper A's analysis gives the exact separating cut
  (below).
- `robust_reg` trains a label-robust model and embeds it nominally
  (`src/methods/robust_regression.py`), so it is the learner location (Paper B).
  It was dropped from the dial sweep because its dial is rho.
- The dial-sweep curves (objective × held-out feasibility, reactor and gastric)
  are Paper A's empirical side, for one fixed model class per problem. Nothing
  yet varies the model class, which is Paper B's grid.

**Asks for the advisor.**
- Does the three-location framing and the A → B → C order make sense?
- For Paper A, should the NN construction be in scope, or should it be linear +
  tree ensembles?
- Paper B's grid has a "Robust counterpart" column. Should that be CP (the
  repo's method, an inner approximation of the RC) or the exact RC where one
  exists (the $\ell_2$-ball MISOCP for linear models)?

Next: run the Nominal column of the grid across all four model classes; read
textbook Ch. 15 and Ch. 26.

### Paper A: pointwise violation bound under label noise

Covers points 1–2 of the plan. The per-method table, level-3 set containment and
the caveats section are not yet worked through.

**Setup and assumptions.**
- Observed labels $y = y^* + \varepsilon$, with $\varepsilon_i$ independent,
  zero-mean, $\text{subG}(\sigma^2)$. For heteroscedastic noise, replace
  $\sigma^2\|s\|^2$ with $\sum_i \sigma_i^2 s_i^2$.
- **Target: the clean-label model** $\theta^* = \theta(y^*)$, the same estimator
  refit on noise-free labels, not $h^*$. The bias $h^* - f(\theta^*)$ is
  excluded; only noise propagation $f(\theta^*) - f(\hat\theta)$ is covered.
- So well-specification isn't needed (it would require realizability plus exact
  recovery, which fails for ridge, EN and trees), and the pointwise bound needs
  neither $R_c$ nor a set $\mathcal D$.
- Models: linear/ridge, elastic net (EN), XGBoost (XGB), random forest (RF),
  neural network (NN).

**Result (derived).** If the model is a linear smoother in the labels,
$f(x;\theta(y)) = s(x)^\top y + c(x)$, with $s(x)$ non-random with respect to
$\varepsilon$ (fixed structure, fixed $x$), then
$f(x;\theta^*) = f(x;\hat\theta) - s(x)^\top\varepsilon$. Prop. 15.2(a) gives
$-s^\top\varepsilon \sim \text{subG}(\sigma^2\|s\|^2)$ (independence makes the
MGF factor), and Prop. 15.1 with slack $t(x) = b - f(x;\hat\theta)$ gives

$$P(\text{violation}) \le \exp\!\left(-\frac{t(x)^2}{2\sigma^2\|s(x)\|^2}\right).$$

The affine-map step is ours, not the textbook's.

**Sensitivity vectors** ($\phi(x)$ is the preprocessed input row, $Z$ stacks the
training rows):

| Model | $s(x)$ | Exact when |
|---|---|---|
| OLS/ridge | $Z(Z^\top Z + \lambda I)^{-1}\phi(x)$ | Always |
| EN | Ridge formula on active set $A$ | Active set and signs stable |
| Single tree | $\mathbf 1\{x_i \in \ell(x)\}/n_{\ell(x)}$, so $\|s\|^2 = 1/n_{\ell(x)}$ | Frozen splits |
| RF | Forest weights $\alpha_i(x) = \frac1B\sum_b c_{bi}\mathbf 1\{\cdot\}/N_b(x)$ | Frozen structure + honest |
| XGB | $m_0 + \eta\sum_t r_{t,\ell_t(x)}$ | Frozen splits, `reg_alpha` = 0 |
| NN | Last-layer ridge in penultimate activations $\psi(x)$ | Frozen hidden layers |

- With an intercept, $\|s\|^2 = 1/n + (\phi - \bar\phi)^\top M_c(\phi - \bar\phi)$;
  the terms are orthogonal because $Z_c$'s columns are centered.
- $\|s\| = \|L^\top\phi(x)\|$ with $M = LL^\top$ shrinks the SOC from $n$ to $p$
  dimensions ($p+1$ with an intercept).
- RF: $c_{bi}$ counts draws of row $i$ for tree $b$ (trees weighted evenly, labels
  not). The weights are nonnegative and sum to 1, so $n_\text{eff} = 1/\|s\|^2$
  (Kish). One bootstrapped tree has variance $\sigma^2\sum_i (c_{bi}/N_b)^2$, not
  $\sigma^2/N_b$. With precomputed leaf vectors $v_{b\ell}$,
  $s(x) = \frac1B\sum_{b,\ell} z_{b\ell} v_{b\ell}$ is linear in OptiCL's leaf
  binaries.

**Exact robust counterparts.** For any frozen-structure linear smoother and any
convex compact $\mathcal D$, the RC is $f(x;\hat\theta) + \delta^*(s(x)\,|\,\mathcal D) \le b$
(Ch. 2 support function).
- An $\ell_2$ ball gives $R\|s(x)\|$: a $p$-dimensional SOC for linear models, so
  a MISOCP. In coefficient space it equals a Goldfarb–Iyengar confidence ellipsoid.
- For RF the RC is exact for "same trees, leaves refit," not for retraining, and
  needs an $n$-dimensional cone (no $p$-dimensional reduction).
- **Link to CP:** random draws approximate the RC from the inside. The exact
  separating cut (§11.1) is $\delta^* = R\,s/\|s\|$.

**Where it breaks.**
- **Trees need honesty.** Splits are chosen on the noisy $y$, so
  $E[\alpha^\top\varepsilon \mid \text{structure}] \ne 0$. Conditioning on
  bootstrap counts and feature draws is fine. The fix is honest (sample-split)
  forests (Wager–Athey), at the cost of a larger $\|s\|$.
- **Data-dependent $x^*$.** A union bound over $K$ cells gives
  $\Gamma = \sqrt{2\ln(K/\epsilon)}$.
- Toy (2 trees, 4 training points, 4 cells): $\|s\|^2$ ranges over 3/8–1,
  $P(\text{violation}) \approx 0.006$ in the example cell, and $\Gamma$ is 2.72
  with the union bound against 2.15 pointwise.

**References.** Textbook Def. 15.1 (sub-Gaussian; the printed
$\exp(-s^2\sigma^2/2)$ should read $+$), Prop. 15.1, Prop. 15.2(a), Thm. 15.1
($\hat\theta$ as the nominal value, $\sigma s(x)$ in place of $P^\top x$), Ch. 2,
§11.1. External: Meinshausen (2006) on forest weights, Wager–Athey on honest
forests, Lee et al. (2016) for EN without sample splitting.

**Open.** Should honest fitting be part of Paper A's method, or should
frozen-structure selection bias be stated as a limitation?

## 2026-09-29: Debrief: thesis direction approved
- DB agreed with "where should robustness live in the pipeline" as the thesis direction: theory and modeling first, computational comparisons paused.
- Next steps: finish the embedding-robustness theory (per-method bounds, set containment, caveats).

## 2026-11-14: Paper A re-scoped; computational comparisons resume

Outline: `paper/paper_outline_v2.md`. Tasks, experiments, sequence:
`paper/paper_plan.md`. Nothing run yet.

**Methodology changes.**
- **The method is the exact robust counterpart**, `f + R‖s(x)‖ ≤ b`, solved by a
  second-order cone (linear models) or directed cuts (tree ensembles). Cutting
  planes over the random bank become a baseline: they approximate the RC from
  the inside and carry no guarantee.
- **Bias: add a margin `B(x)`** so the guarantee is against `h*`, under a
  regularity assumption (Lipschitz for honest trees and forests; realizable with
  bounded norm for ridge, via a self-normalized bound). Stated, not yet proved.
- **Classification in scope** for models affine in the labels (honest
  classification forests, linear probability models). Bernoulli labels have
  variance proxy 1/4, so no noise estimate is needed. Logistic and softmax
  models are out.
- **The analytic synthetic instance is dropped.** Validation moves to the
  reactor (ODE oracle, known σ) and WFP (simulator), with semi-synthetic
  chemotherapy for several constraints.
- **Evaluation changes probability space:** rates over training-noise redraws
  (500 per cell), judged against both the clean-label model and `h*`.

**Data against the new plan.**
- Reactor: generator and ODE oracle cover every validation experiment, but the
  current embedded network (10,5,2) does not satisfy A2. Needs honest trees and
  forests and a ridge or last-layer model first.
- WFP: not in the repo. Largest build.
- Chemotherapy: 416 arms, six outcomes; usable for the method comparison as is,
  and for the several-constraints test once a semi-synthetic `h*` is fitted.
  The gastric test stage (job 23579054) is still unread.

**Open (advisor).** Is a Lipschitz constant acceptable for the headline
guarantee? Which A2 model classes for the reactor? Does the existing dial-sweep
comparison go in the paper?

Next: fit the A2 model classes on the reactor and measure their accuracy cost;
build the honest forest, the `rc` method and the noise-redraw harness; run the
theorem-validation experiment.

### Same day, evening: the paper leads with practical results

Outline: `paper/paper_outline_v3.md` (supersedes v2). Plan rewritten in
`paper/paper_plan.md`. Nothing run.

**Methodology changes.**
- **The paper's claim stands alone:** the robust counterpart reaches its target
  ground-truth feasibility without tuning, costs less at matched feasibility
  than a constant margin, the wrapper and C-MICL, and still prescribes with six
  constraints. Each is a hypothesis with a stated failure condition.
- **Chemotherapy stays on the real data**, under Maragno et al.'s protocol
  (96 held-out arms, full-cohort ensemble as judge, subsampled training rows).
  It supports practical claims only; the theorem is tested on the reactor.
- **Honest fitting is a condition of the theorem for trees, not of the
  method.** The reactor uses polynomial ridge, where it is not needed.
- **Theory is one section.** Theorem 1, the radii, several constraints. The
  bias margin becomes a remark; the gap to the truth is measured against the
  ODE. Classification is deferred.
- **Experiments cut from nine to four** (feasibility and cost on the reactor,
  radius tightness, six constraints on chemotherapy, WFP last). The dial sweep and
  the random-bank cutting planes are not in the paper.
- **The simulated radius is the recommended one.**

**Two local checks on the reactor** (one noise draw, nothing saved):
- Polynomial ridge is affine in the labels and fits nearly as well as the
  network: five-fold R² 0.949 at degree 3 and 0.958 at degree 4, against the
  network's 0.958.
- At ε = 0.1 for the cubic, the radius is 1.28σ pointwise, 3.6σ simulated and
  8.4σ from the chi-square bound. The worst-case radius is too conservative to
  lead with.

Next: the `rc` method for ridge, the redraw harness, then the head-to-head.

### Same day, late: the lead model is the network; first go/no-go probe

Outline v3 and `paper/paper_plan.md` revised. Nothing on the paper's design
has finished running.

**Methodology changes.**
- **Lead model on the reactor: Ovalle et al.'s (32, 32) network with the RC on
  its last layer**, not cubic ridge. Cubic ridge on the balanced cost: nominal
  ODE-feasible in 96 of 100 redraws, because the cubic's bias at the optimum
  (about 1.8 flow units) is on the safe side. No failure to fix.
- **Reactor design: Ovalle et al.'s 100 cost vectors, noise redrawn for each.**
  The fixed-cost design is dropped.
- **Every baseline embeds the same model.** C-MICL also gets one row as
  published, so the baseline is not handicapped.
- **Where the network's hidden layers come from is open.** Freezing them on a
  second noise draw meets the theorem but needs data a practitioner lacks. A
  sample split (half the rows each) meets it with one dataset; in a local check
  the last layer reaches R² 0.944 on its half, against 0.958 for the full
  network.
- **Why the earlier methods are out:** random-bank cutting planes carry no
  guarantee and needed the oracle to set rho and tau; the RHS margin and the
  wrapper have no setting tied to a violation level. The margin and the
  wrapper stay as baselines. Table in `paper_plan.md`.

**Data.** The reactor (1,000 designs, σ = 2, ODE judge) is enough for E1. On
Ovalle et al.'s costs, the 2026-09-23 probe already shows nominal at 0.00 and
C-MICL at alpha = 0.1 at 0.81, so the premise likely holds and C-MICL is the
close competitor.

**Running.** Job 29141177 (`mit_preemptable`, 32 tasks): 100 redraws each for
cubic ridge, the frozen network, the standard network and the sample-split
network, at the nominal, pointwise, simulated and closed-form radii, plus a
check of the enumerated radius against the solver for the network.

**Also found.** The gastric test stage (job 23579054) hit its 2-day wall on
2026-09-26; its partial output and checkpoint are on the cluster, unread.

### Same day, night: go/no-go probe results (job 29141177)

Reactor, Ovalle et al.'s 100 cost vectors, noise redrawn per run, ε = 0.1,
σ = 2 known. Feasibility against the clean-label model / the ODE.

| Model | Nominal (ODE) | RC at simulated radius | RC at closed-form radius |
|---|---|---|---|
| Cubic ridge | 0.66 | 1.00 / 0.95 (+4.2% of objective range) | 1.00 / 1.00 (+8.6%) |
| Network, hidden layers frozen | 0.18 | 1.00 / 0.52 | 1.00 / 0.79 |
| Network, sample-split | 0.25 | 1.00 / 0.42 | 1.00 / 0.61 |
| Network, standard fitting | 0.23 | 0.76 / 0.33 | 0.98 / 0.45 |

**Findings.**
- **The method works on cubic ridge**: under Ovalle et al.'s costs its nominal
  decision fails (0.66; the 0.96 earlier was the balanced cost), and the RC
  delivers 0.95 against the ODE with misses of 0.14 flow units on average.
- **On the network it does not, and the cause is bias, not noise.** At the
  nominal optimum the network's clean-label model overstates the ODE in 80 to
  90% of runs (by 1.6 to 2.8 flow units on average); the cubic's error there
  has mean zero. The optimizer selects on the network's misfit, which a
  label-noise margin cannot see. Proposal for DB: cubic ridge leads, and the
  network becomes the example of where the margin is not enough.
- **Standard fitting breaks the guarantee**: 0.76 against the clean-label
  model at a 0.90 target, which supports the honest-fitting condition.
- **No selection effect at ε = 0.1**: the pointwise radius already reaches
  0.90 to 0.92 against the clean-label model. The simulated radius is
  conservative for its own target; on the cubic its extra margin is what
  lifts ODE feasibility from 0.80 to 0.95. Cubic at ε = 0.05 and 0.2 (jobs
  29142767, 29142768) says the same: pointwise 0.95 and 0.77 against the
  clean-label model (targets 0.95, 0.80), simulated 1.00 at every ε and 0.93
  to 0.97 against the ODE. So the simulated radius pays for bias spread on
  this instance, not for selection. Figure 3's framing is open.
- **The enumerated radius understates the certified one** by 0.10 to 0.24σ on
  the network, so E1 needs the solver-certified radius (4 to 19 s per draw).

Detail and the proposal: `paper/paper_plan.md`, "Results of job 29141177".

## 2026-11-14: Paper A literature check narrows the novelty claim

**Finding.** Two of the three things the outline called new are prior work.
- Bands restricted to a region of the covariates, with the critical constant
  simulated by optimizing over that region on each draw, are Liu et al.
  (JCGS 2005) for linear models over a box.
- Validity at the optimizer's chosen point because the bound is simultaneous
  is the projection argument of post-selection inference (Berk et al. 2013)
  and inference on winners (Andrews, Kitagawa and McCloskey 2024).
- The closest single paper is Fiedler, Scherer and Trimpe (AAAI 2021), from
  learning-based robust control, not constraint learning. Their uniform bound
  for kernel ridge has a noise term equal to a radius times our `‖s(x)‖`, but
  it targets the true function, so it needs a function-norm bound. No
  constraint-learning paper has the margin.

**What survives.**
- The clean-label target: no norm bound, and a weaker claim, stated openly.
- The decision set as a mixed-integer region, with each simulated supremum a
  global MIP solved to a bound.
- One form for ridge, last-layer networks and forests.
- The band imposed as a constraint.

The robust constraint-learning papers (Alcántara and Ruiz, Cremer et al.,
Oztekin et al.) do not overlap. Xavier et al. is learning-to-optimize and is
dropped. C-MICL's at-optimum guarantee rests on an assumption its authors say
may fail, as the outline said.

**Evidence.** `paper/paper_a_literature.md`; outline Section 1.2; 28 new
entries in `paper/paper_a.bib`, also in Zotero.

**Read from the full texts since.** Liu et al. (2005) works over a box only,
solves each draw exactly with a finite QP, and handles an estimated σ by
simulating `σ̂/σ` jointly. That last part is a route for T2.

**Open.** Liu (2010) and Hüllen et al. (2020) have no full text.

## 2026-11-14: How the RC paper handles infeasibility on chemotherapy

**Methodology change** (design only; nothing run). Details in `paper/paper_plan.md`,
"Infeasibility on chemotherapy".
- **CP's feasibility rollback is not carried over.** It gave up robustness
  wherever robustness was unaffordable, with no stated level.
- **Its replacement is a certified level for any decision.**
  `r̂(x) = minⱼ (bⱼ − f̂ⱼ(x)) / ‖Σⱼ^½ sⱼ(x)‖` satisfies
  `P(violation and r̂ ≥ r) ≤ P(W > r)` however `x` was chosen (T6, from
  Theorem 1's proof). Where the RC at the target is infeasible, prescribe the
  decision with the largest `r̂` and report its level; otherwise abstain.
- **σ per arm from the binomial sampling error** is the main choice. The RC's
  margin is a confidence band, which shrinks with n; C-MICL's is a prediction
  interval, which does not. So the RC may be far less infeasible than
  C-MICL's 6% prescribed, but only if σ is the label noise and not the
  residual sd.
- **H3 and Table 2 move from "fraction prescribed" to "fraction certified at
  each level, for every method"**, with the judge's verdict beside it. The
  certified level does not depend on the weak chemo judge.

**Next (after the meeting).** Probe P1: ridge on the gastric training arms,
max-t per test cohort, under the binomial σ and the residual sd. It is the
go/no-go for H3 before I6, I7 and I9 are built.

## 2026-11-14: C-MICL's Assumption 4.1 by surrogate family (reactor)

Probe `experiments/probe_cmicl_family_coverage.py`, job 29144969. Ovalle et
al.'s 100 cost vectors, their fixed rf / gbm / 32x32-MLP settings plus a
depth-5 CART, `u` the production width net, alpha = 0.1, noise redrawn 5 times
on the seed-42 designs (rf and gbm have 4: their seed-4 tasks crashed because no
point in the bisection pool was C-MICL-feasible, and the probe does not handle
an empty boundary set). Coverage and feasibility under the ODE.

| Family | Coverage: random / boundary / x* | C-MICL feasible at x* | Nominal feasible | Error h − F: boundary → x* |
|---|---|---|---|---|
| MLP | 0.96 / 0.94 / 0.51 | 0.60 (sd 0.22) | 0.21 | +0.2 → +1.4 |
| Gradient boosting | 0.92 / 0.77 / 0.57 | 0.72 (0.05) | 0.46 | −0.8 → +1.1 |
| Random forest | 0.92 / 0.53 / 0.40 | 0.59 (0.16) | 0.41 | −0.7 → +1.6 |
| CART depth 5 | 0.90 / 0.29 / 0.40 | 0.45 (0.09) | 0.19 | +5.6 → +4.5 |

**Findings.**
- **No family reaches 0.9 on their own costs.** C-MICL is at 0.45 to 0.72.
- **Trees are not uniformly worse.** The single tree is the worst; the
  ensembles are level with the MLP (rf) or better (gbm). Differences between
  rf, gbm and the MLP are within the spread over redraws.
- **The failure is a different mechanism by family.** MLP: the boundary is
  covered (0.94) and selection alone breaks it, with `u` at `x*` about half its
  value at random boundary points (the width-dip mechanism, still present at
  batch 32). Ensembles: the error at random boundary points is pessimistic,
  and at `x*` it turns optimistic, so selection flips its sign. CART: the
  boundary itself is already optimistic, before any selection.
- **The corner mechanism is real, and large for the nominal decision.** The
  nominal tree `x*` is the cheapest point of its cell in every run, and most of
  its optimistic error is position within the cell: 3.9 (gbm), 5.1 (rf), 11.4
  (CART) flow units, against 1.8 to 2.4 from the choice of cell. C-MICL's
  smooth width pulls `x*` off the corner (14 to 16% of its cell is cheaper),
  which cuts that term to 0.8 to 1.0.
- **For Paper A:** the RC's tree margin is constant on a cell and its guarantee
  is against the clean-label tree, so it cannot see the within-cell error.
  Forests and boosting on the reactor are likely to fail the ODE as the network
  did. LinearDT remains untested.
- Marginal coverage with noisy labels is 0.88 in every family, slightly under
  0.90; consistent with `q` biased down by negative-width calibration rows
  (cmicl.py, WIDTH MODEL), not checked.

**Follow-up (same day, local, refits reproduce every run's `q` exactly).**
- **C-MICL's feasible region is tiny**: 0.2% (gbm), 0.3% (rf), 0.4% (CART) and
  2.8% (MLP) of the domain, against 5 to 12% where the nominal `h >= 50`. It
  holds 0 to 2 of the 200 calibration rows for the trees and 12 for the MLP
  (seed 0). So `q` is calibrated almost entirely where no decision can go.
- **The "boundary" reference is weaker than the table suggests.** The
  bisection had only 11 to 16 C-MICL-feasible anchors for the trees (91 for the
  MLP) out of about 4,000 domain points, so its boundary points cluster around
  a few places. The MLP's boundary-to-`x*` drop (0.94 to 0.51) is the
  trustworthy one; the tree rows of that column are rough.
- **Assumption 4.1 cannot be tested in its own probability space here**: of
  1,000 random reference points, 0 to 5 per run are C-MICL-feasible. For the
  MLP (about 25 points pooled) coverage given C-MICL-feasible is 0.86 against
  0.96 given ground-truth feasible: the direction of a violation, too few
  points to call. What the probe does establish is that the guarantee does not
  transfer to the optimizer's `x*` (feasibility 0.45 to 0.72 against 0.90).

**Assumption 4.1 tested directly** (job 29148520, stage `a41`). 300 random
points uniform inside C-MICL's feasible region per run (rejection from the
design box), against 2,000 random domain points. Means over 4 to 5 redraws.

| Family | Truth feasible: random feasible point / `x*` | Coverage given truly feasible: in C-MICL region / anywhere |
|---|---|---|
| MLP | 0.99 / 0.60 | 0.93 / 0.97 |
| Gradient boosting | 0.96 / 0.72 | 0.66 / 0.94 |
| Random forest | 0.93 / 0.59 | 0.49 / 0.93 |
| CART depth 5 | 0.45 / 0.45 | 0.66 / 0.96 |

- **The theorem's conclusion holds at random points for the MLP and the
  ensembles** (0.93 to 0.99), and fails for the single tree (0.45). For those
  three the shortfall at `x*` is the optimizer's selection.
- **Assumption 4.1 fails for every tree family**: coverage among truly feasible
  points is 0.49 to 0.66 inside C-MICL's region against 0.93 to 0.96 overall.
  It nearly holds for the MLP (0.93 against 0.97). The ensembles still meet the
  conclusion because their miscoverage there is on the safe side: the
  assumption is sufficient, not necessary.
- Not used: the infeasible half of the assumption. With coverage defined for
  the true value, covered and C-MICL-feasible imply truly feasible, so that
  half is 0 by construction (0 in every run). Whether their coverage event is
  for the true value or the noisy label decides whether that is a flaw in the
  assumption or in this measurement; check against their App. B first.

## 2026-11-15: First H2 check: the RC against a constant margin on cubic ridge

Job 29223094 (`--stage frontier`, `submit_rc_frontier.sh`). Same 100 redraws as
R1 (Ovalle et al.'s costs, noise redrawn, ε = 0.1, σ = 2), each solved on an RC
radius grid and a constant-margin grid `F ≥ 50 + m`, judged by the ODE. The RC
at its simulated radius reproduces R1 (0.95, +4.24%). Cost is the increase
over nominal as % of the objective range; SE on feasibility ≤ 0.03.

| ODE feasibility | RC (radius, cost) | Constant margin (m, cost) |
|---|---|---|
| ~0.90 | 3σ: 0.92, 3.54% | 1.75: 0.90, 3.41% |
| ~0.95 | simulated 3.71σ: 0.95, 4.24% | 2.5: 0.96, 4.86% |
| 1.00 | 4.5σ: 1.00, 4.96% | 3.5: 1.00, 6.79% |

- **At 0.9 the two frontiers coincide** (within one SE). H2 as stated ("the
  RC is cheapest at matched feasibility") is not supported at the target on
  this model.
- **The RC is cheaper at higher feasibility**: 4.96% against 6.79% to reach
  1.00. Where its margin shape matters is the tail.
- **The margin's m was picked with the ODE; the RC's radius was not.** No rule
  sets m. The natural one, `m = z₀.₉ σ = 2.56`, gives about 0.96 at 4.9%,
  against 0.95 at 4.24% for the simulated radius.
- Why so close: with a uniform design on the box, `‖s(x)‖` varies little
  near the optima, so the cone margin is nearly constant there. A design with
  uneven coverage (or smaller n) is where the shape should pay.

Outputs: `results/paper_a/prelim/frontier_cubic_paper_eps0.1*.{json,csv}`.

### Same day: the frontier on thinner designs (jobs 29224939, 29224940)

Same probe and redraws, two training designs chosen on x alone (Theorem 1
holds): **n = 200** random rows (42 above flow 45), and **thin**: 790 rows,
all with flow ≤ 45 plus 20% of the rest (44 above 45). Full design: 1,000
rows, about 250 above 45. ODE feasibility, cost as % of the objective range.

| Design | Nominal | RC simulated radius (untuned) | RC, cheapest ≥ 0.9 | Margin, cheapest ≥ 0.9 (ODE-tuned) | Margin m = z·σ = 2.56 (untuned) |
|---|---|---|---|---|---|
| full, 1,000 | 0.66 | 0.95, 4.24% | 3σ: 0.92, 3.54% | 1.75: 0.90, 3.41% | about 0.96, 4.9% |
| n = 200 | 0.23 | 0.98, 12.9% | 3σ: 0.94, **11.2%** | 7: 0.93, **14.9%** | about 0.60 |
| thin | 0.65 | 0.95, 7.67% | 3σ: 0.90, **6.08%** | 2.5: 0.90, **5.25%** | about 0.90 |

- **The untuned RC lands at 0.95 to 0.98 in every design.** No constant m
  does: the m that delivers ranges from 1.75 to 7, and the σ-based rule gives
  0.96, 0.60 and 0.90. This is H2's defensible form: the RC adapts its margin
  to the design without the oracle.
- **At matched feasibility the RC is cheaper only at n = 200** (11.2% against
  14.9% at 0.93 to 0.94, and 12.9% at 0.98 against 21.5% for the margin at
  0.97). On the thin design the tuned margin is cheaper (5.25% against 6.08%
  at 0.90; 6.35% at 0.96 against 7.67% at 0.95). On the full design they tie.
  So "cheaper" is design-dependent, and thinning only near the boundary is
  not where it pays.
- **The selection effect appears on both thin designs**: the pointwise radius
  reaches 0.84 (n = 200) and 0.82 (thin) against the clean-label model, below
  the 0.90 target; the simulated radius reaches 1.00. On the full design it
  was 0.90. This gives Figure 3 its argument.
- **Bias dominates at n = 200**: at R = 1.5σ, 0.90 against the clean-label
  model but 0.62 against the ODE, with misses up to 13 flow units.

Outputs: `results/paper_a/prelim/frontier_cubic_{n200,thin0.2}_paper_eps0.1*`.

### Same day: quick C-MICL and split conformal on the same redraws (jobs 29226346-48)

`--stage conformal`. Cubic ridge `h` on a random 80% of the design's rows,
calibrated on the other 20%, score `|y − h|/u`, constraint `h − q·u ≥ 50`.
**C-MICL-poly**: `u` a cubic polynomial on `h`'s absolute in-sample
residuals, used raw with `u ≥ 0` (Ovalle et al.'s semantics, but NOT their
32x32 width network). **Split conformal**: `u = 1`, a constant margin set by
held-out residuals. Cost against the frontier's all-row nominal.

At each method's own protocol setting (ε = α = 0.1, nothing tuned), ODE
feasibility / cost:

| Design | RC, simulated radius | C-MICL-poly, α = 0.1 | Split conformal, α = 0.1 |
|---|---|---|---|
| full, 1,000 | **0.95 / 4.2%** | 0.91 / 6.7% | 0.98 / 7.7% |
| n = 200 | **0.98 / 12.9%** | 0.55 / 7.5% | 0.81 / 11.4% |
| thin | **0.95 / 7.7%** | 0.87 / 8.2% | 0.98 / 9.2% |

- **Only the RC reaches the target in all three designs, and it is the
  cheapest delivering method at its protocol point in each.** Split conformal
  overshoots where data is ample (0.98, paying 1.5 to 3.5 points more) and
  falls short at n = 200 (0.81). C-MICL-poly falls short at n = 200 and thin.
- **Along the whole α grid:** full design, C-MICL-poly reaches 0.90 at 4.1%
  (α = 0.3) and 0.95 at 8.3% (α = 0.05), against the RC's 3.5% (0.92) and 4.2%
  (0.95). At n = 200 it never passes 0.57 at any α, and `u(x*)` falls from 0.92
  to 0.39 as α tightens: the optimizer goes where the width is small, the
  family probe's width-dip mechanism. Thin: it never passes 0.91.
- **Split conformal beats the RC on the thin design at 0.95** (6.75% at
  α = 0.2 against 7.67%), as the ODE-tuned margin did. Elsewhere the RC is
  cheaper at matched feasibility.
- Caveats: polynomial `u`, not their network; C-MICL fits `h` on 80% of the
  rows as published, which costs it most at n = 200 (n_cal = 40, so α = 0.02
  is not certifiable there).

Outputs: `results/paper_a/prelim/conformal_cubic_*`.

## 2026-11-16: Meeting with DB: a non-parametric method joins the RC

**Decisions.**

- Still exploratory: work on the outline and plan, not the draft.
- We went through C-MICL and the old random-bank cutting planes. DB is
  reasonably happy with the robust counterpart, but it is parametric (the
  prediction must be affine in the training labels), so he also wants a
  non-parametric method.
- His proposal (sketch: `c:\Users\jsitu\Downloads\robust-cl-cp.jpeg`): cutting
  planes in which the model is retrained on each relabeling and the worst
  relabeling is found by first-order methods (for example PyTorch). The
  separation is `max_{‖Δy‖≤R} Σₖ wₖ max(ĥₖ(x*; ȳ + Δy) − bₖ, 0)`, a ReLU
  with one weight per constraint so infeasibility can be handled. The master
  adds the model retrained on `ȳ + Δy*` and re-solves.
- Semi-synthetic data first; real data later.

**Methodology.**

- The sketch writes `bₖ − ĥₖ`; it is the violation `ĥₖ − bₖ` (confirmed).
- The uncertainty set is the RC's: `‖Σ^{-1/2}Δy‖ ≤ R`, jointly over all
  outcomes' labels, with Σ the noise covariance (confirmed).
- The RC is the method's closed-form case: for an affine map, one ascent step
  gives the RC's directed cut `R s(x)/‖s(x)‖`. On a network the first step,
  by implicit differentiation, is an RC with the linearized `s(x)`. The
  non-parametric method adds whatever lies beyond that step.
- It runs on a network trained end to end, so it avoids the honest-fitting
  problem that broke the last-layer RC under standard fitting (R3: 0.76
  against the clean-label model, target 0.90).
- Open: the guarantee. An exact one needs the model-free radius
  `σ√χ²(n, 1−ε)` (about 32σ at n = 1,000, against 3.6σ for the RC's
  simulated radius on cubic ridge) and exact separation, which a local search
  does not give. The cheaper radii (linearized subspace, scenario/bootstrap)
  are approximate.
- Consequence for the weights: over that joint set, a weighted hinge sum of 0
  means every constraint holds under every relabeling, whatever the
  weights. So in the separation the weights choose which cut is found, not
  where the loop ends, and they cannot resolve infeasibility. The same
  argument recovers the RC as written: each constraint's worst case uses only
  its own block of Σ. With one model per outcome, one cut per violated
  constraint is deeper than the weighted-sum cut, so FO-CP uses
  per-constraint cuts. Infeasibility is handled by the certified fallback
  (largest feasible R) or by protecting a fraction of the constraints
  (binary per constraint, at least ⌈pK⌉ protected; the guarantee then covers
  the protected set). Penalizing violations in the master was considered
  and dropped: no guarantee, and the weights become another dial.
- The objective stays nominal; a robust objective is a deferred variant.

**Data for the plan.** SS1: the reactor (ODE truth, Ovalle et al.'s 100 cost
vectors, σ = 2), plus a realizable truth (a network fitted to noise-free ODE
labels) to separate label noise from the bias that sank the network RC. SS2:
the 416 real chemotherapy arms' covariates, a fixed fitted model per outcome
as the truth, binomial noise from the real arm sizes. This gives the plan its
first several-constraints experiment with a ground truth. SS1 has everything
built except the new method; SS2 needs a generator.

**Next.** PyTorch training map and separation (not installed yet); F0, the
check that the new method reproduces the RC on cubic ridge; F1, whether the
non-parametric step adds anything over the linearized one. Details:
`paper/paper_plan.md`, "After the meeting with DB (2026-11-16)".

## 2026-11-18: Paper A decisions on the non-parametric method

- **One paper, two methods**: the RC for models affine in their labels, the
  first-order cutting planes (FO-CP) for the rest, with the RC as FO-CP's
  closed-form case.
- **FO-CP's radius is chosen by how it performs on the reactor** (model-free
  ball, linearized subspace or scenario radius; probe F2), not fixed in
  advance.
- **Infeasibility**: binary weights, a protected fraction p of the
  constraints chosen by the master, compared with the certified fallback
  (probe F3 on semi-synthetic chemotherapy).
- **Instances**: new ones come from those widely used in the optimization
  literature (WFP; student enrollment, a logistic model, as FO-CP's case), not
  from new constraints on the reactor.
- The plan's top section is condensed to what is settled, and the 2026-11-14
  run notes are reduced to the results table and the lead-model proposal,
  which is still open.

### Same day: FO-CP uses one uncertainty set per outcome

- Switched from one ellipsoid over all outcomes' labels to one per outcome,
  `‖Σₖₖ^{-1/2}Δyₖ‖ ≤ R`, the form the RC already used. The robust
  constraints are identical (each model sees only its own labels), it is the
  standard RO form (a robust constraint depends only on the set's projection
  onto its own parameters), and the model-free radius is much smaller: on
  chemotherapy (n = 320, K = 5, ε = 0.1) 19.3 per outcome with ε split by a
  union bound, against 40.9 for one joint ellipsoid. Correlation across
  outcomes enters only through the jointly calibrated scenario radius.

### Same day: literature check and plan review; FO-CP's radius is the crux

- **Literature** (`paper/paper_a_literature.md`, new section). Every part of
  FO-CP is prior work: its separation is bilevel label poisoning (Mei and Zhu
  2015 and others), its first step the influence function (Koh and Liang
  2017), its loop a cutting-set method with a local oracle (Mutapcic and Boyd
  2009). The combination (adversarially retrained models as cuts protecting
  a learned constraint) was not found; Kinsey et al. 2022 and Zhang, Amin and
  Perakis 2026 are the closest and must be read in full. Protecting a
  fraction of the constraints is Gorissen et al.'s (2015) "K out of N".
- **Radius.** The RC's simulated radius (3.6σ on cubic ridge) is not the
  radius of a ball that contains the noise (`‖e‖ ≈ 32σ` at n = 1,000); it
  works because an affine model sees noise only through `s(x)ᵀe`. So the RC
  shares FO-CP's constraint form, not its guarantee. FO-CP's only exact
  radius is the model-free ball (about 32σ); new probe F−1 measures its cost
  with existing code before any FO-CP code is written. The scenario
  alternative guarantees violation only for a resampled model (Campi,
  Garatti and Ramponi 2018; about 361 retrained models at ε = 0.1).
- **Training map fixed**: every retraining from one fixed start, lbfgs to a
  gradient tolerance, label standardization constants fixed from `ȳ` (the
  probe standardized each label vector by its own mean and sd, not affine),
  damped Hessian checked against finite differences.
- **Instances.** WFP becomes regression with OptiCL's closed-form truth (the
  most reused instance in constraint learning, six regression papers), the
  second instance for both methods. Semi-synthetic chemotherapy and the
  infeasibility probe move to the RC track (FO-CP needs a differentiable
  training map; those models are forests and ridge).
- In the paper FO-CP is "for any model trained by a differentiable loss",
  not "non-parametric".
- Next: F−1 (cluster, existing code) and P1 (local, still not run).

## 2026-11-19: Probe F-1: the model-free radius is impractical

Job 29561590 (`probe_rc_ridge.py --stage modelfree`). The RC at the
model-free radius σ√χ²(n, 0.9) = 32.5σ (n = 1,000): the label ball that
contains the whole noise vector, valid for any training map, i.e. the new
method's exact radius (a). Same 100 redraws and Ovalle et al.'s cost vectors
as job 29141177, so the rows pair with R1 and R2. Feasibility against the
clean-label model / the ODE; cost as % of the objective range.

| Model | Radius | R (flow) | Clean / ODE | Cost | Margin at x* |
|---|---|---|---|---|---|
| Cubic ridge | simulated 3.7σ | 7.43 | 1.00 / 0.95 | +4.2% | 2.51 |
| Cubic ridge | closed-form 8.4σ | 16.72 | 1.00 / 1.00 | +8.6% | 4.65 |
| Cubic ridge | model-free 32.5σ | 65.05 | infeasible in 100 of 100 | — | — |
| Frozen network | simulated 3.5σ | 7.05 | 1.00 / 0.52 | +2.2% | 1.17 |
| Frozen network | closed-form 5.8σ | 11.52 | 1.00 / 0.79 | +3.3% | 1.91 |
| Frozen network | model-free 32.5σ | 65.05 | 1.00 / 1.00 | +15.7% | 8.45 |

- **Radius (a) is out as a practical radius.** On cubic ridge no decision
  satisfies it in any redraw (solver-certified; the largest affordable radius
  is about 18–23σ by enumeration). On the frozen network it is feasible and
  reaches 1.00 against the ODE, but at 7 times the cost of the simulated
  radius: its 8.45-unit margin swamps the network's bias (mean −1.6), which
  is why it delivers against the ODE.
- So the new method needs a practical radius, option (c), which bounds
  violation only for a resampled model unless a sharper argument is found.
  That definition is the next decision; it gates FO-CP code.

### Same day: FO-CP's radius

- Chosen: a sampled version of the RC's simulated radius. For noise draws e′,
  retrain on `ȳ + e′` and record `W_c = max over the whole domain of
  [ĥ(x; ȳ+e′) − ĥ(x; ȳ)] / ‖s̃(x)‖`, with s̃ the linearized sensitivity; R is
  the (1−ε) order statistic. Computed once before the loop, over a domain
  fixed without the labels (re-sizing R around the iterates would bring the
  selection problem back); gradient ascent then searches the ball of that
  radius at every iteration. For affine models it is exactly Theorem 1's
  simulated radius; for networks the argument is first order.

## 2026-11-19: Probe P1: the RC certifies half the gastric cohorts under the binomial σ

Job 29576766 (`experiments/probe_p1_gastric.py`, 8 `mit_quicktest` tasks).
Ridge (fixed penalty) on the five toxicity percentile labels, fit on the 320
training arms (training R² 0.37–0.48). For each of the 96 test cohorts, the
certified radius r̂ = the largest RC radius at which the cohort still has a
regimen (exact, by Dinkelbach over MISOCPs with the domain constraint and
trust region; 5–6 solves, 10–20 s per cohort). Joint radius over all five
toxicities by enumeration (96 contexts × 282 training regimens, 1,000 draws).
Every cohort is nominally feasible.

| σ | Joint radius, ε = 0.1 | Certified at ε = 0.05 / 0.1 / 0.2 | Median r̂ | Median level |
|---|---|---|---|---|
| Binomial per arm, delta method to the percentile scale (median 0.10–0.26) | 4.29 | 0.43 / 0.50 / 0.61 | 4.31 | 0.09 |
| Out-of-fold residual sd (0.31–0.33) | 4.19 | 0 / 0 / 0 | 2.73 | 1.00 |

- **Under the label noise the theorem is about (binomial σ), half the
  cohorts get a regimen certified at 90%.** H3 stays viable.
- **But the median cohort sits on the radius**: 0.47 / 0.43 / 0.22 are
  certified if the radius is 0.1 / 0.2 / 0.5σ larger, and enumeration
  understated the solver's W by 0.10–0.24σ on the reactor network. E2 needs
  the solver-certified radius before any fraction is quoted.
- **Under the out-of-fold σ nothing is certified** (best level 0.53): the
  residual sd is about the label sd, so σ is mostly ridge's misfit. This is
  the misfit C-MICL's width also absorbs, and why it prescribes for ~6%.
- Data: 416 real arms (320 train, 96 test), five toxicities as percentile
  ranks, arm sizes 11–289. Not yet measured: baselines' certified levels,
  forests in place of ridge.

## 2026-11-19: Probe F0: FO-CP's machinery, and the network's L2 penalty

**Built** `experiments/probe_focp.py`: the training map (I11; L-BFGS-B on the
exact sklearn objective from one fixed θ₀, gradients and Hessian by torch
autograd; torch is now a CPU-only dependency) and the separation (I12;
implicit gradient, monotone projected ascent).

**F0(i) passes.** On cubic ridge and the frozen network the generic implicit
gradient equals `s(x)` to 4e-14, and one ascent step reproduces the RC's
margin `R σ ‖s(x)‖` exactly, with no further step accepted.

**The end-to-end network's training map is not exact.** A ReLU network's
minimizer sits on kinks, so max|grad| stalls near 1e-3 while the loss is
flat to 8 digits: the plan's gradient-tolerance stop is unattainable, and the
map now stops on loss change. With the repo's α = 0.01, retraining on the same
labels moves h(x*) by up to 0.09 flow units, more than one label's effect
(0.005 to 0.05), so F0(ii)'s per-row check against finite differences cannot
be measured. Run instead along whole directions (redraws 0 to 2, R = 3.59σ):

| | α = 0.01 | α = 1 |
|---|---|---|
| drift of the map at x* | up to 0.09 | ≤ 0.002 |
| drop of h(x*) along the implicit gradient at R | 5.5 to 8.2 | 1.4 to 2.3 |
| along random directions | ≤ 1.5 | ≤ 0.08 |
| frozen-network RC margin, same x | 0.84 to 0.92 | 0.95 to 1.38 |
| ODE at the nominal x* (floor 50) | 39.3 to 42.3 | 48.6 to 50.1 |

The implicit gradient is a good ascent direction at both. α = 0.01 (the
synthetic instance's CV pick) makes the end-to-end network so label-sensitive
that FO-CP's margin would be 6 to 9 times the RC's, and its nominal decision
misses the ODE by 8 to 11. At α = 1 both are of the RC's size; there the
gradient overstates small steps (kinks), which a kink-aware sensitivity
would fix. **Open for JS: the network's α.** Three redraws only.

## 2026-11-19: Network α by CV; F0(iii) passes; F1 submitted

- **α = 1 by 5-fold CV** on the dataset's noisy labels (`cv_alpha.json`; CV MSE
  4.37 against σ² = 4; the repo's 0.01 scores 8.97). JS chose CV. The end-to-end
  network for F1 and F2 uses α = 1. R2 to R4's networks used α = 0.01.
- **F0(iii) passes** (`f0_loop_r0.json`): on the frozen network and cubic ridge
  the cutting-plane loop converges to the RC's own solution as τ → 0 (objective
  gap +2.7% / +1.6% at τ = 0.5σ, +0.005% at τ = 0.001σ; 1 to 10 cuts), and each
  loop decision satisfies the RC with slack about τ.
- **F1 submitted**, job 29664832 (redraws 0 to 4). torch is installed (CPU) in
  the cluster's `robcl_env`; jobs that import it need the env's `lib` first on
  `LD_LIBRARY_PATH` (in `submit_f1.sh`).

## 2026-11-19: Probe F1: ascent adds about 20% over the linearized step

Job 29667805; end-to-end network at α = 1, redraws 0 to 4, R = 3.59σ, at the
nominal decision and one robust iterate (`results/paper_a/prelim/f1_r*_a1.json`).
Drop of the prediction, σ units, mean over 10 points:

| linearized step | multistart ascent | random bank (B = 200) | true relabeling | cold restarts (5 seeds, max abs.) |
|---|---|---|---|---|
| 1.03 | 1.25 (median 1.20× linearized) | 0.13 | 0.27 | 0.68 |

- **Go for FO-CP's multistep separation**, though the gain over one step is
  modest (2% to 88%, median 20%).
- **The random bank finds a tenth** of the worst case: the old random-bank
  cutting planes could not have found it.
- **Training randomness is half the label-noise worst case**, and larger than
  the effect of retraining on the clean labels. The guarantee is against the
  fixed-θ₀ map on clean labels; the seed spread must be reported beside it.
- At 1 of 10 points the clean-label retrain lowers the prediction more than the
  worst case in the ball: radius (c)'s question, for F2.
- d_eff ≈ 45 to 57 directions for 90% of the energy, so radius (b) ≈ 8 to 18σ.
- 44 to 117 min per point including the bank and restarts; F2 must time the
  separation alone.

## 2026-11-19: Radius (c) pilot: enumeration understates it, and retraining is chaotic

Jobs 29707708, 29708663, 29709194 (enumeration, 10 redraws × 2 SS1 arms, N = 200)
and 29710101 (local refinement on 5 redraws); `results/paper_a/prelim/radius_*`.

- **R ≈ 3.5 to 5.5σ by enumeration**, but the margin it imposes (R × median
  ‖s(x)‖) is steadier: about 2 flow units, coefficient of variation 0.06 to 0.09.
- **Enumeration misses the maximum.** Local search on the same retrained model
  raises a draw's W by a median 1.0 to 1.6σ (up to 3.6σ); R rises 10 to 17%.
  The ratio peaks where the linearized sensitivity is small.
- **Retraining is chaotic for full-size noise.** A 1e-10 change to the labels
  moves the retrained prediction by up to 0.8 flow units; so does the thread
  count, and another cluster node reproduced W for only 18 of 125 draws. The
  clean-label reference T(y*) is a relabeling of the same size, so fixing θ₀
  does not make it deterministic.
- **Open for JS:** how to define radius (c) and the clean-label reference for a
  network. F2 pilot (job 29709201) is running with the enumerated radii.

## 2026-11-20: F2 pilot: FO-CP reaches the target on both SS1 arms

Job 29709201; 10 cost vectors per arm, end-to-end network at α = 1, radius (c) per
redraw by enumeration, τ = 0.05σ (`results/paper_a/prelim/f2_*_a1.json`).

| arm | feasible vs clean-label model | vs truth | nominal (clean / truth) | cost over nominal |
|---|---|---|---|---|
| (ii) truth = network | 0.90 | 0.90 | 0.30 / 0.30 | +3.5% |
| (i) truth = ODE | 1.00 | 0.90 | 0.30 / 0.20 | +3.5% |

- Multistart separation; every run converged within 20 master solves (mean 4.2
  and 7.4 iterations). The a posteriori attack finds a residual violation at 3 of
  10 decisions, by 0.04 to 0.06σ.
- One-step separation reaches 0.8 to 0.9 at +2.3 to 2.8%, but the attack finds a
  violation at 9 of 10 of its decisions: an ablation, not the method.
- n = 10, so the standard error is about 0.1; the radius is understated by
  enumeration and the clean-label reference is noisy (2026-11-19 entry).

## 2026-11-25: F2 on 100 redraws: FO-CP over-delivers on both SS1 arms

Job 30384811; 100 redraws per SS1 arm (Ovalle et al.'s cost vector k with redraw k),
end-to-end (32, 32) network at α = 1, radius (c) per redraw by enumeration (mean
4.3σ and 4.5σ), τ = 0.05σ. 190 runs reported; 10 rerun in job 30530397 (below).
Details: `paper/paper_plan.md`, "F2 (job 30384811)".

| arm, separation | vs clean-label model | vs truth | nominal (clean / truth) | cost over nominal |
|---|---|---|---|---|
| (ii) truth = network, multistart | 0.98 | 0.98 | 0.47 / 0.37 | +4.4% |
| (i) truth = ODE, multistart | 0.99 | 0.97 | 0.31 / 0.24 | +4.7% |
| (ii), one step | 0.92 | 0.85 | | +3.2% |
| (i), one step | 0.94 | 0.79 | | +3.3% |

- **Above the 0.9 target, not at it.** Radius (c) is a quantile of a supremum
  over the domain, conservative like the RC's simulated radius (also 1.00 against
  the clean-label model in job 29141177), even though enumeration understates it.
- **No bias failure against the ODE** (0.97), unlike the last-layer RC on the
  frozen network (0.52 at +2.2%); cubic-ridge RC: 0.95 at +4.2%. The frozen-network
  comparison will separate the end-to-end fit from FO-CP's larger margin.
- **One-step separation** meets 0.9 against the clean-label model only because the
  radius is conservative: it falls to 0.79 to 0.85 against the truth, and the
  attack finds a violation inside the ball at 87 to 90% of its decisions.
- **The attack does not predict violations**: none of the 62 multistart decisions
  it flags violates the clean-label model, and it cleared the 3 that do.
- **Clean-label reference (open question):** at the final decisions, `T(y*)` and a
  cold-start clean fit differ by a median 0.1σ against 1.1σ of slack, and disagree
  on feasibility in 4 of 190 runs. Here the choice does not move the result.
- 188 of 190 converged within 20 master solves (mean 6); median 22 minutes per run.
- **Reproducibility:** a requeued task refits θ₀ on another node, and the fit
  differs across nodes, so 9 runs mixed two nominal networks (plus task 86, which
  crashed on resume). They are rerun with the fits stored per redraw; including
  them moves no rate by more than 0.01.
- **Next:** baselines on the end-to-end network (margin, wrapper, C-MICL) and the
  frozen-network comparison, on the same redraws and cost vectors.

## 2026-11-27: F2 baselines: FO-CP matches the tuned margin, beats it against the ODE

Jobs 30532214 (baselines, 200 tasks) and 30530397 (the 10 F2 reruns). Data: SS1,
100 redraws per arm, Ovalle et al.'s 100 cost vectors, σ = 2, 1,000 training rows;
every method sees the same noisy labels and cost vector and is judged against the
same clean-label model `T(y*)` and the arm's truth. F2 on all 200 runs moves no
rate by more than 0.01 from the 2026-11-25 entry. Details: `paper/paper_plan.md`,
"F2 baselines".

| method | (ii) truth net: clean / truth / cost | (i) ODE: clean / truth / cost |
|---|---|---|
| FO-CP, multistart (no tuning) | 0.98 / 0.98 / +4.7% | 0.99 / 0.96 / +4.8% |
| margin tuned on the truth to FO-CP's level | 0.98 / +5.0% | 0.96 / +8.1% |
| split conformal, α = 0.1 | 1.00 / 1.00 / +6.3% | 0.99 / 0.89 / +6.6% |
| C-MICL, α = 0.1 (best α no better) | 0.75 / 0.72 / +3.9% | 0.72 / 0.67 / +3.9% |
| wrapper, all 20 bootstrap models | 1.00 / 0.97 / +3.5% | 0.98 / 0.90 / +3.5% |
| frozen network, RC at radius (c) | own 1.00 / 0.75 / +2.3% | own 1.00 / 0.47 / +1.8% |

- **H4 holds so far.** At equal feasibility against the truth, FO-CP costs the
  same as the oracle-tuned margin on arm (ii) and 3.3 points less on the ODE arm.
  Against the clean-label model the tuned margin is 0.4 points cheaper. A margin
  that meets the clean-label model on the ODE arm reaches only 0.76 against the
  ODE: FO-CP's x-dependent margin keeps decisions out of regions where the model
  errs (our reading; untested).
- **C-MICL never reaches 0.9**: lowering α widens q, but the optimizer moves to
  where the width net is small (median u(x*) 1.0 → 0.26).
- **Split conformal** covers a fresh noisy label, so it pays for σ on top of model
  error: conservative for a constraint on the noise-free flow.
- **Frozen network**: the RC holds exactly against its own clean-label model
  (Theorem 1) and FO-CP reproduces it, but its biased clean-label model leaves it
  at 0.47 to 0.75 against the truth.
- **Caveats.** The wrapper with a > 0 hit the 120 s MIP limit in 8 to 70% of runs,
  so those rows are not optima (a = 0 is). FO-CP and the baselines share θ₀ in only
  43 and 60 of 100 redraws (θ₀ had to be refit), so the comparison is across
  redraws, not paired. FO-CP has one point per arm; comparing at exactly 0.9 needs
  it over a radius grid.
- **Next:** wrapper rerun with a longer limit; FO-CP on a radius grid (frontier).

## 2026-11-27: Frozen network at α = 1 does not close the gap to FO-CP

Jobs 30745948 (frozen layers) and 30745955 (`f2_extra`, 200 tasks). The frozen
network's hidden layers are now the end-to-end network's own fit (α = 1) on an
independent noisy draw of each arm's truth, so it differs from FO-CP's model only
in what is refit. Same SS1 redraws, cost vectors and stored θ₀ as the baselines.

| frozen network | radius | truth net arm: own clean / truth | ODE arm: own clean / truth |
|---|---|---|---|
| R2's (α = 0.01, ODE labels) | 3.3σ | 1.00 / 0.75 | 1.00 / 0.47 |
| α = 1, arm-matched | 2.3 to 2.4σ | 1.00 / 0.42 | 1.00 / 0.48 |
| FO-CP, end-to-end (for reference) | 4.3 to 4.5σ | 0.98 / 0.98 | 0.99 / 0.96 |

- Theorem 1 holds exactly (1.00 against its own clean-label model), but the
  smoother features shrink the RC's margin (+0.5% over the frozen nominal) below
  the spread between its clean-label model and the truth (sd 0.45 to 0.70σ).
- So the frozen RC's shortfall is not α or the arm mismatch: the hidden layers
  carry the error of the draw they were fit on, which the last-layer RC never
  protects. FO-CP's end-to-end sensitivity includes the hidden layers, which is
  where its larger margin and its feasibility against the truth come from.
- Implication for the lead-model question: the frozen network is a weak lead for
  the RC. Cubic ridge or trees with honest splits remain the candidates.
- Running: FO-CP at 0.5, 0.75 and 1.0 × radius (c) (jobs 30746028, 30746799), for
  the frontier at 0.9.

## 2026-11-28: F2 frontier: FO-CP is the cheapest at equal feasibility against the truth

Jobs 30746028, 30746799 and 30845778 (one rerun). FO-CP at 0.5, 0.75 and 1.0 times
radius (c), 100 redraws per SS1 arm, on the stored θ₀, so paired run by run with
the baselines. Each method's parameter is read with the oracle and interpolated to
the level. Details: `paper/paper_plan.md`, "F2 frontier".

| cost to reach 0.9 | FO-CP | margin | split conformal | C-MICL |
|---|---|---|---|---|
| truth-net arm, vs truth | **3.6%** | 4.1% | 4.2% | never |
| truth-net arm, vs clean-label model | 2.9% | 2.7% | **2.5%** | never |
| ODE arm, vs truth | **4.2%** | 6.2% | 6.8% | never |
| ODE arm, vs clean-label model | **2.9%** | 3.4% | 4.0% | never |

- **H4 holds against the truth**: FO-CP is cheapest on both arms, by up to 2 points
  on the ODE arm. Against the clean-label model it is within one standard error of
  the cheapest on the truth-net arm.
- **Radius (c) is about 1.5 times too large**: FO-CP hits 0.9 against the
  clean-label model at 0.65 to 0.66 × radius (c) on both arms (about 2.8σ, not
  4.4σ). The same factor on both arms points at the ratio form's supremum over the
  domain: input for the open question on radius (c).
- At smaller radii the clean-label and truth rates part (0.80 against 0.53 to 0.71
  at 0.5×): much of radius (c)'s extra margin absorbs the clean-label model's own
  error.
- 598 of 600 runs converged within 20 master solves; median 8 to 24 minutes per run.

## 2026-11-28: Split conformal only as prescribed

Decision (outline Section 5, plan Decisions): with its level chosen by the oracle,
split conformal is a constant margin on the 80%-row model whose size varies run to
run, so the equal-feasibility comparison shows the constant margin alone (F2: the
two within 0.1 to 0.6 points). Split conformal stays in the as-prescribed table
(α = 0.1), where it is the only constant margin with a rule for its size.

## 2026-11-28: WFP instance built; the RC on Ovalle et al.'s tree families submitted

**WFP (E3, I8).** OptiCL's palatability ground truth is recoverable exactly from
their public 5,000 baskets: h(x) = 1.1931 - 0.002684 D(x), D a weighted distance of
five food-group sums from their ideal amounts, matching every label to the CSV's
rounding (3.2e-6). The form is in their Appendix C.1; the group membership, the oil
constants (27 g, weight 16.6, not the paper's 27.5 / 16) and the normalisation are
not. Data in `data/wfp/` (gitignored with the rest of `data/`; copied to the
cluster), provenance in `data/wfp/SOURCE.md`.
- Data: 25 commodities, 1,000 of the public baskets for training, labels
  h(x) + N(0, 0.05²) redrawn per run, 100 cost vectors (Amman costs times U(0.5, 1.5)
  per commodity; OptiCL's own draws are undocumented), threshold 0.5. These design
  choices are ours and open.
- The true problem is an SOCP; at Amman costs its optimum is 3,260.83.
- **First look: the instance as OptiCL set it up does not isolate label noise.**
  Without their convex-hull trust region the tree surrogates' decisions sit far from
  the data (true palatability about 0.05 where the clean-label model reads 0.53:
  misfit). Within the hull the learned constraint is mostly slack and costs about
  12% over the true optimum. Job 30851111 measures both on 100 redraws per family.

**Trees on the reactor (I6).** Ovalle et al.'s RF, GBM and LinearDT predict linearly
in the labels once their splits are fixed, so the RC applies exactly to each (checked
against the libraries: RF and GBM to 1e-14). Job 30850123: both SS1 arms, standard
and honest splits, the RC on a radius grid, margins, C-MICL with their h, 100 redraws.

## 2026-11-28: Tree hyperparameters by CV, not Ovalle et al.'s fixed settings

Decision (plan Decisions, outline recipe step 0): every model's hyperparameters are
chosen as a practitioner would, by 5-fold CV (argmin of the CV MSE) on one pilot
noise draw outside the redraws, then held fixed across the 100 redraws. That is how
the network's α = 1 was chosen; the tree families now follow it. We don't need to
match Ovalle et al. closely (they didn't match OptiCL either); their settings (15
trees, depth 5) stay as an "as published" row.

- Why: at their settings the trees misfit the reactor badly. On some redraws the
  nominal decision reads 50 on the clean-label model and 15 to 24 against the ODE,
  and the RC can't fix misfit. A small-grid smoke test gave CV MSE 7.5 (LinearDT)
  to 21 (RF) against σ² = 4, so misfit dominates there.
- Grids (`CV_GRID` in `probe_rc_trees.py`): RF 10–50 trees, depth 3–8, min leaf
  1 or 5, max features 0.6 or 1; GBM 25–200 trees, learning rate 0.05–0.2, depth
  2–5; LinearDT depth 1–6, min leaf 2–10%. The grids stop at an embeddable size; a
  choice on a grid edge is flagged. The CV scores the whole pipeline, including the
  honest variant's half-sample leaf refit.
- Jobs: reactor CV 30864643 (12 family × variant × arm), reactor runs 30865032
  (100 redraws each, after the CV), WFP CV 30864644, WFP runs 30865033.
- First CV read: nothing fits the reactor to the noise (σ² = 4): RF 15–21 at the
  grid edge (50 trees, depth 8; underfits even there), GBM 7.7–8.3 (200 trees,
  depth 3; 1-SE at 100), LinearDT 7.1–8.1 (depth 3). WFP (σ² = 0.0025): RF 0.013,
  LinearDT 0.0095. Misfit stays in the trees' results; RF is reported as capped.
- Open for DB: a practitioner CVs on the same labels they fit. The pilot draw keeps
  the hyperparameters independent of each redraw's noise, as Theorem 1 needs;
  whether the guarantee should cover selection on the same labels is open.

## 2026-11-28: Hyperparameter ranges with an MIO screen; network architecture too

Revision of the entry above, at DB-meeting eve. The CV now has two steps, for the
trees and for the network's architecture (until now fixed at (32, 32)):

- Ranges cover what the two reference papers used. Ovalle et al.: one point per
  family (15 trees, depth 5; LinearDT depth 5; (32, 32) on the reactor, 3 × 64 on
  WFP). Maragno et al. (OptiCL grids; their WFP and gastric runs): RF 10–25 trees
  depth 2–4, GBM 20 trees lr 0.01–0.2 depth 2–5 and 250–500 trees depth 5–8, CART
  depth 3–10, MLP (5,) to (100,), (10, 5), (20, 5). Our grids: RF 10–100 trees ×
  depth 2–8, GBM 15–500 × 2–8, LinearDT depth 1–8, networks (5,) to 3 × 64.
- MIO screen: a size enters the CV only if the method's MIO solves to optimality
  within 60 s on each of 5 cost vectors (trees: nominal and RC; network: nominal
  and FO-CP's master with 5 copies). Then 5-fold CV, argmin, among the admissible.
- First evidence: on the reactor, the network fits to the noise (CV MSE 4.37 at
  (32, 32), α = 1, against σ² = 4); the first-round trees did not (LinearDT 7.1–8.1,
  GBM 7.7–8.3, RF 15–21 at its cap). On WFP, LinearDT with 2% leaves at depth ≥ 6
  has near-singular leaf regressions (CV MSE up to 1e6) and CV rejects it.
- Fixed on the way: `MLPModel.cold_fit` used the default architecture whatever the
  model's (harmless so far: everything was (32, 32)); the LinearDT map check is now
  relative to sd(y) and requires our least squares to be no worse than linear-tree's.
- Jobs: reactor trees screen 30867268, CV 30867269, runs 30867270; WFP trees screen
  30867289, CV 30867290; network screen and CV: reactor 30867291, 30867292; WFP
  30867293, 30867294. If the network CV moves off (32, 32), F2 and the WFP FO-CP
  (job 30855040, at (32, 32)) need a rerun on the chosen architecture.
- Resubmitted (2026-11-28): the first screen counted a proof of infeasibility
  (Gurobi status 3, RF depth 2 × 100 trees at R = 3.5σ, 1.3 s) as a failure. Fixed
  (a completed solve is an optimum or an infeasibility proof). New jobs: reactor
  trees screen 30867604, CV 30867605, runs 30867606; WFP trees screen 30867607, CV
  30867608; networks reactor 30867609/30867611, WFP 30867613/30867614. Outputs of
  the cancelled round are in `results/paper_a/prelim/superseded_screen1/`. Already
  visible there: GBM at Ovalle et al.'s own size (15 trees, depth 5) misses the 60 s
  screen on the reactor's RC.
- Screen on the NOMINAL problem only (2026-11-28, after review). Screening on the
  robust solve would pick models by how fast our method solves them, and different
  methods (RC, FO-CP's multi-copy master, C-MICL) would screen to different models,
  breaking "one model per comparison". A practitioner picks a model they can
  optimize over, then a robust method; the methods' solve times are results. The
  nominal solve is far easier (GBM 15 trees × depth 5: 0.1 s nominal on the reactor
  where the RC hit 60 s), so the CV may pick models whose robust solves hit the time
  limit; the runs record it. Jobs (the robust-screen round is cancelled, in
  `superseded_screen2/`): reactor trees screen 30868608, CV 30868610, runs 30868613;
  WFP trees screen 30868615, CV 30868617; networks reactor 30868619/30868622, WFP
  30868623/30868625.

## 2026-11-28: Tree surrogates at Ovalle et al.'s settings: the error is bias, not label noise

**Superseded (same night): these runs had an embedding bug** (next-but-one entry,
"Tree embedding misrouted"). The numbers below are kept for the record; reruns are
30887155/57 (reactor) and 30887160/63 (WFP LinearDT).

Reactor SS1 (σ = 2, their 100 costs, 100 redraws) and WFP (σ = 0.05, T = 0.5, 100
redraws), RF, GBM and LinearDT at Ovalle et al.'s settings (15 trees, depth 5),
standard and honest splits. Feasibility is judged two ways: against the clean-label
model (same splits, leaves fitted on the noise-free labels: what the RC protects)
and against the truth (ODE, or WFP's true palatability).

- **Against the clean-label model, protection is cheap.** The RC or the constant
  margin reaches 0.9 at 2.5 to 5.7% of the objective range on the reactor and 0.1
  to 1.5% of the nominal objective on WFP. RC and margin cost about the same; the
  RC is cheaper on LinearDT (honest, reactor: 3.1 to 3.6% against 11.7 to 14.4%).
- **Against the truth, nothing reaches 0.9.** No method, setting or family gets
  there: reactor truth feasibility stays at 0.4 to 0.6 for RF and GBM and 0.15 to
  0.25 for LinearDT (RC up to 1.5 R); WFP at 0.03 to 0.13. Only a very large
  margin moves it (reactor margin 6 to 10: 0.5 to 0.8, at 13 to 31%). C-MICL does
  not reach 0.9 either (0.33 to 0.71). The trees' error at these settings is model
  bias, which no label-noise protection covers. On WFP the nominal diet costs 7 to
  8.5% less than the true optimum (the cost is linear and known, not embedded):
  minimizing cost pushes the solver into leaves where the tree overstates
  palatability, so its solutions are almost all outside the true feasible set
  (truth feasibility 0.03 to 0.08) and on its cheap side.
- **The RC falls short of 0.9 even against the clean-label model for RF and GBM**
  (reactor at R: 0.73 to 0.80, honest RF 0.80), while LinearDT (32 leaves) gets
  0.88 standard and reaches 0.9 honest. Hypothesis to check: the simulated radius
  takes the maximum over the cells a domain sample hits, and an ensemble has
  combinatorially many cells, so the optimizer can land in a cell the
  radius never saw. Honest splits do not fix it, which points away from split
  selection.
- Why it matters for the paper: with a misspecified surrogate, label-noise
  protection buys feasibility against the clean-label model only. The trees are
  the example where the bias term dominates; the (32, 32) network, which fits to the
  noise level, is the example where label noise is the error (F2).

Jobs: reactor 30850123 + 30852641 (25 tasks resubmitted), WFP 30855045.
Summaries by `experiments/summarize_trees.py [--wfp]`.

## 2026-11-28: Hyperparameters chosen by the nominal MIO screen and CV

Pilot draw k = 9999, 5-fold CV, ranges covering Ovalle et al. and Maragno et al.;
a size enters the CV if the nominal MIO solves within 60 s on 5 costs.

- **Screen.** Reactor: RF passes every size up to 100 trees × depth 8 (42 s); GBM
  is capped by depth (500 trees at depth 2 to 3, 250 at 4, 100 at 5 to 6, 50 at 8);
  LinearDT and every network pass. WFP: GBM passes except 500 × depth 8, RF caps
  at 50 × depth 8, and the (64, 64, 64) network fails (time limit at the second
  cost).
- **Networks.** Reactor: (32, 32) at α = 1 stays the choice (CV MSE 4.39 against
  σ² = 4; (64, 64) 4.40, (20, 5) 4.41), so **F2 stands**. WFP: (10, 5) at α = 3
  (MSE 0.00351 against σ² = 0.0025; (32, 32) 0.00365, just outside one SE). The WFP
  FO-CP is rerunning on (10, 5) (job 30882504); the (32, 32) run (30855040) finishes
  as a comparison.
- **Trees, reactor** (CV MSE against σ² = 4): LinearDT depth 3 to 4 with 2% leaves,
  6.3 to 8.1; GBM 500 trees × depth 3, learning rate 0.05 to 0.1, 7.7 to 8.0; RF
  15 to 21. **WFP** (σ² = 0.0025): GBM 500 × depth 2 to 3, rate 0.2, 0.006 to
  0.007; LinearDT 0.010 to 0.011; RF 0.013 to 0.015. No tree family fits the
  reactor to the noise level; on WFP the network fits best, then GBM.
- **Grid ends.** RF's tree count stopped at 100, short of Maragno et al.'s 250 to
  500, and the reactor CV chose that corner. Extended to 500 (commit d4db510); the
  RF screen and CV were rerun (reactor 30882785/86, WFP 30882788/89; cancelled
  outputs in `superseded_rfgrid/`). The choice did not move: 100 trees × depth 8
  on the reactor, 50 × 8 on WFP (same MSE). More trees are inadmissible at depth 6
  to 8 (250 trees miss the 60 s screen) and do not help at depth ≤ 5; the binding
  end is now depth 8, the top of Maragno et al.'s range. GBM's choice of 500 trees and WFP's
  rate of 0.2 sit at the ends of the declared ranges, which are Maragno et al.'s
  largest.
- Fixed on the way: the LinearDT map check required our SSE to be no worse than
  linear-tree's to 1e-9; pinv on ill-conditioned leaves gives about 1e-7, and 8
  run tasks failed on it. Now 1e-6; resubmitted (30882217).

Jobs: screens and CVs 30868608/10, 30868615/17, 30868619/22, 30868623/25. Runs on
the CV settings: reactor 30868613 + 30882217 (+ RF 30882787), WFP 30882218 (+ RF
30882790).

## 2026-11-28: Tree embedding misrouted the reactor's solutions (fixed, rerunning)

Checking why the RC on RF and GBM fell short of 0.9 against the clean-label model
found an embedding bug, not a radius problem.

- **What.** The MIP's leaf for a solution x differed from the leaf sklearn routes
  x to. sklearn casts x to float32; the reactor's trees split on raw inputs
  (450-1500 K, pressures to 1350), where float32's spacing (~6e-5) exceeds the
  shared split band (`SPLIT_EPS` = 1e-5, sized for scaled features). The MIP put
  x at threshold + 1e-5, which rounds back onto the threshold and goes left.
  Second, the band is meant in scaled units: the reactor master works in u in
  [-1, 1], and Gurobi's tolerance on u is up to 5e-4 in x. LinearDT's left
  edge had no margin at all.
- **How much.** At Ovalle et al.'s settings, 40 to 60% of RF and GBM solutions
  (nominal, RC, margin alike) failed their own constraint once routed by
  sklearn, by up to 5 units of product; LinearDT 3 to 18% of nominals (reactor)
  and 22/200 (WFP). WFP's RF and GBM were unaffected (small-valued features).
  Nearly every RC solution infeasible against the clean-label model was one of
  these; in the traced cases the noise term was well inside the radius. So the
  earlier "RC short of 0.9 on RF/GBM" and every reactor tree number are void.
- **Fix** (commit 2cb7488, `probe_rc_trees.py` only; `src/models/embed.py`
  untouched): split edges at least one float32 step past the threshold, and a
  band of `SPLIT_EPS` times the feature's half-span. Re-solving 16 redraws ×
  (nominal, RC) × 4 variants: 0/128 below the constraint under sklearn routing
  (`experiments/verify_tree_routing.py`); LinearDT exact.
- **Not affected:** the networks (F2, WFP FO-CP), the screens' and CVs'
  choices (CV does not solve the MIP; screen times move by tolerance-level
  band changes only).
- **Reruns:** reactor trees at Ovalle et al.'s settings 30887155 and at the CV
  settings 30887157; WFP LinearDT 30887160 (Ovalle) and 30887163 (CV). Old
  outputs in `results/paper_a/prelim/superseded_f32/` on the cluster.
- **The radius was never the problem.** On the rerun redraws, RC at the theory
  radius (g = 1) is feasible against the clean-label model in every run, for
  every family and split variant (1.00; 42 to 100 runs each, 0 self-violations).
  The simulated radius over-covers a single solution, as a sup over cells should.
  Against the truth it stays at 0.22 to 0.6 (RF, GBM 0.4 to 0.6; LinearDT 0.22 to
  0.35): at Ovalle et al.'s settings the trees' error is bias. (The planned
  cell-coverage diagnostic, `experiments/check_tree_radius.py`, is moot.)
- **Second slip, same night.** The cluster pull restored the committed old
  Ovalle-setting outputs; their names `_000` and `_050` coincide with the
  25-redraw chunks, so the rerun resumed them and kept redraws 0-9 and 50-59
  from the buggy code (WFP LinearDT at Ovalle's settings kept all of them).
  Those redraws are dropped and rerun (WFP 30890715; reactor after 30887155
  ends). The CV-setting runs were never committed and are clean.

## 2026-11-28: WFP FO-CP on the CV network: as cheap as a hindsight margin, 30x faster

WFP (σ = 0.05, T = 0.5, Ovalle et al.'s design), 100 redraws; feasibility against
the clean-label network and the true palatability; cost over the run's nominal as %
of the nominal objective. `experiments/summarize_wfp_focp.py`.

| | (10, 5), α = 3 (screen + CV) | (32, 32), α = 3 |
|---|---|---|
| nominal feasible, clean / truth | 0.23 / 0.18 | 0.29 / 0.24 |
| nominal vs true optimum | 1.3% cheaper | 0.9% cheaper |
| FO-CP feasible, clean / truth | 0.99 / 0.95 | 1.00 / 0.96 |
| FO-CP cost | 4.2% | 3.9% |
| FO-CP median time (converged) | 161 s (0.98) | 5,047 s (0.96; 1 of 100 no solution) |
| margin to reach 0.9, clean / truth | 2.3% / 3.9% | 2.7% / 3.4% |
| C-MICL (Ovalle et al.'s), best truth | 0.70, never 0.9 | 0.68, never 0.9 |
| split conformal (α = 0.1), clean / truth | 0.91 / 0.74 at 2.6% | 0.94 / 0.87 at 2.5% |

- **FO-CP delivers the guarantee and more** (0.95 to 0.96 against the truth for a
  0.9 target), at about the cost of the constant margin tuned in hindsight to
  0.9. Unlike the reactor (F2, FO-CP cheapest at equal feasibility against the
  truth), WFP shows no cost advantage: its radius is conservative here. A margin
  needs the oracle to pick its size; FO-CP picks R from the data.
- **The network fits WFP almost to the truth** (nominal 1.3% below the true
  optimum, against 7 to 8.5% for the trees), so on WFP label noise, not bias,
  is the error, as on the reactor network.
- **The CV architecture made FO-CP 30 times faster** (161 s against 5,047 s
  median), at 0.3 points more cost; feasibility unchanged. On (32, 32) four
  redraws stopped at the 20-iteration cap with the master at its time limit
  (one with no solution); on (10, 5) two.
- C-MICL tops out at 0.70 against the truth; the width model's tightening
  saturates as α falls, as on the reactor.
- Fixed on the way: in the (10, 5) run, C-MICL's network was the default
  (32, 32) through an untagged fit file shared with the (32, 32) run; recomputed
  on (10, 5) (job 30887416). The table uses the recomputed rows.

Jobs: (10, 5) 30882504 + 30887416; (32, 32) 30855040 (final, 100 redraws).

## 2026-11-29: DB meeting: focus on networks and FO-CP, three examples

- **Decision (DB):** focus on regression with neural networks and FO-CP. Three
  examples: the reactor, WFP, and a third, chemotherapy or another instance.
  This supersedes the JS decision below (no single lead model, the RC across
  affine families) for the paper's main line. Outline and plan updated.
- **Open:** the RC's place (FO-CP's closed-form case, a supporting section,
  or an appendix); the tree results (supporting evidence or out); the third
  example. Chemotherapy as the third needs a network and FO-CP per outcome,
  and the SS2 generator (I14).
- **Raised, no direction from DB:** over-coverage against the clean-label
  model, and how to count runs at the time limit. Not raised: CV on a pilot
  draw. All three stay open; our call unless DB objects.
- **What carries over:** the network results on both instances (reactor
  FO-CP 0.96 vs the ODE at 4.8%; WFP 0.95 at 4.2%) and the open items that
  concern FO-CP: radius over-coverage (1.5×), separation run time, the wrapper
  sweep and the WFP wrapper, one-sided conformal, σ from CV residuals.

## 2026-11-29: Third example proposed; plan for FO-CP speed-ups and wrapper reruns

- **Third example (proposed, JS to confirm): SS2, semi-synthetic
  chemotherapy, with networks and FO-CP.** It adds what the reactor and WFP
  lack: five learned constraints at once, per-arm binomial noise
  (heteroscedastic, non-Gaussian) at the real arm sizes, n = 320, a decision
  per cohort. Design mirrors SS1: a run is one (redraw, cohort) pair; two
  truth arms, a network per outcome fitted to all 416 arms (label noise
  alone) and the protocol's judge ensemble (noise and misfit); labels drawn
  on the raw rate scale, limits at the 60th percentile of training rates
  (Maragno et al.'s 0.6 rank). Gate P2-net: no-go if the nominal network
  decision already meets all five constraints in ≥ 85% of runs, or fewer than
  half the cohorts are nominally feasible. Fallback: UCI concrete mix (one
  constraint, Gaussian noise). Concrete alone would add a third
  single-constraint Gaussian instance; workload dispatching and oil-well data
  are not public.
- **Where FO-CP's time goes (profiled, laptop, one thread, reactor (32, 32)).**
  One ascent step is mostly the Hessian: 2.2 to 2.6 s warm (5 to 9 s cold or
  with multi-threaded BLAS), against 0.95 s for the mixed derivative, 0.5 s
  for the eigendecomposition and 0.3 s per retrain. A matrix-free gradient
  (Lanczos for the damping's λ_min, then CG) is no faster (8.5 + 1.9 s;
  condition number 27,000), and four torch threads (1.2 s) are ruled out by
  the node slowdowns seen on 2026-11-19.
- **Speed-ups so far.** Starts in parallel, one process each at one thread
  (S1): bit-identical to the serial code locally and on a cluster node, 6
  starts × 3 steps 120 s → 24 s (5.0×, job 30996996). The mixed derivative
  in closed form (S2): gradient equal to 4·10⁻¹⁶, a warm step 3.6 → 3.1 s;
  default after the paired F2 rerun left the rates unchanged (entry above). Gauss-Newton
  directions or early-stopped separation only if the loop stays above
  5 minutes. Run times to be reported as wall time with cores used, CPU time
  beside.
- **Wrapper reruns.** Reactor (W1): the a > 0 sweep on the stored bootstrap
  fits at a 3,600 s limit, logging every incumbent so the rate under any
  shorter limit (Q5) can be read off one run; pilot of 10 redraws per arm
  first. WFP (W2, new): P = 20 networks of the CV architecture on bootstrap
  half samples, a ∈ {0, …, 0.5} covering OptiCL's own WFP sweep.
- Plan: `paper_plan.md` ("Third example", "Speed-ups", "Wrapper reruns",
  I15 to I19, Sequence revised for the network focus).

## 2026-12-21: One-step ablation in the paper, with paired intervals

**What.** The one-step separation ablation (entry 2026-12-16, below) is now Appendix
"One-step separation" (Table 7), with one sentence in "The price of protecting every
decision" and a pointer from "Separation" (JS chose the placement). The 500 runs
were analyzed on the cluster but never pulled; they are pulled now (jobs
33348036–33348092). The grid and pricing files only gained the `_one` rows and loop.
`paper_results.py` reads them as method `focp_one` and writes `tables/onestep.tex` and
`numbers.json["onestep"]`. Every other table, figure and number is unchanged.

**Paired by run** (multistart minus one step, mean over runs where both prescribe, 95%
interval from 2,000 resamples of runs):

| setting | truth, multistart / one step | difference | cost saved by one step |
|---|---|---|---|
| reactor, ODE | 0.98 / 0.80 | +0.18 [+0.11, +0.26] | +1.4 [+1.2, +1.6] |
| reactor, net | 0.98 / 0.89 | +0.09 [+0.04, +0.15] | +1.4 [+1.2, +1.7] |
| WFP | 0.94 / 0.89 | +0.05 [+0.01, +0.10] | +1.2 [+0.9, +1.6] |
| grid | 1.00 / 1.00 | 0 | +3.4 [+2.9, +3.8] |
| pricing | 1.00 / 0.98 | +0.02 [+0.00, +0.05] | +4.5 [+4.2, +4.9] |

- The feasibility loss is real on all three settings where the radius is tight. The
  interval excludes zero even on WFP.
- The paper's cost saved is a **mean**; the 2026-12-16 entry quoted medians (1.2, 1.0,
  0.6, 2.6, 4.1).
- **Correction:** at half radius (c), multistart FO-CP's ODE arm is 0.56 against the
  truth, not 0.53 (`numbers.json`, protocol rows; network arm 0.69).
- Time is the paper's median loop time (the compute table's measure). On it WFP is
  80 s / 27 s, where the 2026-12-16 entry gave 72 / 7; the table is the reference.
  The other settings agree.

**Also on 2026-12-21.** Every table and number regenerates byte-identical from the
committed runs. The paper is now in the INFORMS OR template with a 200-word abstract,
proofs as the only printed appendix and the rest in the e-companion: about 27 pages
excluding references, within OR's 30 (`paper_plan.md`, "Format for Operations Research"). The review checklist for JS was rebuilt (Claude
artifact "Paper A: things to check").

**Literature, second check (2026-12-21).** Two papers JS added change how the paper
positions itself, not what it claims. Selected-risk calibration (Thind et al., arXiv
Nov 2026) proves that conformal coverage at random inputs does not bound the violation
rate at the optimizer's decision, which is our motivating claim, and certifies a
margin over a distribution of objectives by checking returned decisions against a
noise-free simulator. Under label noise those checks would be noisy, so it is not a
baseline; it is the remedy for our approximation-error limitation where a simulator
exists. The extended validity domain (Zhu and Burer, IJOC 2026) restricts where the
optimizer goes, carries no probability, and was not run. A wider search found no paper
with our combination. It did find the nearest theory for radius (c) on networks
(Kuzborskij and Abbasi-Yadkori, JMLR 2026: a finite-sample bound at a stationary point
of a regularized network fit, with width the network analogue of ‖s(x)‖, pointwise and
around the mean fit), which is a possible route to a network guarantee. C-MICL is now
NeurIPS 2025, with the same assumption and reactor setup. All cited, with no new
baseline (`paper_plan.md`; evidence in `paper_a_literature.md`, "Second check").

**Codex review applied (2026-12-21).** Codex reviewed the paper (`paper/paper_a_review.md`);
the changes are to inference and wording, with no new runs. Methodology: the
equal-feasibility comparison is now descriptive. Its paired bootstrap is dropped
because a resample counted only where both curves reached the level (as few as 78% of
resamples), so the intervals conditioned on an outcome. The comparison places every
method with the truth, FO-CP included. FO-CP's 95% prescription (radius (c) at
eps = 0.05) is 1.03 to 1.10 times radius (c) in every run, so it ends FO-CP's frontier;
the diet problem at 0.95 gains an FO-CP point (4.4% against the margin's 4.3%). No
other number changes. The one-step ablation is now a main-text subsection, noting that
it changes starts and steps together, so it cannot separate them. Open: whether a
stronger search finds violations at the final decisions, which the final-protocol runs
never checked (the earlier F2 attack on the reactor found only gaps of order tau and no
clean-label violations); proposed as the next experiment (`paper_plan.md`, "Codex review").

## 2026-12-16 (later): Only the grid is nearly linear; pricing is as nonlinear as the reactor

**Why.** "Curved" (reactor, WFP) and "near-linear" (grid, pricing) had been read off
outcomes, never measured. `experiments/probe_linearity.py` measures it on each
setting's stored θ₀ and radius (c), 10 redraws, no refit (job 33353809; the network
arm rerun as 33355152 after a hung node). Per constraint output:

- **plane R²:** held-out R² of an affine fit of h(x; θ₀) over the decision-domain sample;
- **label linearity:** at 8 points near the nominal boundary, the first-order worst
  relabeling on the ellipsoid, retrained at 0.1, 0.25, 0.5 and 1 × R; corr(actual
  change, linear prediction) over the sample at R; curvature = (move/linear at R) /
  (move/linear at R/2);
- **sensitivity spread:** p95/p5 of ‖σ s(x)‖ over the sample.

| setting | plane R² | corr at R | move / linear at R | curvature | spread p95/p5 |
|---|---|---|---|---|---|
| reactor, ODE | 0.80 | 0.80 | 0.57 | 1.02 | 2.7 |
| reactor, net | 0.82 | 0.80 | 0.64 | 1.05 | 2.6 |
| WFP | 0.95 | 0.54 | 0.95 | 1.04 | 14.1 |
| grid (4 outputs) | 0.997–1.000 | 0.87–0.99 | 0.75–0.99 | 0.97–1.00 | 1.9–2.1 |
| pricing (4 outputs) | 0.89–0.91 | 0.69–0.75 | 0.49–0.63 | 0.99–1.04 | 4.6–5.9 |

- **Only the grid is nearly linear**, in the decision and in the labels, with uniform
  sensitivity. That is why certified constant margins match FO-CP there (2026-12-03).
- **Pricing is not.** Its plane fit and label linearity sit with the reactor, and its
  sensitivity varies twice as much. Its one-step result comes from radius slack (entry
  below), so "near-linear" is retired as a label for pricing.
- Along the first-order worst relabeling, no setting curves (curvature ≈ 1). Retraining
  moves 0.5–0.95 of the linear prediction at every scale: the damped implicit gradient
  overstates the move. The settings differ in how well the linear prediction tracks the
  change across decisions, not along one direction.

## 2026-12-16 (later): One-step separation is enough where the radius has slack, not where it is tight

**Design.** FO-CP with one-step separation is compared with multistart ascent (the
method). One-step means the linearized step from zero with backtracking, and no warm or
random starts. Both run under the paper's one protocol, at radius (c) for ε = 0.1, on
the same redraws, stored fits and radius. The multistart side is the committed protocol
rows. Jobs 33348036, 33348037, 33348088, 33348090, 33348092; commit 88b14a4. The new
files and rows carry `_one`.

**Results** (all 500 runs, paired on the cluster; multistart abstains once on pricing,
so its rates there are out of 99). Feasibility vs truth is multistart / one step. Cost saved is the median paired
difference, in the paper's cost units. Times are the median loop times.

| setting | vs truth | vs clean | cost saved | time (s) |
|---|---|---|---|---|
| reactor, ODE | 0.98 / 0.80 | 0.99 / 0.97 | 1.2 | 191 / 14 |
| reactor, net | 0.98 / 0.89 | 0.98 / 0.95 | 1.0 | 165 / 12 |
| WFP | 0.94 / 0.89 | 0.99 / 0.96 | 0.6 | 72 / 7 |
| grid | 1.00 / 1.00 | 1.00 / 1.00 | 2.6 | 130 / 33 |
| pricing | 1.00 / 0.98 | 1.00 / 0.99 | 4.1 | 607 / 140 |

- **Reactor and WFP:** one step misses the 90% target against the truth on the ODE
  arm (0.80), and falls to 0.89 on the network arm and WFP. This repeats the
  pre-protocol reactor result of 2026-11-25.
- **Grid and pricing:** one step is as feasible as multistart, 2.6 to 4.1 points
  cheaper, and 4 to 9 times faster.
- **What separates them is radius slack, not linearity.** FO-CP at half the radius
  still gives 0.99 (grid) and 0.91 (pricing), against 0.53 (ODE arm) and 0.61 (WFP,
  recomputed from the committed `_s0.5_sb60` rows). Where the radius is tight, the
  weaker one-step separation shows up as violations; where it has slack, it does not.
  The measured linearity (entry below) puts pricing with the reactor, not the grid.
  Earlier entries called the grid and pricing "near-linear" and the reactor and WFP
  "curved" from outcomes; that label holds for the grid only.

**Open.** Add the comparison to the paper as an ablation
(FO-CP section or appendix). Paired intervals still to compute.

## 2026-12-16: Review response: network claims are empirical; the calibration check tests the joint rate

**Methodology.** An external review of the draft found three claims stronger than
the analysis supports. Each is corrected in `paper.tex` (for JS to confirm).
- *Networks.* Prop. 2 (scenario radius) needs a fixed `s` and upper bounds on each
  scenario's supremum. Radius (c) for networks has neither: it uses a fitted `s̃` and
  maxima over sampled decisions, which are lower bounds. Separation is also local.
  The abstract, contributions, Section 4 and the learned-objective subsection now call
  the network radius, the certified level and the protected revenue *empirical,
  first-order motivated*. They no longer say "holds to first order".
- *FO-CP on affine models* returns an RC-feasible decision, not the RC optimum. Cuts at
  `b − τ` can move the optimum: with `f = (1−x)y`, `ȳ = 0`, R = 1 and b = 0.5, the RC
  optimum is 0.5, but the first cut needs `x ≥ 0.5 + τ`. The cost lies between the RC
  optima at `b` and at `b − τ`.
- *Calibration.* Prop. 3 bounds the joint rate P(violation and level ≤ α), not the
  violation rate within bins of the level. The figure now plots the joint rate against
  α, with a band from resampling the 100 redraws. The level is in rank form,
  `(1 + #{W ≥ r̂})/201`.

**Findings (from the 31,200 stored records; no new runs).**
- The certified level passes the joint test with room to spare: its joint rate is
  ≤ 0.002 on every instance for α ≤ 0.2. The fresh-retrain estimate fails it on WFP,
  at 0.08 when α = 0.01, and on the reactor, at about 2α when α = 0.01. On the grid
  and pricing it stays under the diagonal.
- Exact 95% intervals: FO-CP's lowest rate, WFP 94/100, has the interval 0.87 to 0.98,
  so the 90% target is met in the point estimate only. Counting abstentions as
  failures, FO-CP returns a feasible decision in 99/100 runs on pricing (known σ) and
  97/100 (estimated σ).
- Paired by run (FO-CP minus baseline at equal truth feasibility, 95% interval):
  - The wrapper is cheaper on both reactor arms beyond sampling error: +0.6 to +1.2
    points, with every interval excluding 0.
  - FO-CP is cheaper than the margin on the ODE arm: −2.1 and −3.2.
  - The margin is cheaper on pricing at 0.9: +0.3 [+0.2, +0.8].
  - On WFP and the grid, FO-CP and the margin are within sampling error: grid +0.1
    [−0.3, +0.5], WFP −0.0 [−0.7, +0.6].
  So "cheaper on four of five settings" holds in the means, but on the grid the gap
  is within sampling error.
- On the grid and pricing, split conformal and C-MICL are calibrated at α per
  constraint, while FO-CP's target is joint over four. The new "Risk targets"
  paragraph says so.

**Open.** The reviewer's suggested experiment: one-step separation against full
multistart FO-CP at the same radius on the same redraws. F1 compared separation
values only, so it is not known whether multistart changes the returned decisions.
It needs cluster time (not submitted).

## 2026-12-09 (later): JS's decisions on scope

- Abstentions (master proved infeasible) count as solved, per the stated time-limit rule.
- Real chemotherapy (R5) is dropped from Paper A.
- The robust objective goes in as a short Results subsection on pricing. Framing: it
  turns the revenue a method reports into a worst-case revenue that the decision
  attains (100% of runs against the truth, 99% clean). It is not a feasibility, and it
  leaves true revenue unchanged.
- The simulation-calibrated and certified margins stay out.
- The 95% target stays in the appendix.

## 2026-12-09: The last FO-CP numbers under the one protocol; the hull no longer helps

**Methodology.** The gap-aware radius, the reactor's model-bias additions and the
calibration check were rerun on the protocol decisions (jobs 32133135-45, 32133277;
commit eb1bb02). Every FO-CP number in the paper now comes from one protocol (paper
commit 9433e6b).

**Results.**
- **Gap-aware radius:** still fails off the grid, at 0.63-0.78 against the truth and
  0.86-0.92 against the clean-label model. The slack check (cuts short at 37% of
  binding limits) was only ever made on the grid, and the paper now says so.
- **Model bias, reactor ODE arm:** the out-of-fold margin raises feasibility from 0.98
  to 1.00 at +1.7 points. The convex-hull trust region no longer helps (0.97 at +1.8).
  Both are still dominated by a larger radius (4.6 / 5.3% against FO-CP's
  4.1 / 4.6%).
- **Calibration:** the certified level is still never below the clean-label rate in
  any bin. The fresh-retrain estimate understates by a factor of 2-12, and by far more
  below 0.01; the paper's "2 to 30" did not reproduce.

**Open.** Unchanged since 2026-12-07: five decisions for JS.

## 2026-12-07: One FO-CP protocol everywhere; a 95% target; more data does not fix the nominal; a robust objective makes the revenue promise honest; real chemotherapy has nothing to protect

**Methodology changed.**
- **One compute protocol for every FO-CP decision** (JS, 2026-12-04): every setting,
  every radius scale, both targets and the estimated noise level. The protocol is
  1 hour on 6 cores, 60-s intermediate masters, MIP start, no round cap, and the
  certified-best fallback.
  - Before this, the reactor, WFP and grid ran on 1 core with 120- or 300-s masters
    and a 20-round cap.
  - Baselines: every solve that hit a shorter limit or ran on 1 core was rerun under
    the hour on 6 cores. That is 78 solves: 73 now close and 5 reactor wrapper solves
    still use the hour.
  - An FO-CP run whose master is proved infeasible (an abstention) counts as solved,
    per the stated rule. JS to confirm.
  - Jobs 31604443–55, 31605129/30, 31605957, 31603203, 31603202; commit 32dbe09.
- **A second target, 95%:** FO-CP at radius (c) for epsilon = 0.05, read off the
  stored draws, against split conformal and C-MICL at alpha = 0.05.

**Results.**
- **Protocol reruns:** most decisions move slightly, and feasibility and cost barely
  change. The exception is WFP at radius (c): 0.96 → 0.94 against the truth (clean
  0.99). So the claim is now "meets its 90% target in every setting (0.94 to 1.00)",
  not "at least 95%".
  - At equal feasibility the reactor gets 0.1–0.2 points cheaper. On WFP, FO-CP's
    frontier ends at 0.94, so at 0.95 only the margin is placed.
  - Pricing's FO-CP rows pass the time-limit rule (95% and 96%) under the abstention
    counting.
- **95% target:**
  - FO-CP reaches 0.99–1.00 against the truth everywhere, at 0.4–1.9 points more than
    at 0.1. On pricing only 92% of runs are solved, so it fails the rule there.
  - Split conformal: 0.89 on the reactor ODE arm, 0.73 on WFP.
  - C-MICL: 0.70–0.72 on the reactor and WFP; it cannot prescribe on the grid and
    prescribes in 38% of pricing runs.
- **Training-set size**, WFP n = 1,250 / 2,500 / 5,000 and the grid n = 150 / 300 /
  600 (jobs 31603736/37, 31603801/02; commit 503c0ab):
  - The nominal meets the truth in at most 18% (WFP) and 4% (grid) of runs at every n.
  - FO-CP stays at 0.94–1.00 with no retuning, and its cost falls with n (WFP 5.0 →
    3.2%, grid 15.1 → 11.2%). The radius is flat or rises slightly; the network's
    sensitivity to the labels falls.
  - Split conformal misses on WFP at every n (0.58–0.71).
  - C-MICL improves with its calibration set (0.29 → 0.81) and cannot prescribe on the
    grid at any n.
- **Robust objective on pricing** (job 31614178; commit 365337d): it does not change
  true revenue.
  - Protecting revenue alone moves 1 decision of 100 and turns the predicted revenue
    into a promise kept in 100% / 99% of runs (truth / clean). The nominal keeps its
    promise in 50% / 19%, and constraints-only FO-CP in 24% / 31%.
  - With the constraints protected too, it costs 0.55 ± 0.08 points more (9.27% vs
    8.86%).
  - Proposed framing: a certified lower bound on a learned objective, not a
    feasibility.
- **Real chemotherapy pilot, 10 cohorts** (jobs 31603764, 31604692, 31605147;
  commit 27de031): no-go as designed.
  - The ground-truth ensemble finds the nominal feasible on all 10 cohorts.
  - FO-CP abstains on 10 of 10 at the union radius and 9 of 10 at the cohort radius.
  - The networks explain 10–24% of the variance, and the binomial noise plug-in
    understates the out-of-fold residuals by 2.2–6.5 times.

**Open.**
- Still from earlier protocols, being rerun: the gap-aware radius, the model-bias
  additions and the calibration figure.
- JS to decide:
  - the abstention counting;
  - whether the 95% table goes in the main text (it is in the appendix for now);
  - the robust-objective paragraph;
  - whether R5 is dropped or gets one limitation sentence.
- The cohort-50 disagreement between the separation certificate and r-hat is
  unexplained.

## 2026-12-03 (late): Choosing the margin without the truth; certified margins as a fast fallback; grid C-MICL under the hour

Two new methods are tested and kept out of the paper until JS decides. The grid's
C-MICL runs are redone under the hour; no conclusion changes.

**Simulation-calibrated margin (method).** The constant margin is the cheapest method
at equal feasibility on the grid and pricing2, but only with its size read off the
truth. This test asks whether the size can be chosen from the data alone, using a
parametric bootstrap.
- Stand-in truth: g = f(·; θ0), the fitted model.
- B = 50 simulated label sets y_b = g(X) + e_b at the known noise level. For
  pricing2 this is the per-row Poisson sd, with labels boxed at 0.
- Each simulated fit is retrained from θ0, θ_b = T(y_b).
- The nominal problem is solved on each θ_b, at each margin on the grid.
- A simulated decision counts as violating if the simulation's clean-label model T(g)
  misses a limit. This mirrors judging the real decision against T(y*). Judging
  against g itself found no violations (reactor r44): it compares a twice-shrunk fit
  with a once-shrunk one.
- m̂(ε) is the smallest margin whose violation rate is ≤ ε. The real decision is the
  existing margin row at m̂.

`experiments/probe_bootcal.py`, jobs 31529835–41, 100 redraws each.

**Simulation-calibrated margin (results).** Each cell is truth / clean-label
feasibility, then cost, at targets 0.9 / 0.95.

| setting | truth | clean | cost |
|---|---|---|---|
| grid | 0.92 / 0.95 | 0.94 / 0.95 | 4.0 / 4.6% |
| pricing2 | 0.82 / 0.93 | 0.85 / 0.97 | 2.5 / 3.0% |
| reactor, ODE | 0.52 / 0.59 | 0.74 / 0.89 | 2.6 / 3.1% |
| reactor, net | 0.66 / 0.72 | 0.85 / 0.89 | 2.4 / 3.0% |
| WFP | 0.30 / 0.33 | 0.58 / 0.65 | 1.0 / 1.2% |

- It meets its target on the near-linear instances: 0.92 at 4.0% on the grid,
  against FO-CP's 1.00 at 12.3%.
- It misses badly on the curved ones, even against the clean-label model.
- The simulation cannot see approximation error, and its warm retrain understates
  how far retraining moves a curved fit. So the size cannot be set without the truth
  in general, which is the gap FO-CP's certificate closes.

**Certified margins (method).** FO-CP's separation and certificate, but the master
holds one uniform margin instead of cut networks: m ← max(m, h0 − h_worst + τ).
Same stored θ0, radius (c), τ = 0.05σ, starts and 1-hour budget as FO-CP.
- With exact separation, the decision is feasible for the robust problem, so it can
  at best tie FO-CP.
- It ties only when retraining shifts the constraint uniformly.

`experiments/probe_cmargin.py`, jobs 31531397/99, 31531474, 100 redraws each.

**Certified margins (results).**

| setting | truth / clean | cost (FO-CP) | median time (max) | FO-CP median (max) |
|---|---|---|---|---|
| reactor, ODE | 0.98 / 1.00 | 8.2% (4.8%) | 86 s (462) | 943 s (3,670) |
| reactor, net | 1.00 / 1.00 | 7.5% (4.7%) | 92 s (368) | 804 s (3,320) |
| WFP | 0.96 / 0.96 | 7.3% (4.3%) | 28 s (134) | 161 s (1,380) |

- 4 of the 100 WFP runs have no decision.
- The median per-run gap to FO-CP is 1–2 points, with a tail to +20–35.
- The earlier grid run tied FO-CP: 12.5% for both, 60 s against 89 s (20 redraws).
- On the old pricing instance it found no decision in any of 20 redraws.
- The cut networks are what make FO-CP cheap on curved constraints. Certified
  margins are a 5–10× faster certified fallback.
- Proposed to JS: an ablation in the FO-CP section plus an appendix table, and the
  calibrated margin in the discussion. Neither is in the paper yet.

**Grid C-MICL under the hour (job 31528557).**
- The grid's single-problem baselines had run at probe_multi's 300-s default on one
  core. That was an oversight: they ran before the 1-hour budget was set.
- The 318 C-MICL solves that reached 300 s were rerun at 1 hour on 6 cores, with
  `--redo-limit-hit`. Of these, 308 used the standardized width and 10 the published
  one. The replaced rows are kept under `superseded`. Nothing else changed (checked
  file by file).
- 251 now close and 67 still reach the hour. With the standardized width:
  - Every run at α ≤ 0.05 still has an infinite quantile, and 82 of 100 at α = 0.1.
  - At α = 0.1 it now prescribes in 18 of 100 runs (was 9), with truth 0.39 at 14.7%.
  - Truth feasibility is below 0.5 at every level, so it never reaches the
    equal-feasibility levels.
  - It passes the time rule only at α = 0.5.
- The published width is unchanged: its quantile is infinite in 1,096 of 1,200 solves.
- The paper's C-MICL paragraph, protocol note, compute paragraph, caption and the
  appendix compute table are updated. `paper_results.py` now reads each row's own
  limit.

## 2026-12-03 (night): All runs in: at equal feasibility the constant margin is cheapest on the grid and pricing; standardizing C-MICL's width does not rescue the grid

**Method.** The last runs, all 100 redraws each:
- R1 (31483843/44) filled the frontiers: FO-CP at s ∈ {0.25, 0.35} (grid) and
  {0.6, 0.65} (pricing2), and the constant margin at m = 0.75 noise sd on both.
- R3 (31483841/42, then 31483846/47) estimated σ out of fold and reran FO-CP with it.
- C-MICL was rerun with its width network fitted on standardized residuals and scaled
  back (31484295/96). This is our change to the published method, reported beside it.

Equal feasibility is still interpolated along each method's own parameter, placed by
the ground truth, using only settings with at least 95% of runs proved optimal.

**Findings.**
- **Equal feasibility.** The new margin point makes the constant margin the cheapest on
  the grid (3.6 / 3.9% at 0.9 / 0.95, against FO-CP's 3.7 / 4.5%) and on pricing2
  (2.7 / 2.9% against 3.0 / 3.7%). FO-CP beats the wrapper on the grid at both levels
  and on pricing2 at 0.9. Across the five settings FO-CP is the cheapest only on WFP;
  elsewhere it is 0.1 to 1.4 points behind a method tuned on the truth (the wrapper on
  the reactor, the margin on the grid and pricing2).
- **Estimated σ.** It is 5% (grid) and 11% (pricing2) above the true level (median).
  FO-CP with it stays at 1.00 feasibility for 1.1 to 1.2 points more cost. Both pricing2
  FO-CP rows fail the time rule narrowly: 93–94% of runs proved optimal, because masters
  that embed many revenue networks are hard to close within the hour.
- **C-MICL's learned width.** Standardizing does not fix the grid. The conformal
  quantile is still infinite in 574 of 1,200 solves (1,096 as published), 308 more reach
  the grid's 300-s limit, and at α = 0.1 it prescribes in 9 of 100 runs. On pricing2 it
  is no better than published. The paper had said standardizing fixes this; corrected.
- **Protocol caveat.** The grid's single-problem baselines ran at 300 s on one core, not
  the 1-hour budget. This binds only for C-MICL; even if every such solve had closed,
  it would prescribe in at most 626 of 1,200 solves. The paper states this.

**Paper.** No red placeholders remain. The abstract and introduction now say a margin or
the wrapper, tuned on the truth, is cheaper on four of five settings. The
equal-feasibility table shows C-MICL's standardized width in parentheses.

## 2026-12-03 (evening): R4: under the 1-hour budget the old FO-CP runs stand; four open choices settled

**Method.** The reactor and WFP FO-CP rows were run before the budget rule (one
core, 120-s masters, at most 20 rounds). R4 (job 31483849) reran, under the 1-hour,
6-core budget, the ten runs where that protocol could have bound: a master hit its
limit or the loop hit the cap. Every other run converged with each master proved
optimal well inside the hour, so the budget could not have changed it.

**Finding.** Nine of the ten converge; the tenth (ODE arm, redraw 86, plain radius)
uses the hour and returns its certified fallback, which is feasible against the truth.
The decisions barely move (cost within 2.5% of the original run's, truth feasibility
unchanged), so no table's feasibility or mean cost changes at the precision reported;
the share of runs proved optimal rises from 0.98 to 0.99 (ODE arm) and from 0.99 to
1.00 (network arm). The paper's protocol paragraph now states this instead of a
placeholder.

**Decisions (JS delegated, to review).** Out-of-fold σ̂ in the paper, with the
df-corrected estimate as a cross-check only. C-MICL's standardized-width variant is
reported beside the published one, labeled as ours. The RC on affine models stays in
the appendix. No Figure 1: a reactor slice (sweep-gas flow × temperature through one
run's FO-CP decision, ODE on a 60 × 60 grid) does not show the failure, because
violations are a fraction of a benzene unit and the decisions sit on known
constraints.

**Still running:** σ̂ FO-CP on pricing2 (31483847), C-MICL standardized width on the
grid and pricing2 (31484295/96). The grid's R1 fill and σ̂ runs (31483843, 31483846)
are done but share files with 31484295, so they are pulled with it.

## 2026-12-03 (afternoon): R2: with 50 networks the wrapper reaches 0.95 on the reactor's ODE arm, cheaper than FO-CP

**Design (job 31483848).** The reactor wrapper (Maragno et al.'s bootstrap ensemble on
the same (32, 32) network) at a = 0 with P = 50: networks 20 to 49 fitted on bootstrap
half samples beside the stored 20, 100 redraws per arm, the 1-hour, 6-core protocol.
**Result:** 0.96 / 0.99 against the ODE / clean-label model on the ODE arm and 1.00 / 1.00
on the network arm, both at 4.1% of the objective range; every solve proved optimal
(median 13 to 17 s). At equal feasibility (truth 0.95) the ODE arm is now wrapper 4.0%
vs FO-CP 4.7% (it was "wrapper never"). The oracle-tuned wrapper is cheaper than FO-CP on
both reactor arms at both levels and on pricing2 at 0.95; FO-CP is cheapest only on WFP,
where the wrapper never reaches 0.9 (P = 50: 0.89). What is unchanged: no rule picks the
wrapper's P and a without the truth, and at P = 20, a = 0 its level ranges 0.77 to 1.00
across instances.

## 2026-12-03 (afternoon): Paper A rewritten; the time-limit rule applied to the frontiers; remaining runs submitted

**Methodology now in the paper.** One robust constraint, over the training labels: the
learned constraint must hold for every model the training map returns on labels in an
ellipsoid of radius R (in noise units) around the observed ones. Two cases. Models affine
in their labels: the exact counterpart f + R‖s(x)‖_Σ ≤ b, Theorem 1 at any feasible
decision, R from sampled scenarios (exact, no sampling term), a joint radius over several
constraints, and the certified level P(W > r̂(x*)) for any method's decision. Networks
trained end to end: FO-CP, with radius (c) as the parametric-bootstrap analogue (exact for
affine models, first order for networks) and the same certified level read with the
linearized sensitivity. The theory's status is stated in the paper: Theorem 1 and the
closed-form radii checked (σ²I); the scenario and joint radii, certified level and the
affine-case reduction of FO-CP drafted with proofs, not checked; FO-CP's guarantee on
networks open. Stated plainly too: radius (c) is enumerated over a domain sample, which
understates it (10 to 17% on the reactor by local search).

**Comparison rule, applied consistently.** Equal-feasibility costs now use only settings
that pass the time-limit rule (≥ 95% proved optimal) and only plain-R FO-CP rows. Two
numbers move: pricing2's wrapper is 3.2% at 0.9 and 0.95 (only a = 0 passes; plan had
3.05 / 3.36%), and the grid's FO-CP is 5.2% at both levels (its s = 0.5 point is
already 0.99; plan had 4.0 / 4.5% from R_gap rows). Everything else is unchanged.
Tables and figures: `experiments/paper_results.py` → `paper/tables`, `paper/figures`,
`paper/numbers.json`.

**Data finding: C-MICL as published cannot prescribe on the grid.** Its width network,
fitted to raw absolute residuals of about 0.005 pu, is ≤ 0 at some calibration point in
1,096 of 1,200 grid solves (240 of 1,200 on pricing2), so the conformal quantile is
infinite. A variant fits the width on standardized residuals and scales back (jobs
31484295/96), reported beside the published one.

**Runs in flight** (submitted 12:15): R1 frontier fill, grid s ∈ {0.25, 0.35} (31483843)
and pricing2 s ∈ {0.6, 0.65} (31483844); R2 reactor wrapper P = 50 at a = 0 (31483848);
R3 estimated σ on the grid (OOF RMSE) and pricing2 (quasi-Poisson Pearson dispersion),
31483841/42, then FO-CP 31483846/47; R4 budget reruns of the 10 reactor / WFP FO-CP runs
the old protocol could have bound (31483849). R5 (real chemotherapy) not built.

**Open for JS.** Out-of-fold vs df-corrected σ̂; whether the standardized C-MICL goes in
the table or a footnote; the RC on affine models as appendix or a results subsection;
Figure 1 (feasible regions) not drawn. JS's pre-rewrite `.tex` edits are on branch
`js-tex-edits-2026-12-03`.

## 2026-12-03: Finalization plan adopted; the grid's prescribed cost corrected

**Decisions (JS).** The 2026-12-03 proposals are adopted: no bias fix (a stated
limitation with the bias-test evidence); the certified level P(W > r̂(x*)) is the a
posteriori statement at the decision, the fresh-retrain estimate a diagnostic; pricing2
replaces pricing, which is dropped from the paper entirely. The experiments' claim is recast: FO-CP at its prescribed radius
reaches its target against the truth on every instance with no tuning, and is
competitive, not cheapest, at equal feasibility (the oracle-tuned wrapper is cheaper on
the reactor and pricing2 at 0.95). No more theory time on the wrapper. Next: a few
remaining runs (frontier fill, one wrapper protocol everywhere, estimated σ on the grid
and pricing2), then the paper rewritten from the outline (`paper_plan.md`,
"Finalization").

**Correction.** The grid's "1.00 at 6.7% as prescribed" was FO-CP at R_gap. At the
decided plain radius (c) it is 1.00 / 1.00 (truth / clean) at 12.3%, and plain-R
FO-CP's frontier stops at s = 0.5 (0.99 at 5.2%). Read as smaller-radius FO-CP points,
the R_gap rows give FO-CP 4.0% at 0.9 against the truth (the wrapper 4.0%) and 4.5% at
0.95 (the margin 4.9%). Grid FO-CP runs take 89 s median and always converge, so the
1-hour budget does not bind there.

## 2026-12-03 (morning): Pricing2 at 100 redraws: every method costs 3 to 4% at equal feasibility; FO-CP's prescribed radius costs 8.9%, and the wrapper at a = 0 reaches full truth feasibility for 3.3%

**Design (jobs: fit 31367058 + 31409736, FO-CP and margins 31367060 + 31409737,
baselines 31367091 + 31409737, check 31369857 + 31409738).** The redesigned pricing
instance (`--inst pricing2`: 1,000 customers per period, prices and decision box at
±50% of each product's optimal price; entry 2026-12-02 below), 100 noise redraws. Per
redraw: θ₀ polished, the joint radius (c) over the four capacity outputs, FO-CP at
s × plain R, s ∈ {0.5, 0.75, 1}, under the decided budget (1 h, 60 s masters, MIP start,
certified fallback; rows `focpsb60c`); margins; split conformal and C-MICL per output;
the wrapper (P = 20 bootstrap networks over a, P = 50 at a = 0); every single MIP at the
1-hour limit. Judged by joint feasibility over the four capacities, against the MNL truth
and the clean-label model; cost = revenue lost against the nominal, by the truth.
Equal-feasibility costs are interpolated along each method's own parameter; a setting
passes the time-limit rule if ≥ 95% of its MIPs are proved optimal or infeasible.

**Data.** Radius (c) median 5.67 (4.76 to 7.45) over the 100 redraws; R_gap 3.25. The
nominal violates the truth on 98 of 100.

| | truth | clean | lost | proved optimal |
|---|---|---|---|---|
| nominal | 0.02 | 0.07 | 0 | 1.00 |
| FO-CP at 0.5 / 0.75 / 1 × R | 0.91 / 0.99 / 1.00 | 0.96 / 0.99 / 1.00 | 3.0 / 5.7 / 8.9% | 1.00 / 0.99 / **0.94** |
| margin 1σ / 1.5σ | 0.98 / 1.00 | 0.99 / 1.00 | 4.0 / 6.4% | 1.00 |
| conformal one-sided α = 0.1 / 0.2 | 1.00 / 0.95 | 1.00 / 0.98 | 6.9 / 3.7% | 1.00 |
| C-MICL two-sided α = 0.1 / 0.2 | 0.92 / 0.96 | 0.92 / 0.97 | 12.1 / 7.6% | 1.00 |
| wrapper P = 20, a = 0 | **1.00** | 1.00 | **3.25%** | 0.99 (median 6 min) |
| wrapper P = 20, a = 0.05 to 0.3 | 0.97 to 0.25 | | 3.5 to 1.5% | 0.18 to 0 |
| wrapper P = 50, a = 0 | 1.00 | 1.00 | 4.7% | 0.54 |

- **At equal feasibility against the truth, every method but C-MICL costs 3 to 4%.**
  At 0.9: FO-CP 2.97%, the wrapper 3.05%, margin 3.46%, conformal 3.50 to 3.52%,
  C-MICL 4.3 to 5.0%. At 0.95: the wrapper 3.36%, conformal 3.72%, margin 3.79%,
  **FO-CP 4.31%**, C-MICL 6.9 to 8.8%. The pilot's "FO-CP 3.0% at 0.95" was 20 redraws
  landing above 0.95 at s = 0.5; at 100, s = 0.5 gives 0.91, so 0.95 interpolates
  toward s = 0.75.
- **The wrapper at a = 0 is the cheapest way to full truth feasibility here**: 1.00 at
  3.25%, proved optimal on 99 of 100, median 6 minutes. Every a > 0 fails the time rule
  (time-limited incumbents, and feasibility falls fast with a). FO-CP needs 0.75 × R
  (5.7%) for 0.99.
- **FO-CP as prescribed is conservative and costs about the whole pricing gain**: 1.00
  at 8.9%, against the 8 to 10% revenue gains in Ferreira et al. (2016) and Ito &
  Fujimaki (2017). It converges on 99 of 100 redraws (median 5 rounds); at s = 1 the
  certified-fallback rows narrowly fail the time rule (0.94 proved optimal).
- **The check at x* (100 redraws).** The certified level is conservative in every bin
  (observed clean violation 0.000 for every level below 0.6; FO-CP at R: level 0.52,
  observed 0.00). The fresh-retrain estimate, which the pilot read as calibrated, reads
  low by about 2× at small values once the sample is larger: estimates in (0.01, 0.05]
  (mean 0.028, n = 332) see 0.054 against the clean-label model and 0.114 against the
  truth. Same direction as on the reactor and WFP, smaller in size.
- **Reading.** Pricing2 is near-linear and cheap: the noise is small, every reasonable
  method lands at 3 to 4% for 0.9 to 0.95, and FO-CP's first-order radius buys nothing
  the simple baselines do not. Its role in the paper is the multi-constraint case where
  the radius (c) is conservative and the frontier is flat. **Proposed (for JS):** pricing2
  replaces pricing as the second multi-constraint example (the first version: one
  sentence: with 100 customers per period and a [2, 40] price box, the noise was 27% of
  capacity, a quarter to a third of rows had demand below 1, and FO-CP's masters rarely
  solved to optimality); report the wrapper at a = 0
  honestly as the cheapest at full feasibility on this instance, and the prescribed
  FO-CP cost beside the literature's gains.

## 2026-12-03 (early): No bias fix to offer; the certified level is valid but loose, the naive check is not valid

**Does a smaller radius plus the bias margin beat plain R? No** (job 31409800, FO-CP at
s × R with the bias margin, s ∈ {0.5, 0.75}, 100 redraws per arm, paired with the
committed `_s` rows on the same θ₀; cost in % of the objective range).

| ODE arm | s = 0.5 | s = 0.75 | s = 1 |
|---|---|---|---|
| plain: truth, cost | 0.53, 2.17% | 0.82, 3.52% | 0.96, 4.79% |
| + bias margin | 0.83, 3.80% | 0.94, 5.14% | 1.00, 6.54% |

- At equal truth feasibility (interpolated along s), plain FO-CP reaches 0.9 at 4.25%
  and 0.95 at 4.70%; with the margin, 4.65% and 5.37%. The margin moves FO-CP along a
  worse frontier: a larger radius buys the same truth feasibility more cheaply.
- The net arm (no bias) says the same: the margin is +1.3 to 1.6 points at every s.
- **Reading.** On this instance the network's bias at the decision is small next to
  the noise term, and a constant margin estimated from held-out residuals cannot aim at
  it (it is mostly estimation error, 0.77 vs 0.93 flow units on the two arms). The hull
  costs as much without a targeted gain. **Proposed (for JS): no bias fix in the
  paper; bias stays a stated limitation (outline Section 3, "Remark: the true
  function"), with these numbers as the evidence that the obvious fixes do not pay.**

**The certified level (jobs 31409810 to 13; pricing2 pilot 31369857).** For each stored
decision, r̂(x) = min over outputs of the slack over ‖σ s(x)‖, and the level
P(W > r̂) over the redraw's stored radius draws. Violation implies W > r̂(x*) to first
order however x* was chosen, so it should hold up under selection.

| at FO-CP, s = 1 | naive estimate | certified level | observed clean viol. |
|---|---|---|---|
| reactor ODE / net | 0.002 / 0.002 | 0.36 / 0.35 | 0.01 / 0.02 |
| WFP | 0.000 | 0.047 | 0.01 |
| grid | 0.000 | 0.25 | 0.00 |
| pricing2 (pilot, 20) | 0.000 | 0.53 | 0.00 |

- **Calibration over every stored decision** (nominal, margins, conformal, C-MICL, the
  wrapper, FO-CP at every radius): on every instance the observed clean-label violation
  stays at or below the certified level in every bin (e.g. reactor ODE, levels 0.2 to
  0.6: observed 0.00 to 0.012; WFP 0.2 to 0.4: 0.06). The naive check is below the
  observed rate in every bin above 0.01 on the reactor and WFP (e.g. WFP, estimates
  0.01 to 0.05: observed 0.36), and calibrated only on the near-linear grid and
  pricing2.
- **But the level is loose:** at FO-CP's own decisions it is 0.05 to 0.53 against
  observed 0.00 to 0.02, and above FO-CP's ε = 0.1 on three of four instances. This
  is the gap-aware entry's finding from the other side: FO-CP's cuts leave less
  first-order slack than R‖σ s(x*)‖, so r̂(x*) < R, yet the decisions are safe because
  R itself is a sup over the domain.
- **Proposed (for JS):** report the certified level as the a posteriori statement (valid
  under selection, conservative), and not the fresh-retrain estimate, which is a
  diagnostic only and fails exactly where networks are curved. One sentence in the
  paper on why: selection. The outline's "[to build]" becomes this.

## 2026-12-02 (night): Bias margin and hull each buy the last few points of truth feasibility; the naive check at x* is fooled by selection; pricing2 is cheap

**Model bias on the reactor (job 31367421, 100 redraws per arm).** FO-CP at plain R,
paired with the committed `_s1` rows on the same θ₀. Cost in % of the objective range
over the nominal.

| ODE arm (biased) | clean | truth | cost | paired vs FO-CP |
|---|---|---|---|---|
| FO-CP | 0.99 | 0.96 | 4.79% | |
| + bias margin | 1.00 | 1.00 | 6.54% | +1.74 (sd 1.58) |
| + convex hull | 0.99 | 0.98 | 6.60% | +1.81 (sd 2.61) |
| + both | 1.00 | 1.00 | 8.23% | +3.44 |
| nominal / + margin / + hull, no FO-CP | | 0.20 / 0.41 / 0.30 | 0 / 1.6 / 2.2% | |

- **Both fixes close the 3-point gap to the truth at about 1.7 to 1.8 points of cost.**
  Neither works without FO-CP: the hull alone moves the nominal decision from 0.20 to
  0.30 against the truth, and the margin alone to 0.41.
- **The bias margin does not isolate bias.** B is 0.93 flow units (0.56 to 1.19) on the
  ODE arm but 0.77 (0.41 to 1.07) on the net arm, where the truth is in the model class.
  So most of it is the estimation error of the out-of-fold fits. On the net arm it costs
  +1.37 points for no gain in truth feasibility (0.97 → 1.00 against a truth FO-CP
  already meets). A held-out residual cannot separate bias from estimation error here.
- **The hull is a cost, not a fix.** It moves decisions inward without targeting
  where the network overstates the ODE; on the net arm it costs as much.
- **Follow-up running (31409800):** FO-CP at 0.5 and 0.75 × R with the bias margin,
  both arms, to see whether a smaller radius plus the margin matches plain R's truth
  feasibility for less. That decides whether a bias margin is offered at all.

**The check at the final decision is not calibrated where networks are curved**
(jobs 31369835 to 38, 200 fresh retrains per redraw). Mean estimate against the
observed violation of the clean-label model over 100 redraws:

| | estimate | observed |
|---|---|---|
| grid, nominal / margin 0.5σ / FO-CP 0.5R | 0.93 / 0.28 / 0.04 | 0.94 / 0.20 / 0.01 |
| reactor ODE, nominal / FO-CP 0.5R / FO-CP R | 0.30 / 0.05 / 0.00 | 0.71 / 0.21 / 0.01 |
| WFP, nominal / margin 0.04 / FO-CP 0.5R | 0.31 / 0.01 / 0.00 | 0.78 / 0.38 / 0.12 |

- On the grid (near-linear networks) the check is calibrated and slightly
  conservative. On the reactor and WFP it understates the violation rate 2 to 30 fold
  at the decisions the optimizer picks.
- **Cause: selection.** The optimizer picks x* where this draw's noise flatters the
  model; fresh draws around the fitted model do not share that luck. The estimate
  conditions on x* and cannot see it. This is the post-selection problem the
  radius is built for: a sup over the domain, not a check at a point.
- **So the check cannot stand beside the guarantee as a validation.** At the
  prescribed FO-CP it says about 0 on every instance, which is true (observed 0.01 to
  0.02) but uninformative. Added the selection-proof alternative to the same runs: the
  certified level P(W > r̂(x*)) from the stored radius draws, rescoring now (grid
  31409810, WFP 31409811, reactor 31409812/13 after the follow-up).

**Pricing2 pilot, 20 redraws (jobs 31367060, 31367091; 12 of 20 wrapper runs done).**
Radius (c) median 5.7 (5.2 to 6.7), R_gap 3.3. Revenue lost against the nominal, by the
truth; joint feasibility over the four capacities.

| | truth | lost |
|---|---|---|
| nominal | 0.00 | 0 |
| FO-CP at 0.5 / 0.75 / 1 × R (budget, MIP start) | 0.95 / 1.00 / 1.00 | 3.0 / 5.9 / 9.6% |
| margin 0.5 / 1σ | 0.75 / 1.00 | 1.9 / 4.1% |
| conformal one-sided α = 0.1 (as prescribed) | 1.00 | 6.7% |
| C-MICL two-sided α = 0.1 (as prescribed) | 0.88 (prescribes 0.80) | 11.8% |

- **FO-CP converges on every redraw at every radius** (median 5 rounds, 13 min at R;
  every master proved optimal but one). The old instance converged on 57% at R_gap.
- **At equal feasibility against the truth, every method costs 2.5 to 4.7%:** at 0.9,
  FO-CP 3.0%, margin 3.2%, conformal 3.3 to 3.5%, C-MICL 4.0 to 4.7%, the wrapper 2.5%
  (fails the time-limit rule at a ≥ 0.05). At 0.95: FO-CP 3.0%, margin 3.6%.
- Well inside the 8 to 10% gains in Ferreira et al. and Ito & Fujimaki, so **extended
  to 100 redraws** (fit 31409736, run 31409737, check 31409738). As prescribed, FO-CP
  is conservative (9.6% for 1.00), as on the reactor and WFP.

## 2026-12-02: Pricing redesigned; tests of model bias and the check at the final decision submitted

**Pricing, version 2 (`--inst pricing2`; the committed `multi_pricing_*` files are
untouched).** Two changes, nothing else: 1,000 customers per period instead of 100,
so the Poisson noise falls from about 27% to 8 to 9% of each capacity; and history
prices and the decision box in a band of ±50% around each product's unconstrained
optimal price ([7.3, 21.8] to [8.1, 24.2]), not [2, 40], where 24 to 38% of rows had
demand below 1 (now none below 10). Same MNL truth, 4 products, capacities 0.8 × the
demand at the optimum (now 123 to 149), argmin CV model choice, comparison set.
- **Go / no-go (local, 3 redraws, (16, 16) networks):** the nominal fails against the
  truth on all 3, with all four capacities binding; a 1σ margin restores 1.00 at 3.9%
  of revenue (the old instance: 0.87 at 11.7%).
- **Screen (job 31366192): all five architectures solve,** including (32, 32) at 6.8 s
  at most (the old instance failed it at 60 s). **CV (31366208)** picks (32, 32) for
  d0, d2 and d3 and (16, 16) for d1 and revenue. CV error is 230 to 280 against a noise
  variance of about 140, so the fits carry real misfit at n = 500.
- **Pilot, 20 redraws:** fit 31367058; FO-CP at s × plain R, s ∈ {0.5, 0.75, 1},
  with the decided budget settings (rows `focpsb60c`), and margins (31367060); then
  conformal, C-MICL and the wrapper, every single MIP at the 1-hour limit (31367091).

**Model bias on the reactor's ODE arm (job 31367421).** FO-CP at plain R (s = 1),
paired with the committed `_s1` rows on the same θ₀, with (i) a bias margin, the floor
raised by `B = sqrt(max(0, σ̂² − σ²))`, the out-of-fold residual RMS beyond the known
noise (from the stored σ̂ files; about 0.8 flow units = 0.4σ), enforced on the master,
the cuts and the separation; (ii) OptiCL's convex-hull trust region; (iii) both. Each
fix alone without FO-CP is recorded too. The net arm runs as the control (no bias, so
any margin is pure cost). **Data fact behind (ii):** 94% of the nominal decisions and
80% of FO-CP's lie outside the convex hull of the 1,000 training designs, but their
nearest-neighbour distance (median 0.20 in box-scaled units) matches the training
data's own spacing (0.18). So the hull will bind hard, and a distance-to-data limit at
the training spacing would barely bind; only the hull is run.

**The check at the final decision (`probe_posterior.py`).** Per redraw, 200 retrains
from θ₀ on fresh noise `ȳ + σe′`. The retrains do not depend on x, so one set scores
every stored decision. The estimate at x is the share of draws in which the reflected
value `h₀(x) − [h(x; T(ȳ + σe′)) − h₀(x)]` violates any limit (the bootstrap reading
of the clean-label model), with a 95% Clopper-Pearson upper bound. Its calibration is
the test: the mean estimate per method and setting against the observed violation
rate over redraws. Jobs: grid 31369835, WFP 31369836, the reactor's ODE and net arms
31369837 / 31369838 (after 31367421), pricing2 31369857 (after its pilot).

## 2026-12-02: Under a 1-hour budget, reporting the best certified decision rescues FO-CP on pricing

**Design.** Pricing at R_gap and 0.75 × R_gap, paired with the old loop
(20 rounds, 300 s masters, 1 thread) on the same redraws.
- **Budget loop** (job 31337568, redraws 0 to 19): one wall-clock budget
  of 1 hour, 6 cores. Intermediate masters stop at 60 s. A master whose
  incumbent passes separation is re-solved with the rest of the budget. No
  round cap.
- **Certified fallback** (job 31345983, redraws 20 to 39): the same loop,
  but when the budget ends without convergence it reports the best decision
  separation certified at any round. That decision is certified exactly as
  a converged one is; only the master's optimality is unproved, and the old
  loop proved that on 3% of runs anyway.

| at R_gap | certifies | truth, certified | revenue lost, certified | hours, median |
|---|---|---|---|---|
| old loop (redraws 0 to 39) | 0.55 | 1.00 | 38.9% | 1.45 |
| budget loop (0 to 39) | 0.28 | 1.00 | 37.5% | 1.03 |
| old loop (20 to 39) | 0.50 | 1.00 | 35.1% | 1.46 |
| **certified fallback (20 to 39)** | **0.90** | **1.00** | 45.3% | 1.03 |

- **The plain budget loop certifies less than the old loop** (0.28 vs
  0.55) because it stops at 1 hour, where the old loop ran 1.45 h. Its
  rough masters also cause 1 to 4 full re-solves per run: an incumbent
  passes separation, the proper solve finds a better decision, and that
  decision needs more cuts.
- **The fallback certifies 90% within the hour**, and every certified
  decision meets all four capacities. On the 10 redraws certified by both,
  it costs +4.3 points of revenue (sd 7.5) over the old loop's converged
  decisions. The average loss is higher (45.3%) because it now includes the
  hard redraws the old loop never certified.
- At 0.75 × R_gap the fallback certifies all 21 runs (old loop 0.81), with
  paired revenue lost −0.4 points (sd 8.4) where both certify; 0.82 h
  median.
- **Full masters under the same budget** (job 31337570, redraws 0 to 19, no
  60 s limit on intermediate masters): certifies only 0.15. The rough
  intermediate masters are what make the budget work.
- **In-out FO-CP with a certified core** (option B; job 31351097, redraws 40
  to 59). Separation runs between the master's decision and the best
  certified decision so far (initially the certified-margin decision, which
  existed on only 8 of 20 redraws). Certifies 17 of 19 (0.89) within the
  hour, truth 1.00, 46.7% lost; the old loop certified 0.80 at 41.2% in 1.3 h
  on the same redraws. It certifies about as often as the plain fallback but
  is not cheaper, and on 3 redraws it is much dearer (63 to 77% vs 44 to
  51%): the stabilization accepts conservative points. Not worth its
  complexity over the fallback.
- **Adopted (JS, 2026-12-02):** under the budget FO-CP reports the best
  certified decision, plus whether the master's optimum was certified.

## 2026-12-02: Certified margins match FO-CP on the grid in a minute, but cannot price

**Idea (option A of the speed-up list).** FO-CP's certificate comes only
from separation at the final decision, so the master can be any stand-in
for the cut set. Certified margins drop the cut networks entirely. The
master is the nominal problem with one margin per output. When separation
at the master's decision finds output o violated, its margin rises to the
adverse change found there plus τ. Margins only grow, so the loop ends, and
the decision is certified exactly as a converged FO-CP decision is.
`probe_multi.py --cmargin-scales`, 1-hour budget, 6 cores. Grid redraws 0
to 19 (job 31348673); pricing redraws 40 to 59 (job 31348519).

| | grid: loss, truth, minutes | pricing: prescribes, loss |
|---|---|---|
| FO-CP 0.5 R / certified margins | 5.35% / 5.36%, 1.00 / 1.00, 0.8 / 0.7 | (FO-CP at R: 0.29 of runs) / 0 of 20 |
| FO-CP 0.75 R / margins | 8.66% / 8.64%, 1.00 / 1.00 | — / 0 of 20 |
| FO-CP R / margins | 12.5% / 12.5%, 1.00 / 0.95 | — / 0 of 20 |
| FO-CP R_gap / margins | 7.13% / 7.29%, 1.00 / 1.00 | 0.80 converged at 41% / 8 of 20 at 54% |

- **Grid: identical decisions in cost and feasibility, without embedding a
  single cut network.** The grid's surrogates are near linear, so the worst
  retrained network shifts the constraint almost uniformly, and a margin is
  all a cut does.
- **Pricing: margins are infeasible.** Separation finds adverse changes of 3
  to 11 sd at plain R, and a uniform margin that large leaves no feasible
  price. FO-CP's cuts follow where the change is large, so only they can
  price here. Even so, pricing's certificate is expensive at any radius (40
  to 55% of revenue at R_gap) because retraining moves these networks by 2
  to 5 σ.
- **Reading.** The method's cost on pricing comes from the certificate,
  not from the master's speed. A faster master cannot make it cheap.

## 2026-12-02: The gap-aware radius under-protects on the reactor and WFP

**Design.** The reactor (both arms) and WFP rerun at s × R_gap, s ∈ {0.5,
0.75, 1}, 100 redraws each, paired with the committed s × R grid on the same
stored θ₀ and data (jobs 31338598, 31342619, 31338937). R and R_gap come from
the same 200 retrains per redraw, on the same domain sample as radius (c).
FO-CP under the 1-hour budget; reactor and WFP masters solve in seconds, so
the budget changes nothing there but the round cap. Read with
`frontier_f2.py` and `frontier_wfp.py` (rows `focp_gap`).

| | radius median | clean, s = 1 | truth, s = 1 | cost, s = 1 |
|---|---|---|---|---|
| reactor net, R | 4.2 | 0.98 | 0.97 | 4.7% |
| reactor net, R_gap | 2.5 | **0.87** | **0.74** | 2.5% |
| reactor ODE, R | 4.4 | 0.99 | 0.96 | 4.8% |
| reactor ODE, R_gap | 2.6 | 0.91 | **0.64** | 2.6% |
| WFP, R | 7.0 | 0.99 | 0.96 | 4.3% |
| WFP, R_gap | 3.8 | 0.93 | **0.63** | 2.1% |

(Reactor cost in % of the objective range over the nominal; WFP in % of the
nominal. Target 0.9.)

- **R_gap is too small for FO-CP here.** At its prescribed radius FO-CP
  misses the 0.9 target against the clean-label model on the reactor's net
  arm, and against the truth everywhere. R_gap is about 0.6 R, and FO-CP at
  R_gap lands where FO-CP at about 0.6 R does: the same cost-feasibility
  frontier, a smaller radius on it.
- **Why.** The gap argument needs the decision's slack to be at least
  R‖σ s(x*)‖. FO-CP only embeds cuts, and the first-order check (2026-12-01)
  found the slack below R‖σ s‖ on about a third of binding limits. The plain
  radius is a sup over the whole domain, which over-sizes it and masks the
  shortfall. On the grid and pricing R_gap held (1.00 truth when converged),
  so the failure depends on the instance.
- **Reproducibility.** Recomputing W with the committed seeds reproduces the
  committed draws exactly on 10 and 8 of 100 reactor redraws and 38 of 98 on
  WFP. R's median agrees (net 4.21 vs 4.18; ODE 4.37 vs 4.44), so retrains
  diverge across nodes, as documented, and the radius is reproducible in
  distribution only.
- **Decided (JS, 2026-12-02):** plain radius (c) stays FO-CP's prescribed
  radius, reported with an a posteriori check at x*. R_gap goes into the
  paper only as a counterexample. A gap-aware radius would need the slack
  condition enforced (a margin, which FO-CP deliberately does not add).

## 2026-12-02: Decisions on the radius and compute budget; FO-CP's cut networks cannot be linearized on pricing

**Decisions (JS).** (1) The gap-aware radius R_gap is FO-CP's prescribed
radius everywhere; the reactor and WFP will be rerun with it. (2) Every method
gets the same wall-clock budget per decision: 1 hour on 6 cores. Before,
each MIP had 300 s (the wrapper 3,600 s), Gurobi ran on 1 thread, and FO-CP
stopped at 20 rounds. That was unfair to FO-CP, which solves many masters,
and to C-MICL.

**Where FO-CP's time goes (pricing at R_gap, 100 redraws).** Masters take 80%
(1.15 h median), separation 20%. Master time by round: 1, 23, 61, 120, 226 s,
then the full 300 s from round 6 on. Rounds per decision: grid 3 (max 7);
pricing 14 when it converges at R_gap, and the 20-round cap stops 43% of runs.

**New FO-CP loop under the budget** (`probe_multi.py --budget 3600
--inter-limit 60`). Masters before convergence only supply a point to
separate at, so they stop at 60 s with their incumbent. When separation
finds no violation at an incumbent not proved optimal, that master is
solved again with the rest of the budget; separation at its answer either
certifies it or adds cuts. No round cap. The guarantee is unchanged:
feasibility from separation at the final decision, optimality from the
final master. Pilot running on pricing redraws 0 to 19 (job 31337568), then
the same budget with full masters (31337570) to isolate the 60 s rule.

**Can the master hold cheaper, linearized cuts? No, not on pricing.** Idea:
replace each cut network by its first-order expansion around the fitted
network θ₀, a tangent network that reuses θ₀'s binaries, so cuts add no
binaries. Checked offline on the saved cuts (jobs 31337674, 31337874; 20
redraws, FO-CP at R_gap, 2,000 domain points):

| | pricing (829 cuts) | grid (120 cuts) |
|---|---|---|
| weights moved, ‖θ_k − θ₀‖ / ‖θ₀‖ | 0.30 | 0.055 |
| hidden units that switch on/off | 4.7% | 0.7% |
| share of the change missed, in the weights | 2.4 (worse than none) | 0.25 |
| same, in the labels (implicit gradient) | 0.69 | 0.20 |
| excluded points the linear cut also excludes (labels) | 0.50 | 0.84 |
| cuts per output; pairwise correlation | 10; 0.35 | 2; 0.94 |

- On pricing, retraining is far from linear in either the weights or the
  labels, so linearized cuts would cycle. On the grid they work, but the
  grid only needs 3 rounds.
- Merging similar cuts would not help either: pricing's cuts for one output
  are weakly correlated (6 components for 90% of the variation across 10
  cuts). By construction each new cut is violated where all earlier ones
  hold.
- **This bears on the guarantee.** On pricing a retrain's effect is far from
  its first-order approximation in the labels. The open first-order step in
  FO-CP's guarantee (the radius argument reads the cuts as h0 + R‖σ s‖ ≤ b)
  is weakest exactly there. Grid: within 20%.

## 2026-12-02: Pricing with the MIP start on 100 redraws: FO-CP is certified but the dearest method; the grid is unchanged

**Runs.** FO-CP at s × R_gap, s ∈ {0.5, 0.75, 1, 1.5}, with the MIP start,
on all 100 pricing redraws (jobs 31284272/31284273; all 100 at every
scale). The grid was
rerun the same way (job 31314381) for consistency. Baselines and models are
as in the pricing entry below; FO-CP decisions that did not converge in 20
rounds are uncertified and counted separately.

**Grid with the start:** identical to before at every scale (R_gap: 1.00
joint truth at 6.75%; 0.75 × R_gap: 0.98 at 4.8%). Masters always solved;
the start only shortened some loops. The frontier is unchanged (FO-CP
cheapest at 0.95 against the truth, 4.5%).

**Pricing** (joint truth over the four capacities; revenue lost vs the
nominal, by the truth):

| FO-CP with the start | prescribes | converges | joint truth, converged | revenue lost, converged | last master proved optimal | hours, median |
|---|---|---|---|---|---|---|
| 0.5 × R_gap | 100 / 100 | 98 | 0.83 | 15.4% | 0.55 | 0.2 |
| 0.75 × R_gap | 100 / 100 | 83 | 0.98 | 28.4% | 0.17 | 0.8 |
| **R_gap (as prescribed)** | 92 / 100 | **57** | **1.00** | **39.8%** | 0.03 | 1.4 |
| 1.5 × R_gap | 61 / 100 | 24 | 1.00 | 53.4% | 0.00 | 1.6 |

At equal feasibility against the truth (interpolated; FO-CP over its
prescribed runs):

| level | margin | conformal two-sided | wrapper (P = 20) | conformal one-sided | FO-CP | C-MICL |
|---|---|---|---|---|---|---|
| 0.9 | **14.5%** | 16.8% | 19.8% | 24.7% | 24.0% | 37.6% |
| 0.95 | **19.2%** | 24.2% | 24.6% | 34.5% | 29.9% | 44.6% |

- **FO-CP's guarantee holds on pricing.** Every converged decision at
  R_gap meets all four capacities against the truth (and the clean-label
  model). At its nominal level it reaches 1.00 against a 0.9 target.
- **But it is the dearest method except C-MICL.** At equal feasibility it
  costs 5 to 10 points more than the margin, and its as-prescribed point
  gives up 40% of revenue. Two causes, which these runs cannot separate:
  - **Conservatism.** The radius is a sup over the whole price box, joint
    over four outputs, and retraining these (16, 16) networks on a
    relabeled Poisson history moves them by 2 to 5 σ.
  - **Unsolved masters.** At R_gap only 3% of last masters are proved
    optimal at 300 s, so FO-CP's decisions are incumbents and its cost
    includes their optimality gap. FO-CP fails the time-limit rule on
    pricing at every scale, as do the wrapper and C-MICL.
- **Convergence falls with the radius**: 98% of loops converge at
  0.5 × R_gap, 83% at 0.75 and 57% at R_gap. Without convergence the
  decision is not certified.
- **Reading for the paper.** The grid is FO-CP's favourable case:
  homoscedastic noise, near-linear surrogates, small masters. FO-CP is
  certified there at the cheapest nominal-level cost and on the frontier.
  Pricing is the unfavourable case: heteroscedastic counts, curved demand,
  sensitive networks, large masters. FO-CP stays certified but is expensive
  and slow, and a tuned margin wins. Reporting both is honest and shows
  where the method's cost comes from.
- **Not done:** separating conservatism from master suboptimality, e.g.
  with a 1,200 s master limit on 20 redraws. Worth it only if pricing stays
  in the paper as more than the unfavourable case.

## 2026-12-01: A MIP start makes FO-CP prescribe on every pricing redraw; a cut pool does not help

**Problem** (pricing entry below). With FO-CP at R_gap, 41% of pricing runs
ended with a master that had no feasible point after 300 s. Each round
embeds one more (16, 16) network per violated output.

**Three variants, on pricing redraws 0 to 19** (argmin models, R_gap,
FO-CP at 0.75 and 1 × R_gap):
- **Cut pool** (`--cut-keep 2`). Each master holds per output only the 2
  cuts with least slack at the last x, plus the new ones. Pooled cuts are
  rechecked at every x by evaluating the networks, and reactivated if
  violated.
- **MIP start** (`--mip-start`). Before each master, the decisions in hand
  (the margin solutions and earlier FO-CP iterates) are checked against
  every nominal constraint and cut. The best one by the model objective is
  given to Gurobi as a start, so every master has an incumbent.
- **Both.**

Jobs: pool alone 31205354 (cancelled after 2 h: it kept reactivating cuts,
masters stayed at 300 s; 3 of 20 finished), pool + start 31211830, start
alone 31211831 (all 20 redraws, both scales).

| FO-CP at 0.75 × R_gap | prescribes | converges in 20 rounds | joint truth when converged | revenue lost when converged | masters proved optimal | hours, median |
|---|---|---|---|---|---|---|
| original | 10 / 20 | 8 | 1.00 | 24% | 0.41 | 1.0 |
| pool + start | 20 / 20 | 14 | 1.00 | 29% | 0.49 | 1.9 |
| **start alone** | **20 / 20** | **17** | 1.00 | 34% | 0.37 | 1.2 |

At 1 × R_gap: original 3 of 20 converge (prescribes 3); pool + start 8 (18);
start alone 12 (18). Converged decisions meet every limit in every variant. Margins on the same redraws: 1 / 1.5 / 2 σ give 0.90 / 0.95 /
1.00 truth at 11.7 / 22.3 / 34.6%.

- **The MIP start is the fix for "no decision."** No master ends without an
  incumbent, so FO-CP returns a decision on every redraw. Converged
  decisions meet every limit (1.00 truth, 1.00 clean).
- **The pool adds little and doubles the time.** As x moves, dropped cuts
  become violated again, so masters still carry 3 to 7 cuts per output.
  Adopted: the MIP start alone, which is simpler and faster.
- **Remaining limits.**
  - 20 to 30% of loops have not converged after 20 rounds. Their last x
    violates the newest cuts, so those decisions are reported as
    uncertified (`converged` false).
  - Masters are still mostly not proved optimal at 300 s, so pricing's FO-CP
    fails the time-limit rule. Costs include the incumbents' optimality
    gap.
- **What pricing says about FO-CP.** Certified FO-CP lands at 1.00 truth for
  about 30 to 34% of revenue; the margin reaches 0.95 at 22% and 1.00 at
  35%. On pricing FO-CP over-delivers and is not cheaper than a tuned
  margin. Its value there is that it needs no tuning. The grid is the
  opposite case.
- **Next.** The full pricing rerun with the MIP start at 0.5 / 0.75 / 1 /
  1.5 × R_gap (rows `focp_gaps`), for the frontier. Then the grid with the
  start for consistency (it never lacked an incumbent, so no change is
  expected), then the reactor and WFP at R_gap.

## 2026-12-01: FO-CP's certified slack is about R‖σ s‖, but up to 25 to 30% short on a third of binding limits

**Question.** FO-CP adds no margin; its master is the nominal constraints
plus the cut networks. Radius (c)'s argument, plain or gap-aware, reads the
certificate at the decision x* to first order: the slack g(x*) = b − h0(x*)
(sense-signed) is at least R‖σ s(x*)‖. Does that hold at the decisions FO-CP
actually returns?

**Check** (`probe_multi.py --stage firstorder`, job 31205456; read-only).
At every prescribed FO-CP decision, per output: ‖σ s(x*)‖ at θ₀, the slack
ratio g / (R‖σ s‖), and the a posteriori attack's retrained worst change
over R‖σ s‖. Grid: redraws 20 to 99, 2,240 (decision, output) pairs, nearly
all binding. Pricing: redraws 22 to 99, where FO-CP prescribed.

| | slack / R‖σ s‖, median | share below 1 | 5th percentile | attack's worst / R‖σ s‖, median (5th to 95th) |
|---|---|---|---|---|
| grid, FO-CP at R_gap | 1.04 | 0.35 | 0.76 | 0.98 (0.71 to 1.31) |
| grid, FO-CP at 0.5 / 1.5 × R_gap | 1.03 / 1.03 | 0.44 / 0.28 | 0.68 / 0.85 | 0.93 / 1.00 |
| grid, FO-CP at R | 1.04 | 0.30 | 0.84 | 1.01 |
| pricing, at R_gap, binding outputs (56) | 1.00 | 0.46 | | 0.97 |

- **On the median, the first-order reading is right.** The cuts leave a
  slack of almost exactly R‖σ s(x*)‖ at binding limits, and the retrained
  worst case in the ball matches the linear one.
- **It is not uniform.** On a third of the grid's binding limits, the cuts
  certify less slack than R‖σ s‖, by up to 25 to 30% (5th percentile 0.70
  to 0.76). There, retraining responds less than linearly to the worst
  relabeling, so the retrained cut binds with less slack. The attack is a
  local ascent, so its "worst" is a lower bound; but FO-CP's own slack
  agrees with it.
- **What it means for the guarantee.** Radius (c), plain or gap-aware, is
  calibrated in units of ‖σ s‖. FO-CP's certificate is in units of the
  retrained worst case, and those differ pointwise by about ±30%. The step
  "x* is FO-CP-feasible, so g(x*) ≥ R‖σ s(x*)‖" holds on average, not
  surely; it is the open item in FO-CP's guarantee, now measured. It did not
  show up in feasibility (grid 1.00 against the 0.9 target): the radius's
  other conservatism (a sup over the domain, joint over the outputs)
  absorbs it.
- **Options, for JS.**
  1. State the guarantee to first order and report this check beside it.
  2. Close the step a posteriori. At the returned x*, estimate the level
     directly: refit on the radius draws and count how often the retrained
     change at x* exceeds the slack g(x*). This is a pointwise bootstrap
     level at the decision, about 200 retrains per redraw (minutes). It
     measures the guarantee FO-CP actually delivered, in the certificate's
     own units.
  3. Inflate R by the worst observed ratio (about 1.3). That is crude.

  I recommend 2 as a report beside every FO-CP decision, with 1 as the
  stated theorem.

**Cut pool on the grid** (job 31205355, redraws 0 to 19, K = 2 active cuts
per output): nothing changes. Feasibility is 0.95 / 1.00 at 0.75 / 1 ×
R_gap, as without the pool, and cost 5.04 / 7.23% against 5.06 / 7.19%.
Every returned x satisfies every cut. On pricing it is still running (job
31205354).

## 2026-12-01: SS2 dropped (JS)

After the certified-fallback pilot (entry 2026-11-30 below), JS dropped SS2.
At ε = 0.1, FO-CP abstains on every cohort. The fallback certifies only at
levels near 1, and the nominal already meets the limits on 11 of 12
cohorts. The multi-constraint examples are now the grid and pricing. SS2's
code (`probe_ss2.py`) and results stay in the repo.

## 2026-12-01: Pricing example on 100 redraws: the master problems, not the guarantee, stop FO-CP

**Data and design** (`probe_multi.py`; fit job 31139376, run 31147208; an
earlier run, 31141223, was cancelled, see below). Four products priced in
[2, 40]. The truth is multinomial logit with 100 customers per period.
History: 500 periods of random prices, sales ~ Poisson(d_j(p)), so the
noise is heteroscedastic counts with sd sqrt(d). Learned constraints: demand
d_j ≤ C_j (capacity, 0.8 × the demand at the unconstrained optimum, so all
four bind). The objective is a network fitted once per redraw to the
observed revenue and used by every method; decisions are judged by the
true MNL revenue. 100 redraws.
- **Models** (screen + argmin CV): d0 (16, 16) α = 0.3, d1 (16, 16) α = 1,
  d2 (16, 16) α = 0.3, d3 (20, 10) α = 0.3, revenue (16, 16) α = 1. The
  (32, 32) network failed the screen (60 s). CV differences between
  (10, 5), (16, 16) and (20, 10) are within one standard error for d0, d1
  and d3.
- **FO-CP**: as on the grid, with the known per-row σ = sqrt(d_j(p_i)) and
  relabelings kept ≥ 0.
- **Radius.** The plain radius (c) has median 15.3 (8.9 to 38.1). Its max
  sits where a product's demand is near 0, far below capacity, where
  ‖σ s(x)‖ is small. The gap-aware radius (grid entry) has median 5.8
  (3.7 to 12.8). The first run used s × R; its masters hit 300 s by the
  sixth round at a 40% revenue loss, so it was cancelled and rerun at
  s × R_gap only.

**Results** (joint over the four capacities; revenue lost vs the nominal,
by the truth; feasibility over the runs that prescribe):

| method | prescribes | joint truth | joint clean | revenue lost | proved optimal |
|---|---|---|---|---|---|
| nominal | 1.00 | 0.01 | 0.06 | 0 | 1.00 |
| FO-CP at 0.75 / 1 / 1.5 × R_gap | **0.59 / 0.37 / 0.13** | 0.97 / 0.97 / 1.00 | 0.98 / 0.97 / 1.00 | 27 / 41 / 60% | 0.15 / 0.05 / 0 |
| margin 1 / 1.5 / 2 σ | 1.00 | 0.87 / 0.98 / 1.00 | 0.92 / 0.98 / 1.00 | 11.7 / 22.0 / 34.5% | 1.00 |
| conformal one-sided α = 0.1 (as prescribed) | 1.00 | 0.87 | 0.92 | 18.7% | 1.00 |
| conformal two-sided α = 0.1 / 0.2 | 1.00 | 1.00 / 0.93 | 0.99 / 0.93 | 41.1 / 17.5% | 1.00 |
| C-MICL two-sided α = 0.2 / 0.1 | 0.62 / 0.11 | 0.87 / 1.00 | | 34 / 52% | ≤ 0.08 |
| wrapper P = 20, a = 0 / 0.05 / 0.1 | 1.00 / 0.97 / 0.92 | 0.80 / 0.51 / 0.36 | 0.88 / 0.77 / 0.59 | 10.1 / 8.6 / 6.5% | 0.71 / 0.05 / 0.03 |
| wrapper P = 50, a = 0 (98 runs) | 0.85 | 0.99 | 1.00 | 28.2% | 0.00 |

- **FO-CP rarely prescribes, for a computational reason.** At 0.75 × R_gap,
  41 of 100 runs end with a master that found no feasible point in 300 s.
  None of them is an abstention (a proved-infeasible master). Each round
  adds a cut per violated output, and each cut embeds one more (16, 16)
  network, besides the revenue network. By round 6 to 7 the master holds
  12 to 16 extra networks, and the loop needs 12 rounds (median); only 49%
  converge in 20. When FO-CP does prescribe, the guarantee holds (0.97
  joint truth), but its revenue loss is inflated by masters that stopped
  at an incumbent (44 of 59; 10 of those also stopped at 20 rounds
  without converging).
- **Every method that embeds many networks fails the time-limit rule on
  pricing**: FO-CP, the wrapper and C-MICL. Only the margin and conformal,
  which embed one copy of each network, solve. On this instance the
  cheapest route to 0.9 against the truth is the margin, at 14.5%
  interpolated; conformal one-sided at its nominal α = 0.1 reaches 0.87.
- **Statistically, pricing is harder than the grid.** Retraining on a
  relabeled Poisson history moves these networks by several σ at the
  binding prices: the separation finds 2 to 5 σ violations in the first
  rounds even at R ≈ 4. The noise is heteroscedastic and the demand
  surface is curved, so a constant margin is not ideal either (1.5σ is
  needed for 0.98, at 22%).
- **Proposed fixes, for JS.**
  1. ~~A one-standard-error model choice~~: tried and NOT a fix. It picks
     the smallest network within one standard error of the best CV MSE:
     (10, 5) for d0, d1 and d3 (d2 stays (16, 16)), about halving each
     cut. Pilot: jobs 31172298/31172299, `--rule 1se`, 19 of 20 redraws,
     compared with the argmin run on the same redraws (FO-CP at 0.75 / 1 ×
     R_gap; margin 1 / 1.5 σ):

     | | argmin | one-SE |
     |---|---|---|
     | FO-CP prescribes | 10 / 3 of 19 | **15 / 12 of 19** |
     | FO-CP joint truth / clean | 1.00 / 1.00 | **0.93 / 1.00** |
     | FO-CP revenue lost | 28 / 44% | 35 / 48% |
     | R_gap median | 6.0 | 7.9 |
     | margin 1 / 1.5 σ, truth | 0.89 / 0.95 | **0.53 / 0.84** |
     | fit RMSE vs the clean demand | 2.06 | 2.24 |

     - The masters do solve more often, and FO-CP still meets its
       guarantee against the clean-label model (1.00).
     - But the smaller networks underfit the MNL demand, so every method
       loses truth feasibility. That is bias, which label-noise protection
       does not cover. Their radius is also larger, so FO-CP costs more.
  2. A longer master limit (1,200 s), at about 4× the compute.
  3. Smaller masters (dropping cuts that have been slack for several
     rounds): an implementation change to FO-CP. This is the most
     promising, since the argmin models keep FO-CP at 1.00 truth whenever
     it prescribes.
- **The wrapper (3,600 s limit) also fails the time rule.** P = 20 at a = 0
  is proved optimal on 71% of runs, and every other setting on 5% or
  fewer. P = 50 at a = 0 never is (0.99 truth when it prescribes, 85% of
  runs, at 28%).
- **At equal feasibility against the truth** (interpolated; FO-CP over the
  runs where it prescribes, so flattered):
  - At 0.9: the margin 14.5%, two-sided conformal 16.8%, the wrapper
    19.7%, one-sided conformal 24.7%, FO-CP ≤ 26.8%, C-MICL 37.6%.
  - At 0.95: the margin 19.2%, two-sided conformal 24.2%, the wrapper
    24.5%, FO-CP ≤ 26.8%.
  - The margin is cheapest at every level, and it is also the only method
    besides conformal that passes the time rule. Seven redraws also carry
    a `focp` row at 0.5 × R from the cancelled first run (31141223); it is
    not a setting.

## 2026-12-01: Grid example on 100 redraws: FO-CP as prescribed reaches 1.00 at 6.7%; a gap-aware radius halves its cost

**Data and design** (`probe_multi.py`; fit job 31135438, run 31135495, gap
radius 31155758, gap FO-CP 31164129). Two-period EV / PV dispatch on the
33-bus feeder (see the go / no-go entry below). Four learned voltage limits
(midday v14, v30 ≤ 1.05; evening v17, v32 ≥ 0.95), each from 300 operating
points with Gaussian noise of sd 0.005 pu. Exact AC power flow is the truth;
the objective (1 per MWh charged, 0.6 per MWh of PV) is known. 100 noise
redraws; standard errors are by redraw.
- **Models**, one network per output, by the nominal MIO screen (every
  architecture solves in under 6 s) and argmin 5-fold CV on a pilot draw:
  v14 (16, 16) α = 1, v30 (10, 5) α = 3, v17 (10, 5) α = 1, v32 (32, 32)
  α = 3. CV MSE sits at the noise floor (2.5·10⁻⁵) for every architecture,
  all within one standard error.
- **FO-CP**: θ₀ polished; one set per output with the known σ; radius (c)
  joint over the four outputs on 5,000 points of the decision set, 200
  draws, ε = 0.1; a cut per violated output; cuts 0.05 σ inside.
- **New: a gap-aware radius (c)** (proposed for JS; plan, Handoff). FO-CP
  adds no margin; its master is the nominal constraints plus the cuts. To
  first order, the cuts enforce h0(x) + R‖σ s(x)‖ ≤ b, which is the reading
  radius (c)'s argument already rests on. Given it, a draw can cause a
  violation at x only if its adverse retrained change exceeds the slack
  g(x) = b − h0(x) (sense-signed). So
  P(violation at x*) ≤ P(W_gap ≥ R), with W_gap = max over {change > g ≥ 0}
  of g / ‖σ s‖. This is radius (c)'s own argument, and W_gap ≤ W on every
  draw. It was found on pricing (next entry), where W's max sat at points
  far from any limit.
- **Radii.** R has median 5.1 (4.4 to 9.6; Bonferroni 5.8). R_gap has
  median 3.3 (2.9 to 4.5; per output 2.3 to 2.8).

**Results** (joint over the four limits; objective lost vs the nominal, by
the truth):

| method | joint truth | joint clean | objective lost |
|---|---|---|---|
| nominal | 0.02 | 0.06 | 0 |
| **FO-CP at R_gap (as prescribed, ε = 0.1)** | **1.00** | 1.00 | **6.7%** |
| FO-CP at 0.75 / 1.5 × R_gap | 0.98 / 1.00 | 0.98 / 1.00 | 4.8 / 11.4% |
| FO-CP at 0.5 / 0.75 / 1 × R | 0.99 / 1.00 / 1.00 | | 5.2 / 8.5 / 12.3% |
| margin 0.5 / 1 / 1.5 σ | 0.72 / 0.98 / 1.00 | 0.80 / 0.98 / 1.00 | 2.6 / 5.2 / 8.0% |
| split conformal one-sided, α = 0.1 (as prescribed) / 0.2 | 1.00 / 0.90 | 1.00 / 0.96 | 7.5 / 4.8% |
| split conformal two-sided, α = 0.1 / 0.5 | 1.00 / 0.83 | | 9.4 / 3.8% |
| wrapper P = 20, a = 0 / 0.05 / 0.1; P = 50, a = 0 | 0.94 / 0.87 / 0.74; 0.98 | 0.98 / 0.94 / 0.83; 1.00 | 4.7 / 3.4 / 2.8; 5.7% |
| C-MICL (either side) | prescribes only at α = 0.5 (52%), truth 0.17 to 0.19 | | |

- **FO-CP as prescribed meets every limit on all 100 redraws at 6.7%.**
  That is the cheapest of the methods run at their nominal level: one-sided
  conformal at α = 0.1 costs 7.5%, two-sided 9.4%, and C-MICL cannot
  prescribe. Its loop converges every time, in 3 rounds (median, 45 s).
- **The gap-aware radius cuts FO-CP's cost from 12.3% to 6.7%** at the same
  feasibility (1.00). The plain radius is set by points where the
  constraint is slack and cannot be violated.
- **At equal feasibility** (interpolated along each method's parameter;
  FO-CP along s × R_gap, s ∈ {0.5, 0.75, 1, 1.5}, with 0.5 × R_gap giving
  0.80 truth at 3.0%, job 31165372, 98 of 100 redraws):
  - Against the truth at 0.95: **FO-CP is cheapest at 4.5%**, then the
    margin 4.9%, the wrapper 5.0%, conformal 5.4 to 6.1%.
  - Against the truth at 0.9: the wrapper 4.0% and FO-CP 4.0% tie, then the
    margin 4.4%, conformal 4.7 to 4.8%.
  - Against the clean-label model at 0.9 / 0.95: FO-CP 3.1 / 4.2%, the
    wrapper 3.2 / 3.8%, the margin 4.1 / 4.8%.
  - FO-CP at the plain radius R is dearer (5.2%) at every level: its
    loosest point, 0.5 × R, already gives 0.99.
- **Why the margin is competitive here.** The grid's noise is homoscedastic
  and Gaussian, and the voltage surrogates are close to linear, so one
  constant margin fits every point about equally well. FO-CP matches the
  best margin without tuning it.
- **Time-limit rule.** Every setting passes except the wrapper at a = 0.3
  (0.93 proved optimal at 3,600 s) and C-MICL. C-MICL's (32, 32) width
  networks make its masters hit 300 s, and below α = 0.5 its quantile is
  infinite: the width net is ≤ 0 on some calibration points, as published.

## 2026-11-30: SS2's certified fallback certifies every cohort, but only at levels near 1

**Design** (job 31094168; redraw 0, cohorts 0 to 11, the redesigned SS2 of
the entry below: one polished fit per redraw, labels boxed in [0, 1]). Per
cohort, FO-CP descends a ladder of radii: the cohort's own radius (c) at
ε = 0.1 (5.7 to 6.9), then 4, 3, 2, 1.5, 1 and 0.5. It stops at the first
radius where the loop converges and prescribes. That rung's level is
ε̂(r) = P(W_c > r), read from the redraw's 200 stored draws of W_c (W_c is
the worst whitened retrained change over the cohort's slice, max over the
five outcomes).

**Results.**

| | cohorts | joint truth | joint clean | survival given up vs nominal |
|---|---|---|---|---|
| FO-CP at the cohort's own radius (ε = 0.1) | 0 of 12 prescribe | | | |
| FO-CP at r = 4 (ε̂ 0.54 to 0.73) | 0 of 12 | | | |
| certified fallback (first rung that prescribes) | 12 of 12 | 1.00 | 0.92 | 0.83 months |
| nominal | 12 of 12 | 0.92 | 1.00 | 0 |
| margin 0.25 / 0.5 / 1 median σ | 12 / 12 / 10 | 1.00 / 1.00 / 0.90 | 1.00 / 0.83 / 1.00 | 0.13 / 0.49 / 1.27 |
| wrapper, P = 20, a = 0.2 / 0.1 / 0 | 12 / 12 / 10 | 1.00 | 1.00 | 0.11 / 0.28 / 1.05 |
| split conformal, one-sided, α = 0.5 / 0.3 / 0.2 | 12 / 12 / 7 | 0.92 / 0.83 / 0.86 | | 0.04 / 0.77 / 1.22 |
| C-MICL (either side, any α) | 0 of 12 | | | |

- **The fallback certifies at r = 1 to 3, where ε̂ = 0.96 to 1.00.** The
  first rung that prescribes is r = 1 (2 cohorts), 1.5 (1), 2 (5) or 3 (4).
  A typical noise draw has W_c ≈ 4.5 (median; 1st percentile 2.5 to 3.0), so
  nearly every draw leaves these balls. The certificate's probability
  statement is vacuous on every cohort.
- **The nominal was already truth-feasible on 11 of 12 cohorts** (cohort 10
  violates GI). On this redraw SS2 has little selection effect to correct,
  and a 0.25σ margin or the wrapper at a = 0.2 reaches 1.00 at a sixth of
  the fallback's cost.
- **So SS2, joint over five outcomes at ε = 0.1, is the "no room for a
  label-noise guarantee" case.** FO-CP abstains at every meaningful level,
  and that abstention is the honest output; the fallback adds a decision
  but no usable guarantee. That supports moving the third example to the
  grid and pricing. SS2 can stay in the paper as the abstention example, or
  be dropped (JS's call). We spend no more compute on it until then.
- No cohort timed out (the longest took 4.1 h of its 6 h).

## 2026-11-30: Three new multi-constraint instances pass go / no-go (grid, pricing, recommendation)

JS asked for a new and practical multi-constraint example, from OR or ML but
not routing or the reactor, and chose to probe three
(`experiments/probe_newinst.py`). All three use one harness:
- each instance supplies a decision box, linear side constraints, the true
  output functions (so every decision is judged exactly), a noise model for
  the labels, and the learned limits;
- per noise redraw, one network per learned constraint is fitted to noisy
  labels ((16, 16), α = 1, not yet chosen by screen and CV);
- the nominal MIP and margins m × (each output's noise sd at its limit) are
  solved and judged against the truth; 20 redraws each.

**The instances.**
- **Grid** (after Panagi, Spanias & Aristidou 2026, who embed a ReLU voltage
  surrogate in a distribution-grid OPF without a guarantee). Two-period EV
  and PV dispatch on the Baran & Wu 33-bus feeder (data from pandapower's
  case file; the exact AC power flow, by backward-forward sweep, reproduces
  the textbook 0.9131 pu at bus 17). Substation at 1.03 pu.
  - Midday (35% load): EV charging ≤ 0.3 MW at buses 17, 32 and 28, and PV
    ≤ 3 MW at buses 14, 30 and 24.
  - Evening (50% load): EV charging ≤ 1.5 MW, with at most 1.5 MWh per bus.
  - Value: 1 per MWh charged, 0.6 per MWh of PV used.
  - Learned limits, from voltage measurements with noise sd 0.005 pu at 300
    operating points: midday v14, v30 ≤ 1.05 and evening v17, v32 ≥ 0.95. At
    the true optimum all four bind.
- **Pricing** (Ferreira, Lee & Simchi-Levi 2016; Ito & Fujimaki 2017). Four
  products priced in [2, 40]. Maximize learned revenue subject to learned
  demand ≤ capacity per product. Truth: multinomial logit, 100 customers per
  period. History: 500 periods with sales ~ Poisson (count noise,
  heteroscedastic). Capacity is 0.8 × the demand at the unconstrained
  optimum.
- **Recommendation feed** (learned from A/B tests). Shares of five content
  categories and an ad load ≤ 0.3. Maximize learned ad revenue subject to
  learned retention ≥ 0.70, complaint rate ≤ 0.04 and small-creator click
  share ≥ 0.40. Truth: a closed-form user-response model. History: 400
  experiments with 200 to 2,000 users each, outcomes binomial (as on SS2).

**Results** (joint truth feasibility; objective lost against the nominal,
by the truth):

| instance | nominal | binding at the nominal | margin 0.5σ | 1σ | 2σ |
|---|---|---|---|---|---|
| grid | **0.00** | 4 of 4, in 20/20 runs | 0.50 (2.6%) | 0.90 (5.3%) | 1.00 (10.8%) |
| pricing | **0.00** | 3 to 4 of 4, in 16/20 | 0.20 (4.1%) | 0.80 (12.3%) | 1.00 (35.5%) |
| recommendation | **0.10** | 3 of 3 in 11/20, 2 in 8/20 | 0.60 (7.1%) | 1.00 (15.9%) | 1.00 (36.9%) |

- **All three are GO.** The nominal almost never meets every limit; several
  constraints bind together; and unlike SS2 a margin of 1 to 2σ restores
  feasibility on every run, so there is headroom to price. The cost of a
  safe margin is large (11 to 37%), so a method that protects only where the
  model is unreliable has room to be cheaper.
- **Getting there took a few iterations** (superseded runs in
  `results/paper_a/prelim/superseded_newinst/`).
  - First grid design (one period): either one constraint bound (1,000
    nearly noise-free points; half a σ fixed it) or none (the EVs' load
    offset the PV).
  - First recommendation design: its complaint limit never bound, so it was
    tightened from 0.06 to 0.04.
- **Next:** choose one or two for the paper, then the networks by screen and
  CV, FO-CP with one set per constraint and a joint radius (the P3 and SS2
  machinery), and the baselines. The grid has the strongest link to recent
  work and the cleanest truth; pricing has the most OR history and
  SS2-like count noise.

## 2026-11-30: P3 dropped (JS wants a new practical instance); its 17 finished runs favour FO-CP

JS prefers a third multi-constraint example that is new and practical,
ideally an existing OR problem, over extending the reactor, so P3 was
cancelled (job 31094967). 17 of its 20 FO-CP runs had finished, and they are
the first evidence for FO-CP with several learned constraints where there is
headroom. Joint radius (c): 4.35 (Bonferroni 4.75).

| | joint truth | joint clean | cost vs nominal |
|---|---|---|---|
| nominal | 0.15 | 0.20 | 0 |
| FO-CP (17 runs) | **1.00** | 0.94 | **+6.7%** |
| margin 1σ / 1.5σ / 2σ | 0.75 / 0.90 / 1.00 | 0.90 / 1.00 / 1.00 | +6.9 / +11.5 / +21.9% |

- FO-CP reaches the truth level that the margin reaches only at 2σ, at a
  third of that margin's cost. It also beats the 1.5σ margin, which is
  still below 0.95.
- The machinery (one set per constraint, a joint radius, a cut per violated
  constraint, polished θ₀) carries over to whichever instance replaces P3.

## 2026-11-30: SS2 redesigned, saddle fix A passes on the reactor, and a multi-constraint reactor instance (P3) says GO

**Decisions (JS).**
- SS2 follows the protocol: per noise redraw, one set of fits prescribes
  for all 96 cohorts, with standard errors computed by redraw.
- The main radius is taken over the union of the cohorts' slices, with each
  cohort's own radius beside it.
- Saddle fix A: θ₀ is polished to a local minimum (`probe_focp.polish`).
- SS2 uses the certified fallback (below), and relabelings stay in [0, 1].
- JS also asked for a second multi-constraint problem that is not
  chemotherapy: P3, below.

**Fix A on the reactor** (paired with the s = 1 frontier runs, 20 redraws
per arm, jobs 31089947/31085480, GPU; `compare_f2_fast.py --new _pol_gpu`).
- Polishing barely moves θ₀ (training loss in the fourth digit; damping
  stays at 0.01 to 0.1 × tr/p).
- Radius (c) drops by about 9% (net 4.21 → 3.86; ODE 4.44 → 4.04), and cost
  by 0.4 to 0.5 points (sd 0.7 to 0.9).
- Feasibility is unchanged: clean 1.00 / 1.00; truth 1.00 → 0.95 on net and
  0.95 → 1.00 on ODE; the verdicts agree in 19 of 20 runs per arm.
- So the fix is safe where θ₀ was already near a minimum, and slightly less
  conservative.

**SS2 under the new design** (job 31091705; 200 draws, 59,520 slice points).

| redraw | R over the union (Bonferroni) | worst outcome | per-cohort R |
|---|---|---|---|
| 0 | 8.9 (9.8) | blood (32, 32), 8.7 | 5.4 to 6.9 |
| 1 | 14.6 (17.7) | constitutional (5), 14.3 | 7.0 to 11.4 |

- The union over 96 cohorts roughly doubles each outcome's typical
  per-cohort W, and the joint radius is still far above the reactor's 4.
- A one-round check at R ≈ 14 (before the [0, 1] box) pushed every
  outcome's worst prediction over its limit by 0.3 to 0.9.
- So SS2 at ε = 0.1, joint over five outcomes, has no room for a
  label-noise guarantee on most cohorts. This is the "Infeasibility on
  chemotherapy" situation the plan anticipated (C-MICL prescribed for 6%
  of cohorts on the real data).
- **Certified fallback** (plan, layer 2), running on redraw 0, cohorts 0 to
  11 (job 31094168). Per cohort, FO-CP descends a ladder of radii, starting
  at the cohort's own radius (ε = 0.1) and continuing at 4, 3, 2, 1.5, 1 and
  0.5. It stops at the first radius where it converges and prescribes, and
  reports that rung's level ε̂(r) = P(W_c > r) from the stored draws. With
  polished θ₀ and the [0, 1] box, cohort 11's first round at its own radius
  (5.8) violates by only 0.02 to 0.06.

**P3: the reactor with three learned constraints** (`probe_p3multi.py`;
data job 31094286, nominal job 31094467).
- **Constraints**, all from the same ODE integration (exact truth): benzene
  ≥ 50 g/h (SS1's floor), ethane slip ≤ 0.055 mmol/h (a by-product cap) and
  H2 recovered through the membrane ≥ 0.62.
- **Where the limits sit:** at the medians of the benzene-feasible part of
  the domain, so 40% of that part stays feasible. Benzene and ethane
  correlate at 0.85 across the training designs, so the cap trades off
  directly against the floor.
- **Noise:** Gaussian at SS1's noise-to-spread ratio (σ = 2, 0.0029,
  0.023). One (32, 32) network per output (α = 1), on SS1's 1,000 designs
  and Ovalle et al.'s cost vectors; 20 runs.

| margin (× σ, every constraint) | feasible | joint truth | joint clean | benzene / ethane / H2 truth | cost |
|---|---|---|---|---|---|
| 0 (nominal) | 20/20 | 0.10 | 0.15 | 0.15 / 0.95 / 0.65 | 0 |
| 1 | 20/20 | 0.70 | 0.90 | 0.70 / 1.00 / 0.95 | +7.2% |
| 2 | 20/20 | 1.00 | 1.00 | all 1.00 | +22.0% |

- **GO.** The nominal fails jointly in 90% of runs, and two constraints
  bind in half of them (benzene with H2 recovery, or with ethane).
- Unlike SS2, there is headroom: every margin up to 2σ stays feasible on
  every run.
- The selection effect is stronger than on SS1 alone (benzene truth 0.15),
  because the extra constraints push the optimizer to where the benzene
  network is optimistic.
- Next: FO-CP with three sets and a joint radius on P3, on the reactor's
  machinery, plus the margin, conformal, C-MICL and wrapper baselines.

## 2026-11-30: SS2 pilot (partial): radius (c) inflates because some θ₀ are saddles

**Design.** I19's FO-CP on five SS2 cohorts (job 31077338; cohorts 0, 2
and 3 resumed as job 31082659 after a checkpoint bug): five sets with the
known binomial σ, one radius (c) joint over the outcomes (200 draws,
ε = 0.1), radius scales 1, 0.5 and 0.25. The models are chosen by CV per
outcome: DLT (5), blood (32, 32), constitutional (5), infection (20, 10),
GI (10, 5).

**What the pilot shows so far.**
- **The joint radius is 10 to 54** across cohorts (Bonferroni over the five
  outcomes: 13 to 68), against 4.3 on the reactor. Each time a single
  outcome drives it, and never the (5) networks: per outcome, DLT is 2.8 to
  4.9 and constitutional 3.1 to 4.1 (except cohort 1, at 23.6).
- At that radius FO-CP abstains after one round of cuts on cohorts 0, 3
  and 4 at s = 1 (and cohort 3 at s = 0.5). The worst relabelings push
  predicted rates past 1 (cohort 4: +6 over the limit), so the ellipsoid
  also needs the labels' bounds [0, 1].
- A margin of 1 median σ on every limit still prescribes on 4 of the 5
  cohorts; 1.5 median σ prescribes on none.

**Diagnosis** (cohort 4, infection, the (20, 10) network):
- **θ₀ is a saddle, not a minimum.** L-BFGS-B stops on a flat region with
  16 negative Hessian eigenvalues, the most negative −0.26 (trace/p 0.17).
- **Two consequences.** FO-CP's damping (2|λ_min|) becomes 3.1 × tr H/p and
  shrinks the linearized sensitivity ‖s(x)‖ about 3×. Retraining on
  perturbed labels slides off the saddle, so the retrained change in ĥ
  correlates only 0.5 to 0.67 with the linearized one and is 2 to 3 times
  larger.
- **Radius (c) divides the one by the other**, so W's median is 29 (90th
  percentile 44).
- On the reactor, the most negative eigenvalue at θ₀ is about −2·10⁻⁴
  (damping 0.01 to 0.07 × tr/p), so the problem is specific to SS2's larger
  networks fit to 320 rows.

**Two fixes, each tested on 20 draws of the same outcome and cohort:**

| θ₀ | most negative eigenvalue | W median (90th percentile) |
|---|---|---|
| stored ((20, 10), default stop) | −0.26 | 29.1 (43.8) |
| A: polished (ftol 10⁻¹⁶) and moved off the saddle along the negative direction | −0.0014 | 2.8 (3.5) |
| B: (5) network, default fit | 0.0 | 3.1 (3.9) |

Either fix brings W back to the reactor's scale. A changes the training map
(its stopping rule) for every instance; B is a one-standard-error CV rule
(the smallest network within 1 SE of the best), which picks (5) here (all
CV differences are within 1 SE). Design call for JS. The pilot's s = 0.5
and 0.25 runs and the baselines are still running.

## 2026-11-30: WFP after the dead-fit fixes: one frontier point changes hands

Redraw 91 was rerun through every stage with a live θ₀ (job 31076799). The
dead fit had been a constant 0.508, the new fit took 30 iterations, and the
radius is 6.0. On that redraw the nominal is now infeasible against the
truth (0.38) and FO-CP feasible (0.59). The wrapper's 39 dead bootstrap
networks were refit and its rows rerun (job 31077168). Redraw 66 at P = 20
and P = 50, a = 0, is now solved, so every wrapper setting is 100% optimal.

| | before | after |
|---|---|---|
| FO-CP s = 1 (clean / truth / cost) | 0.99 / 0.95 / 4.22% | 0.99 / 0.96 / 4.26% |
| FO-CP s = 0.75 | 0.97 / 0.81 / 3.1% | 0.97 / 0.82 / 3.1% |
| FO-CP s = 0.5 | 0.88 / 0.58 / 2.0% | 0.88 / 0.59 / 2.1% |
| FO-CP, estimated σ (OOF) | 1.00 / 0.99, +0.83 points | 1.00 / 1.00, +0.83 points |
| wrapper P = 20, a = 0 | 0.92 / 0.77 / 2.6% | 0.92 / 0.77 / 2.5% |
| wrapper P = 50, a = 0 | 0.97 / 0.89 / 3.1% | 0.97 / 0.89 / 3.0% |

Cost at equal feasibility, read with the oracle for every method
(`frontier_wfp.py`; before → after):

| level | FO-CP | margin | conformal (1- / 2-sided) | wrapper |
|---|---|---|---|---|
| clean 0.9 | 2.27 → **2.30%** | 2.28 → 2.35% | 2.59 / 2.56 → 2.52 / 2.49% | 2.49 → 2.41% |
| clean 0.95 | 2.85 → 2.88% | 3.09 → 3.32% | 3.36 / 3.51 → 3.30 / 3.44% | 2.92 → **2.83%** |
| truth 0.9 | 3.81 → **3.77%** | 3.86 → 3.87% | never | never |
| truth 0.95 | 4.22 → **4.18%** | 4.29 → 4.29% | never | never |

- **The fixes move nothing by more than a few hundredths in feasibility.**
  The one change in ranking: against the clean-label model at 0.95, the
  wrapper is now cheapest by 0.05 points, inside the standard errors (0.3 to
  0.5). WFP's message is unchanged: FO-CP is the cheapest against the truth
  and ties the hindsight margin, and the wrapper and margin need the oracle
  for their parameter while FO-CP's radius comes from the data. C-MICL
  never reaches 0.9 against either reference.
- The time-limit rule's verdict is unchanged (14 of 159 settings fail, all
  the reactor wrapper).

## 2026-11-30: A robust σ̂: the in-sample, df-corrected residual; and a dead θ₀ on WFP

**Design.** Four estimators of σ for recipe step 1, on the same labels and
folds for every redraw: 100 per reactor arm and 99 on WFP; one WFP redraw
was still running at the time of writing (job 31075980;
`experiments/probe_sigma_robust.py`).
- **pooled:** the current estimator, the pooled 5-fold out-of-fold RMSE with
  one cold fit per fold.
- **median:** the median over folds of each fold's RMSE.
- **best3:** pooled, with each fold the best of 3 cold fits by training loss.
- **df:** in-sample and degrees-of-freedom corrected on the stored θ₀,
  `‖ȳ − ĥ‖² / (n − tr S)`, with `S = ∂ĥ(X)/∂y` the implicit derivative
  FO-CP already computes. It needs no refits (about 15 s).

Ratio to the true σ, mean (range):

| | realized noise | pooled (current) | median | best3 | df |
|---|---|---|---|---|---|
| reactor, net | 1.00 (0.95–1.04) | 1.07 (1.02–1.13) | 1.07 (1.01–1.13) | 1.07 (1.02–1.12) | **0.99** (0.94–1.04) |
| reactor, ODE | 1.00 (0.95–1.04) | 1.10 (1.04–1.16) | 1.10 (1.03–1.18) | 1.10 (1.05–1.16) | **1.00** (0.94–1.06) |
| WFP | 1.00 (0.97–1.03) | 1.25 (1.15–**2.39**) | 1.21 (1.14–1.34) | 1.20 (1.15–1.24) | **1.09** median (1.03–1.35; one at 4.6) |

- **The out-of-fold estimators are biased upward by 7 to 25%.** Fitting on
  4/5 of the data adds the fit's own estimation error to the residual, and
  on the ODE arm and WFP the network's misfit as well. **The df-corrected
  in-sample estimator is unbiased on the reactor and 9% high on WFP**,
  where the (10, 5) network's misfit remains. Taking the median over folds,
  or the best of 3 fits, removes WFP's two failed folds but not the bias.
- **WFP's failed folds were dead networks:** a cold fit whose ReLUs are all
  inactive predicts a constant, at training loss 0.5. **So was the stored
  θ₀ of WFP redraw 91** (tr S = 1; the df outlier at 4.6). On that redraw
  every method embedded a constant 0.508 ≥ 0.5. Nominal and FO-CP picked
  the cheapest diet (truth −0.09), every margin was proved infeasible, and
  the clean-label judge was constant too. So one of WFP's 100 runs was a
  fitting failure, not a method failure. Fix: `MLPModel.cold_fit` now
  rejects a fit that is constant on the training rows and refits from the
  next seed. A fit that isn't dead is accepted on the first try, so every
  other stored fit is unchanged. Redraw 91 is being rerun through every WFP
  stage (job 31076799), with its old files in
  `results/paper_a/prelim/superseded_dead_theta0/`.
- **A scan of every stored network fit** (`experiments/check_dead_fits.py`,
  job 31076944) finds dead fits only among WFP's wrapper bootstrap networks.
  The bootstrap networks are fit on half samples with replacement, and 39 of
  6,930 are dead (10 of the 2,000 at P = 20), in 25 redraws. The reactor's
  4,800 fits and WFP's other fits (θ₀, clean, h80) have none. A dead
  bootstrap network is a constant. If that constant is ≥ 0.5 the model drops
  out of the vote; if it is < 0.5 the master at a = 0 is infeasible, which
  is probably W3's "redraw 66 infeasible at both P" (its model 4 is dead).
  The dead networks are refit with the guard and those redraws' wrapper rows
  rerun (job 31077168; `probe_wfp.py --stage wrapfix`, old files in
  `superseded_dead_theta0/`). W2/W3 numbers may move slightly.
- **Proposal: the df-corrected residual becomes recipe step 1, with best3
  as the cross-check.** It is deterministic, needs no refits, uses the same
  derivative as FO-CP's separation, and comes closest to the realized noise
  on every instance. Since its σ̂ is near the true σ, FO-CP with it should
  land near the true-σ runs rather than the +0.3 to +0.8 points of the
  out-of-fold σ̂. This is not yet rerun.

## 2026-11-30: JS confirms SS2; the time-limit rule applied to every result so far

**Decisions (JS).** SS2 is the third example on the proposed design (P2-net
GO). The time-limit rule (Q5): a setting enters a final table only where at
least 95% of its runs are proved optimal (or proved infeasible) at the stated
limit; incumbents of unfinished runs are counted separately. A robust σ̂ for
recipe step 1 is worth testing before the final runs.

**The rule on the existing results** (`experiments/q5_optimal.py`, read-only;
159 method × setting × instance rows). 14 fail, all of them the reactor
wrapper: every a > 0 at 120 s (30 to 92% optimal), and a ≥ 0.3 at 3,600 s
(84 to 94%).
- The wrapper's equal-feasibility points at 0.9 and 0.95 sit at a ≤ 0.1,
  which pass at 3,600 s, so W1's reading (cheapest where it reaches the
  level, a read with the oracle) is unchanged. Its loose end (a ≥ 0.3) drops
  out of the reactor tables.
- Everything else passes: FO-CP's master solves (98 to 100% of iterations,
  last master included), the margin, conformal and C-MICL rows (C-MICL at
  α = 0.02: 96 to 98%), and every WFP setting, including the wrapper at
  P = 50.

## 2026-11-30: Estimated σ on the reactor: 7 to 10% high, FO-CP keeps its target at +0.3 to +0.7 points

**Design.** Recipe step 1 on SS1: σ̂ from 5-fold out-of-fold residuals of the
same (32, 32) network (α = 1), then radius (c) and FO-CP's loop with σ̂ in
place of the true σ = 2. The data, stored θ₀, cost vector and judges are the
true-σ run's, so each redraw is a paired comparison (jobs 31014140 radius,
31014177/78 loops; 100 redraws per arm; cost in % of the cost vector's
objective range; `experiments/summarize_sigma_hat.py`).

| arm | σ̂ mean (range) | | clean | truth | cost |
|---|---|---|---|---|---|
| net | 2.15 (2.04 to 2.27) | true σ | 0.98 | 0.97 | 4.71% |
| | | σ̂ | 0.99 | 0.98 | 5.01% (paired +0.30) |
| ode | 2.21 (2.08 to 2.33) | true σ | 0.99 | 0.96 | 4.79% |
| | | σ̂ | 1.00 | 1.00 | 5.44% (paired +0.65) |

- **σ̂ overstates σ on every redraw**, by 7% when the truth is a network
  (estimation error of the 4/5-data fits only) and 10% against the ODE (plus
  the network's misfit). No estimate is wild: unlike WFP (two of 100
  doubled by a bad cold fold fit), the reactor's range is tight.
- **FO-CP keeps its target with σ̂ and gets dearer by 0.3 to 0.65 points**,
  with feasibility at least as high on both arms. With WFP (+0.83 points,
  0.99 against the truth), the cost of estimating σ is under one point on
  every instance so far. The as-prescribed FO-CP rows can use σ̂ as the
  headline and keep the known σ as a second row; the equal-feasibility
  frontier (oracle-read parameter) is unaffected.
- The overstatement is systematic, so a smaller radius quantile could
  recover part of the point, but that is tuning; the open items stay the
  robust σ̂ (WFP's failed folds) and T2 (the effect of σ̂ on the guarantee).

## 2026-11-30: WFP at equal feasibility: FO-CP cheapest by a hair; estimated σ makes it dearer

**FO-CP over a radius grid on WFP** (s ∈ {0.5, 0.75} × radius (c), job
31018854, on the stored θ₀ and radius; s = 1 is the base run). CV network
(10, 5), α = 3, 100 redraws, cost % of the run's nominal objective
(`experiments/frontier_wfp.py`).

| s | clean | truth | cost |
|---|---|---|---|
| 0.5 | 0.88 | 0.58 | 2.0% |
| 0.75 | 0.97 | 0.81 | 3.1% |
| 1 | 0.99 | 0.95 | 4.2% |

Cost at equal feasibility, every method's parameter read with the oracle:

| level | FO-CP | margin | conformal (1- / 2-sided) | C-MICL | wrapper |
|---|---|---|---|---|---|
| clean 0.9 | **2.27%** | 2.28% | 2.59 / 2.56% | never | 2.49% |
| clean 0.95 | **2.85%** | 3.09% | 3.36 / 3.51% | never | 2.92% |
| truth 0.9 | **3.81%** | 3.86% | never | never | never (P = 50, a = 0: 0.89 at 3.13%) |
| truth 0.95 | **4.22%** | 4.29% | never | never | never |

- **On WFP FO-CP is the cheapest at every level, but only just.** It ties the
  margin tuned in hindsight (within 0.01 to 0.25 points, cost standard errors
  0.3 to 0.5), and the wrapper stops short of 0.9 against the truth: with 50
  models it gets 0.89 at 3.13%, cheaper than FO-CP's 3.81% at 0.9, so a
  wrapper with more models would probably win there too. Read with the
  reactor (W1), the cost ranking is instance-dependent; what holds on both
  instances is that FO-CP reaches its target with no tuning.
- Split conformal and C-MICL never reach 0.9 against the truth on WFP.

**Estimated σ (recipe step 1) on WFP** (job 31014680; `summarize_sigma_hat.py`).
σ̂ from 5-fold out-of-fold residuals of the same network: median 0.061 against
the true 0.05 (the residuals include the (10, 5) network's misfit), and two
redraws (50, 91) at 0.12, where one fold's cold fit evidently landed in a poor
minimum.

| | clean | truth | cost |
|---|---|---|---|
| true σ | 0.99 | 0.95 | 4.22% |
| σ̂ | 1.00 | 0.99 | 5.04% (paired +0.83 points) |

- **Estimating σ makes FO-CP more conservative, not less safe**: σ̂
  overstates σ by about 22%, so feasibility rises to 0.99 against the truth
  and cost by 0.8 points. The comparison with conformal and C-MICL is now on
  equal terms on this point (all size their margins from residuals), and
  FO-CP keeps its target.
- **CV-based σ̂ is fragile to a bad cold fit**: two of 100 estimates doubled.
  A robust alternative (median over folds, or the in-sample residual with a
  degrees-of-freedom correction) is worth a look before the final runs.
- Reactor σ̂: see the entry above (jobs 31014177/78).

## 2026-11-29: Reactor wrapper at 3,600 s (W1): cheapest at equal feasibility, but needs the oracle

OptiCL's wrapper (P = 20 bootstrap networks, violation limit a) on F2's stored
bootstrap fits, 100 redraws per SS1 arm, 3,600 s limit with every incumbent
logged and judged (jobs 30996628 pilot, 31000623; `summarize_wrap.py`,
`frontier_f2.py`, `wrap_limits.py`). Cost as % of the objective range over
nominal.

| a | (ii) optimal / clean / truth / cost | (i) ODE optimal / clean / truth / cost | solve, median (ODE) |
|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.97 / 3.5% | 1.00 / 0.98 / 0.90 / 3.5% | 6 s |
| 0.05 | 1.00 / 0.95 / 0.94 / 2.8% | 1.00 / 0.98 / 0.89 / 2.9% | 35 s |
| 0.1 | 0.99 / 0.95 / 0.89 / 2.4% | 1.00 / 0.86 / 0.76 / 2.4% | 64 s |
| 0.2 | 0.97 / 0.87 / 0.79 / 1.9% | 0.97 / 0.82 / 0.65 / 2.0% | 202 s |
| 0.5 | 0.87 / 0.59 / 0.48 / 0.6% | 0.84 / 0.45 / 0.30 / 0.6% | 874 s |

Cost at equal feasibility (parameters read with the oracle for every method):

| level | FO-CP | margin | split conformal | C-MICL | wrapper |
|---|---|---|---|---|---|
| (ii) truth 0.9 | 3.6% | 4.1% | 4.2% | never | **2.5%** (a 0.09) |
| (ii) truth 0.95 | 4.4% | 4.5% | 4.7% | never | **3.0%** (a 0.03) |
| (i) truth 0.9 | 4.2% | 6.2% | 6.8% | never | **3.5%** (a 0) |
| (i) truth 0.95 | **4.7%** | 7.7% | 7.8% | never | never |
| (ii) clean 0.9 | 2.9% | 2.7% | 2.5% | never | **2.1%** |
| (i) clean 0.9 | 2.9% | 3.4% | 4.0% | never | **2.6%** |

- **The wrapper is the cheapest method wherever it reaches the level**, by 0.4
  to 1.4 points over FO-CP. It cannot reach 0.95 against the ODE truth with
  P = 20 (FO-CP can, at 4.7%). This revises H4 as written ("FO-CP cheapest
  at equal feasibility against the truth"): it held only among the margin,
  split conformal and C-MICL.
- **Its level depends on the instance, and its setting needs the oracle.**
  The a that reaches 0.9 against the truth is 0.09 on one arm and 0 on the
  other. At OptiCL's own WFP setting (a = 0) the wrapper delivers 0.97 / 0.90
  on the reactor but 0.77 on WFP (W2). FO-CP reaches at least its target on
  both instances (0.96 to 0.98 reactor, 0.95 WFP) from a radius computed
  from the data. So FO-CP's case is the guarantee without tuning, not cost.
- **Time limits bias feasibility upward (Q5).** At 120 s the incumbent of an
  unfinished solve is more conservative than the optimum: at a = 0.2 on the
  ODE arm truth feasibility is 0.77 at 120 s against 0.65 at optimality,
  with 45% of runs optimal. At 600 s at least 93% of runs are optimal for
  a ≤ 0.1, and at 3,600 s for a ≤ 0.2. Proposed rule for the final tables:
  report a setting only where at least 95% of runs are proved optimal, and
  give the limit; count incumbents of unfinished runs separately.
- The old 120 s rows understated the loose settings' savings and overstated
  their feasibility (a = 0.5: cost 4.7% at 120 s against 0.6% at optimality).

## 2026-11-29: WFP wrapper with 50 models (W3) nearly reaches 0.9 against the truth

OptiCL's wrapper at its strictest setting (a = 0, every model must hold) with
P = 50 bootstrap networks instead of 20 (the first 20 are W2's, reused), same
CV network ((10, 5), α = 3), master and 100 redraws (job 31014998).

| P (a = 0) | optimal | clean | truth | cost | solve, median (max) |
|---|---|---|---|---|---|
| 20 (W2) | 0.99 | 0.92 | 0.77 | 2.6% | 0.3 s (1) |
| 50 (W3) | 0.99 | 0.97 | 0.89 | 3.1% | 1.3 s (3) |

(Redraw 66 is infeasible at both P.)
- **The number of models is the wrapper's real conservatism knob above
  a = 0.** P = 50 lifts truth feasibility from 0.77 to 0.89, at 0.5 points
  more cost, still optimal in seconds.
- **At about 0.9 against the truth the wrapper is cheaper than the
  hindsight-tuned margin** (3.1% at 0.89 against 3.9% at 0.90). FO-CP has one
  WFP point, 0.95 at 4.2%, so the equal-feasibility comparison on WFP needs
  FO-CP over a radius grid (s < 1), as on the reactor. Neither the wrapper nor
  the margin has a rule for its setting: P and m were read with the oracle,
  while FO-CP's radius comes from the data.
- For the paper: the wrapper is a serious baseline on both instances once its
  P is varied, so the equal-feasibility tables should vary P as well as a.

## 2026-11-29: P2-net says GO for SS2 (proposed design, JS to confirm)

The go/no-go probe for the third example (`experiments/probe_p2net.py`, jobs
31014949 truth + 31014952 runs), under the proposed SS2 design: arm (ii),
truth = a (10, 5) network per toxicity outcome fitted to the raw rates of all
416 arms (α = 10 by 5-fold CV for every outcome; in-sample R² 0.37 to 0.57),
labels for the 320 training arms drawn as Binomial(Nᵢ, p*ₖ(xᵢ))/Nᵢ at the real
arm sizes (11 to 289 patients; label noise sd 0.04 to 0.07), limits at the
raw rate of the 0.6 percentile rank (DLT 0.37, blood 0.126, constitutional
0.084, infection 0.060, GI 0.120), the protocol's survival GBM as objective
and its decision space (at most 3 drugs, convex hull of training regimens).
Run r = noise redraw r with test cohort r, 96 runs; models (10, 5) at α = 10
(CV on a pilot draw), fitted cold to the noisy labels.

- **Nominally feasible: 87 of 96 cohorts (0.91).** The 9 others have no
  regimen under all five fitted limits.
- **Joint feasibility at the nominal decision: 0.77 against the truth, 0.80
  against the clean-label model.** By outcome against the truth: GI 0.84,
  blood 0.94, infection 0.97, constitutional 0.99, DLT 1.00. Both are below
  the 0.85 no-go line, so **GO**.
- **It is the reactor's selection effect, on several constraints.** At the
  violated outcome the fitted model sits a median 0.011 (truth) and 0.002
  (clean-label) below its limit: the optimizer picks regimens just under a
  limit, and the fit's error from label noise (RMSE 0.02 to 0.04 against the
  truth) carries the truth over it. Few constraints are within 10⁻³ of
  their limit (0.2 per run); most violations come from constraints within
  about 0.01.
- **Cheap**: a nominal solve takes about 4 s, so FO-CP with five sets over
  96 cohorts is affordable, especially on a GPU.
- **Caveats.** Proposed design, not yet confirmed by JS. α = 10 for every
  network, so both truth and model are smooth; the five outcomes get
  independent noise, though DLT is linked to the others in the real data
  (the protocol's label link), which SS2 ignores. Arm (i) (the judge
  ensemble as truth) not run.
- **Next (after JS confirms SS2):** I19, FO-CP with five sets and a joint
  radius (c), first on 5 runs for time and the fraction of cohorts still
  feasible under the radius.

## 2026-11-29: FO-CP on a GPU: a reactor run in under half a minute

The derivatives of each separation step (Hessian, eigendecomposition, mixed
derivative) moved to a GPU in float64; retraining stays on the CPU, where
L-BFGS-B's small latency-bound loss calls are as fast as on a GPU.

- **Benchmark (jobs 31004888-90):** derivatives 91× faster on an A100, 68×
  on an H100, 34× on an L40S than one CPU thread, equal to 4·10⁻¹⁵.
- **End to end (job 31008422):** F2's multistart loop on redraws 0 to 9 per
  SS1 arm, 6 workers sharing one L40S, paired with the CPU runs on the same
  θ₀, radius and cost vector. Loop median 0.4 min (max 1.9) against 2.2 to
  2.5 min for 6 CPU workers and 13 to 14 min for the original serial code.
  Rates unchanged (clean and truth 1.00 on both arms), verdicts agree in 20
  of 20, paired cost difference −0.02 and −0.05 points.
- So FO-CP's reactor run now takes about as long as C-MICL's 2 s fit plus a
  few master solves, not 23 minutes. This removes run time as an argument
  against FO-CP and makes the SS2 runs (five constraints × 96 cohorts) cheap.
- Needs a CUDA torch (`robcl_env`'s is CPU-only): the test venv
  `~/gpu_test/.venv` on the cluster mirrors `robcl_env`'s other versions.

## 2026-11-29: One-sided split conformal misses its target at the optimizer's decision

Split conformal and C-MICL with the signed score `ĥ − y` (only `ĥ ≥ b` binds;
JS's decision of 2026-11-29), on the stored fits, paired with the published
two-sided `|ĥ − y|` rows: reactor on F2's h80 and width net (jobs 31004868,
30532214; the two-sided q re-derived and asserted equal), WFP with both sides
on the same width net (job 31004797; the re-derived two-sided q matches the
stored rows to 7·10⁻¹⁵). 100 redraws each. `experiments/summarize_conf1.py`.

At the prescribed α = 0.1 (target 0.9), feasibility against the clean-label
model / the truth, and cost over nominal:

| | two-sided | one-sided |
|---|---|---|
| Split conformal, reactor network arm | 1.00 / 1.00, 6.3% | 0.99 / 0.94, 4.9% |
| Split conformal, reactor ODE arm | 0.99 / 0.89, 6.6% | 0.95 / 0.76, 5.0% |
| Split conformal, WFP | 0.91 / 0.74, 2.6% | **0.76 / 0.64**, 1.9% |
| C-MICL, reactor (both arms) | 0.72 to 0.75 / 0.67 to 0.72 | 0.71 to 0.75 / 0.61 to 0.65 |
| C-MICL, WFP | 0.76 / 0.67 | 0.71 / 0.61 |

- **Correctly specified, split conformal's guarantee does not survive
  optimization.** Its 1 − α is marginal coverage of a new label at a random
  input. The optimizer picks the input where `ĥ` is most optimistic, so at
  `x*` the one-sided version falls to 0.76 against the clean-label model on
  WFP and 0.76 against the truth on the reactor's ODE arm. The two-sided score
  met the target only because it doubles the tail (q 3.6 against 2.8 on the
  reactor, 0.100 against 0.077 on WFP). This is the selection effect Paper A
  is about, now shown on a method with a published guarantee. It supports
  the paper's case more than the two-sided rows did.
- **At equal feasibility nothing changes**: both versions are a constant
  margin on the same 80%-row model, so they trace one curve, which the
  margin row already stands for (decision of 2026-11-28).
- C-MICL stays below 0.8 against either reference at every α on both sides:
  its width saturates as before.
- Our two-sided rows were therefore conservative, as suspected in the deck
  review. The as-prescribed table should show the one-sided rows as the
  default, the two-sided beside them as Ovalle et al.'s published score.

## 2026-11-29: FO-CP speed-ups pass the paired check: loop 13 → 3 minutes

F2's multistart loop at s = 1 with S1 (six starts in parallel) and S2
(closed-form mixed derivative), 20 redraws per SS1 arm, against the frontier's
s = 1 runs on the same stored θ₀, radius and cost vector (job 30997446;
`experiments/compare_f2_fast.py`).

| Arm | clean | truth | cost | paired cost difference | loop, median (max) |
|---|---|---|---|---|---|
| (ii) network, stored → fast | 1.00 → 1.00 | 1.00 → 1.00 | 4.35% → 4.42% | +0.06 points (sd 0.28) | 13.8 (87) → 2.5 (28) min |
| (i) ODE, stored → fast | 1.00 → 1.00 | 0.95 → 1.00 | 4.62% → 4.63% | +0.00 points (sd 0.39) | 13.3 (35) → 2.9 (22) min |

- **The method's output is unchanged** within the run-to-run variation that
  chaotic retraining already causes across nodes: feasibility verdicts agree
  in 39 of 40 runs and the iteration counts are alike (6.2 / 5.8 → 6.5),
  though only 1 of 20 decisions is identical per arm. S2 is now the default.
- **FO-CP's run time on the reactor is now about 3 minutes per run** (median,
  6 cores), against 2 s for C-MICL and 6 s for the wrapper at a = 0. Still the
  slowest method, but no longer prohibitive, so Gauss-Newton directions and
  early-stopped separation are not needed.
- **Pairing caution found on the way.** The original `f2_*.json` runs of pilot
  redraws 0 to 9 and of requeued tasks used another θ₀ than the stored fits
  (nominal matches in only 6 and 11 of 20). The frontier's `_s1` runs match
  all 40. New FO-CP runs must pair with the `_s1` runs, not `f2_*.json`.

## 2026-11-29: WFP wrapper (W2): never reaches 0.9 against the truth

OptiCL's wrapper on its own instance, with the network FO-CP embeds ((10, 5),
α = 3, the screen + CV choice): P = 20 networks on bootstrap half samples,
same master as FO-CP, 100 redraws, 3,600 s limit (job 30996678;
`experiments/summarize_wrap.py`). Cost over each run's nominal, % of the
nominal objective.

| a | optimal | clean | truth | cost | solve, median (max) |
|---|---|---|---|---|---|
| 0 | 0.99 (1 proved infeasible) | 0.92 | 0.77 | 2.6% | 0.3 s (1.4) |
| 0.05 | 1.00 | 0.83 | 0.65 | 2.1% | 0.7 s (1.8) |
| 0.1 | 1.00 | 0.79 | 0.54 | 1.7% | 0.9 s (16) |
| 0.5 | 1.00 | 0.31 | 0.16 | 0.2% | 8 s (190) |

- **The reactor's ordering does not carry over.** On the reactor the wrapper
  at a = 0 is the cheapest method at 0.9 against the truth; on WFP even
  a = 0 stops at 0.77 against the truth (0.92 against the clean-label model,
  at 2.5% interpolated). FO-CP reaches 0.95 against the truth at 4.2%, and
  the hindsight-tuned margin reaches 0.9 at 3.9%. Bootstrap disagreement
  between 20 networks fitted to half samples is smaller than the label-noise
  error at the optimizer's chosen diet. At a = 0 the wrapper has no more
  conservative setting with P = 20, which is W3's question (more models)
  for both instances.
- Every solve is optimal well inside the limit, so W2 needs no limit
  decision. Redraw 66 at a = 0 is infeasible: no diet satisfies all 20
  networks.

## 2026-11-29: No lead model; deck review notes

- **Decision (JS):** no single lead model for the reactor. The RC is shown
  across model families affine in their labels (cubic ridge, trees, frozen
  network) and FO-CP across smooth models. Outline and plan updated.
- **Caveats surfaced in review.** The RC and FO-CP use the true σ (2 on the
  reactor, 0.05 on WFP); the recipe's step 1, σ from cross-validation
  residuals, is not implemented yet. Split conformal and C-MICL size their
  margins from residuals, so the comparison favours our methods on this point.
  On the trees, √(CV MSE) = 2.5-4.6 against the true σ = 2, so an estimated σ
  would also absorb part of the misfit (untested).
- **Tree truth gap, restated over well-solved settings.** Counting only
  settings solved in at least 90% of runs, the best truth feasibility any
  method reaches on the reactor trees is 0.96-0.97 (GBM, CV settings, margin
  10, 19-20%), 0.89 (RF honest, CV), 0.70-0.76 (RF standard, CV), 0.54-0.81
  (LinearDT) and 0.60-0.80 (Ovalle et al.'s settings), almost always with a
  large constant margin. So only GBM at the CV settings gets past 0.9 on fully
  solved runs; RF honest's 17-20% (entry below) relies on margins solved in
  53-89% of runs.
- **Wrapper's violation limit.** OptiCL (Maragno et al. 2025, Sec. 3.1 and
  4.4.1) has no default: on WFP it sweeps α ∈ {0, 0.1, 0.2, 0.5} and reports
  α = 0; on chemotherapy it uses 0.25. Our a = 0 is within their usage; the
  deck now shows a = 0.1 beside it (25-37% of runs at the time limit).
- **Conformal scores are two-sided; the reactor binds one side.** Split
  conformal and C-MICL take the quantile of |residual| (C-MICL's score,
  Ovalle et al. Sec. 4.1), but only ĥ − q·u ≥ 50 binds. Their proof (App. B.2)
  uses only the binding side, so a one-sided score keeps the ≥ 1 − α guarantee
  with a smaller margin (about 1.28 vs 1.645 residual s.d. if residuals are
  symmetric; the two-sided score guarantees only ≥ 1 − α on that side). Our
  split-conformal rate (0.99-1.00 vs clean, 6.3-6.6%) is therefore conservative.
  Next step (JS): one-sided split conformal as the default, one-sided C-MICL
  as a variant beside the published version. Caveat added to the deck.
- **The wrapper is the cheapest at 0.9 against the truth.** At a = 0 (a plain
  conjunction of 20 bootstrap networks, optimal in every run) it reaches 0.90
  against the ODE at 3.5% and 0.97 against the network truth at 3.5%, below
  FO-CP's equal-feasibility cost (4.2% / 3.6%). Its a > 0 sweep is unusable
  (19-62% of runs at the 120 s limit on the ODE arm). Next step (JS): rerun it
  with a longer limit and add it to the equal-feasibility comparison. The
  goal is stated as 0.9 against the truth (JS). The wrapper was never run on
  WFP (`probe_wfp.py` has nominal, margin, split conformal, C-MICL, RC and
  FO-CP), though WFP is OptiCL's own instance: added to next steps.
- **FO-CP's run time is separation.** Over 659 loop iterations (ODE arm):
  master median 0.7 s, separation median 141 s (98% of the loop). In a step,
  the Hessian (1,281 × 1,281) and its eigendecomposition take 7.8 s against
  0.65 s per retrain (laptop, one thread). A random start gives the worst
  relabeling in 58-61% of iterations, so dropping starts is not safe. Next
  step: Hessian-vector products with conjugate gradients, starts in parallel.
  The model stays the one CV picks; no smaller network for FO-CP's speed (JS).
- **Deck timing corrected**: slide 8 had mixed means (C-MICL, wrapper) with
  medians and included FO-CP's after-loop attack; medians (ODE): FO-CP loop
  16 min, C-MICL 2 s, wrapper 6 s (a = 0), 69 s (a = 0.1). WFP's FO-CP time
  also included the attack: loop only, median 131 s on (10, 5) and 4,497 s on
  (32, 32) (was 161 s and 5,047 s); 98 of 100 (10, 5) runs converge. C-MICL
  as prescribed on WFP (α = 0.1): 0.76 / 0.67 at 2.6%.

## Brief for DB (2026-11-29; kept current overnight, last update 2026-11-29 noon)

Deck: `research-updates/2026-11-29/` (robust-cl only).

**Method changes since the last meeting.** Surrogate hyperparameters are no longer
Ovalle et al.'s fixed points: 5-fold CV on a pilot noise draw over ranges that
cover Ovalle et al. and Maragno et al., restricted to sizes whose *nominal* MIO
solves in 60 s (the robust methods' solve times are results, not a filter). One
model per comparison, chosen before any robust method.

**Results.**
- Reactor network: CV keeps (32, 32), α = 1, so F2 stands (FO-CP cheapest at
  equal feasibility against the truth).
- WFP network: CV picks (10, 5), α = 3. FO-CP reaches 0.95 against the truth
  (target 0.9) at 4.2%, the cost of a margin tuned in hindsight to 0.9; no cost
  edge as on the reactor, but no oracle needed. 30x faster than (32, 32).
  C-MICL tops out at 0.70.
- Trees (RF, GBM, LinearDT): a float32 routing bug in our tree embedding voided
  the first runs; fixed and verified. At Ovalle et al.'s settings (final, both
  instances) the RC at R is feasible against the clean-label model in every run
  and costs about a hindsight-tuned margin at equal feasibility; against the
  truth 0.2 to 0.6 (reactor) and <= 0.2 (WFP), and no method reaches 0.9: the
  trees' error is bias, which no label-noise protection covers. No tree
  family fits the reactor to the noise level even after CV (MSE 6.3 to 21
  against σ² = 4). At the CV settings LinearDT (final, reactor) says the same.
  The RC on the CV-chosen reactor ensembles returns a solution in 0-5% (RF
  standard), 1-3% (RF honest) and 13-22% (GBM) of runs. GBM's and RF honest's
  truth gap is closeable: a constant margin reaches 0.9 against the truth at
  13-20% (Ovalle et al.'s settings: 2 of 8 cases, at 33-38%), against 1.3-6.8%
  for the clean-label model. RF standard's is not (margin 6: 0.69-0.70).

**Questions for DB.**
1. Trees as the "bias dominates" example (label-noise protection is not enough),
   or out of the paper? This bears on the bias margin B(x) (open since 11-16).
2. On WFP, FO-CP's case is "the guarantee without tuning", not "cheaper". Enough?
3. The RC over-covers (1.00 against a 0.9 target). Tighten the radius
   (it is a sup over cells), or report as the price of uniformity?
4. CV picks large ensembles (GBM 500 trees, RF 50 x depth 8) whose RC hits the
   time limit (solution found in 4 to 44% of WFP runs, 13-22% of reactor GBM
   runs, 1-3% of reactor RF honest runs, 0-5% of RF standard; the nominal passes
   the 60 s screen, reactor RF at 33-38 s median). Report as the RC's limit
   (current plan), bring size into the choice, or develop directed cuts (I6) for
   ensembles?
5. Runs that hit the time limit: today an incumbent counts as a solution and
   runs with none are dropped, with the solved fraction beside the rate. Count
   unsolved runs as infeasible, report only optimal runs, or raise the limit for
   the final experiments? (raised by JS, 2026-11-29)
6. A practitioner tunes on the labels they fit; we CV on a separate pilot draw.
   Should the guarantee cover selection on the same labels? (open since 11-28)

## 2026-11-28: Reactor trees at the CV settings (final)

Reactor SS1 (σ = 2, Ovalle et al.'s 100 costs, 100 redraws), surrogates at the
CV-chosen settings (LinearDT depth 2-4 with 2% leaves, RF 100 × depth 8, GBM
500 × depth 3). `experiments/summarize_trees.py`.

- **LinearDT (final).** The RC at R is feasible against the clean-label model in
  every run (standard and honest, both arms). Unlike at Ovalle et al.'s
  settings, the constant margin is the costlier one here (likely a more uneven
  ‖s(x)‖ across the CV-chosen trees' leaves; not checked): to reach 0.9 against the clean-label model the RC costs
  3.3-6.5% and the margin 3.8-9.2% (at Ovalle et al.'s settings the margin was
  0.2-0.6 points cheaper). Against the truth the RC at R reaches 0.24-0.35 and
  no method reaches 0.9 (C-MICL ≤ 0.44, conformal ≤ 0.36): the bias finding does
  not depend on the hyperparameters.
- **GBM and RF honest (final, 100 redraws; RF standard still running).** The
  RC at R returns a solution in only 13-22% of GBM runs and 1-3% of RF honest
  runs (120 s limit). The solved runs are clean-feasible and mostly
  truth-feasible, but they are a selected subset, so no feasibility or cost
  claim is made for the RC here (brief Q4).
- **RF standard (final, 2026-11-29).** The RC returns a solution in 0-5% of
  runs (none on the ODE arm, 3-5% on the network arm); the nominal itself takes
  33-38 s (median) and hits the 120 s limit in 2-5% of runs. Unlike GBM and RF
  honest, a constant margin does **not** close the truth gap: nominal truth
  feasibility 0.59-0.65, and a margin of 6 flow units (20-22% of the range)
  reaches only 0.69-0.70; the margin of 10 solves in 4-5% of runs. Split
  conformal 0.65-0.72 against the truth at 19-20%. Against the clean-label
  model the margin reaches 0.9 at 0.9-1.2%.
- **GBM's and RF honest's truth gap can be closed; RF standard's and Ovalle
  et al.'s mostly cannot.** Nominal truth feasibility is GBM 0.14-0.30 and RF honest 0.68-0.76
  (Ovalle et al.'s settings: 0.37-0.53). But a constant margin now reaches 0.9
  against the truth in every case: GBM at 13-16%, RF honest at 17-20%. At
  Ovalle et al.'s settings it reached 0.9 in 2 of 8 cases, at 33-38%. Against
  the clean-label model the margin needs only 1.3-6.8%. Conformal (α = 0.1)
  reaches 0.76-0.81 against the truth on GBM; C-MICL tops out at 0.64. So
  under CV the model error behaves more like a shift a margin can absorb, but
  absorbing it costs 2-10 times what label noise alone costs: the trees remain
  the example where label-noise protection is not enough.

Jobs: 30887157 (tasks 0-15 LinearDT, done; 16-47 RF/GBM: 20 tasks hit the 8 h
limit, resumed from their saved redraws as 30932641 with 12 h; all done
2026-11-29).

## 2026-11-28: WFP trees after the fix; the RC does not scale to the CV-chosen ensembles

WFP, 100 redraws (final). `experiments/summarize_trees.py --wfp`.

- **Bias dominates on WFP too.** Every tree family, both settings: the nominal
  diet costs 7 to 9% less than the true optimum and meets the true palatability
  3 to 9% of the time; nothing reaches 0.9 against the truth (RC ≤ 0.2). Against
  the clean-label model the RC and the margin reach 0.9 at 0.1 to 1.5%.
- **The RC is intractable on the CV-chosen ensembles.** GBM (500 trees × depth
  2-3) and RF (50 × depth 8) pass the nominal screen (nominal 1 to 7 s) but the
  RC's second-order cone over thousands of leaves hits the 120 s limit in 89 to
  100% of runs and returns a solution in only 4 to 44% (RF standard 11-13%,
  RF honest 29-34%, GBM honest 4-10%, GBM standard 24-44%), at poor
  incumbents (cost 6 to 98% over nominal; the margin reaches 0.9 against the
  clean-label model at 0.2 to 0.8%). At
  Ovalle et al.'s 15 trees the RC solves in about 4 s. This is the outcome the
  nominal-only screen allows (the model is chosen first; the robust method's
  tractability is a result) and is a real limit of the RC on large ensembles.
  LinearDT is unaffected (RC 0.1 to 0.4 s).

Jobs: WFP LinearDT 30890715 (Ovalle; rerun from scratch after the restore slip)
and 30887163 (CV); RF/GBM CV 30882218, 30882790 (final); RF/GBM at Ovalle's
settings 30855045 (unaffected by the routing bug).

## 2026-11-28: Reactor trees at Ovalle et al.'s settings, after the fix (final)

Reactor SS1 (σ = 2, their 100 costs, 100 redraws), RF / GBM (15 trees, depth 5) and
LinearDT (depth 5), standard and honest splits, arms ode and net. Cost as % of
the objective range. 0 self-violating rows (1,200 redraws). Jobs 30887155 +
30893723 (the redrawn chunks). `experiments/summarize_trees.py`.

| family | RC at R: clean / truth / cost | cost to 0.9 vs clean: RC / margin | truth, best of any method |
|---|---|---|---|
| RF | 1.00 / 0.53-0.58 / 1.9-4.3% | 0.6-1.7% / 0.7-1.2% | 0.6-0.75 (margins ≥ 6: 20-25%, few solve) |
| GBM | 1.00 / 0.55-0.62 / 2.4-4.2% | 1.3-2.2% / 1.0-2.0% | 0.74-0.81 (margin 6: 15-21%) |
| LinearDT | 1.00 / 0.22-0.34 / 4.4-6.4% | 2.1-3.2% / 1.6-2.5% | 0.5-0.6 (margin 6: 12-15%) |

- **Against the clean-label model** the RC at the theory radius is always
  feasible (it over-covers: a sup over cells), and at equal feasibility (0.9) it
  costs about what the hindsight-tuned margin does (RC cheaper on standard RF and
  GBM, the margin on honest splits and LinearDT).
- **Against the truth nothing reaches 0.9** except a margin of 6 on GBM's net arm
  at 33%. C-MICL (≤ 0.70) and split conformal (≤ 0.80, at 15-26%) neither.
  The trees' error at these settings is bias: protection against label noise
  fixes the 30 to 55% clean-label infeasibility of the nominal, not the truth's.
- This replaces the voided first-round numbers above; the qualitative reading
  (bias dominates) survives the fix, the "RC short of 0.9 on RF/GBM" does not.

## 2026-12-21: Paper A theory review

[Audit](paper_a_theory_audit.md) and manuscript updated. Added the Gaussian
selection example (19% vs 10% for two actions) and a proof for an isotropic
scale upper confidence bound with separate failure risk. Clarified singular
scale matrices, scenario ranks, joint reports and exact affine separation.
JS's independent checks remain open. No new network guarantees or runs.

**Later on 2026-12-21: Section 4 streamlined, novelty repositioned (no new runs).**
Methodology unchanged; the paper's claims are now scoped as the theory allows. For
networks, FO-CP's novelty is the label-space adversary reached only by retraining,
with an empirically evaluated radius; for affine models, the radius is calibrated to
the largest normalized error over the decision set, so it holds at the optimizer's
choice. The nearest precedents are now cited and distinguished: Carrizosa and
Navas-Orozco (EJOR 2026) refit GLMs under adversarial observation weights in a cutting
plane loop with an ambiguity set of user-chosen size; their EJCO 2026 paper embeds a
one-sided GLM confidence bound, the same form as our counterpart for least squares,
valid asymptotically at a fixed input; PROPLACE adds worst-case networks whose
parameters move in a box. Section 4 now reaches networks by p. 13 (was p. 13 of a
longer section, with the scale corollary and closed-form statements inline). The
manuscript is 29 pages excluding references. Details: `paper_plan.md`, "Section 4
streamlined".

**Later on 2026-12-21: separation audit submitted (job 33894740).** JS approved
Codex's audit of FO-CP's stopping decision. On networks, a reported decision has only
passed a local search, so the audit asks whether a stronger search finds a relabeling
inside the radius that pushes the retrained network past the limit. Design: the
reported decision of FO-CP as prescribed (radius (c), eps = 0.1, known sigma) on all
five settings, 25 redraws each picked by seed before any outcome, 31 starts at 50
steps (the method uses 6 at 20), no master solves, every hit confirmed by retraining.
The committed runs already hold a weaker version of this attack for three settings (5
starts, 20 steps): it pushes 11% of diet, 31% of grid and 45% of pricing decisions
past the limit, mostly by a few hundredths of a noise unit (largest 0.41 sigma diet,
4.1 sd grid, 0.68 sd pricing). Every flagged decision still meets the clean-label
constraint, and all but one the truth. The reported feasibility rates are judged
against the truth and do not change; the audit measures how far "passes separation"
is from the worst case. Details: `paper_plan.md`, "Codex review".

**2026-12-22: separation audit results (job 33894740); the separation's training map
differs from the paper's.** All 125 audits ran (25 reported decisions per setting).
Under the separation's own oracle, the stronger search (31 starts, 50 steps, steps down
to R/256) crosses the limit at 10 of 25 decisions on the reactor (ODE), 7 (network
truth), 9 on the diet, 16 on the grid and 17 on pricing. Most crossings are small
(median increase over the original round's worst 0.03 to 0.08 noise units; largest
violation 0.27 sigma reactor, 1.5 sigma diet, 0.62 sd grid, 0.53 sd pricing). But only
3 of the 59 hits survive retraining from theta0 at the same labels (reactor ODE k39,
k56; grid k91 v32). The reason: the ascent warm-starts each retraining at the previous
iterate's parameters (`probe_focp._ascend_start`), so its networks, and the protocol's
cuts, are the ends of a continuation path, not T_j(ybar + Delta) retrained from theta0
as Section 3.1 of the paper defines it. The radius, the clean-label model and the
fresh-retrain check all retrain from theta0. The path is also sensitive to rounding:
replaying the original zero start on another node fails to reproduce the original
round at 24 of 275 constraints, and at 5 decisions (reactor net k66, diet k51 and k68,
pricing k65 and k69) the replayed zero start alone crosses the limit. Truth judgments
are unaffected (they do not depend on the search); 3 of the 7 audited decisions that
fail the truth are among the hits. Open: which map the paper states, and whether to
audit the theta0 map directly. Summary: `results/paper_a/prelim/sepaudit_summary.json`.

**Later on 2026-12-22: second audit under the paper's training map submitted (job
34022290).** JS approved re-auditing the same 125 decisions with every trial of the
ascent retrained from theta0, the map the paper defines, so a hit is a violation of the
robust constraint as stated. Same starts plus the warm audit's hit, 50 steps, 8
halvings. A two-task smoke test (job 34020374) already finds violations at both
decisions it ran: reactor ODE k4 by 0.15 sigma, where the warm-started audit found none,
and diet k1 by 0.45 sigma. The full rate decides whether the paper describes the
continuation search and keeps the runs, or the separation switches to theta0 and the
network experiments are rerun.

**2026-12-23: under the paper's training map, a stronger search breaks the robust
constraint at 44% of reported decisions, by small amounts (job 34022290).** Ascent
retrained from theta0 at every trial (the map T of Section 3.1), 31 starts, 50 steps, at
FO-CP's reported decisions (radius (c), eps = 0.1): violations at 8 of 25 decisions on
the reactor (ODE), 11 (network truth), 8 on the diet, 20 on the grid and 8 on pricing.
Median violation 0.04 to 0.08 noise units; 15 of 125 decisions exceed 0.1 and 5 exceed
0.25 (largest 0.68 sigma reactor net, 0.59 sd grid, 0.45 sigma diet). Measured against
the protection the robust constraint bought (the nominal prediction's distance from the
limit), the violation is a median 3% of it (90th percentile 11%). Almost all hits come
from random starts; the zero (influence) start alone finds 11. The warm-started audit
found a similar rate (59 decisions; 37 in common), so the gap is the search's strength,
not the map: rerunning the protocol with theta0 retraining and the same search would
leave it. Truth judgments do not depend on the search; 3 of the 5 audited decisions that
fail the truth are among the hits. Summary: `sepaudit0_summary.json`.
