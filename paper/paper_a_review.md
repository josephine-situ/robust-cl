# Paper A submission review

Updated against commit 4aa9ccd7 on December 21, 2026. This review supersedes the initial recommendations on 6038271a. The [plan](paper_plan.md) and [outline](paper_outline.md) record adopted decisions. The [handover](../notes/paper_a_handover.md) lists outstanding work. The original implementation response is preserved below.

## Recommendation

Keep end-to-end neural networks at the center of the paper. Lead with the problem of choosing protection before ground truth is available. Explain how FO-CP searches for harmful label changes through retraining, why the affine theory motivates the radius, and what the experiments establish for networks. The two highest priorities before submission are a precise comparison with the nearest prior work and hand verification of the existing proofs. If there is budget for one new experiment, audit separation at returned network decisions.

### What the evidence supports

- **Networks.** At the prescribed 90% target, [observed truth feasibility](tables/prescribed.tex) among returned decisions was 94–100% across five settings. Diet achieved 94/100 with a 95% interval of 87–98%. Keep the denominator and abstentions visible. Fitted sensitivities, sampled lower bounds on scenario maxima and local separation prevent transferring the affine theorem to these runs. Passing separation means the search found no violating relabeling.
- **Affine models.** [Theorem 1](paper_a_guarantee.tex) protects the model trained on clean labels for any data-selected decision satisfying the robust constraint, with a valid simultaneous radius and noise-independent sensitivities. Fixed splits and frozen features must meet that independence condition. The result needs no correct specification of the physical response. A claim about physical feasibility still needs control of approximation error.
- **Cost.** Keep [equal feasibility](tables/equal.tex) descriptive. Every method uses truth for interpolation. The largest observed advantage of a competitor over FO-CP is 1.2 cost points on the network reactor at 95%. The paired bootstrap for these differences discarded draws where a comparison was undefined. Keep it out of the manuscript. Retain exact feasibility intervals, paired one-step results and calibration bands.
- **Separation.** The [one-step ablation](tables/onestep.tex) missed the target on both reactor arms and diet. On grid and pricing, one step saved 3.4 and 4.5 cost points with similar observed feasibility. The comparison changes starts and iterations together. Radius slack is a plausible explanation for the mixed results.

## Closest precedents and novelty

The counterfactual problem minimizes the cost of changing an input subject to a learned prediction threshold. It is a special case of the optimization problem here. Cite the two Carrizosa and Navas-Orozco papers together, and distinguish the following contributions.

| Work | What overlaps | What to distinguish |
|---|---|---|
| [EJOR, Robust counterfactual explanations in classification and regression](https://doi.org/10.1016/j.ejor.2026.02.033), §§4–6, Algorithms 1–2 | A mixed-integer master adds cuts from GLMs refitted under adversarial observation weights. The inner search uses Gaussian variable neighborhood search. | They maximize worst-case prediction under a cost budget and a specified distributional ambiguity budget. Exact robustness covers the selected solution within that set. Their heuristic search limits certification, and the budget carries no repeated-sampling clean-label risk level. |
| [EJCO, Building robust counterfactual explanations with statistical guarantees](https://doi.org/10.1016/j.ejco.2026.100135), §§2–5 | The GLM formulation embeds a one-sided confidence bound in a conic constraint. Equation (8) also proposes a bootstrap formulation for general models. | Proposition 1 gives an asymptotic test at a fixed input against a ground-truth GLM. The experiments and tractable derivation focus on GLMs. The paper does not develop adversarial end-to-end network retraining. |
| [Jiang et al., PROPLACE](https://proceedings.mlr.press/v222/jiang24a.html), Algorithm 1 | Iteratively adds adversarial neural networks to constrain a decision. | The adversary changes network parameters within prescribed bounds. FO-CP changes training labels and generates attainable networks through the training map. |

### What survives optimizer selection

In EJCO, Equation (17) bounds false rejection for each fixed input. Equation (22) chooses the input using the same fitted coefficients. Remarks 7–8 give a common parameter radius and an ellipsoid equivalent to the pointwise constraint. Those deterministic set comparisons do not establish simultaneous coverage. Describe the scope of the proof precisely. There is no need to challenge the fixed-input result or to attribute a statistical selection error to EJOR.

For ordinary least squares with known isotropic Gaussian noise, both margins reduce to a multiplier times the same prediction standard error. EJCO uses a one-sided normal quantile. Paper A calibrates the multiplier against the supremum of standardized errors over feasible decisions. On the simultaneous event, every robust-feasible decision passes the clean-label limit, including whichever decision the optimizer chooses. With abstention, this bounds the joint probability of returning a decision and violating. It does not give a conditional rate among returned decisions.

### Suggested text for Related Work

> Carrizosa and Navas-Orozco (EJOR, 2026) generate cuts from generalized linear models refitted under adversarial observation weights. Their companion study (EJCO, 2026) embeds a one-sided statistical test in the optimization. Proposition 1 controls the asymptotic error for a fixed input. Selecting the input with the fitted model requires additional justification. For models affine in their labels, we calibrate protection simultaneously over the decision set. For end-to-end networks, we search over label perturbations by differentiating through retraining and evaluate the resulting prescription empirically.

In “The parts of FO-CP”, acknowledge PROPLACE in one sentence. Replace the broad claim about combining components with the specific label-space search, calibration target and scope above. Avoid claiming priority for simultaneous inference, conic margins, cutting planes or refitting per se. Correct the Oztekin et al. description to [Dynamic Constraint Learning](https://arxiv.org/abs/2607.25719).

Keep the literature discussion compact. OptiCL, C-MICL and selected-risk calibration anchor the constraint-learning comparison. Zhou and Kumar are optional as a fixed-decision sensitivity analogy. [Tulabandhula and Rudin](https://arxiv.org/abs/1407.1097) are optional background on plausible model sets. Neither needs a dedicated paragraph or a benchmark. There is no numerical citation target.

## Highest-value new experiment

**Can a stronger search find violations at decisions that passed the original search?** The earlier F1 probe examined intermediate points. The one-step ablation changes the entire optimization trajectory. This audit isolates the stopping decision.

- Start with the prescribed 90% known-noise runs. Before observing outcomes, sample 25 redraws per setting with a recorded seed. Record abstentions separately and flag fallback decisions. Keep the original decision, data, training map, radius and tolerances fixed.
- Reproduce the original check first. Retain its best value for each constraint and add 30 independent random starts with a larger ascent budget. Change the relabeling search seeds only. Do not resolve the master. Record any reproduction failures separately.
- Count a decision once if any constraint crosses the original violation threshold. Report new violations over audited decisions, the median and maximum increase in worst prediction by constraint in its own units, and extra runtime. For a hit, save the relabeling and confirm it by retraining within the radius.
- Report clean-model and truth violations separately from search failures. Finding none in this sample gives evidence about this search budget only. If hits recur, evaluate whether adding the discovered cuts changes decisions before recommending more starts.

## Optional illustration of selection

If space permits, use this example near Theorem 1. It also illustrates the geometry of orthogonal sensitivities, so a separate geometry discussion is unnecessary.

Consider $K$ actions $x=t e_i$ with $t\ge 0$, cost $t$, and a required mean of at least 1. All true slopes equal 1. Suppose $\hat\beta_i=1+sZ_i$ for independent standard normal $Z_i$ and known $s>0$. Under pointwise protection, $t(\hat\beta_i-s z_{1-\alpha})\ge 1$. The optimizer picks the largest slope and abstains if all protected slopes are nonpositive. A returned decision violates exactly when $t<1$, equivalently $\max_i Z_i>z_{1-\alpha}$. Thus

$$
\Pr(\text{return and violate})=1-(1-\alpha)^K.
$$

Two alternatives at 10% nominal risk give 19% actual risk. The exact simultaneous multiplier is $\Phi^{-1}((1-\alpha)^{1/K})$. This example isolates selection in a Gaussian special case. It says nothing about the empirical failure rate of either published algorithm.

If a matching ridge run is inexpensive, show the pointwise normal multiplier alongside nominal, scenario and subspace radii in the e-companion. Use the exact fixed-design prediction-noise variance for the penalized fit. Label this an adaptation. Skip a full reimplementation of either GLM algorithm.

## Other work to defer unless inexpensive

### Unknown isotropic noise scale

Proposed corollary for fixed affine sensitivities and a single constraint. Let $0<\delta<\epsilon$. Assume a nonnegative upper bound $U$ satisfies $\Pr(U<\sigma)\leq\delta$. Use a nonnegative standardized radius $R$ valid at risk $\epsilon-\delta$ under the original uniform theorem. Require

$$
\hat f(x)+U R\|s(x)\|_2\leq b.
$$

On $U\geq\sigma$, every such decision satisfies the known-scale counterpart. A returned decision can violate the clean model only if the scale bound fails or the original uniform event fails. The union bound gives risk at most $\delta+(\epsilon-\delta)=\epsilon$, with no independence requirement between $U$ and the decision. With abstention this bounds the joint event of returning a decision and violating. Charge a shared scale failure once in a joint risk budget.

For a correctly specified fixed-design Gaussian linear model with ordinary least squares residual sum of squares RSS and positive residual degrees of freedom $\nu=n-\operatorname{rank}(X)$, take $U=\sqrt{\mathrm{RSS}/\chi^2_{\nu,\delta}}$ using the lower-tail quantile. This example does not establish coverage for the network's out-of-fold residual estimator. Include the corollary only if that distinction stays clear.

### Sensitivity and localization

First check whether existing radius sweeps reproduce a scale change of 0.75, 0.9, 1, 1.1 or 1.25. Verify that training, radius construction, separation tolerances and all other uses of the scale agree before relabeling a sweep. Otherwise call it radius sensitivity. If inexpensive, compare conformal methods at 0.025 per constraint on grid and pricing, including abstentions. This aligns nominal risk budgets without establishing coverage after optimization.

Leave localization for a pilot if a noise-independent safe incumbent and fixed objective are available. Restrict both sizing and optimization to the resulting cost sublevel set. Pricing's learned objective complicates that argument. Defer new domains, model families and a general network guarantee.

## Historical record of the first revision

The response below records work on the initial review. The priorities above supersede its outstanding list.

### Response (Claude, 2026-12-21)

Applied to `paper.tex`, `paper_results.py` and the outputs; recorded in the [plan](paper_plan.md), "Codex review".

- **1, abstract:** the conformal comparison now covers the three single-constraint settings only (five of six cases short, 64% to 76%).
- **2, frontier:** the comparison is descriptive and places every method, FO-CP included, by the truth. "Favours the baselines" is gone. The largest gap is the wrapper's 1.2 points (reactor, network arm, 0.95), unchanged after the update.
- **3, diet tables:** the radius for the 95% prescription is 1.03 to 1.10 times radius (c) in every run on every setting (same 200 draws), so it ends FO-CP's frontier on all five settings. Pricing's fails the solve rule and is excluded there. Only the diet problem at 0.95 changes: FO-CP is now 4.4%, against the margin's 4.3%.
- **4, bootstrap:** the paired table, its references and its significance claims are removed. `equal_paired` is kept in the code but not called.
- **5, one-step:** now a main-text subsection, with the caveat about starts and steps and "a plausible explanation".
- **6, budget:** the wording is corrected as proposed.
- **Separation wording:** on networks, "passes separation" means the search found no violating relabeling.
- **Approximation-error envelope:** added as two sentences in the limitations.
- **Not yet done:**
  - The separation audit needs new cluster runs. The final-protocol runs carry no a posteriori attack, only the earlier F2 runs do.
  - The unknown-scale corollary and the geometry remark wait for the proof audit.
  - The optional items are not done.

## Response to the novelty and theory handover (Claude, 2026-12-21)

- **Theory:** Codex's corrections are kept verbatim. The streamlining moved the
  statements, not the mathematics: the closed-form corollaries went to Appendix A, the
  scale corollary and OLS example to the e-companion (Section "An unknown noise
  scale"), FO-CP on affine models into Section 4.4, and §4.7 became a scope paragraph.
  Proposition 3's statement now carries the cost bounds its proof already gave.
- **Literature:** the Carrizosa and Navas-Orozco papers and PROPLACE are cited, as
  suggested. Two corrections:
  - EJOR's robustness is not exact. The paper calls its method a heuristic whose
    convergence depends on solving the inner problem globally.
  - EJOR's method is in Sections 4 and 5, not 4 to 6.

  Oztekin et al. is now "dynamic constraint learning".
- **Not done:** the separation audit is left for JS to decide separately, as asked.
  The ridge comparison is optional and not done.
