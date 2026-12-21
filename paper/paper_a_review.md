# Paper A review for submission

Review of commit 6038271a, December 21, 2026. These are proposals for JS and DB. The [plan](paper_plan.md) and [outline](paper_outline.md) remain the decision record. See the [handover](../notes/paper_a_handover.md) for implementation order.

## What the paper can claim

Lead with the choice a practitioner faces before seeing ground truth. At a 90% target, prescribed FO-CP achieved 94–100% observed truth feasibility among returned decisions across five settings. The [diet result](tables/prescribed.tex) is 94/100 with a 95% interval of 87–98%. That leaves meaningful uncertainty about whether the underlying rate exceeds 90%. Keep abstentions visible alongside conditional feasibility.

The affine theorem protects the clean-label model. End-to-end networks use fitted sensitivities, sample only part of the decision domain when sizing the radius, and use local separation. For those networks, describe a passing separation check as finding no violating relabeling in the search. Physical feasibility requires separate evidence even for an affine model.

### Changes using existing results

1. **Clarify the abstract.** At the published settings, split conformal fell below 90% on the ODE reactor and diet. C-MICL fell below 90% on both reactor arms and diet, and returned no grid decisions. On grid and pricing the nominal conformal targets are per constraint, while FO-CP targets all four jointly. Keep the strongest comparison on the single-constraint problems.
2. **Keep the frontier descriptive.** Every method uses truth to locate a point at equal empirical feasibility. Remove the claim that this favors only the baselines. Retain point estimates and cost standard errors at fixed settings. Describe the largest observed cost gap as a sample estimate and recompute it after updating the frontier.
3. **Reconcile the diet tables.** The [frontier](tables/equal.tex) ends at 94% for FO-CP, yet its [95% prescription](tables/prescribed95.tex) achieves 99% at 4.8% cost and passes the solve rule. Check whether the two radius rules give an ordered family on the same redraws. If so, include the stricter endpoint consistently across settings, then interpolate from unrounded estimates. Otherwise label the cell “outside sweep” and show the separate prescription. The 4.8% cost is measured at 99% feasibility.
4. **Drop the equal-feasibility bootstrap from the paper.** Remove the paired cost table, its references and significance claims. The [analysis](../experiments/paper_results.py) computes percentiles only where both curves reach the target. At 95% feasibility, that retains about 78% of ODE reactor versus wrapper draws and 81% of pricing versus C-MICL draws (see the equal_paired records in [numbers.json](numbers.json)). Requiring all competitors to reach the target would select an even narrower sample. Keep the exact binomial intervals, paired one-step ablation and calibration bands. Those answer different questions.
5. **Promote the [one-step ablation](tables/onestep.tex).** One step misses the target on both reactor arms and diet. On grid and pricing it saves 3.4 and 4.5 cost points with similar observed feasibility. Radius slack is a plausible explanation. This comparison changes both starts and iterations, so it cannot identify their separate effects.
6. **Correct the budget wording.** A proof of optimality under a shorter limit establishes that the solve finished within budget. Tied optima can yield different decisions under different thread counts. Describe the actual configurations and the rerun rule.

## Highest-value new experiment

**Can a stronger search find violations at decisions that passed the original search?** The earlier F1 probe examined intermediate points. The one-step ablation changes the entire optimization trajectory. This audit isolates the stopping decision.

- Start with the prescribed 90% known-noise runs. Before observing outcomes, sample 25 redraws per setting with a recorded seed. Record abstentions separately and flag fallback decisions. Keep the original decision, data, training map, radius and tolerances fixed.
- Reproduce the original check first. Retain its best value for each constraint and add 30 independent random starts with a larger ascent budget. Change the relabeling search seeds only. Do not resolve the master. Record any reproduction failures separately.
- Count a decision once if any constraint crosses the original violation threshold. Report new violations over audited decisions, the median and maximum increase in worst prediction by constraint in its own units, and extra runtime. For a hit, save the relabeling and confirm it by retraining within the radius.
- Report clean-model and truth violations separately from search failures. Finding none in this sample gives evidence about this search budget only. If hits recur, evaluate whether adding the discovered cuts changes decisions before recommending more starts.

## Theory worth adding after the proof audit

### Unknown isotropic noise scale

Proposed corollary for fixed affine sensitivities and a single constraint. Let $0<\delta<\epsilon$. Assume a nonnegative upper bound $U$ satisfies $\Pr(U<\sigma)\leq\delta$. Use a nonnegative standardized radius $R$ valid at risk $\epsilon-\delta$ under the original uniform theorem. Require

$$
\hat f(x)+U R\|s(x)\|_2\leq b.
$$

On $U\geq\sigma$, every such decision satisfies the known-scale counterpart. A returned decision can violate the clean model only if the scale bound fails or the original uniform event fails. The union bound gives risk at most $\delta+(\epsilon-\delta)=\epsilon$, with no independence requirement between $U$ and the decision. With abstention this bounds the joint event of returning a decision and violating. Charge a shared scale failure once in a joint risk budget.

For a correctly specified fixed-design Gaussian linear model with ordinary least squares residual sum of squares RSS and positive residual degrees of freedom $\nu=n-\operatorname{rank}(X)$, take $U=\sqrt{\mathrm{RSS}/\chi^2_{\nu,\delta}}$ using the lower-tail quantile. This example does not establish coverage for the network's out-of-fold residual estimator. Include the corollary only if that distinction stays clear.

### Two short remarks

- **Sensitivity geometry.** Under standard Gaussian noise, the supremum of normalized errors has a standard normal law for one common direction, the maximum of $K$ independent standard normals for exactly $K$ orthogonal directions, and a chi law for the complete unit sphere in a $d$-dimensional subspace. These cases explain why protecting more directions can increase cost.
- **Approximation error.** If an independently justified uniform envelope gives $h^\star(x)\leq f_{\rm clean}(x)+\eta(x)$, tighten the right-hand side to $b-\eta(x)$. The clean-model guarantee then transfers to truth. An average residual does not establish this envelope.

## Optional work

First check whether existing radius sweeps reproduce a scale change of 0.75, 0.9, 1, 1.1 or 1.25. Verify that training, radius construction, separation tolerances and all other uses of the scale agree before relabeling a sweep. Otherwise call it radius sensitivity. If inexpensive, compare conformal methods at 0.025 per constraint on grid and pricing, including abstentions. This aligns nominal risk budgets without establishing coverage after optimization.

Leave localization for a pilot if a noise-independent safe incumbent and fixed objective are available. Restrict both sizing and optimization to the resulting cost sublevel set. Pricing's learned objective complicates that argument. Defer new domains, model families and a general network guarantee.
