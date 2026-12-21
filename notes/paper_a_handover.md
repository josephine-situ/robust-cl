# Paper A handover · December 21, 2026

Current manuscript reviewed at 4aa9ccd7. Read the [updated review](../paper/paper_a_review.md) for the reasoning, proposed related-work text and optional Gaussian example. This update changes documentation only. The new citations, proof checks and experiments below remain proposals or pending work.

## Already applied

Commit 4aa9ccd7 addressed the initial editorial review. Keep the revised single-constraint abstract comparison, corrected budget language, descriptive frontier through the eligible 95% prescription, main-text one-step ablation and approximation-error caveat. The [plan](../paper/paper_plan.md) records the decisions under “Codex review”. The interpolated diet cost at 95% is 4.4%. The separate 95% prescription achieved 99% at 4.8% cost. Leave the paired bootstrap for interpolated costs out. Retain paired inference for the ablation and the calibration bands.

## Next manuscript work

1. **Clarify novelty.** In [paper.tex](../paper/paper.tex), revise “The parts of FO-CP” and “What is new”. Lead with end-to-end network retraining under label perturbations. Describe the statistical guarantee only for affine-in-label models under its assumptions. Correct the Dynamic Constraint Learning name.
2. **Add focused citations.** Add both Carrizosa and Navas-Orozco articles and Jiang et al. to [paper_a.bib](../paper/paper_a.bib). Use distinct keys and let the bibliography style assign year suffixes. Check [EJOR §§4–6](https://idus.us.es/server/api/core/bitstreams/c50ce3c2-0ab1-4595-8731-fe82f78f1d66/content) for the reweighting algorithm and [EJCO Proposition 1, (17), (22), Remarks 7–8](https://idus.us.es/server/api/core/bitstreams/04ca83e7-3130-4241-869a-e51e9f8b3d72/content) for the fixed-input test. Cite [PROPLACE Algorithm 1](https://proceedings.mlr.press/v222/jiang24a.html) for model generation. Keep the comparison short.
3. **Finish hand checks (JS).** Verify [statements](../paper/paper_a_guarantee.tex) against [proofs](../paper/paper_a_proofs.tex) for general covariance, scenario ranks and upper bounds, joint risk, reported levels and affine FO-CP tightening. Check the quantifiers, treatment of abstention and independence of sensitivities. Update status tags only after verification.
4. **Before circulating**, build the manuscript, check year suffixes, references, page count and column widths, and remove internal review material from the circulation copy. Record adopted decisions in the [plan](../paper/paper_plan.md) and [outline](../paper/paper_outline.md) together.

## First new experiment if resources permit

Audit separation at final network decisions. Earlier F2 checks do not cover the final protocol. Start with [probe_focp.py](../experiments/probe_focp.py) and the F1 notes. Replay one run with the same decision, fitted state, labels, radius, seeds and tolerances. If the saved artifacts are insufficient, reproduce the run before adding search effort. Keep the original model training randomness fixed.

The proposed pilot uses 25 randomly sampled redraws per setting and 30 extra starts per audited decision. Follow the [audit protocol](../paper/paper_a_review.md#highest-value-new-experiment) for sampling, denominators and confirmation of hits. Follow [cluster guidance](../CLAUDE.md) and log job IDs, seeds and output paths in [progress](progress.md) when results land. A stronger search measures missed violations within its budget and cannot certify global separation.

## Optional additions

Prefer the two-action selection example if it fits. A pointwise ridge comparison belongs in the e-companion only if inexpensive. Defer full GLM implementations, new domains, broad citation expansion and a general network theorem. The unknown-scale corollary is secondary and does not validate the network residual estimator.
