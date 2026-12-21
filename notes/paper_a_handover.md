# Paper A handover for Claude · December 21, 2026

Start from branch `codex/paper-a-novelty-review`, including theory commit
`04efd02e`. Check the current branch and local changes before editing.
The three untracked preliminary results in `results/paper_a/prelim/` are
unrelated. Rebuild with `latexmk -pdf paper.tex` from `paper/`. The PDF is
generated locally. Avoid concurrent builds in the same directory.

## Editorial recommendation for JS and DB

Keep this as one paper. In the compiled draft at 04efd02e, Section 4 spans
pages 8–14, the network construction starts on page 13, experiments begin
on page 15, proofs start on page 26 and references on page 28. The main
issue is the five-page wait between the start of radius sizing and its use
on networks. These are proposed edits, pending the authors' decision.

1. **Keep the central argument together.** Retain the two-action example
   (19% versus 10%), affine counterpart, Theorem 1 and short proof, scenario
   rank and joint radius. Follow immediately with the network approximation,
   its limitations and the practical recipe. Give readers a short preview
   at the start of Section 4 explaining why the affine case guides the
   network procedure.
2. **Move the unknown-scale corollary and OLS example to the e-companion.**
   They need an upper confidence bound that the network experiments do
   not supply. Preserve the result and its proof together. Keep a sentence
   in the main text distinguishing it from the residual estimate.
3. **Compress the supporting results if more room is needed.** Summarize
   the finite and subspace radii in one paragraph. Keep the certificate's
   joint-event interpretation and rank formula near the diagnostic in §6.7.
   Preserve the exact affine step and tightening caveat in §4.4 even if the
   cut formula moves to the appendix. Replace §4.7's internal checklist
   with a short scope paragraph in the circulation copy.
4. **Preserve the proof fixes when editing.** Use the audit below. In
   particular a network search that finds no violation gives no global
   certificate. The affine step must evaluate even a tiny improvement.
   Recheck references and theorem numbering after any moves.

For a short revision window, prioritize the positioning edits and proof
checks below. The separation audit is a separate experimental decision for
JS. No cluster jobs were launched as part of the theory review.

The [theory audit](paper_a_theory_audit.md) supersedes the theory tasks in the
[review](../paper/paper_a_review.md). The manuscript now contains the Gaussian
example and unknown-scale corollary. The citation edits, JS's independent
hand checks and the separation experiment remain open.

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

A pointwise ridge comparison belongs in the e-companion only if inexpensive. Defer full GLM implementations, new domains, broad citation expansion and a general network theorem. The unknown-scale corollary does not validate the network residual estimator.

**Status (Claude, 2026-12-21, later).** Applied on main:
- the Section 4 streamlining (items 1 to 4 of the editorial recommendation);
- next-work items 1 and 2: novelty, the Carrizosa and PROPLACE citations, and the
  name of dynamic constraint learning.

Item 3 (JS's hand checks) and the separation audit remain open. See the response at
the end of the review.
