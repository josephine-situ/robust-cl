# Paper A handover · December 21, 2026

Start with the [review and proposed revisions](../paper/paper_a_review.md). The review used commit 6038271a. This handover adds documentation only. No manuscript edits, regenerated outputs, new experiments or completed proof checks are implied.

## Suggested next session

1. **Confirm the editorial choices with the authors.** The recommendation is to omit inference for interpolated cost differences and keep the paired one-step comparison and calibration bands. If adopted, update the [plan](../paper/paper_plan.md) and [outline](../paper/paper_outline.md) together. Record new results in [progress](progress.md) when available.
2. **Trace the frontier before editing claims.** In [paper_results.py](../experiments/paper_results.py), inspect PRESCRIBED95, ordered, interp, equal_feas and fig_frontiers. Check redraw IDs, parameter ordering, policy changes and eligibility. Keep separate labels for the 95% prescription and a point interpolated at 95% empirical feasibility. Update the table, figure and abstract together. Preserve historical analysis outputs until consumers are checked.
3. **Revise [paper.tex](../paper/paper.tex).** Search for tab:paired, app:paired, “sampling error” and “1.2”. Check Protocol, Results and the e-companion for stale references. Apply the abstract, budget and one-step edits in the review. Retain the distinction between truth, clean-model feasibility and abstention.
4. **Check the existing proofs first.** Compare [statements](../paper/paper_a_guarantee.tex) with [proofs](../paper/paper_a_proofs.tex) for general covariance, scenario ranks, joint risk, reported levels and affine FO-CP tightening. The manuscript lists these as awaiting hand checks. Verify assumptions before adding the scale corollary.
5. **Pilot separation replay.** Start from [probe_focp.py](../experiments/probe_focp.py) and the F1 notes in the plan. Check that the saved decision, fitted training state, radius and seeds can be loaded or reproduced for one run. Resolve discrepancies before scaling up. Follow [repo guidance](../CLAUDE.md) for cluster runs and record seeds, job IDs and output paths.
6. **Validate before circulation.** Regenerate affected outputs from source, compile the manuscript and check cross-references, table widths and page count. Remove internal review boxes from the circulation copy. Verify the five settings against the prescribed tables and distinguish missing decisions from measured failures.

For a short revision window, prioritize the manuscript corrections and proof checks. The separation audit is the first new experiment to run. The other extensions are optional.

**Status (2026-12-21, later).** Steps 1 to 3 and 6 are done, without inference for the interpolated differences. See the response at the end of the review. Steps 4 (the proof check, JS) and 5 (the separation audit) remain.
