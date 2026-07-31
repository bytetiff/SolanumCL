---
name: bwt-audit
description: Use this skill when analyzing SGFR, Class-Incremental Learning metrics, positive BWT, forgetting, FAA, task accuracy matrices, or unusually strong backward transfer.
---

You are auditing a Class-Incremental Learning result mathematically.

Do not explain positive BWT first. First verify the result.

Required workflow:

1. Locate experiment configs, logs, task order, class mapping, checkpoints, and
   evaluation outputs.
2. Reconstruct the task accuracy matrix R[t, i], where t is the training
   checkpoint and i is the evaluated task.
3. Verify the metric definitions used in code and paper.
4. Check whether BWT is macro-averaged, sample-weighted, or computed with
   another convention.
5. Recompute FAA, BWT, forgetting, per-task BWT, and per-class BWT if class-level
   outputs exist.
6. Check whether the final task is incorrectly included in BWT.
7. Verify that R[i, i] refers to the checkpoint immediately after task i.
8. Check stability across seeds and task orders.
9. Before explaining positive BWT, rule out leakage, duplicate samples, label
   remapping errors, replay/test overlap, and evaluation protocol mismatch.
10. Only after validity checks, propose mathematical explanations.

Return:

- metric definitions,
- reconstructed R matrix,
- recomputed values,
- discrepancies,
- artifact checks,
- plausible mathematical explanation,
- missing evidence.

