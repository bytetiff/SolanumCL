---
name: continual-learning-adapter
description: Use this adapter with Math Research Lab when analyzing continual learning, Class-IL, BWT, forgetting, replay buffers, task-balanced sampling, or SGFR-like methods.
---

Apply the general audit protocol to continual learning.

Domain objects:

- task stream,
- task class sets,
- cumulative label space,
- evaluation matrix R,
- replay memory,
- feature extractor,
- classifier head,
- metric averaging convention.

Required checks:

1. Verify strict Class-IL: no task id at inference and cumulative-label
   prediction.
2. Reconstruct R[t, i] and recompute FAA, BWT, and forgetting.
3. Check whether BWT excludes the final task and uses the correct diagonal.
4. Rule out split overlap, replay/test overlap, duplicate samples, and label
   remapping bugs.
5. Explain positive BWT only after validity checks.
6. For SGFR-like methods, test whether positive BWT is consistent with frozen
   features, replay-gradient persistence, task-balanced sampling, and
   classifier under-training at diagonal checkpoints.
7. For claims that SGFR improves both BWT and final accuracy, use
   `references/sgfr_bwt_accuracy_formalization.md` and separate the metric
   decomposition from the proposed replay mechanism.
8. Use `scripts/audit_pareto_claim.py` to compare a method and baseline from
   raw `R` matrices before accepting a Pareto improvement claim.

Return:

- metric audit,
- protocol audit,
- leakage risks,
- per-task transfer decomposition,
- FAA/BWT Pareto decomposition when relevant,
- plausible mechanism,
- missing evidence.
