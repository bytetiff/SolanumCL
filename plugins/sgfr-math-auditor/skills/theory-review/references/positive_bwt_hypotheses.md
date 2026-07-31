# Positive BWT hypotheses for SGFR

Mechanisms to test empirically:

1. Under-training at the diagonal checkpoint: `R[i, i]` is lower than later
   achievable old-task accuracy with the same frozen features.
2. Replay-gradient persistence: old task rows keep receiving useful updates.
3. Task-balanced sampling: smaller tasks receive more replay mass than they
   would under flat class sampling.
4. Spectral coverage: the feature buffer preserves class directions that matter
   for linear separation.
5. Shared-boundary improvement: new tasks provide negative-class pressure that
   can sharpen old-vs-new decision boundaries.

Failure modes to rule out:

- test leakage,
- duplicate samples across train/test,
- label remapping bugs,
- BWT computed against the wrong diagonal,
- task-id leakage at inference,
- sample-weighted metric hidden as macro task metric.

