# Class-IL metric conventions

Class-IL evaluation predicts over all classes observed so far and does not use a
task identifier at test time. The most common matrix metrics are:

- Final Average Accuracy: mean final accuracy over tasks.
- Backward Transfer: final old-task improvement or degradation relative to the
  checkpoint when each old task was first learned.
- Forgetting Measure: maximum old-task decline from any previous checkpoint to
  the final checkpoint.

For heterogeneous task sizes, macro task averaging and sample-weighted averaging
can differ substantially. The paper should state which convention is used.

