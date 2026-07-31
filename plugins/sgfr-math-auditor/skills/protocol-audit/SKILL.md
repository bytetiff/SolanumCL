---
name: protocol-audit
description: Use this skill when checking whether an SGFR or Class-IL experiment follows the intended task order, no-task-id inference rule, checkpoint evaluation protocol, and metric averaging convention.
---

Audit the experimental protocol before judging the numbers.

Required workflow:

1. Locate task definitions and class-to-task mappings.
2. Verify that class sets are disjoint across tasks.
3. Confirm cumulative-label evaluation: after task t, predictions are made over
   all classes observed so far.
4. Confirm that no task id is passed to the classifier at inference.
5. Verify that R[t, i] is evaluated after the corresponding training checkpoint.
6. Check that BWT excludes the final task and uses the diagonal value R[i, i].
7. Check that metric averaging matches the paper text.
8. Report any ambiguity separately from confirmed bugs.

