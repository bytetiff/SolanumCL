# Class-IL protocol checks

An experiment follows strict Class-IL when:

1. Task class sets are disjoint.
2. After task `t`, inference is over the cumulative label space
   `C_1:t`.
3. The evaluator does not provide task id, task-specific heads, or task routing.
4. Replay, if used, contains only data or features derived from previous
   training tasks.
5. Metrics are computed from checkpoints after each completed task.

Common failure modes:

- evaluating each task with a task-local head,
- including unseen classes in the label space before they are introduced,
- mixing validation/test samples into replay,
- recomputing old features with a changed backbone when the method claims
  frozen-feature replay,
- averaging per-sample while reporting the result as macro task accuracy.

