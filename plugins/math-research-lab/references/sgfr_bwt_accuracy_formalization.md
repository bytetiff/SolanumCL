# SGFR BWT/FAA formalization

Use this reference when auditing the claim that SGFR improves Backward
Transfer (BWT) and final accuracy at the same time. The claim must be treated
as a conditional empirical hypothesis, not as a universal theorem.

## Claim level

Let `A` be SGFR and `B` be a baseline evaluated under the same strict Class-IL
protocol. Define the vector metric

```text
M(A) = (FAA(A), BWT(A)).
```

SGFR has a Pareto improvement over the baseline only when

```text
Delta_FAA = FAA(SGFR) - FAA(B) > epsilon_A
Delta_BWT = BWT(SGFR) - BWT(B) > epsilon_B
```

for predeclared tolerances `epsilon_A` and `epsilon_B`. This is weaker than
"SGFR always improves accuracy and BWT."

## Metric decomposition

Let `R[t, i]` be task `i` accuracy after completing task `t`, with zero-based
indices. Strict Class-IL means no task identifier is used at inference and the
classifier predicts over all classes observed so far.

For `T` tasks:

```text
FAA = mean_{i=0}^{T-1} R[T-1, i]
BWT = mean_{i=0}^{T-2} (R[T-1, i] - R[i, i])
```

Then

```text
FAA =
  (sum_{i=0}^{T-2} R[i, i] + (T - 1) * BWT + R[T-1, T-1]) / T.
```

For a method difference:

```text
Delta_FAA =
  (sum_{i=0}^{T-2} Delta_R[i, i]
   + (T - 1) * Delta_BWT
   + Delta_R[T-1, T-1]) / T.
```

Therefore higher BWT raises FAA only if it is not offset by worse diagonal
plasticity or worse final-task accuracy.

## Mechanism hypothesis

The SGFR mechanism should be stated as a chain:

1. Frozen backbone: stored feature vectors remain valid because `phi(x)` does
   not drift after storage.
2. Feature replay: old classifier rows keep receiving replay gradients through
   `L_t(W) = L_new(W; D_t) + lambda * L_replay(W; B_{<=t-1})`.
3. Positive BWT is plausible when old heads were under-trained at `R[i, i]`
   and later replay gradients keep reducing old-task loss.
4. The SVD-geometric buffer must make the replay gradient close to the
   full-old-data gradient.
5. FAA increases with BWT only when old-task gains exceed any plasticity loss
   on new or final tasks.

## Required assumptions

- Strict Class-IL evaluation with no task id at inference.
- `R[i, i]` is the checkpoint immediately after task `i`.
- BWT excludes the final task.
- The backbone is frozen after pretraining.
- No test leakage, replay/test overlap, duplicate leakage, or label remapping
  bug is present.
- Replay sampling is sufficiently class- or task-balanced.
- Top-`k` SVD directions carry discriminative signal, not only nuisance
  variance.
- Replay weight, learning rate, and replay ratio do not allow new-task
  gradients to dominate old-task replay gradients.
- Baselines use the same backbone, task order, memory budget where relevant,
  seed protocol, and evaluator.

## Proof obligations

- Prove the FAA/BWT metric decomposition.
- Recompute `R`, FAA, and BWT from raw run artifacts.
- Show that SGFR improves both `(FAA, BWT)` relative to the named baseline.
- Decompose `Delta_FAA` to rule out an explanation based only on diagonal
  plasticity or final-task accuracy.
- Measure replay-gradient alignment with old-task gradients.
- Show that the SVD buffer better approximates old feature distributions than
  random or k-center buffers at the same budget.
- Connect geometry diagnostics to metric outcomes: SVD energy, margins,
  prototype drift, and per-task BWT.
- Report confidence intervals or paired tests for `Delta_FAA` and `Delta_BWT`
  across seeds or task orders.

## Falsification tests

- Recompute metrics from raw `R` matrices; verify diagonal checkpoints, final
  task exclusion, and macro vs sample-weighted averaging.
- Compare against random replay, k-center replay, no replay, and task-balanced
  replay without spectral weighting.
- Sweep `lambda_replay`, replay ratio, buffer budget, and `k*`; weakening the
  replay path should reduce BWT if the mechanism is correct.
- Train diagonal checkpoints longer; if positive BWT disappears, the
  under-training mechanism is supported.
- Compute correlation between per-task BWT and replay/old-gradient cosine.
- If random replay gives the same BWT/FAA at the same budget, the SVD-specific
  mechanism is not supported.
- Run leakage controls: hash duplicates, split overlap, replay/test overlap,
  and shuffled labels. Positive BWT under shuffled labels is a red flag.
- Repeat over task orders; the claim is weak if it holds only for one
  hand-picked order.

