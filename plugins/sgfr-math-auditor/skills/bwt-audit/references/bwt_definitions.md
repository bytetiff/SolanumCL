# BWT definitions

Let `R[t, i]` be the accuracy on task `i` after completing task `t`, using
zero-based indices in code. For `T` tasks:

```text
FAA = mean_i R[T-1, i]
BWT = mean_{i=0}^{T-2} (R[T-1, i] - R[i, i])
FM  = mean_{i=0}^{T-2} max_{t=i..T-2} max(R[t, i] - R[T-1, i], 0)
```

Audit points:

- BWT should exclude the final task.
- `R[i, i]` should be the checkpoint immediately after learning task `i`.
- The matrix should be lower triangular during online evaluation: entries
  `R[t, i]` with `i > t` are undefined or absent.
- Decide whether reported metrics are fractions or percentages before comparing
  values.

