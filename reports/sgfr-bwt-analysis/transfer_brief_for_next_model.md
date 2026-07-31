# Transfer brief: from BWT anomaly to diagnostic-gated replay

## Purpose

This note is a handoff for another model or researcher. The goal is not to sell the current method as finished. The goal is to preserve the reasoning chain that led from the observed positive BWT to a more general research direction.

The next model should not start from the method name `Boundary-Spectral Replay Selection`. It should start from the underlying problem:

```text
In frozen-feature Class-IL, standard BWT can be inflated when the diagonal
accuracy R[i,i] is underestimated by poor global classifier-head alignment.
```

The method should then emerge as a possible use of this diagnosis, not as the primary claim.

## 1. Original anomaly

SGFR showed positive BWT in a strict Class-IL setting. At first glance this suggests that old tasks improve after later tasks are learned.

For task `i`, standard BWT is:

```math
BWT_i = R[T-1,i] - R[i,i].
```

Here:

```text
R[i,i]     = accuracy on task i immediately after training task i
R[T-1,i]   = final accuracy on task i after all tasks
```

The initial question was:

```text
Does positive BWT mean true positive backward transfer,
or is the comparison point R[i,i] too low?
```

## 2. Diagnostic decomposition

Introduce a calibrated diagonal:

```math
R_cal[i,i]
```

`R_cal[i,i]` is measured immediately after task `i`, but after a short replay-only update of the linear classifier head. The feature extractor stays frozen. After measuring `R_cal`, the head is restored, so the main training trajectory is unchanged.

This gives the identity:

```math
BWT_i =
(R_cal[i,i] - R[i,i])
+
(R[T-1,i] - R_cal[i,i]).
```

Define:

```math
D_i = R_cal[i,i] - R[i,i]
```

and:

```math
BWT_cal_i = R[T-1,i] - R_cal[i,i].
```

Then:

```math
BWT_i = D_i + BWT_cal_i.
```

Interpretation:

```text
D_i         = correction of underestimated diagonal
BWT_cal_i   = residual backward transfer after cleaning the diagonal
```

This decomposition is algebraic. The empirical question is how large each term is.

## 3. Empirical state

Current results indicate that much of the standard positive BWT is explained by `D`, not by positive residual transfer.

Representative results:

```text
LeafNet old:
BWT     = +37.02
D       = +37.80
BWT_cal =  -0.78

CIFAR-100 old:
BWT     = +12.64
D       = +21.04
BWT_cal =  -8.40

CIFAR-100 seen:
BWT     = +32.80
D       = +39.72
BWT_cal =  -6.92
```

Therefore the safe interpretation is:

```text
Positive standard BWT mostly reflects correction of a low diagonal baseline.
It is not, by itself, evidence of true long-term improvement of old tasks.
```

## 4. Mechanistic interpretation

The feature extractor is frozen:

```math
z = \phi(x).
```

The classifier head produces logits:

```math
s_c(z) = w_c^T z + b_c.
```

The relevant quantity is the global classification margin:

```math
m(z,y) = s_y(z) - \max_{c \ne y} s_c(z).
```

If:

```math
m(z,y) > 0,
```

the sample is classified correctly under strict Class-IL evaluation.

If:

```math
m(z,y) < 0,
```

some other seen class wins.

The key mechanism is:

```text
Replay-only head updates can move classifier rows so that samples cross
from negative global margin to positive global margin.
```

That is:

```math
m_diag(z,y) \le 0
\quad \rightarrow \quad
m_cal(z,y) > 0.
```

This explains why `R_cal` can rise sharply even though features do not change.

## 5. What should be considered established

The following claims are currently well-supported:

```text
1. Standard BWT decomposes into diagonal correction plus residual transfer.
2. In the current SGFR frozen-feature protocol, diagonal correction is large.
3. First replay explains most of the observed BWT jump.
4. Boundary crossing of global margins explains much of the R_cal gain.
5. The effect is not uniquely attributable to SVD selection.
```

The following claims are not established:

```text
1. That SGFR creates true positive backward transfer in the residual sense.
2. That SVD is the cause of the BWT jump.
3. That boundary-aware replay is universally useful.
4. That the phenomenon is architecture-independent.
```

## 6. Why the method should not be the starting point

The first implementation of margin-based selection was too aggressive:

```text
global_margin and spectral_margin over-selected hard low-margin samples.
This damaged class coverage and reduced performance.
```

The later `boundary_spectral` version was more reasonable:

```text
Keep most of the class budget for spectral coverage.
Reserve a small quota for samples near the global decision boundary.
```

But architecture tests showed that even this is not universally valid.

ConvNeXt-Tiny and Swin-T show a useful margin-correction regime.

ResNet-34 and ResNet-50 do not show the same useful regime, and boundary-aware selection can hurt.

Therefore the concept should not be:

```text
Near-boundary replay is better.
```

The better concept is:

```text
Boundary-aware replay is useful only when diagnostics show recoverable
global classifier-head misalignment.
```

## 7. Better research direction

The next concept should be diagnostic-first:

```text
Diagnostic-Gated Replay Selection
```

The method should decide whether to use boundary-aware selection based on a measurable head-alignment signal.

One candidate signal is:

```math
G_i = R_masked[i,i] - R[i,i].
```

Here:

```text
R_masked[i,i] = accuracy when task i is evaluated only among its own classes
R[i,i]        = strict Class-IL accuracy among all seen classes
```

If `G_i` is large, the task is likely internally separable but globally misaligned.

If `G_i` is small, the problem is less likely to be corrected by boundary replay.

## 8. Soft gate proposal

The hard gate is:

```text
if G_i >= threshold:
    use boundary quota
else:
    use spectral only
```

This is safe but coarse.

A better next step is a soft gate:

```math
\rho_eff =
\rho \cdot
\operatorname{clip}
\left(
\frac{G_i - \tau_{low}}{\tau_{high}-\tau_{low}},
0,
1
\right).
```

Where:

```text
rho       = maximum boundary quota
rho_eff   = actual boundary quota
G_i       = masked-global accuracy gap
tau_low   = lower activation threshold
tau_high  = full activation threshold
```

Then:

```text
small G_i      -> mostly spectral selection
medium G_i     -> small boundary quota
large G_i      -> full boundary quota
```

This makes the method a consequence of the diagnostic rather than an unconditional buffer rule.

## 9. Desired claim shape

Avoid this claim:

```text
Boundary-Spectral Replay Selection is a universally better replay strategy.
```

Use this claim shape instead:

```text
In frozen-feature Class-IL, a large masked-global diagonal gap indicates
recoverable classifier-head misalignment. In that regime, a small boundary-aware
replay quota can improve retention or residual transfer without relying on an
inflated BWT. Outside that regime, the method should fall back to spectral
coverage.
```

## 10. Next experiments

The next model should prioritize these experiments:

```text
1. Implement soft-gated boundary selection.
2. Compare spectral_weighted, boundary_spectral, hard-gated, and soft-gated.
3. Run on ConvNeXt-Tiny, Swin-T, ResNet-50.
4. Compare Avg Acc, FM, D, BWT_cal, R_cal, and boundary crossings.
5. Treat ordinary BWT as secondary.
```

Success condition:

```text
Soft-gated selection should preserve or improve Avg Acc and FM relative to
spectral_weighted, while improving BWT_cal or reducing harmful boundary use on
architectures where the diagnostic gap is weak.
```

Failure condition:

```text
If soft gating does not improve over spectral_weighted or hard gating,
then global margin should remain a diagnostic explanation rather than a buffer
selection method.
```

## 11. One-sentence handoff

The next step is not to optimize BWT directly, but to turn the calibrated-diagonal and global-margin analysis into a diagnostic-gated replay method that only uses boundary examples when the task shows measurable recoverable head misalignment.
