# Task-order sensitivity results for boundary-spectral replay

Status: completed pilot audit on CIFAR-100 shuffled task orders.

Date: 2026-05-26.

Related files:

```text
reports/sgfr-bwt-analysis/task_order_sensitivity_protocol.md
reports/sgfr-bwt-analysis/boundary_spectral_comparison.md
research_notes/proofs/boundary_spectral_replay_selection_theory.md
```

## 1. Protocol

The audit tested whether the `boundary_spectral` effect survives changes in CIFAR-100 task order.

Fixed settings:

```text
dataset            = CIFAR-100
n_tasks            = 10
budget             = 50 per class
epochs             = 20
replay_loss_scope  = old
new_loss_scope     = task
calibrate_diagonal = true
calibration_steps  = 200
backbone           = ConvNeXt-Tiny ImageNet-1k
feature_extractor  = frozen
runs per order     = 3
```

Task orders:

```text
class_order = shuffled
class_order_seed = 0, 1, 2
```

Compared methods:

```text
spectral_weighted
boundary_spectral, boundary_ratio=0.2
boundary_spectral, boundary_ratio=0.3
```

Raw CIFAR-100 fine labels were remapped to dense classifier labels in task order. The original raw class ids are preserved in `task_raw_class_ids`; the model-facing labels are stored in `task_class_ids`.

## 2. Results by task order

| Order | Method | Avg Acc | BWT | FM | D | BWT_cal | Net crossing |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `spectral_weighted` | 68.40 ± 0.24 | +13.24 ± 0.66 | 8.91 ± 0.34 | +21.56 | -8.32 | +21.19 |
| 0 | `boundary_spectral`, r=0.2 | 68.90 ± 0.19 | +13.07 ± 0.47 | 7.21 ± 0.36 | +19.69 | -6.62 | +19.34 |
| 0 | `boundary_spectral`, r=0.3 | 68.56 ± 0.07 | +12.52 ± 0.40 | 6.97 ± 0.17 | +18.79 | -6.27 | +18.44 |
| 1 | `spectral_weighted` | 68.16 ± 0.35 | +13.09 ± 1.20 | 8.67 ± 0.38 | +21.01 | -7.92 | +20.76 |
| 1 | `boundary_spectral`, r=0.2 | 68.67 ± 0.22 | +12.68 ± 0.68 | 6.85 ± 0.44 | +18.86 | -6.18 | +18.49 |
| 1 | `boundary_spectral`, r=0.3 | 68.15 ± 0.28 | +12.18 ± 0.17 | 7.29 ± 0.60 | +18.84 | -6.66 | +18.48 |
| 2 | `spectral_weighted` | 68.78 ± 0.41 | +11.07 ± 0.41 | 8.53 ± 0.40 | +19.27 | -8.19 | +18.89 |
| 2 | `boundary_spectral`, r=0.2 | 68.91 ± 0.34 | +10.77 ± 0.40 | 7.53 ± 0.31 | +17.49 | -6.71 | +17.11 |
| 2 | `boundary_spectral`, r=0.3 | 69.00 ± 0.10 | +10.77 ± 0.88 | 7.23 ± 0.14 | +17.34 | -6.56 | +16.98 |

Here:

\[
D = R^{cal}_{i,i}-R_{i,i}
\]

averaged over old tasks, and

\[
BWT^{cal}=R_{T-1,i}-R^{cal}_{i,i}.
\]

Net crossing is the mean of:

\[
\text{neg}\rightarrow\text{pos} - \text{pos}\rightarrow\text{neg}.
\]

## 3. Paired deltas versus spectral_weighted

The table below compares each boundary method against `spectral_weighted` within the same task order and run seed.

Positive is better for `Avg Acc` and `BWT_cal`.

Negative is better for `FM`, `D`, and `Net crossing`.

| Method | Δ Avg Acc | Δ BWT | Δ FM | Δ D | Δ BWT_cal | Δ Net crossing |
|---|---:|---:|---:|---:|---:|---:|
| `boundary_spectral`, r=0.2 | +0.37 ± 0.26 | -0.29 ± 0.84 | -1.51 ± 0.51 | -1.94 ± 0.69 | +1.64 ± 0.39 | -1.96 ± 0.71 |
| `boundary_spectral`, r=0.3 | +0.12 ± 0.34 | -0.64 ± 0.75 | -1.54 ± 0.51 | -2.29 ± 0.69 | +1.65 ± 0.43 | -2.31 ± 0.63 |

Across all nine paired comparisons:

```text
r=0.2:
  Avg Acc improved in 9/9 pairs.
  FM decreased in 9/9 pairs.
  D decreased in 9/9 pairs.
  BWT_cal improved in 9/9 pairs.
  Net crossing decreased in 9/9 pairs.

r=0.3:
  Avg Acc improved in 5/9 pairs.
  FM decreased in 9/9 pairs.
  D decreased in 9/9 pairs.
  BWT_cal improved in 9/9 pairs.
  Net crossing decreased in 9/9 pairs.
```

Approximate paired 95% intervals over the nine order/run pairs:

| Method | Metric | Mean delta | Approx. 95% interval |
|---|---|---:|---:|
| r=0.2 | Δ Avg Acc | +0.374 | [+0.178, +0.570] |
| r=0.2 | Δ FM | -1.512 | [-1.905, -1.120] |
| r=0.2 | Δ D | -1.935 | [-2.463, -1.406] |
| r=0.2 | Δ BWT_cal | +1.641 | [+1.341, +1.941] |
| r=0.2 | Δ Net crossing | -1.964 | [-2.509, -1.420] |
| r=0.3 | Δ Avg Acc | +0.122 | [-0.135, +0.380] |
| r=0.3 | Δ FM | -1.542 | [-1.930, -1.154] |
| r=0.3 | Δ D | -2.290 | [-2.822, -1.758] |
| r=0.3 | Δ BWT_cal | +1.647 | [+1.317, +1.977] |
| r=0.3 | Δ Net crossing | -2.312 | [-2.798, -1.827] |

These intervals should be treated as pilot evidence, not final statistical proof, because the nine comparisons combine three task orders and three run seeds rather than many independent datasets.

## 4. Interpretation

The order audit strengthens the original `boundary_spectral` interpretation.

The effect is not limited to the original sequential CIFAR-100 order. Across three shuffled orders, `boundary_spectral` consistently reduced forgetting and improved cleaned BWT relative to `spectral_weighted`.

The important point is that this did not happen by inflating the diagonal correction. In both r=0.2 and r=0.3:

```text
D decreased.
Net crossing decreased.
BWT_cal improved.
FM decreased.
```

Therefore, `boundary_spectral` is not merely producing a larger ordinary BWT by making \(R_{i,i}\) more underestimated. It appears to preserve the corrected state better after replay calibration.

## 5. Conservative method choice

For the current CIFAR-100 evidence, the safer method variant is:

```text
boundary_spectral, boundary_ratio=0.2
```

Reason:

```text
Avg Acc improved in 9/9 paired shuffled-order comparisons.
FM decreased in 9/9.
BWT_cal improved in 9/9.
D decreased in 9/9.
```

The r=0.3 variant is more retention-oriented, but it does not preserve Avg Acc as reliably.

## 6. What remains open

This audit closes the immediate task-order concern for CIFAR-100 pilot evidence, but it does not close architecture sensitivity.

The result is still scoped to:

```text
ConvNeXt-Tiny ImageNet-1k frozen feature extractor
expanding linear head
CIFAR-100
```

The next required robustness check is architecture sensitivity:

```text
same task-order audit
same R_cal diagnostics
different frozen backbone
```

Candidate backbones:

```text
ResNet-50 ImageNet-1k
ViT-B/16 ImageNet-1k
CLIP or DINO features, if available
```

## 7. Updated safe claim

The currently defensible claim is:

```text
On CIFAR-100 with a frozen ConvNeXt-Tiny ImageNet-1k feature extractor,
boundary_spectral with a small boundary quota improves retention-oriented
metrics across multiple shuffled task orders. The improvement appears in
FM and cleaned BWT, while D and net boundary crossing decrease, so the
effect is not explained by inflating ordinary BWT through a larger
diagonal correction.
```

The claim that remains unproven:

```text
boundary_spectral is architecture-independent.
```
