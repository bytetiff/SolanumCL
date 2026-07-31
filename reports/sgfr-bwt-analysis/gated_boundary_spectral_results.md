# Gated Boundary-Spectral Results

Status: completed pilot audit.

Formalization: [gated_boundary_spectral_replay_selection.md](../../research_notes/proofs/gated_boundary_spectral_replay_selection.md).

## Question

The previous architecture audit showed that ungated `boundary_spectral` helps on ConvNeXt-Tiny and Swin-T, but hurts on ResNet-34 and ResNet-50.

The gated method asks a narrower question:

```text
Can we keep most of the benefit in positive margin-correction regimes
while preventing boundary selection in regimes where it is harmful?
```

The gate used in this pilot is:

\[
G_j = R^{task}_{j,j} - R_{j,j}.
\]

Boundary selection is enabled for task \(j\) only if:

\[
G_j \ge 20 \text{ pp}.
\]

Otherwise the strategy falls back to `spectral_weighted` for that task.

## Summary

The gate works as a safety mechanism, but not yet as an optimal method.

On `resnet50`, ungated `boundary_spectral` was harmful. The gated version activated boundary selection on only 14.81% of old-task decisions and reduced most of that damage.

On `convnext_tiny` and `swin_t`, the gate activated on 77.78% of old-task decisions. It preserved part of the retention benefit, but was weaker than ungated `boundary_spectral`.

Therefore:

```text
gated_boundary_spectral is useful as a protection against harmful boundary
selection, but the current gate is not yet the final method.
```

## Metrics

Values are mean +/- standard deviation over 3 runs.

| Backbone | Strategy | Avg Acc | BWT | FM | D | BWT_cal | Net crossing | Gate active |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `convnext_tiny` | `spectral_weighted` | 69.18 +/- 0.24 | +12.54 +/- 0.60 | 8.87 +/- 0.21 | +20.70 +/- 0.31 | -8.16 +/- 0.36 | +20.38 +/- 0.34 | n/a |
| `convnext_tiny` | `boundary_spectral`, r=0.2 | 69.26 +/- 0.05 | +12.21 +/- 0.40 | 8.03 +/- 0.22 | +19.23 +/- 0.41 | -7.02 +/- 0.21 | +18.94 +/- 0.40 | n/a |
| `convnext_tiny` | `gated_boundary_spectral`, r=0.2 | 68.94 +/- 0.51 | +13.50 +/- 0.24 | 8.69 +/- 0.65 | +21.29 +/- 0.54 | -7.79 +/- 0.49 | +20.89 +/- 0.54 | 77.78% |
| `resnet50` | `spectral_weighted` | 49.57 +/- 0.66 | -32.33 +/- 1.64 | 32.34 +/- 1.63 | -1.17 +/- 0.63 | -31.16 +/- 1.12 | -1.17 +/- 0.64 | n/a |
| `resnet50` | `boundary_spectral`, r=0.2 | 47.65 +/- 0.90 | -37.62 +/- 1.56 | 37.62 +/- 1.56 | -3.69 +/- 0.45 | -33.93 +/- 1.14 | -3.68 +/- 0.47 | n/a |
| `resnet50` | `gated_boundary_spectral`, r=0.2 | 49.14 +/- 0.25 | -33.45 +/- 0.58 | 33.61 +/- 0.38 | -1.59 +/- 0.67 | -31.86 +/- 0.21 | -1.59 +/- 0.67 | 14.81% |
| `swin_t` | `spectral_weighted` | 67.06 +/- 0.28 | +9.25 +/- 0.60 | 11.29 +/- 0.47 | +20.85 +/- 0.12 | -11.60 +/- 0.50 | +20.46 +/- 0.09 | n/a |
| `swin_t` | `boundary_spectral`, r=0.2 | 67.65 +/- 0.15 | +8.52 +/- 0.97 | 10.09 +/- 0.43 | +18.42 +/- 0.87 | -9.90 +/- 0.39 | +18.06 +/- 0.90 | n/a |
| `swin_t` | `gated_boundary_spectral`, r=0.2 | 67.54 +/- 0.39 | +9.29 +/- 0.48 | 10.50 +/- 0.13 | +19.88 +/- 0.33 | -10.59 +/- 0.35 | +19.52 +/- 0.29 | 77.78% |

## Deltas Against Spectral Baseline

| Backbone | Strategy | Delta Avg Acc | Delta FM | Delta D | Delta BWT_cal | Delta Net crossing |
|---|---|---:|---:|---:|---:|---:|
| `convnext_tiny` | `boundary_spectral` | +0.08 | -0.84 | -1.47 | +1.14 | -1.44 |
| `convnext_tiny` | `gated_boundary_spectral` | -0.24 | -0.18 | +0.59 | +0.37 | +0.51 |
| `resnet50` | `boundary_spectral` | -1.92 | +5.27 | -2.51 | -2.77 | -2.51 |
| `resnet50` | `gated_boundary_spectral` | -0.44 | +1.26 | -0.42 | -0.70 | -0.42 |
| `swin_t` | `boundary_spectral` | +0.59 | -1.20 | -2.43 | +1.70 | -2.40 |
| `swin_t` | `gated_boundary_spectral` | +0.48 | -0.79 | -0.97 | +1.01 | -0.94 |

Lower FM is better. Higher BWT_cal is better.

## Gate Activation Pattern

The gate behaves as intended at a coarse level.

For `convnext_tiny`, it activates on tasks 2 through 9 in all three runs and stays inactive on tasks 0 and 1.

For `swin_t`, the same pattern appears: inactive on tasks 0 and 1, active on tasks 2 through 9.

For `resnet50`, it is mostly inactive. It activates consistently only on task 5, and once on task 2.

This confirms that the masked-vs-global gap is detecting a real architecture-dependent regime difference.

## Interpretation

The gate solved the main failure mode on `resnet50`. Ungated boundary selection degraded average accuracy by -1.92 pp and FM by +5.27 pp relative to `spectral_weighted`. The gated version reduced this to -0.44 pp average accuracy and +1.26 pp FM.

However, the gate also weakened the positive cases. On `convnext_tiny`, ungated `boundary_spectral` improved FM by -0.84 pp and BWT_cal by +1.14 pp. The gated version improved FM only by -0.18 pp and BWT_cal by +0.37 pp.

On `swin_t`, the gated version remains useful, but again weaker than ungated:

```text
ungated: Delta FM = -1.20, Delta BWT_cal = +1.70
gated:   Delta FM = -0.79, Delta BWT_cal = +1.01
```

Therefore the current gate is conservative. It protects against bad regimes, but it can suppress or dilute some of the useful boundary effect.

## Claim Update

The strongest currently defensible claim is:

```text
The masked-vs-global gap gate identifies whether boundary-aware replay is
likely to operate in the intended margin-correction regime. With threshold
20 pp, it substantially reduces the harm observed on ResNet-50 while
preserving part of the benefit on Swin-T and ConvNeXt-Tiny.
```

The overclaim to avoid is:

```text
gated_boundary_spectral is now a universally better method.
```

The current data do not support that.

## Next Refinement

The gate should become softer.

The hard rule:

\[
\rho^{eff}_j = \rho \cdot \mathbf 1[G_j\ge \tau]
\]

may be too coarse. A better v2 is:

\[
\rho^{eff}_j = \rho \cdot \operatorname{clip}
\left(
\frac{G_j-\tau_0}{\tau_1-\tau_0},
0,
1
\right).
\]

For example:

```text
tau_0 = 10 pp
tau_1 = 35 pp
```

This would keep boundary selection near zero in ResNet-like regimes, but avoid abrupt on/off behavior on ConvNeXt/Swin.

The next experiment should compare:

```text
spectral_weighted
boundary_spectral
gated_boundary_spectral hard gate
soft_gated_boundary_spectral
```

on:

```text
convnext_tiny
resnet50
swin_t
```
