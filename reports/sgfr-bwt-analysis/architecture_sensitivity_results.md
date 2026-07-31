# Architecture Sensitivity Results

Status: completed pilot audit.

Protocol: [architecture_sensitivity_protocol.md](architecture_sensitivity_protocol.md).

The goal was to test whether the `boundary_spectral` effect survives a change of frozen backbone. The comparison keeps CIFAR-100, 10 tasks, budget 50, 20 epochs, `replay_loss_scope=old`, `new_loss_scope=task`, and `R_cal` with 200 calibration steps fixed.

## Main Result

`boundary_spectral` is not architecture-independent in the current evidence.

It transfers to `swin_t`, which is close to ConvNeXt-Tiny in parameter count and feature dimension. It does not transfer to `resnet34` or `resnet50` in this pilot: there it lowers average accuracy and worsens forgetting and cleaned BWT.

Therefore the current safe claim is:

```text
boundary_spectral can improve retention-oriented metrics on ConvNeXt-Tiny
and Swin-T frozen-feature CIFAR-100 protocols, but it is not supported as a
general backbone-independent replay-selection rule.
```

## Summary Table

Values are mean ± standard deviation over 3 runs.

| Backbone | Strategy | Avg Acc | BWT | FM | D | BWT_cal | Net crossing |
|---|---|---:|---:|---:|---:|---:|---:|
| `resnet34` | `spectral_weighted` | 44.73 ± 1.11 | -43.17 ± 1.91 | 43.17 ± 1.91 | -9.03 ± 0.36 | -34.14 ± 1.67 | -8.97 ± 0.32 |
| `resnet34` | `boundary_spectral`, r=0.2 | 43.91 ± 0.46 | -45.26 ± 0.63 | 45.26 ± 0.63 | -10.13 ± 0.52 | -35.13 ± 0.89 | -10.08 ± 0.50 |
| `resnet34` | `boundary_spectral`, r=0.3 | 42.64 ± 0.71 | -46.92 ± 0.88 | 46.92 ± 0.88 | -10.33 ± 0.41 | -36.59 ± 0.98 | -10.31 ± 0.38 |
| `resnet50` | `spectral_weighted` | 49.57 ± 0.66 | -32.33 ± 1.64 | 32.34 ± 1.63 | -1.17 ± 0.63 | -31.16 ± 1.12 | -1.17 ± 0.64 |
| `resnet50` | `boundary_spectral`, r=0.2 | 47.65 ± 0.90 | -37.62 ± 1.56 | 37.62 ± 1.56 | -3.69 ± 0.45 | -33.93 ± 1.14 | -3.68 ± 0.47 |
| `resnet50` | `boundary_spectral`, r=0.3 | 46.50 ± 0.34 | -39.69 ± 0.41 | 39.69 ± 0.41 | -4.21 ± 0.38 | -35.48 ± 0.13 | -4.19 ± 0.37 |
| `swin_t` | `spectral_weighted` | 67.06 ± 0.28 | +9.25 ± 0.60 | 11.29 ± 0.47 | +20.85 ± 0.12 | -11.60 ± 0.50 | +20.46 ± 0.09 |
| `swin_t` | `boundary_spectral`, r=0.2 | 67.65 ± 0.15 | +8.52 ± 0.97 | 10.09 ± 0.43 | +18.42 ± 0.87 | -9.90 ± 0.39 | +18.06 ± 0.90 |
| `swin_t` | `boundary_spectral`, r=0.3 | 67.25 ± 0.22 | +7.87 ± 0.48 | 9.73 ± 0.48 | +17.49 ± 0.14 | -9.62 ± 0.44 | +17.23 ± 0.17 |

Here:

```text
D = mean(R_cal[i,i] - R[i,i])
BWT_cal = mean(R[T-1,i] - R_cal[i,i])
Net crossing = mean(neg->pos - pos->neg) after R_cal
```

## Deltas Against Spectral Baseline

| Backbone | Variant | Δ Avg Acc | Δ FM | Δ D | Δ BWT_cal | Δ Net crossing |
|---|---|---:|---:|---:|---:|---:|
| `resnet34` | r=0.2 | -0.82 | +2.08 | -1.10 | -0.98 | -1.11 |
| `resnet34` | r=0.3 | -2.08 | +3.75 | -1.30 | -2.44 | -1.35 |
| `resnet50` | r=0.2 | -1.92 | +5.27 | -2.51 | -2.77 | -2.51 |
| `resnet50` | r=0.3 | -3.07 | +7.34 | -3.04 | -4.33 | -3.02 |
| `swin_t` | r=0.2 | +0.59 | -1.20 | -2.43 | +1.70 | -2.40 |
| `swin_t` | r=0.3 | +0.18 | -1.56 | -3.36 | +1.98 | -3.23 |

For `swin_t`, both boundary ratios reduce forgetting, reduce diagonal correction \(D\), reduce net boundary crossing, and improve cleaned BWT. This matches the desired behavior: the method is not merely making ordinary BWT larger through a bigger diagonal artifact.

For `resnet34` and `resnet50`, both boundary ratios degrade the key metrics. Average accuracy decreases, forgetting increases, and cleaned BWT becomes more negative. The method should not be presented as robust across these CNN backbones.

## Interpretation

The ResNet runs are not just a failed improvement. They show a different margin regime.

For `resnet34` and `resnet50`, \(D\) is already negative under `spectral_weighted`. That means short replay-only head calibration does not correct an underestimated diagonal. It slightly lowers the calibrated diagonal on average. In that regime, selecting extra near-boundary samples has no evidence-based reason to help the same mechanism observed on ConvNeXt-Tiny and Swin-T.

For `swin_t`, \(D\) is large and positive, like in the ConvNeXt-Tiny setting. There the boundary quota reduces \(D\) and improves \(BWT^{cal}\), which supports the interpretation that the method changes retention after correction rather than inflating the BWT baseline.

## Claim Update

Before this audit, a plausible strong claim was:

```text
boundary_spectral is a generally useful architecture-independent replay-selection rule.
```

The evidence does not support that.

The weaker supported claim is:

```text
boundary_spectral is useful in frozen-feature protocols where the backbone creates
a large positive calibrated-diagonal correction and where global boundary crossings
explain much of the diagonal artifact. This currently holds for ConvNeXt-Tiny and
Swin-T on CIFAR-100, but not for ResNet-34 or ResNet-50.
```

## Consequence For The Method

`boundary_spectral` should be treated as a conditional method, not a universal buffer rule.

The decision rule should become:

```text
Use boundary_spectral only when a preliminary R_cal / boundary-crossing audit shows:
1. D > 0,
2. net crossing > 0,
3. R_masked - R is large,
4. BWT_cal improves or does not degrade on a small pilot run.
```

If these conditions fail, keep `spectral_weighted` and use global margin only as a diagnostic.

## Next Step

The next mathematical refinement is to formalize this as a gated method:

```text
Boundary-Spectral Replay with Margin-Regime Gate
```

The gate is not a hyperparameter trick. It encodes the empirical fact found here: boundary selection helps only in a margin regime where replay calibration actually moves examples across the global decision boundary in the useful direction.

Formalization and proof obligations: [gated_boundary_spectral_replay_selection.md](../../research_notes/proofs/gated_boundary_spectral_replay_selection.md).

Pilot results for the hard gate: [gated_boundary_spectral_results.md](gated_boundary_spectral_results.md).
