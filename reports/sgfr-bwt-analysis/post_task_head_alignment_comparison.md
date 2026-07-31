# Post-task head alignment comparison

Date: 2026-05-29.

Protocol: Seq-CIFAR-100, 10 tasks, 10 classes per task, frozen backbone, expanding linear head, `spectral_weighted` buffer, `budget=50`, `epochs=20`, `replay_loss_scope=old`, `new_loss_scope=task`, `R_cal` measured with 200 replay-only head steps.

New intervention: after each task, apply the same replay-only classifier-head update as a real training step:

```text
--post-task-head-alignment --head-alignment-steps 200
```

This differs from `R_cal`: `R_cal` clones and restores the head, while post-task head alignment changes the main training trajectory.

## Summary table

| Backbone | Method | Avg Acc | BWT | FM | D | BWT_cal | Net crossing |
|---|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | spectral_weighted | 69.20 +/- 0.17 | +12.64 +/- 0.45 | 9.04 +/- 0.30 | +21.04 | -8.40 | +20.71 |
| ConvNeXt-Tiny | spectral_weighted + head alignment | 69.71 +/- 0.22 | -9.98 +/- 0.54 | 10.58 +/- 0.48 | +1.26 | -11.24 | +1.22 |
| ResNet-50 | spectral_weighted | 49.66 +/- 0.51 | -31.94 +/- 1.27 | 31.95 +/- 1.27 | -0.79 | -31.15 | -3.38 |
| ResNet-50 | spectral_weighted + head alignment | 62.81 +/- 0.26 | -14.24 +/- 0.58 | 14.99 +/- 0.52 | +1.57 | -15.80 | +1.79 |
| Swin-T | spectral_weighted | 67.31 +/- 0.53 | +9.51 +/- 1.28 | 11.12 +/- 0.45 | +20.74 | -11.24 | +19.97 |
| Swin-T | spectral_weighted + head alignment | 67.90 +/- 0.25 | -12.47 +/- 0.52 | 12.69 +/- 0.43 | +0.56 | -13.02 | +0.76 |

## Deltas

| Backbone | Delta Avg Acc | Delta BWT | Delta FM | Delta D | Delta BWT_cal | Delta net crossing |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | +0.51 | -22.62 | +1.55 | -19.78 | -2.84 | -19.49 |
| ResNet-50 | +13.15 | +17.70 | -16.96 | +2.36 | +15.34 | +5.17 |
| Swin-T | +0.59 | -21.97 | +1.57 | -20.18 | -1.79 | -19.21 |

## Interpretation

Post-task head alignment strongly reduces the diagonal correction term on ConvNeXt-Tiny and Swin-T:

```text
ConvNeXt-Tiny: D 21.04 -> 1.26
Swin-T:        D 20.74 -> 0.56
```

This supports the diagnostic claim that their positive standard BWT was largely caused by an underestimated diagonal. Once the head is aligned immediately after each task, the artificial positive BWT disappears:

```text
ConvNeXt-Tiny: BWT +12.64 -> -9.98
Swin-T:        BWT  +9.51 -> -12.47
```

However, on these two backbones, post-task head alignment does not clearly improve retention. Avg Acc improves slightly, but FM worsens:

```text
ConvNeXt-Tiny: Avg Acc +0.51, FM +1.55
Swin-T:        Avg Acc +0.59, FM +1.57
```

ResNet-50 behaves differently. It previously had weak or negative diagonal correction and very strong residual forgetting. Post-task head alignment substantially improves both Avg Acc and FM:

```text
ResNet-50: Avg Acc 49.66 -> 62.81
ResNet-50: FM      31.95 -> 14.99
```

This suggests two regimes:

```text
1. ConvNeXt-Tiny and Swin-T:
   head alignment removes the BWT diagonal artifact but does not solve later forgetting.

2. ResNet-50:
   head alignment is a genuinely useful method-level intervention.
```

## Current conclusion

The strongest stable claim is still diagnostic:

```text
Standard positive BWT can be inflated by an underestimated diagonal R[i,i].
Post-task head alignment collapses D on ConvNeXt-Tiny and Swin-T, which confirms
that the previous positive BWT was mostly a diagonal artifact.
```

The method claim must be architecture-conditional:

```text
Replay-only post-task head alignment can improve real performance when the backbone
enters a severe head-alignment/retention failure regime, as seen on ResNet-50.
For stronger frozen representations such as ConvNeXt-Tiny and Swin-T, it mainly
removes the BWT artifact and only slightly improves Avg Acc while worsening FM.
```

## Next checks

The next experiments should test whether a shorter alignment step count avoids the FM degradation on ConvNeXt-Tiny and Swin-T:

```text
head_alignment_steps = 25, 50, 100
```

The key criterion should not be standard BWT. It should be:

```text
Avg Acc, FM, D, BWT_cal, and final old-task accuracy.
```
