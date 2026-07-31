# Replay selection x post-task head alignment

Protocol: Seq-CIFAR-100, frozen backbone, `budget=50`, `epochs=20`, `replay_loss_scope=old`, `new_loss_scope=task`, `R_cal=200`.

| Backbone | Replay selection | Alignment | Avg Acc | BWT | FM | D | BWT_cal | Net crossing | Mean K |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| convnext_tiny | random | baseline | 69.25 +/- 0.09 | +10.65 +/- 0.90 | 9.21 +/- 0.31 | +18.97 +/- 0.96 | -8.32 +/- 0.38 | +18.62 +/- 0.81 | n/a |
| convnext_tiny | random | halign50 | 69.99 +/- 0.36 | -1.11 +/- 0.58 | 9.08 +/- 0.35 | +8.19 +/- 0.31 | -9.30 +/- 0.62 | +8.10 +/- 0.30 | 50.00 +/- 0.00 |
| convnext_tiny | random | halign100 | 70.31 +/- 0.47 | -6.24 +/- 0.61 | 9.42 +/- 0.45 | +3.58 +/- 0.40 | -9.82 +/- 0.48 | +3.62 +/- 0.38 | 100.00 +/- 0.00 |
| convnext_tiny | random | adaptive100 | 70.03 +/- 0.20 | -6.18 +/- 0.48 | 9.31 +/- 0.26 | +4.05 +/- 0.44 | -10.23 +/- 0.13 | +3.92 +/- 0.39 | 75.60 +/- 2.40 |
| convnext_tiny | kcenter | baseline | 66.74 +/- 0.36 | -0.81 +/- 0.50 | 9.11 +/- 0.21 | +8.35 +/- 0.60 | -9.17 +/- 0.28 | +7.51 +/- 0.60 | n/a |
| convnext_tiny | kcenter | halign50 | 66.89 +/- 0.24 | -5.39 +/- 0.15 | 9.27 +/- 0.17 | +3.98 +/- 0.18 | -9.37 +/- 0.11 | +3.50 +/- 0.22 | 50.00 +/- 0.00 |
| convnext_tiny | kcenter | halign100 | 66.88 +/- 0.36 | -7.17 +/- 0.48 | 9.67 +/- 0.34 | +2.38 +/- 0.16 | -9.55 +/- 0.54 | +2.28 +/- 0.13 | 100.00 +/- 0.00 |
| convnext_tiny | kcenter | adaptive100 | 66.71 +/- 0.08 | -6.25 +/- 0.11 | 9.00 +/- 0.30 | +3.18 +/- 0.41 | -9.43 +/- 0.50 | +2.96 +/- 0.23 | 63.16 +/- 0.61 |
| convnext_tiny | spectral_weighted | baseline | 69.20 +/- 0.17 | +12.64 +/- 0.45 | 9.04 +/- 0.30 | +21.04 +/- 0.52 | -8.40 +/- 0.42 | +20.71 +/- 0.41 | n/a |
| convnext_tiny | spectral_weighted | halign50 | 69.56 +/- 0.39 | -1.69 +/- 0.36 | 9.33 +/- 0.55 | +8.19 +/- 0.46 | -9.88 +/- 0.47 | +8.14 +/- 0.43 | 50.00 +/- 0.00 |
| convnext_tiny | spectral_weighted | halign100 | 69.84 +/- 0.31 | -6.48 +/- 0.41 | 9.59 +/- 0.35 | +3.71 +/- 0.36 | -10.19 +/- 0.50 | +3.67 +/- 0.51 | 100.00 +/- 0.00 |
| convnext_tiny | spectral_weighted | adaptive100 | 69.86 +/- 0.36 | -6.08 +/- 0.62 | 9.31 +/- 0.49 | +4.27 +/- 0.38 | -10.35 +/- 0.39 | +4.20 +/- 0.45 | 77.92 +/- 0.86 |
| swin_t | random | baseline | 68.01 +/- 0.42 | +7.03 +/- 0.73 | 10.97 +/- 0.18 | +18.06 +/- 0.77 | -11.03 +/- 0.27 | +17.00 +/- 0.76 | n/a |
| swin_t | random | halign50 | 68.09 +/- 0.51 | -9.28 +/- 0.37 | 11.20 +/- 0.34 | +2.75 +/- 0.33 | -12.04 +/- 0.39 | +2.70 +/- 0.32 | 50.00 +/- 0.00 |
| swin_t | random | halign100 | 67.96 +/- 0.13 | -11.59 +/- 0.40 | 12.25 +/- 0.56 | +1.25 +/- 0.18 | -12.84 +/- 0.34 | +1.33 +/- 0.25 | 100.00 +/- 0.00 |
| swin_t | random | adaptive100 | 68.30 +/- 0.37 | -11.20 +/- 0.68 | 11.87 +/- 0.63 | +1.48 +/- 0.44 | -12.68 +/- 0.56 | +1.45 +/- 0.32 | 77.56 +/- 2.03 |
| swin_t | kcenter | baseline | 64.78 +/- 0.45 | -7.05 +/- 0.88 | 11.82 +/- 0.31 | +6.31 +/- 0.79 | -13.36 +/- 0.35 | +4.81 +/- 0.74 | n/a |
| swin_t | kcenter | halign50 | 65.52 +/- 0.56 | -10.03 +/- 0.73 | 11.31 +/- 0.54 | +1.85 +/- 0.49 | -11.88 +/- 0.59 | +1.91 +/- 0.56 | 50.00 +/- 0.00 |
| swin_t | kcenter | halign100 | 65.42 +/- 0.20 | -10.97 +/- 0.50 | 11.71 +/- 0.11 | +1.32 +/- 0.37 | -12.30 +/- 0.22 | +1.22 +/- 0.30 | 100.00 +/- 0.00 |
| swin_t | kcenter | adaptive100 | 65.27 +/- 0.44 | -10.79 +/- 0.42 | 11.44 +/- 0.45 | +1.35 +/- 0.37 | -12.14 +/- 0.44 | +1.22 +/- 0.40 | 51.78 +/- 1.54 |
| swin_t | spectral_weighted | baseline | 67.31 +/- 0.53 | +9.51 +/- 1.28 | 11.12 +/- 0.45 | +20.74 +/- 0.93 | -11.24 +/- 0.66 | +19.97 +/- 1.08 | n/a |
| swin_t | spectral_weighted | halign50 | 67.98 +/- 0.39 | -9.19 +/- 0.79 | 11.16 +/- 0.50 | +2.91 +/- 0.51 | -12.10 +/- 0.39 | +2.87 +/- 0.39 | 50.00 +/- 0.00 |
| swin_t | spectral_weighted | halign100 | 67.89 +/- 0.46 | -11.33 +/- 0.42 | 12.00 +/- 0.37 | +1.44 +/- 0.44 | -12.76 +/- 0.47 | +1.53 +/- 0.30 | 100.00 +/- 0.00 |
| swin_t | spectral_weighted | adaptive100 | 67.78 +/- 0.20 | -11.17 +/- 0.30 | 11.84 +/- 0.48 | +1.56 +/- 0.31 | -12.73 +/- 0.21 | +1.60 +/- 0.21 | 81.36 +/- 2.09 |

## Best retention-aware alignment vs baseline

Best alignment is selected by `Avg Acc - FM`; deltas are measured against the matching baseline.

| Backbone | Replay selection | Best alignment | Delta Avg Acc | Delta FM | Delta D |
|---|---|---|---:|---:|---:|
| convnext_tiny | random | halign50 | +0.74 | -0.14 | -10.78 |
| convnext_tiny | kcenter | adaptive100 | -0.03 | -0.12 | -5.18 |
| convnext_tiny | spectral_weighted | adaptive100 | +0.66 | +0.28 | -16.77 |
| swin_t | random | halign50 | +0.08 | +0.23 | -15.31 |
| swin_t | kcenter | halign50 | +0.74 | -0.51 | -4.46 |
| swin_t | spectral_weighted | halign50 | +0.67 | +0.04 | -17.84 |

## Paired deltas vs baseline

Deltas are matched by `run_id` within each `backbone x replay selection` group.

| Backbone | Replay selection | Alignment | N | Delta Avg Acc | Delta FM | Delta D | Delta BWT_cal | Delta Net crossing |
|---|---|---|---:|---:|---:|---:|---:|---:|
| convnext_tiny | random | halign50 | 5 | +0.74 +/- 0.36 | -0.14 +/- 0.41 | -10.78 +/- 0.78 | -0.98 +/- 0.40 | -10.53 +/- 0.73 |
| convnext_tiny | random | halign100 | 5 | +1.07 +/- 0.45 | +0.21 +/- 0.46 | -15.38 +/- 1.10 | -1.51 +/- 0.43 | -15.00 +/- 0.96 |
| convnext_tiny | random | adaptive100 | 5 | +0.78 +/- 0.24 | +0.10 +/- 0.30 | -14.92 +/- 1.28 | -1.91 +/- 0.28 | -14.70 +/- 1.14 |
| convnext_tiny | kcenter | halign50 | 5 | +0.15 +/- 0.25 | +0.16 +/- 0.26 | -4.37 +/- 0.49 | -0.20 +/- 0.19 | -4.00 +/- 0.58 |
| convnext_tiny | kcenter | halign100 | 5 | +0.14 +/- 0.15 | +0.55 +/- 0.25 | -5.98 +/- 0.60 | -0.38 +/- 0.55 | -5.22 +/- 0.60 |
| convnext_tiny | kcenter | adaptive100 | 5 | -0.03 +/- 0.38 | -0.12 +/- 0.49 | -5.18 +/- 0.63 | -0.26 +/- 0.67 | -4.54 +/- 0.61 |
| convnext_tiny | spectral_weighted | halign50 | 5 | +0.36 +/- 0.50 | +0.30 +/- 0.63 | -12.85 +/- 0.70 | -1.48 +/- 0.76 | -12.57 +/- 0.55 |
| convnext_tiny | spectral_weighted | halign100 | 5 | +0.64 +/- 0.44 | +0.55 +/- 0.57 | -17.34 +/- 0.50 | -1.79 +/- 0.79 | -17.04 +/- 0.57 |
| convnext_tiny | spectral_weighted | adaptive100 | 5 | +0.66 +/- 0.45 | +0.28 +/- 0.70 | -16.77 +/- 0.46 | -1.95 +/- 0.80 | -16.51 +/- 0.43 |
| swin_t | random | halign50 | 5 | +0.08 +/- 0.61 | +0.23 +/- 0.18 | -15.31 +/- 0.86 | -1.00 +/- 0.44 | -14.30 +/- 0.76 |
| swin_t | random | halign100 | 5 | -0.05 +/- 0.41 | +1.28 +/- 0.46 | -16.81 +/- 0.72 | -1.81 +/- 0.27 | -15.67 +/- 0.71 |
| swin_t | random | adaptive100 | 5 | +0.29 +/- 0.55 | +0.90 +/- 0.46 | -16.58 +/- 0.89 | -1.65 +/- 0.73 | -15.55 +/- 0.85 |
| swin_t | kcenter | halign50 | 5 | +0.74 +/- 0.39 | -0.51 +/- 0.70 | -4.46 +/- 0.94 | +1.48 +/- 0.73 | -2.90 +/- 0.90 |
| swin_t | kcenter | halign100 | 5 | +0.64 +/- 0.50 | -0.11 +/- 0.37 | -4.98 +/- 0.78 | +1.06 +/- 0.56 | -3.58 +/- 0.74 |
| swin_t | kcenter | adaptive100 | 5 | +0.50 +/- 0.12 | -0.37 +/- 0.31 | -4.96 +/- 0.99 | +1.21 +/- 0.30 | -3.59 +/- 1.01 |
| swin_t | spectral_weighted | halign50 | 5 | +0.67 +/- 0.27 | +0.04 +/- 0.34 | -17.84 +/- 1.17 | -0.86 +/- 0.35 | -17.10 +/- 1.25 |
| swin_t | spectral_weighted | halign100 | 5 | +0.58 +/- 0.87 | +0.88 +/- 0.67 | -19.30 +/- 1.05 | -1.53 +/- 0.82 | -18.43 +/- 1.06 |
| swin_t | spectral_weighted | adaptive100 | 5 | +0.47 +/- 0.67 | +0.72 +/- 0.87 | -19.18 +/- 1.05 | -1.49 +/- 0.77 | -18.36 +/- 1.19 |

Reading rule:

- `random` and `kcenter` test whether head alignment is independent of SGFR's spectral selection.
- `D` should fall if the intervention removes diagonal underestimation.
- `Avg Acc` and `FM` decide whether the intervention is useful rather than only diagnostic.
- Ordinary `BWT` is secondary because it can decrease when the diagonal is cleaned.
