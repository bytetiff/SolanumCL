# Post-task head alignment step sweep

Protocol: Seq-CIFAR-100, `spectral_weighted`, `budget=50`, `epochs=20`, `replay_loss_scope=old`, `new_loss_scope=task`, frozen backbone, `R_cal=200`.

| Backbone | Method | Avg Acc | BWT | FM | D | BWT_cal | Net crossing |
|---|---:|---:|---:|---:|---:|---:|---:|
| convnext_tiny | baseline | 69.20 +/- 0.17 | +12.64 +/- 0.45 | 9.04 +/- 0.30 | +21.04 | -8.40 | +20.71 |
| convnext_tiny | halign25 | 69.55 +/- 0.13 | +4.63 +/- 0.76 | 9.16 +/- 0.40 | +13.90 | -9.27 | +13.52 |
| convnext_tiny | halign50 | 69.55 +/- 0.37 | -1.25 +/- 0.66 | 9.16 +/- 0.59 | +8.42 | -9.68 | +8.40 |
| convnext_tiny | halign100 | 70.12 +/- 0.36 | -6.76 +/- 0.53 | 9.50 +/- 0.49 | +3.31 | -10.08 | +3.28 |
| convnext_tiny | halign200 | 69.71 +/- 0.22 | -9.98 +/- 0.54 | 10.58 +/- 0.48 | +1.26 | -11.24 | +1.22 |
| resnet50 | baseline | 49.66 +/- 0.51 | -31.94 +/- 1.27 | 31.95 +/- 1.27 | -0.79 | -31.15 | -3.38 |
| resnet50 | halign25 | 57.89 +/- 0.54 | -19.20 +/- 1.04 | 20.08 +/- 1.05 | +2.14 | -21.34 | +0.26 |
| resnet50 | halign50 | 62.06 +/- 0.32 | -11.39 +/- 0.61 | 13.29 +/- 0.34 | +4.18 | -15.57 | +3.34 |
| resnet50 | halign100 | 62.45 +/- 0.43 | -12.10 +/- 0.76 | 13.87 +/- 0.58 | +3.14 | -15.24 | +3.19 |
| resnet50 | halign200 | 62.81 +/- 0.26 | -14.24 +/- 0.58 | 14.99 +/- 0.52 | +1.57 | -15.80 | +1.79 |
| swin_t | baseline | 67.31 +/- 0.53 | +9.51 +/- 1.28 | 11.12 +/- 0.45 | +20.74 | -11.24 | +19.97 |
| swin_t | halign25 | 67.83 +/- 0.09 | -3.93 +/- 0.87 | 10.61 +/- 0.43 | +7.76 | -11.69 | +7.57 |
| swin_t | halign50 | 68.04 +/- 0.22 | -8.82 +/- 0.41 | 11.03 +/- 0.20 | +3.12 | -11.94 | +3.17 |
| swin_t | halign100 | 67.89 +/- 0.42 | -11.10 +/- 0.70 | 11.92 +/- 0.75 | +1.45 | -12.56 | +1.35 |
| swin_t | halign200 | 67.90 +/- 0.25 | -12.47 +/- 0.52 | 12.69 +/- 0.43 | +0.56 | -13.02 | +0.76 |

Interpretation guide:

- A useful method-level intervention should improve `Avg Acc` and reduce `FM`.
- A diagnostic confirmation of diagonal underestimation should reduce `D` and net crossing.
- Standard `BWT` is secondary because it can fall when the diagonal is no longer underestimated.
