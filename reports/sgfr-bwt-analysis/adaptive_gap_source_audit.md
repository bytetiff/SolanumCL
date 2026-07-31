# Adaptive head-alignment gap-source audit

Protocol: Seq-CIFAR-100, adaptive post-task head alignment, `Kmax=100`, `gap=10..35`, frozen backbone, `budget=50`, `epochs=20`, `replay_loss_scope=old`, `new_loss_scope=task`, `R_cal=200`.

`gap_source=test` is diagnostic/oracle-style. `gap_source=train` is leakage-safe for a method claim.

| Backbone | Replay selection | Gap source | Avg Acc | BWT | FM | D | BWT_cal | Net crossing | Mean gap | Mean K | Mean scale |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| convnext_tiny | spectral_weighted | test | 69.86 +/- 0.36 | -6.08 +/- 0.62 | 9.31 +/- 0.49 | +4.27 +/- 0.38 | -10.35 +/- 0.39 | +4.20 +/- 0.45 | +36.51 +/- 0.52 | 77.92 +/- 0.86 | 0.78 +/- 0.01 |
| convnext_tiny | spectral_weighted | train | 70.08 +/- 0.28 | -6.41 +/- 0.23 | 9.05 +/- 0.36 | +3.85 +/- 0.29 | -10.26 +/- 0.41 | +3.88 +/- 0.27 | +37.16 +/- 0.62 | 78.08 +/- 0.85 | 0.78 +/- 0.01 |
| swin_t | spectral_weighted | test | 67.78 +/- 0.20 | -11.17 +/- 0.30 | 11.84 +/- 0.48 | +1.56 +/- 0.31 | -12.73 +/- 0.21 | +1.60 +/- 0.21 | +35.11 +/- 1.19 | 81.36 +/- 2.09 | 0.81 +/- 0.02 |
| swin_t | spectral_weighted | train | 68.01 +/- 0.16 | -11.21 +/- 0.33 | 11.91 +/- 0.31 | +1.56 +/- 0.26 | -12.77 +/- 0.37 | +1.56 +/- 0.24 | +36.32 +/- 0.54 | 82.48 +/- 0.91 | 0.82 +/- 0.01 |

## Paired train-minus-test deltas

Deltas are matched by `run_id`. Small deltas indicate that the leakage-safe train gate tracks the diagnostic test gate.

| Backbone | Replay selection | N | Delta Avg Acc | Delta FM | Delta D | Delta BWT_cal | Delta Net crossing | Delta mean gap | Delta mean K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| convnext_tiny | spectral_weighted | 5 | +0.22 +/- 0.50 | -0.26 +/- 0.52 | -0.42 +/- 0.40 | +0.09 +/- 0.54 | -0.32 +/- 0.60 | +0.66 +/- 0.44 | +0.16 +/- 0.51 |
| swin_t | spectral_weighted | 5 | +0.23 +/- 0.29 | +0.07 +/- 0.53 | +0.00 +/- 0.53 | -0.04 +/- 0.49 | -0.04 +/- 0.35 | +1.21 +/- 0.90 | +1.12 +/- 1.30 |

Reading rule:

- If train-source `Mean K`, `D`, and `Avg Acc` are close to test-source values, adaptive alignment can be treated as method-safe.
- If train-source behavior diverges strongly, adaptive alignment remains diagnostic unless the gate is redesigned.
- Ordinary `BWT` is secondary because it changes when the diagonal is cleaned.
