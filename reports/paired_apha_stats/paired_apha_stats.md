# Paired APHA Seed-Level Statistics

Delta is `APHA - baseline`. Positive Avg Acc means higher final accuracy. Negative Gap and D mean a smaller residual diagonal-underestimation effect.

| Method | Dataset | Metric | Delta mean | 95% CI | p | dz | Direction |
|---|---|---:|---:|---:|---:|---:|---:|
| ER | CIFAR-100 | Avg Acc | 0.96 % | [0.47, 1.46] % | 0.006 | 2.41 | improves |
| ER | CIFAR-100 | Gap | -16.41 pp | [-17.44, -15.37] pp | <0.001 | -19.72 | improves |
| ER | CIFAR-100 | D | -14.99 pp | [-16.10, -13.87] pp | <0.001 | -16.71 | improves |
| ER | CIFAR-100 | BWT_cal | -2.07 pp | [-2.49, -1.66] pp | <0.001 | -6.19 | context |
| ER | CUB-200 | Avg Acc | 3.92 % | [3.36, 4.49] % | <0.001 | 8.60 | improves |
| ER | CUB-200 | Gap | -22.69 pp | [-23.53, -21.84] pp | <0.001 | -33.44 | improves |
| ER | CUB-200 | D | -16.17 pp | [-17.00, -15.35] pp | <0.001 | -24.29 | improves |
| ER | CUB-200 | BWT_cal | -3.09 pp | [-4.11, -2.06] pp | 0.001 | -3.75 | context |
| ER | Stanford Cars | Avg Acc | 2.72 % | [1.78, 3.66] % | 0.001 | 3.60 | improves |
| ER | Stanford Cars | Gap | -8.64 pp | [-9.34, -7.93] pp | <0.001 | -15.21 | improves |
| ER | Stanford Cars | D | -0.61 pp | [-1.77, 0.55] pp | 0.220 | -0.65 | improves |
| ER | Stanford Cars | BWT_cal | -1.88 pp | [-3.09, -0.67] pp | 0.013 | -1.93 | context |
| ER | LeafNet | Avg Acc | 2.44 % | [0.95, 3.93] % | 0.010 | 2.03 | improves |
| ER | LeafNet | Gap | -31.15 pp | [-32.21, -30.08] pp | <0.001 | -36.34 | improves |
| ER | LeafNet | D | -27.99 pp | [-29.11, -26.87] pp | <0.001 | -31.02 | improves |
| ER | LeafNet | BWT_cal | -2.77 pp | [-3.48, -2.05] pp | <0.001 | -4.80 | context |
| DER++ | CIFAR-100 | Avg Acc | 0.24 % | [0.02, 0.46] % | 0.037 | 1.38 | improves |
| DER++ | CIFAR-100 | Gap | -2.73 pp | [-3.23, -2.23] pp | <0.001 | -6.83 | improves |
| DER++ | CIFAR-100 | D | -2.35 pp | [-3.06, -1.63] pp | <0.001 | -4.09 | improves |
| DER++ | CIFAR-100 | BWT_cal | 0.04 pp | [-0.42, 0.50] pp | 0.820 | 0.11 | context |
| DER++ | CUB-200 | Avg Acc | 5.54 % | [5.02, 6.06] % | <0.001 | 13.16 | improves |
| DER++ | CUB-200 | Gap | -18.13 pp | [-18.85, -17.41] pp | <0.001 | -31.23 | improves |
| DER++ | CUB-200 | D | -13.81 pp | [-15.69, -11.92] pp | <0.001 | -9.12 | improves |
| DER++ | CUB-200 | BWT_cal | -0.63 pp | [-1.79, 0.53] pp | 0.208 | -0.67 | context |
| DER++ | Stanford Cars | Avg Acc | 2.88 % | [2.22, 3.55] % | <0.001 | 5.41 | improves |
| DER++ | Stanford Cars | Gap | -8.20 pp | [-8.76, -7.63] pp | <0.001 | -18.09 | improves |
| DER++ | Stanford Cars | D | -1.30 pp | [-2.78, 0.17] pp | 0.070 | -1.10 | improves |
| DER++ | Stanford Cars | BWT_cal | -1.09 pp | [-2.64, 0.45] pp | 0.121 | -0.88 | context |
| DER++ | LeafNet | Avg Acc | 1.74 % | [0.16, 3.32] % | 0.038 | 1.37 | improves |
| DER++ | LeafNet | Gap | -12.36 pp | [-13.53, -11.20] pp | <0.001 | -13.17 | improves |
| DER++ | LeafNet | D | -9.63 pp | [-10.36, -8.90] pp | <0.001 | -16.34 | improves |
| DER++ | LeafNet | BWT_cal | -1.22 pp | [-1.66, -0.78] pp | 0.002 | -3.44 | context |

## Notes

- The paired key is `seed` when available, otherwise `run_id`.
- p-values are two-sided paired t-tests over the five seed-level deltas.
- These tests support the direction and uncertainty of APHA deltas; they do not make a state-of-the-art claim.
