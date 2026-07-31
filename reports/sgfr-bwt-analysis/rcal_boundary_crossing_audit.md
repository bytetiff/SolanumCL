# R_cal Boundary-Crossing Audit

This audit checks whether the cleaned-diagonal gain D is explained by actual global-margin sign changes after replay-only head calibration.

Definitions:

`D = R_cal[i,i] - R[i,i]`.

`neg->pos` is the share of samples whose global margin changed from negative to positive.

`pos->neg` is the reverse crossing.

`net crossing = neg->pos - pos->neg`.

If the implementation is consistent, `D` and `positive_rate_gain` should be almost identical up to rounding.

## Summary

| Mode | Runs | D | neg->pos | pos->neg | net crossing | margin gain | abs(D - pos_gain) | corr(D, net) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| task | 5 | 0.95 +/- 1.22 | 1.91 | 1.02 | 0.89 | 0.15 | 0.01 | 1.00 |
| old | 5 | 21.04 +/- 9.93 | 20.96 | 0.24 | 20.72 | 1.46 | 0.03 | 1.00 |
| seen | 5 | 39.72 +/- 14.60 | 39.46 | 0.10 | 39.36 | 2.58 | 0.02 | 1.00 |

## task

Source: `reports\runs\sgfr_cifar100_rcal_task_bcross\sgfr_cifar100_rlstask_rcal200_results.json`.

| Task | D | neg->pos | pos->neg | net crossing | mean margin gain |
|---|---:|---:|---:|---:|---:|
| task_00 | -0.38 | 0.42 | 0.84 | -0.42 | 0.63 |
| task_01 | -0.62 | 1.54 | 2.08 | -0.54 | 0.16 |
| task_02 | 1.12 | 2.22 | 1.20 | 1.02 | 0.15 |
| task_03 | 0.86 | 1.86 | 0.94 | 0.92 | 0.15 |
| task_04 | 1.68 | 2.46 | 0.94 | 1.52 | 0.11 |
| task_05 | 1.94 | 2.72 | 0.88 | 1.84 | 0.01 |
| task_06 | 0.68 | 1.76 | 1.10 | 0.66 | 0.01 |
| task_07 | 1.90 | 2.10 | 0.36 | 1.74 | 0.08 |
| task_08 | 1.36 | 2.10 | 0.86 | 1.24 | 0.03 |

corr(D, net crossing) = 1.00

corr(D, neg->pos) = 0.84

corr(D, mean margin gain) = -0.63

## old

Source: `reports\runs\sgfr_cifar100_rcal_old_bcross\sgfr_cifar100_rcal200_results.json`.

| Task | D | neg->pos | pos->neg | net crossing | mean margin gain |
|---|---:|---:|---:|---:|---:|
| task_00 | -0.38 | 0.42 | 0.84 | -0.42 | 0.63 |
| task_01 | 10.54 | 10.80 | 0.56 | 10.24 | 1.13 |
| task_02 | 19.40 | 19.06 | 0.16 | 18.90 | 1.53 |
| task_03 | 18.94 | 18.72 | 0.00 | 18.72 | 1.54 |
| task_04 | 27.12 | 26.90 | 0.10 | 26.80 | 1.59 |
| task_05 | 33.80 | 33.60 | 0.06 | 33.54 | 2.12 |
| task_06 | 27.50 | 27.04 | 0.02 | 27.02 | 1.53 |
| task_07 | 25.48 | 25.08 | 0.00 | 25.08 | 1.48 |
| task_08 | 26.98 | 27.00 | 0.42 | 26.58 | 1.65 |

corr(D, net crossing) = 1.00

corr(D, neg->pos) = 1.00

corr(D, mean margin gain) = 0.94

## seen

Source: `reports\runs\sgfr_cifar100_rcal_seen_bcross\sgfr_cifar100_rlsseen_rcal200_results.json`.

| Task | D | neg->pos | pos->neg | net crossing | mean margin gain |
|---|---:|---:|---:|---:|---:|
| task_00 | -0.38 | 0.42 | 0.84 | -0.42 | 0.63 |
| task_01 | 47.58 | 47.20 | 0.04 | 47.16 | 3.39 |
| task_02 | 46.74 | 46.38 | 0.00 | 46.38 | 3.20 |
| task_03 | 38.66 | 38.44 | 0.00 | 38.44 | 2.88 |
| task_04 | 47.64 | 47.30 | 0.02 | 47.28 | 2.75 |
| task_05 | 48.20 | 47.72 | 0.00 | 47.72 | 3.11 |
| task_06 | 44.76 | 44.38 | 0.00 | 44.38 | 2.41 |
| task_07 | 39.60 | 39.20 | 0.00 | 39.20 | 2.31 |
| task_08 | 44.68 | 44.10 | 0.00 | 44.10 | 2.52 |

corr(D, net crossing) = 1.00

corr(D, neg->pos) = 1.00

corr(D, mean margin gain) = 0.93
