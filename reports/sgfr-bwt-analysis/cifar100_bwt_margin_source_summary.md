# CIFAR-100 BWT Margin Source Summary

All values are percentages or percentage points. The last task is excluded from BWT-related averages.

| Mode | Runs | Avg Acc | BWT | D | BWT_cal | Masked gap | Diag neg margin | Diag old-rival | First replay neg margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| task | 5 | 49.45 +/- 0.41 | 2.01 +/- 0.76 | 0.95 | 1.06 | 42.46 | 49.21 | 86.05 | 47.34 |
| old | 5 | 69.20 +/- 0.16 | 12.64 +/- 0.40 | 21.04 | -8.40 | 33.96 | 40.63 | 85.51 | 19.38 |
| seen | 5 | 67.52 +/- 0.22 | 32.80 +/- 0.24 | 39.72 | -6.92 | 53.79 | 60.33 | 88.64 | 18.64 |

## Interpretation

`D = R_cal[i,i] - R[i,i]` is the cleaned-diagonal correction.

`BWT_cal = R[T-1,i] - R_cal[i,i]` is the residual transfer after replacing the ordinary diagonal with the cleaned diagonal.

`Diag old-rival` is the share of negative global margins whose strongest rival comes from an older task.
