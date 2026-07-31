# Baseline comparison on 4 datasets

All rows use frozen ConvNeXt-Tiny features unless the source summary says otherwise. Values are mean +/- sample std over 5 runs.

`Gap` is the masked-global diagonal gap. `R_cal`, `D`, `BWT_cal`, and net crossing are not defined for prototype or analytic classifiers such as NCM, FeCAM, and RanPAC.

## Main Baselines

| Dataset | Method | Avg Acc | BWT | FM | Gap |
|---|---|---:|---:|---:|---:|
| CIFAR-100 | NCM | 65.74 +/- 0.00 | -10.70 +/- 0.00 | 10.70 +/- 0.00 | 14.85 +/- 0.00 |
| CIFAR-100 | FeCAM | 72.58 +/- 0.11 | -8.60 +/- 0.10 | 8.60 +/- 0.10 | 11.55 +/- 0.18 |
| CIFAR-100 | RanPAC | 76.38 +/- 0.18 | -8.47 +/- 0.25 | 8.47 +/- 0.25 | 9.65 +/- 0.18 |
| CIFAR-100 | DER++ | 71.90 +/- 0.30 | -5.65 +/- 0.33 | 9.07 +/- 0.25 | 17.39 +/- 0.38 |
| CUB-200-2011 | NCM | 58.09 +/- 0.20 | -7.02 +/- 0.16 | 7.02 +/- 0.16 | 9.28 +/- 0.14 |
| CUB-200-2011 | FeCAM | 64.07 +/- 0.28 | -6.54 +/- 0.14 | 6.54 +/- 0.14 | 7.38 +/- 0.17 |
| CUB-200-2011 | RanPAC | 71.31 +/- 0.29 | -5.56 +/- 0.31 | 5.60 +/- 0.37 | 5.30 +/- 0.18 |
| CUB-200-2011 | DER++ | 54.56 +/- 0.12 | +29.92 +/- 0.38 | 2.81 +/- 0.32 | 48.12 +/- 0.39 |
| CUB-200-2011 | Random replay | 39.91 +/- 0.74 | +21.36 +/- 0.74 | 1.51 +/- 0.42 | n/a |
| CUB-200-2011 | Spectral replay | 40.01 +/- 0.20 | +21.93 +/- 0.61 | 1.68 +/- 0.63 | n/a |
| Stanford Cars | NCM | 30.78 +/- 0.30 | -10.30 +/- 0.19 | 10.30 +/- 0.19 | 22.65 +/- 0.12 |
| Stanford Cars | FeCAM | 44.07 +/- 0.45 | -9.57 +/- 0.23 | 9.57 +/- 0.23 | 18.66 +/- 0.23 |
| Stanford Cars | RanPAC | 57.72 +/- 0.35 | -8.27 +/- 0.31 | 8.31 +/- 0.31 | 11.52 +/- 0.37 |
| Stanford Cars | DER++ | 36.04 +/- 0.05 | +25.37 +/- 0.13 | 3.95 +/- 0.31 | 53.69 +/- 0.33 |
| Stanford Cars | Random replay | 15.80 +/- 0.34 | -6.74 +/- 0.32 | 12.95 +/- 0.32 | n/a |
| LeafNet | NCM | 76.32 +/- 0.33 | -2.34 +/- 0.08 | 2.34 +/- 0.08 | 3.71 +/- 0.13 |
| LeafNet | FeCAM | 90.18 +/- 0.26 | -0.52 +/- 0.08 | 0.52 +/- 0.08 | 2.40 +/- 0.15 |
| LeafNet | RanPAC | 91.12 +/- 0.34 | -2.14 +/- 0.29 | 2.22 +/- 0.31 | 1.01 +/- 0.16 |
| LeafNet | DER++ | 84.65 +/- 0.89 | +18.92 +/- 0.53 | 1.66 +/- 0.24 | 25.90 +/- 1.06 |

## Head-Calibration Audit Fields

These fields are available only for methods with a trainable linear head and replay-based diagnostic calibration. They should not be compared to NCM/FeCAM/RanPAC as if they were native prototype or analytic-classifier metrics.

| Dataset | Method | D | BWT_cal | Net crossing |
|---|---|---:|---:|---:|
| CIFAR-100 | DER++ | +4.23 +/- 0.38 | -10.30 +/- 0.28 | +4.23 +/- 0.38 |
| CUB-200-2011 | DER++ | +28.56 +/- 1.02 | +3.37 +/- 0.71 | +28.56 +/- 1.02 |
| Stanford Cars | DER++ | +15.29 +/- 0.43 | +10.08 +/- 0.40 | +15.29 +/- 0.43 |
| LeafNet | DER++ | +16.90 +/- 1.00 | +2.35 +/- 0.32 | +16.90 +/- 1.00 |

## Current Reading

RanPAC is now the strongest frozen-feature baseline by average accuracy on all four datasets. It also gives the smallest Gap on every dataset in the main table, which means the analytic random-projection ridge classifier aligns the seen classes globally better than NCM, FeCAM, and the replay-based linear-head baselines in this protocol.

DER++ gives positive BWT on CUB-200, Stanford Cars, and LeafNet, but its Gap and diagnostic head-calibration corrections are large. This suggests that its final accuracy is not limited only by retention; global classifier alignment remains a major factor.

The fine-grained random/spectral replay rows are currently incomplete across datasets and should be treated as an auxiliary replay-selection audit, not as a full 4-dataset baseline family yet.

## Source Summaries

- NCM: `reports/sgfr-bwt-analysis/ncm_full_baseline_results.md`
- FeCAM: `reports/sgfr-bwt-analysis/fecam_full_baseline_results.md`
- RanPAC: `reports/sgfr-bwt-analysis/ranpac_full_baseline_results.md`
- DER++ CIFAR-100: `reports/runs/derpp_cifar100_diag/derpp_cifar100_rcal200_results.json`
- DER++ CUB-200-2011: `reports/runs/derpp_cub200_diag/derpp_cub200_rcal200_results.json`
- DER++ Stanford Cars: `reports/runs/derpp_stanford_cars_officialfolders_diag_v2/derpp_stanford_cars_rcal200_results.json`
- DER++ LeafNet: `reports/runs/derpp_leafnet_diag/derpp_leafnet_rcal200_results.json`
