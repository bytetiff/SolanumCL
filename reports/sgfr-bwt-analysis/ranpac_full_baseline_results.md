# RanPAC full baseline results

Frozen ConvNeXt-Tiny with RanPAC random-projection ridge classifier. RanPAC is an analytic classifier baseline, so `R_cal`, `D`, `BWT_cal`, and net crossing are not reported.

| Dataset | Runs | Avg Acc | BWT | FM | Gap |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 5 | 76.38 +/- 0.18 | -8.47 +/- 0.25 | 8.47 +/- 0.25 | 9.65 +/- 0.18 |
| CUB-200-2011 | 5 | 71.31 +/- 0.29 | -5.56 +/- 0.31 | 5.60 +/- 0.37 | 5.30 +/- 0.18 |
| Stanford Cars official folders | 5 | 57.72 +/- 0.35 | -8.27 +/- 0.31 | 8.31 +/- 0.31 | 11.52 +/- 0.37 |
| LeafNet | 5 | 91.12 +/- 0.34 | -2.14 +/- 0.29 | 2.22 +/- 0.31 | 1.01 +/- 0.16 |

## Source Summaries

- CIFAR-100: `reports/runs/ranpac_cifar100_convnext_tiny_p4096/ranpac_cifar100_convnext_tiny_p4096_fixed_ridge1_relu_results.json`
- CUB-200-2011: `reports/runs/ranpac_cub200_convnext_tiny_p4096/ranpac_cub200_convnext_tiny_p4096_results.json`
- Stanford Cars: `reports/runs/ranpac_stanford_cars_officialfolders_convnext_tiny_p4096/ranpac_stanford_cars_convnext_tiny_p4096_results.json`
- LeafNet: `reports/runs/ranpac_leafnet_convnext_tiny_p4096/ranpac_leafnet_convnext_tiny_p4096_results.json`

## Reading

RanPAC is currently the strongest frozen-feature baseline across all four datasets. The gain is especially large on CUB-200-2011 and Stanford Cars, where the random-projection ridge classifier reduces the masked-global Gap much more effectively than NCM, FeCAM, and replay-based linear-head baselines.
