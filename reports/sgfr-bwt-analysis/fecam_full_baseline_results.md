# FeCAM full baseline results

Frozen ConvNeXt-Tiny with FeCAM Mahalanobis nearest-class classifier. FeCAM is a prototype/covariance classifier, so `R_cal`, `D`, `BWT_cal`, and net crossing are not reported.

| Dataset | Runs | Avg Acc | BWT | FM | Gap |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 5 | 72.58 +/- 0.11 | -8.60 +/- 0.10 | 8.60 +/- 0.10 | 11.55 +/- 0.18 |
| CUB-200-2011 | 5 | 64.07 +/- 0.28 | -6.54 +/- 0.14 | 6.54 +/- 0.14 | 7.38 +/- 0.17 |
| Stanford Cars official folders | 5 | 44.07 +/- 0.45 | -9.57 +/- 0.23 | 9.57 +/- 0.23 | 18.66 +/- 0.23 |
| LeafNet | 5 | 90.18 +/- 0.26 | -0.52 +/- 0.08 | 0.52 +/- 0.08 | 2.40 +/- 0.15 |

## Source summaries

- CIFAR-100: `reports/runs/fecam_cifar100_convnext_tiny/fecam_cifar100_results.json`
- CUB-200-2011: `reports/runs/fecam_cub200_convnext_tiny/fecam_cub200_results.json`
- Stanford Cars: `reports/runs/fecam_stanford_cars_officialfolders_convnext_tiny/fecam_stanford_cars_results.json`
- LeafNet: `reports/runs/fecam_leafnet_convnext_tiny_imgnet/fecam_leafnet_imgnet_results.json`

## Reading

FeCAM improves over NCM on all four datasets, with the largest absolute gains on LeafNet and Stanford Cars. The remaining high Gap on Stanford Cars shows that covariance-aware prototypes help substantially, but global fine-grained class competition is still the hardest setting.
