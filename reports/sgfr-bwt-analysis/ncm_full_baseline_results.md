# NCM full baseline results

Frozen ConvNeXt-Tiny, cosine nearest-class-mean classifier. NCM is a prototype baseline, so `R_cal`, `D`, `BWT_cal`, and net crossing are not reported.

| Dataset | Runs | Avg Acc | BWT | FM | Gap |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 5 | 65.74 +/- 0.00 | -10.70 +/- 0.00 | 10.70 +/- 0.00 | 14.85 +/- 0.00 |
| CUB-200-2011 | 5 | 58.09 +/- 0.20 | -7.02 +/- 0.16 | 7.02 +/- 0.16 | 9.28 +/- 0.14 |
| Stanford Cars official folders | 5 | 30.78 +/- 0.30 | -10.30 +/- 0.19 | 10.30 +/- 0.19 | 22.65 +/- 0.12 |
| LeafNet | 5 | 76.32 +/- 0.33 | -2.34 +/- 0.08 | 2.34 +/- 0.08 | 3.71 +/- 0.13 |

## Source summaries

- CIFAR-100: `reports/runs/ncm_cifar100_convnext_tiny_cosine/ncm_cifar100_convnext_tiny_cosine_protoeval_results.json`
- CUB-200-2011: `reports/runs/ncm_cub200_convnext_tiny_cosine/ncm_cub200_convnext_tiny_cosine_results.json`
- Stanford Cars: `reports/runs/ncm_stanford_cars_officialfolders_convnext_tiny_cosine/ncm_stanford_cars_convnext_tiny_cosine_results.json`
- LeafNet: `reports/runs/ncm_leafnet_convnext_tiny_cosine/ncm_leafnet_convnext_tiny_cosine_results.json`

## Reading

NCM is strong on LeafNet and competitive as a frozen-feature sanity baseline on CUB-200. Stanford Cars remains the hardest setting: the high Gap indicates that local within-task discrimination is much better than global class discrimination after all classes are introduced. CIFAR-100 has deterministic repeated runs under sequential order, hence zero standard deviation.
