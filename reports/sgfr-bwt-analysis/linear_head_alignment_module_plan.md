# Adaptive short head alignment as a linear-head module

This note isolates the short head-tuning method from method-specific replay baselines. It should be described as a post-task module for methods that keep a trainable linear classifier over frozen features.

## Scope

Applicable:

- DER++ with a growing linear head.
- Protocol-adapted CeCR with a growing linear head.
- Other replay methods if they expose frozen features, a replay buffer, and a trainable linear head.

Not directly applicable:

- NCM, FeCAM, and RanPAC as native methods, because their classifiers are prototype, covariance, or analytic ridge classifiers rather than SGD-trained linear heads.

## Module

After task `j`:

1. Evaluate current-task strict accuracy with the global seen-class head.
2. Evaluate current-task masked accuracy inside the current task classes.
3. Compute the misalignment gap:

   ```text
   gap_j = masked_acc_j - strict_acc_j
   ```

4. Add current-task examples to the replay buffer.
5. Choose the number of replay-only head-tuning steps:

   ```text
   scale_j = clip((gap_j - gap_low) / (gap_high - gap_low), 0, 1)
   K_j = ceil(scale_j * K_max)
   ```

6. Freeze the feature extractor and tune only the linear head on replay-buffer features for `K_j` steps.

Default tested gate:

```text
K_max=100
gap_low=10
gap_high=35
head_lr=3e-4
gap_source=current_task_train
```

## Current Evidence

Available complete pairs:

| Dataset | Base | Module | Avg Acc | BWT | FM | Gap | D | BWT_cal |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100 | DER++ | off | 71.90 | -5.65 | 9.07 | 17.39 | +4.23 | -10.30 |
| CIFAR-100 | DER++ | adaptive100 | 72.14 | -8.38 | 9.23 | 14.66 | +1.89 | -10.26 |
| CUB-200-2011 | DER++ | off | 54.56 | +29.92 | 2.81 | 48.12 | +28.56 | +3.37 |
| CUB-200-2011 | DER++ | adaptive100 | 60.11 | +17.49 | 2.42 | 29.99 | +14.75 | +2.74 |
| Stanford Cars | DER++ | off | 36.04 | +25.37 | 3.95 | 53.69 | +15.29 | +10.08 |
| Stanford Cars | DER++ | adaptive100 | 38.92 | +22.98 | 3.52 | 45.50 | +13.98 | +8.99 |

Paired deltas:

| Dataset | Delta Avg Acc | Delta BWT | Delta FM | Delta Gap | Delta D | Delta BWT_cal |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100 | +0.24 | -2.73 | +0.16 | -2.73 | -2.34 | +0.04 |
| CUB-200-2011 | +5.55 | -12.43 | -0.39 | -18.13 | -13.81 | -0.63 |
| Stanford Cars | +2.88 | -2.39 | -0.43 | -8.19 | -1.31 | -1.09 |

Interpretation: on CIFAR-100 the module reduces the residual diagonal correction `D` and the masked-global `Gap`, but the accuracy gain is small. On CUB-200-2011 the same mechanism gives a much larger accuracy gain while also sharply reducing `Gap` and `D`. On Stanford Cars the gain is smaller than on CUB, but still consistent: accuracy improves, forgetting decreases, and both `Gap` and `D` move in the expected direction. This is now multi-dataset evidence for the module as a transfer-safe correction for replay methods with trainable linear heads.

Base runs still available without the module:

| Dataset | Method | Avg Acc | BWT | FM | Gap | D | BWT_cal |
|---|---|---:|---:|---:|---:|---:|---:|
| LeafNet | DER++ | 84.65 | +18.92 | 1.66 | 25.90 | +16.90 | +2.35 |

LeafNet is the remaining most important module test, because its base `Gap` and `D` are still large.

## Next Runs

Run DER++ with adaptive short head alignment on the remaining missing dataset first. Keep `R_cal=200` for diagnostic continuity.

### CUB-200-2011

Completed:

```text
reports/runs/derpp_cub200_adapthalign100_gap10-35/derpp_cub200_rcal200_adapthalign100_gap10-35_results.json
```

```powershell
.\venv\Scripts\python.exe scripts\train\train_derpp_finegrained.py `
  --dataset cub200 --runs 5 --n-tasks 10 `
  --buffer-size 5000 --epochs 30 --lr 3e-4 `
  --alpha 0.5 --beta 0.5 --batch-size 64 --device xpu `
  --class-order sequential `
  --calibrate-diagonal --calibration-steps 200 `
  --adaptive-head-alignment --head-alignment-steps 100 `
  --head-alignment-gap-low 10 --head-alignment-gap-high 35 `
  --resume `
  --save-dir reports\runs\derpp_cub200_adapthalign100_gap10-35
```

### Stanford Cars official folders

Completed:

```text
reports/runs/derpp_stanford_cars_officialfolders_adapthalign100_gap10-35/derpp_stanford_cars_rcal200_adapthalign100_gap10-35_results.json
```

```powershell
.\venv\Scripts\python.exe scripts\train\train_derpp_finegrained.py `
  --dataset stanford_cars --stanford-cars-split-policy official_class_folders `
  --runs 5 --n-tasks 14 `
  --buffer-size 5000 --epochs 30 --lr 3e-4 `
  --alpha 0.5 --beta 0.5 --batch-size 64 --device xpu `
  --class-order sequential `
  --calibrate-diagonal --calibration-steps 200 `
  --adaptive-head-alignment --head-alignment-steps 100 `
  --head-alignment-gap-low 10 --head-alignment-gap-high 35 `
  --resume `
  --save-dir reports\runs\derpp_stanford_cars_officialfolders_adapthalign100_gap10-35
```

### LeafNet

```powershell
.\venv\Scripts\python.exe scripts\train\train_derpp_leafnet.py `
  --runs 5 --imagenet-only `
  --buffer-size 5000 --epochs 30 --lr 3e-4 `
  --alpha 0.5 --beta 0.5 --batch-size 64 --device xpu `
  --calibrate-diagonal --calibration-steps 200 `
  --adaptive-head-alignment --head-alignment-steps 100 `
  --head-alignment-gap-low 10 --head-alignment-gap-high 35 `
  --resume `
  --save-dir reports\runs\derpp_leafnet_imgnet_adapthalign100_gap10-35
```

## Secondary Runs

CeCR is available with the same flags, but the current CIFAR-100 clean result is weak:

```text
CeCR CIFAR-100: Avg Acc=55.97, FM=40.15, Gap=2.36, D=-3.22
```

Because its failure mode is severe forgetting rather than a large positive head-alignment correction, DER++ should be completed first. CeCR+alignment can be a secondary ablation, not the first proof target.

## Success Criterion

For each base method and dataset, report the paired difference:

```text
delta Avg Acc
delta FM
delta Gap
delta D
delta BWT_cal
mean effective K
```

The strongest claim is not "beats RanPAC". The defensible claim is:

```text
The module reduces measurable linear-head misalignment in replay methods with trainable heads, and can improve accuracy when the base method has a large positive Gap/D.
```
