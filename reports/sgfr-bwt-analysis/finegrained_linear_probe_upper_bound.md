# Fine-Grained Frozen-Feature Linear-Probe Upper Bound

## Purpose

This audit estimates how much accuracy is available in the frozen ConvNeXt-Tiny representation before any continual-learning dynamics are introduced.

The probe is **not** a continual-learning method. It trains one offline linear classifier on all train-split frozen features and evaluates once on the held-out test split. Therefore it has no BWT, no forgetting, and no calibrated diagonal.

## Protocol

```text
Backbone: frozen ConvNeXt-Tiny, ImageNet-1K pretrained
Classifier: offline linear head
Optimizer: AdamW
Epochs: 80
LR: 1e-3
Weight decay: 1e-2
Runs: 5
Train feature transform: eval
Test feature transform: eval
```

Dataset splits are the same as in the fine-grained Class-IL experiments:

```text
CUB-200-2011: official train/test split
Stanford Cars: internal stratified 70/30 split from labeled train images, split_seed=42
```

## Results

| Dataset | Train images | Test images | Train Acc | Test Acc |
|---|---:|---:|---:|---:|
| CUB-200-2011 | 5,994 | 5,794 | 98.26 +/- 0.05 | 73.06 +/- 0.09 |
| Stanford Cars | 5,685 | 2,459 | 94.07 +/- 0.11 | 53.27 +/- 0.25 |

Saved artifacts:

```text
reports/runs/linear_probe_cub200_convnext_tiny_e80_eval/linear_probe_results.json
reports/runs/linear_probe_stanford_cars_convnext_tiny_e80_eval/linear_probe_results.json
```

## Additional Checks

### Train-transform control

The first upper-bound run used eval features for the train split. This could have been too favorable because continual runs extract train features from train transforms. A control run with train-transform features shows that this is not the main source of the gap.

| Dataset | Train feature transform | Train Acc | Test Acc |
|---|---|---:|---:|
| CUB-200-2011 | eval | 98.26 +/- 0.05 | 73.06 +/- 0.09 |
| CUB-200-2011 | train | 98.25 +/- 0.05 | 72.95 +/- 0.05 |
| Stanford Cars | eval | 94.07 +/- 0.11 | 53.27 +/- 0.25 |
| Stanford Cars | train | 93.28 +/- 0.05 | 52.14 +/- 0.12 |

Saved additional artifacts:

```text
reports/runs/linear_probe_cub200_convnext_tiny_e80_train/linear_probe_results.json
reports/runs/linear_probe_stanford_cars_convnext_tiny_e80_train/linear_probe_results.json
```

### Dataset validity checks

Unit-smoke checks passed:

```text
python -m unittest tests.test_finegrained_cil_datasets
```

Manual Stanford Cars metadata check:

```text
cars images: 8144
train_perfect_preds labels: 8144
cars_train_annos entries: 8144
filename mismatches: 0
label mismatches: 0
train/test overlap: 0
train classes: 196
test classes: 196
```

Manual CUB check:

```text
metadata images: 11788
train/test overlap: 0
train classes: 200
test classes: 200
```

## Refined Interpretation

The low fine-grained continual-learning scores are not explained by a completely unusable frozen representation. A single offline linear head reaches about `73%` on CUB-200-2011 and `53%` on Stanford Cars.

The better diagnosis is a three-part gap:

```text
1. Representation limit:
   Stanford Cars is harder for the current frozen ConvNeXt-Tiny setup than CUB.
   This is visible even in offline linear-probe accuracy:
   CUB ~= 73%, Cars ~= 53%.

2. Classifier-choice gap:
   NCM/prototype classification is much lower than the offline linear head:
   CUB ~= 58%, Cars ~= 30%.
   This shows that the classifier form matters strongly on these fine-grained datasets.

3. Continual/global-head dynamics:
   DER++ and feature-replay methods remain below the offline linear upper bound.
   DER++ is much stronger than feature-replay rows, but still leaves about 18-21 pp
   on the table relative to the offline linear probe.
```

Current comparison:

| Dataset | Offline linear | NCM | DER++ | Random feature replay | Spectral feature replay |
|---|---:|---:|---:|---:|---:|
| CUB-200-2011 | 73.06 | 58.26 | 54.56 | 39.91 | 40.01 |
| Stanford Cars | 53.27 | 30.20 | 32.62 | 13.40 | 13.15 |

The most likely explanation is therefore not corrupted labels or an unusable backbone. The current evidence points to classifier and continual-update dynamics:

```text
CUB:
  representation is reasonably strong;
  NCM is weaker than linear;
  DER++ is below NCM and far below offline linear;
  feature replay is much weaker than DER++.

Stanford Cars:
  representation itself is weaker than CUB;
  NCM is also weak;
  DER++ recovers some global-head behavior;
  feature replay collapses much more severely.
```

The next useful check is a controlled classifier/update decomposition:

```text
offline linear probe
vs NCM/prototype classifier
vs DER++ global linear head
vs feature-replay global linear head
```

This separates feature quality, classifier choice, and continual update dynamics.
