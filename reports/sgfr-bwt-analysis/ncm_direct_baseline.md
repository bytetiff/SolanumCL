# Direct NCM baseline

Purpose: test whether the observed head-alignment story is specific to SGFR's linear replay head, or whether a frozen-feature prototype readout shows similar global class-competition issues.

## Baseline definition

The baseline is frozen-feature nearest-class-mean classification:

```text
backbone: frozen ImageNet ConvNeXt-Tiny
classifier: nearest class mean
metric: cosine
prototype source: full current-task train set
prototype memory: one mean vector per seen class
prototype transform: eval / center-crop
dataset: Seq-CIFAR-100
tasks: 10 x 10 classes
```

This is not a replay-buffer method. It stores one prototype per seen class, so it should be read as a direct classifier/readout control rather than a memory-matched SGFR competitor.

## First runs

ConvNeXt-Tiny command:

```powershell
.\venv\Scripts\python.exe scripts\analysis\evaluate_cifar100_ncm.py `
  --runs 1 `
  --backbone convnext_tiny `
  --metric cosine `
  --n-tasks 10 `
  --batch-size 128 `
  --device xpu `
  --prototype-transform eval `
  --save-dir reports\runs\ncm_cifar100_convnext_tiny_cosine_protoeval_smoke
```

Result:

| Method | Backbone | Avg Acc | BWT | FM | Mean masked-global gap |
|---|---|---:|---:|---:|---:|
| NCM full prototypes | ConvNeXt-Tiny | 65.74 | -10.70 | 10.70 | 14.85 |
| NCM full prototypes | Swin-T | 63.29 | -10.99 | 10.99 | 15.70 |

Swin-T command:

```powershell
.\venv\Scripts\python.exe scripts\analysis\evaluate_cifar100_ncm.py `
  --runs 1 `
  --backbone swin_t `
  --metric cosine `
  --n-tasks 10 `
  --batch-size 128 `
  --device xpu `
  --prototype-transform eval `
  --save-dir reports\runs\ncm_cifar100_swin_t_cosine_protoeval_smoke
```

ConvNeXt-Tiny per-task diagonal gap:

| Task | Global diagonal | Masked diagonal | Gap |
|---:|---:|---:|---:|
| 0 | 93.00 | 93.00 | 0.00 |
| 1 | 86.70 | 92.40 | 5.70 |
| 2 | 83.00 | 91.90 | 8.90 |
| 3 | 76.50 | 89.30 | 12.80 |
| 4 | 73.70 | 89.40 | 15.70 |
| 5 | 68.50 | 83.90 | 15.40 |
| 6 | 67.70 | 87.60 | 19.90 |
| 7 | 68.50 | 88.70 | 20.20 |
| 8 | 74.80 | 92.80 | 18.00 |
| 9 | 61.30 | 93.20 | 31.90 |

Swin-T per-task diagonal gap:

| Task | Global diagonal | Masked diagonal | Gap |
|---:|---:|---:|---:|
| 0 | 92.40 | 92.40 | 0.00 |
| 1 | 83.70 | 89.20 | 5.50 |
| 2 | 78.50 | 88.90 | 10.40 |
| 3 | 75.30 | 89.50 | 14.20 |
| 4 | 72.10 | 87.50 | 15.40 |
| 5 | 67.10 | 84.10 | 17.00 |
| 6 | 67.00 | 87.60 | 20.60 |
| 7 | 63.50 | 87.30 | 23.80 |
| 8 | 71.90 | 90.70 | 18.80 |
| 9 | 60.30 | 91.60 | 31.30 |

Saved result:

```text
reports/runs/ncm_cifar100_convnext_tiny_cosine_protoeval_smoke/ncm_cifar100_convnext_tiny_cosine_protoeval_results.json
reports/runs/ncm_cifar100_swin_t_cosine_protoeval_smoke/ncm_cifar100_swin_t_cosine_protoeval_results.json
```

## Interpretation

NCM is lower than SGFR with post-task head alignment on ConvNeXt-Tiny, but it is useful as a control. It shows a substantial masked-global gap even without SGFR's learned linear head:

```text
ConvNeXt-Tiny mean gap = 14.85 pp
Swin-T mean gap = 15.70 pp
```

So the global-vs-masked mismatch is not only an artifact of SGFR replay training. It also appears when the readout is a simple prototype classifier over frozen features.

This does not prove that post-task head alignment transfers to NCM, because NCM has no trainable head in this form. It supports a narrower claim:

```text
Frozen representations can be internally separable by task while still globally misaligned across all seen classes.
```

## Next direct-baseline checks

1. Run the same NCM evaluator for `swin_t`.
2. Run `metric=euclidean` as a sanity check.
3. Add a memory-matched variant where prototypes are computed only from the replay buffer, not full train sets.
4. Compare against FeCAM/analytic classifier baselines with the same BWT diagnostic where possible.
