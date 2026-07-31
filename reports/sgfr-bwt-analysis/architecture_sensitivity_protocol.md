# Architecture Sensitivity Protocol

Status: ready to run.

This audit tests whether the `boundary_spectral` signal depends on the frozen feature extractor.

The current evidence uses CIFAR-100 with a frozen ConvNeXt-Tiny ImageNet-1k backbone. Task-order sensitivity has already been checked across shuffled CIFAR-100 orders. The remaining robustness risk is that the observed retention gain is specific to ConvNeXt feature geometry.

## Question

Does `boundary_spectral` still improve retention-oriented metrics when the frozen feature extractor changes?

The claim under audit is narrow:

```text
Adding a small near-boundary quota to spectral replay can improve retention metrics without increasing ordinary BWT through a larger diagonal artifact.
```

This is not a claim that `boundary_spectral` is universally better in average accuracy.

## Controlled Variables

Keep fixed:

```text
dataset              CIFAR-100
n_tasks              10
budget               50 exemplars per class
epochs               20
replay_loss_scope    old
new_loss_scope       task
calibrate_diagonal   true
calibration_steps    200
class_order          sequential
```

Change only:

```text
backbone
replay selection strategy
boundary_ratio
```

## Main Comparison

Run the same three replay-selection modes under a second frozen ImageNet backbone:

```text
spectral_weighted
boundary_spectral, boundary_ratio=0.2
boundary_spectral, boundary_ratio=0.3
```

The main architecture targets should be comparable to ConvNeXt-Tiny in parameter count:

| Backbone | Approx. params | Feature dim | Role |
|---|---:|---:|---|
| `convnext_tiny` | 27.9M | 768 | current baseline |
| `resnet34` | 21.8M | 512 | smaller CNN control |
| `resnet50` | 25.6M | 2048 | closest CNN-size control |
| `swin_t` | 28.3M | 768 | closest transformer-style control |

`resnet18` is supported only as a fast sanity check. It is not the main comparable-backbone audit because it is much smaller than ConvNeXt-Tiny.

## Command

```powershell
.\scripts\experiment\run_sgfr_cifar100_architecture_audit.ps1 -Python .\venv\Scripts\python.exe -Runs 3 -Backbones resnet50,swin_t -Device xpu -LogLevel normal
```

Optional stronger check:

```powershell
.\scripts\experiment\run_sgfr_cifar100_architecture_audit.ps1 -Python .\venv\Scripts\python.exe -Runs 3 -Backbones resnet34,resnet50,swin_t -Device xpu -LogLevel normal
```

## Success Criteria

`boundary_spectral` is supported across architectures only if it improves or preserves:

```text
Avg Acc
FM
BWT_cal
```

relative to `spectral_weighted` on the same backbone.

It should not be considered successful if it only increases ordinary BWT while increasing:

```text
D = R_cal[i,i] - R[i,i]
net boundary crossing
```

That would mean the method is again inflating the diagonal correction rather than improving retention.

## Interpretation Rules

If `boundary_spectral` improves FM and BWT_cal on ResNet, the effect is less likely to be a ConvNeXt-specific artifact.

If it fails on ResNet but works on ConvNeXt, keep `boundary_spectral` as an architecture-conditional method and inspect which margin distributions differ.

If both `boundary_spectral` ratios degrade Avg Acc and BWT_cal, treat global margin primarily as a diagnostic signal, not a replay-selection criterion.

## Expected Outputs

The runner writes one summary per mode:

```text
reports/runs/sgfr_cifar100_resnet50_spectral_weighted/
reports/runs/sgfr_cifar100_resnet50_boundary_spectral_r02/
reports/runs/sgfr_cifar100_resnet50_boundary_spectral_r03/
reports/runs/sgfr_cifar100_swin_t_spectral_weighted/
reports/runs/sgfr_cifar100_swin_t_boundary_spectral_r02/
reports/runs/sgfr_cifar100_swin_t_boundary_spectral_r03/
```

Each summary includes protocol fingerprints, backbone name, feature dimension, R matrix, calibrated diagonal, calibrated BWT, forgetting, and boundary-crossing diagnostics.
