param(
    [int]$Runs = 3,
    [int]$Budget = 50,
    [int]$Epochs = 20,
    [int]$CalibrationSteps = 200,
    [int]$NTasks = 10,
    [double]$BoundaryRatio = 0.2,
    [double]$GateGapThreshold = 20.0,
    [double]$SoftGateLow = 10.0,
    [double]$SoftGateHigh = 35.0,
    [string[]]$Backbones = @("convnext_tiny", "resnet50", "swin_t"),
    [string]$Device = "xpu",
    [string]$Python = "python",
    [ValidateSet("quiet", "normal", "verbose", "debug")]
    [string]$LogLevel = "normal",
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

if ($SoftGateHigh -le $SoftGateLow) {
    throw "SoftGateHigh must be greater than SoftGateLow"
}

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

function Invoke-Checked {
    param(
        [string]$Label,
        [string[]]$Arguments
    )

    Write-Host ""
    Write-Host "Running $Label" -ForegroundColor Cyan
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

function Format-Invariant {
    param([double]$Value)
    return [string]::Format(
        [System.Globalization.CultureInfo]::InvariantCulture,
        "{0:g}",
        $Value
    )
}

function Format-SuffixNumber {
    param([double]$Value)
    return (Format-Invariant $Value).Replace(".", "")
}

$ratioText = Format-Invariant $BoundaryRatio
$gateText = Format-Invariant $GateGapThreshold
$softLowText = Format-Invariant $SoftGateLow
$softHighText = Format-Invariant $SoftGateHigh
$ratioSuffix = Format-SuffixNumber $BoundaryRatio
$gateSuffix = Format-SuffixNumber $GateGapThreshold
$softLowSuffix = Format-SuffixNumber $SoftGateLow
$softHighSuffix = Format-SuffixNumber $SoftGateHigh

$Modes = @(
    @{ Label = "spectral_weighted"; Strategy = "spectral_weighted"; SaveSuffix = "spectral_weighted" },
    @{ Label = "boundary_spectral"; Strategy = "boundary_spectral"; SaveSuffix = "boundary_spectral_r$ratioSuffix" },
    @{ Label = "gated_boundary_spectral"; Strategy = "gated_boundary_spectral"; SaveSuffix = "gated_boundary_spectral_r$ratioSuffix`_ggap$gateSuffix" },
    @{ Label = "soft_gated_boundary_spectral"; Strategy = "soft_gated_boundary_spectral"; SaveSuffix = "soft_gated_boundary_spectral_r$ratioSuffix`_sgap$softLowSuffix`_$softHighSuffix" }
)

foreach ($backbone in $Backbones) {
    foreach ($mode in $Modes) {
        $saveDir = "reports/runs/sgfr_cifar100_$($backbone)_$($mode.SaveSuffix)"

        $trainArgs = @(
            "scripts/train/train_sgfr_cifar100.py",
            "--runs", "$Runs",
            "--budget", "$Budget",
            "--epochs", "$Epochs",
            "--backbone", $backbone,
            "--strategy", $mode.Strategy,
            "--replay-loss-scope", "old",
            "--new-loss-scope", "task",
            "--calibrate-diagonal",
            "--calibration-steps", "$CalibrationSteps",
            "--n-tasks", "$NTasks",
            "--device", $Device,
            "--save-dir", $saveDir,
            "--log-level", $LogLevel
        )

        if ($mode.Strategy -in @(
            "boundary_spectral",
            "gated_boundary_spectral",
            "soft_gated_boundary_spectral"
        )) {
            $trainArgs += @("--boundary-ratio", "$ratioText")
        }
        if ($mode.Strategy -eq "gated_boundary_spectral") {
            $trainArgs += @("--gate-gap-threshold", "$gateText")
        }
        if ($mode.Strategy -eq "soft_gated_boundary_spectral") {
            $trainArgs += @(
                "--soft-gate-low", "$softLowText",
                "--soft-gate-high", "$softHighText"
            )
        }
        if (-not $NoResume) {
            $trainArgs += "--resume"
        }

        Invoke-Checked "backbone=$backbone $($mode.Label)" $trainArgs
    }
}

Write-Host ""
Write-Host "Soft-gated boundary audit package complete." -ForegroundColor Green
