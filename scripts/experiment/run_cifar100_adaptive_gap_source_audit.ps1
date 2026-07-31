param(
    [int]$Runs = 5,
    [int]$Budget = 50,
    [int]$Epochs = 20,
    [int]$CalibrationSteps = 200,
    [int]$HeadAlignmentSteps = 100,
    [int]$NTasks = 10,
    [string[]]$Backbones = @("convnext_tiny", "swin_t"),
    [string[]]$Strategies = @("spectral_weighted"),
    [ValidateSet("test", "train")]
    [string[]]$GapSources = @("test", "train"),
    [double]$HeadAlignmentGapLow = 10.0,
    [double]$HeadAlignmentGapHigh = 35.0,
    [string]$Device = "xpu",
    [string]$Python = "python",
    [ValidateSet("quiet", "normal", "verbose", "debug")]
    [string]$LogLevel = "normal",
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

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

function Get-SaveDir {
    param(
        [string]$Backbone,
        [string]$Strategy,
        [string]$GapSource
    )

    if ($GapSource -eq "test") {
        return "reports/runs/cifar100_replay_halign_$($Backbone)_$($Strategy)_adaptive100"
    }

    return "reports/runs/cifar100_replay_halign_$($Backbone)_$($Strategy)_adaptive100_gsrctrain"
}

foreach ($backbone in $Backbones) {
    foreach ($strategy in $Strategies) {
        foreach ($gapSource in $GapSources) {
            $saveDir = Get-SaveDir $backbone $strategy $gapSource

            $trainArgs = @(
                "scripts/train/train_sgfr_cifar100.py",
                "--runs", "$Runs",
                "--budget", "$Budget",
                "--epochs", "$Epochs",
                "--backbone", $backbone,
                "--strategy", $strategy,
                "--replay-loss-scope", "old",
                "--new-loss-scope", "task",
                "--post-task-head-alignment",
                "--adaptive-head-alignment",
                "--head-alignment-steps", "$HeadAlignmentSteps",
                "--head-alignment-gap-low", "$HeadAlignmentGapLow",
                "--head-alignment-gap-high", "$HeadAlignmentGapHigh",
                "--head-alignment-gap-source", $gapSource,
                "--calibrate-diagonal",
                "--calibration-steps", "$CalibrationSteps",
                "--n-tasks", "$NTasks",
                "--device", $Device,
                "--save-dir", $saveDir,
                "--log-level", $LogLevel
            )

            if (-not $NoResume) {
                $trainArgs += "--resume"
            }

            Invoke-Checked "backbone=$backbone strategy=$strategy adaptive100 gap_source=$gapSource" $trainArgs
        }
    }
}

$summaryArgs = @(
    "scripts/analysis/summarize_adaptive_gap_source_audit.py"
)
foreach ($backbone in $Backbones) {
    $summaryArgs += @("--backbone", $backbone)
}
foreach ($strategy in $Strategies) {
    $summaryArgs += @("--strategy", $strategy)
}
foreach ($gapSource in $GapSources) {
    $summaryArgs += @("--gap-source", $gapSource)
}

Invoke-Checked "summarize adaptive gap-source audit" $summaryArgs

Write-Host ""
Write-Host "Adaptive gap-source audit package complete." -ForegroundColor Green
