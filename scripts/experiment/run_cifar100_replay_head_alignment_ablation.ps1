param(
    [int]$Runs = 5,
    [int]$Budget = 50,
    [int]$Epochs = 20,
    [int]$CalibrationSteps = 200,
    [int]$NTasks = 10,
    [string]$Backbone = "convnext_tiny",
    [string[]]$Strategies = @("random", "kcenter", "spectral_weighted"),
    [ValidateSet("baseline", "halign50", "halign100", "adaptive100")]
    [string[]]$Modes = @("baseline", "halign50", "halign100", "adaptive100"),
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

function Get-ModeArgs {
    param([string]$Mode)

    if ($Mode -eq "baseline") {
        return @()
    }
    if ($Mode -eq "halign50") {
        return @(
            "--post-task-head-alignment",
            "--head-alignment-steps", "50"
        )
    }
    if ($Mode -eq "halign100") {
        return @(
            "--post-task-head-alignment",
            "--head-alignment-steps", "100"
        )
    }
    if ($Mode -eq "adaptive100") {
        return @(
            "--post-task-head-alignment",
            "--adaptive-head-alignment",
            "--head-alignment-steps", "100",
            "--head-alignment-gap-low", "$HeadAlignmentGapLow",
            "--head-alignment-gap-high", "$HeadAlignmentGapHigh"
        )
    }

    throw "Unknown mode: $Mode"
}

foreach ($strategy in $Strategies) {
    foreach ($mode in $Modes) {
        $saveDir = "reports/runs/cifar100_replay_halign_$($Backbone)_$($strategy)_$($mode)"

        $trainArgs = @(
            "scripts/train/train_sgfr_cifar100.py",
            "--runs", "$Runs",
            "--budget", "$Budget",
            "--epochs", "$Epochs",
            "--backbone", $Backbone,
            "--strategy", $strategy,
            "--replay-loss-scope", "old",
            "--new-loss-scope", "task",
            "--calibrate-diagonal",
            "--calibration-steps", "$CalibrationSteps",
            "--n-tasks", "$NTasks",
            "--device", $Device,
            "--save-dir", $saveDir,
            "--log-level", $LogLevel
        )

        $trainArgs += Get-ModeArgs $mode

        if (-not $NoResume) {
            $trainArgs += "--resume"
        }

        Invoke-Checked "backbone=$Backbone strategy=$strategy mode=$mode" $trainArgs
    }
}

$summaryArgs = @(
    "scripts/analysis/summarize_replay_head_alignment_ablation.py",
    "--backbone", $Backbone
)
foreach ($strategy in $Strategies) {
    $summaryArgs += @("--strategy", $strategy)
}
foreach ($mode in $Modes) {
    $summaryArgs += @("--mode", $mode)
}

Invoke-Checked "summarize replay/head-alignment ablation" $summaryArgs

Write-Host ""
Write-Host "Replay/head-alignment ablation complete." -ForegroundColor Green
