param(
    [string[]]$Datasets = @("cub200", "stanford_cars"),
    [string[]]$Strategies = @("random", "spectral_weighted"),
    [int]$Runs = 5,
    [int]$Budget = 25,
    [int]$Epochs = 20,
    [int]$CalibrationSteps = 200,
    [string]$Backbone = "convnext_tiny",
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

function Get-DefaultTasks {
    param([string]$Dataset)

    if ($Dataset -eq "cub200") {
        return 10
    }
    if ($Dataset -eq "stanford_cars") {
        return 14
    }
    throw "Unknown dataset: $Dataset"
}

foreach ($dataset in $Datasets) {
    $nTasks = Get-DefaultTasks $dataset
    foreach ($strategy in $Strategies) {
        $saveDir = "reports/runs/finegrained_replay_rcal_$($dataset)_$($strategy)_b$Budget"

        $trainArgs = @(
            "scripts/train/train_sgfr_finegrained.py",
            "--dataset", $dataset,
            "--runs", "$Runs",
            "--budget", "$Budget",
            "--epochs", "$Epochs",
            "--backbone", $Backbone,
            "--strategy", $strategy,
            "--replay-loss-scope", "old",
            "--new-loss-scope", "task",
            "--calibrate-diagonal",
            "--calibration-steps", "$CalibrationSteps",
            "--n-tasks", "$nTasks",
            "--device", $Device,
            "--save-dir", $saveDir,
            "--log-level", $LogLevel
        )

        if (-not $NoResume) {
            $trainArgs += "--resume"
        }

        Invoke-Checked "dataset=$dataset strategy=$strategy budget=$Budget" $trainArgs
    }
}

$summaryArgs = @(
    "scripts/analysis/summarize_finegrained_replay_rcal_audit.py",
    "--budget", "$Budget"
)
foreach ($dataset in $Datasets) {
    $summaryArgs += @("--dataset", $dataset)
}
foreach ($strategy in $Strategies) {
    $summaryArgs += @("--strategy", $strategy)
}

Invoke-Checked "summarize fine-grained replay/R_cal audit" $summaryArgs

Write-Host ""
Write-Host "Fine-grained replay/R_cal audit complete." -ForegroundColor Green
