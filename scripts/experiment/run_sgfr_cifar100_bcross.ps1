param(
    [int]$Runs = 5,
    [int]$Budget = 50,
    [int]$Epochs = 20,
    [int]$CalibrationSteps = 200,
    [int]$NTasks = 10,
    [string]$Device = "xpu",
    [string]$Python = "python",
    [ValidateSet("quiet", "normal", "verbose", "debug")]
    [string]$LogLevel = "normal",
    [switch]$NoResume,
    [switch]$SkipAnalysis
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

function Get-SummaryName {
    param([string]$ReplayScope)

    if ($ReplayScope -eq "old") {
        return "sgfr_cifar100_rcal$($CalibrationSteps)_results.json"
    }
    return "sgfr_cifar100_rls$($ReplayScope)_rcal$($CalibrationSteps)_results.json"
}

$Modes = @(
    @{ Label = "task"; ReplayScope = "task"; SaveDir = "reports/runs/sgfr_cifar100_rcal_task_bcross" },
    @{ Label = "old";  ReplayScope = "old";  SaveDir = "reports/runs/sgfr_cifar100_rcal_old_bcross"  },
    @{ Label = "seen"; ReplayScope = "seen"; SaveDir = "reports/runs/sgfr_cifar100_rcal_seen_bcross" }
)

foreach ($mode in $Modes) {
    $trainArgs = @(
        "scripts/train/train_sgfr_cifar100.py",
        "--runs", "$Runs",
        "--budget", "$Budget",
        "--epochs", "$Epochs",
        "--strategy", "spectral_weighted",
        "--replay-loss-scope", $mode.ReplayScope,
        "--new-loss-scope", "task",
        "--calibrate-diagonal",
        "--calibration-steps", "$CalibrationSteps",
        "--n-tasks", "$NTasks",
        "--device", $Device,
        "--save-dir", $mode.SaveDir,
        "--log-level", $LogLevel
    )

    if (-not $NoResume) {
        $trainArgs += "--resume"
    }

    Invoke-Checked "SGFR CIFAR-100 boundary crossing: $($mode.Label)" $trainArgs

    $summaryPath = Join-Path $mode.SaveDir (Get-SummaryName $mode.ReplayScope)
    if (-not (Test-Path $summaryPath)) {
        throw "Expected summary was not created: $summaryPath"
    }
}

if (-not $SkipAnalysis) {
    $analysisArgs = @(
        "scripts/analysis/audit_rcal_boundary_crossing.py",
        "--run", "task=reports/runs/sgfr_cifar100_rcal_task_bcross/$(Get-SummaryName 'task')",
        "--run", "old=reports/runs/sgfr_cifar100_rcal_old_bcross/$(Get-SummaryName 'old')",
        "--run", "seen=reports/runs/sgfr_cifar100_rcal_seen_bcross/$(Get-SummaryName 'seen')",
        "--output", "reports/sgfr-bwt-analysis/rcal_boundary_crossing_audit.md"
    )

    Invoke-Checked "R_cal boundary-crossing audit" $analysisArgs
}

Write-Host ""
Write-Host "Boundary-crossing experiment package complete." -ForegroundColor Green
