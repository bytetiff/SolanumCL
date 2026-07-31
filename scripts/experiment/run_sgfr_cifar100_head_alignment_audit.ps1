param(
    [int]$Runs = 3,
    [int]$Budget = 50,
    [int]$Epochs = 20,
    [int]$CalibrationSteps = 200,
    [int]$HeadAlignmentSteps = 200,
    [int]$NTasks = 10,
    [string[]]$Backbones = @("convnext_tiny", "resnet50", "swin_t"),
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

foreach ($backbone in $Backbones) {
    $saveDir = "reports/runs/sgfr_cifar100_$($backbone)_spectral_weighted_halign$HeadAlignmentSteps"

    $trainArgs = @(
        "scripts/train/train_sgfr_cifar100.py",
        "--runs", "$Runs",
        "--budget", "$Budget",
        "--epochs", "$Epochs",
        "--backbone", $backbone,
        "--strategy", "spectral_weighted",
        "--replay-loss-scope", "old",
        "--new-loss-scope", "task",
        "--post-task-head-alignment",
        "--head-alignment-steps", "$HeadAlignmentSteps",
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

    Invoke-Checked "backbone=$backbone spectral_weighted+head_alignment" $trainArgs
}

Write-Host ""
Write-Host "Head-alignment audit package complete." -ForegroundColor Green
