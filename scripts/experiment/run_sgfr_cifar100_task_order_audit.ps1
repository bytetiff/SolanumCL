param(
    [int]$Runs = 3,
    [int]$Budget = 50,
    [int]$Epochs = 20,
    [int]$CalibrationSteps = 200,
    [int]$NTasks = 10,
    [int[]]$OrderSeeds = @(0, 1, 2),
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

function Get-SummaryName {
    param(
        [string]$Strategy,
        [double]$BoundaryRatio,
        [int]$OrderSeed
    )

    $suffixParts = @()
    if ($Strategy -ne "spectral_weighted") {
        $suffixParts += $Strategy
    }
    if ($Strategy -eq "boundary_spectral") {
        $ratioText = [string]::Format(
            [System.Globalization.CultureInfo]::InvariantCulture,
            "{0:g}",
            $BoundaryRatio
        )
        $suffixParts += "br$ratioText"
    }
    $suffixParts += "rcal$CalibrationSteps"
    $suffixParts += "order$OrderSeed"

    return "sgfr_cifar100_$($suffixParts -join '_')_results.json"
}

$Modes = @(
    @{ Label = "spectral_weighted"; Strategy = "spectral_weighted"; BoundaryRatio = 0.0; SaveSuffix = "spectral_weighted" },
    @{ Label = "boundary_spectral_r02"; Strategy = "boundary_spectral"; BoundaryRatio = 0.2; SaveSuffix = "boundary_spectral_r02" },
    @{ Label = "boundary_spectral_r03"; Strategy = "boundary_spectral"; BoundaryRatio = 0.3; SaveSuffix = "boundary_spectral_r03" }
)

foreach ($orderSeed in $OrderSeeds) {
    foreach ($mode in $Modes) {
        $saveDir = "reports/runs/sgfr_cifar100_order$($orderSeed)_$($mode.SaveSuffix)"

        $trainArgs = @(
            "scripts/train/train_sgfr_cifar100.py",
            "--runs", "$Runs",
            "--budget", "$Budget",
            "--epochs", "$Epochs",
            "--strategy", $mode.Strategy,
            "--replay-loss-scope", "old",
            "--new-loss-scope", "task",
            "--calibrate-diagonal",
            "--calibration-steps", "$CalibrationSteps",
            "--n-tasks", "$NTasks",
            "--class-order", "shuffled",
            "--class-order-seed", "$orderSeed",
            "--device", $Device,
            "--save-dir", $saveDir,
            "--log-level", $LogLevel
        )

        if ($mode.Strategy -eq "boundary_spectral") {
            $trainArgs += @("--boundary-ratio", "$($mode.BoundaryRatio)")
        }

        if (-not $NoResume) {
            $trainArgs += "--resume"
        }

        Invoke-Checked "order=$orderSeed $($mode.Label)" $trainArgs

        $summaryPath = Join-Path $saveDir (Get-SummaryName $mode.Strategy $mode.BoundaryRatio $orderSeed)
        if (-not (Test-Path $summaryPath)) {
            throw "Expected summary was not created: $summaryPath"
        }
    }
}

Write-Host ""
Write-Host "Task-order sensitivity experiment package complete." -ForegroundColor Green
