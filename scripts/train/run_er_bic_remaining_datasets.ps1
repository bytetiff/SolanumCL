param(
    [int]$Runs = 5,
    [int]$BufferSize = 5000,
    [int]$Epochs = 30,
    [int]$BatchSize = 64,
    [string]$Device = "xpu",
    [int]$CalibrationSteps = 200,
    [double]$BicValRatio = 0.1,
    [int]$BicEpochs = 200,
    [double]$BicLr = 0.01,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $Root "venv\Scripts\python.exe"
$TrainEr = Join-Path $Root "scripts\train\train_er.py"

if (-not (Test-Path $Python)) {
    throw "Python executable not found: $Python"
}
if (-not (Test-Path $TrainEr)) {
    throw "ER launcher not found: $TrainEr"
}

function Invoke-ErBicRun {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Args
    )

    if ($Resume) {
        $Args += "--resume"
    }

    Write-Host ""
    Write-Host ("=" * 78)
    Write-Host ("Running: " + ($Args -join " "))
    Write-Host ("=" * 78)
    & $Python $TrainEr @Args
    if ($LASTEXITCODE -ne 0) {
        throw "Training command failed with exit code $LASTEXITCODE"
    }
}

$CommonArgs = @(
    "--runs", "$Runs",
    "--buffer-size", "$BufferSize",
    "--n-epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--device", "$Device",
    "--calibrate-diagonal",
    "--calibration-steps", "$CalibrationSteps",
    "--bias-correction",
    "--bic-val-ratio", "$BicValRatio",
    "--bic-epochs", "$BicEpochs",
    "--bic-lr", "$BicLr"
)

Invoke-ErBicRun -Args (
    @(
        "--dataset", "cub200",
        "--n-tasks", "10"
    ) + $CommonArgs + @(
        "--save-dir", "reports\runs\er_cub200_bic_rcal200"
    )
)

Invoke-ErBicRun -Args (
    @(
        "--dataset", "stanford_cars",
        "--stanford-cars-split-policy", "official_class_folders",
        "--n-tasks", "14"
    ) + $CommonArgs + @(
        "--save-dir", "reports\runs\er_stanford_cars_officialfolders_bic_rcal200"
    )
)

Invoke-ErBicRun -Args (
    @(
        "--dataset", "leafnet",
        "--imagenet-only"
    ) + $CommonArgs + @(
        "--save-dir", "reports\runs\er_leafnet_imgnet_bic_rcal200"
    )
)

Write-Host ""
Write-Host "ER + BiC remaining-dataset runs complete."
