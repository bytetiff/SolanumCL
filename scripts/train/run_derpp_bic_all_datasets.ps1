param(
    [int]$Runs = 5,
    [int]$BufferSize = 5000,
    [int]$Epochs = 30,
    [double]$Lr = 0.0003,
    [double]$Alpha = 0.5,
    [double]$Beta = 0.5,
    [int]$BatchSize = 64,
    [string]$Device = "xpu",
    [int]$CalibrationSteps = 200,
    [double]$BicValRatio = 0.1,
    [int]$BicEpochs = 200,
    [double]$BicLr = 0.01,
    [int]$BicBatchSize = 128,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = Join-Path $Root "venv\Scripts\python.exe"
$TrainDerppCifar = Join-Path $Root "scripts\train\train_derpp_cifar100.py"
$TrainDerppFine = Join-Path $Root "scripts\train\train_derpp_finegrained.py"
$TrainDerppLeaf = Join-Path $Root "scripts\train\train_derpp_leafnet.py"

if (-not (Test-Path $Python)) {
    throw "Python executable not found: $Python"
}
foreach ($launcher in @($TrainDerppCifar, $TrainDerppFine, $TrainDerppLeaf)) {
    if (-not (Test-Path $launcher)) {
        throw "DER++ launcher not found: $launcher"
    }
}

function Invoke-DerppBicRun {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Launcher,

        [Parameter(Mandatory = $true)]
        [string[]]$Args
    )

    if ($Resume) {
        $Args += "--resume"
    }

    Write-Host ""
    Write-Host ("=" * 78)
    Write-Host ("Running: " + $Launcher + " " + ($Args -join " "))
    Write-Host ("=" * 78)
    & $Python $Launcher @Args
    if ($LASTEXITCODE -ne 0) {
        throw "Training command failed with exit code $LASTEXITCODE"
    }
}

$CommonArgs = @(
    "--runs", "$Runs",
    "--buffer-size", "$BufferSize",
    "--n-epochs", "$Epochs",
    "--lr", "$Lr",
    "--alpha", "$Alpha",
    "--beta", "$Beta",
    "--batch-size", "$BatchSize",
    "--device", "$Device",
    "--calibrate-diagonal",
    "--calibration-steps", "$CalibrationSteps",
    "--bias-correction",
    "--bic-val-ratio", "$BicValRatio",
    "--bic-epochs", "$BicEpochs",
    "--bic-lr", "$BicLr",
    "--bic-batch-size", "$BicBatchSize"
)

Invoke-DerppBicRun -Launcher $TrainDerppCifar -Args (
    $CommonArgs + @(
        "--n-tasks", "10",
        "--save-dir", "reports\runs\derpp_cifar100_bic_rcal200"
    )
)

Invoke-DerppBicRun -Launcher $TrainDerppFine -Args (
    @(
        "--dataset", "cub200",
        "--n-tasks", "10"
    ) + $CommonArgs + @(
        "--save-dir", "reports\runs\derpp_cub200_bic_rcal200"
    )
)

Invoke-DerppBicRun -Launcher $TrainDerppFine -Args (
    @(
        "--dataset", "stanford_cars",
        "--stanford-cars-split-policy", "official_class_folders",
        "--n-tasks", "14"
    ) + $CommonArgs + @(
        "--save-dir", "reports\runs\derpp_stanford_cars_officialfolders_bic_rcal200"
    )
)

Invoke-DerppBicRun -Launcher $TrainDerppLeaf -Args (
    @(
        "--imagenet-only"
    ) + $CommonArgs + @(
        "--save-dir", "reports\runs\derpp_leafnet_imgnet_bic_rcal200"
    )
)

Write-Host ""
Write-Host "DER++ + BiC all-dataset runs complete."
