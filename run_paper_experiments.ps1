$env:PYTHONUTF8 = "1"

$experiments = @(
    @{ script = "mammoth_integration/run_cil.py";     args = "--method naive_ft --runs 10 --epochs 10,30,10 --batch-size 64" },
    @{ script = "mammoth_integration/run_mammoth.py"; args = "--method ewc     --runs 10 --stage1-ckpt checkpoints/stage1/stage1_plantvillage_best.pth --epochs-per-task 10,30,10 --batch-size 64" },
    @{ script = "mammoth_integration/run_mammoth.py"; args = "--method ease    --runs 10 --stage1-ckpt checkpoints/stage1/stage1_plantvillage_best.pth --epochs-per-task 10,30,10 --batch-size 64" },
    @{ script = "mammoth_integration/run_mammoth.py"; args = "--method inflora --runs 10 --stage1-ckpt checkpoints/stage1/stage1_plantvillage_best.pth --epochs-per-task 10,30,10 --batch-size 64" }
)

foreach ($exp in $experiments) {
    $method = ($exp.args -split ' ')[1]
    Write-Host "`n=== Running $method ===" -ForegroundColor Cyan
    Invoke-Expression "python $($exp.script) $($exp.args)"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: $method failed (exit code $LASTEXITCODE)" -ForegroundColor Red
        break
    }
}

Write-Host "`nAll experiments complete." -ForegroundColor Green
