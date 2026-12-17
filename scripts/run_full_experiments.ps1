# 顺序运行 ST-SL 完整实验（Section 3.3.1 + Ablation Study）
# 运行结束后生成 EXPERIMENT_DONE.txt 文件用于提醒

$ProjectRoot = Split-Path -Parent $PSScriptRoot
# 用环境变量提供解释器与数据路径，避免在仓库中硬编码本机路径
$Python = $env:STSL_PYTHON
if (-not $Python) { $Python = "python" }
$DataPath = $env:SC2_DATA_PATH
if (-not $DataPath) { throw "请先设置环境变量 SC2_DATA_PATH 指向 scrimmage4_link_dataset.pickle" }
$DoneFile = Join-Path $ProjectRoot "EXPERIMENT_DONE.txt"

# 删除旧的完成标记（如果存在）
if (Test-Path $DoneFile) {
    Remove-Item $DoneFile -Force
}

Set-Location $ProjectRoot

# 1. 运行 Section 3.3.1 跨区域实验
Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Running Section 3.3.1: Cross-Region" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

& $Python main.py --experiment 3.3.1 --data sc2 --sc2_data_path $DataPath --num_rounds 30
if ($LASTEXITCODE -ne 0) {
    Write-Host "Section 3.3.1 failed with exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

# 2. 运行消融实验
Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Running Ablation Study" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

& $Python experiments\ablation_study_sc2.py --sc2_data_path $DataPath
if ($LASTEXITCODE -ne 0) {
    Write-Host "Ablation study failed with exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

# 3. 生成完成标记
$Message = "All experiments completed at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss').`n`nPlease wake up the assistant to continue."
$Message | Out-File -FilePath $DoneFile -Encoding utf8

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "All experiments completed!" -ForegroundColor Green
Write-Host "Please wake up the assistant." -ForegroundColor Green
Write-Host "Done file: $DoneFile" -ForegroundColor Green
Write-Host "========================================`n" -ForegroundColor Green
