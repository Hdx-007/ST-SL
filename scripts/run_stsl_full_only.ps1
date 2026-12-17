# 只运行 ST-SL (Full) 变体的独立测试脚本
# 结果保存到 results/stsl_full_test/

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

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Running ST-SL (Full) Only" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

& $Python experiments\run_stsl_full_only.py --sc2_data_path $DataPath --num_rounds 30
if ($LASTEXITCODE -ne 0) {
    Write-Host "ST-SL (Full) only run failed with exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

# 生成完成标记
$Message = "ST-SL (Full) only experiment completed at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss').`n`nPlease wake up the assistant to continue."
$Message | Out-File -FilePath $DoneFile -Encoding utf8

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "ST-SL (Full) only experiment completed!" -ForegroundColor Green
Write-Host "Please wake up the assistant." -ForegroundColor Green
Write-Host "Done file: $DoneFile" -ForegroundColor Green
Write-Host "========================================`n" -ForegroundColor Green
