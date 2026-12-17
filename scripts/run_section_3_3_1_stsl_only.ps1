#!/usr/bin/env powershell
# 单独重跑主实验 Section 3.3.1 的 ST-SL，验证数据加载器修复后的效果
$ProjectRoot = Split-Path -Parent $PSScriptRoot
# 用环境变量提供解释器与数据路径，避免在仓库中硬编码本机路径
$DataPath = $env:SC2_DATA_PATH
if (-not $DataPath) { throw "请先设置环境变量 SC2_DATA_PATH 指向 scrimmage4_link_dataset.pickle" }
$VenvPython = $env:STSL_PYTHON
if (-not $VenvPython) { $VenvPython = "python" }

Write-Host "========================================"
Write-Host "Rerun Section 3.3.1 ST-SL Only"
Write-Host "========================================"

# 直接调用 CrossRegionExperiment.run_stsl()，避免跑其他算法
$PythonCode = @"
import sys, os
sys.path.insert(0, r'$ProjectRoot')
import torch
from experiments.section_3_3_1 import CrossRegionExperiment

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

experiment = CrossRegionExperiment(
    num_clients=50,
    num_rounds=30,
    local_epochs=2,
    learning_rate=0.01,
    batch_size=32,
    device=device,
    results_dir=os.path.join(r'$ProjectRoot', 'results', 'section_3_3_1_sc2_rerun'),
    time_window=60,
    data_mode='sc2',
    sc2_data_path=r'$DataPath',
)
experiment.prepare_data()
history, result = experiment.run_stsl()
print(f'\\nST-SL Rerun - Final Acc: {result[\"final_accuracy\"]:.4f}, F1: {result[\"final_f1\"]:.4f}')
"@

& $VenvPython -c $PythonCode

$DoneFile = Join-Path $ProjectRoot "EXPERIMENT_DONE.txt"
"ST-SL rerun completed at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')." | Out-File -FilePath $DoneFile -Encoding utf8
Write-Host "Done."
