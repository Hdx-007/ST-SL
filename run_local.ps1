<#
.SYNOPSIS
    ST-SL 本地跑数脚本（提交 78dfbe4）。

.DESCRIPTION
    按阶段运行真实 SC2 数据实验，自动记录环境、命令、耗时、数据 SHA-256，
    结束时把 results、logs、run_manifest.json 打包为 return_bundle_<timestamp>.zip。

.PARAMETER DataPath
    scrimmage4_link_dataset.pickle 路径。默认 data_raw\scrimmage4_link_dataset.pickle。

.PARAMETER Stage
    smoke1 | smoke6 | seed1 | seed3 | all

.PARAMETER Model
    auto | CNN2DSmall | CNN2D。auto 时有 CUDA 用 CNN2D，否则用 CNN2DSmall。

.PARAMETER OutDir
    输出目录。默认 runs\run_<timestamp>。

.EXAMPLE
    .\run_local.ps1 -Stage smoke1

.EXAMPLE
    .\run_local.ps1 -Stage seed1 -Model CNN2D -DataPath D:\data\scrimmage4_link_dataset.pickle
#>
[CmdletBinding()]
param(
    [string]$DataPath = "",
    [ValidateSet("smoke1", "smoke6", "seed1", "seed3", "all")]
    [string]$Stage = "smoke1",
    [ValidateSet("auto", "CNN2DSmall", "CNN2D")]
    [string]$Model = "auto",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $RepoRoot

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
if (-not $OutDir) {
    $OutDir = Join-Path (Join-Path $RepoRoot "runs") ("run_" + $Stamp)
} else {
    $OutDir = [IO.Path]::GetFullPath($OutDir)
}
$LogDir = Join-Path $OutDir "logs"
$ResultsRoot = Join-Path $OutDir "results"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path $ResultsRoot | Out-Null

$ManifestPath = Join-Path $OutDir "run_manifest.json"
$env:MPLBACKEND = "Agg"
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }

$Python = if ($env:STSL_PYTHON) { $env:STSL_PYTHON } else { "python" }

$script:Steps = @()
$script:Manifest = [ordered]@{
    generated_at    = (Get-Date).ToString("o")
    stage           = $Stage
    requested_model = $Model
    resolved_model  = $null
    device          = $null
    gpu             = $null
    cuda_available  = $false
    hostname        = $env:COMPUTERNAME
    os              = [System.Runtime.InteropServices.RuntimeInformation]::OSDescription
    repo_root       = $RepoRoot
    git_commit      = $null
    git_branch      = $null
    python          = $null
    torch           = $null
    data            = [ordered]@{ path = $null; size_bytes = $null; sha256 = $null }
    out_dir         = $OutDir
    steps           = $script:Steps
    bundle          = $null
    status          = "running"
    error           = $null
}

function Save-Manifest {
    $script:Manifest.steps = $script:Steps
    $json = $script:Manifest | ConvertTo-Json -Depth 8
    [IO.File]::WriteAllText($ManifestPath, $json, (New-Object Text.UTF8Encoding($false)))
}

function Write-EnvLog {
    param([string]$Text)
    Add-Content -Path (Join-Path $LogDir "environment.log") -Value $Text -Encoding UTF8
}

function Invoke-Step {
    param([string]$Name, [string[]]$Arguments)

    $log = Join-Path $LogDir ("{0}_{1}.log" -f $Name, (Get-Date -Format "yyyyMMdd_HHmmss"))
    $displayArgs = ($Arguments | ForEach-Object {
        if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
    }) -join ' '
    $commandText = "$Python $displayArgs"

    Write-Host ""
    Write-Host ("[STEP] {0}" -f $Name) -ForegroundColor Cyan
    Write-Host ("       {0}" -f $commandText)
    Write-EnvLog ("[STEP] {0} | {1}" -f $Name, $commandText)

    $startIso = (Get-Date).ToString("o")
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $Python @Arguments 2>&1 | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
    $sw.Stop()

    $entry = [ordered]@{
        name         = $Name
        command      = $commandText
        log          = $log
        start        = $startIso
        end          = (Get-Date).ToString("o")
        duration_sec = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        exit_code    = $code
    }
    $script:Steps += $entry
    Save-Manifest

    if ($code -ne 0) {
        throw ("step '{0}' failed with exit code {1}; see {2}" -f $Name, $code, $log)
    }
}

function New-Bundle {
    $zip = Join-Path $OutDir ("return_bundle_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".zip")
    $items = @()
    if (Test-Path $ResultsRoot) { $items += $ResultsRoot }
    if (Test-Path $LogDir) { $items += $LogDir }
    if (Test-Path $ManifestPath) { $items += $ManifestPath }
    if ($items.Count -eq 0) { return $null }
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Compress-Archive -Path $items -DestinationPath $zip -CompressionLevel Optimal
    return $zip
}

$exitCode = 0
try {
    Save-Manifest
    Write-EnvLog ("[ENV] host={0} os={1}" -f $env:COMPUTERNAME, $script:Manifest.os)

    # Python / torch / GPU
    $pyVersion = (& $Python --version 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "无法执行 Python（$Python）。请先激活 venv 或设置 STSL_PYTHON。"
    }
    $script:Manifest.python = $pyVersion
    Write-EnvLog ("[ENV] " + $pyVersion)

    $probe = & $Python -c "import json,torch;print(json.dumps({'torch':torch.__version__,'cuda':torch.cuda.is_available(),'gpu':(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')}))" 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw ("torch 不可用，请先 pip install -r requirements.txt。原始输出：" + (($probe | Out-String).Trim()))
    }
    $envInfo = (($probe | Out-String).Trim() -split "`r?`n" | Select-Object -Last 1) | ConvertFrom-Json
    $script:Manifest.torch = $envInfo.torch
    $script:Manifest.cuda_available = [bool]$envInfo.cuda
    $script:Manifest.gpu = $envInfo.gpu
    $script:Manifest.device = if ($envInfo.cuda) { "cuda" } else { "cpu" }
    Write-EnvLog ("[ENV] torch={0} cuda={1} gpu={2}" -f $envInfo.torch, $envInfo.cuda, $envInfo.gpu)

    # git
    if (Get-Command git -ErrorAction SilentlyContinue) {
        $gitCommit = (& git rev-parse HEAD 2>$null)
        if ($LASTEXITCODE -eq 0) { $script:Manifest.git_commit = ($gitCommit | Out-String).Trim() }
        $gitBranch = (& git rev-parse --abbrev-ref HEAD 2>$null)
        if ($LASTEXITCODE -eq 0) { $script:Manifest.git_branch = ($gitBranch | Out-String).Trim() }
    }
    Write-EnvLog ("[ENV] git={0} branch={1}" -f $script:Manifest.git_commit, $script:Manifest.git_branch)

    # data
    if (-not $DataPath) {
        $DataPath = Join-Path (Join-Path $RepoRoot "data_raw") "scrimmage4_link_dataset.pickle"
    } else {
        $DataPath = [IO.Path]::GetFullPath($DataPath)
    }
    if (-not (Test-Path $DataPath)) {
        throw ("数据文件不存在：{0}。请放到 data_raw\ 或用 -DataPath 指定。" -f $DataPath)
    }
    $script:Manifest.data.path = $DataPath
    $script:Manifest.data.size_bytes = (Get-Item $DataPath).Length
    Write-Host "[ENV] 计算数据 SHA-256 ..."
    $script:Manifest.data.sha256 = (Get-FileHash -Algorithm SHA256 -Path $DataPath).Hash.ToLower()
    Write-EnvLog ("[ENV] data={0} size={1} sha256={2}" -f $DataPath, $script:Manifest.data.size_bytes, $script:Manifest.data.sha256)

    # model
    $resolvedModel = $Model
    if ($Model -eq "auto") {
        $resolvedModel = if ($envInfo.cuda) { "CNN2D" } else { "CNN2DSmall" }
    }
    if ($resolvedModel -eq "CNN2D" -and -not $envInfo.cuda) {
        Write-Host "[WARN] 无 CUDA，CNN2D 在 CPU 上非常慢（单种子约 40 小时以上）。" -ForegroundColor Yellow
    }
    $script:Manifest.resolved_model = $resolvedModel
    Save-Manifest
    Write-Host ("[ENV] stage={0} model={1} device={2}" -f $Stage, $resolvedModel, $script:Manifest.device) -ForegroundColor Green
    Write-Host ("[ENV] out_dir={0}" -f $OutDir)

    $common = @(
        "--data", "sc2",
        "--sc2_data_path", $DataPath,
        "--model", $resolvedModel
    )

    $smoke1 = {
        $argsList = @("-m", "experiments.run_seed", "--seed", "42") +
                    $common +
                    @("--num_rounds", "1", "--max_batches", "2",
                      "--skip_ablation",
                      "--out_dir", (Join-Path $ResultsRoot "smoke1"))
        Invoke-Step -Name "smoke1" -Arguments $argsList
    }
    $smoke6 = {
        $argsList = @("-m", "experiments.run_seed", "--seed", "42") +
                    $common +
                    @("--num_rounds", "6", "--max_batches", "2",
                      "--out_dir", (Join-Path $ResultsRoot "smoke6"))
        Invoke-Step -Name "smoke6" -Arguments $argsList
    }
    $seed1 = {
        $argsList = @("run_experiments.py", "--seeds", "42") +
                    $common +
                    @("--num_rounds", "30",
                      "--out_dir", (Join-Path $ResultsRoot "seed1"))
        Invoke-Step -Name "seed1" -Arguments $argsList
    }
    $seed3 = {
        $argsList = @("run_experiments.py", "--seeds", "42", "43", "44") +
                    $common +
                    @("--num_rounds", "30",
                      "--out_dir", (Join-Path $ResultsRoot "seed3"))
        Invoke-Step -Name "seed3" -Arguments $argsList
    }

    switch ($Stage) {
        "smoke1" { & $smoke1 }
        "smoke6" { & $smoke6 }
        "seed1"  { & $seed1 }
        "seed3"  { & $seed3 }
        "all"    { & $smoke1; & $smoke6; & $seed3 }
    }

    $script:Manifest.status = "completed"
    Save-Manifest
}
catch {
    $script:Manifest.status = "failed"
    $script:Manifest.error = $_.Exception.Message
    Save-Manifest
    Write-Host ""
    Write-Host ("[ERROR] " + $_.Exception.Message) -ForegroundColor Red
    Write-EnvLog ("[ERROR] " + $_.Exception.Message)
    $exitCode = 1
}
finally {
    try {
        $zip = New-Bundle
        if ($zip) {
            $script:Manifest.bundle = $zip
            Save-Manifest
            Write-Host ""
            Write-Host ("[BUNDLE] {0}" -f $zip) -ForegroundColor Green
            Write-Host ("[MANIFEST] {0}" -f $ManifestPath)
            if ($exitCode -eq 0) {
                Write-Host ("[DONE] results: {0}" -f $ResultsRoot) -ForegroundColor Green
            }
        }
    }
    catch {
        Write-Host ("[WARN] 打包失败：" + $_.Exception.Message) -ForegroundColor Yellow
        if ($exitCode -eq 0) { $exitCode = 1 }
    }
}

exit $exitCode
