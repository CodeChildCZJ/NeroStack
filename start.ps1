# NERO 数据采集器 - 一键启动 (PowerShell)
# 用法: 右键 → 用 PowerShell 运行  或  pwsh -File start.ps1

$ErrorActionPreference = "Stop"
$projectDir = $PSScriptRoot
$condaEnv = "new_machine"

Write-Host "==============================================" -ForegroundColor Cyan
Write-Host " NERO 数据采集器" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ""

# 1) 找 conda env 下的 python.exe (优先,稳)
$pythonExe = $null
$candidateRoots = @(
    "D:\anaconda",
    "D:\Anaconda3",
    "D:\miniconda3",
    "C:\anaconda",
    "C:\Anaconda3",
    "C:\Miniconda3",
    "$env:USERPROFILE\miniconda3",
    "$env:USERPROFILE\Anaconda3",
    "$env:LOCALAPPDATA\Continuum\anaconda3",
    "$env:ProgramData\Anaconda3",
    "$env:ProgramData\Miniconda3"
)
foreach ($base in $candidateRoots) {
    $p = Join-Path $base "envs\$condaEnv\python.exe"
    if (Test-Path $p) { $pythonExe = $p; break }
}

# 2) 退路:用 conda 命令问
if (-not $pythonExe) {
    $conda = Get-Command conda -ErrorAction SilentlyContinue
    if ($conda) {
        try {
            $envs = & conda env list 2>$null
            foreach ($line in $envs) {
                if ($line -match "^\s*$condaEnv\s+\*?\s+(.+)$") {
                    $envPath = $matches[1].Trim()
                    $p = Join-Path $envPath "python.exe"
                    if (Test-Path $p) { $pythonExe = $p; break }
                }
            }
        } catch {}
    }
}

if (-not $pythonExe) {
    Write-Host "[ERROR] 找不到 conda env '$condaEnv' 的 python.exe" -ForegroundColor Red
    Write-Host ""
    Write-Host "请先安装 conda 并创建环境:" -ForegroundColor Yellow
    Write-Host "  1. 装 Miniconda: https://docs.conda.io/en/latest/miniconda.html"
    Write-Host "  2. 在项目目录跑:"
    Write-Host "     conda env create -f environment.yml"
    Write-Host ""
    Read-Host "按回车键退出"
    exit 1
}

Write-Host "Python : $pythonExe" -ForegroundColor Green
Write-Host "项目   : $projectDir" -ForegroundColor Green
Write-Host ""

# 3) 校验入口存在
$entry = Join-Path $projectDir "nero_data_ui\main.py"
if (-not (Test-Path $entry)) {
    Write-Host "[ERROR] 入口不存在: $entry" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}

# 4) 启动
Set-Location $projectDir
Write-Host "启动中..." -ForegroundColor Cyan
& $pythonExe $entry
$exitCode = $LASTEXITCODE

if ($exitCode -ne 0) {
    Write-Host ""
    Write-Host "[ERROR] UI 退出码 $exitCode" -ForegroundColor Red
    Write-Host "        常见问题见 INSTALL.md" -ForegroundColor Yellow
    Read-Host "按回车键退出"
    exit $exitCode
}
