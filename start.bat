@echo off
REM NERO 数据采集器 - 一键启动 (Windows)
REM 双击此脚本启动 UI

setlocal
set CONDA_ENV=new_machine
set PROJECT_DIR=%~dp0

REM 检查 conda 是否在 PATH
where conda >nul 2>nul
if errorlevel 1 (
    echo [ERROR] 未在 PATH 找到 conda。
    echo         请先安装 Anaconda/Miniconda,或手动启动 Anaconda Prompt 再跑 start.ps1
    pause
    exit /b 1
)

REM 激活环境
call conda activate %CONDA_ENV%
if errorlevel 1 (
    echo [ERROR] conda env "%CONDA_ENV%" 未找到。
    echo         请先在项目目录跑: conda env create -f environment.yml
    pause
    exit /b 1
)

REM 启动 UI
cd /d "%PROJECT_DIR%"
python nero_data_ui\main.py
if errorlevel 1 (
    echo.
    echo [ERROR] UI 启动失败,看上面错误信息。
    echo         常见问题见 INSTALL.md
    pause
    exit /b 1
)

endlocal
