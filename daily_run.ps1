# daily_run.ps1
# Wrapper for scheduled execution of scripts/daily_run.py
# Activates venv, runs daily_run, writes a dated log file.
#
# 调用方式(Task Scheduler 里):
#   程序: powershell.exe
#   参数: -ExecutionPolicy Bypass -NoProfile -File "G:\Autober\ARB\daily_run.ps1"
#   起始目录: G:\Autober\ARB

$ErrorActionPreference = "Continue"  # 别让一行错就中断,让日志记下来

# 切到项目目录
Set-Location G:\Autober\ARB

# 强制 Python stdout/stderr 用 UTF-8(避免管道时退回 GBK 编码 emoji 崩)
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

# 激活 venv
& .\.venv\Scripts\Activate.ps1

# 日志目录
$logDir = "data\outputs\daily"
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}

# 日志文件按日期
$today = Get-Date -Format "yyyy-MM-dd"
$logFile = Join-Path $logDir "run_$today.log"

# 记一条开始时间戳,方便区分多次执行
Add-Content -Path $logFile -Value "`n=========================================="
Add-Content -Path $logFile -Value "Daily run started at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Add-Content -Path $logFile -Value "=========================================="

# 跑 daily_run,所有输出(含 stderr)合并写入日志
python -X utf8 scripts\daily_run.py *>&1 | Tee-Object -FilePath $logFile -Append

$exitCode = $LASTEXITCODE
Add-Content -Path $logFile -Value "`nExit code: $exitCode"
exit $exitCode
