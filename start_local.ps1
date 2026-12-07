param(
    [switch]$Install,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SpeakAI-Eval - Local Bare-Metal Dev (Python GPU + Next.js)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = Join-Path $RepoRoot "venv_dfn\Scripts\python.exe"
}
if (-not (Test-Path $PyExe)) {
    throw "Khong tim thay Python venv (.venv hoac venv_dfn) tai $RepoRoot."
}

if ($Install) {
    Push-Location (Join-Path $RepoRoot "web")
    npm install
    Pop-Location
}

$EnvFile = Join-Path $RepoRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $idx = $line.IndexOf("=")
            $k = $line.Substring(0, $idx).Trim()
            $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
            [Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
}

$env:PYTHONPATH = "$RepoRoot;$RepoRoot\speaker-diarize"
$env:SPEAKAI_HOST = "127.0.0.1"
$env:SPEAKAI_PORT = "8000"
$env:INTERNAL_SPEAKAI_API_URL = "http://127.0.0.1:8000"
$env:SPEAKAI_API_URL = "http://127.0.0.1:8000"
$env:NEXT_PUBLIC_SPEAKAI_API_URL = "http://127.0.0.1:8000"
$env:MEDIA_ROOT = Join-Path $RepoRoot "uploads\media"
$env:NGINX_ACCEL_MEDIA = "false"

New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "logs") | Out-Null
New-Item -ItemType Directory -Force -Path $env:MEDIA_ROOT | Out-Null

Write-Host "[1/2] Khoi dong FastAPI AI GPU Backend tren http://127.0.0.1:8000..." -ForegroundColor Yellow
$GpuProc = Start-Process -FilePath $PyExe -ArgumentList @("-u", "backend_api.py") -WorkingDirectory $RepoRoot -PassThru

Write-Host "[2/2] Khoi dong Next.js Dev Server tren http://127.0.0.1:3000..." -ForegroundColor Yellow
$WebProc = Start-Process -FilePath "npm.cmd" -ArgumentList @("run", "dev", "--", "-p", "3000", "-H", "127.0.0.1") -WorkingDirectory (Join-Path $RepoRoot "web") -PassThru

Write-Host ""
Write-Host "  Web UI : http://127.0.0.1:3000 (PID=$($WebProc.Id))" -ForegroundColor Green
Write-Host "  AI API : http://127.0.0.1:8000 (PID=$($GpuProc.Id))" -ForegroundColor Green
Write-Host "  (Luu y: Can PostgreSQL chay san tai $($env:POSTGRES_HOST):$($env:POSTGRES_PORT))" -ForegroundColor Gray

if (-not $NoBrowser) {
    Start-Sleep -Seconds 3
    Start-Process "http://127.0.0.1:3000"
}
