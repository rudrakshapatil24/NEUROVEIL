<#
.SYNOPSIS
    Starts MODEL AUTOPSY (FastAPI backend + React/Vite frontend) locally on Windows.
.DESCRIPTION
    Validates .venv and frontend/node_modules, starts uvicorn on port 8000 and
    Vite on port 5173, waits for /api/health, and opens http://localhost:5173.
    No Docker, Redis, or external services required.
#>
[CmdletBinding()]
param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $RepoRoot "frontend"
$NodeModules = Join-Path $FrontendDir "node_modules"

Write-Host "=== NEUROVEIL Local Launcher ===" -ForegroundColor Cyan
Write-Host "See beyond the predictions." -ForegroundColor Gray

if (-not (Test-Path $VenvPython)) {
    Write-Error "Python virtual environment not found at $VenvPython. Run 'python -m venv .venv' and '.\.venv\Scripts\pip install -e .[dev]' first."
    exit 1
}

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js / npm is not installed or not on PATH."
    exit 1
}

if (-not (Test-Path $NodeModules)) {
    Write-Host "Installing frontend npm dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    try {
        npm install --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
    } finally {
        Pop-Location
    }
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Gray
$BackendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $RepoRoot `
    -PassThru

$Healthy = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    if ($BackendProc.HasExited) {
        Write-Error "FastAPI backend exited unexpectedly with code $($BackendProc.ExitCode)."
        exit 1
    }
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $Healthy = $true
            break
        }
    } catch {
        # Still starting
    }
}

if (-not $Healthy) {
    Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    Write-Error "FastAPI backend did not respond on http://127.0.0.1:8000/api/health within 15 seconds."
    exit 1
}

Write-Host "Backend healthy! Starting React/Vite frontend on http://localhost:5173 ..." -ForegroundColor Green
$FrontendProc = Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/c", "npm run dev" `
    -WorkingDirectory $FrontendDir `
    -PassThru

Start-Sleep -Seconds 3
Write-Host ""
Write-Host "NEUROVEIL is ready at: http://localhost:5173" -ForegroundColor Cyan
Write-Host "API Docs available at:     http://127.0.0.1:8000/docs" -ForegroundColor DarkCyan
Write-Host "Press Ctrl+C in this window to stop both servers." -ForegroundColor Gray

if (-not $NoBrowser) {
    Start-Process "http://localhost:5173"
}

try {
    Wait-Process -Id $BackendProc.Id, $FrontendProc.Id
} finally {
    Write-Host "Stopping NEUROVEIL servers..." -ForegroundColor Yellow
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($FrontendProc -and -not $FrontendProc.HasExited) {
        Stop-Process -Id $FrontendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
