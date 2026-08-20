# Starts both halves of the AegisRoad dashboard.
#
# The frontend (App.tsx) polls http://127.0.0.1:8000 every 5s and shows
# "not connected" whenever the FastAPI server in ml/ isn't running, so
# `npm run dev` on its own is never enough.
#
#   .\start.ps1

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

$python = Join-Path $root 'ml\venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Error "No venv at $python. Create it first: cd ml; python -m venv venv; .\venv\Scripts\pip install -r requirements.txt"
}

# Backend must run with ml/ as the working directory -- server.py opens
# roads.db and mounts ESP32_images/ and static/ by relative path.
Write-Host 'Starting backend on http://127.0.0.1:8000 ...' -ForegroundColor Cyan
Start-Process -FilePath $python `
    -ArgumentList '-m', 'uvicorn', 'server:app', '--host', '127.0.0.1', '--port', '8000', '--reload' `
    -WorkingDirectory (Join-Path $root 'ml')

# Loading YOLO takes a while; wait for the health route before handing over.
Write-Host 'Waiting for the API to come up (YOLO load is slow on first start) ...'
$up = $false
foreach ($i in 1..60) {
    try {
        Invoke-RestMethod -Uri 'http://127.0.0.1:8000/' -TimeoutSec 2 | Out-Null
        $up = $true
        break
    } catch {
        Start-Sleep -Seconds 2
    }
}

if ($up) {
    Write-Host 'API is up.' -ForegroundColor Green
} else {
    Write-Warning 'API did not respond within ~2 minutes. Check the backend window for a traceback; the dashboard will show "not connected" until it starts.'
}

Write-Host 'Starting frontend on http://localhost:5173 ...' -ForegroundColor Cyan
Set-Location (Join-Path $root 'frontend')
npm run dev
