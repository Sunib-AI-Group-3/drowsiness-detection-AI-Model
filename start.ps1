# Native Windows launcher for VigilAI (No Docker)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$UvCmd = Get-Command uv -ErrorAction SilentlyContinue

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[VigilAI] Creating Python 3.12 virtual environment (.venv)..." -ForegroundColor Cyan
    if ($UvCmd) {
        uv venv .venv --python 3.12
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            py -3.12 -m venv .venv
        } catch {
            py -3.11 -m venv .venv
        }
    } else {
        python -m venv .venv
    }
}

Write-Host "[VigilAI] Syncing Python dependencies..." -ForegroundColor Cyan
if ($UvCmd) {
    uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
} else {
    .\.venv\Scripts\pip.exe install -r requirements.txt
}

Push-Location Frontend
if (-not (Test-Path "node_modules")) {
    Write-Host "[VigilAI] Installing Frontend dependencies..." -ForegroundColor Cyan
    npm install
}
Write-Host "[VigilAI] Building Frontend production bundle..." -ForegroundColor Cyan
npm run build
Pop-Location

$Port = if ($env:PORT) { $env:PORT } else { "8000" }
Write-Host "[VigilAI] Launching unified app on http://localhost:$Port" -ForegroundColor Green
.\.venv\Scripts\python.exe run.py --port $Port
