# Launch Mandya Crop Classification App with a live public https:// URL via Cloudflare Quick Tunnel
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment Python not found at $VenvPython"
}

# Locate cloudflared (supports freshly installed winget location before shell restart)
$CloudflaredCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
if ($CloudflaredCmd) {
    $Cloudflared = $CloudflaredCmd.Source
} elseif (Test-Path "C:\Program Files (x86)\cloudflared\cloudflared.exe") {
    $Cloudflared = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
} elseif (Test-Path "C:\Program Files\cloudflared\cloudflared.exe") {
    $Cloudflared = "C:\Program Files\cloudflared\cloudflared.exe"
} else {
    throw "cloudflared not found. Install via: winget install --id Cloudflare.cloudflared -e"
}

# Stop any stale listener on port 8501 cleanly
$existing = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Stopping existing process on port 8501..." -ForegroundColor Yellow
    $existing | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 1
}

Write-Host "Starting Streamlit CUDA backend on http://localhost:8501 ..." -ForegroundColor Cyan
$StOutLog = Join-Path $RepoRoot ".streamlit_tunnel_stdout.log"
$StErrLog = Join-Path $RepoRoot ".streamlit_tunnel_stderr.log"
$StProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "streamlit", "run", "app\streamlit_app.py", "--server.port", "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false" `
    -PassThru -NoNewWindow -RedirectStandardOutput $StOutLog -RedirectStandardError $StErrLog

try {
    $ready = $false
    for ($i = 0; $i -lt 45; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "http://localhost:8501/_stcore/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) { $ready = $true; break }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $ready) {
        throw "Streamlit failed to become ready on port 8501. Check $StErrLog"
    }
    Write-Host "Streamlit ready! Launching Cloudflare Quick Tunnel (Ctrl+C to stop)..." -ForegroundColor Green
    Write-Host "Watch for your live https://<subdomain>.trycloudflare.com link below:`n" -ForegroundColor Green
    & $Cloudflared tunnel --url http://localhost:8501
} finally {
    if ($StProc -and -not $StProc.HasExited) {
        Write-Host "`nStopping Streamlit server (PID $($StProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $StProc.Id -Force -ErrorAction SilentlyContinue
    }
}
