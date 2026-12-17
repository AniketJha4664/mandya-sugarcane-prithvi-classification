# Launch Mandya Crop Classification App with an instant zero-Cloudflare public https:// URL via localhost.run SSH
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment Python not found at $VenvPython"
}

$existing = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Stopping existing process on port 8501..." -ForegroundColor Yellow
    $existing | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 1
}

Write-Host "Starting Streamlit CUDA backend on http://127.0.0.1:8501 ..." -ForegroundColor Cyan
$StOutLog = Join-Path $RepoRoot ".streamlit_tunnel_stdout.log"
$StErrLog = Join-Path $RepoRoot ".streamlit_tunnel_stderr.log"
$StProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "streamlit", "run", "app\streamlit_app.py", "--server.address", "127.0.0.1", "--server.port", "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false" `
    -PassThru -NoNewWindow -RedirectStandardOutput $StOutLog -RedirectStandardError $StErrLog

try {
    $ready = $false
    for ($i = 0; $i -lt 45; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8501/_stcore/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) { $ready = $true; break }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $ready) {
        throw "Streamlit failed to become ready on 127.0.0.1:8501. Check $StErrLog"
    }
    Write-Host "Streamlit ready on http://127.0.0.1:8501 (StatusCode 200)." -ForegroundColor Green
    Write-Host "Starting SSH HTTPS tunnel via nokey@localhost.run (Ctrl+C to stop)..." -ForegroundColor Green
    & ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8501 nokey@localhost.run
} finally {
    if ($StProc -and -not $StProc.HasExited) {
        Write-Host "`nStopping Streamlit server (PID $($StProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $StProc.Id -Force -ErrorAction SilentlyContinue
    }
}
