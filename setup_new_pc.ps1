$ErrorActionPreference = "Stop"
Write-Host "=== Mandya Geo-AI Command Center: New PC Setup ===" -ForegroundColor Cyan

# 1. Check Python 3.10 / 3.11
$pyCmd = $null
foreach ($cand in @("py -3.11", "py -3.10", "python")) {
    try {
        $ver = Invoke-Expression "$cand --version 2>&1"
        if ($ver -match "Python 3\.(10|11)\.") {
            $pyCmd = $cand
            Write-Host "Found $ver ($cand)" -ForegroundColor Green
            break
        }
    } catch {}
}
if (-not $pyCmd) {
    Write-Host "Python 3.10 or 3.11 not found. Please install Python 3.11 from https://www.python.org/downloads/ and re-run." -ForegroundColor Red
    exit 1
}

# 2. Create .venv
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment .venv..." -ForegroundColor Yellow
    Invoke-Expression "$pyCmd -m venv .venv"
}

$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip

# 3. Install requirements.txt
Write-Host "Installing requirements.txt..." -ForegroundColor Yellow
& $venvPy -m pip install -r requirements.txt

# 4. Optional CUDA PyTorch if NVIDIA GPU is detected
$hasGpu = $false
try {
    $null = nvidia-smi 2>$null
    if ($LASTEXITCODE -eq 0) { $hasGpu = $true }
} catch {}

if ($hasGpu) {
    $ans = Read-Host "NVIDIA GPU detected! Install CUDA PyTorch (cu121) for Prithvi-EO-2.0-600M & GPU DL? (y/n)"
    if ($ans -eq "y" -or $ans -eq "Y") {
        & $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    }
}

# 5. Copy .env.example -> .env if missing
if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (edit GEE_PROJECT_ID if using live GEE)." -ForegroundColor Green
}

Write-Host "`nSetup complete! Run .\run_app.ps1 to launch the Streamlit app." -ForegroundColor Green
