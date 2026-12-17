$ErrorActionPreference = "Stop"
if (-not (Test-Path ".\.venv\Scripts\Activate.ps1")) {
    Write-Host ".venv not found! Run .\setup_new_pc.ps1 first." -ForegroundColor Red
    exit 1
}
. .\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
