# Demo local tren may. Redis khong bat buoc.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Tao .venv va cai thu vien..."
    python -m venv (Join-Path $PSScriptRoot ".venv")
    & $python -m pip install --upgrade pip
    & $python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
}

$model = Join-Path $PSScriptRoot "models\xgboost_model.json"
if (-not (Test-Path $model)) {
    Write-Host "Huan luyen bo du lieu gia lap..."
    & $python -m src.modeling.trainer --synthetic
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python -m src.modeling.evaluator
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Mo http://127.0.0.1:8000/docs"
& $python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
