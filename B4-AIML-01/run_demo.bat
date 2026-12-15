@echo off
title InsureClaim Vision - Live Working Demo Launcher
cls
echo =====================================================================
echo           INSURECLAIM VISION - WORKING DEMO LAUNCHER
echo    Motor Claims Damage Assessment, Fraud Screening & Decision Platform
echo =====================================================================
echo.

set VENV_PY=.\.venv\Scripts\python.exe

if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found at .\.venv\Scripts\python.exe
    echo Please create the virtual environment and install requirements first:
    echo   uv venv
    echo   uv pip install -r backend\requirements.txt
    pause
    exit /b 1
)

echo [1/3] Checking trained AI models...
if not exist "backend\models\vision_weights.pt" (
    echo [INFO] Training Computer Vision model on Kaggle Car Damage Dataset...
    "%VENV_PY%" backend\train_on_kaggle.py
)
if not exist "backend\models\fraud_model.json" (
    echo [INFO] Training XGBoost Fraud model...
    "%VENV_PY%" backend\train_models.py
)

echo [2/3] Checking Frontend build...
if not exist "frontend\dist\index.html" (
    echo [INFO] Building React 18 production bundle...
    npm --prefix frontend run build
)

echo [3/3] Starting InsureClaim Vision Server on http://127.0.0.1:8000 ...
echo.
echo =====================================================================
echo Dashboard URL:      http://localhost:8000/
echo Swagger API Docs:   http://localhost:8000/docs
echo API Metrics/Health: http://localhost:8000/metrics
echo =====================================================================
echo.
echo Press Ctrl+C in this window anytime to terminate the server.
echo.

start "" "http://localhost:8000/"

"%VENV_PY%" -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
