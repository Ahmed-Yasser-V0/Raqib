@echo off
rem Raqib - use the NVIDIA graphics card (run once). Downloads about 3 GB.
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" ( echo Run setup.bat first. & pause & exit /b 1 )
where nvidia-smi >nul 2>nul || ( echo No NVIDIA graphics card driver found. Raqib will keep using the CPU. & pause & exit /b 1 )
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo.
echo Installing PyTorch for NVIDIA cards (CUDA 12.8)...
".venv\Scripts\python.exe" -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128 > gpu_log.txt 2>&1
if errorlevel 1 (
  echo CUDA 12.8 build not available for this Python, trying CUDA 12.6...
  ".venv\Scripts\python.exe" -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126 >> gpu_log.txt 2>&1
)
".venv\Scripts\python.exe" -c "import torch; ok = torch.cuda.is_available(); print('Graphics card ready:', torch.cuda.get_device_name(0) if ok else 'NO - see gpu_log.txt'); raise SystemExit(0 if ok else 1)"
if errorlevel 1 ( echo Raqib still works on the CPU. Send gpu_log.txt to Claude. ) else ( echo Done. Start Raqib with run.bat; it will say "Running on: ..." with your card. )
pause
