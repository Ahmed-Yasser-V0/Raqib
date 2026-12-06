@echo off
rem Raqib - use the NVIDIA graphics card (run once). Downloads about 3 GB.
rem Replaces the CPU-only PyTorch with the CUDA build (a plain upgrade won't, same version number).
chcp 65001 >nul
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo Run setup.bat first. & pause & exit /b 1 )
where nvidia-smi >nul 2>nul || ( echo No NVIDIA graphics card driver found. Raqib will keep using the CPU. & pause & exit /b 1 )
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo. > gpu_log.txt
for %%C in (cu130 cu129 cu128 cu126) do (
  %PY% -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 || (
    echo Trying PyTorch for CUDA %%C ...
    %PY% -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/%%C >> gpu_log.txt 2>&1
  )
)
%PY% -c "import torch; ok = torch.cuda.is_available(); print('Graphics card ready:', torch.cuda.get_device_name(0) if ok else 'NO - see gpu_log.txt'); raise SystemExit(0 if ok else 1)"
if errorlevel 1 ( echo Raqib still works on the CPU. Send gpu_log.txt to Claude. ) else ( echo Done. Start Raqib with run.bat; it will say "Running on: ..." with your card. )
pause
