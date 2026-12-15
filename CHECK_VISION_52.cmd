@echo off
setlocal
cd /d "%~dp0"
if not exist "replay52\*.png" goto :images
if not exist ".venv52\Scripts\python.exe" (
    py -3.12 -m venv .venv52
    if errorlevel 1 goto :failed
)
set "PY=.venv52\Scripts\python.exe"
set "COCFARM_TACTICAL_MODEL=auto"
set "COCFARM_VISION_PROVIDER=auto"
set "COCFARM_DISABLE_ONNX="
set "COCFARM_MODELS_DIR="
set "QT_QPA_PLATFORM=offscreen"
set "OPENBLAS_NUM_THREADS=1"
"%PY%" -m pip install -c packaging\constraints.txt -e ".[vision-dml,stream,dev]"
if errorlevel 1 goto :failed
"%PY%" -m pytest -n 2 -q tests\test_vision52.py tests\test_tactical_onnx.py tests\test_live_spells.py tests\test_reward_deployment.py
if errorlevel 1 goto :failed
set "COMPARE="
if exist "models\coc_defenses.onnx" set "COMPARE=--legacy"
"%PY%" -m scripts.benchmark_vision52 replay52 --require-dml %COMPARE% --output gpu-check.json
if errorlevel 1 goto :failed
echo DirectML replay passed. Results saved in gpu-check.json.
echo To open COCFARM separately, run .venv52\Scripts\farmbot.exe gui
pause
exit /b 0
:images
echo Put game-only PNG screenshots into replay52 first.
:failed
echo Verification failed. Check the error above. No game inputs were sent by this script.
pause
exit /b 1
