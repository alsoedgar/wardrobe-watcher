@echo off
setlocal
where uv.exe >nul 2>&1
if errorlevel 1 (
    python "%~dp0demo.py" --open
) else (
    uv run --python 3.11 --script "%~dp0demo.py" --open
)
if errorlevel 1 (
    echo Could not start the local demo. Check the error above.
    echo Use uv or install Python 3.11 with onnxruntime, numpy and pillow.
    pause
    exit /b 1
)
