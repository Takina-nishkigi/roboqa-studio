@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

set "PY_BIN="
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
) else (
    set "PY_BIN=python"
)

echo ========================================================
echo   RoboQA Studio - Local Robotics Data Workbench
echo   URL: http://127.0.0.1:8000  (API Docs: /docs)
echo   Press Ctrl+C in this window to stop the server.
echo ========================================================
echo.

start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"
"%PY_BIN%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

endlocal
