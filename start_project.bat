@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create .venv. Make sure Python 3.12+ is installed.
        pause
        exit /b 1
    )
    echo Installing dependencies...
    ".venv\Scripts\python.exe" -m pip install -r backend\requirements-colab.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

set ENGINE=colab
set AVATAR=mesh
set COLAB_AUTH=oauth2
set FLAME_LICENSE_ACCEPTED=1
set MAX_UPLOAD_MB=20
set MAX_AVATAR_MB=50
set MAX_AUDIO_SECONDS=60

echo Starting Talking Head Studio on http://127.0.0.1:8000 ...
echo Press Ctrl+C to stop the server and Colab session.
start "" http://127.0.0.1:8000

cd /d "%~dp0backend"
"..\.venv\Scripts\python.exe" -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
endlocal
