@echo off
rem Starts Tendril on Windows. First run installs everything into .venv
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv ^(Python package manager^)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
rem The GPU solver is only installed where there is an NVIDIA card
set "EXTRA="
nvidia-smi >nul 2>nul
if not errorlevel 1 set "EXTRA=--extra gpu"
uv sync --frozen --quiet %EXTRA%
if errorlevel 1 goto fail
uv run --frozen --no-sync python -m topopt.server %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Something went wrong. The message above says what.
pause
exit /b 1
