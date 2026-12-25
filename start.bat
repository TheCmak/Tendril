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
uv sync --frozen --quiet
if errorlevel 1 goto fail
uv run --frozen --no-sync python -m topopt.server %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Something went wrong. The message above says what.
pause
exit /b 1
