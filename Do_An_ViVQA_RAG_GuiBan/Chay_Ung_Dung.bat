@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1"
if %errorlevel% neq 0 (
    echo.
    echo [Co loi xay ra] Nhan phim bat ky de dong cua so...
    pause >nul
)
