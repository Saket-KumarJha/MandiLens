@echo off
setlocal
cd /d "%~dp0"
title MandiLens Dashboard

echo ========================================
echo       Starting MandiLens Dashboard
echo ========================================
echo.

REM Open Chrome only after the Flask server accepts a connection.
start "" /B powershell -NoProfile -Command "$deadline=(Get-Date).AddSeconds(90); do { Start-Sleep -Milliseconds 500; try { $c=New-Object Net.Sockets.TcpClient; $c.Connect('127.0.0.1',5000); $c.Close(); Start-Process 'http://127.0.0.1:5000'; exit } catch {} } while ((Get-Date) -lt $deadline); Write-Host 'Flask did not start within 90 seconds.'"
python app.py
pause
