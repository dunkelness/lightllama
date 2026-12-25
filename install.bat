@echo off
rem LightLlama installer for Windows: runs install.ps1 next to this file.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" echo Install failed with code %RC%. See routes printed above.
if "%LIGHTLLAMA_NO_PAUSE%"=="" pause
exit /b %RC%
