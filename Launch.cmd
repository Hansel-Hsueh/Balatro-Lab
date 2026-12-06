@echo off
setlocal
cd /d "%~dp0"
set "BALATRO_LAUNCH_SCRIPT=%~dp0Launch.ps1"
set "BALATRO_LAUNCH_ARG="
if /i "%~1"=="--no-browser" set "BALATRO_LAUNCH_ARG= -NoBrowser"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $q=[char]34; Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -WorkingDirectory (Get-Location).Path -WindowStyle Normal -ArgumentList ('-NoLogo -NoProfile -NoExit -ExecutionPolicy RemoteSigned -File ' + $q + $env:BALATRO_LAUNCH_SCRIPT + $q + $env:BALATRO_LAUNCH_ARG)"
if errorlevel 1 pause
