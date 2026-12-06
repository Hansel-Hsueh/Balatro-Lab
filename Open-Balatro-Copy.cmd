@echo off
pushd "%~dp0"
".venv\Scripts\python.exe" lab_server.py --manual
if errorlevel 1 pause
popd
