@echo off
rem Manual start in a console window (for debugging).
rem Normally the server runs as a scheduled task: whisper_service.ps1 start / stop / status.
rem Do not run both at once: the port will be busy. Settings: whisper.env. Log: whisper.log.
cd /d %~dp0
python whisper_server.py
pause
