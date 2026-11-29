@echo off
rem Drag-and-drop audio/video files OR folders onto this file.
rem Results (md + srt by default) are saved next to each source file.
rem Folders: all audio/video files inside; files that already have results are skipped.
rem Optional before running: set WHISPER_LANG=ru (or en / he) to force the language.
setlocal
set "LANGARG="
if defined WHISPER_LANG set "LANGARG=-Language %WHISPER_LANG%"

for %%F in (%*) do (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0transcribe.ps1" "%%~fF" %LANGARG%
)
pause
