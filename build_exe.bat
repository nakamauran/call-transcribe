@echo off
rem Usage: build_exe.bat [cuda|directml|cpu]
if "%~1"=="" (
  powershell -ExecutionPolicy Bypass -File "%~dp0build_exe.ps1"
) else (
  powershell -ExecutionPolicy Bypass -File "%~dp0build_exe.ps1" -Provider %1
)
