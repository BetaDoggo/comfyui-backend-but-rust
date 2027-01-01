@echo off
setlocal DisableDelayedExpansion
where dotnet >nul 2>nul
if errorlevel 1 (
    echo Install the .NET SDK used by SwarmUI first.
    if "%~1"=="" pause
    exit /b 1
)
dotnet run --project "%~dp0swarm backend\tools\install" -- "%~dp0." %*
set "RESULT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RESULT%
