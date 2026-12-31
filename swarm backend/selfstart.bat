@echo off
setlocal EnableDelayedExpansion
rem SwarmUI runs this for the comfy-rust Self-Starting backend, and adds the port and model paths as arguments.
rem It doesn't build, so SwarmUI isn't held up: build first with build.bat in the repository's root, or use start-backend.bat.
cd /D "%~dp0"

set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin"
rem Without that toolkit, the one build.bat downloaded. Its libraries are in bin\x64.
if not exist "%CUDA_BIN%" if exist "..\ref\cuda\bin\x64" for %%d in ("..\ref\cuda") do set "CUDA_BIN=%%~fd\bin\x64"
rem The repository is one Cargo workspace, so the server is built into the root's target folder.
set "SERVER=..\target\release\comfy-server.exe"

if not exist "%SERVER%" (
    echo %SERVER% is missing. Build it with build.bat, in the repository's root.
    exit /b 1
)

rem A stray quote in PATH hides every later entry from cmd, so drop quotes here.
set "PATH=%CUDA_BIN%;!PATH:"=!"
rem The node editor for the Comfy Workflow tab, where a comfy-canvas checkout is in ref\.
set "CANVAS="
if exist "..\ref\comfy-canvas\web\index.html" set "CANVAS=--canvas-dir ..\ref\comfy-canvas\web"
"%SERVER%" --engine native %CANVAS% %*
