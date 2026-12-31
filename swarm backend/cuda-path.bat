@echo off
rem Called inside the launcher's setlocal. Choose a directory that actually
rem contains the DLL, including the bin\x64 layout of NVIDIA's redistributable.
set "PATH=%PATH:"=%"
set "CUDA_BIN="
if defined CUDA_PATH call :try "%CUDA_PATH%"
if defined CUDA_HOME call :try "%CUDA_HOME%"
for /d %%d in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.*") do call :try "%%~fd"
call :try "%~dp0..\ref\cuda"
if defined CUDA_BIN (
    set "PATH=%CUDA_BIN%;%PATH%"
    exit /b 0
)
where cublasLt64_13.dll >nul 2>nul
if not errorlevel 1 exit /b 0
echo Cannot find cublasLt64_13.dll. Set CUDA_PATH to CUDA 13 or run build.bat to install it locally. 1>&2
exit /b 1

:try
if defined CUDA_BIN exit /b 0
if exist "%~1\bin\cublasLt64_13.dll" set "CUDA_BIN=%~1\bin"
if exist "%~1\bin\x64\cublasLt64_13.dll" set "CUDA_BIN=%~1\bin\x64"
if defined CUDA_BIN if exist "%~1\bin\nvcc.exe" set "CUDA_PATH=%~1"
exit /b 0
