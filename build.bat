@echo off
setlocal
rem Builds everything on Windows: the command line program and the SwarmUI server. Double-click it, or run it again after
rem pulling changes. It checks for the tools it needs but installs none, and downloads CUTLASS and FlashAttention-2 into
rem ref\ once. CUDA_PATH picks the toolkit, and CUDA_ARCH the GPUs to build for (README, Quick start).
cd /D "%~dp0"

rem A stray quote in PATH hides every later entry from cmd, including cargo, so drop quotes here. rustup adds cargo to
rem PATH only for new windows, so its folder goes at the end.
set "PATH=%PATH:"=%"
set "PATH=%PATH%;%USERPROFILE%\.cargo\bin"

set "ERR=Rust is missing. Install it from https://rustup.rs, then run this again."
where cargo >nul 2>nul
if errorlevel 1 goto failed

set "ERR=git is missing. Install it from https://git-scm.com/download/win, then run this again."
where git >nul 2>nul
if errorlevel 1 goto failed

set "ERR=the C++ compiler is missing. Install Build Tools for Visual Studio 2022 with 'Desktop development with C++'."
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto failed
"%VSWHERE%" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | findstr "." >nul
if errorlevel 1 goto failed

rem CUDA_PATH can point at an older toolkit installed beside CUDA 13, so check it before the default folders
set "CUDA="
if defined CUDA_PATH call :try_cuda "%CUDA_PATH%"
for /d %%d in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.*") do call :try_cuda "%%~d"
set "ERR=the CUDA 13 toolkit wasn't found. Install it from https://developer.nvidia.com/cuda-downloads, or set CUDA_PATH to its folder."
if not defined CUDA goto failed
set "CUDA_PATH=%CUDA%"
echo CUDA toolkit: %CUDA_PATH%

rem CUTLASS and FlashAttention-2 come with comfy-kitchen, at the commit build.rs names
if not defined CUTLASS_DIR goto kitchen
if not defined FLASH_ATTN_DIR goto kitchen
goto build

:kitchen
set "COMMIT="
for /f tokens^=2^ delims^=^" %%a in ('findstr /C:"const COMFY_KITCHEN_COMMIT" build.rs') do set "COMMIT=%%a"
set "ERR=couldn't read COMFY_KITCHEN_COMMIT from build.rs."
if not defined COMMIT goto failed
set "KITCHEN=ref\comfy-kitchen"

rem Without its own .git, git would act on this repository instead
if exist "%KITCHEN%\.git" goto have_repo
set "ERR=couldn't create %KITCHEN%."
git init -q "%KITCHEN%"
if errorlevel 1 goto failed
git -C "%KITCHEN%" remote add origin https://github.com/Comfy-Org/comfy-kitchen
if errorlevel 1 goto failed

:have_repo
set "HEAD="
for /f %%a in ('git -C "%KITCHEN%" rev-parse -q --verify HEAD') do set "HEAD=%%a"
if not "%HEAD%"=="%COMMIT%" goto download
if not exist "%KITCHEN%\third_party\cutlass\include\cutlass\cutlass.h" goto download
if not exist "%KITCHEN%\third_party\flash-attention\csrc\flash_attn\src\flash.h" goto download
goto build

:download
echo Downloading CUTLASS and FlashAttention-2 into %KITCHEN%...
rem A new checkout needs no history; an existing one keeps what it has
set "DEPTH="
if not defined HEAD set "DEPTH=--depth 1"
set "ERR=the download into %KITCHEN% failed (see above). Run this again to retry; if it keeps failing, delete that folder first."
git -C "%KITCHEN%" fetch %DEPTH% origin %COMMIT%
if errorlevel 1 goto failed
git -C "%KITCHEN%" checkout -q --detach %COMMIT%
if errorlevel 1 goto failed
git -C "%KITCHEN%" submodule update --init %DEPTH%
if errorlevel 1 goto failed
if not exist "%KITCHEN%\third_party\cutlass\include\cutlass\cutlass.h" goto failed
if not exist "%KITCHEN%\third_party\flash-attention\csrc\flash_attn\src\flash.h" goto failed

:build
echo Building. The first build takes several minutes, with little output while the GPU kernels compile...
set "ERR=cargo reported an error (see above). If it couldn't replace an .exe file, stop SwarmUI and the server, then run this again."
cargo build --release -p diffusion -p comfy-server --features comfy-server/native --bin diffusion --bin comfy-server
if errorlevel 1 goto failed

set "OUT=%CD%\target"
if defined CARGO_TARGET_DIR set "OUT=%CARGO_TARGET_DIR%"
echo.
echo Done. The programs are in %OUT%\release:
echo   diffusion.exe      makes images from the command line
echo   comfy-server.exe   the SwarmUI backend
echo README.md has the next steps: "Models", then "Generate from the command line" or "Generate from SwarmUI".
pause
exit /b 0

:try_cuda
if defined CUDA exit /b
if not exist "%~1\bin\nvcc.exe" exit /b
"%~1\bin\nvcc.exe" --version | findstr /C:"release 13." >nul
if not errorlevel 1 set "CUDA=%~1"
exit /b

:failed
echo.
echo Build stopped: %ERR%
pause
exit /b 1
