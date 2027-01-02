@echo off
setlocal DisableDelayedExpansion
call :setup
set "result=%errorlevel%"
if not "%result%"=="0" echo Setup stopped. See the message above.
pause
exit /b %result%

:setup
echo Install a NEW SwarmUI and comfy-rust backend. Allow several minutes and several GB plus CUDA.
echo Install Git and MSVC Build Tools 2022 with Desktop development with C++ first.
where git >nul 2>nul || exit /b 1
set "root=%USERPROFILE%\Swarm-Rust"
set /p "root=New installation folder [%root%]: "
set "root=%root:"=%"
if exist "%root%\.installing-swarm-rust" goto resume
if exist "%root%" (
    echo Choose a new folder that does not already exist.
    exit /b 1
)
mkdir "%root%" || exit /b 1
type nul > "%root%\.installing-swarm-rust" || exit /b 1
:resume
cd /d "%root%" || exit /b 1
set "PATH=%CD%\.dotnet;%USERPROFILE%\.cargo\bin;%PATH%"
cargo --version >nul 2>nul && goto sdk
choice /m "Install Rust for your user account with rustup"
if errorlevel 2 exit /b 1
curl.exe -fsSL https://win.rustup.rs/x86_64 -o rustup-init.exe || exit /b 1
rustup-init.exe -y --profile minimal || exit /b 1
:sdk
dotnet --list-sdks 2>nul | findstr /b /l "10." >nul && goto backend
echo Installing the .NET 10 SDK locally
curl.exe -fsSL https://dot.net/v1/dotnet-install.ps1 -o dotnet-install.ps1 || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File dotnet-install.ps1 -Channel 10.0 -InstallDir "%CD%\.dotnet" || exit /b 1
:backend
if exist comfy-rust\.git goto install
if not exist "%~dp0swarm backend\tools\install\NewSwarm.cs" goto download
if not exist "%~dp0.git" goto download
choice /m "Build and link the backend from %~dp0. Keep it in place. Choose No to download a fresh checkout"
if errorlevel 2 goto download
set "SOURCE_DIR=%~dp0"
powershell -NoProfile -Command "if ((Get-Location).Path.StartsWith($env:SOURCE_DIR, [StringComparison]::OrdinalIgnoreCase)) {throw 'Choose a folder outside the backend checkout.'}" || exit /b 1
mklink /J "comfy-rust" "%~dp0." || exit /b 1
goto install
:download
git clone https://github.com/BetaDoggo/comfyui-backend-but-rust comfy-rust || exit /b 1
:install
dotnet run --project "comfy-rust\swarm backend\tools\install" -- "%CD%\comfy-rust" --new-swarm
exit /b %errorlevel%
