@echo off
setlocal
rem Builds everything on Windows: the command line program and the SwarmUI server. Double-click it, or run it again after
rem pulling changes. It checks for the tools it needs, and downloads CUTLASS and FlashAttention-2 into ref\ once. Without
rem a CUDA 13 toolkit it offers to download the parts the build needs into ref\cuda; --download-cuda does that without
rem asking. On its own, outside the repository, it clones the repository beside itself and builds that.
rem CUDA_PATH picks the toolkit, and CUDA_ARCH the GPUs to build for (README, Quick start).
cd /D "%~dp0"

rem A stray quote in PATH hides every later entry from cmd, including cargo, so drop quotes here. rustup adds cargo to
rem PATH only for new windows, so its folder goes at the end.
set "PATH=%PATH:"=%"
set "PATH=%PATH%;%USERPROFILE%\.cargo\bin"

rem On its own: get the repository, and let the script in it do the rest. No goto here: a build.bat downloaded from GitHub
rem by itself has LF line ends, and cmd can miss labels in such a file.
set "REPO=comfyui-backend-but-rust"
if not exist "build.rs" if not exist "Cargo.toml" (
    if not exist "%REPO%" (
        echo The source code isn't here, so this downloads it into the folder %REPO%...
        git clone "https://github.com/BetaDoggo/%REPO%" "%REPO%"
        if errorlevel 1 (
            echo.
            echo Build stopped: couldn't download the source code, see above. It needs git, from https://git-scm.com/download/win
            pause
            exit /b 1
        )
    )
    if not exist "%REPO%\build.bat" (
        echo Build stopped: the folder %REPO% isn't a copy of the repository. Move it away, then run this again.
        pause
        exit /b 1
    )
    call "%REPO%\build.bat" %*
    exit /b
)

echo First build: allow several minutes and several GB of disk space, plus room for CUDA.
set "DOWNLOAD_CUDA="
if "%~1"=="" goto options_done
set "ERR=unknown option. The only one is --download-cuda."
if not "%~1"=="--download-cuda" goto failed
if not "%~2"=="" goto failed
set "DOWNLOAD_CUDA=1"
:options_done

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
call :try_cuda "%CD%\ref\cuda"
if defined CUDA goto have_cuda

echo The CUDA 13 toolkit wasn't found.
if defined DOWNLOAD_CUDA goto download_cuda
if defined COMFY_RUST_HEADLESS (
    set "ERR=CUDA 13 is missing. Install it first or pass --download-cuda to setup."
    goto failed
)
echo This can download the parts it needs from NVIDIA into ref\cuda: 490 MB, and about 1.5 GB of disk space while it unpacks.
echo They are under NVIDIA's license: https://docs.nvidia.com/cuda/eula/index.html
set "ANSWER="
set /p "ANSWER=Accept the license and download them? [y/N] "
set "ERR=CUDA 13 is needed. Install it from https://developer.nvidia.com/cuda-downloads, set CUDA_PATH to its folder, or run this with --download-cuda."
if not defined ANSWER goto failed
set "ANSWER=%ANSWER:"=%"
if /i "%ANSWER%"=="y" goto download_cuda
if /i "%ANSWER%"=="yes" goto download_cuda
goto failed

:download_cuda
rem Archives and unpacked files stay in ref\cuda.part until all of it is there, so ref\cuda is never half a toolkit and a
rem retry continues where the last one stopped. Windows' own curl and tar: git's tar can't unpack a zip.
set "SYS=%SystemRoot%\System32"
set "ERR=curl.exe or tar.exe is missing from Windows, and downloading CUDA needs them. Update Windows, or install CUDA 13 from https://developer.nvidia.com/cuda-downloads."
if not exist "%SYS%\curl.exe" goto failed
if not exist "%SYS%\tar.exe" goto failed
set "PART=ref\cuda.part"
if exist "%PART%\toolkit" rmdir /s /q "%PART%\toolkit"
set "ERR=couldn't create %PART%."
mkdir "%PART%\toolkit"
if errorlevel 1 goto failed
set "ERR=the CUDA download failed (see above). Run this again to continue it; if it keeps failing, delete %PART% first."
rem The parts of NVIDIA's toolkit that the build and the programs use, as its manifest (redistrib_13.5.1.json) lists them.
rem build.sh has the same version.
call :get_package e65a7099659847ab60ab585a476a9650de67b5a62db1c54a29e628f171073090 cuda_nvcc 13.5.79
if errorlevel 1 goto failed
call :get_package e4e5bd6e8cdacc935e85c82c26fca462cbfdd13eb73b6b4928e96c3f1cadcde9 cuda_crt 13.5.79
if errorlevel 1 goto failed
call :get_package 63e35198e7eb0a07d109dd57806eeadc35df4234b18a0005e95243268a6309fa cuda_cudart 13.5.76
if errorlevel 1 goto failed
call :get_package 33b31a28db58aff9bd0a60a53e8424086b65da0684dade8f3c81ff2ff6f6a563 cccl 13.3.5.0.6
if errorlevel 1 goto failed
call :get_package b2181535fdbcb91887c3aa12db7d4decbc851b0d0d400b83994dc5dc036fc74b libnvvm 13.5.79
if errorlevel 1 goto failed
call :get_package 4519f1f5e6db7659b2b586cdfbdffa27a1f67366b47f62adbf31a41b8c088ee8 libcublas 13.11.0.59
if errorlevel 1 goto failed
if exist "ref\cuda" rmdir /s /q "ref\cuda"
set "ERR=couldn't move the toolkit to ref\cuda."
move "%PART%\toolkit" "ref\cuda" >nul
if errorlevel 1 goto failed
rmdir /s /q "%PART%"
call :try_cuda "%CD%\ref\cuda"
set "ERR=the downloaded nvcc in ref\cuda doesn't run."
if not defined CUDA goto failed

:have_cuda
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
echo Building the programs and GPU kernels...
set "COMFY_RUST_BUILD_PROGRESS=1"
set "ERR=cargo reported an error (see above). If it couldn't replace an .exe file, stop SwarmUI and the server, then run this again."
cargo build --release -p diffusion -p comfy-server --features comfy-server/native --bin diffusion --bin comfy-server
if errorlevel 1 goto failed

set "OUT=%CD%\target"
if defined CARGO_TARGET_DIR set "OUT=%CARGO_TARGET_DIR%"
echo.
echo Done. The programs are in %OUT%\release:
echo   diffusion.exe      makes images from the command line
echo   comfy-server.exe   the SwarmUI backend
echo For SwarmUI run install-swarm.bat --skip-build or see README.md for command line generation.
if /i not "%CUDA_PATH%"=="%CD%\ref\cuda" goto finished
echo.
echo The start scripts find CUDA in ref\cuda. To run the programs yourself, put its libraries on PATH first:
echo   set "PATH=%CUDA_PATH%\bin\x64;%%PATH%%"
:finished
if not defined COMFY_RUST_INSTALLING pause
exit /b 0

:try_cuda
if defined CUDA exit /b
if not exist "%~1\bin\nvcc.exe" exit /b
"%~1\bin\nvcc.exe" --version | findstr /C:"release 13." >nul
if not errorlevel 1 set "CUDA=%~1"
exit /b

rem Downloads one package, checks it and unpacks it: checksum, name, version
:get_package
set "FILE=%~2-windows-x86_64-%~3-archive.zip"
call :check_package %~1
if not errorlevel 1 goto unpack
echo Downloading %FILE%...
"%SYS%\curl.exe" -fL --retry 3 -C - --progress-bar -o "%PART%\%FILE%" "https://developer.download.nvidia.com/compute/cuda/redist/%~2/windows-x86_64/%FILE%"
if errorlevel 1 exit /b 1
call :check_package %~1
if not errorlevel 1 goto unpack
del "%PART%\%FILE%"
echo %FILE% doesn't match NVIDIA's checksum, so it was deleted.
exit /b 1
:unpack
"%SYS%\tar.exe" -xf "%PART%\%FILE%" -C "%PART%\toolkit" --strip-components 1
if errorlevel 1 exit /b 1
exit /b 0

:check_package
if not exist "%PART%\%FILE%" exit /b 1
"%SYS%\certutil.exe" -hashfile "%PART%\%FILE%" SHA256 | "%SYS%\findstr.exe" /i /c:"%~1" >nul
exit /b

:failed
echo.
echo Build stopped: %ERR%
if not defined COMFY_RUST_INSTALLING pause
exit /b 1
