@echo off
setlocal
set "VSLANG=1033"
set "SCRIPT_DIR=%~dp0"
set "OUT_DIR=%SCRIPT_DIR%bin"
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

set "VCVARS="
if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq tokens=*" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not defined VCVARS (
    for %%P in (
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    ) do (
        if not defined VCVARS if exist %%P set "VCVARS=%%~P"
    )
)
if not defined VCVARS (
    echo [ERROR] MSVC vcvars64.bat not found.
    exit /b 1
)
call "%VCVARS%" >nul
if errorlevel 1 exit /b %errorlevel%

if not defined CUDA_PATH (
    echo [ERROR] CUDA_PATH environment variable is not set.
    exit /b 1
)
set "PATH=%CUDA_PATH%\bin;%PATH%"

echo === Building nexus_cuda_sm89.dll (CUDA sm_89 BF16-X12 fused kernels) ===
nvcc -O3 -std=c++20 -arch=sm_89 --allow-unsupported-compiler -shared -cudart static ^
   -Xcompiler "/EHsc /O2 /MT /arch:AVX2" ^
   "%SCRIPT_DIR%nexus_xplane_cuda.cu" ^
   -o "%OUT_DIR%\nexus_cuda_sm89.dll"
if errorlevel 1 exit /b %errorlevel%

echo === CUDA sm_89 BUILD SUCCESS ===
dir /b "%OUT_DIR%\nexus_cuda_sm89.dll"
