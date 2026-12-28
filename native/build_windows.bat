@echo off
setlocal EnableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
set "BUILD_DIR=%SCRIPT_DIR%build"
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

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
        "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    ) do (
        if not defined VCVARS if exist %%P set "VCVARS=%%~P"
    )
)

if not defined VCVARS (
    echo [ERROR] Could not locate MSVC vcvars64.bat. Install Visual Studio Build Tools or use CMake with Clang/GCC.
    exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 exit /b %errorlevel%

echo === Building nexus_core.dll (MSVC C++20 AVX2+FMA+F16C) ===
cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /arch:AVX2 /DNEXUS_BUILD_DLL /LD ^
   "%SCRIPT_DIR%nexus_xplane.cpp" "%SCRIPT_DIR%nexus_quant_kernels.cpp" ^
   "%SCRIPT_DIR%nexus_kv_kernels.cpp" "%SCRIPT_DIR%nexus_nexter.cpp" ^
   "%SCRIPT_DIR%nexus_guard.cpp" "%SCRIPT_DIR%nexus_ggml_bridge.cpp" ^
   /Fo:"%BUILD_DIR%\\" ^
   /Fe:"%BUILD_DIR%\nexus_core.dll"
if errorlevel 1 exit /b %errorlevel%

echo === Building nexus_tests.exe ===
cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /arch:AVX2 /I"%SCRIPT_DIR%." ^
   "%SCRIPT_DIR%nexus_tests.cpp" "%BUILD_DIR%\nexus_core.lib" ^
   /Fo:"%BUILD_DIR%\\" ^
   /Fe:"%BUILD_DIR%\nexus_tests.exe"
if errorlevel 1 exit /b %errorlevel%

echo === WINDOWS BUILD SUCCESS ===
dir /b "%BUILD_DIR%\nexus_core.dll" "%BUILD_DIR%\nexus_tests.exe"
