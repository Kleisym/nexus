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

set "EXTRA_DEFS="
set "EXTRA_OBJS="

echo === Probing isolated AVX-VNNI kernel TU ===
cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /arch:AVX2 /DNEXUS_ENABLE_AVXVNNI_KERNELS=1 /c ^
   "%SCRIPT_DIR%nexus_quant_avxvnni.cpp" ^
   /Fo:"%BUILD_DIR%\nexus_quant_avxvnni.obj" >nul 2>&1
if not errorlevel 1 (
    set "EXTRA_DEFS=!EXTRA_DEFS! /DNEXUS_ENABLE_AVXVNNI_KERNELS=1"
    set "EXTRA_OBJS=!EXTRA_OBJS! "%BUILD_DIR%\nexus_quant_avxvnni.obj""
    echo   AVX-VNNI: enabled
) else (
    echo   AVX-VNNI: skipped ^(compiler unsupported^)
)

echo === Probing isolated AVX-512 VNNI kernel TU ===
cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /arch:AVX512 /DNEXUS_ENABLE_AVX512VNNI_KERNELS=1 /c ^
   "%SCRIPT_DIR%nexus_quant_avx512vnni.cpp" ^
   /Fo:"%BUILD_DIR%\nexus_quant_avx512vnni.obj" >nul 2>&1
if not errorlevel 1 (
    set "EXTRA_DEFS=!EXTRA_DEFS! /DNEXUS_ENABLE_AVX512VNNI_KERNELS=1"
    set "EXTRA_OBJS=!EXTRA_OBJS! "%BUILD_DIR%\nexus_quant_avx512vnni.obj""
    echo   AVX-512 VNNI: enabled
) else (
    echo   AVX-512 VNNI: skipped ^(compiler unsupported^)
)

echo === Building nexus_core.dll (MSVC C++20 AVX2+FMA+F16C) ===
cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /arch:AVX2 /DNEXUS_BUILD_DLL !EXTRA_DEFS! /LD ^
   "%SCRIPT_DIR%nexus_xplane.cpp" "%SCRIPT_DIR%nexus_quant_kernels.cpp" ^
   "%SCRIPT_DIR%nexus_kv_kernels.cpp" "%SCRIPT_DIR%nexus_nexter.cpp" ^
   "%SCRIPT_DIR%nexus_guard.cpp" "%SCRIPT_DIR%nexus_ggml_bridge.cpp" ^
   "%SCRIPT_DIR%nexus_sam.cpp" "%SCRIPT_DIR%nexus_vision.cpp" ^
   "%SCRIPT_DIR%nexus_moe_hypervisor.cpp" "%SCRIPT_DIR%nexus_ssm_spec.cpp" ^
   "%SCRIPT_DIR%nexus_layer_streamer.cpp" "%SCRIPT_DIR%nexus_hybrid_kernels.cpp" ^
   "%SCRIPT_DIR%nexus_nxq_kernels.cpp" "%SCRIPT_DIR%nexus_lattice_kernels.cpp" ^
   "%SCRIPT_DIR%nexus_fused_nxq.cpp" !EXTRA_OBJS! Synchronization.lib ^
   /Fo:"%BUILD_DIR%\\" ^
   /Fe:"%BUILD_DIR%\nexus_core.dll"
if errorlevel 1 exit /b %errorlevel%

echo === Building nexus_tests.exe ===
cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /arch:AVX2 /I"%SCRIPT_DIR%." ^
   "%SCRIPT_DIR%nexus_tests.cpp" "%BUILD_DIR%\nexus_core.lib" Synchronization.lib ^
   /Fo:"%BUILD_DIR%\\" ^
   /Fe:"%BUILD_DIR%\nexus_tests.exe"
if errorlevel 1 exit /b %errorlevel%

echo === WINDOWS BUILD SUCCESS ===
dir /b "%BUILD_DIR%\nexus_core.dll" "%BUILD_DIR%\nexus_tests.exe"
