@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
set "BUILD_DIR=%SCRIPT_DIR%\build"
set "OBJ_DIR=%BUILD_DIR%\obj"

if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
if not exist "%OBJ_DIR%" mkdir "%OBJ_DIR%"

REM Auto-detect MSVC vcvars64.bat via vswhere.exe or standard Visual Studio 2022 locations
set "VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not defined VCVARS (
    for %%P in (
        "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
        "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    ) do (
        if not defined VCVARS if exist %%P set "VCVARS=%%~P"
    )
)

if not defined VCVARS (
    echo [ERROR] Could not locate MSVC vcvars64.bat. Install Visual Studio 2022 Build Tools with C++ x64.
    exit /b 1
)

echo [NEXUS] Using MSVC environment: %VCVARS%
call "%VCVARS%" >nul
if errorlevel 1 exit /b 1

set "COMMON_FLAGS=/nologo /std:c++20 /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /MD /W3 /D_CRT_SECURE_NO_WARNINGS /DWIN32_LEAN_AND_MEAN /DNOMINMAX /I"%SCRIPT_DIR%\src""
set "AVX512_DEF="
set "AVX512_OBJ="

echo [NEXUS] Compiling isolated AVX-512 kernel TU...
cl %COMMON_FLAGS% /arch:AVX512 /c "%SCRIPT_DIR%\src\kernels\nexus_bf16_x12_moe_avx512.cpp" /Fo"%OBJ_DIR%\nexus_bf16_x12_moe_avx512.obj"
if errorlevel 1 (
    echo [WARN] /arch:AVX512 TU failed to compile; building without AVX-512 TU.
) else (
    set "AVX512_DEF=/DNEXUS_ENABLE_AVX512_KERNELS=1"
    set "AVX512_OBJ="%OBJ_DIR%\nexus_bf16_x12_moe_avx512.obj""
)

echo [NEXUS] Compiling isolated AVX2 kernel TUs...
cl %COMMON_FLAGS% /arch:AVX2 /c "%SCRIPT_DIR%\src\kernels\nexus_bf16_x12_moe_avx2.cpp" /Fo"%OBJ_DIR%\nexus_bf16_x12_moe_avx2.obj"
if errorlevel 1 exit /b 1
cl %COMMON_FLAGS% /arch:AVX2 /c "%SCRIPT_DIR%\src\kernels\nexus_quant_avx2.cpp" /Fo"%OBJ_DIR%\nexus_quant_avx2.obj"
if errorlevel 1 exit /b 1

echo [NEXUS] Compiling baseline core TUs...
set "CORE_SRCS=src\klt3\crc32_sha256.cpp src\klt3\nexus_bf16_x12.cpp src\io\unbuffered_iocp.cpp src\klt3\klt3_reader.cpp src\cloud\nexus_opencl_gpu.cpp src\cloud\nexus_cloud_fabric.cpp src\cloud\nexus_worker_server.cpp"
set "CORE_OBJS="
for %%S in (%CORE_SRCS%) do (
    set "BASE=%%~nS"
    cl %COMMON_FLAGS% %AVX512_DEF% /c "%SCRIPT_DIR%\%%S" /Fo"%OBJ_DIR%\%%~nS.obj"
    if errorlevel 1 exit /b 1
    set "CORE_OBJS=!CORE_OBJS! "%OBJ_DIR%\%%~nS.obj""
)

echo [NEXUS] Linking build\nexus_cloud.dll...
cl %COMMON_FLAGS% %AVX512_DEF% /c "%SCRIPT_DIR%\src\tools\nexus_cloud_c_api.cpp" /Fo"%OBJ_DIR%\nexus_cloud_c_api.obj"
if errorlevel 1 exit /b 1
link /nologo /DLL /OUT:"%BUILD_DIR%\nexus_cloud.dll" /IMPLIB:"%BUILD_DIR%\nexus_cloud.lib" ^
    %CORE_OBJS% "%OBJ_DIR%\nexus_bf16_x12_moe_avx2.obj" "%OBJ_DIR%\nexus_quant_avx2.obj" %AVX512_OBJ% "%OBJ_DIR%\nexus_cloud_c_api.obj" ws2_32.lib
if errorlevel 1 exit /b 1

echo [NEXUS] Linking build\nexus-worker.exe...
cl %COMMON_FLAGS% %AVX512_DEF% /c "%SCRIPT_DIR%\src\tools\nexus_worker_main.cpp" /Fo"%OBJ_DIR%\nexus_worker_main.obj"
if errorlevel 1 exit /b 1
link /nologo /OUT:"%BUILD_DIR%\nexus-worker.exe" ^
    %CORE_OBJS% "%OBJ_DIR%\nexus_bf16_x12_moe_avx2.obj" "%OBJ_DIR%\nexus_quant_avx2.obj" %AVX512_OBJ% "%OBJ_DIR%\nexus_worker_main.obj" ws2_32.lib
if errorlevel 1 exit /b 1

echo [NEXUS] Build SUCCESS:
echo   %BUILD_DIR%\nexus_cloud.dll
echo   %BUILD_DIR%\nexus-worker.exe
endlocal
