@echo off
setlocal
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

echo === Building nexus_zexp10.dll (C++20 AVX2+FMA ZEXP10 Bit-Exact + 3-Tier Overlap) ===
cl /nologo /O2 /Oi /Ot /GL /arch:AVX2 /std:c++20 /EHsc /MT /LD ^
   "%SCRIPT_DIR%nexus_zexp10.cpp" ^
   /Fe:"%OUT_DIR%\nexus_zexp10.dll" ^
   /Fo:"%OUT_DIR%\nexus_zexp10.obj" ^
   /link /LTCG
if errorlevel 1 exit /b %errorlevel%
echo === ZEXP10 BUILD SUCCESS ===
dir /b "%OUT_DIR%\nexus_zexp10.dll"
