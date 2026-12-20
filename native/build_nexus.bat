@echo off
setlocal
set "VSLANG=1033"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%

if not exist .\native\bin\obj mkdir .\native\bin\obj

echo === Building koliti_nexus.dll (C++20 AVX2+FMA + NEXUS-HYPERION CPU, static CRT) ===
cl /nologo /O2 /MT /LD /std:c++20 /EHsc /arch:AVX2 /W3 ^
   .\native\nexus_xplane.cpp ^
   .\native\nexus_hyperion_cpu.cpp ^
   /Fe:.\native\bin\koliti_nexus.dll ^
   /Fo:.\native\bin\obj\
if errorlevel 1 exit /b 1

echo === Building nexus_tests.exe (C++20 AVX2+FMA unit tests + bench) ===
cl /nologo /O2 /MT /std:c++20 /EHsc /arch:AVX2 /W3 ^
   .\native\nexus_tests.cpp ^
   .\native\bin\koliti_nexus.lib ^
   /Fe:.\native\bin\nexus_tests.exe ^
   /Fo:.\native\bin\obj\
if errorlevel 1 exit /b 1

echo === BUILD SUCCESS ===
dir .\native\bin\*.dll .\native\bin\*.exe
