@echo off
setlocal
set "VSLANG=1033"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%

if not exist .\native\bin\obj mkdir .\native\bin\obj

echo === Building koliti_nexus_opencl.dll (C++20 Zero-Dependency OpenCL 2.0 GPU Engine) ===
cl /nologo /O2 /MT /LD /std:c++20 /EHsc /arch:AVX2 /W3 ^
   .\native\nexus_opencl_engine.cpp ^
   /Fe:.\native\bin\koliti_nexus_opencl.dll ^
   /Fo:.\native\bin\obj\
if errorlevel 1 exit /b 1

echo === OPENCL BUILD SUCCESS ===
dir .\native\bin\koliti_nexus_opencl.dll
