@echo off
setlocal
set "VSLANG=1033"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%

set "CUDA_PATH=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
if not exist .\native\bin mkdir .\native\bin

echo === Cross-compiling koliti_nexus_cuda_sm89.dll (CUDA 12.5 sm_89 for RTX 4060/4090) ===
nvcc -O3 -std=c++20 -arch=sm_89 --allow-unsupported-compiler -shared -cudart static ^
   -Xcompiler "/EHsc /O2 /MT /arch:AVX2" ^
   .\native\nexus_xplane_cuda.cu ^
   -o .\native\bin\koliti_nexus_cuda_sm89.dll
if errorlevel 1 exit /b 1

echo === CUDA sm_89 BUILD SUCCESS ===
dir .\native\bin\koliti_nexus_cuda_sm89.dll
