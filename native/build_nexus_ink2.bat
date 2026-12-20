@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist .\native\bin mkdir .\native\bin
echo === Building koliti_nexus_ink2.dll v14 HYPERION (Zero-Draft-Model C++20 AVX2 + 170 GB/s OpenCL 2.0) ===
cl /nologo /LD /O2 /Oi /Ot /arch:AVX2 /fp:fast /GL /std:c++20 /EHsc ^
  .\native\nexus_ink2_engine.cpp ^
  .\native\nexus_ink2_forward.cpp ^
  /Fe:.\native\bin\koliti_nexus_ink2.dll ^
  /Fo:.\native\bin\ ^
  /link /LTCG kernel32.lib
if %ERRORLEVEL% NEQ 0 (
    echo === NEXUS-INK2 v14 BUILD FAILED ===
    exit /b %ERRORLEVEL%
)
echo === NEXUS-INK2 v14 BUILD SUCCESS ===
dir .\native\bin\koliti_nexus_ink2.dll
