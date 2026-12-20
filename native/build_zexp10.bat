@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist .\native\bin mkdir .\native\bin
echo === Building koliti_nexus_zexp10.dll (C++20 AVX2+FMA ZEXP10 Bit-Exact + 3-Tier Oracle-Prefetch) ===
cl /nologo /O2 /Oi /Ot /GL /arch:AVX2 /std:c++20 /EHsc /MT /LD ^
   .\native\nexus_zexp10.cpp ^
   /Fe:.\native\bin\koliti_nexus_zexp10.dll ^
   /Fo:.\native\bin\nexus_zexp10.obj ^
   /link /LTCG
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%
echo === ZEXP10 BUILD SUCCESS ===
dir .\native\bin\koliti_nexus_zexp10.dll
