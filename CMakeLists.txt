cmake_minimum_required(VERSION 3.18)
project(nexus_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Portable Multi-ISA Build:
#   - Windows MSVC x64 (AVX2+FMA)
#   - Linux/macOS GCC/Clang x86_64 (AVX2+FMA)
#   - Android/Linux/macOS ARM64 (NEON + DotProd + FP16)
#   - Portable C++20 scalar fallback
option(NEXUS_BUILD_STATIC "Build nexus_core as a static library" OFF)

set(NEXUS_CORE_SOURCES
    native/nexus_xplane.cpp
    native/nexus_quant_kernels.cpp
    native/nexus_kv_kernels.cpp
    native/nexus_nexter.cpp
    native/nexus_guard.cpp
    native/nexus_ggml_bridge.cpp
)

if(NEXUS_BUILD_STATIC)
    add_library(nexus_core STATIC ${NEXUS_CORE_SOURCES})
    target_compile_definitions(nexus_core PUBLIC NEXUS_STATIC)
else()
    add_library(nexus_core SHARED ${NEXUS_CORE_SOURCES})
    target_compile_definitions(nexus_core PRIVATE NEXUS_BUILD_DLL)
endif()
target_include_directories(nexus_core PUBLIC native)

add_executable(nexus_tests
    native/nexus_tests.cpp
)
target_link_libraries(nexus_tests PRIVATE nexus_core)

if(MSVC)
    target_compile_options(nexus_core PRIVATE /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /arch:AVX2)
    target_compile_options(nexus_tests PRIVATE /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /arch:AVX2)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(nexus_core PRIVATE Threads::Threads)
    target_link_libraries(nexus_tests PRIVATE Threads::Threads)
    if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        set_target_properties(nexus_core PROPERTIES MACOSX_RPATH ON)
        set_target_properties(nexus_tests PROPERTIES MACOSX_RPATH ON)
    endif()
    target_compile_definitions(nexus_core PRIVATE _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
    target_compile_definitions(nexus_tests PRIVATE _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_options(nexus_core PRIVATE -O3 -mavx2 -mfma -mf16c -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3 -mavx2 -mfma -mf16c)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        target_compile_options(nexus_core PRIVATE -O3 -march=armv8.2-a+dotprod+fp16 -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)
    else()
        target_compile_options(nexus_core PRIVATE -O3 -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3)
    endif()
endif()
