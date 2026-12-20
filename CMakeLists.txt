cmake_minimum_required(VERSION 3.18)
project(koliti_nexus LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Portable Multi-ISA Build (Windows MSVC, Linux GCC/Clang x86-64 AVX2/AVX-512, macOS/Android ARM64 NEON, RISC-V/Scalar)
add_library(koliti_nexus SHARED
    native/nexus_xplane.cpp
)
target_include_directories(koliti_nexus PUBLIC native)
target_compile_definitions(koliti_nexus PRIVATE NEXUS_BUILD_DLL)

add_executable(nexus_tests
    native/nexus_tests.cpp
)
target_link_libraries(nexus_tests PRIVATE koliti_nexus)

if(MSVC)
    target_compile_options(koliti_nexus PRIVATE /O2 /EHsc /W3 /arch:AVX2)
    target_compile_options(nexus_tests PRIVATE /O2 /EHsc /W3 /arch:AVX2)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(koliti_nexus PRIVATE Threads::Threads)
    target_link_libraries(nexus_tests PRIVATE Threads::Threads)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_options(koliti_nexus PRIVATE -O3 -mavx2 -mfma -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3 -mavx2 -mfma)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        target_compile_options(koliti_nexus PRIVATE -O3 -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3)
    else()
        target_compile_options(koliti_nexus PRIVATE -O3 -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3)
    endif()
endif()
