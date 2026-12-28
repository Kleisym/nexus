cmake_minimum_required(VERSION 3.20)
project(nexus_omni_cloud LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Portable core sources (zero CUDA/OpenCL SDK dependencies; OpenCL.dll loaded dynamically at runtime)
set(NEXUS_CORE_SOURCES
    src/klt3/crc32_sha256.cpp
    src/klt3/nexus_bf16_x12.cpp
    src/io/unbuffered_iocp.cpp
    src/klt3/klt3_reader.cpp
    src/cloud/nexus_opencl_gpu.cpp
    src/cloud/nexus_cloud_fabric.cpp
    src/cloud/nexus_worker_server.cpp
)

# Isolated SIMD translation units (CPUID checks live in baseline nexus_bf16_x12.cpp)
set(NEXUS_AVX2_SOURCES
    src/kernels/nexus_bf16_x12_moe_avx2.cpp
    src/kernels/nexus_quant_avx2.cpp
)

option(NEXUS_ENABLE_AVX512 "Build isolated /arch:AVX512 BF16-X12 kernel TU" ON)
set(NEXUS_AVX512_SOURCES "")
if(NEXUS_ENABLE_AVX512 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    list(APPEND NEXUS_AVX512_SOURCES src/kernels/nexus_bf16_x12_moe_avx512.cpp)
endif()

if(MSVC)
    set_source_files_properties(${NEXUS_AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    if(NEXUS_AVX512_SOURCES)
        set_source_files_properties(${NEXUS_AVX512_SOURCES} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
    add_compile_options(/O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /D_CRT_SECURE_NO_WARNINGS /DWIN32_LEAN_AND_MEAN /DNOMINMAX)
else()
    set_source_files_properties(${NEXUS_AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    if(NEXUS_AVX512_SOURCES)
        set_source_files_properties(${NEXUS_AVX512_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mavx512bf16")
    endif()
    add_compile_options(-O3 -DWIN32_LEAN_AND_MEAN -DNOMINMAX)
endif()

set(NEXUS_COMMON_DEFS "")
if(NEXUS_AVX512_SOURCES)
    list(APPEND NEXUS_COMMON_DEFS NEXUS_ENABLE_AVX512_KERNELS=1)
endif()

# Shared library: nexus_cloud.dll
add_library(nexus_cloud SHARED
    ${NEXUS_CORE_SOURCES}
    ${NEXUS_AVX2_SOURCES}
    ${NEXUS_AVX512_SOURCES}
    src/tools/nexus_cloud_c_api.cpp
)
target_include_directories(nexus_cloud PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(nexus_cloud PRIVATE ${NEXUS_COMMON_DEFS})
if(WIN32)
    set_target_properties(nexus_cloud PROPERTIES PREFIX "")
    target_link_libraries(nexus_cloud PRIVATE ws2_32)
endif()

# Worker daemon & self-test executable: nexus-worker.exe
add_executable(nexus-worker
    ${NEXUS_CORE_SOURCES}
    ${NEXUS_AVX2_SOURCES}
    ${NEXUS_AVX512_SOURCES}
    src/tools/nexus_worker_main.cpp
)
target_include_directories(nexus-worker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(nexus-worker PRIVATE ${NEXUS_COMMON_DEFS})
if(WIN32)
    target_link_libraries(nexus-worker PRIVATE ws2_32)
endif()
