cmake_minimum_required(VERSION 3.20)
project(nexus_omni_cloud LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

# Portable core sources (zero CUDA/OpenCL SDK dependencies; OpenCL loaded dynamically at runtime)
set(NEXUS_CORE_SOURCES
    src/klt3/crc32_sha256.cpp
    src/klt3/nexus_bf16_x12.cpp
    src/io/unbuffered_iocp.cpp
    src/klt3/klt3_reader.cpp
    src/cloud/nexus_opencl_gpu.cpp
    src/cloud/nexus_cloud_fabric.cpp
    src/cloud/nexus_worker_server.cpp
)

set(NEXUS_IS_X86_64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(NEXUS_IS_X86_64 TRUE)
endif()

# Isolated SIMD translation units (CPUID checks live in baseline nexus_bf16_x12.cpp)
set(NEXUS_AVX2_SOURCES "")
if(NEXUS_IS_X86_64)
    list(APPEND NEXUS_AVX2_SOURCES
        src/kernels/nexus_bf16_x12_moe_avx2.cpp
        src/kernels/nexus_quant_avx2.cpp
    )
endif()

option(NEXUS_ENABLE_AVX512 "Build isolated /arch:AVX512 BF16-X12 kernel TU" ON)
option(NEXUS_ENABLE_CUDA_PLUGIN "Build optional CUDA GPU backend plugin (nexus_gpu_cuda)" OFF)
option(NEXUS_ENABLE_VULKAN_PLUGIN "Build optional Vulkan GPU backend plugin (nexus_gpu_vulkan)" OFF)
option(NEXUS_ENABLE_MOCK_GPU_PLUGIN "Build optional mock GPU backend plugin for ABI v3 testing" OFF)
option(NEXUS_ENABLE_SYCL_PLUGIN "Build optional SYCL/oneAPI GPU backend plugin (nexus_gpu_sycl)" OFF)
option(NEXUS_ENABLE_METAL_PLUGIN "Enable Apple Silicon Metal GPU plugin" OFF)
set(NEXUS_AVX512_SOURCES "")
if(NEXUS_ENABLE_AVX512 AND NEXUS_IS_X86_64)
    list(APPEND NEXUS_AVX512_SOURCES src/kernels/nexus_bf16_x12_moe_avx512.cpp)
endif()

if(MSVC)
    if(NEXUS_AVX2_SOURCES)
        set_source_files_properties(${NEXUS_AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    if(NEXUS_AVX512_SOURCES)
        set_source_files_properties(${NEXUS_AVX512_SOURCES} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
    add_compile_options(/O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /D_CRT_SECURE_NO_WARNINGS /DWIN32_LEAN_AND_MEAN /DNOMINMAX)
else()
    if(NEXUS_AVX2_SOURCES)
        set_source_files_properties(${NEXUS_AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
    if(NEXUS_AVX512_SOURCES)
        set_source_files_properties(${NEXUS_AVX512_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mavx512bf16")
    endif()
    add_compile_options(-O3 -fPIC -D_FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:-DNDEBUG>)
endif()

set(NEXUS_COMMON_DEFS "")
if(NEXUS_AVX2_SOURCES)
    list(APPEND NEXUS_COMMON_DEFS NEXUS_ENABLE_AVX2_KERNELS=1)
endif()
if(NEXUS_AVX512_SOURCES)
    list(APPEND NEXUS_COMMON_DEFS NEXUS_ENABLE_AVX512_KERNELS=1)
endif()

# Shared library: nexus_cloud.dll / libnexus_cloud.so / libnexus_cloud.dylib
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
else()
    target_link_libraries(nexus_cloud PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
endif()

# Worker daemon & self-test executable: nexus-worker.exe / nexus-worker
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
else()
    target_link_libraries(nexus-worker PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
endif()

# Optional external GPU backend plugins (zero-SDK default build keeps both OFF)
if(NEXUS_ENABLE_CUDA_PLUGIN)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/plugins/cuda/CMakeLists.txt")
        add_subdirectory(plugins/cuda)
    else()
        message(FATAL_ERROR "NEXUS_ENABLE_CUDA_PLUGIN=ON, but plugins/cuda/CMakeLists.txt is not present.")
    endif()
endif()
if(NEXUS_ENABLE_VULKAN_PLUGIN)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/plugins/vulkan/CMakeLists.txt")
        add_subdirectory(plugins/vulkan)
    else()
        message(FATAL_ERROR "NEXUS_ENABLE_VULKAN_PLUGIN=ON, but plugins/vulkan/CMakeLists.txt is not present.")
    endif()
endif()
if(NEXUS_ENABLE_MOCK_GPU_PLUGIN)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/plugins/mock/CMakeLists.txt")
        add_subdirectory(plugins/mock)
    else()
        message(STATUS "NEXUS_ENABLE_MOCK_GPU_PLUGIN=ON, but plugins/mock/CMakeLists.txt is not present; skipping.")
    endif()
endif()
if(NEXUS_ENABLE_SYCL_PLUGIN)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/plugins/sycl/CMakeLists.txt")
        add_subdirectory(plugins/sycl)
    else()
        message(FATAL_ERROR "NEXUS_ENABLE_SYCL_PLUGIN=ON, but plugins/sycl/CMakeLists.txt is not present.")
    endif()
endif()
if(NEXUS_ENABLE_METAL_PLUGIN)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/plugins/metal/CMakeLists.txt")
        add_subdirectory(plugins/metal)
    else()
        message(FATAL_ERROR "NEXUS_ENABLE_METAL_PLUGIN=ON, but plugins/metal/CMakeLists.txt is not present.")
    endif()
endif()
