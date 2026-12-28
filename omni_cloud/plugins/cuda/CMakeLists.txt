cmake_minimum_required(VERSION 3.20)
project(nexus_gpu_cuda_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

set(NEXUS_CUDA_PLUGIN_SOURCES
    nexus_gpu_cuda_plugin.cpp
    ../../src/klt3/crc32_sha256.cpp
    ../../src/klt3/nexus_bf16_x12.cpp
)

set(NEXUS_CUDA_HAS_SM89 0)
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../src/kernels/nexus_bf16_x12_moe_sm89.cu")
        list(APPEND NEXUS_CUDA_PLUGIN_SOURCES ../../src/kernels/nexus_bf16_x12_moe_sm89.cu)
        set(NEXUS_CUDA_HAS_SM89 1)
    endif()
endif()

add_library(nexus_gpu_cuda SHARED ${NEXUS_CUDA_PLUGIN_SOURCES})
target_include_directories(nexus_gpu_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
target_compile_definitions(nexus_gpu_cuda PRIVATE NEXUS_CUDA_HAS_SM89_KERNELS=${NEXUS_CUDA_HAS_SM89})
target_link_libraries(nexus_gpu_cuda PRIVATE CUDA::cudart)
if(WIN32)
    set_target_properties(nexus_gpu_cuda PROPERTIES PREFIX "")
endif()
set(NEXUS_CUDA_ARCHS "80;86;89" CACHE STRING "CUDA architectures for nexus_gpu_cuda plugin")
if(NEXUS_CUDA_HAS_SM89)
    set_target_properties(nexus_gpu_cuda PROPERTIES CUDA_ARCHITECTURES "${NEXUS_CUDA_ARCHS}")
endif()
