cmake_minimum_required(VERSION 3.20)
project(nexus_gpu_cuda_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NEXUS_CUDA_USE_HIP "Build portable CUDA plugin against AMD HIP/ROCm instead of NVIDIA CUDA" OFF)

set(NEXUS_CUDA_PLUGIN_SOURCES
    nexus_gpu_cuda_plugin.cpp
    ../../src/klt3/crc32_sha256.cpp
    ../../src/klt3/nexus_bf16_x12.cpp
)

set(NEXUS_CUDA_HAS_SM89 0)
set(NEXUS_CUDA_HAS_KERNELS 0)

if(NEXUS_CUDA_USE_HIP)
    find_package(hip REQUIRED)
    list(APPEND NEXUS_CUDA_PLUGIN_SOURCES nexus_gpu_cuda_kernels.cu)
    set_source_files_properties(nexus_gpu_cuda_kernels.cu PROPERTIES LANGUAGE CXX)
    set(NEXUS_CUDA_HAS_KERNELS 1)
    add_library(nexus_gpu_hip SHARED ${NEXUS_CUDA_PLUGIN_SOURCES})
    target_include_directories(nexus_gpu_hip PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(nexus_gpu_hip PRIVATE
        NEXUS_USE_HIP=1
        NEXUS_CUDA_HAS_SM89_KERNELS=0
        NEXUS_CUDA_HAS_KERNELS=${NEXUS_CUDA_HAS_KERNELS}
    )
    target_link_libraries(nexus_gpu_hip PRIVATE hip::host)
    if(WIN32)
        set_target_properties(nexus_gpu_hip PROPERTIES PREFIX "")
    endif()
else()
    find_package(CUDAToolkit REQUIRED)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        list(APPEND NEXUS_CUDA_PLUGIN_SOURCES nexus_gpu_cuda_kernels.cu)
        set(NEXUS_CUDA_HAS_KERNELS 1)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../src/kernels/nexus_bf16_x12_moe_sm89.cu")
            list(APPEND NEXUS_CUDA_PLUGIN_SOURCES ../../src/kernels/nexus_bf16_x12_moe_sm89.cu)
            set(NEXUS_CUDA_HAS_SM89 1)
        endif()
    endif()
    add_library(nexus_gpu_cuda SHARED ${NEXUS_CUDA_PLUGIN_SOURCES})
    target_include_directories(nexus_gpu_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(nexus_gpu_cuda PRIVATE
        NEXUS_USE_HIP=0
        NEXUS_CUDA_HAS_SM89_KERNELS=${NEXUS_CUDA_HAS_SM89}
        NEXUS_CUDA_HAS_KERNELS=${NEXUS_CUDA_HAS_KERNELS}
    )
    target_link_libraries(nexus_gpu_cuda PRIVATE CUDA::cudart)
    if(WIN32)
        set_target_properties(nexus_gpu_cuda PROPERTIES PREFIX "")
    endif()
    # Default architectures target sm_80/86/89/90 (compatible with CUDA 11.8+/12.x toolkits).
    # For CUDA 12.8+ sm_120 targets, pass -DNEXUS_CUDA_ARCHS="80;86;89;90;120" or -DNEXUS_CUDA_ENABLE_SM120=ON.
    option(NEXUS_CUDA_ENABLE_SM120 "Append sm_120 CUDA architecture when compiler version >= 12.8" OFF)
    set(NEXUS_CUDA_ARCHS "80;86;89;90" CACHE STRING "CUDA architectures for nexus_gpu_cuda plugin (optional 120 on CUDA 12.8+)")
    if(NEXUS_CUDA_ENABLE_SM120)
        if(CMAKE_CUDA_COMPILER_VERSION AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
            if(NOT "120" IN_LIST NEXUS_CUDA_ARCHS)
                list(APPEND NEXUS_CUDA_ARCHS "120")
            endif()
        else()
            message(WARNING "NEXUS_CUDA_ENABLE_SM120=ON ignored: CUDA >= 12.8 required (found '${CMAKE_CUDA_COMPILER_VERSION}')")
        endif()
    endif()
    if(NEXUS_CUDA_HAS_KERNELS)
        set_target_properties(nexus_gpu_cuda PROPERTIES CUDA_ARCHITECTURES "${NEXUS_CUDA_ARCHS}")
    endif()
endif()
