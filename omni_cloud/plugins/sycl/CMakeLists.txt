cmake_minimum_required(VERSION 3.20)
project(nexus_gpu_sycl_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NEXUS_SYCL_ENABLE_FSYCL "Compile with -fsycl (requires oneAPI icpx/dpcpp)" ON)

add_library(nexus_gpu_sycl SHARED
    nexus_gpu_sycl_plugin.cpp
)
target_include_directories(nexus_gpu_sycl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
if(NEXUS_SYCL_ENABLE_FSYCL AND NOT MSVC)
    target_compile_options(nexus_gpu_sycl PRIVATE -fsycl)
    target_link_options(nexus_gpu_sycl PRIVATE -fsycl)
endif()
if(WIN32)
    set_target_properties(nexus_gpu_sycl PROPERTIES PREFIX "")
endif()
