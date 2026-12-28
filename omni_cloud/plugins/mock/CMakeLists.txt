cmake_minimum_required(VERSION 3.20)
project(nexus_gpu_mock_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(nexus_gpu_mock SHARED
    nexus_gpu_mock_plugin.cpp
)
target_include_directories(nexus_gpu_mock PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
if(WIN32)
    set_target_properties(nexus_gpu_mock PROPERTIES PREFIX "")
endif()
