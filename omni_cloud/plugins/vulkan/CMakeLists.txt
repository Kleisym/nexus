cmake_minimum_required(VERSION 3.20)
project(nexus_gpu_vulkan_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Vulkan REQUIRED)

add_library(nexus_gpu_vulkan SHARED
    nexus_gpu_vulkan_plugin.cpp
)
target_include_directories(nexus_gpu_vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
target_link_libraries(nexus_gpu_vulkan PRIVATE Vulkan::Vulkan)
if(WIN32)
    set_target_properties(nexus_gpu_vulkan PROPERTIES PREFIX "")
endif()
