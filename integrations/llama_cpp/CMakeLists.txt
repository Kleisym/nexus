cmake_minimum_required(VERSION 3.18)
project(ggml_nexus_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEXUS_WITH_GGML_HEADERS "Enable optional ggml_backend_nexus_reg() backend skeleton" OFF)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to a llama.cpp checkout containing ggml/include and ggml/src")

if(NOT TARGET nexus_core)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." "${CMAKE_CURRENT_BINARY_DIR}/nexus_core_build")
endif()

add_library(ggml_nexus_bridge STATIC
    ggml_nexus_backend.cpp
)
target_include_directories(ggml_nexus_bridge PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(ggml_nexus_bridge PUBLIC
    nexus_core
)

if(NOT MSVC)
    target_compile_options(ggml_nexus_bridge PRIVATE -fPIC)
endif()

if(NEXUS_WITH_GGML_HEADERS)
    if(NOT LLAMA_CPP_DIR)
        message(FATAL_ERROR "NEXUS_WITH_GGML_HEADERS=ON requires -DLLAMA_CPP_DIR=/path/to/llama.cpp")
    endif()
    target_compile_definitions(ggml_nexus_bridge PUBLIC NEXUS_WITH_GGML_HEADERS=1)
    target_include_directories(ggml_nexus_bridge PUBLIC
        "${LLAMA_CPP_DIR}/ggml/include"
        "${LLAMA_CPP_DIR}/ggml/src"
    )
endif()
