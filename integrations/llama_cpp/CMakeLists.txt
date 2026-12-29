cmake_minimum_required(VERSION 3.18)
project(ggml_nexus_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Three build modes:
#   1. Default (NEXUS_WITH_GGML_HEADERS=OFF):
#        Standalone static library `ggml_nexus_bridge` + `ggml_nexus_integration_test`
#   2. Static ggml backend (NEXUS_WITH_GGML_HEADERS=ON, GGML_BACKEND_DL=OFF):
#        Static library `ggml-nexus` exposing ggml_backend_nexus_reg()
#   3. Dynamic ggml plugin (NEXUS_WITH_GGML_HEADERS=ON, GGML_BACKEND_DL=ON):
#        Shared plugin `ggml-nexus` exporting GGML_BACKEND_DL_IMPL(ggml_backend_nexus_reg)

option(NEXUS_WITH_GGML_HEADERS "Build ggml-nexus backend against llama.cpp ggml headers" OFF)
option(GGML_BACKEND_DL "Build ggml-nexus as a dynamically loadable GGML_BACKEND_DL plugin" OFF)
option(NEXUS_BUILD_INTEGRATION_TEST "Build standalone ggml_nexus_integration_test" ON)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to a llama.cpp checkout containing ggml/include and ggml/src")

if(NOT TARGET nexus_core)
    if(GGML_BACKEND_DL AND NOT DEFINED NEXUS_BUILD_STATIC)
        set(NEXUS_BUILD_STATIC ON CACHE BOOL "Build nexus_core as a static library" FORCE)
    endif()
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." "${CMAKE_CURRENT_BINARY_DIR}/nexus_core_build")
endif()

if(NEXUS_WITH_GGML_HEADERS)
    if(NOT LLAMA_CPP_DIR)
        message(FATAL_ERROR "NEXUS_WITH_GGML_HEADERS=ON requires -DLLAMA_CPP_DIR=/path/to/llama.cpp")
    endif()

    if(GGML_BACKEND_DL)
        add_library(ggml-nexus SHARED ggml_nexus_backend.cpp)
        target_compile_definitions(ggml-nexus PRIVATE
            NEXUS_WITH_GGML_HEADERS=1
            GGML_BACKEND_DL=1
            GGML_BACKEND_BUILD=1
            GGML_BACKEND_SHARED=1
        )
        if(TARGET ggml-base)
            target_link_libraries(ggml-nexus PRIVATE ggml-base)
        endif()
    else()
        add_library(ggml-nexus STATIC ggml_nexus_backend.cpp)
        target_compile_definitions(ggml-nexus PUBLIC NEXUS_WITH_GGML_HEADERS=1)
        if(TARGET ggml-base)
            target_link_libraries(ggml-nexus PUBLIC ggml-base)
        endif()
    endif()

    target_include_directories(ggml-nexus PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LLAMA_CPP_DIR}/ggml/include"
        "${LLAMA_CPP_DIR}/ggml/src"
    )
    target_link_libraries(ggml-nexus PUBLIC nexus_core)
    if(NOT MSVC)
        target_compile_options(ggml-nexus PRIVATE -fPIC)
    endif()
    if(WIN32)
        target_link_libraries(ggml-nexus PRIVATE Synchronization)
    endif()

    # Keep alias for callers expecting ggml_nexus_bridge target name.
    if(NOT TARGET ggml_nexus_bridge)
        add_library(ggml_nexus_bridge ALIAS ggml-nexus)
    endif()
else()
    add_library(ggml_nexus_bridge STATIC ggml_nexus_backend.cpp)
    target_include_directories(ggml_nexus_bridge PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(ggml_nexus_bridge PUBLIC nexus_core)
    if(NOT MSVC)
        target_compile_options(ggml_nexus_bridge PRIVATE -fPIC)
    endif()
    if(WIN32)
        target_link_libraries(ggml_nexus_bridge PRIVATE Synchronization)
    endif()
endif()

if(NEXUS_BUILD_INTEGRATION_TEST AND NOT GGML_BACKEND_DL)
    add_executable(ggml_nexus_integration_test ggml_nexus_integration_test.cpp)
    target_link_libraries(ggml_nexus_integration_test PRIVATE ggml_nexus_bridge)
    if(MSVC)
        target_compile_options(ggml_nexus_integration_test PRIVATE /O2 /EHsc /W3 /arch:AVX2)
    else()
        target_compile_options(ggml_nexus_integration_test PRIVATE -O3)
    endif()
    if(WIN32)
        target_link_libraries(ggml_nexus_integration_test PRIVATE Synchronization)
        get_target_property(_nexus_core_type nexus_core TYPE)
        if(_nexus_core_type STREQUAL "SHARED_LIBRARY")
            add_custom_command(TARGET ggml_nexus_integration_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:nexus_core>"
                    "$<TARGET_FILE_DIR:ggml_nexus_integration_test>"
                COMMENT "Copying nexus_core.dll next to ggml_nexus_integration_test"
            )
        endif()
    endif()
    enable_testing()
    add_test(NAME ggml_nexus_integration_test COMMAND ggml_nexus_integration_test)
endif()
