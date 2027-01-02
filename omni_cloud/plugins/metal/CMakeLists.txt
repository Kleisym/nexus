cmake_minimum_required(VERSION 3.20)
project(nexus_gpu_metal_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(NEXUS_METAL_SHADERS
    bf16_gemv
    q4_k_gemv
    q6_k_gemv
    flash_mla_decode_fp4
    deltanet_chunk_wy
    mxfp4_gemv
    i2s_gemv_m1
    nvfp4_gemv_m1
    fp8_block_gemm
    quest_page_bounds
)

set(NEXUS_METAL_ENABLED 0)
set(NEXUS_METAL_HAS_METALLIB 0)
set(NEXUS_METAL_LIB_OUT "")

if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(NEXUS_METAL_ENABLED 1)

    find_program(NEXUS_XCRUN xcrun)
    if(NEXUS_XCRUN)
        set(NEXUS_METAL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_metal")
        file(MAKE_DIRECTORY "${NEXUS_METAL_GEN_DIR}")
        set(NEXUS_METAL_AIRS "")
        foreach(sh ${NEXUS_METAL_SHADERS})
            set(src_msl "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${sh}.metal")
            set(out_air "${NEXUS_METAL_GEN_DIR}/${sh}.air")
            add_custom_command(
                OUTPUT "${out_air}"
                COMMAND "${NEXUS_XCRUN}" -sdk macosx metal -O2 -c "${src_msl}" -o "${out_air}"
                DEPENDS "${src_msl}"
                COMMENT "Compiling Metal shader ${sh}.metal -> ${sh}.air"
            )
            list(APPEND NEXUS_METAL_AIRS "${out_air}")
        endforeach()
        set(NEXUS_METAL_LIB_OUT "${CMAKE_CURRENT_BINARY_DIR}/nexus_gpu_metal.metallib")
        add_custom_command(
            OUTPUT "${NEXUS_METAL_LIB_OUT}"
            COMMAND "${NEXUS_XCRUN}" -sdk macosx metallib ${NEXUS_METAL_AIRS} -o "${NEXUS_METAL_LIB_OUT}"
            DEPENDS ${NEXUS_METAL_AIRS}
            COMMENT "Linking Metal shader library nexus_gpu_metal.metallib"
        )
        add_custom_target(nexus_metal_shaders ALL DEPENDS "${NEXUS_METAL_LIB_OUT}")
        set(NEXUS_METAL_HAS_METALLIB 1)
    endif()

    add_library(nexus_gpu_metal SHARED nexus_gpu_metal_plugin.mm)
    set_source_files_properties(nexus_gpu_metal_plugin.mm PROPERTIES
        LANGUAGE OBJCXX
        COMPILE_OPTIONS "-fobjc-arc"
    )
    if(NEXUS_METAL_HAS_METALLIB)
        add_dependencies(nexus_gpu_metal nexus_metal_shaders)
    endif()
    target_include_directories(nexus_gpu_metal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
    target_compile_definitions(nexus_gpu_metal PRIVATE
        NEXUS_METAL_ENABLED=1
        NEXUS_METAL_HAS_METALLIB=${NEXUS_METAL_HAS_METALLIB}
    )
    target_link_libraries(nexus_gpu_metal PRIVATE "-framework Metal" "-framework Foundation")
else()
    # Non-Apple stub build keeps cross-platform CMake configure clean while reporting unavailable.
    add_library(nexus_gpu_metal SHARED nexus_gpu_metal_plugin.mm)
    set_source_files_properties(nexus_gpu_metal_plugin.mm PROPERTIES LANGUAGE CXX)
    target_include_directories(nexus_gpu_metal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
    target_compile_definitions(nexus_gpu_metal PRIVATE
        NEXUS_METAL_ENABLED=0
        NEXUS_METAL_HAS_METALLIB=0
    )
    if(WIN32)
        set_target_properties(nexus_gpu_metal PROPERTIES PREFIX "")
    endif()
endif()
