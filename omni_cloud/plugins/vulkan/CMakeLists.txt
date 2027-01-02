cmake_minimum_required(VERSION 3.20)
project(nexus_gpu_vulkan_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Vulkan REQUIRED)
find_program(NEXUS_GLSLC glslc)
find_program(NEXUS_GLSLANG glslangValidator)

set(NEXUS_VK_HAS_SPV 0)
set(NEXUS_VK_GEN_HEADERS "")
set(NEXUS_VK_SHADERS
    q4_0_gemv q8_0_gemv bf16_gemv f16_gemv
    q4_k_gemv q6_k_gemv iq4_xs_gemv q3_k_gemv
    rmsnorm silu_mul add_inplace fwht32
    nxq4_h_gemv nxq2_h_gemv nxq2_e8_gemv
    rope_kv qkv_norm_rope_kv gqa_attn deltanet_recur
    argmax batch_argmax
    ple_combine_norm res_norm_chain_scaled
    ple_tail_chain row_argmax_prob
    kv_write_k8v4_rot gqa_swa_attend_k8v4_rot
    mla_kv_pack_q4 mla_attend_paged_q4
    sparse_indexer_scores iq1_m_gemv_w64
    deltanet_chunk_wy tree_spec_attend
    flash_mla_decode_fp4 lora_delta_add
    mxfp4_gemv_w64
    i2s_gemv_m1 nvfp4_gemv_m1
    fp8_block_gemm quest_page_bounds)

if(NEXUS_GLSLC OR NEXUS_GLSLANG)
    set(NEXUS_VK_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_spv")
    file(MAKE_DIRECTORY "${NEXUS_VK_GEN_DIR}")
    foreach(sh ${NEXUS_VK_SHADERS})
        set(src_comp "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${sh}.comp")
        set(out_spv "${NEXUS_VK_GEN_DIR}/${sh}.spv")
        set(out_hdr "${NEXUS_VK_GEN_DIR}/${sh}_spv.hpp")
        if(NEXUS_GLSLC)
            add_custom_command(
                OUTPUT "${out_spv}"
                COMMAND "${NEXUS_GLSLC}" --target-env=vulkan1.2 -O "${src_comp}" -o "${out_spv}"
                DEPENDS "${src_comp}"
                COMMENT "Compiling Vulkan GLSL shader ${sh}.comp -> ${sh}.spv"
            )
        else()
            add_custom_command(
                OUTPUT "${out_spv}"
                COMMAND "${NEXUS_GLSLANG}" -V --target-env vulkan1.2 -o "${out_spv}" "${src_comp}"
                DEPENDS "${src_comp}"
                COMMENT "Compiling Vulkan GLSL shader ${sh}.comp -> ${sh}.spv"
            )
        endif()
        add_custom_command(
            OUTPUT "${out_hdr}"
            COMMAND "${CMAKE_COMMAND}"
                -DSPV_INPUT="${out_spv}"
                -DHEADER_OUTPUT="${out_hdr}"
                -DSYMBOL_NAME="k_${sh}_spv"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake"
            DEPENDS "${out_spv}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake"
            COMMENT "Embedding SPIR-V ${sh}.spv -> ${sh}_spv.hpp"
        )
        list(APPEND NEXUS_VK_GEN_HEADERS "${out_hdr}")
    endforeach()
    set(NEXUS_VK_HAS_SPV 1)
endif()

add_library(nexus_gpu_vulkan SHARED
    nexus_gpu_vulkan_plugin.cpp
    ${NEXUS_VK_GEN_HEADERS}
)
target_include_directories(nexus_gpu_vulkan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src
    ${CMAKE_CURRENT_BINARY_DIR}/generated_spv
)
target_compile_definitions(nexus_gpu_vulkan PRIVATE NEXUS_VK_HAS_SPV=${NEXUS_VK_HAS_SPV})
target_link_libraries(nexus_gpu_vulkan PRIVATE Vulkan::Vulkan)
if(WIN32)
    set_target_properties(nexus_gpu_vulkan PROPERTIES PREFIX "")
endif()
