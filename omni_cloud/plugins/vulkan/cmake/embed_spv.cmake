# Reads a compiled SPIR-V binary and emits a C++ header containing a uint32_t array.
if(NOT DEFINED SPV_INPUT OR NOT DEFINED HEADER_OUTPUT OR NOT DEFINED SYMBOL_NAME)
    message(FATAL_ERROR "embed_spv.cmake requires SPV_INPUT, HEADER_OUTPUT, and SYMBOL_NAME")
endif()

file(READ "${SPV_INPUT}" hex_data HEX)
string(LENGTH "${hex_data}" hex_len)
math(EXPR remainder "${hex_len} % 8")
if(NOT remainder EQUAL 0)
    message(FATAL_ERROR "SPIR-V binary ${SPV_INPUT} length is not a multiple of 4 bytes")
endif()
math(EXPR word_count "${hex_len} / 8")

set(words "")
math(EXPR last_idx "${word_count} - 1")
foreach(i RANGE 0 ${last_idx})
    math(EXPR off "${i} * 8")
    string(SUBSTRING "${hex_data}" ${off} 8 w_le)
    string(SUBSTRING "${w_le}" 0 2 b0)
    string(SUBSTRING "${w_le}" 2 2 b1)
    string(SUBSTRING "${w_le}" 4 2 b2)
    string(SUBSTRING "${w_le}" 6 2 b3)
    string(APPEND words "0x${b3}${b2}${b1}${b0}u,")
    math(EXPR nl "(${i} + 1) % 8")
    if(nl EQUAL 0)
        string(APPEND words "\n    ")
    else()
        string(APPEND words " ")
    endif()
endforeach()

file(WRITE "${HEADER_OUTPUT}"
"#pragma once\n"
"#include <cstdint>\n"
"namespace nexus::vk_spv {\n"
"inline constexpr uint32_t ${SYMBOL_NAME}[] = {\n"
"    ${words}\n"
"};\n"
"} // namespace nexus::vk_spv\n")
