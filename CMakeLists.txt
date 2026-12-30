cmake_minimum_required(VERSION 3.18)
project(nexus_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckCXXSourceCompiles)

# Portable Multi-ISA Build:
#   - Windows MSVC x64 (AVX2+FMA, optional isolated AVX-VNNI / AVX-512 VNNI TUs)
#   - Linux/macOS GCC/Clang x86_64 (AVX2+FMA, optional isolated AVX-VNNI / AVX-512 VNNI TUs)
#   - Android/Linux/macOS ARM64 (NEON + DotProd + FP16, optional isolated I8MM TU)
#   - Portable C++20 scalar fallback
option(NEXUS_BUILD_STATIC "Build nexus_core as a static library" OFF)

set(NEXUS_CORE_SOURCES
    native/nexus_xplane.cpp
    native/nexus_quant_kernels.cpp
    native/nexus_kv_kernels.cpp
    native/nexus_nexter.cpp
    native/nexus_guard.cpp
    native/nexus_ggml_bridge.cpp
    native/nexus_sam.cpp
    native/nexus_vision.cpp
    native/nexus_moe_hypervisor.cpp
    native/nexus_ssm_spec.cpp
    native/nexus_layer_streamer.cpp
    native/nexus_hybrid_kernels.cpp
    native/nexus_nxq_kernels.cpp
    native/nexus_lattice_kernels.cpp
    native/nexus_fused_nxq.cpp
    native/nexus_tokenizer.cpp
    native/nexus_runtime.cpp
)

if(NEXUS_BUILD_STATIC)
    add_library(nexus_core STATIC ${NEXUS_CORE_SOURCES})
    target_compile_definitions(nexus_core PUBLIC NEXUS_STATIC)
else()
    add_library(nexus_core SHARED ${NEXUS_CORE_SOURCES})
    target_compile_definitions(nexus_core PRIVATE NEXUS_BUILD_DLL)
endif()
target_include_directories(nexus_core PUBLIC native)

add_executable(nexus_tests
    native/nexus_tests.cpp
)
target_link_libraries(nexus_tests PRIVATE nexus_core)

add_executable(nexus_runtime_test
    native/nexus_runtime_test.cpp
)
target_link_libraries(nexus_runtime_test PRIVATE nexus_core)

if(WIN32)
    target_link_libraries(nexus_core PRIVATE Synchronization)
    target_link_libraries(nexus_tests PRIVATE Synchronization)
    target_link_libraries(nexus_runtime_test PRIVATE Synchronization)
endif()

if(MSVC)
    target_compile_options(nexus_core PRIVATE /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /arch:AVX2)
    target_compile_options(nexus_tests PRIVATE /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /arch:AVX2)
    target_compile_options(nexus_runtime_test PRIVATE /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /arch:AVX2)

    set(_nexus_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m256i z = _mm256_setzero_si256();
            __m256i r = _mm256_dpbusd_avx_epi32(z, z, z);
            return _mm256_cvtsi256_si32(r);
        }
    " NEXUS_HAVE_AVXVNNI)
    if(NEXUS_HAVE_AVXVNNI)
        add_library(nexus_quant_avxvnni OBJECT native/nexus_quant_avxvnni.cpp)
        target_compile_definitions(nexus_quant_avxvnni PRIVATE NEXUS_ENABLE_AVXVNNI_KERNELS=1)
        target_compile_options(nexus_quant_avxvnni PRIVATE /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /arch:AVX2)
        target_sources(nexus_core PRIVATE $<TARGET_OBJECTS:nexus_quant_avxvnni>)
        target_compile_definitions(nexus_core PRIVATE NEXUS_ENABLE_AVXVNNI_KERNELS=1)
    endif()

    set(CMAKE_REQUIRED_FLAGS "/arch:AVX512")
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m512i z = _mm512_setzero_si512();
            __mmask64 m = _mm512_movepi8_mask(z);
            __m512i a = _mm512_abs_epi8(z);
            __m512i s = _mm512_mask_sub_epi8(z, m, z, z);
            __m512i r = _mm512_dpbusd_epi32(z, a, s);
            return _mm_cvtsi128_si32(_mm512_castsi512_si128(r));
        }
    " NEXUS_HAVE_AVX512VNNI)
    set(CMAKE_REQUIRED_FLAGS "${_nexus_saved_req_flags}")
    if(NEXUS_HAVE_AVX512VNNI)
        add_library(nexus_quant_avx512vnni OBJECT native/nexus_quant_avx512vnni.cpp)
        target_compile_definitions(nexus_quant_avx512vnni PRIVATE NEXUS_ENABLE_AVX512VNNI_KERNELS=1)
        target_compile_options(nexus_quant_avx512vnni PRIVATE /O2 /Ob3 /Oi /Ot /fp:precise /EHsc /W3 /arch:AVX512)
        target_sources(nexus_core PRIVATE $<TARGET_OBJECTS:nexus_quant_avx512vnni>)
        target_compile_definitions(nexus_core PRIVATE NEXUS_ENABLE_AVX512VNNI_KERNELS=1)
    endif()
else()
    find_package(Threads REQUIRED)
    target_link_libraries(nexus_core PRIVATE Threads::Threads)
    target_link_libraries(nexus_tests PRIVATE Threads::Threads)
    target_link_libraries(nexus_runtime_test PRIVATE Threads::Threads)
    if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        set_target_properties(nexus_core PROPERTIES MACOSX_RPATH ON)
        set_target_properties(nexus_tests PROPERTIES MACOSX_RPATH ON)
        set_target_properties(nexus_runtime_test PROPERTIES MACOSX_RPATH ON)
    endif()
    target_compile_definitions(nexus_core PRIVATE _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
    target_compile_definitions(nexus_tests PRIVATE _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
    target_compile_definitions(nexus_runtime_test PRIVATE _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_options(nexus_core PRIVATE -O3 -mavx2 -mfma -mf16c -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3 -mavx2 -mfma -mf16c)
        target_compile_options(nexus_runtime_test PRIVATE -O3 -mavx2 -mfma -mf16c)

        set(_nexus_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
        set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c -mavxvnni")
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                __m256i z = _mm256_setzero_si256();
                __m256i r = _mm256_dpbusd_epi32(z, z, z);
                return _mm256_cvtsi256_si32(r);
            }
        " NEXUS_HAVE_AVXVNNI)
        if(NEXUS_HAVE_AVXVNNI)
            add_library(nexus_quant_avxvnni OBJECT native/nexus_quant_avxvnni.cpp)
            set_target_properties(nexus_quant_avxvnni PROPERTIES POSITION_INDEPENDENT_CODE ON)
            target_compile_definitions(nexus_quant_avxvnni PRIVATE NEXUS_ENABLE_AVXVNNI_KERNELS=1 _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
            target_compile_options(nexus_quant_avxvnni PRIVATE -O3 -mavx2 -mfma -mf16c -mavxvnni -fPIC)
            target_sources(nexus_core PRIVATE $<TARGET_OBJECTS:nexus_quant_avxvnni>)
            target_compile_definitions(nexus_core PRIVATE NEXUS_ENABLE_AVXVNNI_KERNELS=1)
        endif()

        set(CMAKE_REQUIRED_FLAGS "-mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mfma -mf16c")
        check_cxx_source_compiles("
            #include <immintrin.h>
            int main() {
                __m512i z = _mm512_setzero_si512();
                __mmask64 m = _mm512_movepi8_mask(z);
                __m512i a = _mm512_abs_epi8(z);
                __m512i s = _mm512_mask_sub_epi8(z, m, z, z);
                __m512i r = _mm512_dpbusd_epi32(z, a, s);
                return _mm_cvtsi128_si32(_mm512_castsi512_si128(r));
            }
        " NEXUS_HAVE_AVX512VNNI)
        set(CMAKE_REQUIRED_FLAGS "${_nexus_saved_req_flags}")
        if(NEXUS_HAVE_AVX512VNNI)
            add_library(nexus_quant_avx512vnni OBJECT native/nexus_quant_avx512vnni.cpp)
            set_target_properties(nexus_quant_avx512vnni PROPERTIES POSITION_INDEPENDENT_CODE ON)
            target_compile_definitions(nexus_quant_avx512vnni PRIVATE NEXUS_ENABLE_AVX512VNNI_KERNELS=1 _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
            target_compile_options(nexus_quant_avx512vnni PRIVATE -O3 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mfma -mf16c -fPIC)
            target_sources(nexus_core PRIVATE $<TARGET_OBJECTS:nexus_quant_avx512vnni>)
            target_compile_definitions(nexus_core PRIVATE NEXUS_ENABLE_AVX512VNNI_KERNELS=1)
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        target_compile_options(nexus_core PRIVATE -O3 -march=armv8.2-a+dotprod+fp16 -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)
        target_compile_options(nexus_runtime_test PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)

        set(_nexus_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
        set(CMAKE_REQUIRED_FLAGS "-march=armv8.2-a+dotprod+fp16+i8mm")
        check_cxx_source_compiles("
            #include <arm_neon.h>
            int main() {
                int32x4_t acc = vdupq_n_s32(0);
                int8x16_t a = vdupq_n_s8(0);
                int32x4_t r = vmmlaq_s32(acc, a, a);
                return vgetq_lane_s32(r, 0);
            }
        " NEXUS_HAVE_I8MM)
        set(CMAKE_REQUIRED_FLAGS "${_nexus_saved_req_flags}")
        if(NEXUS_HAVE_I8MM)
            add_library(nexus_quant_i8mm OBJECT native/nexus_quant_i8mm.cpp)
            set_target_properties(nexus_quant_i8mm PROPERTIES POSITION_INDEPENDENT_CODE ON)
            target_compile_definitions(nexus_quant_i8mm PRIVATE NEXUS_ENABLE_I8MM_KERNELS=1 _FILE_OFFSET_BITS=64 $<$<CONFIG:Release>:NDEBUG>)
            target_compile_options(nexus_quant_i8mm PRIVATE -O3 -march=armv8.2-a+dotprod+fp16+i8mm -fPIC)
            target_sources(nexus_core PRIVATE $<TARGET_OBJECTS:nexus_quant_i8mm>)
            target_compile_definitions(nexus_core PRIVATE NEXUS_ENABLE_I8MM_KERNELS=1)
        endif()
    else()
        target_compile_options(nexus_core PRIVATE -O3 -fPIC)
        target_compile_options(nexus_tests PRIVATE -O3)
        target_compile_options(nexus_runtime_test PRIVATE -O3)
    endif()
endif()
