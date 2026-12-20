#pragma once

// Clean-room Qwen3.8-Flash-Next 180B (`qwen4exp`) model geometry constants.
// Ground truth: koliti_v2/docs/golden_ref_spec.md & ./models/model.klt (KLT3).
// Strictly 100% lossless 512E (top_k = 10 routed + 1 shared expert, zero pruning).
// Host/device safe: pure C++20 constexpr, zero SIMD or OS headers.

#include <cstddef>
#include <cstdint>

namespace koliti::kernels::qwen4exp {

// ---------------------------------------------------------------------------
// Architecture & Trunk Dimensions
// ---------------------------------------------------------------------------
inline constexpr const char* kArchName = "qwen4exp";
inline constexpr const char* kModelName = "Qwen3.8-Flash-Next-180B";

inline constexpr uint32_t kNumLayers = 48;
inline constexpr uint32_t kNumGdnLayers = 36;
inline constexpr uint32_t kNumQsaLayers = 12;
inline constexpr uint32_t kQsaLayerPeriod = 4;
inline constexpr uint32_t kQsaLayerRemainder = 3;

inline constexpr uint32_t kQsaLayerIndices[kNumQsaLayers] = {
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47
};

inline constexpr uint32_t kHiddenDim = 2560;
inline constexpr uint32_t kVocabSize = 248320;
inline constexpr uint32_t kContextLength = 262144;
inline constexpr float kRmsNormEps = 1.0e-6f;

constexpr bool is_qsa_layer(uint32_t layer) noexcept {
    return layer < kNumLayers && (layer % kQsaLayerPeriod) == kQsaLayerRemainder;
}

constexpr bool is_gdn_layer(uint32_t layer) noexcept {
    return layer < kNumLayers && (layer % kQsaLayerPeriod) != kQsaLayerRemainder;
}

constexpr int32_t qsa_layer_index(uint32_t layer) noexcept {
    return is_qsa_layer(layer) ? static_cast<int32_t>(layer / kQsaLayerPeriod) : -1;
}

constexpr int32_t gdn_layer_index(uint32_t layer) noexcept {
    return is_gdn_layer(layer) ? static_cast<int32_t>(layer - (layer / kQsaLayerPeriod)) : -1;
}

// ---------------------------------------------------------------------------
// Hyper-Connections (48 layers + output HC)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kHcCount = 4;
inline constexpr uint32_t kHcDim = kHcCount * kHiddenDim;  // 10240
inline constexpr uint32_t kHcLowRank = 320;

// ---------------------------------------------------------------------------
// QSA Attention & Sparse Lightning Indexer (12 layers: 3, 7, ..., 47)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kQsaHeads = 24;
inline constexpr uint32_t kQsaKvHeads = 2;
inline constexpr uint32_t kQsaGqaRatio = kQsaHeads / kQsaKvHeads;  // 12
inline constexpr uint32_t kQsaHeadDim = 256;
inline constexpr uint32_t kQsaQProjDim = 2 * kQsaHeads * kQsaHeadDim;  // 12288 (Q + gate)
inline constexpr uint32_t kQsaKvProjDim = kQsaKvHeads * kQsaHeadDim;   // 512
inline constexpr uint32_t kQsaOutProjInDim = kQsaHeads * kQsaHeadDim;  // 6144

inline constexpr uint32_t kRopeDim = 64;
inline constexpr float kRopeFreqBase = 10000000.0f;
inline constexpr uint32_t kMRopeSections[4] = {11, 11, 10, 0};

inline constexpr uint32_t kIndexerQHeads = 4;
inline constexpr uint32_t kIndexerKeyDim = 128;
inline constexpr uint32_t kIndexerQProjDim = kIndexerQHeads * kIndexerKeyDim;  // 512
inline constexpr uint32_t kIndexerKProjDim = kIndexerKeyDim;                   // 128
inline constexpr uint32_t kIndexerTopK = 2048;
inline constexpr uint32_t kIndexerBlockSize = 4;

// Exact INT8 / FP8 E4M3 Paged KV Cache cell geometry (12 QSA layers, 2 KV heads, head_dim 256)
inline constexpr uint32_t kKvGroupSize = 64;
inline constexpr uint32_t kKvGroupsPerHead = kQsaHeadDim / kKvGroupSize;  // 4
inline constexpr uint32_t kKvInt8HeadBytes = kQsaHeadDim + kKvGroupsPerHead * 2;  // 264
inline constexpr uint32_t kKvInt8CellBytes = 2 * kQsaKvHeads * kKvInt8HeadBytes;  // 1056 (K+V)
inline constexpr uint32_t kKvFp8CellBytes = 1040;
inline constexpr uint32_t kKvIndexerCellBytes = kIndexerKeyDim * 4 / kIndexerBlockSize;  // 128

// ---------------------------------------------------------------------------
// Gated DeltaNet / SSM (36 layers: l % 4 != 3)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kGdnInnerSize = 6144;
inline constexpr uint32_t kGdnStateSize = 128;
inline constexpr uint32_t kGdnKHeads = 16;
inline constexpr uint32_t kGdnVHeads = 48;
inline constexpr uint32_t kGdnConvKernel = 4;
inline constexpr uint32_t kGdnKeyDim = kGdnKHeads * kGdnStateSize;    // 2048
inline constexpr uint32_t kGdnValDim = kGdnVHeads * kGdnStateSize;    // 6144
inline constexpr uint32_t kGdnQkvDim = 2 * kGdnKeyDim + kGdnValDim;   // 10240
inline constexpr uint32_t kGdnGateDim = kGdnInnerSize;                // 6144
inline constexpr uint64_t kGdnStateFloatsPerLayer =
    static_cast<uint64_t>(kGdnVHeads) * kGdnStateSize * kGdnStateSize;  // 786432 (3.0 MiB FP32)

// ---------------------------------------------------------------------------
// Sparse MoE (48 layers, strictly lossless 512E, top-10 routed + 1 shared)
// Verified against golden_ref_spec.md §2, §4.2, §5:
//   expert_feed_forward_length = 640, shared_ffn = 640
//   Q2_0 (type 42): 64 weights / 18 bytes -> 460,800 B/proj, 1,382,400 B/expert
// ---------------------------------------------------------------------------
inline constexpr uint32_t kNumExperts = 512;
inline constexpr uint32_t kTopKExperts = 10;
inline constexpr uint32_t kNumSharedExperts = 1;
inline constexpr uint32_t kMoeFfnDim = 640;
inline constexpr uint32_t kSharedFfnDim = 640;
inline constexpr uint32_t kTotalExpertsAllLayers = kNumLayers * kNumExperts;  // 24576

inline constexpr uint32_t kQ2_0WeightsPerBlock = 64;
inline constexpr uint32_t kQ2_0BytesPerBlock = 18;
inline constexpr uint64_t kExpertProjWeights =
    static_cast<uint64_t>(kHiddenDim) * kMoeFfnDim;  // 1,638,400
inline constexpr uint64_t kExpertProjQ2_0Blocks =
    kExpertProjWeights / kQ2_0WeightsPerBlock;  // 25,600
inline constexpr uint64_t kExpertGateBytes = kExpertProjQ2_0Blocks * kQ2_0BytesPerBlock;  // 460,800
inline constexpr uint64_t kExpertUpBytes = kExpertProjQ2_0Blocks * kQ2_0BytesPerBlock;    // 460,800
inline constexpr uint64_t kExpertDownBytes = kExpertProjQ2_0Blocks * kQ2_0BytesPerBlock;  // 460,800
inline constexpr uint64_t kExpertTotalRawBytes =
    kExpertGateBytes + kExpertUpBytes + kExpertDownBytes;  // 1,382,400
inline constexpr uint64_t kExpertGateOffset = 0;
inline constexpr uint64_t kExpertUpOffset = kExpertGateBytes;
inline constexpr uint64_t kExpertDownOffset = kExpertGateBytes + kExpertUpBytes;

// ---------------------------------------------------------------------------
// Layer-1 Per-Layer Embedding (PLE, SEC_PLE Direct-I/O IQ4_NL table)
// Verified against golden_ref_spec.md §2 & §4.3:
//   ple.layers = [1], embedding_length_per_layer_input = 160, 16 heads -> 2560
// ---------------------------------------------------------------------------
inline constexpr uint32_t kPleLayer = 1;
inline constexpr uint32_t kPleEmbdDim = 160;
inline constexpr uint32_t kPleNgramSize = 3;
inline constexpr uint32_t kPleHeadsPerNgram = 8;
inline constexpr uint32_t kPleTotalHeads = 16;  // 8 (2-gram) + 8 (3-gram)
inline constexpr uint32_t kPleValueDim = kPleTotalHeads * kPleEmbdDim;  // 2560
inline constexpr uint32_t kPleKeyDim = 10240;
inline constexpr uint32_t kPleConvKernel = 4;
inline constexpr uint64_t kPleActiveRows = 320001446ULL;  // Exact sum of 16 prime head_vocab_sizes
inline constexpr uint64_t kPleTableRows = 320001536ULL;   // Padded SEC_PLE tensor ne1 (256-row aligned)
inline constexpr uint32_t kPleRowBytes = 90;  // 5 IQ4_NL blocks * 18 B

inline constexpr uint64_t kPleMultipliers[kPleNgramSize] = {
    23703573157769ULL,
    20109073645365ULL,
    8052911324071ULL
};

inline constexpr uint32_t kPleHeadVocabSizes[kPleTotalHeads] = {
    20000003u, 20000023u, 20000033u, 20000047u,
    20000059u, 20000063u, 20000069u, 20000077u,
    20000081u, 20000093u, 20000107u, 20000147u,
    20000153u, 20000159u, 20000161u, 20000171u
};

inline constexpr uint64_t kPleHeadOffsets[kPleTotalHeads] = {
    0ULL,         20000003ULL,  40000026ULL,  60000059ULL,
    80000106ULL,  100000165ULL, 120000228ULL, 140000297ULL,
    160000374ULL, 180000455ULL, 200000548ULL, 220000655ULL,
    240000802ULL, 260000955ULL, 280001114ULL, 300001275ULL
};

// ---------------------------------------------------------------------------
// Special Token IDs (SEC_TOKENIZER KTZB)
// ---------------------------------------------------------------------------
inline constexpr int32_t kBosTokenId = 248044;
inline constexpr int32_t kPadTokenId = 248044;
inline constexpr int32_t kEosTokenId = 248046;
inline constexpr int32_t kImageTokenId = 248056;
inline constexpr int32_t kThinkOpenTokenId = 248068;
inline constexpr int32_t kThinkCloseTokenId = 248069;
inline constexpr int32_t kDrafterMaskTokenId = 248077;

// ---------------------------------------------------------------------------
// DFlash2 Speculative Drafter (SEC_DRAFTER, DF2P v1)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kDrafterLayers = 5;
inline constexpr uint32_t kDrafterHidden = 2560;
inline constexpr uint32_t kDrafterHeads = 32;
inline constexpr uint32_t kDrafterKvHeads = 8;
inline constexpr uint32_t kDrafterHeadDim = 128;
inline constexpr uint32_t kDrafterInter = 7680;
inline constexpr uint32_t kDrafterWindow = 2048;
inline constexpr uint32_t kDrafterBlock = 8;
inline constexpr uint32_t kDrafterRank = 256;
inline constexpr uint32_t kDrafterTopK = 16;
inline constexpr uint32_t kDrafterTapLayers[kDrafterLayers] = {5, 15, 25, 35, 45};

// ---------------------------------------------------------------------------
// Execution / CUDA Graph Batch Widths & CPU Core Partitioning
// ---------------------------------------------------------------------------
inline constexpr uint32_t kNumCudaGraphWidths = 5;
inline constexpr uint32_t kCudaGraphBatchWidths[kNumCudaGraphWidths] = {1, 2, 4, 8, 12};
// 5 background workers + caller = 6 physical AVX-512 cores on 8-core laptops,
// saturating DDR5 bandwidth while reserving 2 full physical cores for CUDA driver, HTTP IOCP, and OS.
inline constexpr uint32_t kDefaultCpuMoeWorkers = 5;

// ---------------------------------------------------------------------------
// Compile-time Invariants (fail build on any geometry drift)
// ---------------------------------------------------------------------------
static_assert(kNumGdnLayers + kNumQsaLayers == kNumLayers, "GDN + QSA must equal 48 layers");
static_assert(is_qsa_layer(3) && is_qsa_layer(47) && !is_qsa_layer(0) && !is_qsa_layer(1),
              "QSA schedule mismatch");
static_assert(qsa_layer_index(3) == 0 && qsa_layer_index(47) == 11, "QSA slot index mismatch");
static_assert(gdn_layer_index(0) == 0 && gdn_layer_index(46) == 35, "GDN slot index mismatch");
static_assert(kHcDim == 10240, "HC 4-stream dim must be 10240");
static_assert(kQsaHeads == kQsaKvHeads * kQsaGqaRatio, "QSA GQA ratio mismatch");
static_assert(kQsaQProjDim == 12288 && kQsaOutProjInDim == 6144, "QSA projection dims mismatch");
static_assert(kGdnValDim == kGdnInnerSize && kGdnQkvDim == 10240, "GDN dims mismatch");
static_assert(kHiddenDim % kQ2_0WeightsPerBlock == 0, "hidden_dim must be multiple of 64 for Q2_0");
static_assert(kMoeFfnDim % kQ2_0WeightsPerBlock == 0, "moe_ffn_dim must be multiple of 64 for Q2_0");
static_assert(kExpertGateBytes == 460800ULL && kExpertTotalRawBytes == 1382400ULL,
              "Coalesced Q2_0 expert byte layout must be 1,382,400 bytes");
static_assert(kPleEmbdDim % 32 == 0 && (kPleEmbdDim / 32) * 18 == kPleRowBytes,
              "PLE row bytes must equal 5 * 18 = 90 bytes");
static_assert(kPleHeadOffsets[kPleTotalHeads - 1] + kPleHeadVocabSizes[kPleTotalHeads - 1] == kPleActiveRows,
              "PLE head vocab sum must equal 320,001,446");
static_assert(kPleActiveRows <= kPleTableRows && (kPleTableRows % 256ULL) == 0ULL,
              "PLE padded table rows must be >= active rows and 256-row aligned");
static_assert(kKvInt8CellBytes == 1056, "INT8 group-64 KV cell must be 1056 bytes");

// Runtime validation descriptor for fail-fast SEC_METADATA / GGUF KV verification.
struct ModelGeometry {
    uint32_t n_layers = kNumLayers;
    uint32_t hidden_dim = kHiddenDim;
    uint32_t vocab_size = kVocabSize;
    uint32_t n_experts = kNumExperts;
    uint32_t top_k = kTopKExperts;
    uint32_t moe_ffn_dim = kMoeFfnDim;
    uint32_t shared_ffn_dim = kSharedFfnDim;
    uint32_t hc_count = kHcCount;
    uint32_t hc_low_rank = kHcLowRank;
    uint32_t ple_layer = kPleLayer;
    uint32_t ple_embd_dim = kPleEmbdDim;

    constexpr bool matches_qwen4exp() const noexcept {
        return n_layers == kNumLayers &&
               hidden_dim == kHiddenDim &&
               vocab_size == kVocabSize &&
               n_experts == kNumExperts &&
               top_k == kTopKExperts &&
               moe_ffn_dim == kMoeFfnDim &&
               shared_ffn_dim == kSharedFfnDim &&
               hc_count == kHcCount &&
               hc_low_rank == kHcLowRank &&
               ple_layer == kPleLayer &&
               ple_embd_dim == kPleEmbdDim;
    }
};

}  // namespace koliti::kernels::qwen4exp
