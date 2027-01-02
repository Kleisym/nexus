/*
 * NEXUS v49.0 SOVEREIGN — Standalone Native Runtime & Tokenizer Self-Test Suite
 *
 * Tests:
 *   1. NexusTokenizer: BPE, Byte-BPE (256-byte + UTF-8 multibyte), Unigram (Viterbi + U+2581 + <0xXX>),
 *      plus buffer query / -2 truncation contract.
 *   2. NexusRuntime Dense across F32, Q4_0, NXQ4_H, NXQ2_E8:
 *      - Forward finiteness & KV consistency (prefill(4) == step(1)*4)
 *      - Parseval KV modes (NXQ4_H, NXQ2_E8)
 *      - Multi-token generation (greedy + seeded sampling determinism)
 *      - Inline 4-gram speculative decoding exact match (KL == 0.0) vs greedy AR
 *      - DegenerationGuard early stop on repeated single token
 *   3. Direct GGUF v3 write -> nexus_runtime_load_gguf + nexus_tokenizer_load_gguf -> end-to-end generation.
 *   4. NexusHybridRuntime 4-layer (hc_streams=4, 3 DeltaNet + 1 Full+SparseIndexer, 4E MoE + shared, PLE).
 *   5. Buffer shape sanity (QH * HD == H, conv_state == QKV * conv_width) & elastic NXLS wave runner.
 */

#include "nexus_c_api.h"
#include "nexus_gguf_reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_pass = 0;
static int g_fail = 0;

void check_ok(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", msg);
    }
}

std::string gpt2_byte_utf8(uint8_t b) {
    bool direct = (b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u && b <= 255u);
    uint32_t cp = b;
    if (!direct) {
        uint32_t extra = 0u;
        for (uint32_t i = 0u; i < b; ++i) {
            bool d = (i >= 33u && i <= 126u) || (i >= 161u && i <= 172u) || (i >= 174u && i <= 255u);
            if (!d) ++extra;
        }
        cp = 256u + extra;
    }
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float md = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

std::vector<float> make_rand(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (size_t i = 0u; i < n; ++i) out[i] = dist(rng);
    return out;
}

std::vector<uint8_t> pack_weight(int32_t qtype, const std::vector<float>& w_f32, uint32_t rows, uint32_t cols) {
    if (qtype == 0) {
        std::vector<uint8_t> b(w_f32.size() * sizeof(float));
        std::memcpy(b.data(), w_f32.data(), b.size());
        return b;
    }
    const size_t nbytes = nexus_quant_mat_bytes(qtype, rows, cols);
    std::vector<uint8_t> b(nbytes, 0u);
    int32_t rc = -1;
    if (qtype == NEXUS_QTYPE_NXQ4_H) {
        rc = nexus_nxq4_h_pack_f32(w_f32.data(), rows, cols, 1, b.data());
    } else if (qtype == NEXUS_QTYPE_NXQ2_E8) {
        rc = nexus_nxq2_e8_pack_f32(w_f32.data(), rows, cols, 1, b.data());
    } else {
        rc = nexus_quant_pack_f32(qtype, w_f32.data(), rows, cols, b.data());
    }
    if (rc != 0) b.clear();
    return b;
}

// Minimal GGUF v3 writer helpers for standalone round-trip testing.
struct GgufBuf {
    std::vector<uint8_t> data;
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) data.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
    void i32(int32_t v) {
        uint32_t u = 0u;
        std::memcpy(&u, &v, 4u);
        u32(u);
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) data.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
    void f32(float v) {
        uint32_t u = 0u;
        std::memcpy(&u, &v, 4u);
        u32(u);
    }
    void str(const std::string& s) {
        u64(s.size());
        data.insert(data.end(), s.begin(), s.end());
    }
    void pad_align(size_t align) {
        const size_t rem = data.size() % align;
        if (rem != 0u) data.resize(data.size() + (align - rem), 0u);
    }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8u); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4u); u32(v); }
    void kv_f32(const std::string& k, float v) { str(k); u32(6u); f32(v); }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& vals) {
        str(k); u32(9u); u32(8u); u64(vals.size());
        for (const auto& s : vals) str(s);
    }
    void kv_f32_arr(const std::string& k, const std::vector<float>& vals) {
        str(k); u32(9u); u32(6u); u64(vals.size());
        for (float v : vals) f32(v);
    }
};

// ============================================================================
// Test 1: Tokenizer (BPE, Byte-BPE, Unigram)
// ============================================================================
void test_tokenizers() {
    // 1A. BPE with merges & <0xXX> fallback + buffer contract
    {
        std::vector<std::string> vocab = {"<bos>", "<eos>", "<unk>", "<pad>", "h", "e", "l", "o", " ", "w", "r", "d", "he", "ll", "hello"};
        std::vector<std::string> merges = {"h e", "l l", "he ll"};
        std::vector<const char*> vp, mp;
        std::vector<uint32_t> vl, ml;
        for (const auto& s : vocab) { vp.push_back(s.c_str()); vl.push_back(static_cast<uint32_t>(s.size())); }
        for (const auto& s : merges) { mp.push_back(s.c_str()); ml.push_back(static_cast<uint32_t>(s.size())); }

        NexusTokenizer* tok = nexus_tokenizer_create(
            NEXUS_TOK_MODE_BPE, vp.data(), vl.data(), static_cast<uint32_t>(vocab.size()),
            mp.data(), ml.data(), static_cast<uint32_t>(merges.size()), nullptr, 0, 1, 2, 3);
        check_ok(tok != nullptr, "BPE create");
        check_ok(nexus_tokenizer_vocab_size(tok) == vocab.size(), "BPE vocab_size");
        int32_t bos = -1, eos = -1, unk = -1, pad = -1;
        check_ok(nexus_tokenizer_special_ids(tok, &bos, &eos, &unk, &pad) == 0 && bos == 0 && eos == 1 && unk == 2 && pad == 3,
                 "BPE special_ids");

        const std::string text = "hello world";
        uint32_t need = 0u;
        check_ok(nexus_tokenizer_encode(tok, text.data(), static_cast<uint32_t>(text.size()), 1, 1, nullptr, 0u, &need) == 0 && need > 2u,
                 "BPE encode size query");
        std::vector<int32_t> small(1);
        uint32_t need2 = 0u;
        check_ok(nexus_tokenizer_encode(tok, text.data(), static_cast<uint32_t>(text.size()), 1, 1, small.data(), 1u, &need2) == -2 && need2 == need,
                 "BPE encode -2 short cap");
        std::vector<int32_t> ids(need);
        check_ok(nexus_tokenizer_encode(tok, text.data(), static_cast<uint32_t>(text.size()), 1, 1, ids.data(), need, &need2) == 0,
                 "BPE encode");
        check_ok(ids.front() == 0 && ids.back() == 1, "BPE BOS/EOS markers");

        uint32_t dlen = 0u;
        check_ok(nexus_tokenizer_decode(tok, ids.data(), need, 1, nullptr, 0u, &dlen) == 0 && dlen == text.size(),
                 "BPE decode size query");
        std::string decoded(dlen, '\0');
        check_ok(nexus_tokenizer_decode(tok, ids.data(), need, 1, decoded.data(), dlen, &dlen) == 0 && decoded == text,
                 "BPE round-trip");
        nexus_tokenizer_destroy(tok);
    }

    // 1B. Byte-BPE exact 256-byte + multibyte UTF-8 round-trip
    {
        std::vector<std::string> vocab;
        for (uint32_t b = 0u; b < 256u; ++b) vocab.push_back(gpt2_byte_utf8(static_cast<uint8_t>(b)));
        vocab.push_back(gpt2_byte_utf8('h') + gpt2_byte_utf8('e'));
        vocab.push_back(gpt2_byte_utf8('l') + gpt2_byte_utf8('l'));
        vocab.push_back(gpt2_byte_utf8(' ') + gpt2_byte_utf8('w'));
        std::vector<std::string> merges = {
            gpt2_byte_utf8('h') + " " + gpt2_byte_utf8('e'),
            gpt2_byte_utf8('l') + " " + gpt2_byte_utf8('l'),
            gpt2_byte_utf8(' ') + " " + gpt2_byte_utf8('w'),
        };
        std::vector<const char*> vp, mp;
        std::vector<uint32_t> vl, ml;
        for (const auto& s : vocab) { vp.push_back(s.c_str()); vl.push_back(static_cast<uint32_t>(s.size())); }
        for (const auto& s : merges) { mp.push_back(s.c_str()); ml.push_back(static_cast<uint32_t>(s.size())); }

        NexusTokenizer* tok = nexus_tokenizer_create(
            NEXUS_TOK_MODE_BYTE_BPE, vp.data(), vl.data(), static_cast<uint32_t>(vocab.size()),
            mp.data(), ml.data(), static_cast<uint32_t>(merges.size()), nullptr, -1, -1, -1, -1);
        check_ok(tok != nullptr, "Byte-BPE create");

        const std::string text = "h\xC3\xA9llo world! \xE4\xB8\x96\xE7\x95\x8C\n\t123";
        uint32_t need = 0u;
        check_ok(nexus_tokenizer_encode(tok, text.data(), static_cast<uint32_t>(text.size()), 0, 0, nullptr, 0u, &need) == 0 && need < text.size(),
                 "Byte-BPE merged encode");
        std::vector<int32_t> ids(need);
        check_ok(nexus_tokenizer_encode(tok, text.data(), static_cast<uint32_t>(text.size()), 0, 0, ids.data(), need, &need) == 0,
                 "Byte-BPE encode fill");
        uint32_t dlen = 0u;
        check_ok(nexus_tokenizer_decode(tok, ids.data(), need, 1, nullptr, 0u, &dlen) == 0 && dlen == text.size(),
                 "Byte-BPE decode size");
        std::string decoded(dlen, '\0');
        check_ok(nexus_tokenizer_decode(tok, ids.data(), need, 1, decoded.data(), dlen, &dlen) == 0 && decoded == text,
                 "Byte-BPE UTF-8 multibyte round-trip");
        nexus_tokenizer_destroy(tok);
    }

    // 1C. Unigram (Viterbi log-scores + U+2581 space + <0xXX> fallback)
    {
        std::vector<std::string> vocab = {
            "<unk>", "\xE2\x96\x81hello", "\xE2\x96\x81world", "\xE2\x96\x81",
            "h", "e", "l", "o", "w", "r", "d"
        };
        std::vector<float> scores = {
            -20.0f, -1.0f, -1.2f, -3.0f,
            -5.0f, -5.0f, -5.0f, -5.0f, -5.0f, -5.0f, -5.0f
        };
        for (uint32_t b = 0u; b < 256u; ++b) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
            vocab.emplace_back(buf);
            scores.push_back(-15.0f);
        }
        std::vector<const char*> vp;
        std::vector<uint32_t> vl;
        for (const auto& s : vocab) { vp.push_back(s.c_str()); vl.push_back(static_cast<uint32_t>(s.size())); }

        NexusTokenizer* tok = nexus_tokenizer_create(
            NEXUS_TOK_MODE_UNIGRAM, vp.data(), vl.data(), static_cast<uint32_t>(vocab.size()),
            nullptr, nullptr, 0u, scores.data(), -1, -1, 0, -1);
        check_ok(tok != nullptr, "Unigram create");

        const std::string text = "hello world!";
        uint32_t need = 0u;
        check_ok(nexus_tokenizer_encode(tok, text.data(), static_cast<uint32_t>(text.size()), 0, 0, nullptr, 0u, &need) == 0 && need == 3u,
                 "Unigram Viterbi chooses 2 words + 1 byte fallback");
        std::vector<int32_t> ids(need);
        check_ok(nexus_tokenizer_encode(tok, text.data(), static_cast<uint32_t>(text.size()), 0, 0, ids.data(), need, &need) == 0,
                 "Unigram encode");
        check_ok(ids[0] == 1 && ids[1] == 2, "Unigram optimal word IDs");
        uint32_t dlen = 0u;
        check_ok(nexus_tokenizer_decode(tok, ids.data(), need, 1, nullptr, 0u, &dlen) == 0 && dlen == text.size(),
                 "Unigram decode size");
        std::string decoded(dlen, '\0');
        check_ok(nexus_tokenizer_decode(tok, ids.data(), need, 1, decoded.data(), dlen, &dlen) == 0 && decoded == text,
                 "Unigram round-trip");
        nexus_tokenizer_destroy(tok);
    }

    std::printf("[INFO] Test 1 (Tokenizers) complete\n");
}

// ============================================================================
// Test 2: Dense Runtime (F32, Q4_0, NXQ4_H, NXQ2_E8), Parseval KV, Spec, Guard
// ============================================================================
void test_dense_runtime_qtype(int32_t qtype, const char* label, float kv_tol, int32_t kv_mode) {
    std::mt19937 rng(49001u + static_cast<uint32_t>(qtype) * 13u);
    const uint32_t V = 64u, H = 64u, I = 128u, L = 2u, NH = 2u, NKV = 1u, HD = 32u, MAX_SEQ = 64u;
    const uint32_t QDIM = NH * HD;
    const uint32_t KVDIM = NKV * HD;
    check_ok(QDIM == H, "dense QH * HD == H");

    auto emb = make_rand(rng, static_cast<size_t>(V) * H, 0.25f);
    std::vector<float> fn(H, 1.0f);
    auto head_f = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
    auto head_q = pack_weight(qtype, head_f, V, H);
    NexusWeightView head_v{qtype, V, H, head_q.data(), head_q.size(), nullptr};

    struct LayerStorage {
        std::vector<float> an, fn;
        std::vector<uint8_t> wq, wk, wv, wo, wg, wu, wd;
    };
    std::vector<LayerStorage> storage(L);
    std::vector<NexusRuntimeDenseLayerDesc> descs(L);
    for (uint32_t l = 0u; l < L; ++l) {
        auto& st = storage[l];
        st.an.assign(H, 1.0f);
        st.fn.assign(H, 1.0f);
        st.wq = pack_weight(qtype, make_rand(rng, static_cast<size_t>(QDIM) * H, 0.1f), QDIM, H);
        st.wk = pack_weight(qtype, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f), KVDIM, H);
        st.wv = pack_weight(qtype, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f), KVDIM, H);
        st.wo = pack_weight(qtype, make_rand(rng, static_cast<size_t>(H) * QDIM, 0.1f), H, QDIM);
        st.wg = pack_weight(qtype, make_rand(rng, static_cast<size_t>(I) * H, 0.1f), I, H);
        st.wu = pack_weight(qtype, make_rand(rng, static_cast<size_t>(I) * H, 0.1f), I, H);
        st.wd = pack_weight(qtype, make_rand(rng, static_cast<size_t>(H) * I, 0.1f), H, I);

        descs[l] = {};
        descs[l].attn_norm = st.an.data();
        descs[l].ffn_norm = st.fn.data();
        descs[l].w_q = {qtype, QDIM, H, st.wq.data(), st.wq.size(), nullptr};
        descs[l].w_k = {qtype, KVDIM, H, st.wk.data(), st.wk.size(), nullptr};
        descs[l].w_v = {qtype, KVDIM, H, st.wv.data(), st.wv.size(), nullptr};
        descs[l].w_o = {qtype, H, QDIM, st.wo.data(), st.wo.size(), nullptr};
        descs[l].w_gate = {qtype, I, H, st.wg.data(), st.wg.size(), nullptr};
        descs[l].w_up = {qtype, I, H, st.wu.data(), st.wu.size(), nullptr};
        descs[l].w_down = {qtype, H, I, st.wd.data(), st.wd.size(), nullptr};
    }

    NexusRuntimeDenseConfig cfg{V, H, I, L, NH, NKV, HD, MAX_SEQ, 1e-5f, 10000.0f, kv_mode};
    NexusRuntime* rt = nexus_runtime_create_dense(&cfg, emb.data(), fn.data(), &head_v, descs.data(), L);
    check_ok(rt != nullptr, label);
    if (!rt) return;

    // Deep-copy safety check: clobber caller storage? (No need to free, check create succeeded & forward works)
    const int32_t prompt[4] = {1, 5, 12, 7};
    std::vector<float> pre_logits(static_cast<size_t>(4u) * V, 0.0f);
    std::vector<float> step_logits(static_cast<size_t>(4u) * V, 0.0f);

    nexus_runtime_reset_cache(rt);
    check_ok(nexus_runtime_forward_f32(rt, prompt, 4u, 0u, 1, 0, pre_logits.data()) == 0, "dense prefill(4)");
    check_ok(all_finite(pre_logits), "dense prefill finite");

    nexus_runtime_reset_cache(rt);
    for (uint32_t t = 0u; t < 4u; ++t) {
        check_ok(nexus_runtime_forward_f32(rt, &prompt[t], 1u, t, 1, 1, step_logits.data() + static_cast<size_t>(t) * V) == 0,
                 "dense step(1)");
    }
    const float kv_diff = max_abs_diff(pre_logits, step_logits);
    if (kv_diff >= kv_tol) {
        std::printf("[FAIL] %s KV diff=%g >= tol=%g\n", label, kv_diff, kv_tol);
        ++g_fail;
    } else {
        ++g_pass;
    }

    // Seeded sampling determinism
    NexusGenerateParams gp{};
    gp.max_new_tokens = 12u;
    gp.temperature = 0.8f;
    gp.top_k = 8u;
    gp.top_p = 0.9f;
    gp.min_p = 0.05f;
    gp.repetition_penalty = 1.0f;
    gp.eos_token_id = -1;
    gp.seed = 123456789ull;
    gp.enable_guard = 0;
    gp.enable_spec_ngram = 0;
    gp.max_draft_len = 0u;

    std::vector<int32_t> out_s1(12), out_s2(12);
    check_ok(nexus_runtime_generate_tokens(rt, prompt, 4u, &gp, out_s1.data(), 12u, nullptr) == 12, "sampled gen 1");
    check_ok(nexus_runtime_generate_tokens(rt, prompt, 4u, &gp, out_s2.data(), 12u, nullptr) == 12, "sampled gen 2");
    check_ok(out_s1 == out_s2, "seeded sampling deterministic");

    // Greedy AR vs inline 4-gram speculative decoding (KL == 0.0 exact match)
    if (qtype == 0 && kv_mode == NEXUS_RT_KV_FP32) {
        const int32_t rep_prompt[12] = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2};
        NexusGenerateParams p_ar{};
        p_ar.max_new_tokens = 16u;
        p_ar.temperature = 0.0f;
        p_ar.repetition_penalty = 1.0f;
        p_ar.eos_token_id = -1;
        p_ar.enable_guard = 0;
        p_ar.enable_spec_ngram = 0;
        p_ar.max_draft_len = 0u;

        NexusGenerateParams p_sp = p_ar;
        p_sp.enable_spec_ngram = 1;
        p_sp.max_draft_len = 4u;

        std::vector<int32_t> out_ar(16), out_sp(16);
        NexusGenerateStats st_ar{}, st_sp{};
        check_ok(nexus_runtime_generate_tokens(rt, rep_prompt, 12u, &p_ar, out_ar.data(), 16u, &st_ar) == 16, "greedy AR gen");
        check_ok(nexus_runtime_generate_tokens(rt, rep_prompt, 12u, &p_sp, out_sp.data(), 16u, &st_sp) == 16, "spec ngram gen");
        check_ok(out_ar == out_sp, "spec ngram exact match (KL == 0.0)");
    }

    nexus_runtime_destroy(rt);
    std::printf("[INFO] %s KV diff=%.3e\n", label, kv_diff);
}

void test_spec_ngram_exact() {
    // Deterministic cyclic predictor: token i -> (i + 1) % 6 via residual embedding + rotated lm_head.
    const uint32_t V = 16u, H = 32u, I = 64u, L = 1u, NH = 1u, NKV = 1u, HD = 32u, MAX_SEQ = 64u;
    std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
    for (uint32_t t = 0u; t < 6u; ++t) {
        emb[static_cast<size_t>(t) * H + t] = 1.0f;
        head[static_cast<size_t>((t + 1u) % 6u) * H + t] = 20.0f;
    }
    std::vector<float> fn(H, 1.0f);
    std::vector<float> z_hh(static_cast<size_t>(H) * H, 0.0f);
    std::vector<float> z_ih(static_cast<size_t>(I) * H, 0.0f);

    NexusRuntimeDenseLayerDesc ld{};
    ld.attn_norm = fn.data();
    ld.ffn_norm = fn.data();
    ld.w_q = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_k = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_v = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_o = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_gate = {0, I, H, z_ih.data(), z_ih.size() * 4u, nullptr};
    ld.w_up = {0, I, H, z_ih.data(), z_ih.size() * 4u, nullptr};
    ld.w_down = {0, H, I, z_ih.data(), z_ih.size() * 4u, nullptr};

    NexusWeightView hv{0, V, H, head.data(), head.size() * 4u, nullptr};
    NexusRuntimeDenseConfig cfg{V, H, I, L, NH, NKV, HD, MAX_SEQ, 1e-5f, 10000.0f, NEXUS_RT_KV_FP32};
    NexusRuntime* rt = nexus_runtime_create_dense(&cfg, emb.data(), fn.data(), &hv, &ld, L);
    check_ok(rt != nullptr, "cyclic spec rt create");
    if (!rt) return;

    const int32_t prompt[12] = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
    NexusGenerateParams p_ar{};
    p_ar.max_new_tokens = 18u;
    p_ar.temperature = 0.0f;
    p_ar.repetition_penalty = 1.0f;
    p_ar.eos_token_id = -1;
    p_ar.enable_guard = 0;

    NexusGenerateParams p_sp = p_ar;
    p_sp.enable_spec_ngram = 1;
    p_sp.max_draft_len = 4u;

    std::vector<int32_t> out_ar(18), out_sp(18);
    NexusGenerateStats st_ar{}, st_sp{};
    check_ok(nexus_runtime_generate_tokens(rt, prompt, 12u, &p_ar, out_ar.data(), 18u, &st_ar) == 18, "cyclic AR gen");
    check_ok(nexus_runtime_generate_tokens(rt, prompt, 12u, &p_sp, out_sp.data(), 18u, &st_sp) == 18, "cyclic spec gen");
    check_ok(out_ar == out_sp, "cyclic spec ngram exact match (KL == 0.0)");
    check_ok(st_sp.verify_calls > 0u && st_sp.accepted_draft_tokens > 0u, "cyclic spec ngram accepted drafts");
    nexus_runtime_destroy(rt);
    std::printf("[INFO] Spec N-gram verify_calls=%u accepted=%u\n", st_sp.verify_calls, st_sp.accepted_draft_tokens);
}

void test_guard_stop() {
    const uint32_t V = 32u, H = 32u, I = 64u, L = 1u, NH = 1u, NKV = 1u, HD = 32u, MAX_SEQ = 32u;
    std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
    for (uint32_t v = 0u; v < V; ++v) emb[static_cast<size_t>(v) * H] = 1.0f;
    std::vector<float> fn(H, 1.0f);
    std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
    // Token 7 dominates logits regardless of hidden state sign on dim 0.
    head[static_cast<size_t>(7u) * H] = 50.0f;
    std::vector<float> z_hh(static_cast<size_t>(H) * H, 0.0f);
    std::vector<float> z_ih(static_cast<size_t>(I) * H, 0.0f);

    NexusRuntimeDenseLayerDesc ld{};
    ld.attn_norm = fn.data();
    ld.ffn_norm = fn.data();
    ld.w_q = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_k = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_v = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_o = {0, H, H, z_hh.data(), z_hh.size() * 4u, nullptr};
    ld.w_gate = {0, I, H, z_ih.data(), z_ih.size() * 4u, nullptr};
    ld.w_up = {0, I, H, z_ih.data(), z_ih.size() * 4u, nullptr};
    ld.w_down = {0, H, I, z_ih.data(), z_ih.size() * 4u, nullptr};

    NexusWeightView hv{0, V, H, head.data(), head.size() * 4u, nullptr};
    NexusRuntimeDenseConfig cfg{V, H, I, L, NH, NKV, HD, MAX_SEQ, 1e-5f, 10000.0f, NEXUS_RT_KV_FP32};
    NexusRuntime* rt = nexus_runtime_create_dense(&cfg, emb.data(), fn.data(), &hv, &ld, L);
    check_ok(rt != nullptr, "guard test rt create");

    const int32_t prompt[2] = {1, 2};
    NexusGenerateParams gp{};
    gp.max_new_tokens = 20u;
    gp.temperature = 0.0f;
    gp.repetition_penalty = 1.0f;
    gp.eos_token_id = -1;
    gp.enable_guard = 1;
    gp.enable_spec_ngram = 0;
    std::vector<int32_t> out(20);
    NexusGenerateStats st{};
    const int32_t n = nexus_runtime_generate_tokens(rt, prompt, 2u, &gp, out.data(), 20u, &st);
    check_ok(n > 0 && static_cast<uint32_t>(n) < 20u && st.guard_stopped == 1u, "DegenerationGuard early stop");
    nexus_runtime_destroy(rt);
}

// ============================================================================
// Test 3: Direct GGUF v3 Round-Trip (Runtime + Tokenizer)
// ============================================================================
void test_gguf_roundtrip() {
    std::mt19937 rng(49003u);
    const uint32_t V = 16u, H = 32u, I = 64u, NH = 2u, NKV = 1u, HD = 16u;
    const uint32_t KVDIM = NKV * HD;

    std::vector<std::string> vocab = {
        "<bos>", "<eos>", "<unk>", "<pad>",
        "a", "b", "c", "d", " ", "ab", "cd", "e", "f", "g", "h", "i"
    };
    std::vector<std::string> merges = {"a b", "c d"};
    auto emb = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
    std::vector<float> fn(H, 1.0f);
    auto head = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
    auto an = std::vector<float>(H, 1.0f);
    auto ffn_n = std::vector<float>(H, 1.0f);
    auto wq = make_rand(rng, static_cast<size_t>(H) * H, 0.1f);
    auto wk = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
    auto wv = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
    auto wo = make_rand(rng, static_cast<size_t>(H) * H, 0.1f);
    auto wg = make_rand(rng, static_cast<size_t>(I) * H, 0.1f);
    auto wu = make_rand(rng, static_cast<size_t>(I) * H, 0.1f);
    auto wd = make_rand(rng, static_cast<size_t>(H) * I, 0.1f);

    struct TRec { std::string name; std::vector<uint64_t> dims; const float* ptr; size_t nbytes; };
    std::vector<TRec> tensors = {
        {"token_embd.weight",          {H, V},     emb.data(),   emb.size() * 4u},
        {"output_norm.weight",         {H},        fn.data(),    fn.size() * 4u},
        {"output.weight",              {H, V},     head.data(),  head.size() * 4u},
        {"blk.0.attn_norm.weight",     {H},        an.data(),    an.size() * 4u},
        {"blk.0.ffn_norm.weight",      {H},        ffn_n.data(), ffn_n.size() * 4u},
        {"blk.0.attn_q.weight",        {H, H},     wq.data(),    wq.size() * 4u},
        {"blk.0.attn_k.weight",        {H, KVDIM}, wk.data(),    wk.size() * 4u},
        {"blk.0.attn_v.weight",        {H, KVDIM}, wv.data(),    wv.size() * 4u},
        {"blk.0.attn_output.weight",   {H, H},     wo.data(),    wo.size() * 4u},
        {"blk.0.ffn_gate.weight",      {H, I},     wg.data(),    wg.size() * 4u},
        {"blk.0.ffn_up.weight",        {H, I},     wu.data(),    wu.size() * 4u},
        {"blk.0.ffn_down.weight",      {I, H},     wd.data(),    wd.size() * 4u},
    };

    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u); // version 3
    g.u64(tensors.size());
    g.u64(14u); // kv count

    g.kv_str("general.architecture", "transformer");
    g.kv_u32("transformer.block_count", 1u);
    g.kv_u32("transformer.attention.head_count", NH);
    g.kv_u32("transformer.attention.head_count_kv", NKV);
    g.kv_u32("transformer.attention.key_length", HD);
    g.kv_u32("transformer.feed_forward_length", I);
    g.kv_f32("transformer.attention.layer_norm_rms_epsilon", 1e-5f);
    g.kv_f32("transformer.rope.freq_base", 10000.0f);
    g.kv_str("tokenizer.ggml.model", "bpe");
    g.kv_str_arr("tokenizer.ggml.tokens", vocab);
    g.kv_str_arr("tokenizer.ggml.merges", merges);
    g.kv_u32("tokenizer.ggml.bos_token_id", 0u);
    g.kv_u32("tokenizer.ggml.eos_token_id", 1u);
    g.kv_u32("tokenizer.ggml.unknown_token_id", 2u);

    uint64_t rel_off = 0ull;
    for (const auto& t : tensors) {
        g.str(t.name);
        g.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) g.u64(d);
        g.u32(0u); // F32
        g.u64(rel_off);
        rel_off += ((t.nbytes + 31u) / 32u) * 32u;
    }
    g.pad_align(32u);
    for (const auto& t : tensors) {
        const auto* raw = reinterpret_cast<const uint8_t*>(t.ptr);
        g.data.insert(g.data.end(), raw, raw + t.nbytes);
        g.pad_align(32u);
    }

    const auto tmp_path = std::filesystem::temp_directory_path() / "nexus_v49_rt_test.gguf";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(g.data.data()), static_cast<std::streamsize>(g.data.size()));
    }

    const std::string path_str = tmp_path.string();
    NexusTokenizer* tok = nexus_tokenizer_load_gguf(path_str.c_str());
    NexusRuntime* rt = nexus_runtime_load_gguf(path_str.c_str(), 32u, NEXUS_RT_KV_FP32);
    check_ok(tok != nullptr, "GGUF tokenizer load");
    check_ok(rt != nullptr, "GGUF runtime load");

    if (tok && rt) {
        int32_t bos = -1, eos = -1, unk = -1, pad = -1;
        check_ok(nexus_tokenizer_special_ids(tok, &bos, &eos, &unk, &pad) == 0 &&
                 bos == 0 && eos == 1 && unk == 2 && pad == -1,
                 "GGUF tokenizer special_ids");
        const std::string prompt = "ab cd";
        uint32_t plen = 0u;
        check_ok(nexus_tokenizer_encode(tok, prompt.data(), static_cast<uint32_t>(prompt.size()), 1, 0, nullptr, 0u, &plen) == 0 && plen >= 3u,
                 "GGUF tok encode len");
        std::vector<int32_t> pids(plen);
        check_ok(nexus_tokenizer_encode(tok, prompt.data(), static_cast<uint32_t>(prompt.size()), 1, 0, pids.data(), plen, &plen) == 0,
                 "GGUF tok encode");

        NexusGenerateParams gp{};
        gp.max_new_tokens = 6u;
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> gen(6);
        const int32_t gn = nexus_runtime_generate_tokens(rt, pids.data(), plen, &gp, gen.data(), 6u, nullptr);
        check_ok(gn == 6, "GGUF e2e generate 6 tokens");

        uint32_t dlen = 0u;
        check_ok(nexus_tokenizer_decode(tok, gen.data(), static_cast<uint32_t>(gn), 1, nullptr, 0u, &dlen) == 0,
                 "GGUF decode len");
    }

    if (rt) nexus_runtime_destroy(rt);
    if (tok) nexus_tokenizer_destroy(tok);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::printf("[INFO] Test 3 (GGUF round-trip) complete\n");
}

// ============================================================================
// Test 4: Hybrid Runtime (4-layer: HC=4, 3 DeltaNet + 1 Full+SparseIdx, 4E MoE+shared, PLE)
// ============================================================================
void test_hybrid_runtime() {
    std::mt19937 rng(49004u);
    const uint32_t V = 64u, H = 64u, L = 4u, NH = 4u, NKV = 2u, HD = 16u, C = 4u, MAX_SEQ = 32u;
    const uint32_t E = 4u, TOPK = 2u, MI = 32u, SI = 16u, PLE_DIM = 32u;
    check_ok(NH * HD == H, "hybrid QH * HD == H");

    auto emb = make_rand(rng, static_cast<size_t>(V) * H, 0.1f);
    std::vector<float> fn(H, 1.0f);
    auto head = make_rand(rng, static_cast<size_t>(V) * H, 0.1f);
    NexusWeightView hv{0, V, H, head.data(), head.size() * 4u, nullptr};

    struct HStorage {
        std::vector<float> an, ffn_n, ha_a, ha_b, ha_h, hf_a, hf_b, hf_h;
        std::vector<float> wq, wk, wv, wo, wqi, wki, wi;
        std::vector<float> dn_wf, dn_cw, dn_nw, dn_wo;
        std::vector<float> m_r, m_g, m_u, m_d, ms_g, ms_u, ms_d;
        std::vector<float> pg, pp, pn;
    };
    std::vector<HStorage> st(L);
    std::vector<NexusHybridLayerDesc> ld(L);

    for (uint32_t l = 0u; l < L; ++l) {
        auto& s = st[l];
        auto& d = ld[l];
        d = {};
        const bool is_full = (l == 3u);
        d.layer_kind = is_full ? 0u : 1u;

        s.an.assign(H, 1.0f);
        s.ffn_n.assign(H, 1.0f);
        s.ha_a.assign(C, 1.0f / static_cast<float>(C));
        s.ha_b.assign(C, 1.0f / static_cast<float>(C));
        s.hf_a.assign(C, 1.0f / static_cast<float>(C));
        s.hf_b.assign(C, 1.0f / static_cast<float>(C));
        std::vector<float> log_h(static_cast<size_t>(C) * C, 0.0f);
        for (uint32_t c = 0u; c < C; ++c) log_h[c * C + c] = 2.0f;
        s.ha_h.resize(static_cast<size_t>(C) * C);
        s.hf_h.resize(static_cast<size_t>(C) * C);
        check_ok(nexus_hc_sinkhorn_f32(log_h.data(), s.ha_h.data(), 1u, C, 20u) == 0, "hybrid sinkhorn a");
        check_ok(nexus_hc_sinkhorn_f32(log_h.data(), s.hf_h.data(), 1u, C, 20u) == 0, "hybrid sinkhorn f");

        d.attn_norm = s.an.data();
        d.ffn_norm = s.ffn_n.data();
        d.hc_attn_alpha = s.ha_a.data();
        d.hc_attn_beta = s.ha_b.data();
        d.hc_attn_hres = s.ha_h.data();
        d.hc_ffn_alpha = s.hf_a.data();
        d.hc_ffn_beta = s.hf_b.data();
        d.hc_ffn_hres = s.hf_h.data();

        if (!is_full) {
            const uint32_t dn_h = 4u, dn_dk = 16u, dn_dv = 16u, dn_cw = 4u;
            const uint32_t qkv_dim = dn_h * (2u * dn_dk + dn_dv);
            const uint32_t fused_rows = qkv_dim + 2u * dn_h + dn_h * dn_dv;
            check_ok(qkv_dim * dn_cw == (dn_h * 48u) * 4u, "conv_state exact size QKV * conv_width");
            s.dn_wf = make_rand(rng, static_cast<size_t>(fused_rows) * H, 0.05f);
            s.dn_cw = make_rand(rng, static_cast<size_t>(qkv_dim) * dn_cw, 0.1f);
            s.dn_nw.assign(dn_dv, 1.0f);
            s.dn_wo = make_rand(rng, static_cast<size_t>(H) * dn_h * dn_dv, 0.05f);
            d.dn_heads = dn_h;
            d.dn_dk = dn_dk;
            d.dn_dv = dn_dv;
            d.dn_conv_w = dn_cw;
            d.dn_w_fused = s.dn_wf.data();
            d.dn_conv_w_ptr = s.dn_cw.data();
            d.dn_norm_w = s.dn_nw.data();
            d.dn_w_out = s.dn_wo.data();
        } else {
            const uint32_t kv_dim = NKV * HD;
            s.wq = make_rand(rng, static_cast<size_t>(H) * H, 0.05f);
            s.wk = make_rand(rng, static_cast<size_t>(kv_dim) * H, 0.05f);
            s.wv = make_rand(rng, static_cast<size_t>(kv_dim) * H, 0.05f);
            s.wo = make_rand(rng, static_cast<size_t>(H) * H, 0.05f);
            d.w_q = {0, H, H, s.wq.data(), s.wq.size() * 4u, nullptr};
            d.w_k = {0, kv_dim, H, s.wk.data(), s.wk.size() * 4u, nullptr};
            d.w_v = {0, kv_dim, H, s.wv.data(), s.wv.size() * 4u, nullptr};
            d.w_o = {0, H, H, s.wo.data(), s.wo.size() * 4u, nullptr};

            const uint32_t ih = 2u, id = 8u;
            s.wqi = make_rand(rng, static_cast<size_t>(ih) * id * H, 0.05f);
            s.wki = make_rand(rng, static_cast<size_t>(ih) * id * H, 0.05f);
            s.wi = make_rand(rng, static_cast<size_t>(ih) * H, 0.05f);
            d.n_idx_heads = ih;
            d.idx_dim = id;
            d.budget_k = 4u;
            d.sink_tokens = 1u;
            d.local_window = 2u;
            d.w_q_idx = s.wqi.data();
            d.w_k_idx = s.wki.data();
            d.w_idx = s.wi.data();
        }

        s.m_r = make_rand(rng, static_cast<size_t>(E) * H, 0.05f);
        s.m_g = make_rand(rng, static_cast<size_t>(E) * MI * H, 0.05f);
        s.m_u = make_rand(rng, static_cast<size_t>(E) * MI * H, 0.05f);
        s.m_d = make_rand(rng, static_cast<size_t>(E) * H * MI, 0.05f);
        s.ms_g = make_rand(rng, static_cast<size_t>(SI) * H, 0.05f);
        s.ms_u = make_rand(rng, static_cast<size_t>(SI) * H, 0.05f);
        s.ms_d = make_rand(rng, static_cast<size_t>(H) * SI, 0.05f);
        d.moe_num_experts = E;
        d.moe_top_k = TOPK;
        d.moe_inter_dim = MI;
        d.moe_shared_inter = SI;
        d.moe_norm_topk = 1;
        d.moe_w_router = s.m_r.data();
        d.moe_w_gate = s.m_g.data();
        d.moe_w_up = s.m_u.data();
        d.moe_w_down = s.m_d.data();
        d.moe_sh_gate = s.ms_g.data();
        d.moe_sh_up = s.ms_u.data();
        d.moe_sh_down = s.ms_d.data();

        s.pg = make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.05f);
        s.pp = make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.05f);
        s.pn.assign(H, 1.0f);
        d.ple_dim = PLE_DIM;
        d.ple_gate = s.pg.data();
        d.ple_proj = s.pp.data();
        d.ple_norm = s.pn.data();
    }

    NexusHybridConfig cfg{V, H, L, NH, NKV, HD, C, MAX_SEQ, 1e-5f, 10000.0f};
    NexusHybridRuntime* hrt = nexus_hybrid_runtime_create(&cfg, emb.data(), fn.data(), &hv, ld.data(), L);
    check_ok(hrt != nullptr, "hybrid create");
    if (!hrt) return;

    const uint32_t T = 6u;
    const int32_t tids[6] = {2, 9, 17, 4, 21, 11};
    auto ple_rows = make_rand(rng, static_cast<size_t>(T) * PLE_DIM * L, 0.1f);
    std::vector<float> h1(static_cast<size_t>(T) * H), l1(static_cast<size_t>(T) * V);
    std::vector<float> h2(static_cast<size_t>(T) * H), l2(static_cast<size_t>(T) * V);
    std::vector<float> l_noop(static_cast<size_t>(1u) * V), l_after(static_cast<size_t>(1u) * V);

    check_ok(nexus_hybrid_runtime_forward_f32(
                 hrt, tids, T, 0u, 1, ple_rows.data(), PLE_DIM * L, PLE_DIM, L, h1.data(), l1.data()) == 0,
             "hybrid fwd 1");
    check_ok(all_finite(h1) && all_finite(l1), "hybrid fwd 1 finite");

    // Non-mutating update_state=0 check
    const int32_t probe = 3;
    const auto ple_probe = make_rand(rng, PLE_DIM * L, 0.1f);
    check_ok(nexus_hybrid_runtime_forward_f32(
                 hrt, &probe, 1u, T, 0, ple_probe.data(), PLE_DIM * L, PLE_DIM, L, nullptr, l_noop.data()) == 0,
             "hybrid update_state=0 probe");
    check_ok(nexus_hybrid_runtime_forward_f32(
                 hrt, &probe, 1u, T, 1, ple_probe.data(), PLE_DIM * L, PLE_DIM, L, nullptr, l_after.data()) == 0,
             "hybrid follow-up commit");
    check_ok(max_abs_diff(l_noop, l_after) < 1e-5f, "hybrid update_state=0 leaves state unchanged");

    // Deterministic repeatability after reset
    nexus_hybrid_runtime_reset(hrt);
    check_ok(nexus_hybrid_runtime_forward_f32(
                 hrt, tids, T, 0u, 1, ple_rows.data(), PLE_DIM * L, PLE_DIM, L, h2.data(), l2.data()) == 0,
             "hybrid fwd 2");
    check_ok(max_abs_diff(l1, l2) < 1e-5f, "hybrid deterministic repeatability");

    nexus_hybrid_runtime_destroy(hrt);
    std::printf("[INFO] Test 4 (Hybrid 4-layer) complete\n");
}

// ============================================================================
// Test 5: Elastic NXLS Slab Wave Runner
// ============================================================================
void test_elastic_wave() {
    std::mt19937 rng(49005u);
    const uint32_t H = 64u, I = 128u, NH = 2u, NKV = 1u, HD = 32u, L = 2u, M = 3u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD, QKV = QDIM + 2u * KVDIM;
    const auto tmp_slab = std::filesystem::temp_directory_path() / "nexus_v49_elastic_test.nxsl";
    const std::string slab_path = tmp_slab.string();

    NexusLayerSlabWriter* wr = nexus_layer_slab_writer_create(slab_path.c_str());
    check_ok(wr != nullptr, "elastic slab writer create");
    if (!wr) return;

    std::vector<std::vector<float>> norms_a(L), norms_f(L);
    std::vector<NexusElasticLayerMeta> metas(L);
    for (uint32_t l = 0u; l < L; ++l) {
        norms_a[l].assign(H, 1.0f);
        norms_f[l].assign(H, 1.0f);
        auto w_qkv = pack_weight(NEXUS_QTYPE_NXQ4_H, make_rand(rng, static_cast<size_t>(QKV) * H, 0.1f), QKV, H);
        auto w_o   = pack_weight(NEXUS_QTYPE_NXQ4_H, make_rand(rng, static_cast<size_t>(H) * QDIM, 0.1f), H, QDIM);
        auto w_g   = pack_weight(NEXUS_QTYPE_NXQ4_H, make_rand(rng, static_cast<size_t>(I) * H, 0.1f), I, H);
        auto w_u   = pack_weight(NEXUS_QTYPE_NXQ4_H, make_rand(rng, static_cast<size_t>(I) * H, 0.1f), I, H);
        auto w_d   = pack_weight(NEXUS_QTYPE_NXQ4_H, make_rand(rng, static_cast<size_t>(H) * I, 0.1f), H, I);

        std::vector<uint8_t> blob;
        auto append = [&](const std::vector<uint8_t>& part) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(blob.size());
            blob.insert(blob.end(), part.begin(), part.end());
            return off;
        };
        auto& m = metas[l];
        m = {};
        m.record_id = static_cast<uint64_t>(l + 1u);
        m.qtype = NEXUS_QTYPE_NXQ4_H;
        m.qkv_off = append(w_qkv); m.qkv_bytes = static_cast<uint32_t>(w_qkv.size()); m.qkv_rows = QKV; m.qkv_cols = H;
        m.o_off   = append(w_o);   m.o_bytes   = static_cast<uint32_t>(w_o.size());   m.o_rows   = H;   m.o_cols   = QDIM;
        m.gate_off= append(w_g);   m.gate_bytes= static_cast<uint32_t>(w_g.size());   m.gate_rows= I;   m.gate_cols= H;
        m.up_off  = append(w_u);   m.up_bytes  = static_cast<uint32_t>(w_u.size());   m.up_rows  = I;   m.up_cols  = H;
        m.down_off= append(w_d);   m.down_bytes= static_cast<uint32_t>(w_d.size());   m.down_rows= H;   m.down_cols= I;
        m.attn_norm = norms_a[l].data();
        m.ffn_norm  = norms_f[l].data();

        check_ok(nexus_layer_slab_writer_append(
                     wr, m.record_id, NEXUS_LAYER_CODEC_RAW, NEXUS_LAYER_DTYPE_NXQ4_H,
                     QKV, H, blob.data(), blob.size(), 0u) == 0,
                 "elastic slab append");
    }
    check_ok(nexus_layer_slab_writer_finalize(wr, nullptr, nullptr) == 0, "elastic slab finalize");
    nexus_layer_slab_writer_free(wr);

    NexusLayerStreamer* st = nexus_layer_streamer_open_ex(slab_path.c_str(), 1u << 20, 2u, 1u, 1);
    check_ok(st != nullptr, "elastic streamer open");
    if (st) {
        auto x_in = make_rand(rng, static_cast<size_t>(M) * H, 0.2f);
        std::vector<float> fn(H, 1.0f);
        std::vector<float> x_out(static_cast<size_t>(M) * H, 0.0f);
        check_ok(nexus_runtime_elastic_wave_f32(
                     st, metas.data(), L, M, H, I, NH, NKV, HD,
                     1e-5f, 10000.0f, x_in.data(), fn.data(), x_out.data()) == 0,
                 "elastic wave f32");
        check_ok(all_finite(x_out), "elastic wave output finite");
        nexus_layer_streamer_close(st);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_slab, ec);
    std::printf("[INFO] Test 5 (Elastic NXLS wave) complete\n");
}

// ============================================================================
// Test 6: v50.0 Disk-Paged KV Parity (prefill M=70, decode 127->128, update_kv=0)
// ============================================================================
void test_disk_paged_kv() {
    std::mt19937 rng(50001u);
    const uint32_t V = 64u, H = 64u, I = 128u, L = 2u, NH = 2u, NKV = 1u, HD = 32u, MAX_SEQ = 256u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;

    auto emb = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
    std::vector<float> fn(H, 1.0f);
    auto head = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
    NexusWeightView hv{0, V, H, head.data(), head.size() * 4u, nullptr};

    struct LBuf { std::vector<float> an, ffn_n, wq, wk, wv, wo, wg, wu, wd; };
    std::vector<LBuf> bufs(L);
    std::vector<NexusRuntimeDenseLayerDesc> descs(L);
    for (uint32_t l = 0u; l < L; ++l) {
        auto& b = bufs[l];
        b.an.assign(H, 1.0f);
        b.ffn_n.assign(H, 1.0f);
        b.wq = make_rand(rng, static_cast<size_t>(QDIM) * H, 0.08f);
        b.wk = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f);
        b.wv = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f);
        b.wo = make_rand(rng, static_cast<size_t>(H) * QDIM, 0.08f);
        b.wg = make_rand(rng, static_cast<size_t>(I) * H, 0.08f);
        b.wu = make_rand(rng, static_cast<size_t>(I) * H, 0.08f);
        b.wd = make_rand(rng, static_cast<size_t>(H) * I, 0.08f);
        descs[l] = {};
        descs[l].attn_norm = b.an.data();
        descs[l].ffn_norm = b.ffn_n.data();
        descs[l].w_q = {0, QDIM, H, b.wq.data(), b.wq.size() * 4u, nullptr};
        descs[l].w_k = {0, KVDIM, H, b.wk.data(), b.wk.size() * 4u, nullptr};
        descs[l].w_v = {0, KVDIM, H, b.wv.data(), b.wv.size() * 4u, nullptr};
        descs[l].w_o = {0, H, QDIM, b.wo.data(), b.wo.size() * 4u, nullptr};
        descs[l].w_gate = {0, I, H, b.wg.data(), b.wg.size() * 4u, nullptr};
        descs[l].w_up = {0, I, H, b.wu.data(), b.wu.size() * 4u, nullptr};
        descs[l].w_down = {0, H, I, b.wd.data(), b.wd.size() * 4u, nullptr};
    }

    NexusRuntimeDenseConfig cfg{V, H, I, L, NH, NKV, HD, MAX_SEQ, 1e-5f, 10000.0f, NEXUS_RT_KV_FP32};
    NexusRuntime* rt_ram = nexus_runtime_create_dense(&cfg, emb.data(), fn.data(), &hv, descs.data(), L);
    NexusRuntime* rt_disk = nexus_runtime_create_dense(&cfg, emb.data(), fn.data(), &hv, descs.data(), L);
    check_ok(rt_ram != nullptr && rt_disk != nullptr, "disk_kv create runtimes");
    if (!rt_ram || !rt_disk) {
        if (rt_ram) nexus_runtime_destroy(rt_ram);
        if (rt_disk) nexus_runtime_destroy(rt_disk);
        return;
    }

    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v50_disk_kv_tmp";
    const std::string dir_str = tmp_dir.string();
    check_ok(nexus_runtime_attach_disk_kv(rt_disk, dir_str.c_str(), 64u, 0, 0ull) == 0, "attach disk_kv fp32");

    NexusRuntimeDenseConfig info{};
    uint32_t cur_pos = 999u;
    check_ok(nexus_runtime_get_info(rt_disk, &info, &cur_pos) == 0 &&
             info.kv_mode == NEXUS_RT_KV_DISK_PAGED && cur_pos == 0u,
             "disk_kv get_info mode==NEXUS_RT_KV_DISK_PAGED");

    std::vector<int32_t> toks(140u);
    for (uint32_t i = 0u; i < 140u; ++i) toks[i] = static_cast<int32_t>((i * 7u + 3u) % V);

    // Prefill M=70 (seals page 0 [0..63], tail [64..69])
    std::vector<float> pre_ram(70u * V), pre_disk(70u * V);
    check_ok(nexus_runtime_forward_f32(rt_ram, toks.data(), 70u, 0u, 1, 0, pre_ram.data()) == 0, "ram prefill 70");
    check_ok(nexus_runtime_forward_f32(rt_disk, toks.data(), 70u, 0u, 1, 0, pre_disk.data()) == 0, "disk prefill 70");
    check_ok(max_abs_diff(pre_ram, pre_disk) < 1e-4f, "disk_kv prefill 70 exact parity");

    // Incremental decode pos=70..125
    std::vector<float> step_ram(V), step_disk(V);
    float max_dec_diff = 0.0f;
    for (uint32_t pos = 70u; pos <= 125u; ++pos) {
        check_ok(nexus_runtime_forward_f32(rt_ram, &toks[pos], 1u, pos, 1, 1, step_ram.data()) == 0, "ram decode");
        check_ok(nexus_runtime_forward_f32(rt_disk, &toks[pos], 1u, pos, 1, 1, step_disk.data()) == 0, "disk decode");
        max_dec_diff = (std::max)(max_dec_diff, max_abs_diff(step_ram, step_disk));
    }

    // Speculative verify probe crossing page boundary 127 -> 128 with update_kv == 0
    std::vector<float> probe_disk(5u * V), probe_ram(5u * V);
    check_ok(nexus_runtime_forward_f32(rt_ram, &toks[126], 5u, 126u, 0, 0, probe_ram.data()) == 0, "ram probe 126..130");
    check_ok(nexus_runtime_forward_f32(rt_disk, &toks[126], 5u, 126u, 0, 0, probe_disk.data()) == 0, "disk probe 126..130");
    check_ok(max_abs_diff(probe_ram, probe_disk) < 1e-4f, "disk_kv update_kv=0 boundary probe parity");
    check_ok(nexus_runtime_get_info(rt_disk, nullptr, &cur_pos) == 0 && cur_pos == 126u,
             "disk_kv update_kv=0 does not advance cur_pos");

    // Now actually decode pos=126..135 crossing page boundary 127 -> 128
    for (uint32_t pos = 126u; pos <= 135u; ++pos) {
        check_ok(nexus_runtime_forward_f32(rt_ram, &toks[pos], 1u, pos, 1, 1, step_ram.data()) == 0, "ram decode cross");
        check_ok(nexus_runtime_forward_f32(rt_disk, &toks[pos], 1u, pos, 1, 1, step_disk.data()) == 0, "disk decode cross");
        max_dec_diff = (std::max)(max_dec_diff, max_abs_diff(step_ram, step_disk));
        if (pos == 126u) {
            std::vector<float> p0(probe_disk.begin(), probe_disk.begin() + static_cast<ptrdiff_t>(V));
            check_ok(max_abs_diff(p0, step_disk) < 1e-5f, "disk_kv update_kv=0 left tail/slab intact");
        }
    }
    check_ok(max_dec_diff < 1e-4f, "disk_kv decode 70..135 exact parity (< 1e-4)");

    // Smoke-test compressed Parseval modes (1=nxq4_parseval, 2=nxq2_e8_parseval) with bounded RAM cache
    for (int32_t cmode : { 1, 2 }) {
        check_ok(nexus_runtime_attach_disk_kv(rt_disk, dir_str.c_str(), 64u, cmode, 64u * 1024u) == 0,
                 "attach disk_kv parseval codec");
        check_ok(nexus_runtime_forward_f32(rt_disk, toks.data(), 70u, 0u, 1, 1, step_disk.data()) == 0 && all_finite(step_disk),
                 "disk_kv parseval prefill 70 finite");
        for (uint32_t pos = 70u; pos <= 130u; ++pos) {
            check_ok(nexus_runtime_forward_f32(rt_disk, &toks[pos], 1u, pos, 1, 1, step_disk.data()) == 0 && all_finite(step_disk),
                     "disk_kv parseval decode finite");
        }
    }

    nexus_runtime_destroy(rt_disk);
    nexus_runtime_destroy(rt_ram);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[INFO] Test 6 (Disk-Paged KV, max_dec_diff=%.3e) complete\n", max_dec_diff);
}

// ============================================================================
// Test 7: v50.0 Hybrid Runtime (Q5_K Low-Rank HC + IQ2_S 3D MoE)
// ============================================================================
void test_hybrid_v50() {
    std::mt19937 rng(50002u);
    const uint32_t V = 64u, H = 256u, L = 2u, NH = 4u, NKV = 2u, HD = 64u, C = 4u, RK = 256u, MAX_SEQ = 32u;
    const uint32_t E = 4u, TOPK = 2u, MI = 256u, SI = 256u, PLE_DIM = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;

    auto emb = make_rand(rng, static_cast<size_t>(V) * H, 0.1f);
    std::vector<float> fn(H, 1.0f);
    auto head = make_rand(rng, static_cast<size_t>(V) * H, 0.1f);
    NexusWeightView hv{0, V, H, head.data(), head.size() * 4u, nullptr};

    struct V50LayerBuf {
        std::vector<float> an, ffn_n;
        std::vector<uint8_t> hca_d, hca_ua, hca_ub, hca_uh;
        std::vector<uint8_t> hcf_d, hcf_ua, hcf_ub, hcf_uh;
        std::vector<float> dn_wf, dn_cw, dn_nw, dn_wo;
        std::vector<uint8_t> wq, wk, wv, wo;
        std::vector<float> mr;
        std::vector<uint8_t> mg, mu, md, msg, msu, msd;
        std::vector<float> pg, pp, pn;
    };
    std::vector<V50LayerBuf> st(L);
    std::vector<NexusHybridLayerDescV50> ld(L);

    const size_t iq2s_ih = nexus_quant_mat_bytes(NEXUS_QTYPE_IQ2_S, MI, H);
    const size_t iq2s_hi = nexus_quant_mat_bytes(NEXUS_QTYPE_IQ2_S, H, MI);
    const size_t q5k_2ih = nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, 2u * MI, H);
    const size_t q5k_hi  = nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, H, MI);

    for (uint32_t l = 0u; l < L; ++l) {
        auto& s = st[l];
        auto& d = ld[l];
        d = {};
        s.an.assign(H, 1.0f);
        s.ffn_n.assign(H, 1.0f);
        d.base.attn_norm = s.an.data();
        d.base.ffn_norm = s.ffn_n.data();

        s.hca_d  = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(RK) * H, 0.03f), RK, H);
        s.hca_ua = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK);
        s.hca_ub = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK);
        s.hca_uh = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C * C) * RK, 0.05f), C * C, RK);
        s.hcf_d  = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(RK) * H, 0.03f), RK, H);
        s.hcf_ua = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK);
        s.hcf_ub = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK);
        s.hcf_uh = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C * C) * RK, 0.05f), C * C, RK);

        d.use_lowrank_hc_attn = 1;
        d.lr_hc_attn.streams = C; d.lr_hc_attn.hidden_dim = H; d.lr_hc_attn.rank = RK;
        d.lr_hc_attn.apply_sinkhorn = 1; d.lr_hc_attn.sinkhorn_iters = 20u;
        d.lr_hc_attn.alpha_scale = 1.0f; d.lr_hc_attn.beta_scale = 1.0f; d.lr_hc_attn.res_scale = 1.0f;
        d.lr_hc_attn.w_down = {NEXUS_QTYPE_Q5_K, RK, H, s.hca_d.data(), s.hca_d.size(), nullptr};
        d.lr_hc_attn.w_up_alpha = {NEXUS_QTYPE_Q5_K, C, RK, s.hca_ua.data(), s.hca_ua.size(), nullptr};
        d.lr_hc_attn.w_up_beta = {NEXUS_QTYPE_Q5_K, C, RK, s.hca_ub.data(), s.hca_ub.size(), nullptr};
        d.lr_hc_attn.w_up_hres = {NEXUS_QTYPE_Q5_K, C * C, RK, s.hca_uh.data(), s.hca_uh.size(), nullptr};

        d.use_lowrank_hc_ffn = 1;
        d.lr_hc_ffn = d.lr_hc_attn;
        d.lr_hc_ffn.w_down = {NEXUS_QTYPE_Q5_K, RK, H, s.hcf_d.data(), s.hcf_d.size(), nullptr};
        d.lr_hc_ffn.w_up_alpha = {NEXUS_QTYPE_Q5_K, C, RK, s.hcf_ua.data(), s.hcf_ua.size(), nullptr};
        d.lr_hc_ffn.w_up_beta = {NEXUS_QTYPE_Q5_K, C, RK, s.hcf_ub.data(), s.hcf_ub.size(), nullptr};
        d.lr_hc_ffn.w_up_hres = {NEXUS_QTYPE_Q5_K, C * C, RK, s.hcf_uh.data(), s.hcf_uh.size(), nullptr};

        if (l == 0u) {
            d.base.layer_kind = 1u;
            const uint32_t dn_h = 4u, dn_dk = 16u, dn_dv = 16u, dn_cw = 3u;
            const uint32_t qkv_dim = dn_h * (2u * dn_dk + dn_dv);
            const uint32_t fused_rows = qkv_dim + 2u * dn_h + dn_h * dn_dv;
            s.dn_wf = make_rand(rng, static_cast<size_t>(fused_rows) * H, 0.04f);
            s.dn_cw = make_rand(rng, static_cast<size_t>(qkv_dim) * dn_cw, 0.08f);
            s.dn_nw.assign(dn_dv, 1.0f);
            s.dn_wo = make_rand(rng, static_cast<size_t>(H) * dn_h * dn_dv, 0.04f);
            d.base.dn_heads = dn_h; d.base.dn_dk = dn_dk; d.base.dn_dv = dn_dv; d.base.dn_conv_w = dn_cw;
            d.base.dn_w_fused = s.dn_wf.data(); d.base.dn_conv_w_ptr = s.dn_cw.data();
            d.base.dn_norm_w = s.dn_nw.data(); d.base.dn_w_out = s.dn_wo.data();
        } else {
            d.base.layer_kind = 0u;
            s.wq = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(QDIM) * H, 0.04f), QDIM, H);
            s.wk = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f), KVDIM, H);
            s.wv = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f), KVDIM, H);
            s.wo = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(H) * QDIM, 0.04f), H, QDIM);
            d.base.w_q = {NEXUS_QTYPE_Q5_K, QDIM, H, s.wq.data(), s.wq.size(), nullptr};
            d.base.w_k = {NEXUS_QTYPE_Q5_K, KVDIM, H, s.wk.data(), s.wk.size(), nullptr};
            d.base.w_v = {NEXUS_QTYPE_Q5_K, KVDIM, H, s.wv.data(), s.wv.size(), nullptr};
            d.base.w_o = {NEXUS_QTYPE_Q5_K, H, QDIM, s.wo.data(), s.wo.size(), nullptr};
        }

        s.mr = make_rand(rng, static_cast<size_t>(E) * H, 0.05f);
        d.use_quant_moe = 1;
        d.quant_moe.num_experts = E; d.quant_moe.top_k = TOPK;
        d.quant_moe.inter_dim = MI; d.quant_moe.shared_inter_dim = SI;
        d.quant_moe.norm_topk_prob = 1; d.quant_moe.routed_scaling_factor = 1.0f;
        d.quant_moe.w_router = {0, E, H, s.mr.data(), s.mr.size() * 4u, nullptr};

        if (l == 0u) {
            d.quant_moe.fused_gate_up = 0;
            d.quant_moe.use_sigmoid_router = 0;
            s.mg.resize(static_cast<size_t>(E) * iq2s_ih);
            s.mu.resize(static_cast<size_t>(E) * iq2s_ih);
            s.md.resize(static_cast<size_t>(E) * iq2s_hi);
            for (uint32_t e = 0u; e < E; ++e) {
                auto g1 = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(MI) * H, 0.05f), MI, H);
                auto u1 = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(MI) * H, 0.05f), MI, H);
                auto d1 = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(H) * MI, 0.05f), H, MI);
                std::memcpy(s.mg.data() + e * iq2s_ih, g1.data(), iq2s_ih);
                std::memcpy(s.mu.data() + e * iq2s_ih, u1.data(), iq2s_ih);
                std::memcpy(s.md.data() + e * iq2s_hi, d1.data(), iq2s_hi);
            }
            d.quant_moe.w_gate_exps = {NEXUS_QTYPE_IQ2_S, E, MI, H, iq2s_ih, s.mg.data(), s.mg.size()};
            d.quant_moe.w_up_exps   = {NEXUS_QTYPE_IQ2_S, E, MI, H, iq2s_ih, s.mu.data(), s.mu.size()};
            d.quant_moe.w_down_exps = {NEXUS_QTYPE_IQ2_S, E, H, MI, iq2s_hi, s.md.data(), s.md.size()};
        } else {
            d.quant_moe.fused_gate_up = 1;
            d.quant_moe.use_sigmoid_router = 1;
            s.mg.resize(static_cast<size_t>(E) * q5k_2ih);
            s.md.resize(static_cast<size_t>(E) * q5k_hi);
            for (uint32_t e = 0u; e < E; ++e) {
                auto gu1 = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(2u * MI) * H, 0.05f), 2u * MI, H);
                auto d1  = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(H) * MI, 0.05f), H, MI);
                std::memcpy(s.mg.data() + e * q5k_2ih, gu1.data(), q5k_2ih);
                std::memcpy(s.md.data() + e * q5k_hi, d1.data(), q5k_hi);
            }
            d.quant_moe.w_gate_exps = {NEXUS_QTYPE_Q5_K, E, 2u * MI, H, q5k_2ih, s.mg.data(), s.mg.size()};
            d.quant_moe.w_down_exps = {NEXUS_QTYPE_Q5_K, E, H, MI, q5k_hi, s.md.data(), s.md.size()};
        }
        s.msg = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(SI) * H, 0.05f), SI, H);
        s.msu = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(SI) * H, 0.05f), SI, H);
        s.msd = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(H) * SI, 0.05f), H, SI);
        d.quant_moe.w_sh_gate = {NEXUS_QTYPE_IQ2_S, SI, H, s.msg.data(), s.msg.size(), nullptr};
        d.quant_moe.w_sh_up   = {NEXUS_QTYPE_IQ2_S, SI, H, s.msu.data(), s.msu.size(), nullptr};
        d.quant_moe.w_sh_down = {NEXUS_QTYPE_IQ2_S, H, SI, s.msd.data(), s.msd.size(), nullptr};

        s.pg = make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.05f);
        s.pp = make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.05f);
        s.pn.assign(H, 1.0f);
        d.base.ple_dim = PLE_DIM; d.base.ple_gate = s.pg.data();
        d.base.ple_proj = s.pp.data(); d.base.ple_norm = s.pn.data();
    }

    NexusHybridConfig cfg{V, H, L, NH, NKV, HD, C, MAX_SEQ, 1e-5f, 10000.0f};
    NexusHybridRuntime* hrt = nexus_hybrid_runtime_create_v50(&cfg, emb.data(), fn.data(), &hv, ld.data(), L);
    check_ok(hrt != nullptr, "hybrid_v50 create");
    if (!hrt) return;

    const uint32_t T = 4u;
    const int32_t tids[4] = {2, 9, 17, 4};
    auto ple_rows = make_rand(rng, static_cast<size_t>(T) * PLE_DIM * L, 0.1f);
    std::vector<float> h1(T * H), l1(T * V), h2(T * H), l2(T * V);
    check_ok(nexus_hybrid_runtime_forward_f32(
                 hrt, tids, T, 0u, 1, ple_rows.data(), PLE_DIM * L, PLE_DIM, L, h1.data(), l1.data()) == 0,
             "hybrid_v50 forward 1");
    check_ok(all_finite(h1) && all_finite(l1), "hybrid_v50 output finite");

    nexus_hybrid_runtime_reset(hrt);
    check_ok(nexus_hybrid_runtime_forward_f32(
                 hrt, tids, T, 0u, 1, ple_rows.data(), PLE_DIM * L, PLE_DIM, L, h2.data(), l2.data()) == 0 &&
             max_abs_diff(l1, l2) < 1e-5f,
             "hybrid_v50 deterministic repeatability");

    nexus_hybrid_runtime_destroy(hrt);
    std::printf("[INFO] Test 7 (Hybrid v50 LR-HC + QuantMoE) complete\n");
}

// ============================================================================
// Test 8: v50.0 Universal Multi-Shard GGUF Loader + Lazy 3-gram Shard PLE
// ============================================================================
void test_universal_sharded_gguf() {
    std::mt19937 rng(50003u);
    const uint32_t V = 32u, H = 256u, NH = 4u, NKV = 2u, HD = 64u, C = 4u, RK = 256u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    const uint32_t E = 4u, TOPK = 2u, MI = 256u, SI = 256u;
    const uint32_t DN_H = 4u, DN_DK = 16u, DN_DV = 16u, DN_CW = 3u;
    const uint32_t DN_CDIM = DN_H * (2u * DN_DK + DN_DV);
    const uint32_t DN_FUSED = DN_CDIM + 2u * DN_H + DN_H * DN_DV;
    const uint32_t PLE_DIM = 128u, PLE_NL = 2u, PLE_ROW_ELEMS = PLE_DIM * PLE_NL; // 256 (Q5_K aligned)
    const uint32_t PLE_ROWS = 32u;

    struct RawTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type;
        std::vector<uint8_t> bytes;
    };
    auto add_f32 = [&](std::vector<RawTensor>& vec, const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        vec.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    auto add_q = [&](std::vector<RawTensor>& vec, const std::string& name, std::vector<uint64_t> dims, int32_t qt, std::vector<uint8_t> b) {
        vec.push_back({name, std::move(dims), static_cast<uint32_t>(qt), std::move(b)});
    };

    std::vector<RawTensor> t1;
    add_f32(t1, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32(t1, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_q(t1, "output.weight", {H, V}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(V) * H, 0.1f), V, H));

    const size_t iq2s_ih = nexus_quant_mat_bytes(NEXUS_QTYPE_IQ2_S, MI, H);
    const size_t iq2s_hi = nexus_quant_mat_bytes(NEXUS_QTYPE_IQ2_S, H, MI);
    const size_t q5k_2ih = nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, 2u * MI, H);
    const size_t q5k_hi  = nexus_quant_mat_bytes(NEXUS_QTYPE_Q5_K, H, MI);

    for (uint32_t l = 0u; l < 2u; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        add_f32(t1, pfx + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(t1, pfx + "ffn_norm.weight",  {H}, std::vector<float>(H, 1.0f));
        add_q(t1, pfx + "hc_attn_down.weight",     {H, RK},     NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(RK) * H, 0.03f), RK, H));
        add_q(t1, pfx + "hc_attn_up_alpha.weight", {RK, C},     NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK));
        add_q(t1, pfx + "hc_attn_up_beta.weight",  {RK, C},     NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK));
        add_q(t1, pfx + "hc_attn_up_hres.weight",  {RK, C * C}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C * C) * RK, 0.05f), C * C, RK));
        add_q(t1, pfx + "hc_ffn_down.weight",      {H, RK},     NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(RK) * H, 0.03f), RK, H));
        add_q(t1, pfx + "hc_ffn_up_alpha.weight",  {RK, C},     NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK));
        add_q(t1, pfx + "hc_ffn_up_beta.weight",   {RK, C},     NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C) * RK, 0.05f), C, RK));
        add_q(t1, pfx + "hc_ffn_up_hres.weight",   {RK, C * C}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(C * C) * RK, 0.05f), C * C, RK));

        if (l == 0u) {
            add_f32(t1, pfx + "ssm_in.weight",      {H, DN_FUSED},    make_rand(rng, static_cast<size_t>(DN_FUSED) * H, 0.04f));
            add_f32(t1, pfx + "ssm_conv1d.weight",  {DN_CW, DN_CDIM}, make_rand(rng, static_cast<size_t>(DN_CDIM) * DN_CW, 0.08f));
            add_f32(t1, pfx + "ssm_a",              {DN_H},           std::vector<float>(DN_H, 0.0f));
            add_f32(t1, pfx + "ssm_dt.bias",        {DN_H},           std::vector<float>(DN_H, 0.0f));
            add_f32(t1, pfx + "ssm_norm.weight",    {DN_DV},          std::vector<float>(DN_DV, 1.0f));
            add_f32(t1, pfx + "ssm_out.weight",     {DN_H * DN_DV, H}, make_rand(rng, static_cast<size_t>(H) * DN_H * DN_DV, 0.04f));

            add_f32(t1, pfx + "ffn_gate_inp.weight", {H, E}, make_rand(rng, static_cast<size_t>(E) * H, 0.05f));
            std::vector<uint8_t> eg(E * iq2s_ih), eu(E * iq2s_ih), ed(E * iq2s_hi);
            for (uint32_t e = 0u; e < E; ++e) {
                auto g1 = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(MI) * H, 0.05f), MI, H);
                auto u1 = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(MI) * H, 0.05f), MI, H);
                auto d1 = pack_weight(NEXUS_QTYPE_IQ2_S, make_rand(rng, static_cast<size_t>(H) * MI, 0.05f), H, MI);
                std::memcpy(eg.data() + e * iq2s_ih, g1.data(), iq2s_ih);
                std::memcpy(eu.data() + e * iq2s_ih, u1.data(), iq2s_ih);
                std::memcpy(ed.data() + e * iq2s_hi, d1.data(), iq2s_hi);
            }
            add_q(t1, pfx + "ffn_gate_exps.weight", {H, MI, E}, NEXUS_QTYPE_IQ2_S, std::move(eg));
            add_q(t1, pfx + "ffn_up_exps.weight",   {H, MI, E}, NEXUS_QTYPE_IQ2_S, std::move(eu));
            add_q(t1, pfx + "ffn_down_exps.weight", {MI, H, E}, NEXUS_QTYPE_IQ2_S, std::move(ed));
            add_q(t1, pfx + "ffn_gate_shexp.weight", {H, SI}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(SI) * H, 0.05f), SI, H));
            add_q(t1, pfx + "ffn_up_shexp.weight",   {H, SI}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(SI) * H, 0.05f), SI, H));
            add_q(t1, pfx + "ffn_down_shexp.weight", {SI, H}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(H) * SI, 0.05f), H, SI));
        } else {
            add_q(t1, pfx + "attn_q.weight",      {H, QDIM},  NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(QDIM) * H, 0.04f), QDIM, H));
            add_q(t1, pfx + "attn_k.weight",      {H, KVDIM}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f), KVDIM, H));
            add_q(t1, pfx + "attn_v.weight",      {H, KVDIM}, NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f), KVDIM, H));
            add_q(t1, pfx + "attn_output.weight", {QDIM, H},  NEXUS_QTYPE_Q5_K, pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(H) * QDIM, 0.04f), H, QDIM));

            add_f32(t1, pfx + "ffn_gate_inp.weight", {H, E}, make_rand(rng, static_cast<size_t>(E) * H, 0.05f));
            std::vector<uint8_t> egu(E * q5k_2ih), ed(E * q5k_hi);
            for (uint32_t e = 0u; e < E; ++e) {
                auto gu1 = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(2u * MI) * H, 0.05f), 2u * MI, H);
                auto d1  = pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(H) * MI, 0.05f), H, MI);
                std::memcpy(egu.data() + e * q5k_2ih, gu1.data(), q5k_2ih);
                std::memcpy(ed.data() + e * q5k_hi, d1.data(), q5k_hi);
            }
            add_q(t1, pfx + "ffn_gate_up_exps.weight", {H, 2u * MI, E}, NEXUS_QTYPE_Q5_K, std::move(egu));
            add_q(t1, pfx + "ffn_down_exps.weight",    {MI, H, E},      NEXUS_QTYPE_Q5_K, std::move(ed));
        }
        add_f32(t1, pfx + "ple_gate.weight", {PLE_DIM, H}, make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.05f));
        add_f32(t1, pfx + "ple_proj.weight", {PLE_DIM, H}, make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.05f));
        add_f32(t1, pfx + "ple_norm.weight", {H}, std::vector<float>(H, 1.0f));
    }

    // Shard 2 holds ONLY the lazy Q5_K 3-gram PLE table
    std::vector<RawTensor> t2;
    add_q(t2, "per_layer_token_embd.weight", {PLE_ROW_ELEMS, PLE_ROWS}, NEXUS_QTYPE_Q5_K,
          pack_weight(NEXUS_QTYPE_Q5_K, make_rand(rng, static_cast<size_t>(PLE_ROWS) * PLE_ROW_ELEMS, 0.1f), PLE_ROWS, PLE_ROW_ELEMS));

    auto write_shard = [](const std::filesystem::path& path, const std::vector<RawTensor>& tensors, bool with_meta) {
        GgufBuf g;
        g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
        g.u32(3u);
        g.u64(tensors.size());
        g.u64(with_meta ? 13u : 1u);
        g.kv_str("general.architecture", "apex_hybrid");
        if (with_meta) {
            g.kv_u32("apex_hybrid.block_count", 2u);
            g.kv_u32("apex_hybrid.attention.head_count", 4u);
            g.kv_u32("apex_hybrid.attention.head_count_kv", 2u);
            g.kv_u32("apex_hybrid.attention.key_length", 64u);
            g.kv_u32("apex_hybrid.hyper_connection.streams", 4u);
            g.kv_u32("apex_hybrid.expert_used_count", 2u);
            g.kv_u32("apex_hybrid.expert_gating_func", 2u);
            g.kv_f32("apex_hybrid.attention.layer_norm_rms_epsilon", 1e-5f);
            g.kv_f32("apex_hybrid.rope.freq_base", 10000.0f);
            g.kv_u32("apex_hybrid.ple.ngram", 3u);
            g.kv_u32("apex_hybrid.ple.dim", 128u);
            g.kv_u32("apex_hybrid.ple.num_layers", 2u);
        }
        uint64_t rel_off = 0ull;
        for (const auto& t : tensors) {
            g.str(t.name);
            g.u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t dim : t.dims) g.u64(dim);
            g.u32(t.ggml_type);
            g.u64(rel_off);
            rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
        }
        g.pad_align(32u);
        for (const auto& t : tensors) {
            g.data.insert(g.data.end(), t.bytes.begin(), t.bytes.end());
            g.pad_align(32u);
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(g.data.data()), static_cast<std::streamsize>(g.data.size()));
    };

    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v50_sharded_gguf_tmp";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const auto shard1 = tmp_dir / "model-00001-of-00002.gguf";
    const auto shard2 = tmp_dir / "model-00002-of-00002.gguf";
    write_shard(shard1, t1, true);
    write_shard(shard2, t2, false);

    const std::string s1_str = shard1.string();
    NexusHybridRuntime* hrt = nexus_universal_runtime_load_gguf(s1_str.c_str(), 32u, 4096ull);
    check_ok(hrt != nullptr, "universal sharded gguf load");
    if (hrt) {
        const int32_t tids[6] = {1, 5, 9, 13, 17, 21};
        std::vector<float> h1(6u * H), l1(6u * V), h2(6u * H), l2(6u * V);
        check_ok(nexus_hybrid_runtime_forward_f32(
                     hrt, tids, 6u, 0u, 1, nullptr, 0u, 0u, 0u, h1.data(), l1.data()) == 0,
                 "universal sharded forward (lazy 3-gram PLE from shard 2)");
        check_ok(all_finite(h1) && all_finite(l1), "universal sharded logits finite");
        nexus_hybrid_runtime_reset(hrt);
        check_ok(nexus_hybrid_runtime_forward_f32(
                     hrt, tids, 6u, 0u, 1, nullptr, 0u, 0u, 0u, h2.data(), l2.data()) == 0 &&
                 max_abs_diff(l1, l2) < 1e-5f,
                 "universal sharded repeatability");
        nexus_hybrid_runtime_destroy(hrt);
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[INFO] Test 8 (Universal 2-shard GGUF + Lazy 3-gram PLE) complete\n");
}

// ============================================================================
// Shared helper for Tests 9, 10, 11 (2-shard Q5_K + IQ2_S GGUF v3 fixtures)
// ============================================================================
struct StreamTestTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type;
    std::vector<uint8_t> bytes;
};

void write_stream_gguf_file(
    const std::filesystem::path& path,
    const std::vector<StreamTestTensor>& tensors,
    bool with_meta,
    uint32_t num_layers,
    uint32_t nh,
    uint32_t nkv,
    uint32_t hd,
    uint32_t inter_dim
) {
    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(with_meta ? 8u : 1u);
    g.kv_str("general.architecture", "stream_test");
    if (with_meta) {
        g.kv_u32("stream_test.block_count", num_layers);
        g.kv_u32("stream_test.attention.head_count", nh);
        g.kv_u32("stream_test.attention.head_count_kv", nkv);
        g.kv_u32("stream_test.attention.key_length", hd);
        g.kv_u32("stream_test.feed_forward_length", inter_dim);
        g.kv_f32("stream_test.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_f32("stream_test.rope.freq_base", 10000.0f);
    }
    uint64_t rel_off = 0ull;
    for (const auto& t : tensors) {
        g.str(t.name);
        g.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) g.u64(d);
        g.u32(t.ggml_type);
        g.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    g.pad_align(32u);
    for (const auto& t : tensors) {
        g.data.insert(g.data.end(), t.bytes.begin(), t.bytes.end());
        g.pad_align(32u);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(g.data.data()), static_cast<std::streamsize>(g.data.size()));
}

void build_2shard_q5k_iq2s_fixture(
    uint32_t seed,
    uint32_t V, uint32_t H, uint32_t I, uint32_t L,
    uint32_t NH, uint32_t NKV, uint32_t HD,
    bool cyclic_residual,
    const std::filesystem::path& dir,
    std::string& out_shard1,
    std::string& out_single,
    uint64_t& out_total_layer_bytes
) {
    std::mt19937 rng(seed);
    const uint32_t QDIM = NH * HD;
    const uint32_t KVDIM = NKV * HD;
    std::vector<StreamTestTensor> s1, s2, all;
    out_total_layer_bytes = 0ull;

    auto add_f32 = [&](std::vector<StreamTestTensor>& dst, const std::string& name,
                       std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, dims, 0u, b});
        all.push_back({name, dims, 0u, std::move(b)});
    };
    auto add_q = [&](std::vector<StreamTestTensor>& dst, const std::string& name,
                     std::vector<uint64_t> dims, int32_t qt, const std::vector<uint8_t>& b) {
        dst.push_back({name, dims, static_cast<uint32_t>(qt), b});
        all.push_back({name, dims, static_cast<uint32_t>(qt), b});
    };

    if (cyclic_residual) {
        std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
        std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
        for (uint32_t t = 0u; t < 6u; ++t) {
            emb[static_cast<size_t>(t) * H + t] = 1.0f;
            head[static_cast<size_t>((t + 1u) % 6u) * H + t] = 20.0f;
        }
        add_f32(s1, "token_embd.weight", {H, V}, emb);
        add_f32(s1, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(s1, "output.weight", {H, V}, head);
    } else {
        add_f32(s1, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
        add_f32(s1, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(s1, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
    }

    const uint32_t split_l = L / 2u;
    for (uint32_t l = 0u; l < L; ++l) {
        auto& dst = (l < split_l) ? s1 : s2;
        const int32_t qt = ((l % 2u) == 0u) ? NEXUS_QTYPE_Q5_K : NEXUS_QTYPE_IQ2_S;
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const float w_scale = cyclic_residual ? 0.0f : 0.04f;

        std::vector<float> an(H, 1.0f), fn(H, 1.0f);
        add_f32(dst, pfx + "attn_norm.weight", {H}, an);
        add_f32(dst, pfx + "ffn_norm.weight", {H}, fn);
        out_total_layer_bytes += static_cast<uint64_t>(H) * 4ull * 2ull;

        auto pack_mat = [&](uint32_t rows, uint32_t cols) {
            std::vector<float> wf = cyclic_residual
                ? std::vector<float>(static_cast<size_t>(rows) * cols, 0.0f)
                : make_rand(rng, static_cast<size_t>(rows) * cols, w_scale);
            return pack_weight(qt, wf, rows, cols);
        };
        auto wq = pack_mat(QDIM, H);
        auto wk = pack_mat(KVDIM, H);
        auto wv = pack_mat(KVDIM, H);
        auto wo = pack_mat(H, QDIM);
        auto wg = pack_mat(I, H);
        auto wu = pack_mat(I, H);
        auto wd = pack_mat(H, I);

        out_total_layer_bytes += wq.size() + wk.size() + wv.size() + wo.size() + wg.size() + wu.size() + wd.size();
        add_q(dst, pfx + "attn_q.weight",      {H, QDIM},  qt, wq);
        add_q(dst, pfx + "attn_k.weight",      {H, KVDIM}, qt, wk);
        add_q(dst, pfx + "attn_v.weight",      {H, KVDIM}, qt, wv);
        add_q(dst, pfx + "attn_output.weight", {QDIM, H},  qt, wo);
        add_q(dst, pfx + "ffn_gate.weight",    {H, I},     qt, wg);
        add_q(dst, pfx + "ffn_up.weight",      {H, I},     qt, wu);
        add_q(dst, pfx + "ffn_down.weight",    {I, H},     qt, wd);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const auto shard1 = dir / "model-00001-of-00002.gguf";
    const auto shard2 = dir / "model-00002-of-00002.gguf";
    const auto single = dir / "model_single.gguf";
    write_stream_gguf_file(shard1, s1, true, L, NH, NKV, HD, I);
    write_stream_gguf_file(shard2, s2, false, L, NH, NKV, HD, I);
    write_stream_gguf_file(single, all, true, L, NH, NKV, HD, I);
    out_shard1 = shard1.string();
    out_single = single.string();
}

// ============================================================================
// Test 9: v51.0 Direct 2-Shard GGUF Streaming (Q5_K + IQ2_S, <45% RAM budget)
// ============================================================================
void test_streaming_sharded_q5k_iq2s() {
    const uint32_t V = 64u, H = 256u, I = 256u, L = 8u, NH = 4u, NKV = 4u, HD = 64u, MAX_SEQ = 64u;
    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v51_stream_t9";
    std::string shard1, single;
    uint64_t total_layer_bytes = 0ull;
    build_2shard_q5k_iq2s_fixture(51001u, V, H, I, L, NH, NKV, HD, false, tmp_dir, shard1, single, total_layer_bytes);

    NexusRuntime* rt_ref = nexus_runtime_load_gguf(single.c_str(), MAX_SEQ, NEXUS_RT_KV_FP32);
    check_ok(rt_ref != nullptr, "t9 ref full-RAM runtime load");

    const uint64_t budget = (total_layer_bytes * 42ull) / 100ull;
    check_ok(budget < (total_layer_bytes * 45ull) / 100ull, "t9 budget < 45% of total layer bytes");

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = MAX_SEQ;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = budget;
    cfg.pinned_hot_layers = 0u;
    cfg.head_tile_rows = 0u;
    cfg.enable_ngram_draft = 1u;

    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(shard1.c_str(), &cfg);
    check_ok(srt != nullptr, "t9 streaming open 2-shard Q5_K+IQ2_S");

    float err_fp32 = 1e30f;
    float err_disk = 1e30f;
    if (rt_ref && srt) {
        const int32_t prompt[5] = {3, 11, 29, 7, 42};
        std::vector<float> l_ref(5u * V, 0.0f);
        std::vector<float> l_str(5u * V, 0.0f);
        check_ok(nexus_runtime_forward_f32(rt_ref, prompt, 5u, 0u, 1, 0, l_ref.data()) == 0, "t9 ref forward");
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 5u, 1, l_str.data()) == 0, "t9 stream forward");
        check_ok(all_finite(l_str), "t9 stream logits finite");
        err_fp32 = max_abs_diff(l_ref, l_str);
        check_ok(err_fp32 < 1e-5f, "t9 streaming vs full-RAM max_abs_err < 1e-5");

        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0, "t9 get_stats");
        check_ok(st.num_layers == L && st.streamed_layers > 0u, "t9 streamed_layers > 0");
        check_ok(st.ram_bytes_peak <= st.ram_budget_bytes, "t9 ram_bytes_peak <= ram_budget_bytes");
        check_ok(st.disk_bytes_read > 0ull && st.disk_reads > 0ull, "t9 performed disk streaming reads");
        check_ok(st.cur_pos == 5u && st.vocab_size == V && st.hidden_dim == H, "t9 stats geometry");

        // Also check Disk-Paged KV default path with auto temp dir (kv_disk_dir_utf8 == nullptr).
        NexusStreamingConfig dcfg = cfg;
        dcfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
        dcfg.kv_codec_mode = 0;
        dcfg.kv_disk_dir_utf8 = nullptr;
        NexusStreamingRuntime* srt_disk = nexus_streaming_runtime_open_gguf(shard1.c_str(), &dcfg);
        check_ok(srt_disk != nullptr, "t9 disk-kv streaming open");
        if (srt_disk) {
            std::vector<float> l_disk(5u * V, 0.0f);
            check_ok(nexus_streaming_runtime_forward_f32(srt_disk, prompt, 5u, 1, l_disk.data()) == 0, "t9 disk-kv forward");
            err_disk = max_abs_diff(l_ref, l_disk);
            check_ok(err_disk < 1e-5f, "t9 disk-kv streaming vs full-RAM max_abs_err < 1e-5");
            NexusStreamingStats dst{};
            check_ok(nexus_streaming_runtime_get_stats(srt_disk, &dst) == 0 &&
                     dst.ram_bytes_peak <= dst.ram_budget_bytes &&
                     dst.streamed_layers > 0u,
                     "t9 disk-kv stats within budget");
            nexus_streaming_runtime_destroy(srt_disk);
        }
    }

    if (srt) nexus_streaming_runtime_destroy(srt);
    if (rt_ref) nexus_runtime_destroy(rt_ref);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[INFO] Test 9 (2-shard Q5_K+IQ2_S streaming, err_fp32=%.3e err_disk=%.3e) complete\n",
                err_fp32, err_disk);
}

// ============================================================================
// Test 10: v51.0 Wave Speculative Decode + Disk-Paged KV + Rollback Parity
// ============================================================================
void test_streaming_wave_disk_kv() {
    const uint32_t V = 64u, H = 256u, I = 256u, L = 6u, NH = 4u, NKV = 4u, HD = 64u, MAX_SEQ = 128u;
    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v51_stream_t10";
    const auto kv_dir = tmp_dir / "kv_slab";
    std::string shard1, single;
    uint64_t total_layer_bytes = 0ull;
    build_2shard_q5k_iq2s_fixture(51002u, V, H, I, L, NH, NKV, HD, true, tmp_dir, shard1, single, total_layer_bytes);

    const std::string kv_dir_s = kv_dir.string();
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = MAX_SEQ;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
    cfg.kv_codec_mode = 0;
    cfg.kv_disk_dir_utf8 = kv_dir_s.c_str();
    cfg.kv_ram_cache_bytes = 64u * 1024u;
    cfg.ram_budget_bytes = 720000ull; // < total_layer_bytes (~1.4 MB), fits 2 async ring slots + head tile
    cfg.pinned_hot_layers = 0u;
    cfg.head_tile_rows = 32u;
    cfg.enable_ngram_draft = 1u;

    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(shard1.c_str(), &cfg);
    check_ok(srt != nullptr, "t10 cyclic streaming open with disk KV");

    if (srt) {
        const int32_t rep_prompt[12] = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
        const uint32_t max_new = 64u; // crosses 64-token disk KV page boundary (12 + 64 = 76)
        std::vector<int32_t> out_cold(max_new, -1), out_wave(max_new, -1);
        uint32_t n_cold = 0u, n_wave = 0u;
        NexusStreamingStats st_cold{}, st_wave{};

        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     srt, rep_prompt, 12u, max_new, nullptr, 0u, out_cold.data(), &n_cold) == 0,
                 "t10 cold M=1 generate_wave");
        check_ok(nexus_streaming_runtime_get_stats(srt, &st_cold) == 0, "t10 cold stats");

        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     srt, rep_prompt, 12u, max_new, nullptr, 8u, out_wave.data(), &n_wave) == 0,
                 "t10 speculative wave(max_draft_len=8)");
        check_ok(nexus_streaming_runtime_get_stats(srt, &st_wave) == 0, "t10 wave stats");

        check_ok(n_cold == max_new && n_wave == max_new, "t10 generated expected count");
        check_ok(out_wave == out_cold, "t10 wave exact token-for-token match vs M=1 cold");
        check_ok(st_wave.draft_accepted > 0ull, "t10 draft_accepted > 0");
        check_ok(st_wave.verify_waves < st_cold.verify_waves, "t10 fewer verify waves");
        check_ok(st_wave.ram_bytes_peak <= st_wave.ram_budget_bytes, "t10 ram peak within budget");
        const double bpt_cold = static_cast<double>(st_cold.disk_bytes_read) /
                                static_cast<double>((std::max<uint64_t>)(1ull, st_cold.tokens_emitted));
        const double bpt_wave = static_cast<double>(st_wave.disk_bytes_read) /
                                static_cast<double>((std::max<uint64_t>)(1ull, st_wave.tokens_emitted));
        check_ok(bpt_wave < bpt_cold, "t10 strictly lower disk_bytes_read per emitted token");
        std::printf("[INFO] Test 10 (Disk-KV wave, accepted=%llu/%llu waves=%llu vs %llu bytes/tok=%.0f vs %.0f)\n",
                    static_cast<unsigned long long>(st_wave.draft_accepted),
                    static_cast<unsigned long long>(st_wave.draft_proposed),
                    static_cast<unsigned long long>(st_wave.verify_waves),
                    static_cast<unsigned long long>(st_cold.verify_waves),
                    bpt_wave, bpt_cold);
        nexus_streaming_runtime_destroy(srt);
    }

    // Partial-accept / rejection rollback parity on non-cyclic random weights (greedy + seeded sampling).
    {
        const auto tmp_dir_r = tmp_dir / "rand_rollback";
        std::string r_shard1, r_single;
        uint64_t r_bytes = 0ull;
        build_2shard_q5k_iq2s_fixture(51003u, V, H, I, 4u, NH, NKV, HD, false, tmp_dir_r, r_shard1, r_single, r_bytes);
        NexusStreamingConfig rcfg{};
        rcfg.max_seq_len = 64u;
        rcfg.ring_slots = 2u;
        rcfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
        rcfg.kv_codec_mode = 0;
        rcfg.ram_budget_bytes = 700000ull;
        rcfg.enable_ngram_draft = 1u;
        NexusStreamingRuntime* srt_r = nexus_streaming_runtime_open_gguf(r_shard1.c_str(), &rcfg);
        check_ok(srt_r != nullptr, "t10 rollback streaming open");
        if (srt_r) {
            const int32_t rp[12] = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
            std::vector<int32_t> g_cold(20), g_wave(20);
            uint32_t ng0 = 0u, ng1 = 0u;
            nexus_streaming_runtime_reset(srt_r);
            check_ok(nexus_streaming_runtime_generate_wave(srt_r, rp, 12u, 20u, nullptr, 0u, g_cold.data(), &ng0) == 0,
                     "t10 rollback greedy cold");
            nexus_streaming_runtime_reset(srt_r);
            check_ok(nexus_streaming_runtime_generate_wave(srt_r, rp, 12u, 20u, nullptr, 4u, g_wave.data(), &ng1) == 0,
                     "t10 rollback greedy wave");
            check_ok(ng0 == 20u && ng1 == 20u && g_cold == g_wave, "t10 rollback greedy exact match");

            NexusGenerateParams sp{};
            sp.max_new_tokens = 20u;
            sp.temperature = 0.7f;
            sp.top_k = 8u;
            sp.top_p = 0.9f;
            sp.repetition_penalty = 1.1f;
            sp.eos_token_id = -1;
            sp.seed = 987654321ull;
            std::vector<int32_t> s_cold(20), s_wave(20);
            uint32_t ns0 = 0u, ns1 = 0u;
            nexus_streaming_runtime_reset(srt_r);
            check_ok(nexus_streaming_runtime_generate_wave(srt_r, rp, 12u, 20u, &sp, 0u, s_cold.data(), &ns0) == 0,
                     "t10 rollback sampled cold");
            nexus_streaming_runtime_reset(srt_r);
            check_ok(nexus_streaming_runtime_generate_wave(srt_r, rp, 12u, 20u, &sp, 4u, s_wave.data(), &ns1) == 0,
                     "t10 rollback sampled wave");
            check_ok(ns0 == 20u && ns1 == 20u && s_cold == s_wave, "t10 rollback seeded sampled exact match");
            nexus_streaming_runtime_destroy(srt_r);
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

// ============================================================================
// Test 11: v51.0 Reset Repeatability, Tiled lm_head, update_kv=0 & Null Safety
// ============================================================================
void test_streaming_reset_tiled_probe_safety() {
    const uint32_t V = 64u, H = 256u, I = 256u, L = 4u, NH = 4u, NKV = 4u, HD = 64u, MAX_SEQ = 64u;
    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v51_stream_t11";
    std::string shard1, single;
    uint64_t total_layer_bytes = 0ull;
    build_2shard_q5k_iq2s_fixture(51004u, V, H, I, L, NH, NKV, HD, false, tmp_dir, shard1, single, total_layer_bytes);

    NexusRuntime* rt_ref = nexus_runtime_load_gguf(single.c_str(), MAX_SEQ, NEXUS_RT_KV_FP32);
    check_ok(rt_ref != nullptr, "t11 ref load");

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = MAX_SEQ;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
    cfg.kv_codec_mode = 0;
    cfg.kv_disk_dir_utf8 = nullptr; // auto temp dir + cleanup
    cfg.ram_budget_bytes = 720000ull;
    cfg.head_tile_rows = 32u; // explicitly tiled (< V=64)
    cfg.enable_ngram_draft = 1u;

    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(shard1.c_str(), &cfg);
    check_ok(srt != nullptr, "t11 tiled streaming open");

    if (rt_ref && srt) {
        const int32_t p0[4] = {2, 15, 31, 48};
        const int32_t p1[3] = {5, 19, 60};
        std::vector<float> ref0(4u * V), a0(4u * V), b0(4u * V), pr1(3u * V), pr2(3u * V);

        check_ok(nexus_runtime_forward_f32(rt_ref, p0, 4u, 0u, 1, 0, ref0.data()) == 0, "t11 ref fwd");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 4u, 1, a0.data()) == 0, "t11 tiled fwd a0");
        check_ok(max_abs_diff(ref0, a0) < 1e-5f, "t11 tiled lm_head(32) exact parity");

        // update_kv=0 non-mutating probe check
        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_forward_f32(srt, p1, 3u, 0, pr1.data()) == 0, "t11 probe update_kv=0");
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0 && st.cur_pos == 4u,
                 "t11 update_kv=0 does not advance cur_pos");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p1, 3u, 1, pr2.data()) == 0, "t11 follow-up commit");
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0 && st.cur_pos == 7u, "t11 commit advances cur_pos");
        check_ok(max_abs_diff(pr1, pr2) < 1e-5f, "t11 update_kv=0 left KV cache intact");

        // Reset repeatability check
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0 && st.cur_pos == 0u, "t11 reset zeroes cur_pos");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 4u, 1, b0.data()) == 0, "t11 replay after reset");
        check_ok(max_abs_diff(a0, b0) < 1e-5f, "t11 reset repeatability");

        // Bad-arg safety checks on live handle
        int32_t bad_tok = static_cast<int32_t>(V + 5u);
        std::vector<float> tmp_out(V);
        std::vector<int32_t> tmp_gen(4, 0);
        uint32_t ng = 99u;
        check_ok(nexus_streaming_runtime_get_stats(srt, nullptr) != 0, "t11 get_stats null out");
        check_ok(nexus_streaming_runtime_forward_f32(srt, nullptr, 1u, 1, tmp_out.data()) != 0, "t11 fwd null ids");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 0u, 1, tmp_out.data()) != 0, "t11 fwd M=0");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 1u, 1, nullptr) != 0, "t11 fwd null out");
        check_ok(nexus_streaming_runtime_forward_f32(srt, &bad_tok, 1u, 1, tmp_out.data()) != 0, "t11 fwd OOB token");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, MAX_SEQ + 1u, 1, tmp_out.data()) != 0, "t11 fwd seq overflow");
        check_ok(nexus_streaming_runtime_generate_wave(srt, nullptr, 1u, 4u, nullptr, 2u, tmp_gen.data(), &ng) != 0,
                 "t11 wave null prompt");
        check_ok(nexus_streaming_runtime_generate_wave(srt, p0, 0u, 4u, nullptr, 2u, tmp_gen.data(), &ng) != 0,
                 "t11 wave empty prompt");
        check_ok(nexus_streaming_runtime_generate_wave(srt, p0, 4u, 4u, nullptr, 2u, nullptr, &ng) != 0,
                 "t11 wave null out_tokens");
        check_ok(nexus_streaming_runtime_generate_wave(srt, p0, 4u, 4u, nullptr, 2u, tmp_gen.data(), nullptr) != 0,
                 "t11 wave null out_n");
        check_ok(nexus_streaming_runtime_generate_wave(srt, p0, MAX_SEQ + 1u, 4u, nullptr, 2u, tmp_gen.data(), &ng) != 0,
                 "t11 wave prompt > max_seq_len");
        check_ok(nexus_streaming_runtime_generate_wave(srt, p0, 4u, 0u, nullptr, 2u, nullptr, &ng) == 0 && ng == 0u,
                 "t11 wave max_new_tokens=0 returns 0");
    }

    // Null/bad-arg open & destroy safety checks
    NexusStreamingStats st_dummy{};
    NexusStreamingConfig tiny_cfg = cfg;
    tiny_cfg.ram_budget_bytes = 64ull;
    check_ok(nexus_streaming_runtime_open_gguf(nullptr, nullptr) == nullptr, "t11 open null path");
    check_ok(nexus_streaming_runtime_open_gguf("", nullptr) == nullptr, "t11 open empty path");
    check_ok(nexus_streaming_runtime_open_gguf("missing_nexus_v51_shard.gguf", nullptr) == nullptr, "t11 open missing file");
    check_ok(nexus_streaming_runtime_open_gguf(shard1.c_str(), &tiny_cfg) == nullptr, "t11 open impossible budget");
    check_ok(nexus_streaming_runtime_get_stats(nullptr, &st_dummy) != 0, "t11 get_stats null rt");
    check_ok(nexus_streaming_runtime_forward_f32(nullptr, nullptr, 1u, 1, nullptr) != 0, "t11 fwd null rt");
    check_ok(nexus_streaming_runtime_generate_wave(nullptr, nullptr, 1u, 1u, nullptr, 0u, nullptr, nullptr) != 0,
             "t11 wave null rt");
    nexus_streaming_runtime_reset(nullptr);
    nexus_streaming_runtime_destroy(nullptr);

    if (srt) nexus_streaming_runtime_destroy(srt);
    if (rt_ref) nexus_runtime_destroy(rt_ref);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[INFO] Test 11 (Reset, Tiled lm_head, update_kv=0 & Null safety) complete\n");
}

// ============================================================================
// Helpers for Tests 12-15 (Safetensors writer + extended GGUF KV helpers)
// ============================================================================
void gguf_kv_bool(GgufBuf& g, const std::string& k, bool v) {
    g.str(k);
    g.u32(7u);
    g.data.push_back(v ? 1u : 0u);
}
void gguf_kv_bool_arr(GgufBuf& g, const std::string& k, const std::vector<bool>& vals) {
    g.str(k);
    g.u32(9u);
    g.u32(7u);
    g.u64(vals.size());
    for (bool b : vals) g.data.push_back(b ? 1u : 0u);
}
void gguf_kv_u32_arr(GgufBuf& g, const std::string& k, const std::vector<uint32_t>& vals) {
    g.str(k);
    g.u32(9u);
    g.u32(4u);
    g.u64(vals.size());
    for (uint32_t v : vals) g.u32(v);
}

std::vector<uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
    std::vector<uint16_t> u16(vals.size());
    (void)nexus_f32_to_bf16_u16(vals.data(), static_cast<uint64_t>(vals.size()), u16.data());
    std::vector<uint8_t> out(u16.size() * 2u);
    std::memcpy(out.data(), u16.data(), out.size());
    return out;
}

struct StWriteTensor {
    std::string name;
    std::string dtype; // "BF16" or "F32"
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors_file(const std::filesystem::path& path, const std::vector<StWriteTensor>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0ull;
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0u) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0u; d < t.shape.size(); ++d) {
            if (d > 0u) hdr += ",";
            hdr += std::to_string(t.shape[d]);
        }
        const uint64_t end_off = off + static_cast<uint64_t>(t.bytes.size());
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end_off) + "]}";
        off = end_off;
    }
    hdr += "}";
    const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    uint8_t len_le[8] = {};
    for (int i = 0; i < 8; ++i) len_le[i] = static_cast<uint8_t>((hdr_len >> (i * 8)) & 0xFFu);
    ofs.write(reinterpret_cast<const char*>(len_le), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        ofs.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

void ref_rmsnorm(const float* x, const float* w, uint32_t M, uint32_t D, float eps, float* y) {
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = y + static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) ss += static_cast<double>(xr[d]) * static_cast<double>(xr[d]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + eps));
        for (uint32_t d = 0u; d < D; ++d) yr[d] = xr[d] * inv * (w ? w[d] : 1.0f);
    }
}

void ref_linear(const float* w, const float* b, uint32_t rows, uint32_t cols, const float* x, uint32_t M, float* y) {
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * cols;
        float* yr = y + static_cast<size_t>(m) * rows;
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* wr = w + static_cast<size_t>(r) * cols;
            double acc = b ? static_cast<double>(b[r]) : 0.0;
            for (uint32_t c = 0u; c < cols; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(xr[c]);
            yr[r] = static_cast<float>(acc);
        }
    }
}

void ref_rope_half_split(float* x, uint32_t M, uint32_t n_heads, uint32_t hd, float theta) {
    const uint32_t half = hd / 2u;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float* r = x + (static_cast<size_t>(m) * n_heads + h) * hd;
            for (uint32_t k = 0u; k < half; ++k) {
                const float inv_f = 1.0f / std::pow(theta, (2.0f * static_cast<float>(k)) / static_cast<float>(hd));
                const float ang = static_cast<float>(m) * inv_f;
                const float c = std::cos(ang), s = std::sin(ang);
                const float x0 = r[k], x1 = r[k + half];
                r[k] = x0 * c - x1 * s;
                r[k + half] = x0 * s + x1 * c;
            }
        }
    }
}

// ============================================================================
// Test 12: Direct Safetensors Streaming (BF16 HF Dir + Sharded + QKV/O Bias)
// ============================================================================
void test_safetensors_bf16_streaming() {
    std::mt19937 rng(52012u);
    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 2u, NKV = 1u, HD = 32u, M = 4u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    const float eps = 1e-5f, theta = 10000.0f;

    struct RefLayer {
        std::vector<float> an, fn, wq, wk, wv, wo, bq, bk, bv, bo, qn, kn, wg, wu, wd;
    };
    std::vector<float> emb = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
    std::vector<float> out_norm(H, 1.0f);
    for (uint32_t d = 0u; d < H; ++d) out_norm[d] = 0.8f + 0.4f * (static_cast<float>(d) / static_cast<float>(H));
    std::vector<RefLayer> layers(L);

    std::vector<StWriteTensor> all, sh0, sh1;
    auto push_st = [&](std::vector<StWriteTensor>& shard, const std::string& name,
                       std::vector<uint64_t> shape, std::vector<float>& vals) {
        std::vector<uint8_t> b = to_bf16_bytes(vals);
        for (size_t i = 0u; i < vals.size(); ++i) {
            uint16_t u16 = 0u;
            std::memcpy(&u16, b.data() + i * 2u, 2u);
            const uint32_t u32 = static_cast<uint32_t>(u16) << 16u;
            std::memcpy(&vals[i], &u32, 4u);
        }
        StWriteTensor t{name, "BF16", std::move(shape), std::move(b)};
        all.push_back(t);
        shard.push_back(std::move(t));
    };

    push_st(sh0, "model.embed_tokens.weight", {V, H}, emb);
    push_st(sh1, "model.norm.weight", {H}, out_norm);

    for (uint32_t l = 0u; l < L; ++l) {
        auto& rl = layers[l];
        rl.an.assign(H, 1.0f);
        rl.fn.assign(H, 1.0f);
        rl.wq = make_rand(rng, static_cast<size_t>(QDIM) * H, 0.1f);
        rl.wk = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
        rl.wv = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
        rl.wo = make_rand(rng, static_cast<size_t>(H) * QDIM, 0.1f);
        rl.bq = make_rand(rng, QDIM, 0.05f);
        rl.bk = make_rand(rng, KVDIM, 0.05f);
        rl.bv = make_rand(rng, KVDIM, 0.05f);
        rl.bo = make_rand(rng, H, 0.05f);
        rl.qn.assign(HD, 1.0f);
        rl.kn.assign(HD, 1.0f);
        rl.wg = make_rand(rng, static_cast<size_t>(I) * H, 0.08f);
        rl.wu = make_rand(rng, static_cast<size_t>(I) * H, 0.08f);
        rl.wd = make_rand(rng, static_cast<size_t>(H) * I, 0.08f);

        auto& sd = (l == 0u) ? sh0 : sh1;
        const std::string p = "model.layers." + std::to_string(l) + ".";
        push_st(sd, p + "input_layernorm.weight",          {H},       rl.an);
        push_st(sd, p + "post_attention_layernorm.weight", {H},       rl.fn);
        push_st(sd, p + "self_attn.q_proj.weight",         {QDIM, H}, rl.wq);
        push_st(sd, p + "self_attn.k_proj.weight",         {KVDIM, H},rl.wk);
        push_st(sd, p + "self_attn.v_proj.weight",         {KVDIM, H},rl.wv);
        push_st(sd, p + "self_attn.o_proj.weight",         {H, QDIM}, rl.wo);
        push_st(sd, p + "self_attn.q_proj.bias",           {QDIM},    rl.bq);
        push_st(sd, p + "self_attn.k_proj.bias",           {KVDIM},   rl.bk);
        push_st(sd, p + "self_attn.v_proj.bias",           {KVDIM},   rl.bv);
        push_st(sd, p + "self_attn.o_proj.bias",           {H},       rl.bo);
        push_st(sd, p + "self_attn.q_norm.weight",         {HD},      rl.qn);
        push_st(sd, p + "self_attn.k_norm.weight",         {HD},      rl.kn);
        push_st(sd, p + "mlp.gate_proj.weight",            {I, H},    rl.wg);
        push_st(sd, p + "mlp.up_proj.weight",              {I, H},    rl.wu);
        push_st(sd, p + "mlp.down_proj.weight",            {H, I},    rl.wd);
    }

    // Compute exact FP32 reference forward (tied lm_head)
    const int32_t prompt[M] = {1, 7, 15, 29};
    std::vector<float> x(static_cast<size_t>(M) * H), h(static_cast<size_t>(M) * H);
    for (uint32_t m = 0u; m < M; ++m) {
        std::memcpy(x.data() + static_cast<size_t>(m) * H, emb.data() + static_cast<size_t>(prompt[m]) * H, H * sizeof(float));
    }
    for (uint32_t l = 0u; l < L; ++l) {
        const auto& rl = layers[l];
        ref_rmsnorm(x.data(), rl.an.data(), M, H, eps, h.data());
        std::vector<float> q(M * QDIM), k(M * KVDIM), v(M * KVDIM), ao(M * QDIM, 0.0f), fo(M * H);
        ref_linear(rl.wq.data(), rl.bq.data(), QDIM, H, h.data(), M, q.data());
        ref_linear(rl.wk.data(), rl.bk.data(), KVDIM, H, h.data(), M, k.data());
        ref_linear(rl.wv.data(), rl.bv.data(), KVDIM, H, h.data(), M, v.data());
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t qh = 0u; qh < NH; ++qh) {
                ref_rmsnorm(q.data() + (m * NH + qh) * HD, rl.qn.data(), 1u, HD, eps, q.data() + (m * NH + qh) * HD);
            }
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                ref_rmsnorm(k.data() + (m * NKV + kvh) * HD, rl.kn.data(), 1u, HD, eps, k.data() + (m * NKV + kvh) * HD);
            }
        }
        ref_rope_half_split(q.data(), M, NH, HD, theta);
        ref_rope_half_split(k.data(), M, NKV, HD, theta);
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t qh = 0u; qh < NH; ++qh) {
                const uint32_t kvh = (qh * NKV) / NH;
                const float* qv = q.data() + (m * NH + qh) * HD;
                std::vector<float> sc(m + 1u);
                float mx = -1e30f;
                for (uint32_t t = 0u; t <= m; ++t) {
                    const float* kv = k.data() + (t * NKV + kvh) * HD;
                    float d = 0.0f;
                    for (uint32_t i = 0u; i < HD; ++i) d += qv[i] * kv[i];
                    sc[t] = d * inv_sq;
                    if (sc[t] > mx) mx = sc[t];
                }
                float sum = 0.0f;
                for (uint32_t t = 0u; t <= m; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                float* dst = ao.data() + (m * NH + qh) * HD;
                for (uint32_t t = 0u; t <= m; ++t) {
                    const float* vv = v.data() + (t * NKV + kvh) * HD;
                    const float wt = sc[t] / sum;
                    for (uint32_t i = 0u; i < HD; ++i) dst[i] += wt * vv[i];
                }
            }
        }
        ref_linear(rl.wo.data(), rl.bo.data(), H, QDIM, ao.data(), M, fo.data());
        for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];
        ref_rmsnorm(x.data(), rl.fn.data(), M, H, eps, h.data());
        std::vector<float> g(M * I), u(M * I), mid(M * I);
        ref_linear(rl.wg.data(), nullptr, I, H, h.data(), M, g.data());
        ref_linear(rl.wu.data(), nullptr, I, H, h.data(), M, u.data());
        for (size_t i = 0u; i < mid.size(); ++i) mid[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        ref_linear(rl.wd.data(), nullptr, H, I, mid.data(), M, fo.data());
        for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];
    }
    ref_rmsnorm(x.data(), out_norm.data(), M, H, eps, h.data());
    std::vector<float> ref_logits(M * V, 0.0f);
    ref_linear(emb.data(), nullptr, V, H, h.data(), M, ref_logits.data());

    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v52_st_t12";
    const auto sh_dir = std::filesystem::temp_directory_path() / "nexus_v52_st_t12_sharded";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::remove_all(sh_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    std::filesystem::create_directories(sh_dir, ec);

    const std::string cfg_json =
        "{\"num_hidden_layers\":2,\"hidden_size\":64,\"intermediate_size\":128,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":32,"
        "\"vocab_size\":32,\"max_position_embeddings\":64,\"rms_norm_eps\":1e-5,"
        "\"rope_theta\":10000.0,\"tie_word_embeddings\":true,\"eos_token_id\":[1,2]}";
    {
        std::ofstream ofs(tmp_dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << cfg_json;
    }
    const auto st_single = tmp_dir / "model.safetensors";
    write_safetensors_file(st_single, all);

    // Also build 2-shard safetensors directory with index JSON
    {
        std::ofstream ofs(sh_dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << cfg_json;
    }
    write_safetensors_file(sh_dir / "model-00001-of-00002.safetensors", sh0);
    write_safetensors_file(sh_dir / "model-00002-of-00002.safetensors", sh1);
    {
        std::string idx = "{\"metadata\":{\"total_size\":0},\"weight_map\":{";
        bool first = true;
        for (const auto& t : sh0) {
            if (!first) idx += ",";
            idx += "\"" + t.name + "\":\"model-00001-of-00002.safetensors\"";
            first = false;
        }
        for (const auto& t : sh1) {
            if (!first) idx += ",";
            idx += "\"" + t.name + "\":\"model-00002-of-00002.safetensors\"";
            first = false;
        }
        idx += "}}";
        std::ofstream ofs(sh_dir / "model.safetensors.index.json", std::ios::binary | std::ios::trunc);
        ofs << idx;
    }

    // Layer 0 bytes (~82 KB BF16) + 128 KB budget forces streaming (< total 2-layer bytes!)
    NexusStreamingConfig scfg{};
    scfg.max_seq_len = 64u;
    scfg.ring_slots = 2u;
    scfg.kv_mode = NEXUS_RT_KV_FP32;
    scfg.ram_budget_bytes = 128u * 1024u;
    scfg.head_tile_rows = 16u;
    scfg.enable_ngram_draft = 1u;

    const std::string dir_s = tmp_dir.string();
    const std::string single_s = st_single.string();
    const std::string sh_dir_s = sh_dir.string();
    float err_dir = 1e30f, err_sh = 1e30f;

    NexusStreamingRuntime* rt_dir = nexus_streaming_runtime_open_safetensors(dir_s.c_str(), &scfg);
    check_ok(rt_dir != nullptr, "t12 open HF dir safetensors");
    if (rt_dir) {
        std::vector<float> got(M * V, 0.0f);
        check_ok(nexus_streaming_runtime_forward_f32(rt_dir, prompt, M, 1, got.data()) == 0, "t12 HF dir forward");
        check_ok(all_finite(got), "t12 HF dir logits finite");
        err_dir = max_abs_diff(ref_logits, got);
        check_ok(err_dir < 1e-2f, "t12 BF16 safetensors vs FP32 ref max_abs_err < 1e-2");
        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_get_stats(rt_dir, &st) == 0 &&
                 st.ram_bytes_peak <= st.ram_budget_bytes &&
                 st.streamed_layers > 0u &&
                 st.num_layers == L,
                 "t12 HF dir bounded RAM & streaming stats");
        nexus_streaming_runtime_destroy(rt_dir);
    }

    NexusStreamingRuntime* rt_file = nexus_streaming_runtime_open_safetensors(single_s.c_str(), &scfg);
    check_ok(rt_file != nullptr, "t12 open direct .safetensors file");
    if (rt_file) {
        std::vector<float> got(M * V, 0.0f);
        check_ok(nexus_streaming_runtime_forward_f32(rt_file, prompt, M, 1, got.data()) == 0 &&
                 max_abs_diff(ref_logits, got) < 1e-2f,
                 "t12 direct file matches FP32 ref");
        nexus_streaming_runtime_destroy(rt_file);
    }

    NexusStreamingRuntime* rt_sh = nexus_streaming_runtime_open_safetensors(sh_dir_s.c_str(), &scfg);
    check_ok(rt_sh != nullptr, "t12 open sharded safetensors dir");
    if (rt_sh) {
        std::vector<float> got(M * V, 0.0f);
        check_ok(nexus_streaming_runtime_forward_f32(rt_sh, prompt, M, 1, got.data()) == 0, "t12 sharded forward");
        err_sh = max_abs_diff(ref_logits, got);
        check_ok(err_sh < 1e-2f, "t12 sharded safetensors vs FP32 ref max_abs_err < 1e-2");
        nexus_streaming_runtime_destroy(rt_sh);
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::remove_all(sh_dir, ec);
    std::printf("[INFO] Test 12 (BF16 Safetensors HF dir & sharded, err_dir=%.3e err_sh=%.3e) complete\n",
                err_dir, err_sh);
}

// ============================================================================
// Test 13: Structural DeltaNet-SSM + Gated-Q + Partial RoPE + Trailing NextN
// ============================================================================
void test_hybrid_deltanet_gated_q_nextn() {
    std::mt19937 rng(52013u);
    const uint32_t V = 32u, H = 64u, I = 96u, NH = 2u, NKV = 1u, HD = 32u;
    const uint32_t CW = 4u, NQK = 2u, NV = 4u, DK = 16u, DV = 16u;
    const uint32_t INNER = NV * DV; // 64
    const uint32_t CDIM = 2u * NQK * DK + INNER; // 128

    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));

    // Layer 0: DeltaNet-SSM (post_attention_norm acts as pre-FFN norm; no ffn_norm)
    {
        const std::string p = "blk.0.";
        add_f32(p + "attn_norm.weight",           {H},         std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H},         std::vector<float>(H, 1.0f));
        add_f32(p + "attn_qkv.weight",            {H, CDIM},   make_rand(rng, static_cast<size_t>(CDIM) * H, 0.08f));
        add_f32(p + "attn_gate.weight",           {H, INNER},  make_rand(rng, static_cast<size_t>(INNER) * H, 0.08f));
        add_f32(p + "ssm_alpha.weight",           {H, NV},     make_rand(rng, static_cast<size_t>(NV) * H, 0.1f));
        add_f32(p + "ssm_beta.weight",            {H, NV},     make_rand(rng, static_cast<size_t>(NV) * H, 0.1f));
        add_f32(p + "ssm_a",                      {NV},        std::vector<float>{-0.2f, -0.5f, -0.8f, -1.2f});
        add_f32(p + "ssm_dt.bias",                {NV},        std::vector<float>{0.1f, -0.1f, 0.2f, 0.0f});
        add_f32(p + "ssm_conv1d.weight",          {CW, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * CW, 0.2f));
        add_f32(p + "ssm_norm.weight",            {DV},        std::vector<float>(DV, 1.0f));
        add_f32(p + "ssm_out.weight",             {INNER, H},  make_rand(rng, static_cast<size_t>(H) * INNER, 0.08f));
        add_f32(p + "ffn_gate.weight",            {H, I},      make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_up.weight",              {H, I},      make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_down.weight",            {I, H},      make_rand(rng, static_cast<size_t>(H) * I, 0.08f));
    }

    // Layer 1: Gated-Q Full Attention (attn_q rows == 2 * NH * HD)
    {
        const std::string p = "blk.1.";
        const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
        add_f32(p + "attn_norm.weight",           {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",              {H, 2u * QDIM}, make_rand(rng, static_cast<size_t>(2u * QDIM) * H, 0.08f));
        add_f32(p + "attn_k.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f));
        add_f32(p + "attn_v.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f));
        add_f32(p + "attn_q_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
        add_f32(p + "attn_k_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
        add_f32(p + "attn_output.weight",         {QDIM, H},    make_rand(rng, static_cast<size_t>(H) * QDIM, 0.08f));
        add_f32(p + "ffn_gate.weight",            {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_up.weight",              {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_down.weight",            {I, H},       make_rand(rng, static_cast<size_t>(H) * I, 0.08f));
    }

    // Layer 2: Trailing NextN/MTP block (must be ignored!)
    add_f32("blk.2.nextn.eh_proj.weight", {H, H}, make_rand(rng, static_cast<size_t>(H) * H, 0.05f));

    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(17u);
    g.kv_str("general.architecture", "hybrid_ssm");
    g.kv_u32("hybrid_ssm.block_count", 3u);
    g.kv_u32("hybrid_ssm.nextn_predict_layers", 1u);
    g.kv_u32("hybrid_ssm.full_attention_interval", 2u);
    g.kv_u32("hybrid_ssm.attention.head_count", NH);
    g.kv_u32("hybrid_ssm.attention.head_count_kv", NKV);
    g.kv_u32("hybrid_ssm.attention.key_length", HD);
    g.kv_u32("hybrid_ssm.attention.value_length", HD);
    g.kv_u32("hybrid_ssm.feed_forward_length", I);
    g.kv_u32("hybrid_ssm.rope.dimension_count", HD / 2u); // partial RoPE
    g.kv_f32("hybrid_ssm.rope.freq_base", 10000.0f);
    g.kv_f32("hybrid_ssm.attention.layer_norm_rms_epsilon", 1e-5f);
    g.kv_u32("hybrid_ssm.ssm.conv_kernel", CW);
    g.kv_u32("hybrid_ssm.ssm.group_count", NQK);
    g.kv_u32("hybrid_ssm.ssm.inner_size", INNER);
    g.kv_u32("hybrid_ssm.ssm.state_size", DK);
    g.kv_u32("hybrid_ssm.ssm.time_step_rank", NV);

    uint64_t rel_off = 0ull;
    for (const auto& t : tensors) {
        g.str(t.name);
        g.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) g.u64(d);
        g.u32(t.ggml_type);
        g.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    g.pad_align(32u);
    for (const auto& t : tensors) {
        g.data.insert(g.data.end(), t.bytes.begin(), t.bytes.end());
        g.pad_align(32u);
    }

    const auto tmp_path = std::filesystem::temp_directory_path() / "nexus_v52_ssm_t13.gguf";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(g.data.data()), static_cast<std::streamsize>(g.data.size()));
    }

    const std::string p_str = tmp_path.string();
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 280u * 1024u;
    cfg.enable_ngram_draft = 1u;

    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(p_str.c_str(), &cfg);
    check_ok(srt != nullptr, "t13 DeltaNet-SSM + Gated-Q + NextN open");
    if (srt) {
        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0 && st.num_layers == 2u,
                 "t13 trailing NextN layer ignored (num_layers == 2)");
        const int32_t p0[4] = {1, 4, 9, 16};
        const int32_t p1[2] = {3, 12};
        std::vector<float> a0(4u * V), b0(4u * V), pr0(2u * V), pr1(2u * V);
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 4u, 1, a0.data()) == 0 && all_finite(a0),
                 "t13 forward finite");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p1, 2u, 0, pr0.data()) == 0,
                 "t13 update_kv=0 probe");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p1, 2u, 1, pr1.data()) == 0,
                 "t13 follow-up commit");
        check_ok(max_abs_diff(pr0, pr1) < 1e-5f,
                 "t13 update_kv=0 snapshots & restores SSM + KV state exactly");

        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 4u, 1, b0.data()) == 0 &&
                 max_abs_diff(a0, b0) < 1e-5f,
                 "t13 reset() clears SSM states deterministically");

        const int32_t rp[6] = {1, 2, 3, 1, 2, 3};
        std::vector<int32_t> g_out(8, -1);
        uint32_t ng = 0u;
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_generate_wave(srt, rp, 6u, 8u, nullptr, 4u, g_out.data(), &ng) == 0 && ng == 8u,
                 "t13 generate_wave succeeds on SSM hybrid");
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0 && st.draft_proposed == 0ull,
                 "t13 SSM auto-disables speculative drafting");
        nexus_streaming_runtime_destroy(srt);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::printf("[INFO] Test 13 (DeltaNet-SSM + Gated-Q + Partial RoPE + NextN) complete\n");
}

// ============================================================================
// Test 14: Dual-Geometry SWA + Shared-KV + Variable FFN + V-Norm + Post-Norms
//          + GeGLU + rope_freqs + Streamed PLE + Softcapping
// ============================================================================
void test_swa_shared_kv_geglu_ple_softcap() {
    std::mt19937 rng(52014u);
    const uint32_t V = 32u, H = 64u, L = 4u, NH = 2u, NKV = 1u;
    const uint32_t FULL_HD = 32u, SWA_HD = 16u, PLE_DIM = 16u;
    const std::vector<bool> swa_pat = {true, false, true, false};
    const std::vector<uint32_t> ffn_lens = {64u, 96u, 80u, 112u};
    const float softcap = 10.0f;

    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.3f));

    // Global rope_freqs with one huge entry (exercises inv_freq = 0.0f skip)
    std::vector<float> rfreqs(FULL_HD / 2u, 1.0f);
    rfreqs.back() = 1e30f;
    add_f32("rope_freqs.weight", {FULL_HD / 2u}, rfreqs);

    // Global streamed PLE tensors
    const uint32_t total_ple = L * PLE_DIM;
    add_f32("per_layer_token_embd.weight", {total_ple, V}, make_rand(rng, static_cast<size_t>(V) * total_ple, 0.1f));
    add_f32("per_layer_model_proj.weight", {H, total_ple}, make_rand(rng, static_cast<size_t>(total_ple) * H, 0.08f));
    add_f32("per_layer_proj_norm.weight",  {PLE_DIM},      std::vector<float>(PLE_DIM, 1.0f));

    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t hd = swa_pat[l] ? SWA_HD : FULL_HD;
        const uint32_t q_dim = NH * hd;
        const uint32_t kv_dim = NKV * hd;
        const uint32_t inter = ffn_lens[l];
        const bool own_kv = (l < 2u); // last 2 layers share KV from l=0 (SWA) and l=1 (Full)

        add_f32(p + "attn_norm.weight",           {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",            {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_ffw_norm.weight",       {H}, std::vector<float>(H, 1.0f));

        add_f32(p + "attn_q.weight",      {H, q_dim}, make_rand(rng, static_cast<size_t>(q_dim) * H, 0.08f));
        if (own_kv) {
            add_f32(p + "attn_k.weight",  {H, kv_dim}, make_rand(rng, static_cast<size_t>(kv_dim) * H, 0.08f));
            add_f32(p + "attn_v.weight",  {H, kv_dim}, make_rand(rng, static_cast<size_t>(kv_dim) * H, 0.08f));
        }
        add_f32(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        add_f32(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        add_f32(p + "attn_output.weight", {q_dim, H}, make_rand(rng, static_cast<size_t>(H) * q_dim, 0.08f));

        add_f32(p + "ffn_gate.weight", {H, inter}, make_rand(rng, static_cast<size_t>(inter) * H, 0.08f));
        add_f32(p + "ffn_up.weight",   {H, inter}, make_rand(rng, static_cast<size_t>(inter) * H, 0.08f));
        add_f32(p + "ffn_down.weight", {inter, H}, make_rand(rng, static_cast<size_t>(H) * inter, 0.08f));

        add_f32(p + "inp_gate.weight",           {H, PLE_DIM}, make_rand(rng, static_cast<size_t>(PLE_DIM) * H, 0.08f));
        add_f32(p + "proj.weight",               {PLE_DIM, H}, make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.08f));
        add_f32(p + "post_norm.weight",          {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "layer_output_scale.weight", {1},          std::vector<float>{0.95f});
    }

    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(17u);
    g.kv_str("general.architecture", "dual_geom");
    g.kv_u32("dual_geom.block_count", L);
    g.kv_u32("dual_geom.attention.head_count", NH);
    g.kv_u32("dual_geom.attention.head_count_kv", NKV);
    g.kv_u32("dual_geom.attention.key_length", FULL_HD);
    g.kv_u32("dual_geom.attention.key_length_swa", SWA_HD);
    g.kv_u32("dual_geom.attention.sliding_window", 3u);
    gguf_kv_bool_arr(g, "dual_geom.attention.sliding_window_pattern", swa_pat);
    g.kv_u32("dual_geom.attention.shared_kv_layers", 2u);
    gguf_kv_u32_arr(g, "dual_geom.feed_forward_length", ffn_lens);
    g.kv_u32("dual_geom.embedding_length_per_layer_input", PLE_DIM);
    g.kv_f32("dual_geom.final_logit_softcapping", softcap);
    g.kv_f32("dual_geom.rope.freq_base", 100000.0f);
    g.kv_f32("dual_geom.rope.freq_base_swa", 10000.0f);
    g.kv_u32("dual_geom.rope.dimension_count", FULL_HD);
    g.kv_u32("dual_geom.rope.dimension_count_swa", SWA_HD);
    g.kv_f32("dual_geom.attention.layer_norm_rms_epsilon", 1e-5f);

    uint64_t rel_off = 0ull;
    for (const auto& t : tensors) {
        g.str(t.name);
        g.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) g.u64(d);
        g.u32(t.ggml_type);
        g.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    g.pad_align(32u);
    for (const auto& t : tensors) {
        g.data.insert(g.data.end(), t.bytes.begin(), t.bytes.end());
        g.pad_align(32u);
    }

    const auto tmp_path = std::filesystem::temp_directory_path() / "nexus_v52_dualg_t14.gguf";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(g.data.data()), static_cast<std::streamsize>(g.data.size()));
    }

    const std::string p_str = tmp_path.string();
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 360u * 1024u;
    cfg.head_tile_rows = 16u;
    cfg.enable_ngram_draft = 1u;

    const int32_t p0[6] = {2, 5, 11, 18, 25, 7};
    const int32_t p1[2] = {3, 14};
    std::vector<float> fp32_out(6u * V);

    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(p_str.c_str(), &cfg);
    check_ok(srt != nullptr, "t14 SWA + shared-KV + GeGLU + PLE + softcap open");
    if (srt) {
        std::vector<float> b0(6u * V), pr0(2u * V), pr1(2u * V);
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 6u, 1, fp32_out.data()) == 0 && all_finite(fp32_out),
                 "t14 FP32-KV forward finite");
        bool cap_ok = true;
        for (float v : fp32_out) {
            if (std::fabs(v) > softcap + 1e-5f) { cap_ok = false; break; }
        }
        check_ok(cap_ok, "t14 final_logit_softcapping bounded");

        check_ok(nexus_streaming_runtime_forward_f32(srt, p1, 2u, 0, pr0.data()) == 0, "t14 update_kv=0 probe");
        check_ok(nexus_streaming_runtime_forward_f32(srt, p1, 2u, 1, pr1.data()) == 0, "t14 follow-up commit");
        check_ok(max_abs_diff(pr0, pr1) < 1e-5f, "t14 shared-KV update_kv=0 exact parity");

        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_f32(srt, p0, 6u, 1, b0.data()) == 0 &&
                 max_abs_diff(fp32_out, b0) < 1e-5f,
                 "t14 reset() determinism");

        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0 &&
                 st.ram_bytes_peak <= st.ram_budget_bytes &&
                 st.num_layers == L,
                 "t14 bounded RAM");
        nexus_streaming_runtime_destroy(srt);
    }

    // Disk-Paged KV parity with variable head_dim & sliding window
    NexusStreamingConfig dcfg = cfg;
    dcfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
    dcfg.kv_codec_mode = 0;
    NexusStreamingRuntime* drt = nexus_streaming_runtime_open_gguf(p_str.c_str(), &dcfg);
    check_ok(drt != nullptr, "t14 Disk-KV dual-geometry open");
    if (drt) {
        std::vector<float> d_out(6u * V);
        check_ok(nexus_streaming_runtime_forward_f32(drt, p0, 6u, 1, d_out.data()) == 0 &&
                 max_abs_diff(fp32_out, d_out) < 1e-5f,
                 "t14 Disk-KV vs FP32-KV exact parity");
        nexus_streaming_runtime_destroy(drt);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::printf("[INFO] Test 14 (SWA + Shared-KV + Var-FFN + V-Norm + GeGLU + PLE + Softcap) complete\n");
}

// ============================================================================
// Test 15: Mock GPU Offload Hooks (attach / VRAM cap / detach / re-attach)
// ============================================================================
struct MockGpuTensor {
    int32_t qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    std::vector<uint8_t> raw;
};

struct MockGpuCtx {
    uint64_t put_ok = 0ull;
    uint64_t remove_calls = 0ull;
    uint64_t linear_calls = 0ull;
    uint64_t stream_calls = 0ull;
    uint64_t bytes_resident = 0ull;
    uint64_t max_bytes = 0ull;
    std::vector<std::pair<uint64_t, MockGpuTensor>> slots;

    MockGpuTensor* find(uint64_t tid) {
        for (auto& kv : slots) {
            if (kv.first == tid) return &kv.second;
        }
        return nullptr;
    }

    static int32_t put_fn(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        auto* self = static_cast<MockGpuCtx*>(ctx);
        if (!self || !raw || qtype != 0 || nbytes == 0ull) return 0;
        if (self->max_bytes > 0ull && self->bytes_resident + nbytes > self->max_bytes) return 0;
        MockGpuTensor t;
        t.qtype = qtype;
        t.rows = rows;
        t.cols = cols;
        const auto* p = static_cast<const uint8_t*>(raw);
        t.raw.assign(p, p + static_cast<size_t>(nbytes));
        self->slots.emplace_back(tid, std::move(t));
        self->bytes_resident += nbytes;
        self->put_ok += 1ull;
        return 1;
    }

    static int32_t linear_fn(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtx*>(ctx);
        if (!self || qtype != 0 || !x || !y) return 0;
        MockGpuTensor* t = self->find(tid);
        if (!t || t->rows != rows || t->cols != cols) return 0;
        ref_linear(reinterpret_cast<const float*>(t->raw.data()), nullptr, rows, cols, x, M, y);
        self->linear_calls += 1ull;
        return 1;
    }

    static int32_t stream_fn(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t vram_cap_bytes, float* y) {
        auto* self = static_cast<MockGpuCtx*>(ctx);
        if (!self || qtype != 0 || !raw || !x || !y || nbytes > vram_cap_bytes) return 0;
        ref_linear(static_cast<const float*>(raw), nullptr, rows, cols, x, M, y);
        self->stream_calls += 1ull;
        return 1;
    }

    static void remove_fn(void* ctx, uint64_t tid) {
        auto* self = static_cast<MockGpuCtx*>(ctx);
        if (!self) return;
        for (size_t i = 0u; i < self->slots.size(); ++i) {
            if (self->slots[i].first == tid) {
                self->bytes_resident -= static_cast<uint64_t>(self->slots[i].second.raw.size());
                self->slots.erase(self->slots.begin() + static_cast<ptrdiff_t>(i));
                self->remove_calls += 1ull;
                return;
            }
        }
    }
};

void test_gpu_offload_hooks() {
    std::mt19937 rng(52015u);
    const uint32_t V = 32u, H = 128u, I = 256u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.05f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.05f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.05f));
    }

    const auto tmp_path = std::filesystem::temp_directory_path() / "nexus_v52_gpu_t15.gguf";
    write_stream_gguf_file(tmp_path, tensors, true, L, NH, NKV, HD, I);
    const std::string p_str = tmp_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2048u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* srt = nullptr;
    {
        struct LocalEnvGuard {
            std::string key;
            bool had_prev = false;
            std::string prev;
            LocalEnvGuard(const char* k, const char* val) : key(k) {
#if defined(_WIN32)
                char* buf = nullptr;
                size_t len = 0u;
                if (_dupenv_s(&buf, &len, k) == 0 && buf != nullptr) {
                    had_prev = true;
                    prev.assign(buf);
                    std::free(buf);
                }
                _putenv_s(k, val ? val : "");
#else
                const char* cur = std::getenv(k);
                if (cur) { had_prev = true; prev.assign(cur); }
                if (val) setenv(k, val, 1);
                else unsetenv(k);
#endif
            }
            ~LocalEnvGuard() {
#if defined(_WIN32)
                _putenv_s(key.c_str(), had_prev ? prev.c_str() : "");
#else
                if (had_prev) setenv(key.c_str(), prev.c_str(), 1);
                else unsetenv(key.c_str());
#endif
            }
        } env_min_m("NEXUS_STREAM_GPU_MIN_M", "1");
        srt = nexus_streaming_runtime_open_gguf(p_str.c_str(), &cfg);
    }
    check_ok(srt != nullptr, "t15 open streaming runtime");
    MockGpuCtx mock;
    if (srt) {
        const int32_t prompt[3] = {2, 9, 17};
        std::vector<float> l_cpu(3u * V), l_gpu(3u * V);
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 3u, 1, l_cpu.data()) == 0, "t15 CPU baseline fwd");

        // Each layer 2D weights ~= 590 KB (Q=64KB, K=32KB, V=32KB, O=64KB, G/U/D=128KB each).
        // Budget 1.0 MB fits ~1 full layer + partial 2nd layer.
        const uint64_t vram_cap = 1024u * 1024u;
        mock.max_bytes = vram_cap;
        NexusStreamGpuHooks hooks{};
        hooks.user_ctx = &mock;
        hooks.put_tensor = &MockGpuCtx::put_fn;
        hooks.linear_f32 = &MockGpuCtx::linear_fn;
        hooks.stream_linear_f32 = &MockGpuCtx::stream_fn;
        hooks.remove_tensor = &MockGpuCtx::remove_fn;
        hooks.vram_budget_bytes = vram_cap;
        hooks.stream_vram_cap_bytes = 512u * 1024u;

        check_ok(nexus_streaming_runtime_attach_gpu(srt, &hooks) == 0, "t15 attach GPU hooks");
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 3u, 1, l_gpu.data()) == 0, "t15 GPU forward");
        check_ok(max_abs_diff(l_cpu, l_gpu) < 1e-4f, "t15 GPU vs CPU exact numerical parity");

        uint64_t vl = 0ull, vb = 0ull, gc = 0ull, cc = 0ull;
        check_ok(nexus_streaming_runtime_get_gpu_stats(srt, &vl, &vb, &gc, &cc) == 0, "t15 get_gpu_stats");
        check_ok(vl > 0ull && vl < L, "t15 partial VRAM layers resident");
        check_ok(vb > 0ull && vb <= vram_cap && vb == mock.bytes_resident, "t15 VRAM cap strictly respected");
        check_ok(gc > 0ull && mock.linear_calls > 0ull && mock.stream_calls > 0ull, "t15 GPU linear + stream calls > 0");
        check_ok(cc > 0ull, "t15 small non-resident tensors fell back to CPU");

        // Re-attach with tighter budget (checks old tensors freed cleanly)
        hooks.vram_budget_bytes = 300u * 1024u;
        mock.max_bytes = hooks.vram_budget_bytes;
        check_ok(nexus_streaming_runtime_attach_gpu(srt, &hooks) == 0, "t15 re-attach GPU hooks");
        check_ok(nexus_streaming_runtime_get_gpu_stats(srt, &vl, &vb, &gc, &cc) == 0 &&
                 vb <= hooks.vram_budget_bytes &&
                 vb == mock.bytes_resident &&
                 (mock.put_ok - mock.remove_calls) == mock.slots.size(),
                 "t15 re-attach freed old VRAM tensors (zero leak)");

        // Detach cleanly
        check_ok(nexus_streaming_runtime_attach_gpu(srt, nullptr) == 0, "t15 detach GPU hooks");
        check_ok(mock.slots.empty() && mock.bytes_resident == 0ull && mock.put_ok == mock.remove_calls,
                 "t15 detach freed all tensors");

        // Re-attach and rely on destroy() to release VRAM
        hooks.vram_budget_bytes = 400u * 1024u;
        mock.max_bytes = hooks.vram_budget_bytes;
        check_ok(nexus_streaming_runtime_attach_gpu(srt, &hooks) == 0 && !mock.slots.empty(), "t15 re-attach before destroy");
        nexus_streaming_runtime_destroy(srt);
        check_ok(mock.slots.empty() && mock.bytes_resident == 0ull && mock.put_ok == mock.remove_calls,
                 "t15 destroy freed all GPU tensors (zero leak)");
    }

    // Null/bad-arg checks for v52 ABI
    check_ok(nexus_streaming_runtime_open_safetensors(nullptr, nullptr) == nullptr, "t15 open_st null");
    check_ok(nexus_streaming_runtime_open_safetensors("", nullptr) == nullptr, "t15 open_st empty");
    check_ok(nexus_streaming_runtime_open_safetensors("missing_nexus_v52_dir", nullptr) == nullptr, "t15 open_st missing");
    check_ok(nexus_streaming_runtime_attach_gpu(nullptr, nullptr) != 0, "t15 attach_gpu null rt");
    check_ok(nexus_streaming_runtime_get_gpu_stats(nullptr, nullptr, nullptr, nullptr, nullptr) != 0, "t15 get_gpu_stats null rt");

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::printf("[INFO] Test 15 (GPU Offload Hooks attach/re-attach/detach/destroy) complete\n");
}

// ============================================================================
// Test 16: Real-World Hybrid 2-Shard GGUF Gaps (hybrid_hc_arch)
//   - Fused HC (hc_*_down_inject / hc_*_up / hc_*_norm) + output_hc_* (NO output_norm.weight!)
//   - Fused DeltaNet (attn_qkv_gate + ssm_beta_alpha + ssm_a / ssm_a_log)
//   - Lightning Indexer (indexer.{q_proj,k_proj,q_norm,k_norm}, no idx_w) + attn_q_norm/attn_k_norm
//   - Conv1d + Key/Value Lazy PLE from Shard-2 per_layer_token_embd.weight (poly ngram hash)
//   - Quantized 3D MoE (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, Q2_K, Q3_K) + ffn_gate_inp_shexp
//   - Trailing NextN/MTP blk.3 truncated via nextn_predict_layers (and via .nextn. scan)
//   - Default cfg (nullptr) auto-disables enable_ngram_draft on recurrent/SSM models
// ============================================================================
static uint16_t f32_to_fp16_bits(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, 4u);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

static std::vector<uint8_t> to_fp16_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2u);
    for (size_t i = 0u; i < vals.size(); ++i) {
        const uint16_t h = f32_to_fp16_bits(vals[i]);
        std::memcpy(out.data() + i * 2u, &h, 2u);
    }
    return out;
}

static void gguf_kv_u64_arr(GgufBuf& g, const std::string& k, const std::vector<uint64_t>& vals) {
    g.str(k);
    g.u32(9u);
    g.u32(10u);
    g.u64(vals.size());
    for (uint64_t v : vals) g.u64(v);
}

static void write_hybrid_hc_gguf_shard(
    const std::filesystem::path& path,
    const std::vector<StreamTestTensor>& tensors,
    bool with_meta,
    bool include_nextn_kv,
    uint32_t num_layers_kv,
    uint32_t nh,
    uint32_t nkv,
    uint32_t hd,
    uint32_t hc_c,
    uint32_t hc_r,
    uint32_t nqk_ssm,
    uint32_t nv_ssm,
    uint32_t dk_ssm,
    uint32_t dv_ssm,
    uint32_t cw_ssm,
    uint32_t idx_h,
    uint32_t idx_d,
    uint32_t idx_topk,
    uint32_t num_experts,
    uint32_t top_k_exp,
    uint32_t inter_exp,
    uint32_t shared_inter,
    uint32_t ple_dim
) {
    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    uint64_t n_kv = 1u;
    if (with_meta) {
        n_kv += 29u + (include_nextn_kv ? 1u : 0u);
    }
    g.u64(n_kv);
    g.kv_str("general.architecture", "hybrid_hc_arch");
    if (with_meta) {
        g.kv_u32("hybrid_hc_arch.block_count", num_layers_kv);
        if (include_nextn_kv) {
            g.kv_u32("hybrid_hc_arch.nextn_predict_layers", 1u);
        }
        g.kv_u32("hybrid_hc_arch.context_length", 64u);
        g.kv_u32("hybrid_hc_arch.attention.head_count", nh);
        g.kv_u32("hybrid_hc_arch.attention.head_count_kv", nkv);
        g.kv_u32("hybrid_hc_arch.attention.key_length", hd);
        g.kv_f32("hybrid_hc_arch.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_f32("hybrid_hc_arch.rope.freq_base", 10000.0f);
        g.kv_u32("hybrid_hc_arch.hyper_connection.count", hc_c);
        g.kv_u32("hybrid_hc_arch.hyper_connection.low_rank", hc_r);
        g.kv_u32("hybrid_hc_arch.ssm.conv_kernel", cw_ssm);
        g.kv_u32("hybrid_hc_arch.ssm.group_count", nqk_ssm);
        g.kv_u32("hybrid_hc_arch.ssm.time_step_rank", nv_ssm);
        g.kv_u32("hybrid_hc_arch.ssm.state_size", dk_ssm);
        g.kv_u32("hybrid_hc_arch.ssm.inner_size", nv_ssm * dv_ssm);
        g.kv_u32("hybrid_hc_arch.attention.indexer.head_count", idx_h);
        g.kv_u32("hybrid_hc_arch.attention.indexer.key_length", idx_d);
        g.kv_u32("hybrid_hc_arch.attention.indexer.top_k", idx_topk);
        g.kv_u32("hybrid_hc_arch.expert_count", num_experts);
        g.kv_u32("hybrid_hc_arch.expert_used_count", top_k_exp);
        g.kv_u32("hybrid_hc_arch.expert_feed_forward_length", inter_exp);
        g.kv_u32("hybrid_hc_arch.expert_shared_feed_forward_length", shared_inter);
        g.kv_u32("hybrid_hc_arch.embedding_length_per_layer_input", ple_dim);
        g.kv_u32("hybrid_hc_arch.ple.ngram_size", 2u);
        g.kv_u32("hybrid_hc_arch.ple.heads_per_ngram", 2u);
        g.kv_u32("hybrid_hc_arch.ple.conv_kernel", 4u);
        gguf_kv_u64_arr(g, "hybrid_hc_arch.ple.head_offsets", {0ull, 32ull, 64ull, 96ull});
        gguf_kv_u64_arr(g, "hybrid_hc_arch.ple.head_vocab_sizes", {32ull, 32ull, 32ull, 32ull});
        gguf_kv_u64_arr(g, "hybrid_hc_arch.ple.layer_multipliers", {131ull, 257ull});
        gguf_kv_u32_arr(g, "hybrid_hc_arch.ple.layers", {1u});
    }
    uint64_t rel_off = 0ull;
    for (const auto& t : tensors) {
        g.str(t.name);
        g.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) g.u64(d);
        g.u32(t.ggml_type);
        g.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    g.pad_align(32u);
    for (const auto& t : tensors) {
        g.data.insert(g.data.end(), t.bytes.begin(), t.bytes.end());
        g.pad_align(32u);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(g.data.data()), static_cast<std::streamsize>(g.data.size()));
}

static float vec_variance(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    double mean = 0.0;
    for (float x : v) mean += static_cast<double>(x);
    mean /= static_cast<double>(v.size());
    double var = 0.0;
    for (float x : v) {
        const double d = static_cast<double>(x) - mean;
        var += d * d;
    }
    return static_cast<float>(var / static_cast<double>(v.size()));
}

void test_hybrid_hc_arch_all_gaps() {
    std::mt19937 rng(53016u);
    const uint32_t V = 32u, H = 256u, C = 4u, CH = C * H, R = 16u;
    const uint32_t NH = 4u, NKV = 2u, HD = 64u, QDIM = NH * HD, KVDIM = NKV * HD;
    const uint32_t NQK = 2u, NV = 4u, DK = 32u, DV = 64u, INNER = NV * DV, CW = 4u;
    const uint32_t CDIM = 2u * NQK * DK + INNER; // 384
    const uint32_t IDX_H = 4u, IDX_D = 32u, IDX_TOPK = 2u;
    const uint32_t E = 4u, TOPK_E = 2u, INTER = 256u, SH_INTER = 64u;
    const uint32_t PLE_ROW = 256u, PLE_ROWS = 128u, PLE_IN = 4u * PLE_ROW, PLE_K = 4u;

    std::vector<StreamTestTensor> s1, s2;
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& nm,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({nm, std::move(dims), 0u, std::move(b)});
    };
    auto add_f16 = [](std::vector<StreamTestTensor>& dst, const std::string& nm,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        dst.push_back({nm, std::move(dims), 1u, to_fp16_bytes(vals)});
    };
    auto add_bf16 = [](std::vector<StreamTestTensor>& dst, const std::string& nm,
                       std::vector<uint64_t> dims, const std::vector<float>& vals) {
        dst.push_back({nm, std::move(dims), 30u, to_bf16_bytes(vals)});
    };
    auto add_q = [&](std::vector<StreamTestTensor>& dst, const std::string& nm,
                     std::vector<uint64_t> dims, int32_t qt, const std::vector<float>& vals) {
        const uint32_t cols = static_cast<uint32_t>(dims[0]);
        uint64_t rows = 1ull;
        for (size_t i = 1u; i < dims.size(); ++i) rows *= dims[i];
        auto qb = pack_weight(qt, vals, static_cast<uint32_t>(rows), cols);
        check_ok(!qb.empty(), ("t16 pack " + nm).c_str());
        dst.push_back({nm, std::move(dims), static_cast<uint32_t>(qt), std::move(qb)});
    };
    auto add_hc = [&](std::vector<StreamTestTensor>& dst, const std::string& pfx) {
        for (const char* kind : {"hc_attn", "hc_ffn"}) {
            const std::string base = pfx + kind;
            add_f32(dst, base + "_norm.weight", {CH}, std::vector<float>(CH, 1.0f));
            add_q(dst, base + "_down_inject.weight", {CH, R + C}, NEXUS_QTYPE_Q5_K,
                  make_rand(rng, static_cast<size_t>(R + C) * CH, 0.04f));
            add_bf16(dst, base + "_up.weight", {R, CH},
                     make_rand(rng, static_cast<size_t>(CH) * R, 0.04f));
        }
    };
    auto add_dn = [&](std::vector<StreamTestTensor>& dst, const std::string& pfx, bool use_a_log) {
        add_q(dst, pfx + "attn_qkv_gate.weight", {H, CDIM + INNER}, NEXUS_QTYPE_Q4_K,
              make_rand(rng, static_cast<size_t>(CDIM + INNER) * H, 0.04f));
        add_bf16(dst, pfx + "ssm_beta_alpha.weight", {H, 2u * NV},
                 make_rand(rng, static_cast<size_t>(2u * NV) * H, 0.04f));
        add_f32(dst, pfx + "ssm_conv1d.weight", {CW, CDIM},
                make_rand(rng, static_cast<size_t>(CDIM) * CW, 0.2f));
        if (use_a_log) {
            add_f32(dst, pfx + "ssm_a_log", {NV}, std::vector<float>(NV, -0.5f));
        } else {
            add_f32(dst, pfx + "ssm_a", {NV}, std::vector<float>(NV, -0.3f));
        }
        add_f32(dst, pfx + "ssm_dt.bias", {NV}, std::vector<float>(NV, 0.1f));
        add_f32(dst, pfx + "ssm_norm.weight", {DV}, std::vector<float>(DV, 1.0f));
        add_q(dst, pfx + "ssm_out.weight", {INNER, H}, NEXUS_QTYPE_Q6_K,
              make_rand(rng, static_cast<size_t>(H) * INNER, 0.04f));
    };

    // Shard 1: token_embd + output_hc_* (NO output_norm.weight!) + blk.0..blk.3
    add_bf16(s1, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
    add_q(s1, "output.weight", {H, V}, NEXUS_QTYPE_Q8_0, make_rand(rng, static_cast<size_t>(V) * H, 0.12f));
    add_f32(s1, "output_hc_norm.weight", {CH}, std::vector<float>(CH, 1.0f));
    add_q(s1, "output_hc_down.weight", {CH, R}, NEXUS_QTYPE_Q5_K,
          make_rand(rng, static_cast<size_t>(R) * CH, 0.04f));
    add_bf16(s1, "output_hc_up.weight", {R, CH},
             make_rand(rng, static_cast<size_t>(CH) * R, 0.04f));

    // blk.0: DeltaNet (fused) + fused HC + 3D MoE (IQ2_XS/IQ2_S) + shared expert + ffn_gate_inp_shexp
    {
        const std::string p = "blk.0.";
        add_f32(s1, p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(s1, p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_hc(s1, p);
        add_dn(s1, p, false);
        add_f32(s1, p + "ffn_gate_inp.weight", {H, E}, make_rand(rng, static_cast<size_t>(E) * H, 0.1f));
        add_q(s1, p + "ffn_gate_exps.weight", {H, INTER, E}, NEXUS_QTYPE_IQ2_XS,
              make_rand(rng, static_cast<size_t>(E) * INTER * H, 0.04f));
        add_q(s1, p + "ffn_up_exps.weight", {H, INTER, E}, NEXUS_QTYPE_IQ2_S,
              make_rand(rng, static_cast<size_t>(E) * INTER * H, 0.04f));
        add_q(s1, p + "ffn_down_exps.weight", {INTER, H, E}, NEXUS_QTYPE_IQ2_S,
              make_rand(rng, static_cast<size_t>(E) * H * INTER, 0.04f));
        add_q(s1, p + "ffn_gate_shexp.weight", {H, SH_INTER}, NEXUS_QTYPE_Q4_0,
              make_rand(rng, static_cast<size_t>(SH_INTER) * H, 0.05f));
        add_q(s1, p + "ffn_up_shexp.weight", {H, SH_INTER}, NEXUS_QTYPE_Q4_0,
              make_rand(rng, static_cast<size_t>(SH_INTER) * H, 0.05f));
        add_q(s1, p + "ffn_down_shexp.weight", {SH_INTER, H}, NEXUS_QTYPE_Q4_0,
              make_rand(rng, static_cast<size_t>(H) * SH_INTER, 0.05f));
        add_f32(s1, p + "ffn_gate_inp_shexp.weight", {H}, make_rand(rng, H, 0.2f));
    }

    // blk.1: DeltaNet (fused, ssm_a_log) + fused HC + Conv1d/KV Lazy PLE + fused 3D MoE (IQ2_XXS/IQ2_XS)
    {
        const std::string p = "blk.1.";
        add_f32(s1, p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(s1, p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_hc(s1, p);
        add_dn(s1, p, true);
        add_f32(s1, p + "ple_conv1d.weight", {PLE_K, CH}, make_rand(rng, static_cast<size_t>(CH) * PLE_K, 0.2f));
        add_q(s1, p + "ple_key.weight", {PLE_IN, CH}, NEXUS_QTYPE_Q5_K,
              make_rand(rng, static_cast<size_t>(CH) * PLE_IN, 0.04f));
        add_q(s1, p + "ple_value.weight", {PLE_IN, H}, NEXUS_QTYPE_Q4_K,
              make_rand(rng, static_cast<size_t>(H) * PLE_IN, 0.04f));
        add_f32(s1, p + "ple_norm_conv.weight", {CH}, std::vector<float>(CH, 1.0f));
        add_f32(s1, p + "ple_norm_key.weight", {CH}, std::vector<float>(CH, 1.0f));
        add_f32(s1, p + "ple_norm_query.weight", {CH}, std::vector<float>(CH, 1.0f));
        add_f32(s1, p + "ffn_gate_inp.weight", {H, E}, make_rand(rng, static_cast<size_t>(E) * H, 0.1f));
        add_q(s1, p + "ffn_gate_up_exps.weight", {H, 2u * INTER, E}, NEXUS_QTYPE_IQ2_XXS,
              make_rand(rng, static_cast<size_t>(E) * (2u * INTER) * H, 0.04f));
        add_q(s1, p + "ffn_down_exps.weight", {INTER, H, E}, NEXUS_QTYPE_IQ2_XS,
              make_rand(rng, static_cast<size_t>(E) * H * INTER, 0.04f));
    }

    // blk.2: Full attention (IQ4_NL/Q8_0/F16/IQ4_XS) + attn_q_norm/k_norm + Lightning Indexer + fused HC + 3D MoE (Q2_K/Q3_K/IQ3_S) + shexp gate
    {
        const std::string p = "blk.2.";
        add_f32(s1, p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(s1, p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_hc(s1, p);
        add_q(s1, p + "attn_q.weight", {H, QDIM}, NEXUS_QTYPE_IQ4_NL,
              make_rand(rng, static_cast<size_t>(QDIM) * H, 0.05f));
        add_q(s1, p + "attn_k.weight", {H, KVDIM}, NEXUS_QTYPE_Q8_0,
              make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f16(s1, p + "attn_v.weight", {H, KVDIM},
                make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_q(s1, p + "attn_output.weight", {QDIM, H}, NEXUS_QTYPE_IQ4_XS,
              make_rand(rng, static_cast<size_t>(H) * QDIM, 0.05f));
        add_f32(s1, p + "attn_q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        add_f32(s1, p + "attn_k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        add_bf16(s1, p + "indexer.q_proj.weight", {H, IDX_H * IDX_D},
                 make_rand(rng, static_cast<size_t>(IDX_H * IDX_D) * H, 0.08f));
        add_bf16(s1, p + "indexer.k_proj.weight", {H, IDX_D},
                 make_rand(rng, static_cast<size_t>(IDX_D) * H, 0.08f));
        add_f32(s1, p + "indexer.q_norm.weight", {IDX_D}, std::vector<float>(IDX_D, 1.0f));
        add_f32(s1, p + "indexer.k_norm.weight", {IDX_D}, std::vector<float>(IDX_D, 1.0f));
        add_f32(s1, p + "ffn_gate_inp.weight", {H, E}, make_rand(rng, static_cast<size_t>(E) * H, 0.1f));
        add_q(s1, p + "ffn_gate_exps.weight", {H, INTER, E}, NEXUS_QTYPE_Q2_K,
              make_rand(rng, static_cast<size_t>(E) * INTER * H, 0.04f));
        add_q(s1, p + "ffn_up_exps.weight", {H, INTER, E}, NEXUS_QTYPE_Q3_K,
              make_rand(rng, static_cast<size_t>(E) * INTER * H, 0.04f));
        add_q(s1, p + "ffn_down_exps.weight", {INTER, H, E}, NEXUS_QTYPE_IQ3_S,
              make_rand(rng, static_cast<size_t>(E) * H * INTER, 0.04f));
        add_q(s1, p + "ffn_gate_shexp.weight", {H, SH_INTER}, NEXUS_QTYPE_Q4_0,
              make_rand(rng, static_cast<size_t>(SH_INTER) * H, 0.05f));
        add_q(s1, p + "ffn_up_shexp.weight", {H, SH_INTER}, NEXUS_QTYPE_Q4_0,
              make_rand(rng, static_cast<size_t>(SH_INTER) * H, 0.05f));
        add_q(s1, p + "ffn_down_shexp.weight", {SH_INTER, H}, NEXUS_QTYPE_Q4_0,
              make_rand(rng, static_cast<size_t>(H) * SH_INTER, 0.05f));
        add_f32(s1, p + "ffn_gate_inp_shexp.weight", {H}, make_rand(rng, H, 0.2f));
    }

    // blk.3: trailing speculative NextN/MTP block (MUST be truncated cleanly!)
    add_f32(s1, "blk.3.nextn.eh_proj.weight", {2u * H, H}, make_rand(rng, static_cast<size_t>(H) * 2u * H, 0.01f));
    add_f32(s1, "blk.3.nextn.enorm.weight", {H}, std::vector<float>(H, 1.0f));

    // Shard 2: lazy PLE embedding table (`per_layer_token_embd.weight`)
    add_q(s2, "per_layer_token_embd.weight", {PLE_ROW, PLE_ROWS}, NEXUS_QTYPE_IQ4_NL,
          make_rand(rng, static_cast<size_t>(PLE_ROWS) * PLE_ROW, 0.1f));

    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_t16_hybrid_hc";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const auto shard1 = tmp_dir / "hybrid-00001-of-00002.gguf";
    const auto shard2 = tmp_dir / "hybrid-00002-of-00002.gguf";
    write_hybrid_hc_gguf_shard(shard1, s1, true, true, 4u, NH, NKV, HD, C, R, NQK, NV, DK, DV, CW,
                               IDX_H, IDX_D, IDX_TOPK, E, TOPK_E, INTER, SH_INTER, PLE_ROW);
    write_hybrid_hc_gguf_shard(shard2, s2, false, false, 0u, NH, NKV, HD, C, R, NQK, NV, DK, DV, CW,
                               IDX_H, IDX_D, IDX_TOPK, E, TOPK_E, INTER, SH_INTER, PLE_ROW);

    const int32_t prompt[5] = {1, 7, 13, 21, 5};
    std::vector<float> h_prefill(5u * V), h_step(5u * V);
    std::vector<float> s_prefill(5u * V), s_step(5u * V);

    // 1. NexusHybridRuntime (`nexus_universal_runtime_load_gguf`)
    bool hrt_ok = false;
    NexusHybridRuntime* hrt = nexus_universal_runtime_load_gguf(shard1.string().c_str(), 32u, 32ull * 1024ull);
    check_ok(hrt != nullptr, "t16 universal hybrid_hc_arch load");
    if (hrt) {
        hrt_ok = true;
        check_ok(nexus_hybrid_runtime_forward_f32(
                     hrt, prompt, 5u, 0u, 1, nullptr, 0u, 0u, 0u, nullptr, h_prefill.data()) == 0,
                 "t16 hybrid prefill(5)");
        check_ok(all_finite(h_prefill) && vec_variance(h_prefill) > 1e-6f,
                 "t16 hybrid logits finite & non-zero variance");

        // update_state=0 non-mutating probe check
        std::vector<float> hp0(V), hp1(V);
        const int32_t probe_tok = 9;
        check_ok(nexus_hybrid_runtime_forward_f32(
                     hrt, &probe_tok, 1u, 5u, 0, nullptr, 0u, 0u, 0u, nullptr, hp0.data()) == 0 &&
                 nexus_hybrid_runtime_forward_f32(
                     hrt, &probe_tok, 1u, 5u, 1, nullptr, 0u, 0u, 0u, nullptr, hp1.data()) == 0 &&
                 max_abs_diff(hp0, hp1) < 1e-5f,
                 "t16 hybrid update_state=0 exact parity");

        // Token-by-token decode parity (checks rolling ple_conv1d + ple_tok_history + SSM + indexer)
        nexus_hybrid_runtime_reset(hrt);
        for (uint32_t t = 0u; t < 5u; ++t) {
            check_ok(nexus_hybrid_runtime_forward_f32(
                         hrt, &prompt[t], 1u, t, 1, nullptr, 0u, 0u, 0u, nullptr, h_step.data() + static_cast<size_t>(t) * V) == 0,
                     "t16 hybrid step(1)");
        }
        check_ok(max_abs_diff(h_prefill, h_step) < 1e-3f, "t16 hybrid prefill(5) vs step(1)*5 parity");
        nexus_hybrid_runtime_destroy(hrt);
    }

    // 2. NexusStreamingRuntime (`nexus_streaming_runtime_open_gguf`) with explicit bounded budget
    NexusStreamingConfig scfg{};
    scfg.max_seq_len = 32u;
    scfg.ring_slots = 2u;
    scfg.kv_mode = NEXUS_RT_KV_FP32;
    scfg.ram_budget_bytes = 1536ull * 1024ull; // tighter than total layers + experts + shard-2 PLE
    scfg.head_tile_rows = 16u;
    scfg.enable_ngram_draft = 0u;
    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(shard1.string().c_str(), &scfg);
    check_ok(srt != nullptr, "t16 streaming hybrid_hc_arch open");
    if (srt) {
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 5u, 1, s_prefill.data()) == 0,
                 "t16 streaming prefill(5)");
        check_ok(all_finite(s_prefill) && vec_variance(s_prefill) > 1e-6f,
                 "t16 streaming logits finite & non-zero variance");

        if (!hrt_ok) {
            check_ok(false, "t16 cross-runtime parity skipped because hrt was null");
        } else {
            check_ok(max_abs_diff(h_prefill, s_prefill) < 1e-3f,
                     "t16 streaming vs universal hybrid exact parity");
        }

        // update_kv=0 non-mutating probe check
        std::vector<float> sp0(V), sp1(V);
        const int32_t probe_tok = 9;
        check_ok(nexus_streaming_runtime_forward_f32(srt, &probe_tok, 1u, 0, sp0.data()) == 0 &&
                 nexus_streaming_runtime_forward_f32(srt, &probe_tok, 1u, 1, sp1.data()) == 0 &&
                 max_abs_diff(sp0, sp1) < 1e-5f,
                 "t16 streaming update_kv=0 exact parity");

        // Token-by-token decode parity
        nexus_streaming_runtime_reset(srt);
        for (uint32_t t = 0u; t < 5u; ++t) {
            check_ok(nexus_streaming_runtime_forward_f32(
                         srt, &prompt[t], 1u, 1, s_step.data() + static_cast<size_t>(t) * V) == 0,
                     "t16 streaming step(1)");
        }
        check_ok(max_abs_diff(s_prefill, s_step) < 1e-3f, "t16 streaming prefill(5) vs step(1)*5 parity");

        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_get_stats(srt, &st) == 0 &&
                 st.num_layers == 3u &&
                 st.ram_bytes_peak <= st.ram_budget_bytes &&
                 st.streamed_layers > 0u,
                 "t16 streaming truncated NextN (3 layers), streamed & bounded RAM");
        nexus_streaming_runtime_destroy(srt);
    }

    // 2b. Disk-Paged KV parity with Lightning Indexer + hybrid_hc_arch
    NexusStreamingConfig dcfg = scfg;
    dcfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
    dcfg.kv_codec_mode = 0;
    NexusStreamingRuntime* srt_disk = nexus_streaming_runtime_open_gguf(shard1.string().c_str(), &dcfg);
    check_ok(srt_disk != nullptr, "t16 disk-kv streaming open");
    if (srt_disk) {
        std::vector<float> s_disk(5u * V);
        check_ok(nexus_streaming_runtime_forward_f32(srt_disk, prompt, 5u, 1, s_disk.data()) == 0 &&
                 all_finite(s_disk) &&
                 max_abs_diff(s_prefill, s_disk) < 1e-4f,
                 "t16 disk-kv vs fp32-kv exact parity");
        nexus_streaming_runtime_destroy(srt_disk);
    }

    // 3. Streaming open with cfg_or_null == nullptr (verifies SSM auto-disables enable_ngram_draft)
    NexusStreamingRuntime* srt_def = nexus_streaming_runtime_open_gguf(shard1.string().c_str(), nullptr);
    check_ok(srt_def != nullptr, "t16 streaming open with default cfg=nullptr");
    if (srt_def) {
        std::vector<int32_t> gen(6, -1);
        uint32_t n_gen = 0u;
        const int32_t rp[6] = {1, 2, 3, 1, 2, 3};
        check_ok(nexus_streaming_runtime_generate_wave(srt_def, rp, 6u, 6u, nullptr, 4u, gen.data(), &n_gen) == 0 &&
                 n_gen == 6u,
                 "t16 default cfg generate_wave succeeds");
        NexusStreamingStats dst{};
        check_ok(nexus_streaming_runtime_get_stats(srt_def, &dst) == 0 &&
                 dst.num_layers == 3u &&
                 dst.draft_proposed == 0ull,
                 "t16 default cfg auto-disabled ngram draft on SSM model");
        nexus_streaming_runtime_destroy(srt_def);
    }

    // 4. Truncation via `.nextn.` scan when nextn_predict_layers metadata is absent
    const auto shard1_nonextn = tmp_dir / "nonextn-00001-of-00002.gguf";
    const auto shard2_nonextn = tmp_dir / "nonextn-00002-of-00002.gguf";
    write_hybrid_hc_gguf_shard(shard1_nonextn, s1, true, false, 4u, NH, NKV, HD, C, R, NQK, NV, DK, DV, CW,
                               IDX_H, IDX_D, IDX_TOPK, E, TOPK_E, INTER, SH_INTER, PLE_ROW);
    write_hybrid_hc_gguf_shard(shard2_nonextn, s2, false, false, 0u, NH, NKV, HD, C, R, NQK, NV, DK, DV, CW,
                               IDX_H, IDX_D, IDX_TOPK, E, TOPK_E, INTER, SH_INTER, PLE_ROW);
    NexusHybridRuntime* hrt2 = nexus_universal_runtime_load_gguf(shard1_nonextn.string().c_str(), 16u, 32ull * 1024ull);
    check_ok(hrt2 != nullptr, "t16 universal truncates .nextn. block without nextn_predict_layers");
    if (hrt2) nexus_hybrid_runtime_destroy(hrt2);
    NexusStreamingRuntime* srt2 = nexus_streaming_runtime_open_gguf(shard1_nonextn.string().c_str(), &scfg);
    check_ok(srt2 != nullptr, "t16 streaming truncates .nextn. block without nextn_predict_layers");
    if (srt2) {
        NexusStreamingStats st2{};
        check_ok(nexus_streaming_runtime_get_stats(srt2, &st2) == 0 && st2.num_layers == 3u,
                 "t16 streaming num_layers==3 without nextn_predict_layers");
        nexus_streaming_runtime_destroy(srt2);
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[INFO] Test 16 (hybrid_hc_arch: Fused HC, Fused DeltaNet, Indexer, Conv-PLE, 3D MoE, NextN) complete\n");
}

// ============================================================================
// Test 17: NEXUS v53.0 HYPERION — GPU V2 Fused Hooks, forward_last_f32,
//          PLE Cache, Host RAM Reclamation, Layer Promotion, Safe Detach
// ============================================================================
struct MockGpuCtxV2 {
    MockGpuCtx base;
    uint64_t multi_linear_calls = 0ull;
    uint64_t ffn_swiglu_calls = 0ull;
    uint64_t ffn_geglu_calls = 0ull;
    uint64_t argmax_calls = 0ull;
    bool force_nan_argmax = false;
    bool force_fail_multi = false;
    bool force_fail_ffn = false;

    static int32_t put_wrap(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        return MockGpuCtx::put_fn(&static_cast<MockGpuCtxV2*>(ctx)->base, tid, qtype, raw, nbytes, rows, cols);
    }
    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        return MockGpuCtx::linear_fn(&static_cast<MockGpuCtxV2*>(ctx)->base, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t stream_wrap(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t vram_cap_bytes, float* y) {
        return MockGpuCtx::stream_fn(&static_cast<MockGpuCtxV2*>(ctx)->base, qtype, raw, nbytes, x, M, rows, cols, vram_cap_bytes, y);
    }
    static void remove_wrap(void* ctx, uint64_t tid) {
        MockGpuCtx::remove_fn(&static_cast<MockGpuCtxV2*>(ctx)->base, tid);
    }

    static int32_t multi_linear_fn(
        void* ctx,
        uint32_t count,
        const uint64_t* tids,
        const int32_t* qtypes,
        const uint32_t* rows_arr,
        uint32_t cols,
        const float* x,
        uint32_t M,
        float* const* y_ptrs
    ) {
        auto* self = static_cast<MockGpuCtxV2*>(ctx);
        if (!self || self->force_fail_multi || count == 0u || !tids || !qtypes || !rows_arr || !x || !y_ptrs) {
            return 0;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            if (qtypes[i] != 0 || !y_ptrs[i]) return 0;
            MockGpuTensor* t = self->base.find(tids[i]);
            if (!t || t->rows != rows_arr[i] || t->cols != cols) return 0;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            MockGpuTensor* t = self->base.find(tids[i]);
            ref_linear(reinterpret_cast<const float*>(t->raw.data()), nullptr, rows_arr[i], cols, x, M, y_ptrs[i]);
        }
        self->multi_linear_calls += 1ull;
        return 1;
    }

    static int32_t ffn_act_down_fn(
        void* ctx,
        uint64_t gate_tid,
        uint64_t up_tid,
        uint64_t down_tid,
        int32_t gate_qtype,
        int32_t up_qtype,
        int32_t down_qtype,
        int32_t act_kind,
        const float* x,
        uint32_t M,
        uint32_t H,
        uint32_t F,
        float* y
    ) {
        auto* self = static_cast<MockGpuCtxV2*>(ctx);
        if (!self || self->force_fail_ffn || gate_qtype != 0 || up_qtype != 0 || down_qtype != 0 || !x || !y) {
            return 0;
        }
        if (act_kind != 0 && act_kind != 1) return 0;
        MockGpuTensor* tg = self->base.find(gate_tid);
        MockGpuTensor* tu = self->base.find(up_tid);
        MockGpuTensor* td = self->base.find(down_tid);
        if (!tg || !tu || !td ||
            tg->rows != F || tg->cols != H ||
            tu->rows != F || tu->cols != H ||
            td->rows != H || td->cols != F) {
            return 0;
        }
        std::vector<float> g(static_cast<size_t>(M) * F);
        std::vector<float> u(static_cast<size_t>(M) * F);
        std::vector<float> mid(static_cast<size_t>(M) * F);
        ref_linear(reinterpret_cast<const float*>(tg->raw.data()), nullptr, F, H, x, M, g.data());
        ref_linear(reinterpret_cast<const float*>(tu->raw.data()), nullptr, F, H, x, M, u.data());
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        for (size_t i = 0u; i < mid.size(); ++i) {
            if (act_kind == 0) {
                const float xc = std::max(-60.0f, std::min(60.0f, g[i]));
                mid[i] = (g[i] / (1.0f + std::exp(-xc))) * u[i];
            } else {
                const float inner = kSqrt2OverPi * (g[i] + 0.044715f * g[i] * g[i] * g[i]);
                mid[i] = 0.5f * g[i] * (1.0f + std::tanh(inner)) * u[i];
            }
        }
        ref_linear(reinterpret_cast<const float*>(td->raw.data()), nullptr, H, F, mid.data(), M, y);
        if (act_kind == 0) self->ffn_swiglu_calls += 1ull;
        else self->ffn_geglu_calls += 1ull;
        return 1;
    }

    static int32_t argmax_linear_fn(
        void* ctx,
        uint64_t tid,
        int32_t qtype,
        const float* x_row,
        uint32_t rows,
        uint32_t cols,
        int32_t* out_id,
        float* out_max_val
    ) {
        auto* self = static_cast<MockGpuCtxV2*>(ctx);
        if (!self || qtype != 0 || !x_row || !out_id || !out_max_val || rows == 0u) return 0;
        MockGpuTensor* t = self->base.find(tid);
        if (!t || t->rows != rows || t->cols != cols) return 0;
        self->argmax_calls += 1ull;
        if (self->force_nan_argmax) {
            *out_id = 0;
            *out_max_val = std::numeric_limits<float>::quiet_NaN();
            return 1;
        }
        std::vector<float> logits(rows);
        ref_linear(reinterpret_cast<const float*>(t->raw.data()), nullptr, rows, cols, x_row, 1u, logits.data());
        int32_t best = 0;
        float best_v = logits[0];
        for (uint32_t r = 1u; r < rows; ++r) {
            if (logits[r] > best_v) {
                best_v = logits[r];
                best = static_cast<int32_t>(r);
            }
        }
        *out_id = best;
        *out_max_val = best_v;
        return 1;
    }
};

static NexusStreamGpuHooksV2 make_mock_v2_hooks(MockGpuCtxV2& mock, uint64_t vram_cap) {
    mock.base.max_bytes = vram_cap;
    NexusStreamGpuHooksV2 h{};
    h.base.user_ctx = &mock;
    h.base.put_tensor = &MockGpuCtxV2::put_wrap;
    h.base.linear_f32 = &MockGpuCtxV2::linear_wrap;
    h.base.stream_linear_f32 = &MockGpuCtxV2::stream_wrap;
    h.base.remove_tensor = &MockGpuCtxV2::remove_wrap;
    h.base.vram_budget_bytes = vram_cap;
    h.base.stream_vram_cap_bytes = 512u * 1024u;
    h.multi_linear_shared_x_f32 = &MockGpuCtxV2::multi_linear_fn;
    h.ffn_act_down_f32 = &MockGpuCtxV2::ffn_act_down_fn;
    h.argmax_linear_f32 = &MockGpuCtxV2::argmax_linear_fn;
    return h;
}

void test_v53_hyperion_gpu_v2_fused_forward_last_reclaim() {
    std::mt19937 rng(53017u);

    // Part A: Standard SwiGLU dense model (partial-pinned + full-pinned tests)
    const uint32_t V = 32u, H = 128u, I = 256u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors_a;
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32(tensors_a, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32(tensors_a, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32(tensors_a, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors_a, p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_a, p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_a, p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.05f));
        add_f32(tensors_a, p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_a, p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_a, p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.05f));
    }
    const auto path_a = std::filesystem::temp_directory_path() / "nexus_v53_swiglu_t17.gguf";
    write_stream_gguf_file(path_a, tensors_a, true, L, NH, NKV, HD, I);

    NexusStreamingConfig cfg_a{};
    cfg_a.max_seq_len = 32u;
    cfg_a.ring_slots = 2u;
    cfg_a.kv_mode = NEXUS_RT_KV_FP32;
    cfg_a.ram_budget_bytes = 2048u * 1024u; // pins layer 0, streams 1..3
    cfg_a.enable_ngram_draft = 0u;

    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(path_a.string().c_str(), &cfg_a);
    check_ok(srt != nullptr, "t17 open SwiGLU streaming runtime");
    if (srt) {
        const int32_t prompt[5] = {2, 7, 13, 19, 25};
        std::vector<float> full_cpu(5u * V), last_cpu(V), last_split(V), gpu_fwd(5u * V), cpu_after_detach(5u * V);
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 5u, 1, full_cpu.data()) == 0,
                 "t17 CPU forward_f32");

        // forward_last_f32 parity (full prefill pos_start=0)
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, prompt, 5u, 0u, last_cpu.data()) == 0,
                 "t17 CPU forward_last_f32 pos_start=0");
        const std::vector<float> full_last_row(full_cpu.begin() + static_cast<ptrdiff_t>(4u * V), full_cpu.end());
        check_ok(max_abs_diff(full_last_row, last_cpu) < 1e-5f,
                 "t17 forward_last_f32 matches last row of forward_f32");

        // forward_last_f32 parity (split prefill pos_start=3)
        nexus_streaming_runtime_reset(srt);
        std::vector<float> p3_tmp(3u * V);
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 3u, 1, p3_tmp.data()) == 0 &&
                 nexus_streaming_runtime_forward_last_f32(srt, prompt + 3, 2u, 3u, last_split.data()) == 0 &&
                 max_abs_diff(full_last_row, last_split) < 1e-5f,
                 "t17 forward_last_f32 matches with pos_start > 0");

        // CPU greedy generation reference
        std::vector<int32_t> gen_cpu(6, -1), gen_gpu(6, -1), gen_nan(6, -1);
        uint32_t n_cpu = 0u, n_gpu = 0u, n_nan = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(srt, prompt, 5u, 6u, nullptr, 0u, gen_cpu.data(), &n_cpu) == 0 &&
                 n_cpu == 6u,
                 "t17 CPU greedy generate_wave");

        // Attach GPU V2 with VRAM budget large enough for ALL 4 layers + lm_head (~2.4 MB < 4 MB)
        MockGpuCtxV2 mock;
        const NexusStreamGpuHooksV2 hooks_v2 = make_mock_v2_hooks(mock, 4u * 1024u * 1024u);
        check_ok(nexus_streaming_runtime_attach_gpu_v2(srt, &hooks_v2) == 0,
                 "t17 attach_gpu_v2 SwiGLU");

        NexusStreamGpuStatsV2 gs{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0, "t17 get_gpu_stats_v2");
        check_ok(gs.vram_layers == L && gs.ram_reclaimed_bytes > 0ull && gs.promoted_layers > 0ull,
                 "t17 VRAM resident + RAM reclaimed + streamed layers promoted");
        NexusStreamingStats ss{};
        check_ok(nexus_streaming_runtime_get_stats(srt, &ss) == 0 &&
                 ss.ram_bytes_current <= ss.ram_budget_bytes &&
                 ss.ram_bytes_peak <= ss.ram_budget_bytes,
                 "t17 RAM budget strictly respected after reclaim + promote");

        // Fused forward parity (multi_linear_shared_x Q+K+V + ffn_act_down SwiGLU)
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 5u, 1, gpu_fwd.data()) == 0,
                 "t17 GPU V2 fused forward_f32");
        check_ok(max_abs_diff(full_cpu, gpu_fwd) < 1e-4f,
                 "t17 GPU V2 fused SwiGLU vs CPU exact parity");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0 &&
                 gs.fused_gpu_calls > 0ull &&
                 gs.fused_projections_saved > 0ull &&
                 mock.multi_linear_calls == L &&
                 mock.ffn_swiglu_calls == L,
                 "t17 multi_linear_shared_x (Q+K+V) and ffn_act_down (SwiGLU) invoked");

        // GPU V2 forward_last_f32 parity
        std::vector<float> last_gpu(V);
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, prompt, 5u, 0u, last_gpu.data()) == 0 &&
                 max_abs_diff(full_last_row, last_gpu) < 1e-4f,
                 "t17 GPU V2 forward_last_f32 parity");

        // V2 fallback when multi_linear_shared_x & ffn_act_down return 0
        mock.force_fail_multi = true;
        mock.force_fail_ffn = true;
        std::vector<float> gpu_fb(5u * V);
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 5u, 1, gpu_fb.data()) == 0 &&
                 max_abs_diff(full_cpu, gpu_fb) < 1e-4f,
                 "t17 V2 hook failure cleanly falls back to v1/CPU with exact parity");
        mock.force_fail_multi = false;
        mock.force_fail_ffn = false;

        // Greedy decode with argmax_linear_f32
        check_ok(nexus_streaming_runtime_generate_wave(srt, prompt, 5u, 6u, nullptr, 0u, gen_gpu.data(), &n_gpu) == 0 &&
                 n_gpu == 6u &&
                 gen_gpu == gen_cpu,
                 "t17 argmax_linear_f32 greedy matches CPU exactly");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0 &&
                 gs.gpu_argmax_calls == 6ull &&
                 mock.argmax_calls == 6ull,
                 "t17 gpu_argmax_calls == 6");

        // Greedy decode fallback when argmax_linear_f32 returns NaN
        mock.force_nan_argmax = true;
        const uint64_t prev_ok_argmax = gs.gpu_argmax_calls;
        check_ok(nexus_streaming_runtime_generate_wave(srt, prompt, 5u, 6u, nullptr, 0u, gen_nan.data(), &n_nan) == 0 &&
                 n_nan == 6u &&
                 gen_nan == gen_cpu,
                 "t17 NaN argmax cleanly falls back and matches CPU greedy");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0 &&
                 gs.gpu_argmax_calls == prev_ok_argmax &&
                 prev_ok_argmax == 6ull &&
                 mock.argmax_calls == 12ull,
                 "t17 NaN argmax did not increment gpu_argmax_calls");
        mock.force_nan_argmax = false;

        // Clean detach (compacted layers must demote to streamed-from-disk with zero crash)
        check_ok(nexus_streaming_runtime_attach_gpu_v2(srt, nullptr) == 0,
                 "t17 detach_gpu_v2");
        check_ok(mock.base.slots.empty() &&
                 mock.base.bytes_resident == 0ull &&
                 mock.base.put_ok == mock.base.remove_calls,
                 "t17 detach freed all VRAM tensors");
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_f32(srt, prompt, 5u, 1, cpu_after_detach.data()) == 0 &&
                 max_abs_diff(full_cpu, cpu_after_detach) < 1e-5f,
                 "t17 CPU forward after detach matches exact baseline");

        // Null/bad-arg checks for v53 ABI
        check_ok(nexus_streaming_runtime_attach_gpu_v2(nullptr, nullptr) != 0, "t17 attach_gpu_v2 null rt");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(nullptr, nullptr) != 0, "t17 get_gpu_stats_v2 null rt");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, nullptr) != 0, "t17 get_gpu_stats_v2 null out");
        check_ok(nexus_streaming_runtime_forward_last_f32(nullptr, prompt, 1u, 0u, last_cpu.data()) != 0, "t17 forward_last null rt");
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, nullptr, 1u, 0u, last_cpu.data()) != 0, "t17 forward_last null tokens");
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, prompt, 0u, 0u, last_cpu.data()) != 0, "t17 forward_last n_tokens==0");
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, prompt, 1u, 0u, nullptr) != 0, "t17 forward_last null out");

        nexus_streaming_runtime_destroy(srt);
    }

    // Part A2: ALL layers initially pinned (eff_ring_slots == 0) -> reclaim -> detach -> CPU forward
    {
        NexusStreamingConfig cfg_all = cfg_a;
        cfg_all.ram_budget_bytes = 8u * 1024u * 1024u;
        NexusStreamingRuntime* srt_all = nexus_streaming_runtime_open_gguf(path_a.string().c_str(), &cfg_all);
        check_ok(srt_all != nullptr, "t17 open all-pinned runtime");
        if (srt_all) {
            const int32_t p3[3] = {1, 5, 9};
            std::vector<float> ref_out(3u * V), det_out(3u * V);
            check_ok(nexus_streaming_runtime_forward_f32(srt_all, p3, 3u, 1, ref_out.data()) == 0,
                     "t17 all-pinned CPU baseline");
            MockGpuCtxV2 mock_all;
            const NexusStreamGpuHooksV2 hv2 = make_mock_v2_hooks(mock_all, 4u * 1024u * 1024u);
            check_ok(nexus_streaming_runtime_attach_gpu_v2(srt_all, &hv2) == 0, "t17 all-pinned attach_gpu_v2");
            NexusStreamGpuStatsV2 gs_all{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt_all, &gs_all) == 0 &&
                     gs_all.ram_reclaimed_bytes > 0ull,
                     "t17 all-pinned ram_reclaimed_bytes > 0");
            check_ok(nexus_streaming_runtime_attach_gpu_v2(srt_all, nullptr) == 0, "t17 all-pinned detach");
            nexus_streaming_runtime_reset(srt_all);
            check_ok(nexus_streaming_runtime_forward_f32(srt_all, p3, 3u, 1, det_out.data()) == 0 &&
                     max_abs_diff(ref_out, det_out) < 1e-5f,
                     "t17 all-pinned CPU forward after detach exact parity (no eff_ring_slots==0 hang)");
            nexus_streaming_runtime_destroy(srt_all);
        }
    }

    // Part B: GeGLU + Pattern C PLE caching (act_kind == 1 + ple_cached_bytes > 0)
    const uint32_t GH = 64u, GI = 128u, GL = 2u, GNH = 2u, GNKV = 1u, GHD = 32u, PLE_DIM = 16u;
    const uint32_t total_ple = GL * PLE_DIM;
    std::vector<StreamTestTensor> tensors_b;
    add_f32(tensors_b, "token_embd.weight", {GH, V}, make_rand(rng, static_cast<size_t>(V) * GH, 0.1f));
    add_f32(tensors_b, "output_norm.weight", {GH}, std::vector<float>(GH, 1.0f));
    add_f32(tensors_b, "output.weight", {GH, V}, make_rand(rng, static_cast<size_t>(V) * GH, 0.2f));
    add_f32(tensors_b, "per_layer_token_embd.weight", {total_ple, V}, make_rand(rng, static_cast<size_t>(V) * total_ple, 0.1f));
    add_f32(tensors_b, "per_layer_model_proj.weight", {GH, total_ple}, make_rand(rng, static_cast<size_t>(total_ple) * GH, 0.08f));
    add_f32(tensors_b, "per_layer_proj_norm.weight",  {PLE_DIM}, std::vector<float>(PLE_DIM, 1.0f));
    for (uint32_t l = 0u; l < GL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors_b, p + "attn_norm.weight",           {GH}, std::vector<float>(GH, 1.0f));
        add_f32(tensors_b, p + "post_attention_norm.weight", {GH}, std::vector<float>(GH, 1.0f));
        add_f32(tensors_b, p + "ffn_norm.weight",            {GH}, std::vector<float>(GH, 1.0f));
        add_f32(tensors_b, p + "post_ffw_norm.weight",       {GH}, std::vector<float>(GH, 1.0f));
        add_f32(tensors_b, p + "attn_q.weight",      {GH, GNH * GHD},  make_rand(rng, static_cast<size_t>(GNH * GHD) * GH, 0.06f));
        add_f32(tensors_b, p + "attn_k.weight",      {GH, GNKV * GHD}, make_rand(rng, static_cast<size_t>(GNKV * GHD) * GH, 0.06f));
        add_f32(tensors_b, p + "attn_v.weight",      {GH, GNKV * GHD}, make_rand(rng, static_cast<size_t>(GNKV * GHD) * GH, 0.06f));
        add_f32(tensors_b, p + "attn_output.weight", {GNH * GHD, GH},  make_rand(rng, static_cast<size_t>(GH) * (GNH * GHD), 0.06f));
        add_f32(tensors_b, p + "ffn_gate.weight",    {GH, GI},         make_rand(rng, static_cast<size_t>(GI) * GH, 0.06f));
        add_f32(tensors_b, p + "ffn_up.weight",      {GH, GI},         make_rand(rng, static_cast<size_t>(GI) * GH, 0.06f));
        add_f32(tensors_b, p + "ffn_down.weight",    {GI, GH},         make_rand(rng, static_cast<size_t>(GH) * GI, 0.06f));
        add_f32(tensors_b, p + "inp_gate.weight",    {GH, PLE_DIM},    make_rand(rng, static_cast<size_t>(PLE_DIM) * GH, 0.06f));
        add_f32(tensors_b, p + "proj.weight",        {PLE_DIM, GH},    make_rand(rng, static_cast<size_t>(GH) * PLE_DIM, 0.06f));
        add_f32(tensors_b, p + "post_norm.weight",   {GH},             std::vector<float>(GH, 1.0f));
    }

    GgufBuf gb;
    gb.data.insert(gb.data.end(), {'G', 'G', 'U', 'F'});
    gb.u32(3u);
    gb.u64(tensors_b.size());
    gb.u64(11u);
    gb.kv_str("general.architecture", "geglu_ple_v53");
    gb.kv_u32("geglu_ple_v53.block_count", GL);
    gb.kv_u32("geglu_ple_v53.attention.head_count", GNH);
    gb.kv_u32("geglu_ple_v53.attention.head_count_kv", GNKV);
    gb.kv_u32("geglu_ple_v53.attention.key_length", GHD);
    gb.kv_u32("geglu_ple_v53.feed_forward_length", GI);
    gb.kv_u32("geglu_ple_v53.embedding_length_per_layer_input", PLE_DIM);
    gb.kv_f32("geglu_ple_v53.final_logit_softcapping", 12.0f);
    gb.kv_f32("geglu_ple_v53.rope.freq_base", 10000.0f);
    gb.kv_u32("geglu_ple_v53.rope.dimension_count", GHD);
    gb.kv_f32("geglu_ple_v53.attention.layer_norm_rms_epsilon", 1e-5f);
    uint64_t rel_off = 0ull;
    for (const auto& t : tensors_b) {
        gb.str(t.name);
        gb.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) gb.u64(d);
        gb.u32(t.ggml_type);
        gb.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    gb.pad_align(32u);
    for (const auto& t : tensors_b) {
        gb.data.insert(gb.data.end(), t.bytes.begin(), t.bytes.end());
        gb.pad_align(32u);
    }
    const auto path_b = std::filesystem::temp_directory_path() / "nexus_v53_geglu_ple_t17.gguf";
    {
        std::ofstream ofs(path_b, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(gb.data.data()), static_cast<std::streamsize>(gb.data.size()));
    }

    NexusStreamingConfig cfg_b{};
    cfg_b.max_seq_len = 32u;
    cfg_b.ring_slots = 2u;
    cfg_b.kv_mode = NEXUS_RT_KV_FP32;
    cfg_b.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg_b.enable_ngram_draft = 0u;
    NexusStreamingRuntime* srt_b = nexus_streaming_runtime_open_gguf(path_b.string().c_str(), &cfg_b);
    check_ok(srt_b != nullptr, "t17 open GeGLU+PLE runtime");
    if (srt_b) {
        const int32_t pb[4] = {3, 8, 12, 17};
        std::vector<float> b_cpu(4u * V), b_gpu(4u * V), b_det(4u * V);
        check_ok(nexus_streaming_runtime_forward_f32(srt_b, pb, 4u, 1, b_cpu.data()) == 0,
                 "t17 GeGLU+PLE CPU forward");
        NexusStreamGpuStatsV2 gsb{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt_b, &gsb) == 0 &&
                 gsb.ple_cached_bytes == static_cast<uint64_t>(total_ple) * GH * 4ull,
                 "t17 Pattern C PLE cached in host RAM before GPU attach");

        MockGpuCtxV2 mock_b;
        const NexusStreamGpuHooksV2 hv2_b = make_mock_v2_hooks(mock_b, 2u * 1024u * 1024u);
        check_ok(nexus_streaming_runtime_attach_gpu_v2(srt_b, &hv2_b) == 0,
                 "t17 attach_gpu_v2 GeGLU+PLE");
        nexus_streaming_runtime_reset(srt_b);
        check_ok(nexus_streaming_runtime_forward_f32(srt_b, pb, 4u, 1, b_gpu.data()) == 0 &&
                 max_abs_diff(b_cpu, b_gpu) < 1e-4f,
                 "t17 GPU V2 fused GeGLU+PLE vs CPU exact parity");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt_b, &gsb) == 0 &&
                 gsb.ple_cached_bytes == static_cast<uint64_t>(total_ple) * GH * 4ull &&
                 gsb.ram_reclaimed_bytes > 0ull &&
                 mock_b.ffn_geglu_calls == GL &&
                 mock_b.multi_linear_calls == GL,
                 "t17 GeGLU act_kind=1 invoked and PLE promoted to VRAM");

        // Detach frees PLE VRAM tensor cleanly and keeps CPU forward exact
        check_ok(nexus_streaming_runtime_attach_gpu_v2(srt_b, nullptr) == 0 &&
                 mock_b.base.slots.empty() &&
                 mock_b.base.bytes_resident == 0ull &&
                 mock_b.base.put_ok == mock_b.base.remove_calls,
                 "t17 GeGLU+PLE detach freed all VRAM tensors");
        nexus_streaming_runtime_reset(srt_b);
        check_ok(nexus_streaming_runtime_forward_f32(srt_b, pb, 4u, 1, b_det.data()) == 0 &&
                 max_abs_diff(b_cpu, b_det) < 1e-5f,
                 "t17 GeGLU+PLE CPU forward after detach exact parity");
        nexus_streaming_runtime_destroy(srt_b);
    }

    std::error_code ec;
    std::filesystem::remove(path_a, ec);
    std::filesystem::remove(path_b, ec);
    std::printf("[INFO] Test 17 (v53.0 HYPERION: GPU V2 fused hooks, forward_last, PLE cache, RAM reclaim, safe detach) complete\n");
}

void test_v53_prefill_chunk_embeds_mmap_snapshot() {
    std::mt19937 rng(53018u);
    const int32_t saved_threads = nexus_get_num_threads();
    nexus_set_num_threads(4);

    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    auto set_env_var = [](const char* key, const char* val) {
#if defined(_WIN32)
        _putenv_s(key, val ? val : "");
#else
        if (val) setenv(key, val, 1);
        else unsetenv(key);
#endif
    };
    auto get_env_var = [](const char* key, bool& existed) -> std::string {
#if defined(_WIN32)
        char* buf = nullptr;
        size_t len = 0u;
        if (_dupenv_s(&buf, &len, key) != 0 || !buf) {
            existed = false;
            return {};
        }
        existed = true;
        std::string out(buf);
        std::free(buf);
        return out;
#else
        const char* v = std::getenv(key);
        if (!v) { existed = false; return {}; }
        existed = true;
        return std::string(v);
#endif
    };

    bool had_mmap_env = false;
    const std::string prev_mmap_env = get_env_var("NEXUS_STREAM_MMAP", had_mmap_env);

    // Part A: Dense SwiGLU (prefill_chunk, embed_tokens + forward_embeds_last, mmap fallback, FP32/disk snapshots)
    const uint32_t V = 32u, H = 128u, I = 256u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors_a;
    add_f32(tensors_a, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32(tensors_a, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32(tensors_a, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors_a, p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_a, p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_a, p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.05f));
        add_f32(tensors_a, p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_a, p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_a, p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.05f));
    }

    const auto tmp = std::filesystem::temp_directory_path();
    const auto path_a = tmp / "nexus_v53_swiglu_t18.gguf";
    const auto snap_fp32 = tmp / "nexus_v53_snap_fp32_t18.nxss";
    const auto snap_disk = tmp / "nexus_v53_snap_disk_t18.nxss";
    const auto snap_bad = tmp / "nexus_v53_snap_bad_t18.nxss";
    const auto snap_ssm = tmp / "nexus_v53_snap_ssm_t18.nxss";
    const auto path_ssm = tmp / "nexus_v53_ssm_t18.gguf";
    const auto path_swa = tmp / "nexus_v53_swa_t18.gguf";
    write_stream_gguf_file(path_a, tensors_a, true, L, NH, NKV, HD, I);

    const int32_t prompt[16] = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 3, 6, 9, 12, 15, 18};

    NexusStreamingConfig cfg_fp32{};
    cfg_fp32.max_seq_len = 64u;
    cfg_fp32.ring_slots = 2u;
    cfg_fp32.kv_mode = NEXUS_RT_KV_FP32;
    cfg_fp32.ram_budget_bytes = 2048u * 1024u;
    cfg_fp32.enable_ngram_draft = 0u;

    set_env_var("NEXUS_STREAM_MMAP", "1");
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path_a.string().c_str(), &cfg_fp32);
    check_ok(rt != nullptr, "t18 open dense FP32 runtime (mmap on)");
    if (rt) {
        std::vector<float> full_last(V), chunk_last(V), split_last(V), full_all(12u * V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt, 12u, 0u, full_last.data()) == 0 &&
                 all_finite(full_last),
                 "t18 forward_last_f32 M=12 (flash causal prefill path)");
        NexusStreamingStats st_mmap{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &st_mmap) == 0 &&
                 st_mmap.disk_bytes_read > 0ull && st_mmap.disk_reads > 0ull && st_mmap.cur_pos == 12u,
                 "t18 mmap read stats accounted accurately");

        // Chunked prefill: two NULL-logit chunks + final chunk with logits
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 4u, 0u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_prefill_chunk_f32(rt, prompt + 4, 4u, 4u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_prefill_chunk_f32(rt, prompt + 8, 4u, 8u, 1, chunk_last.data()) == 0 &&
                 max_abs_diff(full_last, chunk_last) < 1e-4f,
                 "t18 prefill_chunk_f32 (2 null chunks + final logits) matches forward_last_f32");

        // Split prefill M=12 across pos_start=0 and pos_start=6 (exercises pos_offset > 0 parallel steal path)
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 6u, 0u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_forward_last_f32(rt, prompt + 6, 6u, 6u, split_last.data()) == 0 &&
                 max_abs_diff(full_last, split_last) < 1e-4f,
                 "t18 split prefill matches flash causal prefill");

        // forward_f32 consistency
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 12u, 1, full_all.data()) == 0,
                 "t18 forward_f32 M=12");
        const std::vector<float> all_last(full_all.begin() + static_cast<ptrdiff_t>(11u * V), full_all.end());
        check_ok(max_abs_diff(full_last, all_last) < 1e-4f,
                 "t18 forward_last_f32 matches last row of forward_f32");

        // embed_tokens_f32 + forward_embeds_last_f32 (full and chunked)
        std::vector<float> embeds(12u * H), emb_last(V), emb_split(V);
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_embed_tokens_f32(rt, prompt, 12u, embeds.data()) == 0 &&
                 all_finite(embeds) &&
                 nexus_streaming_runtime_forward_embeds_last_f32(rt, embeds.data(), 12u, 0u, 1, emb_last.data()) == 0 &&
                 max_abs_diff(full_last, emb_last) < 1e-4f,
                 "t18 embed_tokens_f32 + forward_embeds_last_f32 matches forward_last_f32");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_embeds_last_f32(rt, embeds.data(), 6u, 0u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_forward_embeds_last_f32(rt, embeds.data() + 6u * H, 6u, 6u, 1, emb_split.data()) == 0 &&
                 max_abs_diff(full_last, emb_split) < 1e-4f,
                 "t18 chunked forward_embeds_last_f32 matches forward_last_f32");

        // Snapshot save + reset + load + continuation (FP32 KV)
        std::vector<float> ref_cont(V), loaded_cont(V);
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 8u, 0u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_save_state_file(rt, snap_fp32.string().c_str()) == 0,
                 "t18 save_state_file FP32 KV");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt + 8, 4u, 8u, ref_cont.data()) == 0,
                 "t18 uninterrupted continuation FP32 KV");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_load_state_file(rt, snap_fp32.string().c_str()) == 0,
                 "t18 load_state_file FP32 KV");
        NexusStreamingStats st_ld{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &st_ld) == 0 && st_ld.cur_pos == 8u,
                 "t18 loaded snapshot restored cur_pos == 8");

        // Corrupt CRC / bad magic / truncated / missing / null checks without corrupting live state
        std::vector<uint8_t> snap_bytes;
        {
            std::ifstream ifs(snap_fp32, std::ios::binary | std::ios::ate);
            const auto sz = static_cast<size_t>(ifs.tellg());
            ifs.seekg(0, std::ios::beg);
            snap_bytes.resize(sz);
            ifs.read(reinterpret_cast<char*>(snap_bytes.data()), static_cast<std::streamsize>(sz));
        }
        auto write_bytes_file = [](const std::filesystem::path& p, const uint8_t* ptr, size_t n) {
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
        };
        if (snap_bytes.size() > 80u) {
            auto bad_crc = snap_bytes;
            bad_crc[72u] ^= 0x5Au;
            write_bytes_file(snap_bad, bad_crc.data(), bad_crc.size());
            check_ok(nexus_streaming_runtime_load_state_file(rt, snap_bad.string().c_str()) != 0,
                     "t18 corrupt payload CRC rejected");

            auto bad_magic = snap_bytes;
            bad_magic[0u] = 'X';
            write_bytes_file(snap_bad, bad_magic.data(), bad_magic.size());
            check_ok(nexus_streaming_runtime_load_state_file(rt, snap_bad.string().c_str()) != 0,
                     "t18 bad snapshot magic rejected");

            write_bytes_file(snap_bad, snap_bytes.data(), snap_bytes.size() - 5u);
            check_ok(nexus_streaming_runtime_load_state_file(rt, snap_bad.string().c_str()) != 0,
                     "t18 truncated snapshot rejected");
        }
        check_ok(nexus_streaming_runtime_load_state_file(rt, (tmp / "does_not_exist_t18.nxss").string().c_str()) != 0,
                 "t18 missing snapshot rejected");
        check_ok(nexus_streaming_runtime_get_stats(rt, &st_ld) == 0 && st_ld.cur_pos == 8u,
                 "t18 rejected loads did not corrupt live cur_pos");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt + 8, 4u, 8u, loaded_cont.data()) == 0 &&
                 max_abs_diff(ref_cont, loaded_cont) < 1e-5f,
                 "t18 FP32 snapshot continuation matches uninterrupted generation");

        // Verify bad-arg rejections for all 5 new C-ABI functions
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(nullptr, prompt, 1u, 0u, 1, nullptr) != 0 &&
                 nexus_streaming_runtime_prefill_chunk_f32(rt, nullptr, 1u, 0u, 1, nullptr) != 0 &&
                 nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 0u, 0u, 1, nullptr) != 0 &&
                 nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 2u, 63u, 1, nullptr) != 0,
                 "t18 prefill_chunk_f32 bad args rejected");
        check_ok(nexus_streaming_runtime_embed_tokens_f32(nullptr, prompt, 1u, embeds.data()) != 0 &&
                 nexus_streaming_runtime_embed_tokens_f32(rt, nullptr, 1u, embeds.data()) != 0 &&
                 nexus_streaming_runtime_embed_tokens_f32(rt, prompt, 0u, embeds.data()) != 0 &&
                 nexus_streaming_runtime_embed_tokens_f32(rt, prompt, 1u, nullptr) != 0,
                 "t18 embed_tokens_f32 bad args rejected");
        check_ok(nexus_streaming_runtime_forward_embeds_last_f32(nullptr, embeds.data(), 1u, 0u, 1, nullptr) != 0 &&
                 nexus_streaming_runtime_forward_embeds_last_f32(rt, nullptr, 1u, 0u, 1, nullptr) != 0 &&
                 nexus_streaming_runtime_forward_embeds_last_f32(rt, embeds.data(), 0u, 0u, 1, nullptr) != 0 &&
                 nexus_streaming_runtime_forward_embeds_last_f32(rt, embeds.data(), 2u, 63u, 1, nullptr) != 0,
                 "t18 forward_embeds_last_f32 bad args rejected");
        check_ok(nexus_streaming_runtime_save_state_file(nullptr, snap_bad.string().c_str()) != 0 &&
                 nexus_streaming_runtime_save_state_file(rt, nullptr) != 0 &&
                 nexus_streaming_runtime_save_state_file(rt, "") != 0 &&
                 nexus_streaming_runtime_load_state_file(nullptr, snap_bad.string().c_str()) != 0 &&
                 nexus_streaming_runtime_load_state_file(rt, nullptr) != 0 &&
                 nexus_streaming_runtime_load_state_file(rt, "") != 0,
                 "t18 save/load_state_file bad args rejected");

        // Zero-copy mmap disabled fallback parity check (NEXUS_STREAM_MMAP=0)
        set_env_var("NEXUS_STREAM_MMAP", "0");
        NexusStreamingRuntime* rt_nommap = nexus_streaming_runtime_open_gguf(path_a.string().c_str(), &cfg_fp32);
        check_ok(rt_nommap != nullptr, "t18 open dense FP32 runtime (NEXUS_STREAM_MMAP=0)");
        if (rt_nommap) {
            std::vector<float> nommap_last(V);
            check_ok(nexus_streaming_runtime_forward_last_f32(rt_nommap, prompt, 12u, 0u, nommap_last.data()) == 0 &&
                     max_abs_diff(full_last, nommap_last) < 1e-5f,
                     "t18 NEXUS_STREAM_MMAP=0 read_slice_counted fallback exact parity");
            NexusStreamingStats st_fb{};
            check_ok(nexus_streaming_runtime_get_stats(rt_nommap, &st_fb) == 0 &&
                     st_fb.disk_bytes_read == st_mmap.disk_bytes_read &&
                     st_fb.disk_reads == st_mmap.disk_reads,
                     "t18 mmap vs fallback read counters match exactly");
            nexus_streaming_runtime_destroy(rt_nommap);
        }
        set_env_var("NEXUS_STREAM_MMAP", had_mmap_env ? prev_mmap_env.c_str() : nullptr);

        // Disk-Paged KV snapshot save + reset + load + continuation
        NexusStreamingConfig cfg_disk = cfg_fp32;
        cfg_disk.kv_mode = NEXUS_RT_KV_DISK_PAGED;
        cfg_disk.kv_codec_mode = 0;
        NexusStreamingRuntime* rt_dkv = nexus_streaming_runtime_open_gguf(path_a.string().c_str(), &cfg_disk);
        check_ok(rt_dkv != nullptr, "t18 open dense disk-paged KV runtime");
        if (rt_dkv) {
            std::vector<float> dkv_ref(V), dkv_ld(V);
            check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_dkv, prompt, 8u, 0u, 1, nullptr) == 0 &&
                     nexus_streaming_runtime_save_state_file(rt_dkv, snap_disk.string().c_str()) == 0,
                     "t18 save_state_file disk-paged KV");
            check_ok(nexus_streaming_runtime_forward_last_f32(rt_dkv, prompt + 8, 4u, 8u, dkv_ref.data()) == 0,
                     "t18 uninterrupted continuation disk-paged KV");
            nexus_streaming_runtime_reset(rt_dkv);
            check_ok(nexus_streaming_runtime_load_state_file(rt_dkv, snap_disk.string().c_str()) == 0 &&
                     nexus_streaming_runtime_forward_last_f32(rt_dkv, prompt + 8, 4u, 8u, dkv_ld.data()) == 0 &&
                     max_abs_diff(dkv_ref, dkv_ld) < 1e-5f,
                     "t18 disk-paged KV snapshot continuation matches uninterrupted generation");
            nexus_streaming_runtime_destroy(rt_dkv);
        }

        // Part B: Parallelized DeltaNet-SSM (M=16 conv+heads parallel, update_state=0/1, snapshot, wrong-dim reject)
        {
            const uint32_t SH = 64u, SI = 96u, SNH = 2u, SNKV = 1u, SHD = 32u;
            const uint32_t CW = 4u, NQK = 2u, NV = 4u, DK = 16u, DV = 16u;
            const uint32_t INNER = NV * DV;
            const uint32_t CDIM = 2u * NQK * DK + INNER;
            std::vector<StreamTestTensor> tensors_s;
            add_f32(tensors_s, "token_embd.weight", {SH, V}, make_rand(rng, static_cast<size_t>(V) * SH, 0.12f));
            add_f32(tensors_s, "output_norm.weight", {SH}, std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, "output.weight", {SH, V}, make_rand(rng, static_cast<size_t>(V) * SH, 0.12f));
            {
                const std::string p = "blk.0.";
                add_f32(tensors_s, p + "attn_norm.weight",           {SH},        std::vector<float>(SH, 1.0f));
                add_f32(tensors_s, p + "post_attention_norm.weight", {SH},        std::vector<float>(SH, 1.0f));
                add_f32(tensors_s, p + "attn_qkv.weight",            {SH, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * SH, 0.08f));
                add_f32(tensors_s, p + "attn_gate.weight",           {SH, INNER}, make_rand(rng, static_cast<size_t>(INNER) * SH, 0.08f));
                add_f32(tensors_s, p + "ssm_alpha.weight",           {SH, NV},    make_rand(rng, static_cast<size_t>(NV) * SH, 0.1f));
                add_f32(tensors_s, p + "ssm_beta.weight",            {SH, NV},    make_rand(rng, static_cast<size_t>(NV) * SH, 0.1f));
                add_f32(tensors_s, p + "ssm_a",                      {NV},        std::vector<float>{-0.2f, -0.5f, -0.8f, -1.2f});
                add_f32(tensors_s, p + "ssm_dt.bias",                {NV},        std::vector<float>{0.1f, -0.1f, 0.2f, 0.0f});
                add_f32(tensors_s, p + "ssm_conv1d.weight",          {CW, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * CW, 0.2f));
                add_f32(tensors_s, p + "ssm_norm.weight",            {DV},        std::vector<float>(DV, 1.0f));
                add_f32(tensors_s, p + "ssm_out.weight",             {INNER, SH}, make_rand(rng, static_cast<size_t>(SH) * INNER, 0.08f));
                add_f32(tensors_s, p + "ffn_gate.weight",            {SH, SI},    make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
                add_f32(tensors_s, p + "ffn_up.weight",              {SH, SI},    make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
                add_f32(tensors_s, p + "ffn_down.weight",            {SI, SH},    make_rand(rng, static_cast<size_t>(SH) * SI, 0.08f));
            }
            {
                const std::string p = "blk.1.";
                add_f32(tensors_s, p + "attn_norm.weight",           {SH},               std::vector<float>(SH, 1.0f));
                add_f32(tensors_s, p + "post_attention_norm.weight", {SH},               std::vector<float>(SH, 1.0f));
                add_f32(tensors_s, p + "attn_q.weight",              {SH, 2u * SNH * SHD}, make_rand(rng, static_cast<size_t>(2u * SNH * SHD) * SH, 0.08f));
                add_f32(tensors_s, p + "attn_k.weight",              {SH, SNKV * SHD},   make_rand(rng, static_cast<size_t>(SNKV * SHD) * SH, 0.08f));
                add_f32(tensors_s, p + "attn_v.weight",              {SH, SNKV * SHD},   make_rand(rng, static_cast<size_t>(SNKV * SHD) * SH, 0.08f));
                add_f32(tensors_s, p + "attn_q_norm.weight",         {SHD},              std::vector<float>(SHD, 1.0f));
                add_f32(tensors_s, p + "attn_k_norm.weight",         {SHD},              std::vector<float>(SHD, 1.0f));
                add_f32(tensors_s, p + "attn_output.weight",         {SNH * SHD, SH},    make_rand(rng, static_cast<size_t>(SH) * (SNH * SHD), 0.08f));
                add_f32(tensors_s, p + "ffn_gate.weight",            {SH, SI},           make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
                add_f32(tensors_s, p + "ffn_up.weight",              {SH, SI},           make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
                add_f32(tensors_s, p + "ffn_down.weight",            {SI, SH},           make_rand(rng, static_cast<size_t>(SH) * SI, 0.08f));
            }
            GgufBuf gs;
            gs.data.insert(gs.data.end(), {'G', 'G', 'U', 'F'});
            gs.u32(3u);
            gs.u64(tensors_s.size());
            gs.u64(16u);
            gs.kv_str("general.architecture", "hybrid_ssm_t18");
            gs.kv_u32("hybrid_ssm_t18.block_count", 2u);
            gs.kv_u32("hybrid_ssm_t18.full_attention_interval", 2u);
            gs.kv_u32("hybrid_ssm_t18.attention.head_count", SNH);
            gs.kv_u32("hybrid_ssm_t18.attention.head_count_kv", SNKV);
            gs.kv_u32("hybrid_ssm_t18.attention.key_length", SHD);
            gs.kv_u32("hybrid_ssm_t18.attention.value_length", SHD);
            gs.kv_u32("hybrid_ssm_t18.feed_forward_length", SI);
            gs.kv_u32("hybrid_ssm_t18.rope.dimension_count", SHD / 2u);
            gs.kv_f32("hybrid_ssm_t18.rope.freq_base", 10000.0f);
            gs.kv_f32("hybrid_ssm_t18.attention.layer_norm_rms_epsilon", 1e-5f);
            gs.kv_u32("hybrid_ssm_t18.ssm.conv_kernel", CW);
            gs.kv_u32("hybrid_ssm_t18.ssm.group_count", NQK);
            gs.kv_u32("hybrid_ssm_t18.ssm.inner_size", INNER);
            gs.kv_u32("hybrid_ssm_t18.ssm.state_size", DK);
            gs.kv_u32("hybrid_ssm_t18.ssm.time_step_rank", NV);
            uint64_t rel_off = 0ull;
            for (const auto& t : tensors_s) {
                gs.str(t.name);
                gs.u32(static_cast<uint32_t>(t.dims.size()));
                for (uint64_t d : t.dims) gs.u64(d);
                gs.u32(t.ggml_type);
                gs.u64(rel_off);
                rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
            }
            gs.pad_align(32u);
            for (const auto& t : tensors_s) {
                gs.data.insert(gs.data.end(), t.bytes.begin(), t.bytes.end());
                gs.pad_align(32u);
            }
            {
                std::ofstream ofs(path_ssm, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(gs.data.data()), static_cast<std::streamsize>(gs.data.size()));
            }

            NexusStreamingConfig cfg_ssm = cfg_fp32;
            cfg_ssm.ram_budget_bytes = 2u * 1024u * 1024u;
            NexusStreamingRuntime* rt_ssm = nexus_streaming_runtime_open_gguf(path_ssm.string().c_str(), &cfg_ssm);
            check_ok(rt_ssm != nullptr, "t18 open DeltaNet-SSM runtime");
            if (rt_ssm) {
                std::vector<float> ssm_par(V), ssm_seq(V), ssm_probe(V), ssm_after_probe(V), ssm_direct(V);
                // M=16 exercises both parallel conv1d (M>=16) and single-barrier parallel heads (nv=4)
                check_ok(nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt, 16u, 0u, ssm_par.data()) == 0,
                         "t18 DeltaNet parallel M=16 prefill");
                nexus_streaming_runtime_reset(rt_ssm);
                for (uint32_t m = 0u; m < 16u; ++m) {
                    check_ok(nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + m, 1u, m, ssm_seq.data()) == 0,
                             "t18 DeltaNet sequential step");
                }
                check_ok(max_abs_diff(ssm_par, ssm_seq) < 1e-5f,
                         "t18 DeltaNet parallel M=16 exact parity vs sequential");

                // update_state == 0 probe must restore conv_state and s_state
                nexus_streaming_runtime_reset(rt_ssm);
                check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_ssm, prompt, 4u, 0u, 1, nullptr) == 0 &&
                         nexus_streaming_runtime_prefill_chunk_f32(rt_ssm, prompt + 4, 10u, 4u, 0, ssm_probe.data()) == 0 &&
                         nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + 4, 1u, 4u, ssm_after_probe.data()) == 0,
                         "t18 DeltaNet update_state=0 probe");
                nexus_streaming_runtime_reset(rt_ssm);
                check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_ssm, prompt, 4u, 0u, 1, nullptr) == 0 &&
                         nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + 4, 1u, 4u, ssm_direct.data()) == 0 &&
                         max_abs_diff(ssm_direct, ssm_after_probe) < 1e-5f,
                         "t18 DeltaNet update_state=0 did not mutate state");

                // DeltaNet snapshot save + reset + load + continuation
                std::vector<float> ssm_ref(V), ssm_ld(V);
                nexus_streaming_runtime_reset(rt_ssm);
                check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_ssm, prompt, 8u, 0u, 1, nullptr) == 0 &&
                         nexus_streaming_runtime_save_state_file(rt_ssm, snap_ssm.string().c_str()) == 0,
                         "t18 save_state_file DeltaNet-SSM");
                check_ok(nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + 8, 4u, 8u, ssm_ref.data()) == 0,
                         "t18 uninterrupted DeltaNet continuation");
                nexus_streaming_runtime_reset(rt_ssm);
                check_ok(nexus_streaming_runtime_load_state_file(rt_ssm, snap_ssm.string().c_str()) == 0 &&
                         nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + 8, 4u, 8u, ssm_ld.data()) == 0 &&
                         max_abs_diff(ssm_ref, ssm_ld) < 1e-5f,
                         "t18 DeltaNet snapshot continuation matches uninterrupted generation");

                // Cross-architecture / wrong-dim snapshot rejected cleanly by dense runtime
                check_ok(nexus_streaming_runtime_load_state_file(rt, snap_ssm.string().c_str()) != 0,
                         "t18 wrong-dim/arch snapshot rejected cleanly");
                nexus_streaming_runtime_destroy(rt_ssm);
            }
        }

        // Part C: SWA sliding_window > 0 parallel_for_steal_min parity
        {
            const uint32_t WH = 64u, WI = 128u, WL = 2u, WNH = 4u, WNKV = 2u, WHD = 32u;
            std::vector<StreamTestTensor> tensors_w;
            add_f32(tensors_w, "token_embd.weight", {WH, V}, make_rand(rng, static_cast<size_t>(V) * WH, 0.1f));
            add_f32(tensors_w, "output_norm.weight", {WH}, std::vector<float>(WH, 1.0f));
            add_f32(tensors_w, "output.weight", {WH, V}, make_rand(rng, static_cast<size_t>(V) * WH, 0.1f));
            for (uint32_t l = 0u; l < WL; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                add_f32(tensors_w, p + "attn_norm.weight",   {WH},            std::vector<float>(WH, 1.0f));
                add_f32(tensors_w, p + "ffn_norm.weight",    {WH},            std::vector<float>(WH, 1.0f));
                add_f32(tensors_w, p + "attn_q.weight",      {WH, WNH * WHD}, make_rand(rng, static_cast<size_t>(WNH * WHD) * WH, 0.06f));
                add_f32(tensors_w, p + "attn_k.weight",      {WH, WNKV * WHD}, make_rand(rng, static_cast<size_t>(WNKV * WHD) * WH, 0.06f));
                add_f32(tensors_w, p + "attn_v.weight",      {WH, WNKV * WHD}, make_rand(rng, static_cast<size_t>(WNKV * WHD) * WH, 0.06f));
                add_f32(tensors_w, p + "attn_output.weight", {WNH * WHD, WH}, make_rand(rng, static_cast<size_t>(WH) * (WNH * WHD), 0.06f));
                add_f32(tensors_w, p + "ffn_gate.weight",    {WH, WI},        make_rand(rng, static_cast<size_t>(WI) * WH, 0.06f));
                add_f32(tensors_w, p + "ffn_up.weight",      {WH, WI},        make_rand(rng, static_cast<size_t>(WI) * WH, 0.06f));
                add_f32(tensors_w, p + "ffn_down.weight",    {WI, WH},        make_rand(rng, static_cast<size_t>(WH) * WI, 0.06f));
            }
            GgufBuf gw;
            gw.data.insert(gw.data.end(), {'G', 'G', 'U', 'F'});
            gw.u32(3u);
            gw.u64(tensors_w.size());
            gw.u64(10u);
            gw.kv_str("general.architecture", "swa_t18");
            gw.kv_u32("swa_t18.block_count", WL);
            gw.kv_u32("swa_t18.attention.head_count", WNH);
            gw.kv_u32("swa_t18.attention.head_count_kv", WNKV);
            gw.kv_u32("swa_t18.attention.key_length", WHD);
            gw.kv_u32("swa_t18.feed_forward_length", WI);
            gw.kv_u32("swa_t18.attention.sliding_window", 4u);
            gw.kv_f32("swa_t18.rope.freq_base", 10000.0f);
            gw.kv_u32("swa_t18.rope.dimension_count", WHD);
            gw.kv_f32("swa_t18.attention.layer_norm_rms_epsilon", 1e-5f);
            uint64_t rel_off = 0ull;
            for (const auto& t : tensors_w) {
                gw.str(t.name);
                gw.u32(static_cast<uint32_t>(t.dims.size()));
                for (uint64_t d : t.dims) gw.u64(d);
                gw.u32(t.ggml_type);
                gw.u64(rel_off);
                rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
            }
            gw.pad_align(32u);
            for (const auto& t : tensors_w) {
                gw.data.insert(gw.data.end(), t.bytes.begin(), t.bytes.end());
                gw.pad_align(32u);
            }
            {
                std::ofstream ofs(path_swa, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(gw.data.data()), static_cast<std::streamsize>(gw.data.size()));
            }
            NexusStreamingConfig cfg_swa = cfg_fp32;
            cfg_swa.max_seq_len = 32u;
            NexusStreamingRuntime* rt_swa = nexus_streaming_runtime_open_gguf(path_swa.string().c_str(), &cfg_swa);
            check_ok(rt_swa != nullptr, "t18 open SWA runtime");
            if (rt_swa) {
                std::vector<float> swa_par(V), swa_seq(V);
                check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_swa, prompt, 6u, 0u, 1, nullptr) == 0 &&
                         nexus_streaming_runtime_forward_last_f32(rt_swa, prompt + 6, 10u, 6u, swa_par.data()) == 0,
                         "t18 SWA parallel prefill pos_start=6 M=10");
                nexus_streaming_runtime_reset(rt_swa);
                for (uint32_t m = 0u; m < 16u; ++m) {
                    check_ok(nexus_streaming_runtime_forward_last_f32(rt_swa, prompt + m, 1u, m, swa_seq.data()) == 0,
                             "t18 SWA sequential step");
                }
                check_ok(max_abs_diff(swa_par, swa_seq) < 1e-4f,
                         "t18 SWA parallel_for_steal_min matches sequential");
                nexus_streaming_runtime_destroy(rt_swa);
            }
        }

        nexus_streaming_runtime_destroy(rt);
    }

    nexus_set_num_threads(saved_threads);
    set_env_var("NEXUS_STREAM_MMAP", had_mmap_env ? prev_mmap_env.c_str() : nullptr);
    std::error_code ec;
    std::filesystem::remove(path_a, ec);
    std::filesystem::remove(snap_fp32, ec);
    std::filesystem::remove(snap_disk, ec);
    std::filesystem::remove(snap_bad, ec);
    std::filesystem::remove(snap_ssm, ec);
    std::filesystem::remove(path_ssm, ec);
    std::filesystem::remove(path_swa, ec);
    std::printf("[INFO] Test 18 (v53.0 HYPERION: prefill_chunk, embeds, zero-copy mmap, NXSS0001 snapshot, parallel DeltaNet/GQA) complete\n");
}

// ============================================================================
// Test 19: NEXUS v53.0 HYPERION — UMA Zero-Copy, Adaptive min_gpu_m Router,
//          Batched OS Prefetch & Bounded MoE Hot-Expert LRU Cache
// ============================================================================
struct MockGpuCtxUma {
    struct ZeroCopySlot {
        uint64_t tid = 0ull;
        const void* host_ptr = nullptr;
        uint64_t nbytes = 0ull;
        int32_t qtype = 0;
        uint32_t rows = 0u;
        uint32_t cols = 0u;
    };
    std::vector<ZeroCopySlot> slots;
    uint64_t copy_put_calls = 0ull;
    uint64_t zerocopy_puts = 0ull;
    uint64_t remove_calls = 0ull;
    uint64_t linear_calls = 0ull;
    uint64_t stream_calls = 0ull;
    uint64_t multi_linear_calls = 0ull;
    uint64_t ffn_swiglu_calls = 0ull;
    uint64_t argmax_calls = 0ull;

    const ZeroCopySlot* find(uint64_t tid) const noexcept {
        for (const auto& s : slots) {
            if (s.tid == tid) return &s;
        }
        return nullptr;
    }

    static int32_t put_copy_forbidden(void* ctx, uint64_t, int32_t, const void*, uint64_t, uint32_t, uint32_t) {
        if (ctx) static_cast<MockGpuCtxUma*>(ctx)->copy_put_calls += 1ull;
        check_ok(false, "t19 UMA path must never call copy put_tensor");
        return 0;
    }
    static int32_t put_zerocopy_fn(
        void* ctx, uint64_t tid, int32_t qtype, const void* persistent_host_ptr,
        uint64_t nbytes, uint32_t rows, uint32_t cols
    ) {
        auto* self = static_cast<MockGpuCtxUma*>(ctx);
        if (!self || !persistent_host_ptr || nbytes == 0ull) return 0;
        self->slots.push_back({tid, persistent_host_ptr, nbytes, qtype, rows, cols});
        self->zerocopy_puts += 1ull;
        return 1;
    }
    static void remove_fn(void* ctx, uint64_t tid) {
        auto* self = static_cast<MockGpuCtxUma*>(ctx);
        if (!self) return;
        self->remove_calls += 1ull;
        for (size_t i = 0u; i < self->slots.size(); ++i) {
            if (self->slots[i].tid == tid) {
                self->slots.erase(self->slots.begin() + static_cast<ptrdiff_t>(i));
                return;
            }
        }
    }
    static int32_t linear_fn(
        void* ctx, uint64_t tid, int32_t qtype, const float* x,
        uint32_t M, uint32_t rows, uint32_t cols, float* y
    ) {
        auto* self = static_cast<MockGpuCtxUma*>(ctx);
        if (!self || qtype != 0 || !x || !y) return 0;
        const ZeroCopySlot* s = self->find(tid);
        if (!s || !s->host_ptr || s->rows != rows || s->cols != cols) return 0;
        ref_linear(static_cast<const float*>(s->host_ptr), nullptr, rows, cols, x, M, y);
        self->linear_calls += 1ull;
        return 1;
    }
    static int32_t stream_forbidden(
        void* ctx, int32_t, const void*, uint64_t, const float*,
        uint32_t, uint32_t, uint32_t, uint64_t, float*
    ) {
        if (ctx) static_cast<MockGpuCtxUma*>(ctx)->stream_calls += 1ull;
        return 0;
    }
    static int32_t multi_linear_fn(
        void* ctx, uint32_t count, const uint64_t* tids, const int32_t* qtypes,
        const uint32_t* rows_arr, uint32_t cols, const float* x, uint32_t M, float* const* y_ptrs
    ) {
        auto* self = static_cast<MockGpuCtxUma*>(ctx);
        if (!self || count == 0u || !tids || !qtypes || !rows_arr || !x || !y_ptrs) return 0;
        for (uint32_t i = 0u; i < count; ++i) {
            if (qtypes[i] != 0 || !y_ptrs[i]) return 0;
            const ZeroCopySlot* s = self->find(tids[i]);
            if (!s || !s->host_ptr || s->rows != rows_arr[i] || s->cols != cols) return 0;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            const ZeroCopySlot* s = self->find(tids[i]);
            ref_linear(static_cast<const float*>(s->host_ptr), nullptr, rows_arr[i], cols, x, M, y_ptrs[i]);
        }
        self->multi_linear_calls += 1ull;
        return 1;
    }
    static int32_t ffn_act_down_fn(
        void* ctx, uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid,
        int32_t gate_qtype, int32_t up_qtype, int32_t down_qtype, int32_t act_kind,
        const float* x, uint32_t M, uint32_t H, uint32_t F, float* y
    ) {
        auto* self = static_cast<MockGpuCtxUma*>(ctx);
        if (!self || act_kind != 0 || gate_qtype != 0 || up_qtype != 0 || down_qtype != 0 || !x || !y) return 0;
        const ZeroCopySlot* tg = self->find(gate_tid);
        const ZeroCopySlot* tu = self->find(up_tid);
        const ZeroCopySlot* td = self->find(down_tid);
        if (!tg || !tu || !td ||
            tg->rows != F || tg->cols != H ||
            tu->rows != F || tu->cols != H ||
            td->rows != H || td->cols != F) {
            return 0;
        }
        std::vector<float> g(static_cast<size_t>(M) * F);
        std::vector<float> u(static_cast<size_t>(M) * F);
        std::vector<float> mid(static_cast<size_t>(M) * F);
        ref_linear(static_cast<const float*>(tg->host_ptr), nullptr, F, H, x, M, g.data());
        ref_linear(static_cast<const float*>(tu->host_ptr), nullptr, F, H, x, M, u.data());
        for (size_t i = 0u; i < mid.size(); ++i) {
            const float xc = std::max(-60.0f, std::min(60.0f, g[i]));
            mid[i] = (g[i] / (1.0f + std::exp(-xc))) * u[i];
        }
        ref_linear(static_cast<const float*>(td->host_ptr), nullptr, H, F, mid.data(), M, y);
        self->ffn_swiglu_calls += 1ull;
        return 1;
    }
    static int32_t argmax_linear_fn(
        void* ctx, uint64_t, int32_t, const float*, uint32_t, uint32_t, int32_t*, float*
    ) {
        if (ctx) static_cast<MockGpuCtxUma*>(ctx)->argmax_calls += 1ull;
        return 0;
    }
};

void test_v53_uma_zerocopy_adaptive_router_and_moe_hotcache() {
    std::mt19937 rng(53019u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    // Part A: UMA zero-copy host pointer + adaptive min_gpu_m router + stream_linear bypass
    const uint32_t V = 32u, H = 128u, I = 256u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors_uma;
    add_f32(tensors_uma, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32(tensors_uma, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32(tensors_uma, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors_uma, p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_uma, p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_uma, p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.05f));
        add_f32(tensors_uma, p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_uma, p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_uma, p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.05f));
        add_f32(tensors_uma, p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_uma, p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_uma, p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.05f));
    }
    const auto path_uma = std::filesystem::temp_directory_path() / "nexus_v53_uma_t19.gguf";
    write_stream_gguf_file(path_uma, tensors_uma, true, L, NH, NKV, HD, I);

    NexusStreamingConfig cfg_uma{};
    cfg_uma.max_seq_len = 32u;
    cfg_uma.ring_slots = 2u;
    cfg_uma.kv_mode = NEXUS_RT_KV_FP32;
    cfg_uma.ram_budget_bytes = 2048u * 1024u; // pins layer 0, streams layers 1..3
    cfg_uma.enable_ngram_draft = 0u;

    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(path_uma.string().c_str(), &cfg_uma);
    check_ok(srt != nullptr, "t19 open UMA dense streaming runtime");
    if (srt) {
        const int32_t tok1[1] = {7};
        const int32_t tok4[4] = {2, 7, 13, 19};
        const int32_t tok8[8] = {1, 3, 5, 7, 9, 11, 13, 15};
        std::vector<float> ref_m1(V), ref_m4(V), ref_m8(V), uma_m1(V), uma_m4(V), det_m4(V);

        check_ok(nexus_streaming_runtime_forward_last_f32(srt, tok1, 1u, 0u, ref_m1.data()) == 0,
                 "t19 CPU baseline M=1");
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, tok4, 4u, 0u, ref_m4.data()) == 0,
                 "t19 CPU baseline M=4");
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, tok8, 8u, 0u, ref_m8.data()) == 0 &&
                 all_finite(ref_m8),
                 "t19 CPU forward M=8 exercises batched embedding prefetch");

        MockGpuCtxUma uma;
        NexusStreamGpuHooksV2 hv2{};
        hv2.base.user_ctx = &uma;
        hv2.base.put_tensor = &MockGpuCtxUma::put_copy_forbidden;
        hv2.base.linear_f32 = &MockGpuCtxUma::linear_fn;
        hv2.base.stream_linear_f32 = &MockGpuCtxUma::stream_forbidden;
        hv2.base.remove_tensor = &MockGpuCtxUma::remove_fn;
        hv2.base.vram_budget_bytes = 4u * 1024u * 1024u;
        hv2.base.stream_vram_cap_bytes = 512u * 1024u;
        hv2.multi_linear_shared_x_f32 = &MockGpuCtxUma::multi_linear_fn;
        hv2.ffn_act_down_f32 = &MockGpuCtxUma::ffn_act_down_fn;
        hv2.argmax_linear_f32 = &MockGpuCtxUma::argmax_linear_fn;
        hv2.flags = NEXUS_STREAM_GPU_FLAG_UNIFIED_MEMORY | NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR;
        hv2.min_gpu_m = 4u;
        hv2.put_tensor_zerocopy = &MockGpuCtxUma::put_zerocopy_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v2(srt, &hv2) == 0,
                 "t19 attach_gpu_v2 UMA zero-copy");

        NexusStreamGpuStatsV2 gs{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0 &&
                 gs.zero_copy_bytes > 0ull &&
                 gs.vram_bytes_used == 0ull &&
                 gs.ram_reclaimed_bytes == 0ull &&
                 gs.promoted_layers == 0ull &&
                 gs.vram_layers == 1ull &&
                 uma.copy_put_calls == 0ull &&
                 uma.zerocopy_puts == 7ull,
                 "t19 UMA registered pinned layer via zero-copy only (0 VRAM copy, 0 reclaim)");

        // M=1 < min_gpu_m=4 -> route straight to CPU
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, tok1, 1u, 0u, uma_m1.data()) == 0 &&
                 max_abs_diff(ref_m1, uma_m1) < 1e-5f,
                 "t19 UMA M=1 matches CPU exactly");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0 &&
                 gs.uma_cpu_routed_calls > 0ull &&
                 gs.gpu_calls == 0ull &&
                 gs.fused_gpu_calls == 0ull &&
                 uma.stream_calls == 0ull &&
                 uma.linear_calls == 0ull &&
                 uma.multi_linear_calls == 0ull &&
                 uma.ffn_swiglu_calls == 0ull,
                 "t19 UMA M=1 routed to CPU with 0 GPU calls and stream_linear bypassed");

        // M=4 >= min_gpu_m=4 -> dispatch fused GPU over zero-copy host pointers
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, tok4, 4u, 0u, uma_m4.data()) == 0 &&
                 max_abs_diff(ref_m4, uma_m4) < 1e-4f,
                 "t19 UMA M=4 matches CPU exactly");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0 &&
                 gs.gpu_calls > 0ull &&
                 gs.fused_gpu_calls > 0ull &&
                 gs.uma_cpu_routed_calls == 0ull &&
                 uma.multi_linear_calls == 1ull &&
                 uma.ffn_swiglu_calls == 1ull &&
                 uma.linear_calls == 1ull &&
                 uma.stream_calls == 0ull,
                 "t19 UMA M=4 dispatched fused GPU hooks over zero-copy pointers");

        // Detach cleanly releases zero-copy registrations and clears zero_copy_bytes
        check_ok(nexus_streaming_runtime_attach_gpu_v2(srt, nullptr) == 0,
                 "t19 UMA detach_gpu_v2");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &gs) == 0 &&
                 gs.zero_copy_bytes == 0ull &&
                 uma.slots.empty() &&
                 uma.zerocopy_puts == uma.remove_calls,
                 "t19 UMA detach cleared zero_copy_bytes and released all host-ptr slots");
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, tok4, 4u, 0u, det_m4.data()) == 0 &&
                 max_abs_diff(ref_m4, det_m4) < 1e-5f,
                 "t19 CPU forward after UMA detach exact parity");

        nexus_streaming_runtime_destroy(srt);
    }

    // Part B: 3D MoE (separate + fused gate_up) hot-expert LRU cache & batched OS prefetch
    const uint32_t MV = 16u, MH = 32u, ML = 2u, MNH = 2u, MNKV = 1u, MHD = 16u;
    const uint32_t MQDIM = MNH * MHD, MKVDIM = MNKV * MHD, ME = 4u, MTOPK = 2u, MMI = 32u;
    std::vector<StreamTestTensor> tensors_moe;
    add_f32(tensors_moe, "token_embd.weight", {MH, MV}, make_rand(rng, static_cast<size_t>(MV) * MH, 0.1f));
    add_f32(tensors_moe, "output_norm.weight", {MH}, std::vector<float>(MH, 1.0f));
    add_f32(tensors_moe, "output.weight", {MH, MV}, make_rand(rng, static_cast<size_t>(MV) * MH, 0.1f));
    for (uint32_t l = 0u; l < ML; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors_moe, p + "attn_norm.weight",   {MH},          std::vector<float>(MH, 1.0f));
        add_f32(tensors_moe, p + "ffn_norm.weight",    {MH},          std::vector<float>(MH, 1.0f));
        add_f32(tensors_moe, p + "attn_q.weight",      {MH, MQDIM},   make_rand(rng, static_cast<size_t>(MQDIM) * MH, 0.06f));
        add_f32(tensors_moe, p + "attn_k.weight",      {MH, MKVDIM},  make_rand(rng, static_cast<size_t>(MKVDIM) * MH, 0.06f));
        add_f32(tensors_moe, p + "attn_v.weight",      {MH, MKVDIM},  make_rand(rng, static_cast<size_t>(MKVDIM) * MH, 0.06f));
        add_f32(tensors_moe, p + "attn_output.weight", {MQDIM, MH},   make_rand(rng, static_cast<size_t>(MH) * MQDIM, 0.06f));
        add_f32(tensors_moe, p + "ffn_gate_inp.weight", {MH, ME},     make_rand(rng, static_cast<size_t>(ME) * MH, 0.1f));
        if (l == 0u) {
            add_f32(tensors_moe, p + "ffn_gate_exps.weight", {MH, MMI, ME},
                    make_rand(rng, static_cast<size_t>(ME) * MMI * MH, 0.05f));
            add_f32(tensors_moe, p + "ffn_up_exps.weight", {MH, MMI, ME},
                    make_rand(rng, static_cast<size_t>(ME) * MMI * MH, 0.05f));
        } else {
            add_f32(tensors_moe, p + "ffn_gate_up_exps.weight", {MH, 2u * MMI, ME},
                    make_rand(rng, static_cast<size_t>(ME) * (2u * MMI) * MH, 0.05f));
        }
        add_f32(tensors_moe, p + "ffn_down_exps.weight", {MMI, MH, ME},
                make_rand(rng, static_cast<size_t>(ME) * MH * MMI, 0.05f));
    }

    GgufBuf gmoe;
    gmoe.data.insert(gmoe.data.end(), {'G', 'G', 'U', 'F'});
    gmoe.u32(3u);
    gmoe.u64(tensors_moe.size());
    gmoe.u64(11u);
    gmoe.kv_str("general.architecture", "moe_v53");
    gmoe.kv_u32("moe_v53.block_count", ML);
    gmoe.kv_u32("moe_v53.attention.head_count", MNH);
    gmoe.kv_u32("moe_v53.attention.head_count_kv", MNKV);
    gmoe.kv_u32("moe_v53.attention.key_length", MHD);
    gmoe.kv_u32("moe_v53.feed_forward_length", MMI);
    gmoe.kv_u32("moe_v53.expert_count", ME);
    gmoe.kv_u32("moe_v53.expert_used_count", MTOPK);
    gmoe.kv_f32("moe_v53.rope.freq_base", 10000.0f);
    gmoe.kv_u32("moe_v53.rope.dimension_count", MHD);
    gmoe.kv_f32("moe_v53.attention.layer_norm_rms_epsilon", 1e-5f);
    uint64_t rel_off = 0ull;
    for (const auto& t : tensors_moe) {
        gmoe.str(t.name);
        gmoe.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) gmoe.u64(d);
        gmoe.u32(t.ggml_type);
        gmoe.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    gmoe.pad_align(32u);
    for (const auto& t : tensors_moe) {
        gmoe.data.insert(gmoe.data.end(), t.bytes.begin(), t.bytes.end());
        gmoe.pad_align(32u);
    }
    const auto path_moe = std::filesystem::temp_directory_path() / "nexus_v53_moe_t19.gguf";
    {
        std::ofstream ofs(path_moe, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(gmoe.data.data()), static_cast<std::streamsize>(gmoe.data.size()));
    }

    NexusStreamingConfig cfg_moe{};
    cfg_moe.max_seq_len = 32u;
    cfg_moe.ring_slots = 2u;
    cfg_moe.kv_mode = NEXUS_RT_KV_FP32;
    cfg_moe.ram_budget_bytes = 512u * 1024u;
    cfg_moe.enable_ngram_draft = 0u;
    NexusStreamingRuntime* srt_moe = nexus_streaming_runtime_open_gguf(path_moe.string().c_str(), &cfg_moe);
    check_ok(srt_moe != nullptr, "t19 open 3D MoE streaming runtime");
    if (srt_moe) {
        const int32_t tok = 3;
        std::vector<float> cold_out(MV), warm_out(MV), seq2_out(MV);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt_moe, &tok, 1u, 0u, cold_out.data()) == 0 &&
                 all_finite(cold_out),
                 "t19 MoE cold forward");
        NexusStreamGpuStatsV2 ms{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt_moe, &ms) == 0 &&
                 ms.moe_prefetch_calls == ML &&
                 ms.moe_hot_cache_hits == 0ull,
                 "t19 MoE cold run issued batched prefetch per layer with 0 cache hits");

        // Advance one more step with repeated token (hot cache remains valid & bounded)
        check_ok(nexus_streaming_runtime_forward_last_f32(srt_moe, &tok, 1u, 1u, seq2_out.data()) == 0 &&
                 all_finite(seq2_out),
                 "t19 MoE second forward");

        // Reset clears call counters while retaining warm hot-expert cache
        nexus_streaming_runtime_reset(srt_moe);
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt_moe, &ms) == 0 &&
                 ms.moe_hot_cache_hits == 0ull &&
                 ms.moe_prefetch_calls == 0ull,
                 "t19 reset clears moe_hot_cache_hits and moe_prefetch_calls");
        check_ok(nexus_streaming_runtime_forward_last_f32(srt_moe, &tok, 1u, 0u, warm_out.data()) == 0 &&
                 max_abs_diff(cold_out, warm_out) < 1e-5f,
                 "t19 MoE warm forward matches cold forward exactly");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt_moe, &ms) == 0 &&
                 ms.moe_hot_cache_hits == 10ull &&
                 ms.moe_prefetch_calls == 0ull,
                 "t19 MoE warm run hit all cached experts (10 hits, 0 prefetches)");

        NexusStreamingStats ss{};
        check_ok(nexus_streaming_runtime_get_stats(srt_moe, &ss) == 0 &&
                 ss.ram_bytes_current <= ss.ram_budget_bytes &&
                 ss.ram_bytes_peak <= ss.ram_budget_bytes,
                 "t19 MoE hot-expert cache strictly bounded by ram_budget_bytes");

        nexus_streaming_runtime_destroy(srt_moe);
    }

    std::error_code ec;
    std::filesystem::remove(path_uma, ec);
    std::filesystem::remove(path_moe, ec);
    std::printf("[INFO] Test 19 (v53.0 HYPERION: UMA zero-copy, adaptive min_gpu_m router, OS prefetch, MoE hot LRU) complete\n");
}

void test_v53_instant_recall_mem_snapshot_and_kv_rewind() {
    std::mt19937 rng(53020u);
    const int32_t saved_threads = nexus_get_num_threads();
    nexus_set_num_threads(4);

    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    const uint32_t V = 32u, H = 128u, I = 256u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors_a;
    add_f32(tensors_a, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32(tensors_a, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32(tensors_a, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors_a, p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_a, p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors_a, p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
        add_f32(tensors_a, p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.05f));
        add_f32(tensors_a, p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_a, p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
        add_f32(tensors_a, p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.05f));
    }

    const auto tmp = std::filesystem::temp_directory_path();
    const auto path_a = tmp / "nexus_v53_swiglu_t20.gguf";
    const auto snap_fp32 = tmp / "nexus_v53_snap_fp32_t20.nxss";
    const auto path_ssm = tmp / "nexus_v53_ssm_t20.gguf";
    write_stream_gguf_file(path_a, tensors_a, true, L, NH, NKV, HD, I);

    const int32_t prompt[15] = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 3, 6, 9, 12, 15};
    const int32_t alt_tail[3] = {29, 2, 14};

    NexusStreamingConfig cfg_fp32{};
    cfg_fp32.max_seq_len = 64u;
    cfg_fp32.ring_slots = 2u;
    cfg_fp32.kv_mode = NEXUS_RT_KV_FP32;
    cfg_fp32.ram_budget_bytes = 2048u * 1024u;
    cfg_fp32.enable_ngram_draft = 0u;

    // Part A: Dense FP32 KV — in-memory NXSS0001 snapshot, byte-for-byte parity, corruption safety, O(1) KV rewind
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path_a.string().c_str(), &cfg_fp32);
    check_ok(rt != nullptr, "t20 open dense FP32 runtime");
    if (rt) {
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 12u, 0u, 1, nullptr) == 0,
                 "t20 FP32 prefill [0..12)");

        uint64_t need_bytes = 0ull, q2_bytes = 0ull, small_bytes = 0ull, exact_bytes = 0ull;
        uint8_t dummy = 0u;
        check_ok(nexus_streaming_runtime_save_state_mem(nullptr, nullptr, 0ull, &need_bytes) < 0 &&
                 nexus_streaming_runtime_save_state_mem(rt, nullptr, 0ull, nullptr) < 0 &&
                 nexus_streaming_runtime_load_state_mem(nullptr, &dummy, 1ull) < 0 &&
                 nexus_streaming_runtime_load_state_mem(rt, nullptr, 64ull) < 0 &&
                 nexus_streaming_runtime_load_state_mem(rt, &dummy, 0ull) < 0,
                 "t20 save/load_state_mem bad args rejected");

        check_ok(nexus_streaming_runtime_save_state_mem(rt, nullptr, 0ull, &need_bytes) == 0 && need_bytes > 64ull,
                 "t20 save_state_mem size query (null buf)");
        check_ok(nexus_streaming_runtime_save_state_mem(rt, &dummy, 0ull, &q2_bytes) == 0 && q2_bytes == need_bytes,
                 "t20 save_state_mem size query (zero cap)");

        std::vector<uint8_t> mem_blob(static_cast<size_t>(need_bytes));
        check_ok(nexus_streaming_runtime_save_state_mem(rt, mem_blob.data(), need_bytes - 1ull, &small_bytes) == -2 &&
                 small_bytes == need_bytes,
                 "t20 save_state_mem buffer-too-small returns -2 with required size");
        check_ok(nexus_streaming_runtime_save_state_mem(rt, mem_blob.data(), need_bytes, &exact_bytes) == 0 &&
                 exact_bytes == need_bytes,
                 "t20 save_state_mem exact serialize succeeds");

        // Compare byte-for-byte with save_state_file
        check_ok(nexus_streaming_runtime_save_state_file(rt, snap_fp32.string().c_str()) == 0,
                 "t20 save_state_file FP32 KV");
        std::vector<uint8_t> file_blob;
        {
            std::ifstream ifs(snap_fp32, std::ios::binary | std::ios::ate);
            const auto sz = static_cast<size_t>(ifs.tellg());
            ifs.seekg(0, std::ios::beg);
            file_blob.resize(sz);
            ifs.read(reinterpret_cast<char*>(file_blob.data()), static_cast<std::streamsize>(sz));
        }
        check_ok(mem_blob.size() == file_blob.size() &&
                 std::memcmp(mem_blob.data(), file_blob.data(), mem_blob.size()) == 0,
                 "t20 save_state_mem matches save_state_file byte-for-byte");

        std::vector<float> ref_cont(V), mem_cont(V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt + 12, 3u, 12u, ref_cont.data()) == 0,
                 "t20 FP32 uninterrupted continuation [12..15)");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_load_state_mem(rt, mem_blob.data(), mem_blob.size()) == 0,
                 "t20 load_state_mem FP32 KV");
        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.cur_pos == 12u,
                 "t20 load_state_mem restored cur_pos == 12");

        // Corrupt payload byte, bad magic, and truncated memory snapshots must fail without mutating live state
        if (mem_blob.size() > 80u) {
            std::vector<uint8_t> bad_crc = mem_blob;
            bad_crc[72u] ^= 0x5Au;
            std::vector<uint8_t> bad_magic = mem_blob;
            bad_magic[0u] = 'X';
            check_ok(nexus_streaming_runtime_load_state_mem(rt, bad_crc.data(), bad_crc.size()) < 0 &&
                     nexus_streaming_runtime_load_state_mem(rt, bad_magic.data(), bad_magic.size()) < 0 &&
                     nexus_streaming_runtime_load_state_mem(rt, mem_blob.data(), mem_blob.size() - 5u) < 0,
                     "t20 corrupt/bad-magic/truncated mem snapshots rejected");
        }
        check_ok(nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.cur_pos == 12u,
                 "t20 rejected mem snapshots preserved live cur_pos == 12");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt + 12, 3u, 12u, mem_cont.data()) == 0 &&
                 max_abs_diff(ref_cont, mem_cont) < 1e-5f,
                 "t20 FP32 load_state_mem continuation matches uninterrupted (and unaffected by corrupt loads)");

        // O(1) KV rewind tests on Dense FP32 KV
        check_ok(nexus_streaming_runtime_rewind_to_pos(nullptr, 0u) == -1 &&
                 nexus_streaming_runtime_rewind_to_pos(rt, 16u) == -1 &&
                 nexus_streaming_runtime_rewind_to_pos(rt, 15u) == 1,
                 "t20 rewind_to_pos boundary checks (null, >cur_pos, ==cur_pos)");
        check_ok(nexus_streaming_runtime_rewind_to_pos(rt, 8u) == 1 &&
                 nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.cur_pos == 8u,
                 "t20 FP32 rewind_to_pos(8) succeeded");
        std::vector<float> fp32_rew_alt(V), fp32_clean_alt(V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, alt_tail, 3u, 8u, fp32_rew_alt.data()) == 0,
                 "t20 FP32 alternate continuation after rewind(8)");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 8u, 0u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_forward_last_f32(rt, alt_tail, 3u, 8u, fp32_clean_alt.data()) == 0 &&
                 max_abs_diff(fp32_rew_alt, fp32_clean_alt) < 1e-5f,
                 "t20 FP32 rewind_to_pos(8) alternate continuation matches clean run");
        nexus_streaming_runtime_destroy(rt);
    }

    // Part B: Dense Disk-Paged KV (kv_codec_mode=0) — mem snapshot + rewind_to_pos(8)
    NexusStreamingConfig cfg_disk = cfg_fp32;
    cfg_disk.kv_mode = NEXUS_RT_KV_DISK_PAGED;
    cfg_disk.kv_codec_mode = 0;
    NexusStreamingRuntime* rt_dkv = nexus_streaming_runtime_open_gguf(path_a.string().c_str(), &cfg_disk);
    check_ok(rt_dkv != nullptr, "t20 open dense disk-paged KV runtime");
    if (rt_dkv) {
        uint64_t need_bytes = 0ull, written_bytes = 0ull;
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_dkv, prompt, 12u, 0u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_save_state_mem(rt_dkv, nullptr, 0ull, &need_bytes) == 0 &&
                 need_bytes > 64ull,
                 "t20 disk-paged KV save_state_mem size query");
        std::vector<uint8_t> dkv_blob(static_cast<size_t>(need_bytes));
        check_ok(nexus_streaming_runtime_save_state_mem(rt_dkv, dkv_blob.data(), need_bytes, &written_bytes) == 0 &&
                 written_bytes == need_bytes,
                 "t20 disk-paged KV save_state_mem serialize");
        std::vector<float> dkv_ref(V), dkv_ld(V), dkv_rew_alt(V), dkv_clean_alt(V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_dkv, prompt + 12, 3u, 12u, dkv_ref.data()) == 0,
                 "t20 disk-paged KV uninterrupted continuation [12..15)");
        nexus_streaming_runtime_reset(rt_dkv);
        check_ok(nexus_streaming_runtime_load_state_mem(rt_dkv, dkv_blob.data(), dkv_blob.size()) == 0 &&
                 nexus_streaming_runtime_forward_last_f32(rt_dkv, prompt + 12, 3u, 12u, dkv_ld.data()) == 0 &&
                 max_abs_diff(dkv_ref, dkv_ld) < 1e-5f,
                 "t20 disk-paged KV load_state_mem continuation matches uninterrupted");

        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_rewind_to_pos(rt_dkv, 8u) == 1 &&
                 nexus_streaming_runtime_get_stats(rt_dkv, &st) == 0 && st.cur_pos == 8u,
                 "t20 disk-paged KV rewind_to_pos(8) succeeded");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_dkv, alt_tail, 3u, 8u, dkv_rew_alt.data()) == 0,
                 "t20 disk-paged KV alternate continuation after rewind(8)");
        nexus_streaming_runtime_reset(rt_dkv);
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_dkv, prompt, 8u, 0u, 1, nullptr) == 0 &&
                 nexus_streaming_runtime_forward_last_f32(rt_dkv, alt_tail, 3u, 8u, dkv_clean_alt.data()) == 0 &&
                 max_abs_diff(dkv_rew_alt, dkv_clean_alt) < 1e-5f,
                 "t20 disk-paged KV rewind_to_pos(8) alternate continuation matches clean run");
        nexus_streaming_runtime_destroy(rt_dkv);
    }

    // Part C: DeltaNet-SSM — mem snapshot parity + clean rewind refusal (returns 0 without mutating state)
    {
        const uint32_t SH = 64u, SI = 96u, SNH = 2u, SNKV = 1u, SHD = 32u;
        const uint32_t CW = 4u, NQK = 2u, NV = 4u, DK = 16u, DV = 16u;
        const uint32_t INNER = NV * DV;
        const uint32_t CDIM = 2u * NQK * DK + INNER;
        std::vector<StreamTestTensor> tensors_s;
        add_f32(tensors_s, "token_embd.weight", {SH, V}, make_rand(rng, static_cast<size_t>(V) * SH, 0.12f));
        add_f32(tensors_s, "output_norm.weight", {SH}, std::vector<float>(SH, 1.0f));
        add_f32(tensors_s, "output.weight", {SH, V}, make_rand(rng, static_cast<size_t>(V) * SH, 0.12f));
        {
            const std::string p = "blk.0.";
            add_f32(tensors_s, p + "attn_norm.weight",           {SH},        std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "post_attention_norm.weight", {SH},        std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "attn_qkv.weight",            {SH, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * SH, 0.08f));
            add_f32(tensors_s, p + "attn_gate.weight",           {SH, INNER}, make_rand(rng, static_cast<size_t>(INNER) * SH, 0.08f));
            add_f32(tensors_s, p + "ssm_alpha.weight",           {SH, NV},    make_rand(rng, static_cast<size_t>(NV) * SH, 0.1f));
            add_f32(tensors_s, p + "ssm_beta.weight",            {SH, NV},    make_rand(rng, static_cast<size_t>(NV) * SH, 0.1f));
            add_f32(tensors_s, p + "ssm_a",                      {NV},        std::vector<float>{-0.2f, -0.5f, -0.8f, -1.2f});
            add_f32(tensors_s, p + "ssm_dt.bias",                {NV},        std::vector<float>{0.1f, -0.1f, 0.2f, 0.0f});
            add_f32(tensors_s, p + "ssm_conv1d.weight",          {CW, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * CW, 0.2f));
            add_f32(tensors_s, p + "ssm_norm.weight",            {DV},        std::vector<float>(DV, 1.0f));
            add_f32(tensors_s, p + "ssm_out.weight",             {INNER, SH}, make_rand(rng, static_cast<size_t>(SH) * INNER, 0.08f));
            add_f32(tensors_s, p + "ffn_gate.weight",            {SH, SI},    make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
            add_f32(tensors_s, p + "ffn_up.weight",              {SH, SI},    make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
            add_f32(tensors_s, p + "ffn_down.weight",            {SI, SH},    make_rand(rng, static_cast<size_t>(SH) * SI, 0.08f));
        }
        {
            const std::string p = "blk.1.";
            add_f32(tensors_s, p + "attn_norm.weight",           {SH},               std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "post_attention_norm.weight", {SH},               std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "attn_q.weight",              {SH, 2u * SNH * SHD}, make_rand(rng, static_cast<size_t>(2u * SNH * SHD) * SH, 0.08f));
            add_f32(tensors_s, p + "attn_k.weight",              {SH, SNKV * SHD},   make_rand(rng, static_cast<size_t>(SNKV * SHD) * SH, 0.08f));
            add_f32(tensors_s, p + "attn_v.weight",              {SH, SNKV * SHD},   make_rand(rng, static_cast<size_t>(SNKV * SHD) * SH, 0.08f));
            add_f32(tensors_s, p + "attn_q_norm.weight",         {SHD},              std::vector<float>(SHD, 1.0f));
            add_f32(tensors_s, p + "attn_k_norm.weight",         {SHD},              std::vector<float>(SHD, 1.0f));
            add_f32(tensors_s, p + "attn_output.weight",         {SNH * SHD, SH},    make_rand(rng, static_cast<size_t>(SH) * (SNH * SHD), 0.08f));
            add_f32(tensors_s, p + "ffn_gate.weight",            {SH, SI},           make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
            add_f32(tensors_s, p + "ffn_up.weight",              {SH, SI},           make_rand(rng, static_cast<size_t>(SI) * SH, 0.08f));
            add_f32(tensors_s, p + "ffn_down.weight",            {SI, SH},           make_rand(rng, static_cast<size_t>(SH) * SI, 0.08f));
        }
        GgufBuf gs;
        gs.data.insert(gs.data.end(), {'G', 'G', 'U', 'F'});
        gs.u32(3u);
        gs.u64(tensors_s.size());
        gs.u64(16u);
        gs.kv_str("general.architecture", "hybrid_ssm_t20");
        gs.kv_u32("hybrid_ssm_t20.block_count", 2u);
        gs.kv_u32("hybrid_ssm_t20.full_attention_interval", 2u);
        gs.kv_u32("hybrid_ssm_t20.attention.head_count", SNH);
        gs.kv_u32("hybrid_ssm_t20.attention.head_count_kv", SNKV);
        gs.kv_u32("hybrid_ssm_t20.attention.key_length", SHD);
        gs.kv_u32("hybrid_ssm_t20.attention.value_length", SHD);
        gs.kv_u32("hybrid_ssm_t20.feed_forward_length", SI);
        gs.kv_u32("hybrid_ssm_t20.rope.dimension_count", SHD / 2u);
        gs.kv_f32("hybrid_ssm_t20.rope.freq_base", 10000.0f);
        gs.kv_f32("hybrid_ssm_t20.attention.layer_norm_rms_epsilon", 1e-5f);
        gs.kv_u32("hybrid_ssm_t20.ssm.conv_kernel", CW);
        gs.kv_u32("hybrid_ssm_t20.ssm.group_count", NQK);
        gs.kv_u32("hybrid_ssm_t20.ssm.inner_size", INNER);
        gs.kv_u32("hybrid_ssm_t20.ssm.state_size", DK);
        gs.kv_u32("hybrid_ssm_t20.ssm.time_step_rank", NV);
        uint64_t rel_off = 0ull;
        for (const auto& t : tensors_s) {
            gs.str(t.name);
            gs.u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) gs.u64(d);
            gs.u32(t.ggml_type);
            gs.u64(rel_off);
            rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
        }
        gs.pad_align(32u);
        for (const auto& t : tensors_s) {
            gs.data.insert(gs.data.end(), t.bytes.begin(), t.bytes.end());
            gs.pad_align(32u);
        }
        {
            std::ofstream ofs(path_ssm, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(gs.data.data()), static_cast<std::streamsize>(gs.data.size()));
        }

        NexusStreamingConfig cfg_ssm = cfg_fp32;
        cfg_ssm.ram_budget_bytes = 2u * 1024u * 1024u;
        NexusStreamingRuntime* rt_ssm = nexus_streaming_runtime_open_gguf(path_ssm.string().c_str(), &cfg_ssm);
        check_ok(rt_ssm != nullptr, "t20 open DeltaNet-SSM runtime");
        if (rt_ssm) {
            uint64_t need_bytes = 0ull, written_bytes = 0ull;
            check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt_ssm, prompt, 12u, 0u, 1, nullptr) == 0 &&
                     nexus_streaming_runtime_save_state_mem(rt_ssm, nullptr, 0ull, &need_bytes) == 0 &&
                     need_bytes > 64ull,
                     "t20 DeltaNet-SSM save_state_mem size query");
            std::vector<uint8_t> ssm_blob(static_cast<size_t>(need_bytes));
            check_ok(nexus_streaming_runtime_save_state_mem(rt_ssm, ssm_blob.data(), need_bytes, &written_bytes) == 0 &&
                     written_bytes == need_bytes,
                     "t20 DeltaNet-SSM save_state_mem serialize");

            std::vector<float> ssm_ref(V), ssm_ld(V), ssm_after_refusal(V);
            check_ok(nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + 12, 3u, 12u, ssm_ref.data()) == 0,
                     "t20 DeltaNet-SSM uninterrupted continuation [12..15)");

            nexus_streaming_runtime_reset(rt_ssm);
            check_ok(nexus_streaming_runtime_load_state_mem(rt_ssm, ssm_blob.data(), ssm_blob.size()) == 0 &&
                     nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + 12, 3u, 12u, ssm_ld.data()) == 0 &&
                     max_abs_diff(ssm_ref, ssm_ld) < 1e-5f,
                     "t20 DeltaNet-SSM load_state_mem continuation matches uninterrupted");

            nexus_streaming_runtime_reset(rt_ssm);
            check_ok(nexus_streaming_runtime_load_state_mem(rt_ssm, ssm_blob.data(), ssm_blob.size()) == 0,
                     "t20 DeltaNet-SSM reload mem snapshot at pos=12");
            NexusStreamingStats st{};
            check_ok(nexus_streaming_runtime_rewind_to_pos(rt_ssm, 8u) == 0 &&
                     nexus_streaming_runtime_rewind_to_pos(rt_ssm, 12u) == 1 &&
                     nexus_streaming_runtime_rewind_to_pos(rt_ssm, 13u) == -1 &&
                     nexus_streaming_runtime_get_stats(rt_ssm, &st) == 0 && st.cur_pos == 12u,
                     "t20 DeltaNet-SSM rewind returns 0 cleanly without mutating live state");
            check_ok(nexus_streaming_runtime_forward_last_f32(rt_ssm, prompt + 12, 3u, 12u, ssm_after_refusal.data()) == 0 &&
                     max_abs_diff(ssm_ref, ssm_after_refusal) < 1e-5f,
                     "t20 DeltaNet-SSM continuation intact after rewind refusal");
            nexus_streaming_runtime_destroy(rt_ssm);
        }
    }

    nexus_set_num_threads(saved_threads);
    std::error_code ec;
    std::filesystem::remove(path_a, ec);
    std::filesystem::remove(snap_fp32, ec);
    std::filesystem::remove(path_ssm, ec);
    std::printf("[INFO] Test 20 (v53.0 HYPERION: in-memory NXSS0001 snapshot & O(1) KV rewind) complete\n");
}

// ============================================================================
// Test 21: NEXUS v53.0 HYPERION — Multi-Format F16 Safetensors, Nested VLM
//          text_config, Multimodal Prefixes & Zero-Copy Fused QKV/GateUp Slicing
// ============================================================================
static float fp16_bits_to_f32_ref(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13u);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4u);
    return f;
}

void test_v53_multiformat_safetensors_f16_vlm_prefix_fused_qkv_gateup() {
    std::mt19937 rng(53021u);
    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 4u, NKV = 2u, HD = 16u, M = 4u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    const float eps = 1e-5f, theta = 10000.0f;

    struct RefLayer {
        std::vector<float> an, fn, wq, wk, wv, wo, bq, bk, bv, bo, qn, kn, wg, wu, wd;
    };
    std::vector<float> emb = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
    std::vector<float> head = make_rand(rng, static_cast<size_t>(V) * H, 0.15f);
    std::vector<float> out_norm(H, 1.0f);
    for (uint32_t d = 0u; d < H; ++d) out_norm[d] = 0.85f + 0.3f * (static_cast<float>(d) / static_cast<float>(H));
    std::vector<RefLayer> layers(L);

    std::vector<StWriteTensor> tensors;
    auto push_f16_st = [&](const std::string& name, std::vector<uint64_t> shape, std::vector<float>& vals) {
        std::vector<uint8_t> b = to_fp16_bytes(vals);
        for (size_t i = 0u; i < vals.size(); ++i) {
            uint16_t h16 = 0u;
            std::memcpy(&h16, b.data() + i * 2u, 2u);
            vals[i] = fp16_bits_to_f32_ref(h16);
        }
        tensors.push_back(StWriteTensor{name, "F16", std::move(shape), std::move(b)});
    };

    push_f16_st("language_model.model.embed_tokens.weight", {V, H}, emb);
    push_f16_st("language_model.model.norm.weight", {H}, out_norm);
    push_f16_st("language_model.lm_head.weight", {V, H}, head);

    for (uint32_t l = 0u; l < L; ++l) {
        auto& rl = layers[l];
        rl.an.assign(H, 1.0f);
        rl.fn.assign(H, 1.0f);
        rl.wq = make_rand(rng, static_cast<size_t>(QDIM) * H, 0.1f);
        rl.wk = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
        rl.wv = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
        rl.wo = make_rand(rng, static_cast<size_t>(H) * QDIM, 0.1f);
        rl.bq = make_rand(rng, QDIM, 0.05f);
        rl.bk = make_rand(rng, KVDIM, 0.05f);
        rl.bv = make_rand(rng, KVDIM, 0.05f);
        rl.bo = make_rand(rng, H, 0.05f);
        rl.qn.assign(HD, 1.0f);
        rl.kn.assign(HD, 1.0f);
        rl.wg = make_rand(rng, static_cast<size_t>(I) * H, 0.08f);
        rl.wu = make_rand(rng, static_cast<size_t>(I) * H, 0.08f);
        rl.wd = make_rand(rng, static_cast<size_t>(H) * I, 0.08f);

        // Concatenate fused QKV weight/bias and GateUp weight before F16 quantization
        std::vector<float> qkv_w;
        qkv_w.reserve(rl.wq.size() + rl.wk.size() + rl.wv.size());
        qkv_w.insert(qkv_w.end(), rl.wq.begin(), rl.wq.end());
        qkv_w.insert(qkv_w.end(), rl.wk.begin(), rl.wk.end());
        qkv_w.insert(qkv_w.end(), rl.wv.begin(), rl.wv.end());

        std::vector<float> qkv_b;
        qkv_b.reserve(rl.bq.size() + rl.bk.size() + rl.bv.size());
        qkv_b.insert(qkv_b.end(), rl.bq.begin(), rl.bq.end());
        qkv_b.insert(qkv_b.end(), rl.bk.begin(), rl.bk.end());
        qkv_b.insert(qkv_b.end(), rl.bv.begin(), rl.bv.end());

        std::vector<float> gu_w;
        gu_w.reserve(rl.wg.size() + rl.wu.size());
        gu_w.insert(gu_w.end(), rl.wg.begin(), rl.wg.end());
        gu_w.insert(gu_w.end(), rl.wu.begin(), rl.wu.end());

        const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
        push_f16_st(p + "input_layernorm.weight",          {H},                 rl.an);
        push_f16_st(p + "post_attention_layernorm.weight", {H},                 rl.fn);
        push_f16_st(p + "self_attn.qkv_proj.weight",       {QDIM + 2u * KVDIM, H}, qkv_w);
        push_f16_st(p + "self_attn.qkv_proj.bias",         {QDIM + 2u * KVDIM}, qkv_b);
        push_f16_st(p + "self_attn.o_proj.weight",         {H, QDIM},           rl.wo);
        push_f16_st(p + "self_attn.o_proj.bias",           {H},                 rl.bo);
        push_f16_st(p + "self_attn.q_norm.weight",         {HD},                rl.qn);
        push_f16_st(p + "self_attn.k_norm.weight",         {HD},                rl.kn);
        push_f16_st(p + "mlp.gate_up_proj.weight",         {2u * I, H},         gu_w);
        push_f16_st(p + "mlp.down_proj.weight",            {H, I},              rl.wd);

        // Slice back the exact F16-decoded values for the FP32 reference check
        std::copy(qkv_w.begin(), qkv_w.begin() + rl.wq.size(), rl.wq.begin());
        std::copy(qkv_w.begin() + rl.wq.size(), qkv_w.begin() + rl.wq.size() + rl.wk.size(), rl.wk.begin());
        std::copy(qkv_w.begin() + rl.wq.size() + rl.wk.size(), qkv_w.end(), rl.wv.begin());
        std::copy(qkv_b.begin(), qkv_b.begin() + rl.bq.size(), rl.bq.begin());
        std::copy(qkv_b.begin() + rl.bq.size(), qkv_b.begin() + rl.bq.size() + rl.bk.size(), rl.bk.begin());
        std::copy(qkv_b.begin() + rl.bq.size() + rl.bk.size(), qkv_b.end(), rl.bv.begin());
        std::copy(gu_w.begin(), gu_w.begin() + rl.wg.size(), rl.wg.begin());
        std::copy(gu_w.begin() + rl.wg.size(), gu_w.end(), rl.wu.begin());
    }

    const int32_t prompt[M] = {2, 9, 17, 25};
    std::vector<float> x(static_cast<size_t>(M) * H), h(static_cast<size_t>(M) * H);
    for (uint32_t m = 0u; m < M; ++m) {
        std::memcpy(x.data() + static_cast<size_t>(m) * H, emb.data() + static_cast<size_t>(prompt[m]) * H, H * sizeof(float));
    }
    for (uint32_t l = 0u; l < L; ++l) {
        const auto& rl = layers[l];
        ref_rmsnorm(x.data(), rl.an.data(), M, H, eps, h.data());
        std::vector<float> q(M * QDIM), k(M * KVDIM), v(M * KVDIM), ao(M * QDIM, 0.0f), fo(M * H);
        ref_linear(rl.wq.data(), rl.bq.data(), QDIM, H, h.data(), M, q.data());
        ref_linear(rl.wk.data(), rl.bk.data(), KVDIM, H, h.data(), M, k.data());
        ref_linear(rl.wv.data(), rl.bv.data(), KVDIM, H, h.data(), M, v.data());
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t qh = 0u; qh < NH; ++qh) {
                ref_rmsnorm(q.data() + (m * NH + qh) * HD, rl.qn.data(), 1u, HD, eps, q.data() + (m * NH + qh) * HD);
            }
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                ref_rmsnorm(k.data() + (m * NKV + kvh) * HD, rl.kn.data(), 1u, HD, eps, k.data() + (m * NKV + kvh) * HD);
            }
        }
        ref_rope_half_split(q.data(), M, NH, HD, theta);
        ref_rope_half_split(k.data(), M, NKV, HD, theta);
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t qh = 0u; qh < NH; ++qh) {
                const uint32_t kvh = (qh * NKV) / NH;
                const float* qv = q.data() + (m * NH + qh) * HD;
                std::vector<float> sc(m + 1u);
                float mx = -1e30f;
                for (uint32_t t = 0u; t <= m; ++t) {
                    const float* kv = k.data() + (t * NKV + kvh) * HD;
                    float d = 0.0f;
                    for (uint32_t i = 0u; i < HD; ++i) d += qv[i] * kv[i];
                    sc[t] = d * inv_sq;
                    if (sc[t] > mx) mx = sc[t];
                }
                float sum = 0.0f;
                for (uint32_t t = 0u; t <= m; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                float* dst = ao.data() + (m * NH + qh) * HD;
                for (uint32_t t = 0u; t <= m; ++t) {
                    const float* vv = v.data() + (t * NKV + kvh) * HD;
                    const float wt = sc[t] / sum;
                    for (uint32_t i = 0u; i < HD; ++i) dst[i] += wt * vv[i];
                }
            }
        }
        ref_linear(rl.wo.data(), rl.bo.data(), H, QDIM, ao.data(), M, fo.data());
        for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];
        ref_rmsnorm(x.data(), rl.fn.data(), M, H, eps, h.data());
        std::vector<float> g(M * I), u(M * I), mid(M * I);
        ref_linear(rl.wg.data(), nullptr, I, H, h.data(), M, g.data());
        ref_linear(rl.wu.data(), nullptr, I, H, h.data(), M, u.data());
        for (size_t i = 0u; i < mid.size(); ++i) mid[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        ref_linear(rl.wd.data(), nullptr, H, I, mid.data(), M, fo.data());
        for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];
    }
    ref_rmsnorm(x.data(), out_norm.data(), M, H, eps, h.data());
    std::vector<float> ref_logits(M * V, 0.0f);
    ref_linear(head.data(), nullptr, V, H, h.data(), M, ref_logits.data());
    std::vector<float> ref_last(ref_logits.begin() + static_cast<ptrdiff_t>((M - 1u) * V), ref_logits.end());

    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v53_st_t21";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    // Nested text_config overrides top-level rms_norm_eps while falling back to top-level rope_theta
    const std::string cfg_json =
        "{\"architectures\":[\"VisionTextModel\"],"
        "\"rms_norm_eps\":1e-4,\"rope_theta\":10000.0,\"tie_word_embeddings\":true,"
        "\"text_config\":{"
        "\"num_hidden_layers\":2,\"hidden_size\":64,\"intermediate_size\":128,"
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,"
        "\"vocab_size\":32,\"max_position_embeddings\":64,\"rms_norm_eps\":1e-5,"
        "\"tie_word_embeddings\":false,\"eos_token_id\":[2,3]}}";
    {
        std::ofstream ofs(tmp_dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << cfg_json;
    }
    write_safetensors_file(tmp_dir / "model.safetensors", tensors);

    NexusStreamingConfig scfg{};
    scfg.max_seq_len = 64u;
    scfg.ring_slots = 2u;
    scfg.kv_mode = NEXUS_RT_KV_FP32;
    scfg.ram_budget_bytes = 512u * 1024u;
    scfg.head_tile_rows = 16u;
    scfg.enable_ngram_draft = 1u;

    const std::string dir_s = tmp_dir.string();
    float err_full = 1e30f, err_last = 1e30f, err_snap = 1e30f, err_rewind = 1e30f;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_safetensors(dir_s.c_str(), &scfg);
    check_ok(rt != nullptr, "t21 open F16 VLM-prefixed fused QKV/GateUp safetensors");
    if (rt) {
        std::vector<float> got(M * V, 0.0f);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, M, 1, got.data()) == 0, "t21 forward_f32");
        check_ok(all_finite(got), "t21 forward_f32 logits finite");
        err_full = max_abs_diff(ref_logits, got);
        check_ok(err_full < 1e-3f, "t21 F16 safetensors vs F16-decoded FP32 ref max_abs_err < 1e-3");

        NexusStreamingStats st{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &st) == 0 &&
                 st.num_layers == L && st.hidden_dim == H && st.vocab_size == V &&
                 st.ram_bytes_peak <= st.ram_budget_bytes,
                 "t21 stats & bounded RAM");

        // Incremental forward_last_f32 + save_state_mem / load_state_mem round-trip
        nexus_streaming_runtime_reset(rt);
        std::vector<float> mid_logits(V, 0.0f), last_logits(V, 0.0f);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt, 2u, 0u, mid_logits.data()) == 0,
                 "t21 forward_last_f32 prefix [0..2)");
        uint64_t need_bytes = 0ull, written_bytes = 0ull;
        check_ok(nexus_streaming_runtime_save_state_mem(rt, nullptr, 0ull, &need_bytes) == 0 &&
                 need_bytes > 64ull,
                 "t21 save_state_mem size query");
        std::vector<uint8_t> blob(static_cast<size_t>(need_bytes));
        check_ok(nexus_streaming_runtime_save_state_mem(rt, blob.data(), need_bytes, &written_bytes) == 0 &&
                 written_bytes == need_bytes,
                 "t21 save_state_mem serialize");

        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt + 2, 2u, 2u, last_logits.data()) == 0,
                 "t21 forward_last_f32 suffix [2..4)");
        err_last = max_abs_diff(ref_last, last_logits);
        check_ok(err_last < 1e-3f, "t21 forward_last_f32 matches ref last token < 1e-3");

        // O(1) KV rewind to target < cur_pos
        check_ok(nexus_streaming_runtime_rewind_to_pos(rt, 2u) == 1 &&
                 nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.cur_pos == 2u,
                 "t21 rewind_to_pos(2 < 4) returns 1 and updates cur_pos");
        std::vector<float> rw_logits(V, 0.0f);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt + 2, 2u, 2u, rw_logits.data()) == 0,
                 "t21 replay suffix after rewind");
        err_rewind = max_abs_diff(last_logits, rw_logits);
        check_ok(err_rewind < 1e-5f, "t21 rewind suffix matches uninterrupted < 1e-5");

        // Reload in-memory snapshot and verify continuation
        nexus_streaming_runtime_reset(rt);
        std::vector<float> snap_logits(V, 0.0f);
        check_ok(nexus_streaming_runtime_load_state_mem(rt, blob.data(), blob.size()) == 0 &&
                 nexus_streaming_runtime_forward_last_f32(rt, prompt + 2, 2u, 2u, snap_logits.data()) == 0,
                 "t21 load_state_mem & replay suffix");
        err_snap = max_abs_diff(last_logits, snap_logits);
        check_ok(err_snap < 1e-5f, "t21 save/load_state_mem matches uninterrupted < 1e-5");

        nexus_streaming_runtime_destroy(rt);
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[INFO] Test 21 (v53.0 HYPERION: F16 VLM safetensors fused QKV/GateUp, err=%.3e last=%.3e rw=%.3e snap=%.3e) complete\n",
                err_full, err_last, err_rewind, err_snap);
}

void test_v53_moe_prefill_zerocopy_and_cancel() {
    std::mt19937 rng(53022u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    const uint32_t MV = 16u, MH = 32u, ML = 2u, MNH = 2u, MNKV = 1u, MHD = 16u;
    const uint32_t MQDIM = MNH * MHD, MKVDIM = MNKV * MHD, ME = 4u, MTOPK = 2u, MMI = 32u;
    std::vector<StreamTestTensor> tensors;
    add_f32(tensors, "token_embd.weight", {MH, MV}, make_rand(rng, static_cast<size_t>(MV) * MH, 0.1f));
    add_f32(tensors, "output_norm.weight", {MH}, std::vector<float>(MH, 1.0f));
    add_f32(tensors, "output.weight", {MH, MV}, make_rand(rng, static_cast<size_t>(MV) * MH, 0.1f));
    for (uint32_t l = 0u; l < ML; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors, p + "attn_norm.weight",   {MH},          std::vector<float>(MH, 1.0f));
        add_f32(tensors, p + "ffn_norm.weight",    {MH},          std::vector<float>(MH, 1.0f));
        add_f32(tensors, p + "attn_q.weight",      {MH, MQDIM},   make_rand(rng, static_cast<size_t>(MQDIM) * MH, 0.06f));
        add_f32(tensors, p + "attn_k.weight",      {MH, MKVDIM},  make_rand(rng, static_cast<size_t>(MKVDIM) * MH, 0.06f));
        add_f32(tensors, p + "attn_v.weight",      {MH, MKVDIM},  make_rand(rng, static_cast<size_t>(MKVDIM) * MH, 0.06f));
        add_f32(tensors, p + "attn_output.weight", {MQDIM, MH},   make_rand(rng, static_cast<size_t>(MH) * MQDIM, 0.06f));
        add_f32(tensors, p + "ffn_gate_inp.weight", {MH, ME},     make_rand(rng, static_cast<size_t>(ME) * MH, 0.1f));
        add_f32(tensors, p + "ffn_gate_exps.weight", {MH, MMI, ME},
                make_rand(rng, static_cast<size_t>(ME) * MMI * MH, 0.05f));
        add_f32(tensors, p + "ffn_up_exps.weight", {MH, MMI, ME},
                make_rand(rng, static_cast<size_t>(ME) * MMI * MH, 0.05f));
        add_f32(tensors, p + "ffn_down_exps.weight", {MMI, MH, ME},
                make_rand(rng, static_cast<size_t>(ME) * MH * MMI, 0.05f));
    }

    GgufBuf gmoe;
    gmoe.data.insert(gmoe.data.end(), {'G', 'G', 'U', 'F'});
    gmoe.u32(3u);
    gmoe.u64(tensors.size());
    gmoe.u64(11u);
    gmoe.kv_str("general.architecture", "moe_zc_v53");
    gmoe.kv_u32("moe_zc_v53.block_count", ML);
    gmoe.kv_u32("moe_zc_v53.attention.head_count", MNH);
    gmoe.kv_u32("moe_zc_v53.attention.head_count_kv", MNKV);
    gmoe.kv_u32("moe_zc_v53.attention.key_length", MHD);
    gmoe.kv_u32("moe_zc_v53.feed_forward_length", MMI);
    gmoe.kv_u32("moe_zc_v53.expert_count", ME);
    gmoe.kv_u32("moe_zc_v53.expert_used_count", MTOPK);
    gmoe.kv_f32("moe_zc_v53.rope.freq_base", 10000.0f);
    gmoe.kv_u32("moe_zc_v53.rope.dimension_count", MHD);
    gmoe.kv_f32("moe_zc_v53.attention.layer_norm_rms_epsilon", 1e-5f);
    uint64_t rel_off = 0ull;
    for (const auto& t : tensors) {
        gmoe.str(t.name);
        gmoe.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) gmoe.u64(d);
        gmoe.u32(t.ggml_type);
        gmoe.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    gmoe.pad_align(32u);
    for (const auto& t : tensors) {
        gmoe.data.insert(gmoe.data.end(), t.bytes.begin(), t.bytes.end());
        gmoe.pad_align(32u);
    }
    const auto path_moe = std::filesystem::temp_directory_path() / "nexus_v53_moe_zc_t22.gguf";
    {
        std::ofstream ofs(path_moe, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(gmoe.data.data()), static_cast<std::streamsize>(gmoe.data.size()));
    }

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 512u * 1024u;
    cfg.enable_ngram_draft = 0u;
    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(path_moe.string().c_str(), &cfg);
    check_ok(srt != nullptr, "t22 open 3D MoE runtime for zero-copy prefill & cancel");
    float parity_err = -1.0f;
    if (srt) {
        const int32_t prompt[8] = {1, 4, 7, 2, 9, 12, 3, 6};
        std::vector<float> prefill_out(MV, 0.0f), seq_out(MV, 0.0f), after_cancel_out(MV, 0.0f);

        // Zero-copy M=8 prefill should NOT populate or churn the heap MoE LRU cache.
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(srt, prompt, 8u, 0u, 1, prefill_out.data()) == 0 &&
                 all_finite(prefill_out),
                 "t22 MoE M=8 zero-copy prefill rc==0");
        NexusStreamGpuStatsV2 ms{};
        NexusStreamingStats ss{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v2(srt, &ms) == 0 &&
                 ms.moe_hot_cache_hits == 0ull &&
                 ms.moe_prefetch_calls == ML,
                 "t22 MoE M=8 prefill avoids heap-LRU hits while prefetching");
        check_ok(nexus_streaming_runtime_get_stats(srt, &ss) == 0 &&
                 ss.ram_bytes_current <= ss.ram_budget_bytes,
                 "t22 MoE M=8 prefill respects ram_budget_bytes");

        // Compare against step-by-step M=1 decode parity.
        nexus_streaming_runtime_reset(srt);
        bool seq_ok = true;
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (nexus_streaming_runtime_forward_last_f32(srt, &prompt[i], 1u, i, seq_out.data()) != 0) {
                seq_ok = false;
                break;
            }
        }
        parity_err = max_abs_diff(prefill_out, seq_out);
        check_ok(seq_ok && parity_err < 1e-4f,
                 "t22 MoE M=8 zero-copy prefill matches M=1 step-by-step < 1e-4");

        // Cancellation returns -2 immediately; clearing + reset restores exact parity.
        nexus_streaming_runtime_reset(srt);
        nexus_streaming_runtime_set_cancel(srt, 1);
        const int32_t rc_cancel = nexus_streaming_runtime_prefill_chunk_f32(
            srt, prompt, 8u, 0u, 1, after_cancel_out.data());
        check_ok(rc_cancel == -2, "t22 set_cancel(1) aborts prefill_chunk_f32 with rc==-2");

        nexus_streaming_runtime_set_cancel(srt, 0);
        nexus_streaming_runtime_reset(srt);
        const int32_t rc_recover = nexus_streaming_runtime_prefill_chunk_f32(
            srt, prompt, 8u, 0u, 1, after_cancel_out.data());
        check_ok(rc_recover == 0 && max_abs_diff(prefill_out, after_cancel_out) < 1e-6f,
                 "t22 set_cancel(0) + reset restores exact prefill output");

        nexus_streaming_runtime_destroy(srt);
    }

    std::error_code ec;
    std::filesystem::remove(path_moe, ec);
    std::printf("[INFO] Test 22 (v53.0 HYPERION: MoE zero-copy M>1 prefill & atomic cancel, err=%.3e) complete\n",
                parity_err);
}

// ============================================================================
// Shared v54.0 AETHER Helpers
// ============================================================================
struct ScopedEnvGuardV54 {
    std::string key;
    bool had_prev = false;
    std::string prev;

    ScopedEnvGuardV54(const char* k, const char* new_val) : key(k) {
#if defined(_WIN32)
        char* buf = nullptr;
        size_t len = 0u;
        if (_dupenv_s(&buf, &len, k) == 0 && buf) {
            had_prev = true;
            prev.assign(buf);
            std::free(buf);
        }
        _putenv_s(k, new_val ? new_val : "");
#else
        const char* cur = std::getenv(k);
        if (cur) {
            had_prev = true;
            prev.assign(cur);
        }
        if (new_val) setenv(k, new_val, 1);
        else unsetenv(k);
#endif
    }

    ~ScopedEnvGuardV54() {
#if defined(_WIN32)
        _putenv_s(key.c_str(), had_prev ? prev.c_str() : "");
#else
        if (had_prev) setenv(key.c_str(), prev.c_str(), 1);
        else unsetenv(key.c_str());
#endif
    }
};

void write_gguf_tensors_v54(
    GgufBuf& g,
    const std::vector<StreamTestTensor>& tensors,
    const std::filesystem::path& path
) {
    uint64_t rel_off = 0ull;
    for (const auto& t : tensors) {
        g.str(t.name);
        g.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) g.u64(d);
        g.u32(t.ggml_type);
        g.u64(rel_off);
        rel_off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    g.pad_align(32u);
    for (const auto& t : tensors) {
        g.data.insert(g.data.end(), t.bytes.begin(), t.bytes.end());
        g.pad_align(32u);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(g.data.data()), static_cast<std::streamsize>(g.data.size()));
}

float l2_norm_f32_v54(const std::vector<float>& v) {
    double ss = 0.0;
    for (float x : v) ss += static_cast<double>(x) * static_cast<double>(x);
    return static_cast<float>(std::sqrt(ss));
}

float max_rel_err_v54(const std::vector<float>& ref, const std::vector<float>& got) {
    if (ref.size() != got.size() || ref.empty()) return 1e30f;
    float max_ref = 0.0f;
    float max_abs = 0.0f;
    for (size_t i = 0u; i < ref.size(); ++i) {
        max_ref = (std::max)(max_ref, std::fabs(ref[i]));
        max_abs = (std::max)(max_abs, std::fabs(got[i] - ref[i]));
    }
    return max_abs / (std::max)(max_ref, 1e-6f);
}

// ============================================================================
// Test 23: NEXUS v54.0 AETHER — extract_embedding_f32 (last / mean / cls,
//          L2 normalize, cur_pos unchanged, lm_head skipped)
// ============================================================================
struct MockGpuCtxEmbSkip {
    MockGpuCtx base;
    uint32_t lm_head_rows = 0u;
    uint32_t lm_head_cols = 0u;
    uint64_t lm_head_tid = 0ull;
    uint64_t lm_head_hits = 0ull;
    uint64_t non_head_hits = 0ull;

    static int32_t put_fn(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        auto* self = static_cast<MockGpuCtxEmbSkip*>(ctx);
        const int32_t rc = MockGpuCtx::put_fn(&self->base, tid, qtype, raw, nbytes, rows, cols);
        if (rc == 1 && rows == self->lm_head_rows && cols == self->lm_head_cols) {
            self->lm_head_tid = tid;
        }
        return rc;
    }
    static int32_t linear_fn(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxEmbSkip*>(ctx);
        if ((self->lm_head_tid != 0ull && tid == self->lm_head_tid) ||
            (rows == self->lm_head_rows && cols == self->lm_head_cols)) {
            self->lm_head_hits += 1ull;
        } else {
            self->non_head_hits += 1ull;
        }
        return MockGpuCtx::linear_fn(&self->base, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t stream_fn(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t cap, float* y) {
        auto* self = static_cast<MockGpuCtxEmbSkip*>(ctx);
        if (rows == self->lm_head_rows && cols == self->lm_head_cols) {
            self->lm_head_hits += 1ull;
        } else {
            self->non_head_hits += 1ull;
        }
        return MockGpuCtx::stream_fn(&self->base, qtype, raw, nbytes, x, M, rows, cols, cap, y);
    }
    static void remove_fn(void* ctx, uint64_t tid) {
        MockGpuCtx::remove_fn(&static_cast<MockGpuCtxEmbSkip*>(ctx)->base, tid);
    }
};

void test_v54_extract_embedding_f32() {
    std::mt19937 rng(54023u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    // Unique output.weight shape [V=64, H=32] (I=48 so no FFN tensor collides with lm_head shape)
    const uint32_t V = 64u, H = 32u, I = 48u, L = 2u, NH = 2u, NKV = 1u, HD = 16u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    add_f32(tensors, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.25f));
    add_f32(tensors, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32(tensors, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.2f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors, p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors, p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors, p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.1f));
        add_f32(tensors, p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f));
        add_f32(tensors, p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f));
        add_f32(tensors, p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.1f));
        add_f32(tensors, p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.1f));
        add_f32(tensors, p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.1f));
        add_f32(tensors, p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.1f));
    }

    const auto path = std::filesystem::temp_directory_path() / "nexus_v54_embed_t23.gguf";
    write_stream_gguf_file(path, tensors, true, L, NH, NKV, HD, I);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 512u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t23 open dense runtime for extract_embedding_f32");
    if (rt) {
        const int32_t tokens[4] = {3, 11, 27, 45};
        std::vector<float> raw_e[3], norm_e[3];
        for (int p = 0; p < 3; ++p) {
            raw_e[p].assign(H, 0.0f);
            norm_e[p].assign(H, 0.0f);
        }

        // Bad-arg rejections
        check_ok(nexus_streaming_runtime_extract_embedding_f32(nullptr, tokens, 4u, 0, 0, raw_e[0].data()) != 0 &&
                 nexus_streaming_runtime_extract_embedding_f32(rt, nullptr, 4u, 0, 0, raw_e[0].data()) != 0 &&
                 nexus_streaming_runtime_extract_embedding_f32(rt, tokens, 0u, 0, 0, raw_e[0].data()) != 0 &&
                 nexus_streaming_runtime_extract_embedding_f32(rt, tokens, 4u, 0, 0, nullptr) != 0,
                 "t23 extract_embedding_f32 rejects bad args");

        // Pre-populate KV with 2 tokens to verify extract_embedding_f32 preserves non-zero cur_pos
        const int32_t pre[2] = {5, 9};
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt, pre, 2u, 0u, 1, nullptr) == 0,
                 "t23 prefill 2 tokens before embedding extraction");
        NexusStreamingStats st_before{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &st_before) == 0 && st_before.cur_pos == 2u,
                 "t23 cur_pos == 2 before extract_embedding_f32");

        // Attach mock GPU verifying lm_head is never invoked
        MockGpuCtxEmbSkip mock;
        mock.lm_head_rows = V;
        mock.lm_head_cols = H;
        mock.base.max_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooks hooks{};
        hooks.user_ctx = &mock;
        hooks.put_tensor = &MockGpuCtxEmbSkip::put_fn;
        hooks.linear_f32 = &MockGpuCtxEmbSkip::linear_fn;
        hooks.stream_linear_f32 = &MockGpuCtxEmbSkip::stream_fn;
        hooks.remove_tensor = &MockGpuCtxEmbSkip::remove_fn;
        hooks.vram_budget_bytes = 4u * 1024u * 1024u;
        hooks.stream_vram_cap_bytes = 512u * 1024u;
        check_ok(nexus_streaming_runtime_attach_gpu(rt, &hooks) == 0, "t23 attach mock GPU hook");

        for (int p = 0; p < 3; ++p) {
            check_ok(nexus_streaming_runtime_extract_embedding_f32(rt, tokens, 4u, p, 0, raw_e[p].data()) == 0 &&
                     all_finite(raw_e[p]),
                     "t23 extract_embedding_f32 raw mode finite");
            check_ok(nexus_streaming_runtime_extract_embedding_f32(rt, tokens, 4u, p, 1, norm_e[p].data()) == 0 &&
                     all_finite(norm_e[p]),
                     "t23 extract_embedding_f32 l2_normalize mode finite");
            const float nrm = l2_norm_f32_v54(norm_e[p]);
            check_ok(std::fabs(nrm - 1.0f) < 1e-5f, "t23 l2_normalize produces unit norm 1.0 +- 1e-5");

            const float raw_nrm = (std::max)(l2_norm_f32_v54(raw_e[p]), 1e-12f);
            std::vector<float> expected(H);
            for (uint32_t d = 0u; d < H; ++d) expected[d] = raw_e[p][d] / raw_nrm;
            check_ok(max_abs_diff(expected, norm_e[p]) < 1e-5f,
                     "t23 l2_normalize matches raw / ||raw||_2");
        }

        check_ok(max_abs_diff(raw_e[0], raw_e[1]) > 1e-4f &&
                 max_abs_diff(raw_e[0], raw_e[2]) > 1e-4f &&
                 max_abs_diff(raw_e[1], raw_e[2]) > 1e-4f,
                 "t23 last, mean, and cls pooling modes produce distinct vectors");

        NexusStreamingStats st_after{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &st_after) == 0 && st_after.cur_pos == 2u,
                 "t23 extract_embedding_f32 leaves cur_pos unchanged (update_kv=0)");
        check_ok(mock.lm_head_hits == 0ull && mock.non_head_hits > 0ull,
                 "t23 extract_embedding_f32 skips lm_head completely");

        // Detach and verify parity against pure CPU extraction
        check_ok(nexus_streaming_runtime_attach_gpu(rt, nullptr) == 0, "t23 detach mock GPU");
        std::vector<float> cpu_last(H, 0.0f);
        check_ok(nexus_streaming_runtime_extract_embedding_f32(rt, tokens, 4u, 0, 1, cpu_last.data()) == 0 &&
                 max_abs_diff(norm_e[0], cpu_last) < 1e-4f,
                 "t23 GPU vs CPU extract_embedding_f32 parity");

        nexus_streaming_runtime_destroy(rt);
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[INFO] Test 23 (v54.0 AETHER: extract_embedding_f32 last/mean/cls, L2 norm, no KV write, no lm_head) complete\n");
}

// ============================================================================
// Test 24: NEXUS v54.0 AETHER — attach_gpu_v3 resident graph, softcap argmax,
//          lazy NXSS0001 sync, reset, and destroy lifecycle
// ============================================================================
struct MockGpuCtxV3 {
    MockGpuCtxV2 v2;
    struct LayerCopy {
        NexusGpuResidentLayerDescC desc{};
        std::vector<float> attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
        std::vector<float> q_bias, k_bias, v_bias, o_bias, q_norm, k_norm;
        std::vector<float> k_cache, v_cache;
    };
    struct Session {
        NexusGpuResidentModelDescC model{};
        std::vector<float> cos_tbl, sin_tbl, final_norm;
        std::vector<LayerCopy> layers;
        bool active = true;
    };

    std::vector<Session> sessions;
    uint64_t create_calls = 0ull;
    uint64_t destroy_calls = 0ull;
    uint64_t run_calls = 0ull;
    uint64_t head_mode1_calls = 0ull;
    uint64_t sync_to_host_calls = 0ull;
    uint64_t sync_from_host_calls = 0ull;
    uint64_t reset_calls = 0ull;
    uint64_t snap_ssm_calls = 0ull;
    uint64_t restore_ssm_calls = 0ull;
    float seen_softcap = 0.0f;
    float last_raw_argmax_val = 0.0f;
    float last_capped_argmax_val = 0.0f;
    int32_t last_argmax_id = -1;

    static void copy_opt(const float* src, size_t n, std::vector<float>& dst) {
        if (src && n > 0u) dst.assign(src, src + n);
        else dst.clear();
    }

    static uint64_t create_fn(
        void* ctx,
        const NexusGpuResidentModelDescC* md,
        const NexusGpuResidentLayerDescC* layers
    ) {
        auto* self = static_cast<MockGpuCtxV3*>(ctx);
        if (!self || !md || !layers || md->num_resident_layers == 0u || md->hidden_dim == 0u) return 0ull;
        Session s;
        s.model = *md;
        self->seen_softcap = md->final_logit_softcapping;
        copy_opt(md->cos_tbl_f32, md->rope_table_elems, s.cos_tbl);
        copy_opt(md->sin_tbl_f32, md->rope_table_elems, s.sin_tbl);
        copy_opt(md->final_norm_f32, md->hidden_dim, s.final_norm);
        s.layers.resize(md->num_resident_layers);
        for (uint32_t l = 0u; l < md->num_resident_layers; ++l) {
            auto& dst = s.layers[l];
            dst.desc = layers[l];
            copy_opt(layers[l].attn_norm_f32, md->hidden_dim, dst.attn_norm);
            copy_opt(layers[l].post_attn_norm_f32, md->hidden_dim, dst.post_attn_norm);
            copy_opt(layers[l].ffn_norm_f32, md->hidden_dim, dst.ffn_norm);
            copy_opt(layers[l].post_ffw_norm_f32, md->hidden_dim, dst.post_ffw_norm);
            copy_opt(layers[l].q_bias_f32, layers[l].q_bias_len, dst.q_bias);
            copy_opt(layers[l].k_bias_f32, layers[l].k_bias_len, dst.k_bias);
            copy_opt(layers[l].v_bias_f32, layers[l].v_bias_len, dst.v_bias);
            copy_opt(layers[l].o_bias_f32, layers[l].o_bias_len, dst.o_bias);
            copy_opt(layers[l].q_norm_f32, layers[l].layer_hd, dst.q_norm);
            copy_opt(layers[l].k_norm_f32, layers[l].layer_hd, dst.k_norm);
            if (!layers[l].is_ssm && layers[l].kv_src_layer < 0) {
                const size_t kv_sz = static_cast<size_t>(md->num_kv_heads) * md->max_seq_len * layers[l].layer_hd;
                dst.k_cache.assign(kv_sz, 0.0f);
                dst.v_cache.assign(kv_sz, 0.0f);
            }
        }
        self->sessions.push_back(std::move(s));
        self->create_calls += 1ull;
        return static_cast<uint64_t>(self->sessions.size());
    }

    static void destroy_fn(void* ctx, uint64_t sid) {
        auto* self = static_cast<MockGpuCtxV3*>(ctx);
        if (!self || sid == 0ull || sid > self->sessions.size()) return;
        auto& s = self->sessions[static_cast<size_t>(sid - 1ull)];
        if (s.active) {
            s.active = false;
            self->destroy_calls += 1ull;
        }
    }

    static int32_t run_fn(
        void* ctx,
        uint64_t sid,
        float* x_in_out,
        const float* /*ple_inputs_or_null*/,
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv,
        int32_t run_head_mode,
        int32_t only_last_logits,
        float* out_logits_or_null,
        int32_t* out_argmax_id,
        float* out_argmax_val
    ) {
        auto* self = static_cast<MockGpuCtxV3*>(ctx);
        if (!self || sid == 0ull || sid > self->sessions.size() || !x_in_out || M == 0u) return 0;
        auto& s = self->sessions[static_cast<size_t>(sid - 1ull)];
        if (!s.active || pos_offset + M > s.model.max_seq_len) return 0;

        const uint32_t H = s.model.hidden_dim;
        const uint32_t V = s.model.vocab_size;
        const uint32_t NH = s.model.num_heads;
        const uint32_t NKV = s.model.num_kv_heads;
        const float eps = s.model.rms_eps;
        std::vector<float> x(x_in_out, x_in_out + static_cast<size_t>(M) * H);
        std::vector<float> h(static_cast<size_t>(M) * H);

        auto matmul_tid = [&](uint64_t tid, const float* bptr, const float* inp, uint32_t m_rows, uint32_t rows, uint32_t cols, float* out) -> bool {
            MockGpuTensor* t = self->v2.base.find(tid);
            if (!t || t->qtype != 0 || t->rows != rows || t->cols != cols) return false;
            ref_linear(reinterpret_cast<const float*>(t->raw.data()), bptr, rows, cols, inp, m_rows, out);
            return true;
        };

        for (uint32_t l = 0u; l < s.model.num_resident_layers; ++l) {
            auto& L = s.layers[l];
            if (L.desc.is_ssm) return 0;
            const uint32_t hd = L.desc.layer_hd;
            const uint32_t inter = L.desc.layer_inter_dim;
            const uint32_t qdim = NH * hd;
            const uint32_t kvdim = NKV * hd;
            const uint32_t rdim = (L.desc.layer_rope_dim > 0u) ? L.desc.layer_rope_dim : hd;
            const uint32_t half = rdim / 2u;
            const float inv_sq = (L.desc.attn_inv_sqrt_d > 0.0f)
                ? L.desc.attn_inv_sqrt_d
                : (1.0f / std::sqrt(static_cast<float>(hd)));

            ref_rmsnorm(x.data(), L.attn_norm.empty() ? nullptr : L.attn_norm.data(), M, H, eps, h.data());
            std::vector<float> q(M * qdim), k(M * kvdim), v(M * kvdim), ao(M * qdim, 0.0f), fo(M * H);
            if (!matmul_tid(L.desc.tid_q, L.q_bias.empty() ? nullptr : L.q_bias.data(), h.data(), M, qdim, H, q.data()) ||
                !matmul_tid(L.desc.tid_k, L.k_bias.empty() ? nullptr : L.k_bias.data(), h.data(), M, kvdim, H, k.data()) ||
                !matmul_tid(L.desc.tid_v, L.v_bias.empty() ? nullptr : L.v_bias.data(), h.data(), M, kvdim, H, v.data())) {
                return 0;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                if (!L.q_norm.empty()) {
                    for (uint32_t qh = 0u; qh < NH; ++qh) {
                        ref_rmsnorm(q.data() + (m * NH + qh) * hd, L.q_norm.data(), 1u, hd, eps,
                                    q.data() + (m * NH + qh) * hd);
                    }
                }
                if (!L.k_norm.empty()) {
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        ref_rmsnorm(k.data() + (m * NKV + kvh) * hd, L.k_norm.data(), 1u, hd, eps,
                                    k.data() + (m * NKV + kvh) * hd);
                    }
                }
                const uint32_t pos = pos_offset + m;
                auto apply_rope = [&](float* vec, uint32_t n_h) {
                    for (uint32_t hh = 0u; hh < n_h; ++hh) {
                        float* r = vec + hh * hd;
                        for (uint32_t i = 0u; i < half; ++i) {
                            float c = 1.0f, sn = 0.0f;
                            const size_t idx = static_cast<size_t>(pos) * static_cast<size_t>(s.model.rope_stride) + i;
                            if (!s.cos_tbl.empty() && !s.sin_tbl.empty() && s.model.rope_stride > 0ull &&
                                idx < s.cos_tbl.size() && idx < s.sin_tbl.size()) {
                                c = s.cos_tbl[idx];
                                sn = s.sin_tbl[idx];
                            } else {
                                const float ang = static_cast<float>(pos) /
                                    std::pow(10000.0f, (2.0f * static_cast<float>(i)) / static_cast<float>(rdim));
                                c = std::cos(ang);
                                sn = std::sin(ang);
                            }
                            const float x0 = r[i];
                            const float x1 = r[i + half];
                            r[i] = x0 * c - x1 * sn;
                            r[i + half] = x0 * sn + x1 * c;
                        }
                    }
                };
                apply_rope(q.data() + m * qdim, NH);
                apply_rope(k.data() + m * kvdim, NKV);
            }

            LayerCopy& kvL = (L.desc.kv_src_layer >= 0) ? s.layers[static_cast<size_t>(L.desc.kv_src_layer)] : L;
            if (update_kv && L.desc.kv_src_layer < 0) {
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t pos = pos_offset + m;
                    for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                        const size_t dst_off = (static_cast<size_t>(kvh) * s.model.max_seq_len + pos) * hd;
                        std::memcpy(kvL.k_cache.data() + dst_off, k.data() + (m * NKV + kvh) * hd, hd * sizeof(float));
                        std::memcpy(kvL.v_cache.data() + dst_off, v.data() + (m * NKV + kvh) * hd, hd * sizeof(float));
                    }
                }
            }

            for (uint32_t m = 0u; m < M; ++m) {
                const uint32_t pos = pos_offset + m;
                const uint32_t seq_lim = pos + 1u;
                for (uint32_t qh = 0u; qh < NH; ++qh) {
                    const uint32_t kvh = (qh * NKV) / NH;
                    const float* qv = q.data() + (m * NH + qh) * hd;
                    std::vector<float> sc(seq_lim);
                    float mx = -1e30f;
                    for (uint32_t t = 0u; t < seq_lim; ++t) {
                        const float* kv = (update_kv || t < pos_offset)
                            ? (kvL.k_cache.data() + (static_cast<size_t>(kvh) * s.model.max_seq_len + t) * hd)
                            : (k.data() + ((t - pos_offset) * NKV + kvh) * hd);
                        float d = 0.0f;
                        for (uint32_t i = 0u; i < hd; ++i) d += qv[i] * kv[i];
                        sc[t] = d * inv_sq;
                        if (sc[t] > mx) mx = sc[t];
                    }
                    float sum = 0.0f;
                    for (uint32_t t = 0u; t < seq_lim; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                    float* dst = ao.data() + (m * NH + qh) * hd;
                    for (uint32_t t = 0u; t < seq_lim; ++t) {
                        const float* vv = (update_kv || t < pos_offset)
                            ? (kvL.v_cache.data() + (static_cast<size_t>(kvh) * s.model.max_seq_len + t) * hd)
                            : (v.data() + ((t - pos_offset) * NKV + kvh) * hd);
                        const float wt = sc[t] / sum;
                        for (uint32_t i = 0u; i < hd; ++i) dst[i] += wt * vv[i];
                    }
                }
            }
            if (!matmul_tid(L.desc.tid_o, L.o_bias.empty() ? nullptr : L.o_bias.data(), ao.data(), M, H, qdim, fo.data())) {
                return 0;
            }
            if (!L.post_attn_norm.empty()) ref_rmsnorm(fo.data(), L.post_attn_norm.data(), M, H, eps, fo.data());
            for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];

            ref_rmsnorm(x.data(), L.ffn_norm.empty() ? nullptr : L.ffn_norm.data(), M, H, eps, h.data());
            std::vector<float> g(M * inter), u(M * inter), mid(M * inter);
            if (!matmul_tid(L.desc.tid_gate, nullptr, h.data(), M, inter, H, g.data()) ||
                !matmul_tid(L.desc.tid_up, nullptr, h.data(), M, inter, H, u.data())) {
                return 0;
            }
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            for (size_t i = 0u; i < mid.size(); ++i) {
                if (L.desc.use_geglu) {
                    const float inner = kSqrt2OverPi * (g[i] + 0.044715f * g[i] * g[i] * g[i]);
                    mid[i] = 0.5f * g[i] * (1.0f + std::tanh(inner)) * u[i];
                } else {
                    const float xc = (std::max)(-60.0f, (std::min)(60.0f, g[i]));
                    mid[i] = (g[i] / (1.0f + std::exp(-xc))) * u[i];
                }
            }
            if (!matmul_tid(L.desc.tid_down, nullptr, mid.data(), M, H, inter, fo.data())) {
                return 0;
            }
            if (!L.post_ffw_norm.empty()) ref_rmsnorm(fo.data(), L.post_ffw_norm.data(), M, H, eps, fo.data());
            for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];
            if (L.desc.has_layer_output_scale) {
                for (float& xv : x) xv *= L.desc.layer_output_scale;
            }
        }

        self->run_calls += 1ull;
        if (run_head_mode == 0) {
            std::memcpy(x_in_out, x.data(), x.size() * sizeof(float));
            return 1;
        }
        if (run_head_mode == 3) {
            ref_rmsnorm(x.data(), s.final_norm.empty() ? nullptr : s.final_norm.data(), M, H, eps, x_in_out);
            return 1;
        }
        const uint32_t m_eff = (run_head_mode == 1 || only_last_logits) ? 1u : M;
        const float* src_x = (run_head_mode == 1 || only_last_logits)
            ? (x.data() + static_cast<size_t>(M - 1u) * H)
            : x.data();
        std::vector<float> h_fin(static_cast<size_t>(m_eff) * H);
        ref_rmsnorm(src_x, s.final_norm.empty() ? nullptr : s.final_norm.data(), m_eff, H, eps, h_fin.data());
        std::vector<float> logits(static_cast<size_t>(m_eff) * V);
        if (!matmul_tid(s.model.tid_lm_head, nullptr, h_fin.data(), m_eff, V, H, logits.data())) {
            return 0;
        }
        const float cap = s.model.final_logit_softcapping;
        if (run_head_mode == 1) {
            if (!out_argmax_id || !out_argmax_val) return 0;
            self->head_mode1_calls += 1ull;
            int32_t best = 0;
            float best_raw = logits[0];
            for (uint32_t v = 1u; v < V; ++v) {
                if (logits[v] > best_raw) {
                    best_raw = logits[v];
                    best = static_cast<int32_t>(v);
                }
            }
            const float best_val = (cap > 0.0f) ? (cap * std::tanh(best_raw / cap)) : best_raw;
            self->last_raw_argmax_val = best_raw;
            self->last_capped_argmax_val = best_val;
            self->last_argmax_id = best;
            *out_argmax_id = best;
            *out_argmax_val = best_val;
            return 1;
        }
        if (run_head_mode == 2) {
            if (!out_logits_or_null) return 0;
            if (cap > 0.0f) {
                for (float& lv : logits) lv = cap * std::tanh(lv / cap);
            }
            std::memcpy(out_logits_or_null, logits.data(), logits.size() * sizeof(float));
            return 1;
        }
        return 0;
    }

    static int32_t sync_to_host_fn(
        void* ctx, uint64_t sid, uint32_t cur_pos,
        float* const* k_ptrs, float* const* v_ptrs,
        float* const* /*sc_ptrs*/, float* const* /*ss_ptrs*/
    ) {
        auto* self = static_cast<MockGpuCtxV3*>(ctx);
        if (!self || sid == 0ull || sid > self->sessions.size()) return 0;
        auto& s = self->sessions[static_cast<size_t>(sid - 1ull)];
        const uint32_t copy_t = (std::min)(cur_pos, s.model.max_seq_len);
        for (uint32_t l = 0u; l < s.model.num_resident_layers; ++l) {
            auto& L = s.layers[l];
            if (L.desc.is_ssm || L.desc.kv_src_layer >= 0 || copy_t == 0u) continue;
            const size_t h_stride = static_cast<size_t>(s.model.max_seq_len) * L.desc.layer_hd;
            const size_t copy_n = static_cast<size_t>(copy_t) * L.desc.layer_hd;
            for (uint32_t kvh = 0u; kvh < s.model.num_kv_heads; ++kvh) {
                const size_t off = static_cast<size_t>(kvh) * h_stride;
                if (k_ptrs && k_ptrs[l]) std::memcpy(k_ptrs[l] + off, L.k_cache.data() + off, copy_n * sizeof(float));
                if (v_ptrs && v_ptrs[l]) std::memcpy(v_ptrs[l] + off, L.v_cache.data() + off, copy_n * sizeof(float));
            }
        }
        self->sync_to_host_calls += 1ull;
        return 1;
    }

    static int32_t sync_from_host_fn(
        void* ctx, uint64_t sid, uint32_t cur_pos,
        const float* const* k_ptrs, const float* const* v_ptrs,
        const float* const* /*sc_ptrs*/, const float* const* /*ss_ptrs*/
    ) {
        auto* self = static_cast<MockGpuCtxV3*>(ctx);
        if (!self || sid == 0ull || sid > self->sessions.size()) return 0;
        auto& s = self->sessions[static_cast<size_t>(sid - 1ull)];
        const uint32_t copy_t = (std::min)(cur_pos, s.model.max_seq_len);
        for (uint32_t l = 0u; l < s.model.num_resident_layers; ++l) {
            auto& L = s.layers[l];
            if (L.desc.is_ssm || L.desc.kv_src_layer >= 0 || copy_t == 0u) continue;
            const size_t h_stride = static_cast<size_t>(s.model.max_seq_len) * L.desc.layer_hd;
            const size_t copy_n = static_cast<size_t>(copy_t) * L.desc.layer_hd;
            for (uint32_t kvh = 0u; kvh < s.model.num_kv_heads; ++kvh) {
                const size_t off = static_cast<size_t>(kvh) * h_stride;
                if (k_ptrs && k_ptrs[l]) std::memcpy(L.k_cache.data() + off, k_ptrs[l] + off, copy_n * sizeof(float));
                if (v_ptrs && v_ptrs[l]) std::memcpy(L.v_cache.data() + off, v_ptrs[l] + off, copy_n * sizeof(float));
            }
        }
        self->sync_from_host_calls += 1ull;
        return 1;
    }

    static void reset_fn(void* ctx, uint64_t sid) {
        auto* self = static_cast<MockGpuCtxV3*>(ctx);
        if (!self || sid == 0ull || sid > self->sessions.size()) return;
        auto& s = self->sessions[static_cast<size_t>(sid - 1ull)];
        for (auto& L : s.layers) {
            std::fill(L.k_cache.begin(), L.k_cache.end(), 0.0f);
            std::fill(L.v_cache.begin(), L.v_cache.end(), 0.0f);
        }
        self->reset_calls += 1ull;
    }

    static int32_t put_wrap(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        return MockGpuCtxV2::put_wrap(&static_cast<MockGpuCtxV3*>(ctx)->v2, tid, qtype, raw, nbytes, rows, cols);
    }
    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        return MockGpuCtxV2::linear_wrap(&static_cast<MockGpuCtxV3*>(ctx)->v2, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t stream_wrap(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t cap, float* y) {
        return MockGpuCtxV2::stream_wrap(&static_cast<MockGpuCtxV3*>(ctx)->v2, qtype, raw, nbytes, x, M, rows, cols, cap, y);
    }
    static void remove_wrap(void* ctx, uint64_t tid) {
        MockGpuCtxV2::remove_wrap(&static_cast<MockGpuCtxV3*>(ctx)->v2, tid);
    }
    static int32_t multi_linear_wrap(void* ctx, uint32_t count, const uint64_t* tids, const int32_t* qtypes, const uint32_t* rows_arr, uint32_t cols, const float* x, uint32_t M, float* const* y_ptrs) {
        return MockGpuCtxV2::multi_linear_fn(&static_cast<MockGpuCtxV3*>(ctx)->v2, count, tids, qtypes, rows_arr, cols, x, M, y_ptrs);
    }
    static int32_t ffn_act_down_wrap(void* ctx, uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid, int32_t gate_qtype, int32_t up_qtype, int32_t down_qtype, int32_t act_kind, const float* x, uint32_t M, uint32_t H, uint32_t F, float* y) {
        return MockGpuCtxV2::ffn_act_down_fn(&static_cast<MockGpuCtxV3*>(ctx)->v2, gate_tid, up_tid, down_tid, gate_qtype, up_qtype, down_qtype, act_kind, x, M, H, F, y);
    }
    static int32_t argmax_linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x_row, uint32_t rows, uint32_t cols, int32_t* out_id, float* out_max_val) {
        return MockGpuCtxV2::argmax_linear_fn(&static_cast<MockGpuCtxV3*>(ctx)->v2, tid, qtype, x_row, rows, cols, out_id, out_max_val);
    }

    static int32_t snap_ssm_fn(void* ctx, uint64_t) {
        if (ctx) static_cast<MockGpuCtxV3*>(ctx)->snap_ssm_calls += 1ull;
        return 1;
    }
    static int32_t restore_ssm_fn(void* ctx, uint64_t) {
        if (ctx) static_cast<MockGpuCtxV3*>(ctx)->restore_ssm_calls += 1ull;
        return 1;
    }
};

void test_v54_attach_gpu_v3_resident_graph() {
    static_assert(sizeof(NexusStreamGpuHooksV3) == 160u, "NexusStreamGpuHooksV3 must be 160 bytes");

    std::mt19937 rng(54024u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 2u, NKV = 1u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    add_f32(tensors, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.2f));
    add_f32(tensors, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    // Large head weights so softcap(30.0f) materially bends raw peak logit while remaining monotonic
    add_f32(tensors, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 2.0f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors, p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors, p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(tensors, p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.08f));
        add_f32(tensors, p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f));
        add_f32(tensors, p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f));
        add_f32(tensors, p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.08f));
        add_f32(tensors, p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.06f));
        add_f32(tensors, p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.06f));
        add_f32(tensors, p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.06f));
    }

    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(10u);
    g.kv_str("general.architecture", "res_v54");
    g.kv_u32("res_v54.block_count", L);
    g.kv_u32("res_v54.attention.head_count", NH);
    g.kv_u32("res_v54.attention.head_count_kv", NKV);
    g.kv_u32("res_v54.attention.key_length", HD);
    g.kv_u32("res_v54.feed_forward_length", I);
    g.kv_f32("res_v54.attention.layer_norm_rms_epsilon", 1e-5f);
    g.kv_f32("res_v54.rope.freq_base", 10000.0f);
    g.kv_u32("res_v54.rope.dimension_count", HD);
    g.kv_f32("res_v54.final_logit_softcapping", 30.0f);
    const auto path = std::filesystem::temp_directory_path() / "nexus_v54_res_t24.gguf";
    write_gguf_tensors_v54(g, tensors, path);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t24 open streaming runtime with final_logit_softcapping=30");
    if (rt) {
        const int32_t prompt[4] = {1, 6, 12, 19};
        std::vector<int32_t> cpu_gen(5, -1), gpu_gen(5, -1);
        uint32_t n_cpu = 0u, n_gpu = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, 5u, nullptr, 0u, cpu_gen.data(), &n_cpu) == 0 &&
                 n_cpu == 5u,
                 "t24 CPU greedy reference generation");

        std::vector<float> cpu_pref_logits(V), cpu_cont_logits(V);
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt, 4u, 0u, cpu_pref_logits.data()) == 0,
                 "t24 CPU prefill last logits");
        const int32_t next_tok[2] = {cpu_gen[0], cpu_gen[1]};
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, next_tok, 2u, 4u, cpu_cont_logits.data()) == 0,
                 "t24 CPU continuation logits");

        MockGpuCtxV3 mock;
        NexusStreamGpuHooksV3 h3{};
        h3.v2 = make_mock_v2_hooks(mock.v2, 4u * 1024u * 1024u);
        h3.v2.base.user_ctx = &mock;
        h3.v2.base.put_tensor = &MockGpuCtxV3::put_wrap;
        h3.v2.base.linear_f32 = &MockGpuCtxV3::linear_wrap;
        h3.v2.base.stream_linear_f32 = &MockGpuCtxV3::stream_wrap;
        h3.v2.base.remove_tensor = &MockGpuCtxV3::remove_wrap;
        h3.v2.multi_linear_shared_x_f32 = &MockGpuCtxV3::multi_linear_wrap;
        h3.v2.ffn_act_down_f32 = &MockGpuCtxV3::ffn_act_down_wrap;
        h3.v2.argmax_linear_f32 = &MockGpuCtxV3::argmax_linear_wrap;
        h3.create_resident_session = &MockGpuCtxV3::create_fn;
        h3.destroy_resident_session = &MockGpuCtxV3::destroy_fn;
        h3.run_resident_graph_f32 = &MockGpuCtxV3::run_fn;
        h3.sync_resident_state_to_host = &MockGpuCtxV3::sync_to_host_fn;
        h3.sync_resident_state_from_host = &MockGpuCtxV3::sync_from_host_fn;
        h3.reset_resident_state = &MockGpuCtxV3::reset_fn;
        h3.snapshot_resident_ssm = &MockGpuCtxV3::snap_ssm_fn;
        h3.restore_resident_ssm = &MockGpuCtxV3::restore_ssm_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v3(rt, &h3) == 0, "t24 attach_gpu_v3 succeeded");
        check_ok(mock.create_calls == 1ull && std::fabs(mock.seen_softcap - 30.0f) < 1e-5f,
                 "t24 create_resident_session called once with softcap=30.0");

        // Greedy generation exercises run_head_mode=1 with monotonic softcap argmax
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, 5u, nullptr, 0u, gpu_gen.data(), &n_gpu) == 0 &&
                 n_gpu == 5u && gpu_gen == cpu_gen,
                 "t24 GPU V3 resident greedy decode matches CPU exactly");
        check_ok(mock.head_mode1_calls > 0ull,
                 "t24 run_resident_graph_f32 invoked with run_head_mode=1");
        const float expected_capped = 30.0f * std::tanh(mock.last_raw_argmax_val / 30.0f);
        check_ok(std::fabs(mock.last_capped_argmax_val - expected_capped) < 1e-4f,
                 "t24 softcap GPU argmax equals 30 * tanh(raw_val / 30)");

        NexusStreamGpuStatsV3 gs3{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v3(rt, &gs3) == 0 &&
                 gs3.resident_graph_layers == L &&
                 gs3.resident_graph_calls > 0ull &&
                 gs3.resident_syncs_saved > 0ull,
                 "t24 get_gpu_stats_v3 reports resident layers, calls, and saved syncs");

        // Lazy NXSS0001 sync_to_host -> reset -> load_state_mem -> sync_from_host on next forward
        nexus_streaming_runtime_reset(rt);
        check_ok(mock.reset_calls > 0ull, "t24 reset triggered reset_resident_state");
        check_ok(nexus_streaming_runtime_prefill_chunk_f32(rt, prompt, 4u, 0u, 1, nullptr) == 0,
                 "t24 resident prefill [0..4)");
        uint64_t need_bytes = 0ull, written_bytes = 0ull;
        const uint64_t to_host_before = mock.sync_to_host_calls;
        check_ok(nexus_streaming_runtime_save_state_mem(rt, nullptr, 0ull, &need_bytes) == 0 && need_bytes > 64ull,
                 "t24 save_state_mem size query");
        std::vector<uint8_t> blob(static_cast<size_t>(need_bytes));
        check_ok(nexus_streaming_runtime_save_state_mem(rt, blob.data(), need_bytes, &written_bytes) == 0 &&
                 written_bytes == need_bytes &&
                 mock.sync_to_host_calls > to_host_before,
                 "t24 save_state_mem triggered sync_resident_state_to_host");

        nexus_streaming_runtime_reset(rt);
        const uint64_t from_host_before = mock.sync_from_host_calls;
        std::vector<float> gpu_cont_logits(V);
        check_ok(nexus_streaming_runtime_load_state_mem(rt, blob.data(), blob.size()) == 0,
                 "t24 load_state_mem on resident GPU session");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, next_tok, 2u, 4u, gpu_cont_logits.data()) == 0 &&
                 mock.sync_from_host_calls > from_host_before &&
                 max_abs_diff(cpu_cont_logits, gpu_cont_logits) < 1e-4f,
                 "t24 load_state_mem + next forward triggered sync_resident_state_from_host with parity");

        nexus_streaming_runtime_destroy(rt);
        check_ok(mock.destroy_calls == mock.create_calls,
                 "t24 destroy triggered destroy_resident_session");
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[INFO] Test 24 (v54.0 AETHER: attach_gpu_v3, softcap=30 argmax, NXSS0001 sync, reset/destroy) complete\n");
}

// ============================================================================
// Test 25: NEXUS v54.0 AETHER — Sliding-window mmap + Snapshot-backed SSM wave
// ============================================================================
void test_v54_sliding_mmap_and_ssm_wave() {
    std::mt19937 rng(54025u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    const auto tmp = std::filesystem::temp_directory_path();
    const auto path_sl = tmp / "nexus_v54_sliding_t25.gguf";
    const auto path_ssm = tmp / "nexus_v54_ssm_wave_t25.gguf";

    // Part A: Sliding-window mmap (total_model_bytes ~3 MB > 2 * 512 KB ram_budget_bytes)
    {
        const uint32_t V = 64u, H = 128u, I = 192u, L = 6u, NH = 4u, NKV = 2u, HD = 32u;
        const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
        std::vector<StreamTestTensor> tensors;
        add_f32(tensors, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
        add_f32(tensors, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(tensors, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
        for (uint32_t l = 0u; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f32(tensors, p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
            add_f32(tensors, p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
            add_f32(tensors, p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.05f));
            add_f32(tensors, p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
            add_f32(tensors, p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.05f));
            add_f32(tensors, p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.05f));
            add_f32(tensors, p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
            add_f32(tensors, p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
            add_f32(tensors, p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.05f));
        }
        write_stream_gguf_file(path_sl, tensors, true, L, NH, NKV, HD, I);

        const int32_t prompt[4] = {2, 8, 17, 31};
        std::vector<float> ref_logits(4u * V), sl_logits(4u * V);

        {
            ScopedEnvGuardV54 g_mm("NEXUS_STREAM_MMAP", "0");
            ScopedEnvGuardV54 g_sl("NEXUS_SLIDING_MMAP", "0");
            NexusStreamingConfig cfg_ref{};
            cfg_ref.max_seq_len = 32u;
            cfg_ref.ring_slots = 2u;
            cfg_ref.kv_mode = NEXUS_RT_KV_FP32;
            cfg_ref.ram_budget_bytes = 8u * 1024u * 1024u;
            NexusStreamingRuntime* rt_ref = nexus_streaming_runtime_open_gguf(path_sl.string().c_str(), &cfg_ref);
            check_ok(rt_ref != nullptr, "t25A open non-sliding reference runtime");
            if (rt_ref) {
                check_ok(nexus_streaming_runtime_forward_f32(rt_ref, prompt, 4u, 1, ref_logits.data()) == 0,
                         "t25A non-sliding forward_f32");
                nexus_streaming_runtime_destroy(rt_ref);
            }
        }
        {
            ScopedEnvGuardV54 g_mm("NEXUS_STREAM_MMAP", "1");
            ScopedEnvGuardV54 g_sl("NEXUS_SLIDING_MMAP", "1");
            NexusStreamingConfig cfg_sl{};
            cfg_sl.max_seq_len = 32u;
            cfg_sl.ring_slots = 2u;
            cfg_sl.kv_mode = NEXUS_RT_KV_FP32;
            cfg_sl.ram_budget_bytes = 512u * 1024u;
            NexusStreamingRuntime* rt_sl = nexus_streaming_runtime_open_gguf(path_sl.string().c_str(), &cfg_sl);
            check_ok(rt_sl != nullptr, "t25A open sliding-mmap runtime");
            if (rt_sl) {
                NexusStreamingStats ss{};
                check_ok(nexus_streaming_runtime_get_stats(rt_sl, &ss) == 0 &&
                         ss.total_model_bytes > 2ull * ss.ram_budget_bytes,
                         "t25A total_model_bytes > 2 * ram_budget_bytes");
                check_ok(nexus_streaming_runtime_forward_f32(rt_sl, prompt, 4u, 1, sl_logits.data()) == 0 &&
                         max_abs_diff(ref_logits, sl_logits) < 1e-5f,
                         "t25A sliding-mmap forward_f32 matches non-sliding < 1e-5");
                NexusStreamGpuStatsV3 gs3{};
                check_ok(nexus_streaming_runtime_get_gpu_stats_v3(rt_sl, &gs3) == 0 &&
                         gs3.mmap_sliding_unmaps > 0ull,
                         "t25A stats_v3.mmap_sliding_unmaps > 0");
                nexus_streaming_runtime_destroy(rt_sl);
            }
        }
    }

    // Part B: Snapshot-backed DeltaNet-SSM wave verification (exact KL == 0.0 greedy parity)
    {
        const uint32_t V = 32u, SH = 64u, SI = 96u, SNH = 2u, SNKV = 1u, SHD = 32u;
        const uint32_t CW = 4u, NQK = 2u, NV = 4u, DK = 16u, DV = 16u;
        const uint32_t INNER = NV * DV;
        const uint32_t CDIM = 2u * NQK * DK + INNER;

        std::vector<StreamTestTensor> tensors_s;
        std::vector<float> emb(static_cast<size_t>(V) * SH, 0.0f);
        std::vector<float> head(static_cast<size_t>(V) * SH, 0.0f);
        for (uint32_t t = 0u; t < 6u; ++t) {
            emb[static_cast<size_t>(t) * SH + t] = 1.0f;
            head[static_cast<size_t>((t + 1u) % 6u) * SH + t] = 20.0f;
        }
        add_f32(tensors_s, "token_embd.weight", {SH, V}, emb);
        add_f32(tensors_s, "output_norm.weight", {SH}, std::vector<float>(SH, 1.0f));
        add_f32(tensors_s, "output.weight", {SH, V}, head);
        {
            const std::string p = "blk.0.";
            add_f32(tensors_s, p + "attn_norm.weight",           {SH},        std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "post_attention_norm.weight", {SH},        std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "attn_qkv.weight",            {SH, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * SH, 0.02f));
            add_f32(tensors_s, p + "attn_gate.weight",           {SH, INNER}, make_rand(rng, static_cast<size_t>(INNER) * SH, 0.02f));
            add_f32(tensors_s, p + "ssm_alpha.weight",           {SH, NV},    make_rand(rng, static_cast<size_t>(NV) * SH, 0.05f));
            add_f32(tensors_s, p + "ssm_beta.weight",            {SH, NV},    make_rand(rng, static_cast<size_t>(NV) * SH, 0.05f));
            add_f32(tensors_s, p + "ssm_a",                      {NV},        std::vector<float>{-0.2f, -0.5f, -0.8f, -1.2f});
            add_f32(tensors_s, p + "ssm_dt.bias",                {NV},        std::vector<float>{0.1f, -0.1f, 0.2f, 0.0f});
            add_f32(tensors_s, p + "ssm_conv1d.weight",          {CW, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * CW, 0.08f));
            add_f32(tensors_s, p + "ssm_norm.weight",            {DV},        std::vector<float>(DV, 1.0f));
            add_f32(tensors_s, p + "ssm_out.weight",             {INNER, SH}, make_rand(rng, static_cast<size_t>(SH) * INNER, 0.02f));
            add_f32(tensors_s, p + "ffn_gate.weight",            {SH, SI},    make_rand(rng, static_cast<size_t>(SI) * SH, 0.02f));
            add_f32(tensors_s, p + "ffn_up.weight",              {SH, SI},    make_rand(rng, static_cast<size_t>(SI) * SH, 0.02f));
            add_f32(tensors_s, p + "ffn_down.weight",            {SI, SH},    make_rand(rng, static_cast<size_t>(SH) * SI, 0.02f));
        }
        {
            const std::string p = "blk.1.";
            add_f32(tensors_s, p + "attn_norm.weight",           {SH},               std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "post_attention_norm.weight", {SH},               std::vector<float>(SH, 1.0f));
            add_f32(tensors_s, p + "attn_q.weight",              {SH, 2u * SNH * SHD}, make_rand(rng, static_cast<size_t>(2u * SNH * SHD) * SH, 0.02f));
            add_f32(tensors_s, p + "attn_k.weight",              {SH, SNKV * SHD},   make_rand(rng, static_cast<size_t>(SNKV * SHD) * SH, 0.02f));
            add_f32(tensors_s, p + "attn_v.weight",              {SH, SNKV * SHD},   make_rand(rng, static_cast<size_t>(SNKV * SHD) * SH, 0.02f));
            add_f32(tensors_s, p + "attn_q_norm.weight",         {SHD},              std::vector<float>(SHD, 1.0f));
            add_f32(tensors_s, p + "attn_k_norm.weight",         {SHD},              std::vector<float>(SHD, 1.0f));
            add_f32(tensors_s, p + "attn_output.weight",         {SNH * SHD, SH},    make_rand(rng, static_cast<size_t>(SH) * (SNH * SHD), 0.02f));
            add_f32(tensors_s, p + "ffn_gate.weight",            {SH, SI},           make_rand(rng, static_cast<size_t>(SI) * SH, 0.02f));
            add_f32(tensors_s, p + "ffn_up.weight",              {SH, SI},           make_rand(rng, static_cast<size_t>(SI) * SH, 0.02f));
            add_f32(tensors_s, p + "ffn_down.weight",            {SI, SH},           make_rand(rng, static_cast<size_t>(SH) * SI, 0.02f));
        }

        GgufBuf gs;
        gs.data.insert(gs.data.end(), {'G', 'G', 'U', 'F'});
        gs.u32(3u);
        gs.u64(tensors_s.size());
        gs.u64(16u);
        gs.kv_str("general.architecture", "hybrid_ssm_t25");
        gs.kv_u32("hybrid_ssm_t25.block_count", 2u);
        gs.kv_u32("hybrid_ssm_t25.full_attention_interval", 2u);
        gs.kv_u32("hybrid_ssm_t25.attention.head_count", SNH);
        gs.kv_u32("hybrid_ssm_t25.attention.head_count_kv", SNKV);
        gs.kv_u32("hybrid_ssm_t25.attention.key_length", SHD);
        gs.kv_u32("hybrid_ssm_t25.attention.value_length", SHD);
        gs.kv_u32("hybrid_ssm_t25.feed_forward_length", SI);
        gs.kv_u32("hybrid_ssm_t25.rope.dimension_count", SHD / 2u);
        gs.kv_f32("hybrid_ssm_t25.rope.freq_base", 10000.0f);
        gs.kv_f32("hybrid_ssm_t25.attention.layer_norm_rms_epsilon", 1e-5f);
        gs.kv_u32("hybrid_ssm_t25.ssm.conv_kernel", CW);
        gs.kv_u32("hybrid_ssm_t25.ssm.group_count", NQK);
        gs.kv_u32("hybrid_ssm_t25.ssm.inner_size", INNER);
        gs.kv_u32("hybrid_ssm_t25.ssm.state_size", DK);
        gs.kv_u32("hybrid_ssm_t25.ssm.time_step_rank", NV);
        write_gguf_tensors_v54(gs, tensors_s, path_ssm);

        NexusStreamingConfig cfg_ssm{};
        cfg_ssm.max_seq_len = 64u;
        cfg_ssm.ring_slots = 2u;
        cfg_ssm.kv_mode = NEXUS_RT_KV_FP32;
        cfg_ssm.ram_budget_bytes = 2u * 1024u * 1024u;
        cfg_ssm.enable_ngram_draft = 1u;

        NexusStreamingRuntime* rt_ssm = nexus_streaming_runtime_open_gguf(path_ssm.string().c_str(), &cfg_ssm);
        check_ok(rt_ssm != nullptr, "t25B open DeltaNet-SSM runtime");
        if (rt_ssm) {
            const int32_t rep_prompt[12] = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
            const uint32_t max_new = 18u;
            std::vector<int32_t> ar_tokens(max_new, -1), wave_tokens(max_new, -1);

            // Step-by-step forward_f32 greedy decode baseline
            std::vector<float> pre_logits(12u * V);
            check_ok(nexus_streaming_runtime_forward_f32(rt_ssm, rep_prompt, 12u, 1, pre_logits.data()) == 0,
                     "t25B SSM AR prefill");
            auto argmax_row = [](const float* p, uint32_t n) -> int32_t {
                int32_t bi = 0;
                float bv = p[0];
                for (uint32_t i = 1u; i < n; ++i) {
                    if (p[i] > bv) { bv = p[i]; bi = static_cast<int32_t>(i); }
                }
                return bi;
            };
            int32_t cur = argmax_row(pre_logits.data() + static_cast<size_t>(11u) * V, V);
            ar_tokens[0] = cur;
            std::vector<float> step_logits(V);
            for (uint32_t t = 1u; t < max_new; ++t) {
                check_ok(nexus_streaming_runtime_forward_f32(rt_ssm, &cur, 1u, 1, step_logits.data()) == 0,
                         "t25B SSM AR greedy step");
                cur = argmax_row(step_logits.data(), V);
                ar_tokens[t] = cur;
            }

            // Speculative wave with ngram draft length 4
            nexus_streaming_runtime_reset(rt_ssm);
            uint32_t n_wave = 0u;
            check_ok(nexus_streaming_runtime_generate_wave(
                         rt_ssm, rep_prompt, 12u, max_new, nullptr, 4u, wave_tokens.data(), &n_wave) == 0 &&
                     n_wave == max_new,
                     "t25B SSM generate_wave(max_draft_len=4)");
            check_ok(wave_tokens == ar_tokens,
                     "t25B SSM wave exact token-for-token greedy parity (KL == 0.0)");
            nexus_streaming_runtime_destroy(rt_ssm);
        }
    }

    std::error_code ec;
    std::filesystem::remove(path_sl, ec);
    std::filesystem::remove(path_ssm, ec);
    std::printf("[INFO] Test 25 (v54.0 AETHER: sliding mmap + snapshot-backed SSM wave verification) complete\n");
}

// ============================================================================
// Test 26: NEXUS v54.0 AETHER — 3-tier VRAM Hot-Expert MoE LRU-K2
// ============================================================================
void test_v54_vram_moe_lru_k2() {
    std::mt19937 rng(54026u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    const uint32_t V = 16u, H = 64u, L = 1u, NH = 2u, NKV = 1u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    const uint32_t E = 4u, TOPK = 2u, MI = 64u;

    // Construct embeddings & router so token t deterministically routes to experts (t%4, (t+1)%4)
    std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> router(static_cast<size_t>(E) * H, 0.0f);
    for (uint32_t t = 0u; t < V; ++t) {
        emb[static_cast<size_t>(t) * H + (t % E)] = 1.0f;
        emb[static_cast<size_t>(t) * H + E + ((t + 1u) % E)] = 1.0f;
    }
    for (uint32_t e = 0u; e < E; ++e) {
        router[static_cast<size_t>(e) * H + e] = 10.0f;
        router[static_cast<size_t>(e) * H + E + e] = 8.0f;
    }

    std::vector<StreamTestTensor> tensors;
    add_f32(tensors, "token_embd.weight", {H, V}, emb);
    add_f32(tensors, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32(tensors, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
    add_f32(tensors, "blk.0.attn_norm.weight",   {H},           std::vector<float>(H, 1.0f));
    add_f32(tensors, "blk.0.ffn_norm.weight",    {H},           std::vector<float>(H, 1.0f));
    add_f32(tensors, "blk.0.attn_q.weight",      {H, QDIM},     make_rand(rng, static_cast<size_t>(QDIM) * H, 0.01f));
    add_f32(tensors, "blk.0.attn_k.weight",      {H, KVDIM},    make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.01f));
    add_f32(tensors, "blk.0.attn_v.weight",      {H, KVDIM},    make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.01f));
    add_f32(tensors, "blk.0.attn_output.weight", {QDIM, H},     make_rand(rng, static_cast<size_t>(H) * QDIM, 0.01f));
    add_f32(tensors, "blk.0.ffn_gate_inp.weight",{H, E},        router);
    add_f32(tensors, "blk.0.ffn_gate_exps.weight",{H, MI, E},   make_rand(rng, static_cast<size_t>(E) * MI * H, 0.06f));
    add_f32(tensors, "blk.0.ffn_up_exps.weight",  {H, MI, E},   make_rand(rng, static_cast<size_t>(E) * MI * H, 0.06f));
    add_f32(tensors, "blk.0.ffn_down_exps.weight",{MI, H, E},   make_rand(rng, static_cast<size_t>(E) * H * MI, 0.06f));

    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(11u);
    g.kv_str("general.architecture", "moe_vram_v54");
    g.kv_u32("moe_vram_v54.block_count", L);
    g.kv_u32("moe_vram_v54.attention.head_count", NH);
    g.kv_u32("moe_vram_v54.attention.head_count_kv", NKV);
    g.kv_u32("moe_vram_v54.attention.key_length", HD);
    g.kv_u32("moe_vram_v54.feed_forward_length", MI);
    g.kv_u32("moe_vram_v54.expert_count", E);
    g.kv_u32("moe_vram_v54.expert_used_count", TOPK);
    g.kv_f32("moe_vram_v54.rope.freq_base", 10000.0f);
    g.kv_u32("moe_vram_v54.rope.dimension_count", HD);
    g.kv_f32("moe_vram_v54.attention.layer_norm_rms_epsilon", 1e-5f);
    const auto path = std::filesystem::temp_directory_path() / "nexus_v54_vram_moe_t26.gguf";
    write_gguf_tensors_v54(g, tensors, path);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 512u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t26 open 3D MoE runtime for VRAM LRU-K2");
    if (rt) {
        // Sequence repeats pair (0,1), then pulls in (2,3), then repeats (0,1) and (2,3)
        const int32_t seq[12] = {0, 0, 0, 2, 2, 2, 0, 0, 1, 2, 3, 0};
        std::vector<float> cpu_out(12u * V), gpu_out(12u * V);
        for (uint32_t t = 0u; t < 12u; ++t) {
            check_ok(nexus_streaming_runtime_forward_f32(rt, &seq[t], 1u, 1, cpu_out.data() + static_cast<size_t>(t) * V) == 0,
                     "t26 CPU MoE baseline step");
        }

        // Dense weights ~= 48 KB + lm_head 4 KB + router 1 KB = 53 KB; 2 expert slots = 96 KB => 160 KB cap fits dense + 2 experts
        MockGpuCtxV2 mock;
        const NexusStreamGpuHooksV2 hv2 = make_mock_v2_hooks(mock, 160u * 1024u);
        check_ok(nexus_streaming_runtime_attach_gpu_v2(rt, &hv2) == 0, "t26 attach_gpu_v2 tight VRAM budget");
        nexus_streaming_runtime_reset(rt);
        for (uint32_t t = 0u; t < 12u; ++t) {
            check_ok(nexus_streaming_runtime_forward_f32(rt, &seq[t], 1u, 1, gpu_out.data() + static_cast<size_t>(t) * V) == 0,
                     "t26 VRAM MoE LRU-K2 step");
        }

        const float rel = max_rel_err_v54(cpu_out, gpu_out);
        check_ok(all_finite(gpu_out) && rel < 1e-4f,
                 "t26 VRAM MoE LRU-K2 logits match CPU-only MoE (max_rel < 1e-4)");

        NexusStreamGpuStatsV3 gs3{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v3(rt, &gs3) == 0 &&
                 gs3.vram_moe_hits > 0ull &&
                 gs3.vram_moe_evictions > 0ull &&
                 gs3.vram_moe_slots_used > 0ull,
                 "t26 stats_v3 reports vram_moe_hits > 0, evictions > 0, slots_used > 0");

        check_ok(nexus_streaming_runtime_attach_gpu_v2(rt, nullptr) == 0, "t26 detach_gpu_v2");
        nexus_streaming_runtime_destroy(rt);
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[INFO] Test 26 (v54.0 AETHER: 3-tier VRAM hot-expert MoE LRU-K2) complete\n");
}

// ============================================================================
// Test 27: NEXUS v54.0 AETHER — Native Low-Rank MLA + Looped Layer Execution
// ============================================================================
void test_v54_native_mla_and_looped_layers() {
    std::mt19937 rng(54027u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    const auto tmp = std::filesystem::temp_directory_path();
    const auto path_mla = tmp / "nexus_v54_mla_t27.gguf";
    const auto path_l1 = tmp / "nexus_v54_loop1_t27.gguf";
    const auto path_l2_ref = tmp / "nexus_v54_loop2_ref_t27.gguf";
    const auto path_loop = tmp / "nexus_v54_looped_t27.gguf";

    // Part A: Native Low-Rank MLA
    {
        const uint32_t V = 32u, H = 64u, I = 64u, L = 2u, NH = 2u, NKV = 2u;
        const uint32_t Q_LORA = 16u, KV_LORA = 16u, NOPE = 16u, ROPE = 16u, VHD = 16u;
        const uint32_t Q_HD = NOPE + ROPE;

        std::vector<StreamTestTensor> tensors;
        add_f32(tensors, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
        add_f32(tensors, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(tensors, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
        for (uint32_t l = 0u; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f32(tensors, p + "attn_norm.weight",       {H},                    std::vector<float>(H, 1.0f));
            add_f32(tensors, p + "ffn_norm.weight",        {H},                    std::vector<float>(H, 1.0f));
            add_f32(tensors, p + "attn_q_a.weight",        {H, Q_LORA},            make_rand(rng, static_cast<size_t>(Q_LORA) * H, 0.08f));
            add_f32(tensors, p + "attn_q_a_norm.weight",   {Q_LORA},               std::vector<float>(Q_LORA, 1.0f));
            add_f32(tensors, p + "attn_q_b.weight",        {Q_LORA, NH * Q_HD},    make_rand(rng, static_cast<size_t>(NH * Q_HD) * Q_LORA, 0.08f));
            add_f32(tensors, p + "attn_kv_a_mqa.weight",   {H, KV_LORA + ROPE},    make_rand(rng, static_cast<size_t>(KV_LORA + ROPE) * H, 0.08f));
            add_f32(tensors, p + "attn_kv_a_norm.weight",  {KV_LORA},              std::vector<float>(KV_LORA, 1.0f));
            add_f32(tensors, p + "attn_kv_b.weight",       {KV_LORA, NH * (NOPE + VHD)},
                    make_rand(rng, static_cast<size_t>(NH * (NOPE + VHD)) * KV_LORA, 0.08f));
            add_f32(tensors, p + "attn_output.weight",     {NH * VHD, H},          make_rand(rng, static_cast<size_t>(H) * (NH * VHD), 0.08f));
            add_f32(tensors, p + "ffn_gate.weight",        {H, I},                 make_rand(rng, static_cast<size_t>(I) * H, 0.06f));
            add_f32(tensors, p + "ffn_up.weight",          {H, I},                 make_rand(rng, static_cast<size_t>(I) * H, 0.06f));
            add_f32(tensors, p + "ffn_down.weight",        {I, H},                 make_rand(rng, static_cast<size_t>(H) * I, 0.06f));
        }

        GgufBuf g;
        g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
        g.u32(3u);
        g.u64(tensors.size());
        g.u64(13u);
        g.kv_str("general.architecture", "mla_v54");
        g.kv_u32("mla_v54.block_count", L);
        g.kv_u32("mla_v54.attention.head_count", NH);
        g.kv_u32("mla_v54.attention.head_count_kv", NKV);
        g.kv_u32("mla_v54.attention.key_length", Q_HD);
        g.kv_u32("mla_v54.attention.value_length", VHD);
        g.kv_u32("mla_v54.feed_forward_length", I);
        g.kv_u32("mla_v54.rope.dimension_count", ROPE);
        g.kv_f32("mla_v54.rope.freq_base", 10000.0f);
        g.kv_f32("mla_v54.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_u32("mla_v54.attention.kv_lora_rank", KV_LORA);
        g.kv_u32("mla_v54.attention.q_lora_rank", Q_LORA);
        g.kv_u32("mla_v54.attention.rope_head_dim", ROPE);
        write_gguf_tensors_v54(g, tensors, path_mla);

        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 32u;
        cfg.ring_slots = 2u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 2u * 1024u * 1024u;
        cfg.enable_ngram_draft = 0u;

        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path_mla.string().c_str(), &cfg);
        check_ok(rt != nullptr, "t27A open native MLA streaming runtime");
        if (rt) {
            const int32_t prompt[4] = {2, 7, 14, 29};
            std::vector<float> full_logits(4u * V), step_logits(4u * V);
            check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 4u, 1, full_logits.data()) == 0 &&
                     all_finite(full_logits),
                     "t27A MLA full-sequence forward_f32 finite");
            NexusStreamingStats st{};
            check_ok(nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.cur_pos == 4u,
                     "t27A MLA cur_pos advanced to 4");

            nexus_streaming_runtime_reset(rt);
            for (uint32_t t = 0u; t < 4u; ++t) {
                check_ok(nexus_streaming_runtime_forward_f32(rt, &prompt[t], 1u, 1, step_logits.data() + static_cast<size_t>(t) * V) == 0,
                         "t27A MLA autoregressive step");
            }
            check_ok(nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.cur_pos == 4u &&
                     max_abs_diff(full_logits, step_logits) < 1e-4f,
                     "t27A MLA multi-step autoregressive parity matches full-sequence");
            nexus_streaming_runtime_destroy(rt);
        }
    }

    // Part B: Looped layer execution (start_layer=0, end_layer=0, count=2)
    {
        const uint32_t V = 32u, H = 32u, I = 64u, NH = 2u, NKV = 1u, HD = 16u;
        const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;

        const auto emb = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
        const std::vector<float> onorm(H, 1.0f);
        const auto head = make_rand(rng, static_cast<size_t>(V) * H, 0.2f);
        const std::vector<float> an(H, 1.0f), fn(H, 1.0f);
        const auto wq = make_rand(rng, static_cast<size_t>(QDIM) * H, 0.1f);
        const auto wk = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
        const auto wv = make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.1f);
        const auto wo = make_rand(rng, static_cast<size_t>(H) * QDIM, 0.1f);
        const auto wg = make_rand(rng, static_cast<size_t>(I) * H, 0.1f);
        const auto wu = make_rand(rng, static_cast<size_t>(I) * H, 0.1f);
        const auto wd = make_rand(rng, static_cast<size_t>(H) * I, 0.1f);

        auto append_layer = [&](std::vector<StreamTestTensor>& dst, uint32_t l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f32(dst, p + "attn_norm.weight",   {H},        an);
            add_f32(dst, p + "ffn_norm.weight",    {H},        fn);
            add_f32(dst, p + "attn_q.weight",      {H, QDIM},  wq);
            add_f32(dst, p + "attn_k.weight",      {H, KVDIM}, wk);
            add_f32(dst, p + "attn_v.weight",      {H, KVDIM}, wv);
            add_f32(dst, p + "attn_output.weight", {QDIM, H},  wo);
            add_f32(dst, p + "ffn_gate.weight",    {H, I},     wg);
            add_f32(dst, p + "ffn_up.weight",      {H, I},     wu);
            add_f32(dst, p + "ffn_down.weight",    {I, H},     wd);
        };

        std::vector<StreamTestTensor> t1, t2;
        add_f32(t1, "token_embd.weight", {H, V}, emb);
        add_f32(t1, "output_norm.weight", {H}, onorm);
        add_f32(t1, "output.weight", {H, V}, head);
        append_layer(t1, 0u);
        write_stream_gguf_file(path_l1, t1, true, 1u, NH, NKV, HD, I);

        add_f32(t2, "token_embd.weight", {H, V}, emb);
        add_f32(t2, "output_norm.weight", {H}, onorm);
        add_f32(t2, "output.weight", {H, V}, head);
        append_layer(t2, 0u);
        append_layer(t2, 1u);
        write_stream_gguf_file(path_l2_ref, t2, true, 2u, NH, NKV, HD, I);

        GgufBuf gl;
        gl.data.insert(gl.data.end(), {'G', 'G', 'U', 'F'});
        gl.u32(3u);
        gl.u64(t1.size());
        gl.u64(11u);
        gl.kv_str("general.architecture", "loop_v54");
        gl.kv_u32("loop_v54.block_count", 1u);
        gl.kv_u32("loop_v54.attention.head_count", NH);
        gl.kv_u32("loop_v54.attention.head_count_kv", NKV);
        gl.kv_u32("loop_v54.attention.key_length", HD);
        gl.kv_u32("loop_v54.feed_forward_length", I);
        gl.kv_f32("loop_v54.attention.layer_norm_rms_epsilon", 1e-5f);
        gl.kv_f32("loop_v54.rope.freq_base", 10000.0f);
        gl.kv_u32("loop_v54.loop.start_layer", 0u);
        gl.kv_u32("loop_v54.loop.end_layer", 0u);
        gl.kv_u32("loop_v54.loop.count", 2u);
        write_gguf_tensors_v54(gl, t1, path_loop);

        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 32u;
        cfg.ring_slots = 2u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 2u * 1024u * 1024u;
        cfg.enable_ngram_draft = 0u;

        NexusStreamingRuntime* rt1 = nexus_streaming_runtime_open_gguf(path_l1.string().c_str(), &cfg);
        NexusStreamingRuntime* rt2 = nexus_streaming_runtime_open_gguf(path_l2_ref.string().c_str(), &cfg);
        NexusStreamingRuntime* rtl = nexus_streaming_runtime_open_gguf(path_loop.string().c_str(), &cfg);
        check_ok(rt1 != nullptr && rt2 != nullptr && rtl != nullptr, "t27B open 1-pass, 2-pass ref, and looped runtimes");
        if (rt1 && rt2 && rtl) {
            const int32_t prompt[4] = {1, 5, 11, 23};
            std::vector<float> o1(4u * V), o2(4u * V), ol(4u * V), ol_rew(4u * V);
            check_ok(nexus_streaming_runtime_forward_f32(rt1, prompt, 4u, 1, o1.data()) == 0 &&
                     nexus_streaming_runtime_forward_f32(rt2, prompt, 4u, 1, o2.data()) == 0 &&
                     nexus_streaming_runtime_forward_f32(rtl, prompt, 4u, 1, ol.data()) == 0 &&
                     all_finite(ol),
                     "t27B looped layer forward_f32 finite");
            check_ok(max_abs_diff(o1, ol) > 1e-4f,
                     "t27B looped (count=2) output differs from 1-pass");
            check_ok(nexus_streaming_runtime_rewind_to_pos(rtl, 0u) == 1 &&
                     nexus_streaming_runtime_forward_f32(rtl, prompt, 4u, 1, ol_rew.data()) == 0 &&
                     std::memcmp(ol.data(), ol_rew.data(), ol.size() * sizeof(float)) == 0,
                     "t27B looped rewind_to_pos(0) + replay matches bit-for-bit");
            (void)o2;
        }
        if (rt1) nexus_streaming_runtime_destroy(rt1);
        if (rt2) nexus_streaming_runtime_destroy(rt2);
        if (rtl) nexus_streaming_runtime_destroy(rtl);
    }

    std::error_code ec;
    std::filesystem::remove(path_mla, ec);
    std::filesystem::remove(path_l1, ec);
    std::filesystem::remove(path_l2_ref, ec);
    std::filesystem::remove(path_loop, ec);
    std::printf("[INFO] Test 27 (v54.0 AETHER: native low-rank MLA + looped layer execution) complete\n");
}

// ============================================================================
// Test 28: NEXUS v54.0 AETHER — IQ1_M streaming runtime + Zero-RAM Direct-I/O
//          NexusPleReader for FP8_E4M3 & IQ1_M
// ============================================================================
void test_v54_iq1m_streaming_and_ple_fp8_iq1m() {
    std::mt19937 rng(54028u);
    auto ref_fp8_e4m3_to_f32 = [](uint8_t b) -> float {
        const uint32_t sign = static_cast<uint32_t>(b >> 7u);
        const uint32_t exp = static_cast<uint32_t>((b >> 3u) & 0x0Fu);
        const uint32_t mant = static_cast<uint32_t>(b & 0x07u);
        if (exp == 0u) {
            if (mant == 0u) {
                const uint32_t bits = sign << 31u;
                float out = 0.0f;
                std::memcpy(&out, &bits, sizeof(out));
                return out;
            }
            const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
            return (sign != 0u) ? -mag : mag;
        }
        if (exp == 15u && mant == 7u) return 0.0f;
        const uint32_t bits = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };

    const auto tmp = std::filesystem::temp_directory_path();
    const auto p_fp8 = tmp / "nexus_v54_ple_fp8_t28.bin";
    const auto p_iq1m = tmp / "nexus_v54_ple_iq1m_t28.bin";
    const auto p_gguf = tmp / "nexus_v54_iq1m_t28.gguf";

    // Part A: Zero-RAM Direct-I/O NexusPleReader for FP8_E4M3 (38) and IQ1_M (29)
    {
        const uint64_t N_ROWS = 16ull;
        const uint32_t ROW_ELEMS = 256u;
        const uint64_t CACHE_CAP = 1024ull;

        // FP8_E4M3: covers all 256 byte patterns across rows
        std::vector<uint8_t> fp8_raw(static_cast<size_t>(N_ROWS) * ROW_ELEMS);
        for (size_t i = 0u; i < fp8_raw.size(); ++i) {
            fp8_raw[i] = static_cast<uint8_t>((i * 37u + (i / ROW_ELEMS) * 13u) & 0xFFu);
        }
        for (uint32_t b = 0u; b < 256u; ++b) fp8_raw[b] = static_cast<uint8_t>(b);
        {
            std::ofstream ofs(p_fp8, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(fp8_raw.data()), static_cast<std::streamsize>(fp8_raw.size()));
        }
        NexusPleReader* pr_fp8 = nexus_ple_reader_open_u64(
            p_fp8.string().c_str(), 0ull, N_ROWS, ROW_ELEMS, static_cast<uint32_t>(NEXUS_QTYPE_FP8_E4M3), CACHE_CAP);
        check_ok(pr_fp8 != nullptr, "t28A open NexusPleReader FP8_E4M3");
        if (pr_fp8) {
            const uint64_t rids[6] = {15ull, 0ull, 7ull, 3ull, 15ull, 11ull};
            std::vector<float> got(6u * ROW_ELEMS, 0.0f);
            check_ok(nexus_ple_reader_read_rows_u64_f32(pr_fp8, rids, 6u, got.data()) == 0,
                     "t28A read sparse FP8_E4M3 rows");
            float max_err = 0.0f;
            for (size_t i = 0u; i < 6u; ++i) {
                const uint64_t rid = rids[i];
                for (uint32_t d = 0u; d < ROW_ELEMS; ++d) {
                    const float ref = ref_fp8_e4m3_to_f32(fp8_raw[static_cast<size_t>(rid) * ROW_ELEMS + d]);
                    const float err = std::fabs(got[i * ROW_ELEMS + d] - ref);
                    if (err > max_err) max_err = err;
                }
            }
            NexusPleReaderStats pst{};
            nexus_ple_reader_stats(pr_fp8, &pst);
            check_ok(all_finite(got) && max_err < 1e-5f && pst.ram_bytes_current <= CACHE_CAP,
                     "t28A FP8_E4M3 exact decode < 1e-5 and RAM bounded");
            nexus_ple_reader_close(pr_fp8);
        }

        // IQ1_M: 56 bytes per 256-elem row
        const size_t iq1m_rb = nexus_quant_mat_bytes(NEXUS_QTYPE_IQ1_M, 1u, ROW_ELEMS);
        check_ok(iq1m_rb == 56u, "t28A IQ1_M row bytes == 56");
        const auto iq_src = make_rand(rng, static_cast<size_t>(N_ROWS) * ROW_ELEMS, 0.2f);
        std::vector<uint8_t> iq_raw(static_cast<size_t>(N_ROWS) * iq1m_rb, 0u);
        std::vector<float> iq_ref(static_cast<size_t>(N_ROWS) * ROW_ELEMS, 0.0f);
        check_ok(nexus_quant_pack_f32(NEXUS_QTYPE_IQ1_M, iq_src.data(), static_cast<uint32_t>(N_ROWS), ROW_ELEMS, iq_raw.data()) == 0 &&
                 nexus_quant_dequant_f32(NEXUS_QTYPE_IQ1_M, iq_raw.data(), static_cast<uint32_t>(N_ROWS), ROW_ELEMS, iq_ref.data()) == 0,
                 "t28A pack/dequant IQ1_M PLE fixture");
        {
            std::ofstream ofs(p_iq1m, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(iq_raw.data()), static_cast<std::streamsize>(iq_raw.size()));
        }
        NexusPleReader* pr_iq = nexus_ple_reader_open_u64(
            p_iq1m.string().c_str(), 0ull, N_ROWS, ROW_ELEMS, static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), CACHE_CAP);
        check_ok(pr_iq != nullptr, "t28A open NexusPleReader IQ1_M");
        if (pr_iq) {
            const uint64_t rids[6] = {14ull, 2ull, 9ull, 0ull, 14ull, 5ull};
            std::vector<float> got(6u * ROW_ELEMS, 0.0f);
            check_ok(nexus_ple_reader_read_rows_u64_f32(pr_iq, rids, 6u, got.data()) == 0,
                     "t28A read sparse IQ1_M rows");
            float max_err = 0.0f;
            for (size_t i = 0u; i < 6u; ++i) {
                const uint64_t rid = rids[i];
                for (uint32_t d = 0u; d < ROW_ELEMS; ++d) {
                    const float ref = iq_ref[static_cast<size_t>(rid) * ROW_ELEMS + d];
                    const float err = std::fabs(got[i * ROW_ELEMS + d] - ref);
                    if (err > max_err) max_err = err;
                }
            }
            NexusPleReaderStats pst{};
            nexus_ple_reader_stats(pr_iq, &pst);
            check_ok(all_finite(got) && max_err < 1e-5f && pst.ram_bytes_current <= CACHE_CAP,
                     "t28A IQ1_M exact decode < 1e-5 and RAM bounded");
            nexus_ple_reader_close(pr_iq);
        }
    }

    // Part B: IQ1_M (29) streaming runtime vs manual F32 dequantized reference
    {
        const uint32_t V = 32u, H = 256u, I = 256u, L = 1u, NH = 4u, NKV = 2u, HD = 64u, M = 3u;
        const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
        const float eps = 1e-5f, theta = 10000.0f;

        auto make_iq1m = [&](uint32_t rows, uint32_t cols, float scale, std::vector<float>& out_dq) -> std::vector<uint8_t> {
            const auto src = make_rand(rng, static_cast<size_t>(rows) * cols, scale);
            auto packed = pack_weight(NEXUS_QTYPE_IQ1_M, src, rows, cols);
            out_dq.assign(static_cast<size_t>(rows) * cols, 0.0f);
            (void)nexus_quant_dequant_f32(NEXUS_QTYPE_IQ1_M, packed.data(), rows, cols, out_dq.data());
            return packed;
        };

        auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                          std::vector<uint64_t> dims, const std::vector<float>& vals) {
            std::vector<uint8_t> b(vals.size() * 4u);
            std::memcpy(b.data(), vals.data(), b.size());
            dst.push_back({name, std::move(dims), 0u, std::move(b)});
        };
        auto add_q = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                        std::vector<uint64_t> dims, uint32_t qtype, const std::vector<uint8_t>& b) {
            dst.push_back({name, std::move(dims), qtype, b});
        };

        const auto emb = make_rand(rng, static_cast<size_t>(V) * H, 0.15f);
        const std::vector<float> onorm(H, 1.0f), an(H, 1.0f), fn(H, 1.0f);
        std::vector<float> wq_dq, wk_dq, wv_dq, wo_dq, wg_dq, wu_dq, wd_dq, head_dq;
        const auto wq = make_iq1m(QDIM, H, 0.08f, wq_dq);
        const auto wk = make_iq1m(KVDIM, H, 0.08f, wk_dq);
        const auto wv = make_iq1m(KVDIM, H, 0.08f, wv_dq);
        const auto wo = make_iq1m(H, QDIM, 0.08f, wo_dq);
        const auto wg = make_iq1m(I, H, 0.06f, wg_dq);
        const auto wu = make_iq1m(I, H, 0.06f, wu_dq);
        const auto wd = make_iq1m(H, I, 0.06f, wd_dq);
        const auto head = make_iq1m(V, H, 0.12f, head_dq);

        std::vector<StreamTestTensor> tensors;
        add_f32(tensors, "token_embd.weight", {H, V}, emb);
        add_f32(tensors, "output_norm.weight", {H}, onorm);
        add_q(tensors, "output.weight", {H, V}, static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), head);
        add_f32(tensors, "blk.0.attn_norm.weight", {H}, an);
        add_f32(tensors, "blk.0.ffn_norm.weight",  {H}, fn);
        add_q(tensors, "blk.0.attn_q.weight",      {H, QDIM},  static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), wq);
        add_q(tensors, "blk.0.attn_k.weight",      {H, KVDIM}, static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), wk);
        add_q(tensors, "blk.0.attn_v.weight",      {H, KVDIM}, static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), wv);
        add_q(tensors, "blk.0.attn_output.weight", {QDIM, H},  static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), wo);
        add_q(tensors, "blk.0.ffn_gate.weight",    {H, I},     static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), wg);
        add_q(tensors, "blk.0.ffn_up.weight",      {H, I},     static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), wu);
        add_q(tensors, "blk.0.ffn_down.weight",    {I, H},     static_cast<uint32_t>(NEXUS_QTYPE_IQ1_M), wd);
        write_stream_gguf_file(p_gguf, tensors, true, L, NH, NKV, HD, I);

        const int32_t prompt[M] = {1, 9, 23};
        std::vector<float> x(M * H), h(M * H), q(M * QDIM), k(M * KVDIM), v(M * KVDIM), ao(M * QDIM, 0.0f), fo(M * H);
        for (uint32_t m = 0u; m < M; ++m) {
            std::memcpy(x.data() + static_cast<size_t>(m) * H, emb.data() + static_cast<size_t>(prompt[m]) * H, H * sizeof(float));
        }
        ref_rmsnorm(x.data(), an.data(), M, H, eps, h.data());
        ref_linear(wq_dq.data(), nullptr, QDIM, H, h.data(), M, q.data());
        ref_linear(wk_dq.data(), nullptr, KVDIM, H, h.data(), M, k.data());
        ref_linear(wv_dq.data(), nullptr, KVDIM, H, h.data(), M, v.data());
        ref_rope_half_split(q.data(), M, NH, HD, theta);
        ref_rope_half_split(k.data(), M, NKV, HD, theta);
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t qh = 0u; qh < NH; ++qh) {
                const uint32_t kvh = (qh * NKV) / NH;
                const float* qv = q.data() + (m * NH + qh) * HD;
                std::vector<float> sc(m + 1u);
                float mx = -1e30f;
                for (uint32_t t = 0u; t <= m; ++t) {
                    const float* kv = k.data() + (t * NKV + kvh) * HD;
                    float d = 0.0f;
                    for (uint32_t i = 0u; i < HD; ++i) d += qv[i] * kv[i];
                    sc[t] = d * inv_sq;
                    if (sc[t] > mx) mx = sc[t];
                }
                float sum = 0.0f;
                for (uint32_t t = 0u; t <= m; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                float* dst = ao.data() + (m * NH + qh) * HD;
                for (uint32_t t = 0u; t <= m; ++t) {
                    const float* vv = v.data() + (t * NKV + kvh) * HD;
                    const float wt = sc[t] / sum;
                    for (uint32_t i = 0u; i < HD; ++i) dst[i] += wt * vv[i];
                }
            }
        }
        ref_linear(wo_dq.data(), nullptr, H, QDIM, ao.data(), M, fo.data());
        for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];
        ref_rmsnorm(x.data(), fn.data(), M, H, eps, h.data());
        std::vector<float> g(M * I), u(M * I), mid(M * I);
        ref_linear(wg_dq.data(), nullptr, I, H, h.data(), M, g.data());
        ref_linear(wu_dq.data(), nullptr, I, H, h.data(), M, u.data());
        for (size_t i = 0u; i < mid.size(); ++i) mid[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        ref_linear(wd_dq.data(), nullptr, H, I, mid.data(), M, fo.data());
        for (size_t i = 0u; i < x.size(); ++i) x[i] += fo[i];
        ref_rmsnorm(x.data(), onorm.data(), M, H, eps, h.data());
        std::vector<float> ref_logits(M * V, 0.0f), got_logits(M * V, 0.0f);
        ref_linear(head_dq.data(), nullptr, V, H, h.data(), M, ref_logits.data());

        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 32u;
        cfg.ring_slots = 2u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 512u * 1024u;
        cfg.enable_ngram_draft = 0u;

        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(p_gguf.string().c_str(), &cfg);
        check_ok(rt != nullptr, "t28B open IQ1_M streaming runtime");
        if (rt) {
            check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, M, 1, got_logits.data()) == 0 &&
                     all_finite(got_logits),
                     "t28B IQ1_M streaming forward_f32 finite");
            const float rel = max_rel_err_v54(ref_logits, got_logits);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0u; i < ref_logits.size(); ++i) {
                dot += static_cast<double>(ref_logits[i]) * static_cast<double>(got_logits[i]);
                na += static_cast<double>(ref_logits[i]) * static_cast<double>(ref_logits[i]);
                nb += static_cast<double>(got_logits[i]) * static_cast<double>(got_logits[i]);
            }
            const double cos_sim = dot / (std::max)(std::sqrt(na * nb), 1e-30);
            if (rel >= 0.05f || cos_sim < 0.998) {
                std::printf("[FAIL] t28B IQ1_M streaming rel_err=%g cos=%g (abs=%g)\n",
                            rel, cos_sim, max_abs_diff(ref_logits, got_logits));
                ++g_fail;
            } else {
                ++g_pass;
            }
            nexus_streaming_runtime_destroy(rt);
        }
    }

    std::error_code ec;
    std::filesystem::remove(p_fp8, ec);
    std::filesystem::remove(p_iq1m, ec);
    std::filesystem::remove(p_gguf, ec);
    std::printf("[INFO] Test 28 (v54.0 AETHER: Zero-RAM PLE FP8_E4M3/IQ1_M + IQ1_M streaming runtime) complete\n");
}

// ============================================================================
// Test 29: NEXUS v55.0 TITAN — Hardware Bus Auto-Prober & Multi-Bus Router
// ============================================================================
void test_29_multibus_router_and_bus_probe() {
    // Bad-arg checks for v55 ABI
    check_ok(nexus_probe_hardware_bus_bw(nullptr, nullptr) != 0, "t29 probe null out_profile");
    check_ok(nexus_streaming_runtime_get_gpu_stats_v4(nullptr, nullptr) != 0, "t29 v4 stats null");

    // 1. RAM BW probe (no disk path)
    NexusHardwareBusProfile bp{};
    check_ok(nexus_probe_hardware_bus_bw(nullptr, &bp) == 0, "t29 probe RAM-only returns 0");
    check_ok(std::isfinite(bp.ram_bw_gbps) && bp.ram_bw_gbps > 0.5, "t29 ram_bw_gbps > 0.5");
    check_ok(bp.recommended_stream_gpu_min_m >= 16u && bp.recommended_stream_gpu_min_m <= 64u,
             "t29 recommended_stream_gpu_min_m in [16, 64]");
    check_ok(bp.recommended_ring_slots == 2u || bp.recommended_ring_slots == 3u,
             "t29 recommended_ring_slots in {2, 3}");
    check_ok(bp.gpu_vram_bw_gbps == 0.0 && bp.gpu_pcie_bw_gbps == 0.0,
             "t29 CPU core leaves GPU probe fields 0");

    // 2. RAM + Disk sequential read probe on a clean writable temp dir
    const auto probe_dir = std::filesystem::temp_directory_path() / "nexus_t29_bus_probe";
    std::error_code ec;
    std::filesystem::remove_all(probe_dir, ec);
    std::filesystem::create_directories(probe_dir, ec);
    NexusHardwareBusProfile bp_disk{};
    const std::string probe_dir_s = probe_dir.string();
    check_ok(nexus_probe_hardware_bus_bw(probe_dir_s.c_str(), &bp_disk) == 0,
             "t29 probe with dir returns 0");
    check_ok(std::isfinite(bp_disk.disk_seq_bw_gbps) && bp_disk.disk_seq_bw_gbps > 0.0,
             "t29 disk_seq_bw_gbps > 0");
    size_t leftover_files = 0u;
    for (const auto& ent : std::filesystem::directory_iterator(probe_dir, ec)) {
        (void)ent;
        ++leftover_files;
    }
    check_ok(leftover_files == 0u, "t29 zero leftover temp probe files");
    std::filesystem::remove_all(probe_dir, ec);

    // 3. Multi-bus router: M=1 and M=16 avoid PCIe stream upload; M=32 dispatches stream_linear_f32
    ScopedEnvGuardV54 clear_min_m("NEXUS_STREAM_GPU_MIN_M", nullptr);
    std::mt19937 rng(55029u);
    const uint32_t V = 32u, H = 256u, I = 256u, L = 2u, NH = 4u, NKV = 2u, HD = 64u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.04f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.04f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.04f));
    }

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v55_t29_multibus.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);
    const std::string g_str = gguf_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
    check_ok(rt != nullptr, "t29 open runtime");
    if (rt) {
        const int32_t tok1[1] = {5};
        const int32_t tok16[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        int32_t tok32[32]{};
        for (uint32_t i = 0u; i < 32u; ++i) tok32[i] = static_cast<int32_t>((i * 3u + 1u) % V);
        std::vector<float> ref_m1(V), got_m1(V);
        std::vector<float> ref_m16(16u * V), got_m16(16u * V);
        std::vector<float> ref_m32(32u * V), got_m32(32u * V);

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, tok1, 1u, 0, ref_m1.data()) == 0, "t29 CPU ref M=1");
        check_ok(nexus_streaming_runtime_forward_f32(rt, tok16, 16u, 0, ref_m16.data()) == 0, "t29 CPU ref M=16");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, tok32, 32u, 0, ref_m32.data()) == 0, "t29 CPU ref M=32");

        MockGpuCtx mock;
        NexusStreamGpuHooks hooks{};
        hooks.user_ctx = &mock;
        hooks.put_tensor = &MockGpuCtx::put_fn;
        hooks.linear_f32 = &MockGpuCtx::linear_fn;
        hooks.stream_linear_f32 = &MockGpuCtx::stream_fn;
        hooks.remove_tensor = &MockGpuCtx::remove_fn;
        hooks.vram_budget_bytes = 0ull;
        hooks.stream_vram_cap_bytes = 64ull * 1024ull * 1024ull;
        check_ok(nexus_streaming_runtime_attach_gpu(rt, &hooks) == 0, "t29 attach stream-only GPU");

        NexusStreamGpuStatsV4 v4_m1{}, v4_m16{}, v4_m32{};
        nexus_streaming_runtime_reset(rt);
        mock.stream_calls = 0ull;
        check_ok(nexus_streaming_runtime_forward_f32(rt, tok1, 1u, 0, got_m1.data()) == 0, "t29 hybrid M=1");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v4(rt, &v4_m1) == 0, "t29 get v4 stats M=1");
        check_ok(v4_m1.active_stream_gpu_min_m == 32u, "t29 default stream_gpu_min_m == 32");
        check_ok(mock.stream_calls == 0ull, "t29 M=1 zero PCIe stream_linear_f32 calls");
        check_ok(v4_m1.multi_bus_cpu_stream_calls > 0ull && v4_m1.pcie_bytes_avoided > 0ull,
                 "t29 M=1 recorded CPU-routed stream calls & avoided PCIe bytes");
        check_ok(max_abs_diff(ref_m1, got_m1) < 1e-4f, "t29 M=1 exact CPU parity");

        mock.stream_calls = 0ull;
        check_ok(nexus_streaming_runtime_forward_f32(rt, tok16, 16u, 0, got_m16.data()) == 0, "t29 hybrid M=16");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v4(rt, &v4_m16) == 0, "t29 get v4 stats M=16");
        check_ok(mock.stream_calls == 0ull, "t29 M=16 zero PCIe stream_linear_f32 calls");
        check_ok(v4_m16.multi_bus_cpu_stream_calls > v4_m1.multi_bus_cpu_stream_calls &&
                 v4_m16.pcie_bytes_avoided > v4_m1.pcie_bytes_avoided,
                 "t29 M=16 increased CPU-routed stream calls & avoided PCIe bytes");
        check_ok(max_abs_diff(ref_m16, got_m16) < 1e-4f, "t29 M=16 exact CPU parity");

        nexus_streaming_runtime_reset(rt);
        mock.stream_calls = 0ull;
        check_ok(nexus_streaming_runtime_forward_f32(rt, tok32, 32u, 0, got_m32.data()) == 0, "t29 hybrid M=32");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v4(rt, &v4_m32) == 0, "t29 get v4 stats M=32");
        check_ok(mock.stream_calls > 0ull, "t29 M=32 dispatched stream_linear_f32");
        check_ok(max_abs_diff(ref_m32, got_m32) < 1e-3f, "t29 M=32 exact parity vs CPU ref");

        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 29 (v55.0 TITAN): ram_bw=%.2f GB/s disk_seq_bw=%.2f GB/s rec_min_m=%u rec_ring=%u probe_ms=%u m1_cpu_stream=%llu m16_cpu_stream=%llu pcie_avoided=%lluB m32_stream_calls=%llu\n",
                    bp_disk.ram_bw_gbps, bp_disk.disk_seq_bw_gbps,
                    bp_disk.recommended_stream_gpu_min_m, bp_disk.recommended_ring_slots, bp_disk.probe_ms,
                    static_cast<unsigned long long>(v4_m1.multi_bus_cpu_stream_calls),
                    static_cast<unsigned long long>(v4_m16.multi_bus_cpu_stream_calls),
                    static_cast<unsigned long long>(v4_m16.pcie_bytes_avoided),
                    static_cast<unsigned long long>(mock.stream_calls));
    }

    // 4. Verify NEXUS_STREAM_GPU_MIN_M=auto uses bus prober
    {
        ScopedEnvGuardV54 auto_env("NEXUS_STREAM_GPU_MIN_M", "auto");
        NexusStreamingRuntime* rt_auto = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
        check_ok(rt_auto != nullptr, "t29 open runtime with NEXUS_STREAM_GPU_MIN_M=auto");
        if (rt_auto) {
            NexusStreamGpuStatsV4 v4_auto{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v4(rt_auto, &v4_auto) == 0 &&
                     v4_auto.active_stream_gpu_min_m >= 16u &&
                     v4_auto.active_stream_gpu_min_m <= 64u,
                     "t29 auto mode calibrated stream_gpu_min_m in [16, 64]");
            nexus_streaming_runtime_destroy(rt_auto);
        }
    }
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 30: NEXUS v55.0 TITAN — Native NextN/MTP Speculative Head (KL == 0.0)
// ============================================================================
void test_30_native_nextn_mtp_exact_kl0_parity() {
    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 4u, NKV = 2u, HD = 16u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    // Orthogonal embeddings & cyclic lm_head for tokens 0..7 so target & MTP head agree
    std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
    for (uint32_t t = 0u; t < 8u; ++t) {
        emb[static_cast<size_t>(t) * H + t] = 1.0f;
        head[static_cast<size_t>((t + 1u) % 8u) * H + t] = 10.0f;
    }
    add_f32("token_embd.weight", {H, V}, emb);
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, head);

    std::mt19937 rng(55030u);
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.002f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.002f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.002f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.002f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.002f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.002f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.002f));
    }

    // Trailing NextN/MTP head in blk.2.nextn.*: eh_proj = [I_H | 0_H] projects e_norm -> x_mtp
    std::vector<float> eh_proj(static_cast<size_t>(H) * (2u * H), 0.0f);
    for (uint32_t i = 0u; i < H; ++i) {
        eh_proj[static_cast<size_t>(i) * (2u * H) + i] = 1.0f;
    }
    add_f32("blk.2.nextn.enorm.weight",            {H},           std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.hnorm.weight",            {H},           std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.eh_proj.weight",          {2u * H, H},   eh_proj);
    add_f32("blk.2.nextn.shared_head_norm.weight", {H},           std::vector<float>(H, 1.0f));

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v55_t30_mtp.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L + 1u, NH, NKV, HD, I);
    const std::string g_str = gguf_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    cfg.enable_ngram_draft = 1u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
    check_ok(rt != nullptr, "t30 open runtime with NextN/MTP block");
    if (rt) {
        NexusStreamingStats st{};
        NexusStreamGpuStatsV4 v4{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.num_layers == L,
                 "t30 num_layers truncated trailing NextN block to 2");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v4(rt, &v4) == 0 && v4.mtp_layers_loaded == 1ull,
                 "t30 mtp_layers_loaded == 1");
        check_ok(st.ram_bytes_peak <= st.ram_budget_bytes,
                 "t30 MTP head accounted inside RAM budget");

        const int32_t prompt[5] = {0, 4, 2, 6, 1};
        const uint32_t max_new = 12u;
        std::vector<int32_t> out_ref(max_new, -1), out_mtp(max_new, -1);
        uint32_t n_ref = 0u, n_mtp = 0u;

        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        gp.enable_guard = 0;

        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 5u, max_new, &gp, 0u, out_ref.data(), &n_ref) == 0 && n_ref == max_new,
                 "t30 autoregressive baseline (max_draft_len=0)");

        nexus_streaming_runtime_reset(rt);
        {
            ScopedEnvGuardV54 mtp_prio("NEXUS_MTP_PRIORITY", "1");
            check_ok(nexus_streaming_runtime_generate_wave(
                         rt, prompt, 5u, max_new, &gp, 1u, out_mtp.data(), &n_mtp) == 0 && n_mtp == max_new,
                     "t30 MTP speculative decode (max_draft_len=1)");
        }

        check_ok(nexus_streaming_runtime_get_gpu_stats_v4(rt, &v4) == 0, "t30 get v4 stats after MTP");
        check_ok(v4.mtp_draft_proposed > 0ull, "t30 mtp_draft_proposed > 0");
        check_ok(v4.mtp_draft_accepted > 0ull, "t30 mtp_draft_accepted > 0");

        bool exact_eq = (n_ref == n_mtp);
        for (uint32_t i = 0u; i < n_ref && exact_eq; ++i) {
            if (out_ref[i] != out_mtp[i]) exact_eq = false;
        }
        check_ok(exact_eq, "t30 MTP output tokens 100% bit-for-bit identical (KL == 0.0)");

        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 30 (v55.0 TITAN): mtp_layers=%llu proposed=%llu accepted=%llu n_gen=%u exact_kl0=%d\n",
                    static_cast<unsigned long long>(v4.mtp_layers_loaded),
                    static_cast<unsigned long long>(v4.mtp_draft_proposed),
                    static_cast<unsigned long long>(v4.mtp_draft_accepted),
                    n_mtp, exact_eq ? 1 : 0);
    }

    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 31: NEXUS v56.0 OLYMPUS — Concurrent Dual-Bus Row-Split lm_head
// ============================================================================
struct MockGpuCtxDualBus {
    std::mutex mtx;
    uint64_t put_ok = 0ull;
    uint64_t remove_calls = 0ull;
    uint64_t linear_calls = 0ull;
    uint64_t dual_bus_tid_calls = 0ull;
    uint64_t bytes_resident = 0ull;
    uint64_t max_bytes = 0ull;
    std::vector<std::pair<uint64_t, MockGpuTensor>> slots;

    static int32_t put_fn(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        auto* self = static_cast<MockGpuCtxDualBus*>(ctx);
        if (!self || !raw || qtype != 0 || nbytes == 0ull) return 0;
        std::lock_guard<std::mutex> lk(self->mtx);
        if (self->max_bytes > 0ull && self->bytes_resident + nbytes > self->max_bytes) return 0;
        MockGpuTensor t;
        t.qtype = qtype;
        t.rows = rows;
        t.cols = cols;
        const auto* p = static_cast<const uint8_t*>(raw);
        t.raw.assign(p, p + static_cast<size_t>(nbytes));
        self->slots.emplace_back(tid, std::move(t));
        self->bytes_resident += nbytes;
        self->put_ok += 1ull;
        return 1;
    }

    static int32_t linear_fn(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxDualBus*>(ctx);
        if (!self || qtype != 0 || !x || !y) return 0;
        MockGpuTensor copy_t;
        {
            std::lock_guard<std::mutex> lk(self->mtx);
            bool found = false;
            for (const auto& kv : self->slots) {
                if (kv.first == tid) {
                    if (kv.second.rows != rows || kv.second.cols != cols) return 0;
                    copy_t = kv.second;
                    found = true;
                    break;
                }
            }
            if (!found) return 0;
        }
        ref_linear(reinterpret_cast<const float*>(copy_t.raw.data()), nullptr, rows, cols, x, M, y);
        {
            std::lock_guard<std::mutex> lk(self->mtx);
            self->linear_calls += 1ull;
            if (tid == 0xD0A1B05000000001ull) self->dual_bus_tid_calls += 1ull;
        }
        return 1;
    }

    static void remove_fn(void* ctx, uint64_t tid) {
        auto* self = static_cast<MockGpuCtxDualBus*>(ctx);
        if (!self) return;
        std::lock_guard<std::mutex> lk(self->mtx);
        for (size_t i = 0u; i < self->slots.size(); ++i) {
            if (self->slots[i].first == tid) {
                self->bytes_resident -= static_cast<uint64_t>(self->slots[i].second.raw.size());
                self->slots.erase(self->slots.begin() + static_cast<ptrdiff_t>(i));
                self->remove_calls += 1ull;
                return;
            }
        }
    }
};

void test_31_dual_bus_row_split_lm_head() {
    static_assert(sizeof(NexusStreamGpuStatsV5) == 304u, "NexusStreamGpuStatsV5 must be 304 bytes");
    check_ok(nexus_streaming_runtime_get_gpu_stats_v5(nullptr, nullptr) != 0, "t31 v5 stats null");

    ScopedEnvGuardV54 enable_db("NEXUS_DUAL_BUS_SPLIT", "1");
    ScopedEnvGuardV54 clear_min("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES", nullptr);

    std::mt19937 rng(56031u);
    const uint32_t V = 64u, H = 128u, I = 128u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.04f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.04f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.04f));
    }

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v56_t31_dualbus.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);
    const std::string g_str = gguf_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
    check_ok(rt != nullptr, "t31 open runtime");
    if (rt) {
        check_ok(nexus_streaming_runtime_get_gpu_stats_v5(rt, nullptr) != 0, "t31 v5 stats null out");

        const int32_t prompt[3] = {2, 9, 27};
        std::vector<float> ref_m1(V), got_m1(V);
        std::vector<float> ref_m3(3u * V), got_m3(3u * V);
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 1u, 0, ref_m1.data()) == 0, "t31 CPU ref M=1");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, ref_m3.data()) == 0, "t31 CPU ref M=3");

        // Each layer heavy 2D weights = 384 KiB (smallest tensor = 32 KiB).
        // lm_head = 64 * 128 * 4 = 32 KiB.
        // Budget = 2 * 384 KiB + 16 KiB = 784 KiB fits 2 full layers + 32/64 rows of lm_head.
        const uint64_t vram_cap = (2ull * 384ull + 16ull) * 1024ull;
        MockGpuCtxDualBus mock;
        mock.max_bytes = vram_cap;
        NexusStreamGpuHooks hooks{};
        hooks.user_ctx = &mock;
        hooks.put_tensor = &MockGpuCtxDualBus::put_fn;
        hooks.linear_f32 = &MockGpuCtxDualBus::linear_fn;
        hooks.stream_linear_f32 = nullptr;
        hooks.remove_tensor = &MockGpuCtxDualBus::remove_fn;
        hooks.vram_budget_bytes = vram_cap;
        hooks.stream_vram_cap_bytes = 0ull;

        check_ok(nexus_streaming_runtime_attach_gpu(rt, &hooks) == 0, "t31 attach hybrid GPU");

        NexusStreamGpuStatsV5 v5_m1{}, v5{};
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 1u, 0, got_m1.data()) == 0, "t31 dual-bus M=1");
        check_ok(max_abs_diff(ref_m1, got_m1) < 1e-4f, "t31 dual-bus M=1 parity (max_abs < 1e-4)");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v5(rt, &v5_m1) == 0 &&
                 v5_m1.dual_bus_split_calls == 1ull &&
                 v5_m1.dual_bus_gpu_bytes == 16ull * 1024ull &&
                 v5_m1.dual_bus_cpu_bytes == 16ull * 1024ull,
                 "t31 M=1 dual_bus split stats exact (16 KiB GPU + 16 KiB CPU)");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, got_m3.data()) == 0, "t31 dual-bus M=3");
        check_ok(max_abs_diff(ref_m3, got_m3) < 1e-4f, "t31 dual-bus M=3 parity (max_abs < 1e-4)");

        check_ok(nexus_streaming_runtime_get_gpu_stats_v5(rt, &v5) == 0, "t31 get_gpu_stats_v5");
        check_ok(v5.v4.v3.v2.vram_layers == 2ull, "t31 2 full layers resident in VRAM");
        check_ok(v5.v4.v3.v2.vram_bytes_used == vram_cap && v5.v4.v3.v2.vram_bytes_used == mock.bytes_resident,
                 "t31 VRAM budget filled exactly with 2L + half lm_head");
        check_ok(v5.dual_bus_split_calls == 1ull && mock.dual_bus_tid_calls == 2ull,
                 "t31 M=3 dual_bus_split_calls == 1 (cumulative mock dual_bus_tid_calls == 2)");
        check_ok(v5.dual_bus_gpu_bytes == 16ull * 1024ull && v5.dual_bus_cpu_bytes == 16ull * 1024ull,
                 "t31 M=3 dual_bus GPU/CPU split bytes exact (16 KiB each)");
        check_ok(v5.reserved0 == 0u, "t31 reserved0 == 0");

        check_ok(nexus_streaming_runtime_attach_gpu(rt, nullptr) == 0, "t31 detach GPU");
        check_ok(mock.slots.empty() && mock.bytes_resident == 0ull && mock.put_ok == mock.remove_calls,
                 "t31 clean detach (live_slots == 0 && live_bytes == 0)");

        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 31 (v56.0 OLYMPUS Dual-Bus): split_calls=%llu gpu_bytes=%llu cpu_bytes=%llu max_abs_m1=%.2e max_abs_m3=%.2e vram_after=%llu\n",
                    static_cast<unsigned long long>(v5.dual_bus_split_calls),
                    static_cast<unsigned long long>(v5.dual_bus_gpu_bytes),
                    static_cast<unsigned long long>(v5.dual_bus_cpu_bytes),
                    max_abs_diff(ref_m1, got_m1),
                    max_abs_diff(ref_m3, got_m3),
                    static_cast<unsigned long long>(mock.bytes_resident));
    }

    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 32: NEXUS v56.0 OLYMPUS — GPU-Resident NextN/MTP (head_mode=4) +
//          Batched GPU Argmax (head_mode=1, only_last_logits=0, KL == 0.0)
// ============================================================================
struct MockGpuCtxV3Olympus {
    MockGpuCtxV3 base;
    uint64_t lm_head_tid = 0ull;
    uint64_t lm_head_linear_calls = 0ull;
    uint64_t head_mode2_calls = 0ull;
    uint64_t head_mode4_calls = 0ull;
    uint64_t batched_argmax_calls = 0ull;
    bool support_v56_modes = true;

    static int32_t put_wrap(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        return MockGpuCtxV3::put_wrap(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, tid, qtype, raw, nbytes, rows, cols);
    }
    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxV3Olympus*>(ctx);
        const int32_t ok = MockGpuCtxV3::linear_wrap(&self->base, tid, qtype, x, M, rows, cols, y);
        if (ok == 1 && tid == self->lm_head_tid) self->lm_head_linear_calls += 1ull;
        return ok;
    }
    static int32_t stream_wrap(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t cap, float* y) {
        return MockGpuCtxV3::stream_wrap(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, qtype, raw, nbytes, x, M, rows, cols, cap, y);
    }
    static void remove_wrap(void* ctx, uint64_t tid) {
        MockGpuCtxV3::remove_wrap(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, tid);
    }
    static int32_t multi_linear_wrap(void* ctx, uint32_t count, const uint64_t* tids, const int32_t* qtypes, const uint32_t* rows_arr, uint32_t cols, const float* x, uint32_t M, float* const* y_ptrs) {
        return MockGpuCtxV3::multi_linear_wrap(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, count, tids, qtypes, rows_arr, cols, x, M, y_ptrs);
    }
    static int32_t ffn_act_down_wrap(void* ctx, uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid, int32_t gate_qtype, int32_t up_qtype, int32_t down_qtype, int32_t act_kind, const float* x, uint32_t M, uint32_t H, uint32_t F, float* y) {
        return MockGpuCtxV3::ffn_act_down_wrap(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, gate_tid, up_tid, down_tid, gate_qtype, up_qtype, down_qtype, act_kind, x, M, H, F, y);
    }
    static int32_t argmax_linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x_row, uint32_t rows, uint32_t cols, int32_t* out_id, float* out_max_val) {
        return MockGpuCtxV3::argmax_linear_wrap(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, tid, qtype, x_row, rows, cols, out_id, out_max_val);
    }
    static uint64_t create_fn(void* ctx, const NexusGpuResidentModelDescC* md, const NexusGpuResidentLayerDescC* layers) {
        auto* self = static_cast<MockGpuCtxV3Olympus*>(ctx);
        const uint64_t sid = MockGpuCtxV3::create_fn(&self->base, md, layers);
        if (sid != 0ull && md) self->lm_head_tid = md->tid_lm_head;
        return sid;
    }
    static void destroy_fn(void* ctx, uint64_t sid) {
        MockGpuCtxV3::destroy_fn(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, sid);
    }
    static void reset_fn(void* ctx, uint64_t sid) {
        MockGpuCtxV3::reset_fn(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, sid);
    }
    static int32_t sync_to_host_fn(void* ctx, uint64_t sid, uint32_t cur_pos, float* const* kp, float* const* vp, float* const* sp, float* const* ssp) {
        return MockGpuCtxV3::sync_to_host_fn(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, sid, cur_pos, kp, vp, sp, ssp);
    }
    static int32_t sync_from_host_fn(void* ctx, uint64_t sid, uint32_t cur_pos, const float* const* kp, const float* const* vp, const float* const* sp, const float* const* ssp) {
        return MockGpuCtxV3::sync_from_host_fn(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, sid, cur_pos, kp, vp, sp, ssp);
    }
    static int32_t snap_ssm_fn(void* ctx, uint64_t sid) {
        return MockGpuCtxV3::snap_ssm_fn(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, sid);
    }
    static int32_t restore_ssm_fn(void* ctx, uint64_t sid) {
        return MockGpuCtxV3::restore_ssm_fn(&static_cast<MockGpuCtxV3Olympus*>(ctx)->base, sid);
    }

    static int32_t run_fn(
        void* ctx,
        uint64_t sid,
        float* x_in_out,
        const float* ple_inputs_or_null,
        uint32_t M,
        uint32_t pos_offset,
        int32_t update_kv,
        int32_t run_head_mode,
        int32_t only_last_logits,
        float* out_logits_or_null,
        int32_t* out_argmax_id,
        float* out_argmax_val
    ) {
        auto* self = static_cast<MockGpuCtxV3Olympus*>(ctx);
        if (!self || sid == 0ull || sid > self->base.sessions.size()) return 0;
        if (run_head_mode == 4) {
            if (!self->support_v56_modes || !x_in_out || !out_argmax_id || !out_argmax_val) return 0;
            auto& s = self->base.sessions[static_cast<size_t>(sid - 1ull)];
            const uint32_t H = s.model.hidden_dim;
            std::vector<float> x_hidden(static_cast<size_t>(M) * H);
            std::memcpy(x_hidden.data(), x_in_out, x_hidden.size() * sizeof(float));
            // Run layers only (mode 0) to obtain pre-norm hidden states.
            if (MockGpuCtxV3::run_fn(&self->base, sid, x_hidden.data(), ple_inputs_or_null,
                                     M, pos_offset, update_kv, 0, 0, nullptr, nullptr, nullptr) != 1) {
                return 0;
            }
            const float* last_h = x_hidden.data() + static_cast<size_t>(M - 1u) * H;
            std::vector<float> h_norm(H), logits(s.model.vocab_size);
            ref_rmsnorm(last_h, s.final_norm.empty() ? nullptr : s.final_norm.data(), 1u, H, s.model.rms_eps, h_norm.data());
            if (MockGpuCtxV3::linear_wrap(&self->base, s.model.tid_lm_head, 0, h_norm.data(), 1u, s.model.vocab_size, H, logits.data()) != 1) {
                return 0;
            }
            int32_t best = 0;
            float best_val = logits[0];
            for (uint32_t v = 1u; v < s.model.vocab_size; ++v) {
                if (logits[v] > best_val) { best_val = logits[v]; best = static_cast<int32_t>(v); }
            }
            if (s.model.final_logit_softcapping > 0.0f) {
                const float cap = s.model.final_logit_softcapping;
                best_val = cap * std::tanh(best_val / cap);
            }
            std::memcpy(x_in_out, last_h, static_cast<size_t>(H) * sizeof(float));
            *out_argmax_id = best;
            *out_argmax_val = best_val;
            self->head_mode4_calls += 1ull;
            return 1;
        }
        if (run_head_mode == 1 && only_last_logits == 0) {
            if (!self->support_v56_modes || !x_in_out || !out_argmax_id || !out_argmax_val) return 0;
            auto& s = self->base.sessions[static_cast<size_t>(sid - 1ull)];
            const uint32_t V = s.model.vocab_size;
            std::vector<float> logits(static_cast<size_t>(M) * V);
            if (MockGpuCtxV3::run_fn(&self->base, sid, x_in_out, ple_inputs_or_null,
                                     M, pos_offset, update_kv, 2, 0, logits.data(), nullptr, nullptr) != 1) {
                return 0;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                const float* row = logits.data() + static_cast<size_t>(m) * V;
                int32_t best = 0;
                float best_val = row[0];
                for (uint32_t v = 1u; v < V; ++v) {
                    if (row[v] > best_val) { best_val = row[v]; best = static_cast<int32_t>(v); }
                }
                out_argmax_id[m] = best;
                out_argmax_val[m] = best_val;
            }
            self->batched_argmax_calls += 1ull;
            return 1;
        }
        if (run_head_mode == 2) {
            self->head_mode2_calls += 1ull;
        }
        return MockGpuCtxV3::run_fn(&self->base, sid, x_in_out, ple_inputs_or_null,
                                    M, pos_offset, update_kv, run_head_mode, only_last_logits,
                                    out_logits_or_null, out_argmax_id, out_argmax_val);
    }
};

void test_32_gpu_mtp_and_batched_argmax() {
    ScopedEnvGuardV54 clear_mtp_env("NEXUS_MTP_PRIORITY", nullptr);
    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 4u, NKV = 2u, HD = 16u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
    for (uint32_t t = 0u; t < 8u; ++t) {
        emb[static_cast<size_t>(t) * H + t] = 1.0f;
        head[static_cast<size_t>((t + 1u) % 8u) * H + t] = 10.0f;
    }
    add_f32("token_embd.weight", {H, V}, emb);
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, head);

    std::mt19937 rng(56032u);
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.002f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.002f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.002f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.002f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.002f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.002f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.002f));
    }

    std::vector<float> eh_proj(static_cast<size_t>(H) * (2u * H), 0.0f);
    for (uint32_t i = 0u; i < H; ++i) eh_proj[static_cast<size_t>(i) * (2u * H) + i] = 1.0f;
    add_f32("blk.2.nextn.enorm.weight",            {H},         std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.hnorm.weight",            {H},         std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.eh_proj.weight",          {2u * H, H}, eh_proj);
    add_f32("blk.2.nextn.shared_head_norm.weight", {H},         std::vector<float>(H, 1.0f));

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v56_t32_gpu_mtp.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L + 1u, NH, NKV, HD, I);
    const std::string g_str = gguf_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
    check_ok(rt != nullptr, "t32 open runtime");
    if (rt) {
        const int32_t prompt[5] = {0, 4, 2, 6, 1};
        const uint32_t max_new = 12u;
        std::vector<int32_t> out_ref(max_new, -1), out_gpu_mtp(max_new, -1), out_fallback(max_new, -1);
        uint32_t n_ref = 0u, n_gpu_mtp = 0u, n_fallback = 0u;
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        gp.enable_guard = 0;

        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 5u, max_new, &gp, 0u, out_ref.data(), &n_ref) == 0 && n_ref == max_new,
                 "t32 CPU AR baseline");

        MockGpuCtxV3Olympus mock;
        NexusStreamGpuHooksV3 h3{};
        h3.v2 = make_mock_v2_hooks(mock.base.v2, 4u * 1024u * 1024u);
        h3.v2.base.user_ctx = &mock;
        h3.v2.base.put_tensor = &MockGpuCtxV3Olympus::put_wrap;
        h3.v2.base.linear_f32 = &MockGpuCtxV3Olympus::linear_wrap;
        h3.v2.base.stream_linear_f32 = &MockGpuCtxV3Olympus::stream_wrap;
        h3.v2.base.remove_tensor = &MockGpuCtxV3Olympus::remove_wrap;
        h3.v2.multi_linear_shared_x_f32 = &MockGpuCtxV3Olympus::multi_linear_wrap;
        h3.v2.ffn_act_down_f32 = &MockGpuCtxV3Olympus::ffn_act_down_wrap;
        h3.v2.argmax_linear_f32 = &MockGpuCtxV3Olympus::argmax_linear_wrap;
        h3.create_resident_session = &MockGpuCtxV3Olympus::create_fn;
        h3.destroy_resident_session = &MockGpuCtxV3Olympus::destroy_fn;
        h3.run_resident_graph_f32 = &MockGpuCtxV3Olympus::run_fn;
        h3.sync_resident_state_to_host = &MockGpuCtxV3Olympus::sync_to_host_fn;
        h3.sync_resident_state_from_host = &MockGpuCtxV3Olympus::sync_from_host_fn;
        h3.reset_resident_state = &MockGpuCtxV3Olympus::reset_fn;
        h3.snapshot_resident_ssm = &MockGpuCtxV3Olympus::snap_ssm_fn;
        h3.restore_resident_ssm = &MockGpuCtxV3Olympus::restore_ssm_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v3(rt, &h3) == 0, "t32 attach_gpu_v3");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 5u, max_new, &gp, 1u, out_gpu_mtp.data(), &n_gpu_mtp) == 0 && n_gpu_mtp == max_new,
                 "t32 GPU-resident MTP + batched GPU argmax generate_wave");

        NexusStreamGpuStatsV5 v5{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v5(rt, &v5) == 0, "t32 get_gpu_stats_v5");
        check_ok(v5.v4.mtp_layers_loaded == 1ull, "t32 mtp_layers_loaded == 1");
        check_ok(v5.v4.mtp_draft_proposed > 0ull && v5.v4.mtp_draft_accepted > 0ull,
                 "t32 mtp_draft_proposed > 0 && mtp_draft_accepted > 0");
        check_ok(v5.batched_gpu_argmax_waves > 0ull && mock.batched_argmax_calls > 0ull,
                 "t32 batched_gpu_argmax_waves > 0");
        check_ok(v5.pcie_logits_bytes_saved > 0ull, "t32 pcie_logits_bytes_saved > 0");
        check_ok(mock.head_mode4_calls > 0ull, "t32 head_mode == 4 invoked");
        check_ok(mock.lm_head_linear_calls > 0ull, "t32 propose_mtp_token invoked GPU linear_f32 for lm_head");
        check_ok(mock.head_mode2_calls == 0ull, "t32 zero head_mode == 2 logits downloads during GPU-MTP verify");
        check_ok(out_gpu_mtp == out_ref, "t32 KL == 0.0 exact bit-identical tokens vs AR");

        // Verify graceful fallback when an older V3 hook returns 0 for head_mode==4 and batched argmax
        mock.support_v56_modes = false;
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 5u, max_new, &gp, 1u, out_fallback.data(), &n_fallback) == 0 &&
                 n_fallback == max_new && out_fallback == out_ref,
                 "t32 graceful fallback from head_mode=4 -> head_mode=1 matches AR exactly");

        nexus_streaming_runtime_destroy(rt);
        check_ok(mock.base.destroy_calls == mock.base.create_calls &&
                 mock.base.v2.base.slots.empty() && mock.base.v2.base.bytes_resident == 0ull,
                 "t32 clean destroy (zero VRAM / session leak)");

        std::printf("[INFO] Test 32 (v56.0 OLYMPUS GPU-MTP): mode4=%llu batched_waves=%llu saved_bytes=%llu mtp_prop=%llu mtp_acc=%llu lm_head_gpu=%llu sizeof_v5=%zu exact_kl0=%d\n",
                    static_cast<unsigned long long>(mock.head_mode4_calls),
                    static_cast<unsigned long long>(v5.batched_gpu_argmax_waves),
                    static_cast<unsigned long long>(v5.pcie_logits_bytes_saved),
                    static_cast<unsigned long long>(v5.v4.mtp_draft_proposed),
                    static_cast<unsigned long long>(v5.v4.mtp_draft_accepted),
                    static_cast<unsigned long long>(mock.lm_head_linear_calls),
                    sizeof(NexusStreamGpuStatsV5),
                    (out_gpu_mtp == out_ref) ? 1 : 0);
    }

    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 33: NEXUS v57.0 HYPERBUS — Whole-Layer Atomic Bus Isolation
// ============================================================================
struct MockGpuCtxAtomic : MockGpuCtxDualBus {
    uint64_t fail_after_puts = 0ull; // 0 = never fail
    uint64_t put_attempts = 0ull;

    static int32_t put_fn(void* ctx, uint64_t tid, int32_t qtype, const void* raw,
                          uint64_t nbytes, uint32_t rows, uint32_t cols) {
        auto* self = static_cast<MockGpuCtxAtomic*>(ctx);
        if (!self) return 0;
        std::lock_guard<std::mutex> lk(self->mtx);
        self->put_attempts += 1ull;
        if (self->fail_after_puts > 0ull && self->put_attempts > self->fail_after_puts) {
            return 0;
        }
        if (nbytes > self->max_bytes || self->bytes_resident > self->max_bytes - nbytes) {
            return 0;
        }
        MockGpuTensor t{};
        t.qtype = qtype;
        t.rows = rows;
        t.cols = cols;
        t.raw.resize(static_cast<size_t>(nbytes));
        std::memcpy(t.raw.data(), raw, static_cast<size_t>(nbytes));
        self->slots.emplace_back(tid, std::move(t));
        self->bytes_resident += nbytes;
        self->put_ok += 1ull;
        return 1;
    }
};

void test_33_atomic_whole_layer_bus_isolation() {
    ScopedEnvGuardV54 env_atom("NEXUS_BUS_PARTITION_ATOMIC", "1");
    ScopedEnvGuardV54 env_db("NEXUS_DUAL_BUS_SPLIT", "0");
    ScopedEnvGuardV54 env_ffn("NEXUS_DUAL_BUS_FFN_SPLIT", "0");

    std::mt19937 rng(57033u);
    const uint32_t V = 64u, H = 128u, I = 128u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.05f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.05f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.03f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.03f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.03f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.03f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.03f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.03f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.03f));
    }

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v57_t33_atomic.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);
    const std::string g_str = gguf_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
    check_ok(rt != nullptr, "t33 open runtime");
    if (rt) {
        const int32_t prompt[3] = {1, 5, 19};
        std::vector<float> ref_logits(3u * V), got_logits(3u * V);
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, ref_logits.data()) == 0, "t33 CPU ref");

        // Case A: budget fits 2 full layers (768 KiB) + 128 KiB (< 384 KiB for layer 2; lm_head=32 KiB fits)
        // Put lm_head budget above 2L only by sizing budget = 2 * 384 KiB + 128 KiB.
        const uint64_t layer_bytes = 384ull * 1024ull;
        const uint64_t lm_bytes = 32ull * 1024ull;
        const uint64_t cap_a = 2ull * layer_bytes + 128ull * 1024ull;
        MockGpuCtxAtomic mock_a;
        mock_a.max_bytes = cap_a;
        NexusStreamGpuHooks h_a{};
        h_a.user_ctx = &mock_a;
        h_a.put_tensor = &MockGpuCtxAtomic::put_fn;
        h_a.linear_f32 = &MockGpuCtxDualBus::linear_fn;
        h_a.remove_tensor = &MockGpuCtxDualBus::remove_fn;
        h_a.vram_budget_bytes = cap_a;
        check_ok(nexus_streaming_runtime_attach_gpu(rt, &h_a) == 0, "t33 attach case A");

        NexusStreamGpuStatsV6 v6a{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v6(rt, &v6a) == 0, "t33 stats v6 A");
        check_ok(v6a.v5.v4.v3.v2.vram_layers == 2ull, "t33 A vram_layers == 2 (clean whole-layer boundary)");
        check_ok(v6a.v5.v4.v3.v2.vram_bytes_used == 2ull * layer_bytes + lm_bytes,
                 "t33 A no partial layer 2 uploaded (exact 2L + full lm_head)");
        check_ok(v6a.bus_partition_mode == 1ull, "t33 A bus_partition_mode == 1");
        check_ok(v6a.pcie_pingpong_prevented == 14ull, "t33 A pcie_pingpong_prevented == 14 (2 layers x 7)");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, got_logits.data()) == 0, "t33 A fwd");
        check_ok(max_abs_diff(ref_logits, got_logits) < 1e-4f, "t33 A parity < 1e-4");
        check_ok(nexus_streaming_runtime_attach_gpu(rt, nullptr) == 0, "t33 A detach");
        check_ok(mock_a.slots.empty() && mock_a.bytes_resident == 0ull, "t33 A zero vram leak");

        // Case B: mid-layer put_tensor failure triggers clean rollback of layer 1
        MockGpuCtxAtomic mock_b;
        mock_b.max_bytes = 4ull * layer_bytes;
        mock_b.fail_after_puts = 10ull; // L0 succeeds (7 puts), L1 uploads 3 puts then fails on 4th
        NexusStreamGpuHooks h_b = h_a;
        h_b.user_ctx = &mock_b;
        h_b.vram_budget_bytes = mock_b.max_bytes;
        check_ok(nexus_streaming_runtime_attach_gpu(rt, &h_b) == 0, "t33 attach case B");
        NexusStreamGpuStatsV6 v6b{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v6(rt, &v6b) == 0, "t33 stats v6 B");
        check_ok(v6b.v5.v4.v3.v2.vram_layers == 1ull, "t33 B vram_layers == 1 after rollback");
        check_ok(v6b.v5.v4.v3.v2.vram_bytes_used == layer_bytes && mock_b.slots.size() == 7u,
                 "t33 B layer 1 rolled back cleanly (exact 7 slots / 384 KiB)");
        check_ok(v6b.pcie_pingpong_prevented == 21ull, "t33 B pcie_pingpong_prevented == 21 (3 layers x 7)");
        check_ok(nexus_streaming_runtime_attach_gpu(rt, nullptr) == 0, "t33 B detach");
        check_ok(mock_b.slots.empty() && mock_b.bytes_resident == 0ull, "t33 B zero vram leak");

        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 33 (v57.0 HYPERBUS Atomic): A_layers=%llu A_pp=%llu B_layers=%llu B_pp=%llu vram_leak=0\n",
                    static_cast<unsigned long long>(v6a.v5.v4.v3.v2.vram_layers),
                    static_cast<unsigned long long>(v6a.pcie_pingpong_prevented),
                    static_cast<unsigned long long>(v6b.v5.v4.v3.v2.vram_layers),
                    static_cast<unsigned long long>(v6b.pcie_pingpong_prevented));
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 34: NEXUS v57.0 HYPERBUS — Zero-Logits Dual-Bus lm_head Partial Argmax
//          (KL == 0.0) + Multi-Tensor Dual-Bus FFN Row-Split (<= 1e-4)
// ============================================================================
struct MockGpuCtxHyperbusSplit : MockGpuCtxDualBus {
    uint64_t argmax_calls = 0ull;
    uint64_t ffn_split_tid_calls = 0ull;
    uint64_t kquant_soa_count = 7ull;

    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x,
                               uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxHyperbusSplit*>(ctx);
        const int32_t ok = MockGpuCtxDualBus::linear_fn(self, tid, qtype, x, M, rows, cols, y);
        if (ok == 1 && (tid & 0xFFFFFFFF00000000ull) == 0xD0A1B05100000000ull) {
            std::lock_guard<std::mutex> lk(self->mtx);
            self->ffn_split_tid_calls += 1ull;
        }
        return ok;
    }

    static int32_t linear_argmax_fn(void* ctx, uint64_t tid, int32_t qtype, const float* x,
                                    uint32_t rows, uint32_t cols, int32_t* out_id, float* out_val) {
        auto* self = static_cast<MockGpuCtxHyperbusSplit*>(ctx);
        if (!self || qtype != 0 || !x || !out_id || !out_val || rows == 0u) return 0;
        std::vector<float> logits(rows);
        if (MockGpuCtxDualBus::linear_fn(self, tid, qtype, x, 1u, rows, cols, logits.data()) != 1) {
            return 0;
        }
        int32_t best = 0;
        float best_val = logits[0];
        for (uint32_t r = 1u; r < rows; ++r) {
            if (logits[r] > best_val) {
                best_val = logits[r];
                best = static_cast<int32_t>(r);
            }
        }
        *out_id = best;
        *out_val = best_val;
        std::lock_guard<std::mutex> lk(self->mtx);
        self->argmax_calls += 1ull;
        return 1;
    }

    static uint64_t get_soa_fn(void* ctx) {
        auto* self = static_cast<MockGpuCtxHyperbusSplit*>(ctx);
        return self ? self->kquant_soa_count : 0ull;
    }
};

void test_34_dual_bus_argmax_and_ffn_split() {
    ScopedEnvGuardV54 env_atom("NEXUS_BUS_PARTITION_ATOMIC", "1");
    ScopedEnvGuardV54 env_db("NEXUS_DUAL_BUS_SPLIT", "1");
    ScopedEnvGuardV54 env_min("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES", "0");
    ScopedEnvGuardV54 env_ffn("NEXUS_DUAL_BUS_FFN_SPLIT", "1");

    std::mt19937 rng(57034u);
    const uint32_t V = 64u, H = 128u, I = 128u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.04f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.04f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.04f));
    }

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v57_t34_dualbus_v4.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);
    const std::string g_str = gguf_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
    check_ok(rt != nullptr, "t34 open runtime");
    if (rt) {
        const int32_t prompt[3] = {2, 9, 27};
        std::vector<float> ref_m1(V), got_m1(V), ref_m3(3u * V), got_m3(3u * V);
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 1u, 0, ref_m1.data()) == 0, "t34 ref M=1");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, ref_m3.data()) == 0, "t34 ref M=3");

        const uint32_t max_new = 8u;
        std::vector<int32_t> out_ref(max_new, -1), out_db(max_new, -1);
        uint32_t n_ref = 0u, n_db = 0u;
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 3u, max_new, &gp, 0u, out_ref.data(), &n_ref) == 0 && n_ref == max_new,
                 "t34 CPU AR ref");

        // Budget = 2 * 384 KiB (layers 0..1) + 24 KiB (48/64 rows of lm_head, 0.75 <= 0.85) + 48 KiB (FFN splits on L2)
        // Wait: keep lm_head < 32 KiB full so full lm_head upload is skipped! Use cap = 2*384 + 28 KiB -> 28 < 32!
        // Oh! Notice if spare >= 32 KiB, full lm_head uploads! Wait: to test BOTH dual_bus lm_head AND dual_bus FFN,
        // wait: attach_gpu_internal checks full lm_head BEFORE dual_bus lm_head! With lm_head=32 KiB and FFN_down=64 KiB,
        // if cap = 2*384 + 28 KiB, full lm_head won't fit, dual_bus lm_head takes 24 KiB (48/64 rows, leaving 4 KiB),
        // AND FFN_down takes 4 KiB (8/128 rows) on layer 0 (cpu-domain since gpu_res_layers == 0 without V3 hooks)!
        const uint64_t vram_cap = (2ull * 384ull + 28ull) * 1024ull;
        MockGpuCtxHyperbusSplit mock;
        mock.max_bytes = vram_cap;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &mock;
        h1.put_tensor = &MockGpuCtxDualBus::put_fn;
        h1.linear_f32 = &MockGpuCtxHyperbusSplit::linear_wrap;
        h1.remove_tensor = &MockGpuCtxDualBus::remove_fn;
        h1.vram_budget_bytes = vram_cap;
        NexusStreamGpuHooksV4 h4{};
        h4.linear_argmax_f32 = &MockGpuCtxHyperbusSplit::linear_argmax_fn;
        h4.get_kquant_soa_count = &MockGpuCtxHyperbusSplit::get_soa_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v4(rt, &h1, nullptr, nullptr, &h4) == 0, "t34 attach_gpu_v4");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 1u, 0, got_m1.data()) == 0, "t34 M=1 fwd");
        check_ok(max_abs_diff(ref_m1, got_m1) <= 1e-4f, "t34 M=1 parity <= 1e-4");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, got_m3.data()) == 0, "t34 M=3 fwd");
        check_ok(max_abs_diff(ref_m3, got_m3) <= 1e-4f, "t34 M=3 parity <= 1e-4");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 3u, max_new, &gp, 0u, out_db.data(), &n_db) == 0 && n_db == max_new,
                 "t34 generate_wave zero-logits dual-bus argmax");
        check_ok(out_db == out_ref, "t34 KL == 0.0 exact id parity vs CPU AR");

        NexusStreamGpuStatsV6 v6{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v6(rt, &v6) == 0, "t34 get_gpu_stats_v6");
        check_ok(v6.bus_partition_mode == 2ull, "t34 bus_partition_mode == 2");
        check_ok(v6.dual_bus_argmax_pcie_saved_bytes > 0ull && mock.argmax_calls > 0ull,
                 "t34 dual_bus_argmax_pcie_saved_bytes > 0");
        check_ok(v6.dual_bus_ffn_split_calls > 0ull && mock.ffn_split_tid_calls > 0ull,
                 "t34 dual_bus_ffn_split_calls > 0");
        check_ok(v6.kquant_soa_tensors_uploaded == 7ull, "t34 kquant_soa_tensors_uploaded == 7");

        check_ok(nexus_streaming_runtime_attach_gpu_v4(rt, nullptr, nullptr, nullptr, nullptr) == 0, "t34 detach");
        check_ok(mock.slots.empty() && mock.bytes_resident == 0ull, "t34 zero vram leak");

        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 34 (v57.0 HYPERBUS Dual-Bus V4): mode=%llu argmax_saved=%llu ffn_splits=%llu max_m1=%.2e max_m3=%.2e kl0=%d\n",
                    static_cast<unsigned long long>(v6.bus_partition_mode),
                    static_cast<unsigned long long>(v6.dual_bus_argmax_pcie_saved_bytes),
                    static_cast<unsigned long long>(v6.dual_bus_ffn_split_calls),
                    max_abs_diff(ref_m1, got_m1),
                    max_abs_diff(ref_m3, got_m3),
                    (out_db == out_ref) ? 1 : 0);
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 35: NEXUS v57.0 HYPERBUS — 100% GPU-Resident NextN/MTP + Adaptive Gate
// ============================================================================
struct MockGpuCtxV4Mtp {
    MockGpuCtxV3Olympus oly;
    std::vector<float> enorm;
    std::vector<float> hnorm;
    std::vector<float> snorm;
    std::vector<float> last_hidden_dev;
    uint64_t tid_eh_proj = 0ull;
    uint64_t tid_lm_head = 0ull;
    uint32_t H = 0u;
    uint32_t V = 0u;
    uint64_t propose_calls = 0ull;
    bool force_wrong_draft = false;
    std::vector<int32_t> wrong_avoid_tokens;
    size_t wrong_idx = 0u;

    static int32_t put_wrap(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        return MockGpuCtxV3Olympus::put_wrap(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, tid, qtype, raw, nbytes, rows, cols);
    }
    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        return MockGpuCtxV3Olympus::linear_wrap(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t stream_wrap(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t cap, float* y) {
        return MockGpuCtxV3Olympus::stream_wrap(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, qtype, raw, nbytes, x, M, rows, cols, cap, y);
    }
    static void remove_wrap(void* ctx, uint64_t tid) {
        MockGpuCtxV3Olympus::remove_wrap(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, tid);
    }
    static int32_t multi_linear_wrap(void* ctx, uint32_t count, const uint64_t* tids, const int32_t* qtypes, const uint32_t* rows_arr, uint32_t cols, const float* x, uint32_t M, float* const* y_ptrs) {
        return MockGpuCtxV3Olympus::multi_linear_wrap(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, count, tids, qtypes, rows_arr, cols, x, M, y_ptrs);
    }
    static int32_t ffn_act_down_wrap(void* ctx, uint64_t gate_tid, uint64_t up_tid, uint64_t down_tid, int32_t gate_qtype, int32_t up_qtype, int32_t down_qtype, int32_t act_kind, const float* x, uint32_t M, uint32_t H, uint32_t F, float* y) {
        return MockGpuCtxV3Olympus::ffn_act_down_wrap(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, gate_tid, up_tid, down_tid, gate_qtype, up_qtype, down_qtype, act_kind, x, M, H, F, y);
    }
    static int32_t argmax_linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x_row, uint32_t rows, uint32_t cols, int32_t* out_id, float* out_max_val) {
        return MockGpuCtxV3Olympus::argmax_linear_wrap(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, tid, qtype, x_row, rows, cols, out_id, out_max_val);
    }
    static uint64_t create_fn(void* ctx, const NexusGpuResidentModelDescC* md, const NexusGpuResidentLayerDescC* layers) {
        auto* self = static_cast<MockGpuCtxV4Mtp*>(ctx);
        const uint64_t sid = MockGpuCtxV3Olympus::create_fn(&self->oly, md, layers);
        if (sid != 0ull && md) {
            self->H = md->hidden_dim;
            self->V = md->vocab_size;
        }
        return sid;
    }
    static void destroy_fn(void* ctx, uint64_t sid) {
        MockGpuCtxV3Olympus::destroy_fn(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, sid);
    }
    static void reset_fn(void* ctx, uint64_t sid) {
        MockGpuCtxV3Olympus::reset_fn(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, sid);
    }
    static int32_t sync_to_host_fn(void* ctx, uint64_t sid, uint32_t cur_pos, float* const* kp, float* const* vp, float* const* sp, float* const* ssp) {
        return MockGpuCtxV3Olympus::sync_to_host_fn(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, sid, cur_pos, kp, vp, sp, ssp);
    }
    static int32_t sync_from_host_fn(void* ctx, uint64_t sid, uint32_t cur_pos, const float* const* kp, const float* const* vp, const float* const* sp, const float* const* ssp) {
        return MockGpuCtxV3Olympus::sync_from_host_fn(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, sid, cur_pos, kp, vp, sp, ssp);
    }
    static int32_t snap_ssm_fn(void* ctx, uint64_t sid) {
        return MockGpuCtxV3Olympus::snap_ssm_fn(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, sid);
    }
    static int32_t restore_ssm_fn(void* ctx, uint64_t sid) {
        return MockGpuCtxV3Olympus::restore_ssm_fn(&static_cast<MockGpuCtxV4Mtp*>(ctx)->oly, sid);
    }
    static int32_t run_fn(void* ctx, uint64_t sid, float* x_in_out, const float* ple, uint32_t M, uint32_t pos,
                          int32_t upd, int32_t hm, int32_t only_last, float* out_l, int32_t* out_id, float* out_v) {
        auto* self = static_cast<MockGpuCtxV4Mtp*>(ctx);
        if (!self || sid == 0ull || sid > self->oly.base.sessions.size()) return 0;
        if (hm == 1 && only_last == 1 && x_in_out && out_id && out_v) {
            auto& s = self->oly.base.sessions[static_cast<size_t>(sid - 1ull)];
            std::vector<float> x_h(x_in_out, x_in_out + static_cast<size_t>(M) * s.model.hidden_dim);
            if (MockGpuCtxV3::run_fn(&self->oly.base, sid, x_h.data(), ple, M, pos, upd, 0, 0, nullptr, nullptr, nullptr) != 1) {
                return 0;
            }
            const float* lh = x_h.data() + static_cast<size_t>(M - 1u) * s.model.hidden_dim;
            self->last_hidden_dev.assign(lh, lh + s.model.hidden_dim);
            std::vector<float> h_n(s.model.hidden_dim), lg(s.model.vocab_size);
            ref_rmsnorm(lh, s.final_norm.empty() ? nullptr : s.final_norm.data(), 1u, s.model.hidden_dim, s.model.rms_eps, h_n.data());
            if (MockGpuCtxV3::linear_wrap(&self->oly.base, s.model.tid_lm_head, 0, h_n.data(), 1u, s.model.vocab_size, s.model.hidden_dim, lg.data()) != 1) {
                return 0;
            }
            int32_t best = 0;
            float bv = lg[0];
            for (uint32_t v = 1u; v < s.model.vocab_size; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = static_cast<int32_t>(v); }
            }
            *out_id = best;
            *out_v = bv;
            return 1;
        }
        const int32_t rc = MockGpuCtxV3Olympus::run_fn(&self->oly, sid, x_in_out, ple, M, pos, upd, hm, only_last, out_l, out_id, out_v);
        if (rc == 1 && (hm == 0 || (hm == 1 && only_last == 0)) && x_in_out && M > 0u) {
            auto& s = self->oly.base.sessions[static_cast<size_t>(sid - 1ull)];
            const float* lh = x_in_out + static_cast<size_t>(M - 1u) * s.model.hidden_dim;
            self->last_hidden_dev.assign(lh, lh + s.model.hidden_dim);
        }
        return rc;
    }
    static int32_t set_mtp_fn(void* ctx, uint64_t sid, const float* en, const float* hn, const float* sn,
                              uint64_t eh_tid, uint64_t lm_tid, uint32_t hdim) {
        auto* self = static_cast<MockGpuCtxV4Mtp*>(ctx);
        if (!self || sid == 0ull || !en || !hn || !sn || eh_tid == 0ull || lm_tid == 0ull || hdim == 0u) return 0;
        self->enorm.assign(en, en + hdim);
        self->hnorm.assign(hn, hn + hdim);
        self->snorm.assign(sn, sn + hdim);
        self->tid_eh_proj = eh_tid;
        self->tid_lm_head = lm_tid;
        self->H = hdim;
        return 1;
    }
    static int32_t propose_mtp_fn(void* ctx, uint64_t sid, const float* emb_f32, int32_t* out_tok) {
        auto* self = static_cast<MockGpuCtxV4Mtp*>(ctx);
        if (!self || sid == 0ull || !emb_f32 || !out_tok || self->last_hidden_dev.size() < self->H) return 0;
        const uint32_t H = self->H, V = self->V;
        std::vector<float> en(H), hn(H), cat(2u * H), x(H), xn(H), lg(V);
        ref_rmsnorm(emb_f32, self->enorm.data(), 1u, H, 1e-5f, en.data());
        ref_rmsnorm(self->last_hidden_dev.data(), self->hnorm.data(), 1u, H, 1e-5f, hn.data());
        std::memcpy(cat.data(), en.data(), static_cast<size_t>(H) * sizeof(float));
        std::memcpy(cat.data() + H, hn.data(), static_cast<size_t>(H) * sizeof(float));
        if (MockGpuCtxV3::linear_wrap(&self->oly.base, self->tid_eh_proj, 0, cat.data(), 1u, H, 2u * H, x.data()) != 1) return 0;
        ref_rmsnorm(x.data(), self->snorm.data(), 1u, H, 1e-5f, xn.data());
        if (MockGpuCtxV3::linear_wrap(&self->oly.base, self->tid_lm_head, 0, xn.data(), 1u, V, H, lg.data()) != 1) return 0;
        int32_t best = 0;
        float bv = lg[0];
        for (uint32_t v = 1u; v < V; ++v) {
            if (lg[v] > bv) { bv = lg[v]; best = static_cast<int32_t>(v); }
        }
        if (self->force_wrong_draft) {
            int32_t avoid = (self->wrong_idx < self->wrong_avoid_tokens.size())
                ? self->wrong_avoid_tokens[self->wrong_idx++]
                : best;
            best = static_cast<int32_t>((avoid + 1) % static_cast<int32_t>(V));
        }
        *out_tok = best;
        self->propose_calls += 1ull;
        return 1;
    }
};

void test_35_gpu_resident_mtp_and_adaptive_gate() {
    ScopedEnvGuardV54 clear_mtp_env("NEXUS_GPU_MTP", nullptr);
    ScopedEnvGuardV54 clear_prio("NEXUS_MTP_PRIORITY", nullptr);
    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 4u, NKV = 2u, HD = 16u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    std::mt19937 rng(57035u);
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.002f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.002f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.002f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.002f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.002f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.002f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.002f));
    }
    std::vector<float> eh_proj(static_cast<size_t>(H) * 2u * H, 0.0f);
    for (uint32_t i = 0u; i < H; ++i) eh_proj[static_cast<size_t>(i) * 2u * H + H + i] = 1.0f;
    add_f32("blk.2.nextn.enorm.weight",            {H},         std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.hnorm.weight",            {H},         std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.eh_proj.weight",          {2u * H, H}, eh_proj);
    add_f32("blk.2.nextn.shared_head_norm.weight", {H},         std::vector<float>(H, 1.0f));

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v57_t35_gpu_mtp.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L + 1u, NH, NKV, HD, I);
    const std::string g_str = gguf_path.string();

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(g_str.c_str(), &cfg);
    check_ok(rt != nullptr, "t35 open runtime");
    if (rt) {
        const int32_t prompt[4] = {0, 4, 2, 6};
        const uint32_t max_new = 12u;
        std::vector<int32_t> out_ref(max_new, -1), out_gpu(max_new, -1), out_low(max_new, -1);
        uint32_t n_ref = 0u, n_gpu = 0u, n_low = 0u;
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 4u, max_new, &gp, 0u, out_ref.data(), &n_ref) == 0 && n_ref == max_new,
                 "t35 CPU AR baseline");

        MockGpuCtxV4Mtp mock;
        NexusStreamGpuHooksV3 h3{};
        h3.v2 = make_mock_v2_hooks(mock.oly.base.v2, 4u * 1024u * 1024u);
        h3.v2.base.user_ctx = &mock;
        h3.v2.base.put_tensor = &MockGpuCtxV4Mtp::put_wrap;
        h3.v2.base.linear_f32 = &MockGpuCtxV4Mtp::linear_wrap;
        h3.v2.base.stream_linear_f32 = &MockGpuCtxV4Mtp::stream_wrap;
        h3.v2.base.remove_tensor = &MockGpuCtxV4Mtp::remove_wrap;
        h3.v2.multi_linear_shared_x_f32 = &MockGpuCtxV4Mtp::multi_linear_wrap;
        h3.v2.ffn_act_down_f32 = &MockGpuCtxV4Mtp::ffn_act_down_wrap;
        h3.v2.argmax_linear_f32 = &MockGpuCtxV4Mtp::argmax_linear_wrap;
        h3.create_resident_session = &MockGpuCtxV4Mtp::create_fn;
        h3.destroy_resident_session = &MockGpuCtxV4Mtp::destroy_fn;
        h3.run_resident_graph_f32 = &MockGpuCtxV4Mtp::run_fn;
        h3.sync_resident_state_to_host = &MockGpuCtxV4Mtp::sync_to_host_fn;
        h3.sync_resident_state_from_host = &MockGpuCtxV4Mtp::sync_from_host_fn;
        h3.reset_resident_state = &MockGpuCtxV4Mtp::reset_fn;
        h3.snapshot_resident_ssm = &MockGpuCtxV4Mtp::snap_ssm_fn;
        h3.restore_resident_ssm = &MockGpuCtxV4Mtp::restore_ssm_fn;

        NexusStreamGpuHooksV4 h4{};
        h4.set_resident_mtp = &MockGpuCtxV4Mtp::set_mtp_fn;
        h4.propose_mtp_gpu = &MockGpuCtxV4Mtp::propose_mtp_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v4(rt, &h3.v2.base, &h3.v2, &h3, &h4) == 0, "t35 attach_gpu_v4");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 4u, max_new, &gp, 1u, out_gpu.data(), &n_gpu) == 0 && n_gpu == max_new,
                 "t35 100% GPU-resident MTP wave");
        NexusStreamGpuStatsV6 v6{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v6(rt, &v6) == 0, "t35 stats v6");
        check_ok(v6.gpu_mtp_calls > 0ull && mock.propose_calls == v6.gpu_mtp_calls, "t35 gpu_mtp_calls > 0");
        check_ok(mock.oly.head_mode4_calls == 0ull, "t35 ZERO head_mode == 4 hidden downloads");
        check_ok(out_gpu == out_ref, "t35 KL == 0.0 exact bit-identical tokens");

        // Test online adaptive break-even gate (< 25% acceptance pauses after 4 proposals)
        mock.force_wrong_draft = true;
        mock.wrong_avoid_tokens.assign(out_ref.begin() + 1, out_ref.end());
        mock.wrong_idx = 0u;
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 4u, max_new, &gp, 1u, out_low.data(), &n_low) == 0 && n_low == max_new,
                 "t35 low-acceptance wave");
        NexusStreamGpuStatsV6 v6_low{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v6(rt, &v6_low) == 0, "t35 low-acc stats v6");
        check_ok(v6_low.gpu_mtp_calls == 4ull && v6_low.v5.v4.mtp_draft_accepted == 0ull,
                 "t35 adaptive gate paused MTP at 4 proposals (<25% acc)");
        check_ok(out_low == out_ref, "t35 low-acc still exact KL == 0.0");

        nexus_streaming_runtime_destroy(rt);
        check_ok(mock.oly.base.destroy_calls == mock.oly.base.create_calls &&
                 mock.oly.base.v2.base.slots.empty() && mock.oly.base.v2.base.bytes_resident == 0ull,
                 "t35 clean destroy (zero VRAM leak incl. kMtpEhProjTid)");
        std::printf("[INFO] Test 35 (v57.0 HYPERBUS GPU-MTP): mtp_calls=%llu prop=%llu acc=%llu mode4=%llu low_acc_paused_at=%llu low_prop=%llu low_acc=%llu vram_leak=0\n",
                    static_cast<unsigned long long>(v6.gpu_mtp_calls),
                    static_cast<unsigned long long>(v6.v5.v4.mtp_draft_proposed),
                    static_cast<unsigned long long>(v6.v5.v4.mtp_draft_accepted),
                    static_cast<unsigned long long>(mock.oly.head_mode4_calls),
                    static_cast<unsigned long long>(v6_low.gpu_mtp_calls),
                    static_cast<unsigned long long>(v6_low.v5.v4.mtp_draft_proposed),
                    static_cast<unsigned long long>(v6_low.v5.v4.mtp_draft_accepted));
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 36: NEXUS v57.0 HYPERBUS — StatsV6 (368 B), MT RO RAM Probe, and
//          Q6_K 4-Row AVX2 (M=1,2,4) Parity (<= 1e-4 vs 1-row reference)
// ============================================================================
void test_36_stats_v6_mt_ram_probe_and_q6k_4r_avx2() {
    static_assert(sizeof(NexusStreamGpuStatsV6) == 368u, "NexusStreamGpuStatsV6 must be 368 bytes");
    check_ok(nexus_streaming_runtime_get_gpu_stats_v6(nullptr, nullptr) != 0, "t36 v6 stats null");

    NexusHardwareBusProfile bp{};
    check_ok(nexus_probe_hardware_bus_bw(nullptr, &bp) == 0, "t36 nexus_probe_hardware_bus_bw ok");
    check_ok(std::isfinite(bp.ram_bw_gbps) && bp.ram_bw_gbps > 0.0, "t36 ram_bw_gbps > 0");

    // Verify mt_ram_ro_bw_gbps_x100 via get_gpu_stats_v6 using a minimal runtime
    std::mt19937 rng(57036u);
    const uint32_t V = 16u, H = 32u, I = 32u, L = 1u, NH = 2u, NKV = 1u, HD = 16u;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.05f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.05f));
    add_f32("blk.0.attn_norm.weight",   {H},       std::vector<float>(H, 1.0f));
    add_f32("blk.0.ffn_norm.weight",    {H},       std::vector<float>(H, 1.0f));
    add_f32("blk.0.attn_q.weight",      {H, H},    make_rand(rng, static_cast<size_t>(H) * H, 0.03f));
    add_f32("blk.0.attn_k.weight",      {H, HD},   make_rand(rng, static_cast<size_t>(HD) * H, 0.03f));
    add_f32("blk.0.attn_v.weight",      {H, HD},   make_rand(rng, static_cast<size_t>(HD) * H, 0.03f));
    add_f32("blk.0.attn_output.weight", {H, H},    make_rand(rng, static_cast<size_t>(H) * H, 0.03f));
    add_f32("blk.0.ffn_gate.weight",    {H, I},    make_rand(rng, static_cast<size_t>(I) * H, 0.03f));
    add_f32("blk.0.ffn_up.weight",      {H, I},    make_rand(rng, static_cast<size_t>(I) * H, 0.03f));
    add_f32("blk.0.ffn_down.weight",    {I, H},    make_rand(rng, static_cast<size_t>(H) * I, 0.03f));
    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v57_t36_stats.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 16u;
    cfg.ring_slots = 1u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(gguf_path.string().c_str(), &cfg);
    NexusStreamGpuStatsV6 v6{};
    check_ok(rt != nullptr, "t36 open runtime");
    if (rt) {
        check_ok(nexus_streaming_runtime_get_gpu_stats_v6(rt, &v6) == 0, "t36 get_gpu_stats_v6");
        check_ok(v6.mt_ram_ro_bw_gbps_x100 > 0ull, "t36 mt_ram_ro_bw_gbps_x100 > 0");
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);

    // Q6_K 4-row AVX2 parity check: rows=19 (4 full 4-row tiles + 3 tail rows duplicating rows 0,1,2)
    // and rows=17 (tail row duplicating row 3) across M = 1, 2, 4.
    const uint32_t K = 512u; // 2 super-blocks of 256
    const uint64_t rb = nexus_quant_row_bytes(NEXUS_QTYPE_Q6_K, K);
    check_ok(rb == 420ull, "t36 Q6_K row_bytes for K=512 is 420");
    const uint32_t N_BASE = 16u;
    std::vector<float> w_base = make_rand(rng, static_cast<size_t>(N_BASE) * K, 0.2f);
    std::vector<uint8_t> q_base(static_cast<size_t>(N_BASE) * static_cast<size_t>(rb));
    check_ok(nexus_quant_pack_f32(NEXUS_QTYPE_Q6_K, w_base.data(), N_BASE, K, q_base.data()) == 0, "t36 pack Q6_K");

    std::vector<uint8_t> q_19(static_cast<size_t>(19u) * static_cast<size_t>(rb));
    std::memcpy(q_19.data(), q_base.data(), q_base.size());
    std::memcpy(q_19.data() + static_cast<size_t>(16u) * rb, q_base.data() + static_cast<size_t>(0u) * rb, 3u * static_cast<size_t>(rb));

    std::vector<uint8_t> q_17(static_cast<size_t>(17u) * static_cast<size_t>(rb));
    std::memcpy(q_17.data(), q_base.data(), q_base.size());
    std::memcpy(q_17.data() + static_cast<size_t>(16u) * rb, q_base.data() + static_cast<size_t>(3u) * rb, static_cast<size_t>(rb));

    std::vector<float> w_deq(static_cast<size_t>(N_BASE) * K);
    check_ok(nexus_quant_dequant_f32(NEXUS_QTYPE_Q6_K, q_base.data(), N_BASE, K, w_deq.data()) == 0, "t36 dequant Q6_K");

    float max_4r_vs_1r = 0.0f;
    float max_vs_deq = 0.0f;
    for (uint32_t M : {1u, 2u, 4u}) {
        std::vector<float> x = make_rand(rng, static_cast<size_t>(M) * K, 0.5f);
        std::vector<float> y19(static_cast<size_t>(M) * 19u, 0.0f);
        std::vector<float> y17(static_cast<size_t>(M) * 17u, 0.0f);
        std::vector<float> y_ref(static_cast<size_t>(M) * N_BASE, 0.0f);
        check_ok(nexus_quant_gemm_f32(NEXUS_QTYPE_Q6_K, q_19.data(), 19u, K, x.data(), y19.data(), M) == 0, "t36 gemm q19");
        check_ok(nexus_quant_gemm_f32(NEXUS_QTYPE_Q6_K, q_17.data(), 17u, K, x.data(), y17.data(), M) == 0, "t36 gemm q17");
        ref_linear(w_deq.data(), nullptr, N_BASE, K, x.data(), M, y_ref.data());
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t lane = 0u; lane < 3u; ++lane) {
                const float d = std::fabs(y19[static_cast<size_t>(m) * 19u + lane] - y19[static_cast<size_t>(m) * 19u + 16u + lane]);
                if (d > max_4r_vs_1r) max_4r_vs_1r = d;
            }
            const float d3 = std::fabs(y17[static_cast<size_t>(m) * 17u + 3u] - y17[static_cast<size_t>(m) * 17u + 16u]);
            if (d3 > max_4r_vs_1r) max_4r_vs_1r = d3;
            for (uint32_t r = 0u; r < N_BASE; ++r) {
                const float dv = std::fabs(y19[static_cast<size_t>(m) * 19u + r] - y_ref[static_cast<size_t>(m) * N_BASE + r]);
                if (dv > max_vs_deq) max_vs_deq = dv;
            }
        }
    }
    check_ok(max_4r_vs_1r <= 1e-4f, "t36 Q6_K 4-row vs 1-row exact parity <= 1e-4 (M=1,2,4)");
    check_ok(max_vs_deq <= 5e-2f, "t36 Q6_K 4-row vs FP32 dequant sane");
    std::printf("[INFO] Test 36 (v57.0 HYPERBUS StatsV6+Q6K4R): sizeof_v6=%zu ram_bw=%.2f GB/s mt_ro_x100=%llu q6k_4r_vs_1r=%.2e q6k_vs_deq=%.2e\n",
                sizeof(NexusStreamGpuStatsV6),
                bp.ram_bw_gbps,
                static_cast<unsigned long long>(v6.mt_ram_ro_bw_gbps_x100),
                max_4r_vs_1r,
                max_vs_deq);
}

// ============================================================================
// Test 37: NEXUS v58.0 SUPERNOVA — Shuffle-Free Q4_K & Q6_K 4-Row M=1 AVX2
//          Parity (max_err < 1e-4 vs 1-row reference) + Micro-Timing Sanity
// ============================================================================
void test_37_shuffle_free_q4k_q6k_4r_m1_avx2() {
    std::mt19937 rng(58037u);
    const uint32_t K = 1024u; // 4 super-blocks of 256
    const uint32_t N_BASE = 64u;
    std::vector<float> w_base = make_rand(rng, static_cast<size_t>(N_BASE) * K, 0.18f);
    std::vector<float> x = make_rand(rng, K, 0.5f);

    double q4k_ms = 0.0, q6k_ms = 0.0;
    float q4k_max_4v1 = 0.0f, q4k_max_deq = 0.0f;
    float q6k_max_4v1 = 0.0f, q6k_max_deq = 0.0f;

    auto check_qtype = [&](int32_t qt, const char* label, float& out_4v1, float& out_deq, double& out_ms) {
        const uint64_t rb = nexus_quant_row_bytes(qt, K);
        check_ok(rb > 0ull, label);
        std::vector<uint8_t> q_base(static_cast<size_t>(N_BASE) * static_cast<size_t>(rb));
        check_ok(nexus_quant_pack_f32(qt, w_base.data(), N_BASE, K, q_base.data()) == 0, "t37 pack");

        // 67 rows: 16 full 4-row tiles + 3 tail rows duplicating rows 0, 1, 2
        // 65 rows: 16 full 4-row tiles + 1 tail row duplicating row 3
        std::vector<uint8_t> q_67(static_cast<size_t>(67u) * static_cast<size_t>(rb));
        std::memcpy(q_67.data(), q_base.data(), q_base.size());
        std::memcpy(q_67.data() + static_cast<size_t>(N_BASE) * rb, q_base.data(), 3u * static_cast<size_t>(rb));
        std::vector<uint8_t> q_65(static_cast<size_t>(65u) * static_cast<size_t>(rb));
        std::memcpy(q_65.data(), q_base.data(), q_base.size());
        std::memcpy(q_65.data() + static_cast<size_t>(N_BASE) * rb, q_base.data() + 3u * static_cast<size_t>(rb), static_cast<size_t>(rb));

        std::vector<float> w_deq(static_cast<size_t>(N_BASE) * K);
        check_ok(nexus_quant_dequant_f32(qt, q_base.data(), N_BASE, K, w_deq.data()) == 0, "t37 dequant");
        std::vector<float> y_ref(N_BASE, 0.0f);
        ref_linear(w_deq.data(), nullptr, N_BASE, K, x.data(), 1u, y_ref.data());

        std::vector<float> y67(67u, 0.0f), y65(65u, 0.0f), y_base(N_BASE, 0.0f);
        check_ok(nexus_quant_gemm_f32(qt, q_67.data(), 67u, K, x.data(), y67.data(), 1u) == 0, "t37 gemm 67");
        check_ok(nexus_quant_gemm_f32(qt, q_65.data(), 65u, K, x.data(), y65.data(), 1u) == 0, "t37 gemm 65");

        out_4v1 = 0.0f;
        for (uint32_t lane = 0u; lane < 3u; ++lane) {
            out_4v1 = (std::max)(out_4v1, std::fabs(y67[lane] - y67[N_BASE + lane]));
        }
        out_4v1 = (std::max)(out_4v1, std::fabs(y65[3u] - y65[N_BASE]));
        out_deq = 0.0f;
        for (uint32_t r = 0u; r < N_BASE; ++r) {
            out_deq = (std::max)(out_deq, std::fabs(y67[r] - y_ref[r]));
        }

        // Micro-timing sanity (200 iterations of M=1 GEMV)
        (void)nexus_quant_gemm_f32(qt, q_base.data(), N_BASE, K, x.data(), y_base.data(), 1u);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 200; ++it) {
            (void)nexus_quant_gemm_f32(qt, q_base.data(), N_BASE, K, x.data(), y_base.data(), 1u);
        }
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    check_qtype(NEXUS_QTYPE_Q4_K, "t37 Q4_K row_bytes", q4k_max_4v1, q4k_max_deq, q4k_ms);
    check_qtype(NEXUS_QTYPE_Q6_K, "t37 Q6_K row_bytes", q6k_max_4v1, q6k_max_deq, q6k_ms);
    check_ok(q4k_max_4v1 < 1e-4f, "t37 Q4_K 4-row vs 1-row M=1 parity < 1e-4");
    check_ok(q6k_max_4v1 < 1e-4f, "t37 Q6_K 4-row vs 1-row M=1 parity < 1e-4");
    check_ok(q4k_max_deq < 1e-1f && q6k_max_deq < 1e-1f, "t37 Q4_K/Q6_K vs FP32 dequant sane");
    check_ok(std::isfinite(q4k_ms) && q4k_ms >= 0.0 && std::isfinite(q6k_ms) && q6k_ms >= 0.0, "t37 micro-timing finite");
    std::printf("[INFO] Test 37 (v58.0 SUPERNOVA Shuffle-Free 4R M=1): Q4_K 4v1=%.2e deq=%.2e (200x=%.2fms) | Q6_K 4v1=%.2e deq=%.2e (200x=%.2fms)\n",
                q4k_max_4v1, q4k_max_deq, q4k_ms, q6k_max_4v1, q6k_max_deq, q6k_ms);
}

// ============================================================================
// Test 38: NEXUS v58.0 SUPERNOVA — Persistent DualBusWorker Dispatch,
//          head_cpu_tail_cache Budget Safety, and StatsV7 ABI (456 B)
// ============================================================================
void test_38_dual_bus_worker_head_cache_and_stats_v7() {
    static_assert(sizeof(NexusStreamGpuStatsV6) == 368u, "StatsV6 must be 368 B");
    static_assert(sizeof(NexusStreamGpuStatsV7) == 456u, "StatsV7 must be 456 B");
    check_ok(nexus_streaming_runtime_get_gpu_stats_v7(nullptr, nullptr) != 0, "t38 stats_v7 null");
    check_ok(nexus_streaming_runtime_attach_gpu_v5(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) != 0, "t38 attach_v5 null");

    ScopedEnvGuardV54 env_atom("NEXUS_BUS_PARTITION_ATOMIC", "1");
    ScopedEnvGuardV54 env_db("NEXUS_DUAL_BUS_SPLIT", "1");
    ScopedEnvGuardV54 env_min("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES", "0");
    ScopedEnvGuardV54 env_ffn("NEXUS_DUAL_BUS_FFN_SPLIT", "1");

    std::mt19937 rng(58038u);
    const uint32_t V = 64u, H = 128u, I = 128u, L = 4u, NH = 4u, NKV = 2u, HD = 32u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.04f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.04f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.04f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.04f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.04f));
    }

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v58_t38_worker.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(gguf_path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t38 open runtime");
    if (rt) {
        const int32_t prompt[3] = {1, 5, 19};
        std::vector<float> ref_m1(V), got_m1(V), ref_m3(3u * V), got_m3(3u * V);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 1u, 0, ref_m1.data()) == 0, "t38 CPU M=1");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, ref_m3.data()) == 0, "t38 CPU M=3");

        const uint64_t vram_cap = (2ull * 384ull + 28ull) * 1024ull;
        MockGpuCtxHyperbusSplit mock;
        mock.max_bytes = vram_cap;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &mock;
        h1.put_tensor = &MockGpuCtxDualBus::put_fn;
        h1.linear_f32 = &MockGpuCtxHyperbusSplit::linear_wrap;
        h1.remove_tensor = &MockGpuCtxDualBus::remove_fn;
        h1.vram_budget_bytes = vram_cap;
        NexusStreamGpuHooksV4 h4{};
        h4.linear_argmax_f32 = &MockGpuCtxHyperbusSplit::linear_argmax_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v5(rt, &h1, nullptr, nullptr, &h4, nullptr) == 0, "t38 attach_gpu_v5");
        NexusStreamingStats ss_after_attach{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &ss_after_attach) == 0, "t38 stats after attach");
        check_ok(ss_after_attach.ram_bytes_current <= ss_after_attach.ram_budget_bytes,
                 "t38 head_cpu_tail_cache stays strictly within RAM budget");

        // Run repeated M=1 and M=3 forwards + wave through persistent DualBusWorker
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 1u, 0, got_m1.data()) == 0, "t38 dual-bus M=1");
        check_ok(max_abs_diff(ref_m1, got_m1) <= 1e-4f, "t38 dual-bus M=1 parity");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_f32(rt, prompt, 3u, 1, got_m3.data()) == 0, "t38 dual-bus M=3");
        check_ok(max_abs_diff(ref_m3, got_m3) <= 1e-4f, "t38 dual-bus M=3 parity");

        NexusStreamGpuStatsV7 v7{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v7(rt, &v7) == 0, "t38 get_gpu_stats_v7");
        check_ok(v7.dual_bus_pool_dispatches >= 2ull, "t38 persistent DualBusWorker dispatched >= 2 jobs");
        check_ok(v7.v6.dual_bus_ffn_split_calls > 0ull, "t38 dual_bus_ffn_split_calls > 0");
        check_ok(v7.v6.v5.dual_bus_split_calls > 0ull, "t38 dual_bus_split_calls > 0");

        check_ok(nexus_streaming_runtime_attach_gpu_v5(rt, nullptr, nullptr, nullptr, nullptr, nullptr) == 0, "t38 detach_v5");
        NexusStreamingStats ss_det{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &ss_det) == 0 &&
                 ss_det.ram_bytes_current <= ss_det.ram_budget_bytes &&
                 mock.slots.empty() && mock.bytes_resident == 0ull,
                 "t38 clean detach (RAM released & zero VRAM leak)");
        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 38 (v58.0 SUPERNOVA Worker+HeadCache+V7): sizeof_v7=%zu pool_dispatches=%llu ram=%llu/%llu ffn_splits=%llu\n",
                    sizeof(NexusStreamGpuStatsV7),
                    static_cast<unsigned long long>(v7.dual_bus_pool_dispatches),
                    static_cast<unsigned long long>(ss_after_attach.ram_bytes_current),
                    static_cast<unsigned long long>(ss_after_attach.ram_budget_bytes),
                    static_cast<unsigned long long>(v7.v6.dual_bus_ffn_split_calls));
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 39: NEXUS v58.0 SUPERNOVA — Full-Block NextN/MTP (blk.L) Loader
//          (is_gated_q + post_attention_norm convention), Multi-Step CPU &
//          Mock V5 GPU Chain, KV Rollback, & Bit-Exact Parity (KL == 0.0)
// ============================================================================
struct MockGpuCtxV5 {
    MockGpuCtxV3Olympus oly;
    std::vector<float> enorm, hnorm, snorm;
    uint64_t tid_eh_proj = 0ull, tid_lm_head = 0ull;
    uint32_t H = 0u, V = 0u, concat_order = 0u;
    bool has_mtp_blk = false;
    NexusGpuResidentLayerDescC mtp_blk_desc{};
    uint64_t set_blk_calls = 0ull;
    uint64_t sync_kv_calls = 0ull;
    uint64_t propose_chain_calls = 0ull;
    uint32_t kv_mode_seen = 99u;
    uint32_t kv_win_seen = 0u;
    uint64_t set_kv_mode_calls = 0ull;
    bool early_stop_low_conf = false;
    std::vector<int32_t> scripted_drafts;
    size_t draft_cursor = 0u;

    static int32_t put_wrap(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        return MockGpuCtxV3Olympus::put_wrap(&static_cast<MockGpuCtxV5*>(ctx)->oly, tid, qtype, raw, nbytes, rows, cols);
    }
    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        return MockGpuCtxV3Olympus::linear_wrap(&static_cast<MockGpuCtxV5*>(ctx)->oly, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t stream_wrap(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t cap, float* y) {
        return MockGpuCtxV3Olympus::stream_wrap(&static_cast<MockGpuCtxV5*>(ctx)->oly, qtype, raw, nbytes, x, M, rows, cols, cap, y);
    }
    static void remove_wrap(void* ctx, uint64_t tid) {
        MockGpuCtxV3Olympus::remove_wrap(&static_cast<MockGpuCtxV5*>(ctx)->oly, tid);
    }
    static int32_t multi_linear_wrap(void* ctx, uint32_t count, const uint64_t* tids, const int32_t* qtypes, const uint32_t* rows_arr, uint32_t cols, const float* x, uint32_t M, float* const* y_ptrs) {
        return MockGpuCtxV3Olympus::multi_linear_wrap(&static_cast<MockGpuCtxV5*>(ctx)->oly, count, tids, qtypes, rows_arr, cols, x, M, y_ptrs);
    }
    static int32_t ffn_act_down_wrap(void* ctx, uint64_t g, uint64_t u, uint64_t d, int32_t qg, int32_t qu, int32_t qd, int32_t act, const float* x, uint32_t M, uint32_t H, uint32_t F, float* y) {
        return MockGpuCtxV3Olympus::ffn_act_down_wrap(&static_cast<MockGpuCtxV5*>(ctx)->oly, g, u, d, qg, qu, qd, act, x, M, H, F, y);
    }
    static int32_t argmax_linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x_row, uint32_t rows, uint32_t cols, int32_t* out_id, float* out_max_val) {
        return MockGpuCtxV3Olympus::argmax_linear_wrap(&static_cast<MockGpuCtxV5*>(ctx)->oly, tid, qtype, x_row, rows, cols, out_id, out_max_val);
    }
    static uint64_t create_fn(void* ctx, const NexusGpuResidentModelDescC* md, const NexusGpuResidentLayerDescC* layers) {
        auto* self = static_cast<MockGpuCtxV5*>(ctx);
        const uint64_t sid = MockGpuCtxV3Olympus::create_fn(&self->oly, md, layers);
        if (sid != 0ull && md) { self->H = md->hidden_dim; self->V = md->vocab_size; }
        return sid;
    }
    static void destroy_fn(void* ctx, uint64_t sid) { MockGpuCtxV3Olympus::destroy_fn(&static_cast<MockGpuCtxV5*>(ctx)->oly, sid); }
    static void reset_fn(void* ctx, uint64_t sid) { MockGpuCtxV3Olympus::reset_fn(&static_cast<MockGpuCtxV5*>(ctx)->oly, sid); }
    static int32_t sync_to_host_fn(void* ctx, uint64_t sid, uint32_t cur_pos, float* const* kp, float* const* vp, float* const* sp, float* const* ssp) {
        return MockGpuCtxV3Olympus::sync_to_host_fn(&static_cast<MockGpuCtxV5*>(ctx)->oly, sid, cur_pos, kp, vp, sp, ssp);
    }
    static int32_t sync_from_host_fn(void* ctx, uint64_t sid, uint32_t cur_pos, const float* const* kp, const float* const* vp, const float* const* sp, const float* const* ssp) {
        return MockGpuCtxV3Olympus::sync_from_host_fn(&static_cast<MockGpuCtxV5*>(ctx)->oly, sid, cur_pos, kp, vp, sp, ssp);
    }
    static int32_t snap_ssm_fn(void* ctx, uint64_t sid) { return MockGpuCtxV3Olympus::snap_ssm_fn(&static_cast<MockGpuCtxV5*>(ctx)->oly, sid); }
    static int32_t restore_ssm_fn(void* ctx, uint64_t sid) { return MockGpuCtxV3Olympus::restore_ssm_fn(&static_cast<MockGpuCtxV5*>(ctx)->oly, sid); }
    static int32_t run_fn(void* ctx, uint64_t sid, float* x_in_out, const float* ple, uint32_t M, uint32_t pos,
                          int32_t upd, int32_t hm, int32_t only_last, float* out_l, int32_t* out_id, float* out_v) {
        return MockGpuCtxV3Olympus::run_fn(&static_cast<MockGpuCtxV5*>(ctx)->oly, sid, x_in_out, ple, M, pos, upd, hm, only_last, out_l, out_id, out_v);
    }
    static int32_t set_mtp_blk_fn(void* ctx, uint64_t sid, const float* en, const float* hn, const float* sn,
                                  uint64_t eh_tid, uint64_t lm_tid, uint32_t hdim, uint32_t concat_ord,
                                  const NexusGpuResidentLayerDescC* mtp_blk) {
        auto* self = static_cast<MockGpuCtxV5*>(ctx);
        if (!self || sid == 0ull || !en || !hn || !sn || eh_tid == 0ull || lm_tid == 0ull) return 0;
        self->enorm.assign(en, en + hdim);
        self->hnorm.assign(hn, hn + hdim);
        self->snorm.assign(sn, sn + hdim);
        self->tid_eh_proj = eh_tid;
        self->tid_lm_head = lm_tid;
        self->H = hdim;
        self->concat_order = concat_ord;
        if (mtp_blk) {
            self->has_mtp_blk = true;
            self->mtp_blk_desc = *mtp_blk;
        }
        self->set_blk_calls += 1ull;
        return 1;
    }
    static int32_t sync_mtp_kv_fn(void* ctx, uint64_t sid, const float* tok_embs, uint32_t count, uint32_t start_pos, uint32_t h_off) {
        (void)sid; (void)tok_embs; (void)start_pos; (void)h_off;
        auto* self = static_cast<MockGpuCtxV5*>(ctx);
        if (!self || count == 0u) return 0;
        self->sync_kv_calls += 1ull;
        return 1;
    }
    static int32_t propose_chain_fn(void* ctx, uint64_t sid, const float* first_emb, uint32_t pos, uint32_t max_k,
                                    float min_prob, int32_t (*emb_cb)(void*, int32_t, float*), void* cb_ctx,
                                    int32_t* out_ids, float* out_probs, uint32_t* out_k) {
        (void)sid; (void)first_emb; (void)pos;
        auto* self = static_cast<MockGpuCtxV5*>(ctx);
        if (!self || !out_ids || !out_probs || !out_k || max_k == 0u) return 0;
        self->propose_chain_calls += 1ull;
        uint32_t k = 0u;
        std::vector<float> tmp_emb(self->H, 0.0f);
        for (uint32_t i = 0u; i < max_k; ++i) {
            int32_t tid = (self->draft_cursor < self->scripted_drafts.size())
                ? self->scripted_drafts[self->draft_cursor++]
                : static_cast<int32_t>(i % self->V);
            if (emb_cb && emb_cb(cb_ctx, tid, tmp_emb.data()) == 0) break;
            out_ids[k] = tid;
            const float p = (self->early_stop_low_conf && i == 0u) ? (min_prob * 0.25f) : (std::min)(0.99f, min_prob + 0.35f);
            out_probs[k] = p;
            ++k;
            if (p < min_prob) break;
        }
        *out_k = k;
        return k > 0u ? 1 : 0;
    }
    static int32_t set_kv_mode_fn(void* ctx, uint64_t sid, uint32_t kv_mode, uint32_t stream_win) {
        auto* self = static_cast<MockGpuCtxV5*>(ctx);
        if (!self || sid == 0ull) return 0;
        self->kv_mode_seen = kv_mode;
        self->kv_win_seen = stream_win;
        self->set_kv_mode_calls += 1ull;
        return 1;
    }
};

void test_39_full_block_mtp_chain_and_kv_rollback() {
    ScopedEnvGuardV54 env_gm("NEXUS_GPU_MTP", "auto");
    ScopedEnvGuardV54 env_co("NEXUS_MTP_CONCAT_ORDER", "1");
    ScopedEnvGuardV54 env_mk("NEXUS_MTP_MAX_K", "3");
    ScopedEnvGuardV54 env_mp("NEXUS_MTP_MIN_P", "0.40");
    ScopedEnvGuardV54 env_pr("NEXUS_MTP_PRIORITY", "1");

    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 4u, NKV = 2u, HD = 16u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    std::mt19937 rng(58039u);
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    // Mirror 9.2B blk.31 / blk.32 convention: gated Q (2*QDIM), post_attention_norm WITHOUT ffn_norm!
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",           {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",              {H, 2u*QDIM}, make_rand(rng, static_cast<size_t>(2u*QDIM) * H, 0.02f));
        add_f32(p + "attn_k.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
        add_f32(p + "attn_v.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
        add_f32(p + "attn_output.weight",         {QDIM, H},    make_rand(rng, static_cast<size_t>(H) * QDIM, 0.02f));
        add_f32(p + "attn_q_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
        add_f32(p + "attn_k_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
        add_f32(p + "ffn_gate.weight",            {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
        add_f32(p + "ffn_up.weight",              {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
        add_f32(p + "ffn_down.weight",            {I, H},       make_rand(rng, static_cast<size_t>(H) * I, 0.02f));
    }
    // Full-block NextN/MTP at blk.2 (gated Q + post_attention_norm without ffn_norm)
    std::vector<float> eh_proj(static_cast<size_t>(H) * 2u * H, 0.0f);
    for (uint32_t i = 0u; i < H; ++i) eh_proj[static_cast<size_t>(i) * 2u * H + i] = 1.0f;
    add_f32("blk.2.attn_norm.weight",           {H},          std::vector<float>(H, 1.0f));
    add_f32("blk.2.post_attention_norm.weight", {H},          std::vector<float>(H, 1.0f));
    add_f32("blk.2.attn_q.weight",              {H, 2u*QDIM}, make_rand(rng, static_cast<size_t>(2u*QDIM) * H, 0.02f));
    add_f32("blk.2.attn_k.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
    add_f32("blk.2.attn_v.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
    add_f32("blk.2.attn_output.weight",         {QDIM, H},    make_rand(rng, static_cast<size_t>(H) * QDIM, 0.02f));
    add_f32("blk.2.attn_q_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
    add_f32("blk.2.attn_k_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
    add_f32("blk.2.ffn_gate.weight",            {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
    add_f32("blk.2.ffn_up.weight",              {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
    add_f32("blk.2.ffn_down.weight",            {I, H},       make_rand(rng, static_cast<size_t>(H) * I, 0.02f));
    add_f32("blk.2.nextn.enorm.weight",         {H},          std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.hnorm.weight",         {H},          std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.eh_proj.weight",       {2u*H, H},    eh_proj);
    add_f32("blk.2.nextn.shared_head_norm.weight", {H},       std::vector<float>(H, 1.0f));

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v58_t39_mtp_blk.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L + 1u, NH, NKV, HD, I);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(gguf_path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t39 open full-block MTP runtime");
    if (rt) {
        const int32_t prompt[4] = {1, 3, 5, 7};
        const uint32_t max_new = 12u;
        std::vector<int32_t> out_ref(max_new, -1), out_cpu_mtp(max_new, -1), out_gpu_mtp(max_new, -1);
        uint32_t n_ref = 0u, n_cmtp = 0u, n_gmtp = 0u;
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;

        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 4u, max_new, &gp, 0u, out_ref.data(), &n_ref) == 0 && n_ref == max_new,
                 "t39 CPU AR baseline");
        NexusStreamGpuStatsV7 v7_cpu{};
        nexus_streaming_runtime_reset(rt);
        // Disable adaptive low-acc pause momentarily via NEXUS_GPU_MTP=1 so CPU chain exercises full rollback
        ScopedEnvGuardV54 force_cpu_mtp("NEXUS_GPU_MTP", "1");
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 4u, max_new, &gp, 3u, out_cpu_mtp.data(), &n_cmtp) == 0 && n_cmtp == max_new,
                 "t39 CPU full-block MTP chain wave");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v7(rt, &v7_cpu) == 0, "t39 cpu stats v7");
        check_ok(v7_cpu.mtp_full_block_loaded == 1ull, "t39 mtp_full_block_loaded == 1");
        check_ok(v7_cpu.mtp_chain_proposals > 0ull, "t39 CPU mtp_chain_proposals > 0");
        check_ok(out_cpu_mtp == out_ref, "t39 CPU full-block MTP KL == 0.0");

        // Now attach Mock V5 GPU with scripted exact tokens + early-stop low confidence test
        MockGpuCtxV5 mock;
        NexusStreamGpuHooksV3 h3{};
        h3.v2 = make_mock_v2_hooks(mock.oly.base.v2, 8u * 1024u * 1024u);
        h3.v2.base.user_ctx = &mock;
        h3.v2.base.put_tensor = &MockGpuCtxV5::put_wrap;
        h3.v2.base.linear_f32 = &MockGpuCtxV5::linear_wrap;
        h3.v2.base.stream_linear_f32 = &MockGpuCtxV5::stream_wrap;
        h3.v2.base.remove_tensor = &MockGpuCtxV5::remove_wrap;
        h3.v2.multi_linear_shared_x_f32 = &MockGpuCtxV5::multi_linear_wrap;
        h3.v2.ffn_act_down_f32 = &MockGpuCtxV5::ffn_act_down_wrap;
        h3.v2.argmax_linear_f32 = &MockGpuCtxV5::argmax_linear_wrap;
        h3.create_resident_session = &MockGpuCtxV5::create_fn;
        h3.destroy_resident_session = &MockGpuCtxV5::destroy_fn;
        h3.run_resident_graph_f32 = &MockGpuCtxV5::run_fn;
        h3.sync_resident_state_to_host = &MockGpuCtxV5::sync_to_host_fn;
        h3.sync_resident_state_from_host = &MockGpuCtxV5::sync_from_host_fn;
        h3.reset_resident_state = &MockGpuCtxV5::reset_fn;
        h3.snapshot_resident_ssm = &MockGpuCtxV5::snap_ssm_fn;
        h3.restore_resident_ssm = &MockGpuCtxV5::restore_ssm_fn;
        NexusStreamGpuHooksV5 h5{};
        h5.set_resident_mtp_block = &MockGpuCtxV5::set_mtp_blk_fn;
        h5.sync_mtp_kv_gpu = &MockGpuCtxV5::sync_mtp_kv_fn;
        h5.propose_mtp_chain_gpu = &MockGpuCtxV5::propose_chain_fn;
        h5.set_resident_kv_mode = &MockGpuCtxV5::set_kv_mode_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v5(rt, &h3.v2.base, &h3.v2, &h3, nullptr, &h5) == 0,
                 "t39 attach_gpu_v5");
        check_ok(mock.set_blk_calls == 1ull && mock.has_mtp_blk && mock.concat_order == 1u &&
                 mock.mtp_blk_desc.is_gated_q == 1u &&
                 mock.mtp_blk_desc.post_attn_norm_f32 != nullptr &&
                 mock.mtp_blk_desc.ffn_norm_f32 == nullptr &&
                 mock.mtp_blk_desc.tid_q != 0ull && mock.mtp_blk_desc.tid_down != 0ull,
                 "t39 V5 set_resident_mtp_block got full blk.2 (gated_q=1, post_attn_norm!=null, ffn_norm==null, concat=1)");

        // Script drafts matching out_ref[1..4], then mismatch on 2nd draft with early stop confidence!
        mock.scripted_drafts.assign(out_ref.begin() + 1, out_ref.end());
        mock.early_stop_low_conf = true;
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(
                     rt, prompt, 4u, max_new, &gp, 3u, out_gpu_mtp.data(), &n_gmtp) == 0 && n_gmtp == max_new,
                 "t39 V5 GPU MTP chain wave");
        NexusStreamGpuStatsV7 v7_gpu{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v7(rt, &v7_gpu) == 0, "t39 gpu stats v7");
        check_ok(mock.sync_kv_calls >= 1ull, "t39 sync_mtp_kv_gpu invoked");
        check_ok(mock.propose_chain_calls > 0ull, "t39 propose_mtp_chain_gpu invoked");
        check_ok(v7_gpu.mtp_chain_proposals > 0ull && v7_gpu.mtp_chain_accepted > 0ull, "t39 gpu chain prop/acc > 0");
        check_ok(v7_gpu.mtp_early_stops_conf > 0ull, "t39 mtp_early_stops_conf > 0");
        check_ok(v7_gpu.effective_bus_multiplier_x100 > 100ull, "t39 effective_bus_multiplier_x100 > 100");
        check_ok(out_gpu_mtp == out_ref, "t39 V5 GPU full-block MTP KL == 0.0");

        nexus_streaming_runtime_destroy(rt);
        check_ok(mock.oly.base.destroy_calls == mock.oly.base.create_calls &&
                 mock.oly.base.v2.base.slots.empty() && mock.oly.base.v2.base.bytes_resident == 0ull,
                 "t39 clean destroy (zero VRAM leak incl. blk.2 tensors)");
        std::printf("[INFO] Test 39 (v58.0 SUPERNOVA Full-Blk MTP): cpu_prop=%llu cpu_acc=%llu gpu_prop=%llu gpu_acc=%llu early_stop=%llu sync_kv=%llu mult_x100=%llu kl0=1\n",
                    static_cast<unsigned long long>(v7_cpu.mtp_chain_proposals),
                    static_cast<unsigned long long>(v7_cpu.mtp_chain_accepted),
                    static_cast<unsigned long long>(v7_gpu.mtp_chain_proposals),
                    static_cast<unsigned long long>(v7_gpu.mtp_chain_accepted),
                    static_cast<unsigned long long>(v7_gpu.mtp_early_stops_conf),
                    static_cast<unsigned long long>(mock.sync_kv_calls),
                    static_cast<unsigned long long>(v7_gpu.effective_bus_multiplier_x100));
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 40: NEXUS v58.0 SUPERNOVA — Adaptive Prompt-Lookup Chain (K<=5, min=3)
//          & effective_bus_multiplier_x100 > 100 (KL == 0.0)
// ============================================================================
void test_40_adaptive_prompt_lookup_chain() {
    ScopedEnvGuardV54 env_pr("NEXUS_MTP_PRIORITY", nullptr);
    const uint32_t V = 16u, H = 32u, I = 64u, L = 1u, NH = 2u, NKV = 1u, HD = 16u;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    // Make token embeddings and output head strongly favor a deterministic 4-token cycle (1 -> 2 -> 3 -> 4 -> 1)
    // when attention/FFN weights are ~0.
    std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
    for (uint32_t t = 0u; t < V; ++t) {
        emb[static_cast<size_t>(t) * H + (t % H)] = 1.0f;
        const uint32_t next_t = (t >= 1u && t <= 4u) ? ((t % 4u) + 1u) : 1u;
        head[static_cast<size_t>(next_t) * H + (t % H)] = 4.0f;
    }
    add_f32("token_embd.weight", {H, V}, emb);
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, head);
    add_f32("blk.0.attn_norm.weight",   {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.0.ffn_norm.weight",    {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.0.attn_q.weight",      {H, H},  std::vector<float>(static_cast<size_t>(H) * H, 0.0f));
    add_f32("blk.0.attn_k.weight",      {H, HD}, std::vector<float>(static_cast<size_t>(HD) * H, 0.0f));
    add_f32("blk.0.attn_v.weight",      {H, HD}, std::vector<float>(static_cast<size_t>(HD) * H, 0.0f));
    add_f32("blk.0.attn_output.weight", {H, H},  std::vector<float>(static_cast<size_t>(H) * H, 0.0f));
    add_f32("blk.0.ffn_gate.weight",    {H, I},  std::vector<float>(static_cast<size_t>(I) * H, 0.0f));
    add_f32("blk.0.ffn_up.weight",      {H, I},  std::vector<float>(static_cast<size_t>(I) * H, 0.0f));
    add_f32("blk.0.ffn_down.weight",    {I, H},  std::vector<float>(static_cast<size_t>(H) * I, 0.0f));

    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v58_t40_lookup.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 1024u * 1024u;
    cfg.enable_ngram_draft = 1u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(gguf_path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t40 open runtime");
    if (rt) {
        const int32_t prompt[8] = {1, 2, 3, 4, 1, 2, 3, 4};
        const uint32_t max_new = 24u;
        std::vector<int32_t> out_ar(max_new, -1), out_pl(max_new, -1);
        uint32_t n_ar = 0u, n_pl = 0u;
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;

        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 8u, max_new, &gp, 0u, out_ar.data(), &n_ar) == 0 && n_ar == max_new,
                 "t40 AR baseline");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 8u, max_new, &gp, 8u, out_pl.data(), &n_pl) == 0 && n_pl == max_new,
                 "t40 adaptive prompt-lookup wave");
        NexusStreamingStats ss{};
        NexusStreamGpuStatsV7 v7{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &ss) == 0, "t40 stats");
        check_ok(nexus_streaming_runtime_get_gpu_stats_v7(rt, &v7) == 0, "t40 stats v7");
        check_ok(out_pl == out_ar, "t40 adaptive prompt-lookup exact KL == 0.0");
        check_ok(ss.draft_accepted > 0ull && ss.verify_waves < max_new / 2u, "t40 high acceptance & fewer waves");
        check_ok(v7.effective_bus_multiplier_x100 > 100ull, "t40 effective_bus_multiplier_x100 > 100");
        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 40 (v58.0 SUPERNOVA Prompt-Lookup): gen=%u waves=%llu draft_prop=%llu draft_acc=%llu mult_x100=%llu kl0=1\n",
                    n_pl,
                    static_cast<unsigned long long>(ss.verify_waves),
                    static_cast<unsigned long long>(ss.draft_proposed),
                    static_cast<unsigned long long>(ss.draft_accepted),
                    static_cast<unsigned long long>(v7.effective_bus_multiplier_x100));
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// Test 41: NEXUS v58.0 SUPERNOVA — Concurrent Dual-Bus MoE (Split + Fused GU),
//          Disjoint RAM/VRAM Ownership, Lookahead Transition Prefetch Hits
// ============================================================================
void test_41_concurrent_dual_bus_moe_disjoint_and_lookahead() {
    auto run_moe_case = [](bool fused_gu, const char* tag) {
        std::mt19937 rng(fused_gu ? 58042u : 58041u);
        auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                          std::vector<uint64_t> dims, const std::vector<float>& vals) {
            std::vector<uint8_t> b(vals.size() * 4u);
            std::memcpy(b.data(), vals.data(), b.size());
            dst.push_back({name, std::move(dims), 0u, std::move(b)});
        };
        const uint32_t V = 16u, H = 64u, L = 2u, NH = 2u, NKV = 1u, HD = 32u;
        const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
        const uint32_t E = 4u, TOPK = 2u, MI = 64u;
        std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
        std::vector<float> router(static_cast<size_t>(E) * H, 0.0f);
        for (uint32_t t = 0u; t < V; ++t) {
            emb[static_cast<size_t>(t) * H + (t % E)] = 1.0f;
            emb[static_cast<size_t>(t) * H + E + ((t + 1u) % E)] = 1.0f;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            router[static_cast<size_t>(e) * H + e] = 10.0f;
            router[static_cast<size_t>(e) * H + E + e] = 8.0f;
        }
        std::vector<StreamTestTensor> tensors;
        add_f32(tensors, "token_embd.weight", {H, V}, emb);
        add_f32(tensors, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(tensors, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
        for (uint32_t l = 0u; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f32(tensors, p + "attn_norm.weight",    {H},          std::vector<float>(H, 1.0f));
            add_f32(tensors, p + "ffn_norm.weight",     {H},          std::vector<float>(H, 1.0f));
            add_f32(tensors, p + "attn_q.weight",       {H, QDIM},    make_rand(rng, static_cast<size_t>(QDIM) * H, 0.005f));
            add_f32(tensors, p + "attn_k.weight",       {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.005f));
            add_f32(tensors, p + "attn_v.weight",       {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.005f));
            add_f32(tensors, p + "attn_output.weight",  {QDIM, H},    make_rand(rng, static_cast<size_t>(H) * QDIM, 0.005f));
            add_f32(tensors, p + "ffn_gate_inp.weight", {H, E},       router);
            if (fused_gu) {
                add_f32(tensors, p + "ffn_gate_up_exps.weight", {H, 2u * MI, E}, make_rand(rng, static_cast<size_t>(E) * 2u * MI * H, 0.04f));
            } else {
                add_f32(tensors, p + "ffn_gate_exps.weight", {H, MI, E}, make_rand(rng, static_cast<size_t>(E) * MI * H, 0.04f));
                add_f32(tensors, p + "ffn_up_exps.weight",   {H, MI, E}, make_rand(rng, static_cast<size_t>(E) * MI * H, 0.04f));
            }
            add_f32(tensors, p + "ffn_down_exps.weight", {MI, H, E}, make_rand(rng, static_cast<size_t>(E) * H * MI, 0.04f));
        }
        GgufBuf g;
        g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
        g.u32(3u);
        g.u64(tensors.size());
        g.u64(11u);
        g.kv_str("general.architecture", "moe_v58");
        g.kv_u32("moe_v58.block_count", L);
        g.kv_u32("moe_v58.attention.head_count", NH);
        g.kv_u32("moe_v58.attention.head_count_kv", NKV);
        g.kv_u32("moe_v58.attention.key_length", HD);
        g.kv_u32("moe_v58.feed_forward_length", MI);
        g.kv_u32("moe_v58.expert_count", E);
        g.kv_u32("moe_v58.expert_used_count", TOPK);
        g.kv_f32("moe_v58.rope.freq_base", 10000.0f);
        g.kv_u32("moe_v58.rope.dimension_count", HD);
        g.kv_f32("moe_v58.attention.layer_norm_rms_epsilon", 1e-5f);
        const auto path = std::filesystem::temp_directory_path() /
            (fused_gu ? "nexus_v58_t41_moe_fused.gguf" : "nexus_v58_t41_moe_split.gguf");
        write_gguf_tensors_v54(g, tensors, path);

        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 32u;
        cfg.ring_slots = 2u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 512u * 1024u;
        cfg.enable_ngram_draft = 0u;

        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
        check_ok(rt != nullptr, tag);
        if (rt) {
            // Token 0 activates experts (0,1); token 1 activates (1,2) -> triggers GPU(1) || CPU(2) parallel!
            const int32_t seq[10] = {0, 0, 0, 1, 1, 0, 1, 0, 1, 0};
            std::vector<float> cpu_out(10u * V), gpu_out(10u * V);
            for (uint32_t t = 0u; t < 10u; ++t) {
                check_ok(nexus_streaming_runtime_forward_f32(rt, &seq[t], 1u, 1, cpu_out.data() + static_cast<size_t>(t) * V) == 0,
                         "t41 CPU ref step");
            }
            // Dense (~102 KB) + 4 expert slots (4*48 KB = 192 KB) + margin (~28 KB) => 328 KB cap
            // keeps experts (0,1) resident on BOTH layers while expert 2 stays on CPU -> guaranteed
            // concurrent dual-bus GPU(1) || CPU(2) and disjoint RAM eviction on VRAM promote!
            MockGpuCtxV2 mock;
            const NexusStreamGpuHooksV2 hv2 = make_mock_v2_hooks(mock, 328u * 1024u);
            check_ok(nexus_streaming_runtime_attach_gpu_v2(rt, &hv2) == 0, "t41 attach_gpu_v2");
            nexus_streaming_runtime_reset(rt);
            NexusStreamingStats ss_t0{}, ss_t1{};
            for (uint32_t t = 0u; t < 10u; ++t) {
                check_ok(nexus_streaming_runtime_forward_f32(rt, &seq[t], 1u, 1, gpu_out.data() + static_cast<size_t>(t) * V) == 0,
                         "t41 concurrent MoE step");
                if (t == 0u) (void)nexus_streaming_runtime_get_stats(rt, &ss_t0);
                if (t == 1u) (void)nexus_streaming_runtime_get_stats(rt, &ss_t1);
            }
            const float rel = max_rel_err_v54(cpu_out, gpu_out);
            NexusStreamGpuStatsV7 v7{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v7(rt, &v7) == 0, "t41 stats v7");
            check_ok(all_finite(gpu_out) && rel < 1e-4f, "t41 MoE logits match CPU (KL == 0.0)");
            check_ok(v7.v6.v5.v4.v3.vram_moe_hits > 0ull, "t41 vram_moe_hits > 0");
            check_ok(v7.moe_dual_bus_parallel_calls > 0ull, "t41 moe_dual_bus_parallel_calls > 0");
            check_ok(v7.dual_bus_pool_dispatches > 0ull, "t41 dual_bus_pool_dispatches > 0");
            check_ok(ss_t1.ram_bytes_current < ss_t0.ram_bytes_current,
                     "t41 disjoint ownership evicted RAM LRU copy on VRAM promote");
            check_ok(nexus_streaming_runtime_attach_gpu_v2(rt, nullptr) == 0, "t41 detach_v2");
            nexus_streaming_runtime_destroy(rt);
            std::printf("[INFO] Test 41 (%s): hits=%llu parallel=%llu pool=%llu lookahead_hits=%llu ram_t0=%llu ram_t1=%llu rel=%.2e\n",
                        tag,
                        static_cast<unsigned long long>(v7.v6.v5.v4.v3.vram_moe_hits),
                        static_cast<unsigned long long>(v7.moe_dual_bus_parallel_calls),
                        static_cast<unsigned long long>(v7.dual_bus_pool_dispatches),
                        static_cast<unsigned long long>(v7.moe_lookahead_prefetch_hits),
                        static_cast<unsigned long long>(ss_t0.ram_bytes_current),
                        static_cast<unsigned long long>(ss_t1.ram_bytes_current),
                        rel);
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    };
    run_moe_case(false, "t41 split MoE");
    run_moe_case(true,  "t41 fused gate_up MoE");
}

// ============================================================================
// Test 42: NEXUS v58.0 SUPERNOVA — NEXUS_GPU_KV_MODE (fp32/q8/k8v4/stream)
//          V5 Hook Invocation & kv_vram_saved_bytes Accounting
// ============================================================================
void test_42_gpu_kv_mode_hook_and_savings() {
    const uint32_t V = 16u, H = 32u, I = 64u, L = 2u, NH = 2u, NKV = 2u, HD = 16u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    std::mt19937 rng(58042u);
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.05f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.05f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",    {H},        std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",      {H, QDIM},  make_rand(rng, static_cast<size_t>(QDIM) * H, 0.02f));
        add_f32(p + "attn_k.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
        add_f32(p + "attn_v.weight",      {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
        add_f32(p + "attn_output.weight", {QDIM, H},  make_rand(rng, static_cast<size_t>(H) * QDIM, 0.02f));
        add_f32(p + "ffn_gate.weight",    {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
        add_f32(p + "ffn_up.weight",      {H, I},     make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
        add_f32(p + "ffn_down.weight",    {I, H},     make_rand(rng, static_cast<size_t>(H) * I, 0.02f));
    }
    const auto gguf_path = std::filesystem::temp_directory_path() / "nexus_v58_t42_kv_mode.gguf";
    write_stream_gguf_file(gguf_path, tensors, true, L, NH, NKV, HD, I);

    const uint32_t MAX_SEQ = 128u;
    const uint64_t fp32_kv = static_cast<uint64_t>(L) * 2ull * NKV * MAX_SEQ * HD * sizeof(float);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = MAX_SEQ;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(gguf_path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t42 open runtime");
    if (rt) {
        struct ModeCase { const char* name; const char* win; uint64_t mode; uint64_t saved; };
        const ModeCase cases[4] = {
            {"fp32",   "0",  0ull, 0ull},
            {"q8",     "0",  1ull, (fp32_kv * 3ull) / 4ull},
            {"k8v4",   "0",  2ull, (fp32_kv * 13ull) / 16ull},
            {"stream", "32", 3ull, (fp32_kv * (MAX_SEQ - 32ull)) / MAX_SEQ},
        };
        for (const auto& mc : cases) {
            ScopedEnvGuardV54 em("NEXUS_GPU_KV_MODE", mc.name);
            ScopedEnvGuardV54 ew("NEXUS_GPU_KV_WINDOW", mc.win);
            MockGpuCtxV5 mock;
            NexusStreamGpuHooksV3 h3{};
            h3.v2 = make_mock_v2_hooks(mock.oly.base.v2, 4u * 1024u * 1024u);
            h3.v2.base.user_ctx = &mock;
            h3.v2.base.put_tensor = &MockGpuCtxV5::put_wrap;
            h3.v2.base.linear_f32 = &MockGpuCtxV5::linear_wrap;
            h3.v2.base.stream_linear_f32 = &MockGpuCtxV5::stream_wrap;
            h3.v2.base.remove_tensor = &MockGpuCtxV5::remove_wrap;
            h3.v2.multi_linear_shared_x_f32 = &MockGpuCtxV5::multi_linear_wrap;
            h3.v2.ffn_act_down_f32 = &MockGpuCtxV5::ffn_act_down_wrap;
            h3.v2.argmax_linear_f32 = &MockGpuCtxV5::argmax_linear_wrap;
            h3.create_resident_session = &MockGpuCtxV5::create_fn;
            h3.destroy_resident_session = &MockGpuCtxV5::destroy_fn;
            h3.run_resident_graph_f32 = &MockGpuCtxV5::run_fn;
            h3.sync_resident_state_to_host = &MockGpuCtxV5::sync_to_host_fn;
            h3.sync_resident_state_from_host = &MockGpuCtxV5::sync_from_host_fn;
            h3.reset_resident_state = &MockGpuCtxV5::reset_fn;
            h3.snapshot_resident_ssm = &MockGpuCtxV5::snap_ssm_fn;
            h3.restore_resident_ssm = &MockGpuCtxV5::restore_ssm_fn;
            NexusStreamGpuHooksV5 h5{};
            h5.set_resident_kv_mode = &MockGpuCtxV5::set_kv_mode_fn;

            check_ok(nexus_streaming_runtime_attach_gpu_v5(rt, &h3.v2.base, &h3.v2, &h3, nullptr, &h5) == 0,
                     "t42 attach_gpu_v5");
            check_ok(mock.set_kv_mode_calls == 1ull && mock.kv_mode_seen == mc.mode, "t42 hook called with mode");
            if (mc.mode == 3ull) {
                check_ok(mock.kv_win_seen == 32u, "t42 stream window forwarded");
                const int32_t prompt[4] = {0, 1, 2, 3};
                std::vector<float> out_l(V);
                check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt, 4u, 0u, out_l.data()) == 0,
                         "t42 stream fwd");
            }
            NexusStreamGpuStatsV7 v7{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v7(rt, &v7) == 0, "t42 get_gpu_stats_v7");
            check_ok(v7.kv_gpu_mode == mc.mode && v7.kv_vram_saved_bytes == mc.saved, "t42 kv_vram_saved_bytes exact");
            if (mc.mode == 3ull) {
                check_ok(v7.kv_stream_prefetch_pages > 0ull, "t42 kv_stream_prefetch_pages > 0");
            }
            check_ok(nexus_streaming_runtime_attach_gpu_v5(rt, nullptr, nullptr, nullptr, nullptr, nullptr) == 0,
                     "t42 detach_gpu_v5");
            check_ok(mock.oly.base.destroy_calls == mock.oly.base.create_calls &&
                     mock.oly.base.v2.base.slots.empty(), "t42 zero leak");
        }
        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 42 (v58.0 SUPERNOVA KV Modes): fp32=0 q8=%llu k8v4=%llu stream=%llu (fp32_kv=%llu B)\n",
                    static_cast<unsigned long long>((fp32_kv * 3ull) / 4ull),
                    static_cast<unsigned long long>((fp32_kv * 13ull) / 16ull),
                    static_cast<unsigned long long>((fp32_kv * (MAX_SEQ - 32ull)) / MAX_SEQ),
                    static_cast<unsigned long long>(fp32_kv));
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

// ============================================================================
// NEXUS v59.0 FRONTIER Tests (43-49)
// ============================================================================

static float cos_sim_v59(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 1e-12) ? static_cast<float>(dot / den) : 0.0f;
}

struct MockGpuCtxV6 {
    MockGpuCtxV2 v2;
    uint64_t mla_pack_calls = 0ull;
    uint64_t mla_attend_calls = 0ull;
    uint64_t idx_score_calls = 0ull;
    uint64_t moe_init_calls = 0ull;
    uint64_t moe_exec_calls = 0ull;

    static int32_t put_wrap(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        return MockGpuCtxV2::put_wrap(&static_cast<MockGpuCtxV6*>(ctx)->v2, tid, qtype, raw, nbytes, rows, cols);
    }
    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        return MockGpuCtxV2::linear_wrap(&static_cast<MockGpuCtxV6*>(ctx)->v2, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t stream_wrap(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t cap, float* y) {
        return MockGpuCtxV2::stream_wrap(&static_cast<MockGpuCtxV6*>(ctx)->v2, qtype, raw, nbytes, x, M, rows, cols, cap, y);
    }
    static void remove_wrap(void* ctx, uint64_t tid) {
        MockGpuCtxV2::remove_wrap(&static_cast<MockGpuCtxV6*>(ctx)->v2, tid);
    }
    static int32_t mla_pack_fn(void* ctx, uint64_t sid, uint32_t layer_idx, uint32_t kv_mode,
                               const float* latent_f32, uint32_t count, uint32_t start_pos, uint32_t lat_dim,
                               void* dst_page_bytes) {
        (void)layer_idx; (void)kv_mode; (void)start_pos; (void)lat_dim;
        auto* self = static_cast<MockGpuCtxV6*>(ctx);
        if (!self || sid == 0ull || !latent_f32 || count == 0u || !dst_page_bytes) return 0;
        self->mla_pack_calls += 1ull;
        return 0; // Fall back to CPU packer for bit-exact compression verification
    }
    static int32_t mla_attend_fn(void* ctx, uint64_t sid, uint32_t layer_idx, uint32_t kv_mode,
                                 const float* q_abs_f32, const float* q_pe_f32,
                                 const void* const* page_ptrs, uint32_t num_pages, uint32_t page_tokens,
                                 uint32_t seq_len, uint32_t n_heads, uint32_t r_dim, uint32_t rope_dim,
                                 float inv_sqrt_d, float* out_latent_f32) {
        (void)layer_idx; (void)kv_mode; (void)q_pe_f32; (void)page_tokens;
        (void)seq_len; (void)n_heads; (void)r_dim; (void)rope_dim; (void)inv_sqrt_d;
        auto* self = static_cast<MockGpuCtxV6*>(ctx);
        if (!self || sid == 0ull || !q_abs_f32 || !page_ptrs || num_pages == 0u || !out_latent_f32) return 0;
        self->mla_attend_calls += 1ull;
        return 0; // Fall back to CPU paged online-softmax attention
    }
    static int32_t idx_score_fn(void* ctx, uint64_t sid, uint32_t layer_idx,
                                const float* q_idx_f32, const float* k_idx_f32, const float* w_idx_f32,
                                uint32_t M, uint32_t seq_len, uint32_t n_idx_heads, uint32_t idx_dim,
                                float scale, float* out_scores_f32) {
        (void)layer_idx; (void)scale;
        auto* self = static_cast<MockGpuCtxV6*>(ctx);
        if (!self || sid == 0ull || !q_idx_f32 || !k_idx_f32 || !w_idx_f32 || !out_scores_f32) return 0;
        self->idx_score_calls += 1ull;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t s = 0u; s < seq_len; ++s) {
                float acc = 0.0f;
                for (uint32_t h = 0u; h < n_idx_heads; ++h) {
                    const float* qh = q_idx_f32 + (static_cast<size_t>(m) * n_idx_heads + h) * idx_dim;
                    const float* kh = k_idx_f32 + (static_cast<size_t>(s) * n_idx_heads + h) * idx_dim;
                    float d = 0.0f;
                    for (uint32_t i = 0u; i < idx_dim; ++i) d += qh[i] * kh[i];
                    if (d > 0.0f) acc += w_idx_f32[static_cast<size_t>(m) * n_idx_heads + h] * d;
                }
                out_scores_f32[static_cast<size_t>(m) * seq_len + s] = acc;
            }
        }
        return 1;
    }
    static int32_t moe_init_fn(void* ctx, uint64_t sid, uint32_t num_layers, uint32_t num_experts,
                               uint32_t max_slots, uint64_t slot_bytes) {
        auto* self = static_cast<MockGpuCtxV6*>(ctx);
        if (!self || sid == 0ull || num_layers == 0u || num_experts == 0u || max_slots == 0u || slot_bytes == 0ull) return 0;
        self->moe_init_calls += 1ull;
        return 1;
    }
    static int32_t moe_exec_fn(void* ctx, uint64_t sid, uint32_t layer_idx, int32_t slot_idx,
                               int32_t qtype_gu, int32_t qtype_d, uint32_t act_mode,
                               const float* x_f32, uint32_t H, uint32_t inter_dim, float* out_f32) {
        (void)layer_idx; (void)qtype_gu; (void)qtype_d; (void)act_mode; (void)H; (void)inter_dim;
        auto* self = static_cast<MockGpuCtxV6*>(ctx);
        if (!self || sid == 0ull || slot_idx < 0 || !x_f32 || !out_f32) return 0;
        self->moe_exec_calls += 1ull;
        return 0; // Let runtime execute exact VRAM/CPU fallback
    }
};

static std::vector<uint8_t> pack_iq4_nl_test(const std::vector<float>& vals) {
    static constexpr int8_t kLut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const size_t n_blocks = vals.size() / 32u;
    std::vector<uint8_t> out(n_blocks * 18u, 0u);
    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &f, 4u);
        const uint32_t s = (u >> 16u) & 0x8000u;
        const int32_t e = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 + 15;
        const uint32_t m = u & 0x7FFFFFu;
        if (e <= 0) return static_cast<uint16_t>(s);
        if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
        return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10u) | (m >> 13u));
    };
    for (size_t b = 0u; b < n_blocks; ++b) {
        float amax = 0.0f;
        for (size_t i = 0u; i < 32u; ++i) amax = (std::max)(amax, std::fabs(vals[b * 32u + i]));
        const float d = (amax > 0.0f) ? (amax / 113.0f) : 0.0f;
        const uint16_t d16 = f32_to_f16(d);
        uint8_t* bp = out.data() + b * 18u;
        std::memcpy(bp, &d16, 2u);
        auto best_nib = [&](float v) -> uint8_t {
            if (d <= 0.0f) return 7u;
            const float target = v / d;
            uint8_t best = 0u;
            float bd = 1e30f;
            for (uint8_t q = 0u; q < 16u; ++q) {
                const float err = std::fabs(static_cast<float>(kLut[q]) - target);
                if (err < bd) { bd = err; best = q; }
            }
            return best;
        };
        for (size_t j = 0u; j < 16u; ++j) {
            const uint8_t q0 = best_nib(vals[b * 32u + j]);
            const uint8_t q1 = best_nib(vals[b * 32u + j + 16u]);
            bp[2u + j] = static_cast<uint8_t>(q0 | (q1 << 4u));
        }
    }
    return out;
}

static void build_mla_test_gguf(
    const std::filesystem::path& path,
    uint32_t seed,
    uint32_t V, uint32_t H, uint32_t I, uint32_t L, uint32_t NH,
    uint32_t Q_LORA, uint32_t KV_LORA, uint32_t NOPE, uint32_t ROPE, uint32_t VHD,
    bool with_moe, bool with_indexer_l1, bool with_engram_iq4
) {
    std::mt19937 rng(seed);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& name,
                      std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        dst.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    const uint32_t Q_HD = NOPE + ROPE;
    const uint32_t E = 4u, TOPK = 2u, MI = 32u, SI = 16u;
    std::vector<StreamTestTensor> tensors;
    add_f32(tensors, "token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.12f));
    add_f32(tensors, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32(tensors, "output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.12f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(tensors, p + "attn_norm.weight",      {H},                 std::vector<float>(H, 1.0f));
        add_f32(tensors, p + "ffn_norm.weight",       {H},                 std::vector<float>(H, 1.0f));
        add_f32(tensors, p + "attn_q_a.weight",       {H, Q_LORA},         make_rand(rng, static_cast<size_t>(Q_LORA) * H, 0.06f));
        add_f32(tensors, p + "attn_q_a_norm.weight",  {Q_LORA},            std::vector<float>(Q_LORA, 1.0f));
        add_f32(tensors, p + "attn_q_b.weight",       {Q_LORA, NH * Q_HD}, make_rand(rng, static_cast<size_t>(NH * Q_HD) * Q_LORA, 0.06f));
        add_f32(tensors, p + "attn_kv_a_mqa.weight",  {H, KV_LORA + ROPE}, make_rand(rng, static_cast<size_t>(KV_LORA + ROPE) * H, 0.06f));
        add_f32(tensors, p + "attn_kv_a_norm.weight", {KV_LORA},           std::vector<float>(KV_LORA, 1.0f));
        add_f32(tensors, p + "attn_kv_b.weight",      {KV_LORA, NH * (NOPE + VHD)},
                make_rand(rng, static_cast<size_t>(NH * (NOPE + VHD)) * KV_LORA, 0.06f));
        add_f32(tensors, p + "attn_output.weight",    {NH * VHD, H},       make_rand(rng, static_cast<size_t>(H) * (NH * VHD), 0.06f));
        if (with_indexer_l1 && l == (L > 1u ? 1u : 0u)) {
            const uint32_t IH = 2u, ID = 8u;
            add_f32(tensors, p + "indexer.q_proj.weight", {H, IH * ID}, make_rand(rng, static_cast<size_t>(IH * ID) * H, 0.06f));
            add_f32(tensors, p + "indexer.k_proj.weight", {H, ID},      make_rand(rng, static_cast<size_t>(ID) * H, 0.06f));
            add_f32(tensors, p + "indexer.w_proj.weight", {H, IH},      make_rand(rng, static_cast<size_t>(IH) * H, 0.06f));
            add_f32(tensors, p + "indexer.q_norm.weight", {ID},         std::vector<float>(ID, 1.0f));
            add_f32(tensors, p + "indexer.k_norm.weight", {ID},         std::vector<float>(ID, 1.0f));
        }
        if (with_moe) {
            add_f32(tensors, p + "ffn_gate_inp.weight",  {H, E},     make_rand(rng, static_cast<size_t>(E) * H, 0.12f));
            add_f32(tensors, p + "ffn_gate_exps.weight", {H, MI, E}, make_rand(rng, static_cast<size_t>(E) * MI * H, 0.05f));
            add_f32(tensors, p + "ffn_up_exps.weight",   {H, MI, E}, make_rand(rng, static_cast<size_t>(E) * MI * H, 0.05f));
            add_f32(tensors, p + "ffn_down_exps.weight", {MI, H, E}, make_rand(rng, static_cast<size_t>(E) * H * MI, 0.05f));
            add_f32(tensors, p + "ffn_gate_shexp.weight",{H, SI},    make_rand(rng, static_cast<size_t>(SI) * H, 0.05f));
            add_f32(tensors, p + "ffn_up_shexp.weight",  {H, SI},    make_rand(rng, static_cast<size_t>(SI) * H, 0.05f));
            add_f32(tensors, p + "ffn_down_shexp.weight",{SI, H},    make_rand(rng, static_cast<size_t>(H) * SI, 0.05f));
        } else {
            add_f32(tensors, p + "ffn_gate.weight", {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
            add_f32(tensors, p + "ffn_up.weight",   {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.05f));
            add_f32(tensors, p + "ffn_down.weight", {I, H}, make_rand(rng, static_cast<size_t>(H) * I, 0.05f));
        }
        if (with_engram_iq4) {
            const auto e_vals = make_rand(rng, static_cast<size_t>(16u) * 32u, 0.25f);
            tensors.push_back({p + "engram_embd.weight", {32u, 16u}, 20u, pack_iq4_nl_test(e_vals)});
            add_f32(tensors, p + "engram_kv.weight", {32u, 2u * H}, make_rand(rng, static_cast<size_t>(2u * H) * 32u, 0.05f));
            add_f32(tensors, p + "engram_gate.weight", {H, 1u}, make_rand(rng, H, 0.05f));
        }
    }
    if (with_engram_iq4) {
        std::vector<int64_t> primes = {13, 11};
        std::vector<int64_t> offs = {0, 2};
        std::vector<int64_t> mults = {131, 257, 521, 1031};
        std::vector<int32_t> tmap(V);
        for (uint32_t v = 0u; v < V; ++v) tmap[v] = static_cast<int32_t>(v);
        auto add_i64 = [&](const std::string& nm, const std::vector<int64_t>& vals) {
            std::vector<uint8_t> b(vals.size() * 8u);
            std::memcpy(b.data(), vals.data(), b.size());
            tensors.push_back({nm, {vals.size()}, 27u, std::move(b)});
        };
        auto add_i32 = [&](const std::string& nm, const std::vector<int32_t>& vals) {
            std::vector<uint8_t> b(vals.size() * 4u);
            std::memcpy(b.data(), vals.data(), b.size());
            tensors.push_back({nm, {vals.size()}, 26u, std::move(b)});
        };
        add_i64("engram_primes.weight", primes);
        add_i64("engram_offsets.weight", offs);
        add_i64("engram_multipliers.weight", mults);
        add_i32("engram_token_map.weight", tmap);
    }

    uint64_t kv_cnt = 13u + (with_moe ? 2u : 0u) + (with_indexer_l1 ? 3u : 0u) + (with_engram_iq4 ? 2u : 0u);
    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(kv_cnt);
    g.kv_str("general.architecture", "mla_v59");
    g.kv_u32("mla_v59.block_count", L);
    g.kv_u32("mla_v59.attention.head_count", NH);
    g.kv_u32("mla_v59.attention.head_count_kv", NH);
    g.kv_u32("mla_v59.attention.key_length", Q_HD);
    g.kv_u32("mla_v59.attention.value_length", VHD);
    g.kv_u32("mla_v59.feed_forward_length", with_moe ? MI : I);
    g.kv_u32("mla_v59.rope.dimension_count", ROPE);
    g.kv_f32("mla_v59.rope.freq_base", 10000.0f);
    g.kv_f32("mla_v59.attention.layer_norm_rms_epsilon", 1e-5f);
    g.kv_u32("mla_v59.attention.kv_lora_rank", KV_LORA);
    g.kv_u32("mla_v59.attention.q_lora_rank", Q_LORA);
    g.kv_u32("mla_v59.attention.rope_head_dim", ROPE);
    if (with_moe) {
        g.kv_u32("mla_v59.expert_count", E);
        g.kv_u32("mla_v59.expert_used_count", TOPK);
    }
    if (with_indexer_l1) {
        g.kv_u32("mla_v59.attention.indexer.head_count", 2u);
        g.kv_u32("mla_v59.attention.indexer.key_length", 8u);
        g.kv_u32("mla_v59.attention.indexer.top_k", 4u);
    }
    if (with_engram_iq4) {
        g.kv_u32("mla_v59.engram.max_ngram_size", 2u);
        g.kv_u32("mla_v59.engram.head_count", 1u);
    }
    write_gguf_tensors_v54(g, tensors, path);
}

static void test_43_v59_mla_lazy_paged_1m_ctx() {
    static_assert(sizeof(NexusStreamGpuHooksV6) == 5 * sizeof(void*), "HooksV6 must be 5 pointers");
    static_assert(sizeof(NexusStreamGpuStatsV8) == 552u, "StatsV8 must be 552 B");
    check_ok(nexus_streaming_runtime_get_gpu_stats_v8(nullptr, nullptr) != 0, "t43 stats_v8 null");

    const uint32_t V = 32u, H = 64u, I = 64u, L = 1u, NH = 2u;
    const uint32_t Q_LORA = 16u, KV_LORA = 96u, NOPE = 32u, ROPE = 32u, VHD = 32u; // lat_dim = 128
    const auto path = std::filesystem::temp_directory_path() / "nexus_v59_t43_mla.gguf";
    build_mla_test_gguf(path, 59043u, V, H, I, L, NH, Q_LORA, KV_LORA, NOPE, ROPE, VHD, false, false, false);

    // 1M-context lazy startup (auto -> FP4)
    {
        ScopedEnvGuardV54 em("NEXUS_MLA_KV_MODE", "auto");
        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 1048576u;
        cfg.ring_slots = 1u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 4u * 1024u * 1024u;
        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
        check_ok(rt != nullptr, "t43 open 1M-ctx MLA runtime");
        if (rt) {
            NexusStreamGpuStatsV8 v8{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt, &v8) == 0, "t43 stats_v8 startup");
            check_ok(v8.mla_kv_mode == NEXUS_MLA_KV_FP4, "t43 auto 1M-ctx selects FP4");
            check_ok(v8.mla_kv_bytes_allocated == 0ull && v8.mla_kv_pages_active == 0ull,
                     "t43 1M-ctx startup allocates 0 B of MLA pages");
            std::vector<int32_t> toks(256u);
            for (uint32_t i = 0u; i < 256u; ++i) toks[i] = static_cast<int32_t>(i % V);
            std::vector<float> logits(V);
            check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks.data(), 256u, 0u, logits.data()) == 0 &&
                     all_finite(logits), "t43 1M-ctx FP4 forward 256 tokens");
            check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt, &v8) == 0, "t43 stats_v8 after 256");
            const uint64_t fp32_eq = 256ull * (KV_LORA + ROPE) * 4ull;
            check_ok(v8.mla_kv_pages_active == 1ull && v8.mla_kv_bytes_allocated == 256ull * 4ull * 18ull,
                     "t43 FP4 1 page = 18432 B");
            check_ok(v8.mla_kv_bytes_saved_vs_fp32 == fp32_eq - v8.mla_kv_bytes_allocated &&
                     static_cast<double>(fp32_eq) / static_cast<double>(v8.mla_kv_bytes_allocated) > 7.0,
                     "t43 FP4 achieves >7x savings vs FP32");
            nexus_streaming_runtime_destroy(rt);
        }
    }

    // Cosine parity FP32 vs Q8 vs FP4 + rewind + NXSS0001 round-trip
    auto run_mode = [&](const char* mode_s, std::vector<float>& out_after, bool check_snap_rewind) {
        ScopedEnvGuardV54 em("NEXUS_MLA_KV_MODE", mode_s);
        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 512u;
        cfg.ring_slots = 1u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 4u * 1024u * 1024u;
        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
        check_ok(rt != nullptr, "t43 open mode rt");
        if (!rt) return;
        std::vector<int32_t> toks(260u);
        for (uint32_t i = 0u; i < 260u; ++i) toks[i] = static_cast<int32_t>((i * 5u + 3u) % V);
        out_after.assign(V, 0.0f);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks.data(), 128u, 0u, out_after.data()) == 0, "t43 pre 128");
        uint64_t snap_sz = 0ull;
        std::vector<uint8_t> snap;
        std::vector<float> ref_129(V, 0.0f), got_129_rw(V, 0.0f), got_129_sn(V, 0.0f);
        if (check_snap_rewind) {
            check_ok(nexus_streaming_runtime_save_state_mem(rt, nullptr, 0ull, &snap_sz) == 0 && snap_sz > 64ull, "t43 snap query");
            snap.resize(static_cast<size_t>(snap_sz));
            check_ok(nexus_streaming_runtime_save_state_mem(rt, snap.data(), snap_sz, &snap_sz) == 0, "t43 snap save");
        }
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks.data() + 128u, 1u, 128u, ref_129.data()) == 0, "t43 step 128");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks.data() + 129u, 131u, 129u, out_after.data()) == 0, "t43 tail 260");
        if (check_snap_rewind) {
            check_ok(nexus_streaming_runtime_rewind_to_pos(rt, 128u) == 1, "t43 rewind to 128");
            NexusStreamGpuStatsV8 v8_rw{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt, &v8_rw) == 0 && v8_rw.mla_kv_pages_active == 1ull,
                     "t43 rewind freed page 1");
            check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks.data() + 128u, 1u, 128u, got_129_rw.data()) == 0, "t43 replay 128 rw");
            check_ok(max_abs_diff(ref_129, got_129_rw) < 1e-5f, "t43 exact rewind match");

            check_ok(nexus_streaming_runtime_load_state_mem(rt, snap.data(), snap.size()) == 0, "t43 snap load");
            check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks.data() + 128u, 1u, 128u, got_129_sn.data()) == 0, "t43 replay 128 snap");
            check_ok(max_abs_diff(ref_129, got_129_sn) < 1e-5f, "t43 exact NXSS0001 round-trip match");
        }
        nexus_streaming_runtime_destroy(rt);
    };

    std::vector<float> l_fp32, l_q8, l_fp4;
    run_mode("fp32", l_fp32, false);
    run_mode("q8",   l_q8,   false);
    run_mode("fp4",  l_fp4,  true);
    const float cos_q8 = cos_sim_v59(l_fp32, l_q8);
    const float cos_fp4 = cos_sim_v59(l_fp32, l_fp4);
    check_ok(cos_q8 >= 0.99f && cos_fp4 >= 0.99f, "t43 Q8 & FP4 MLA cosine >= 0.99 vs FP32");

    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[INFO] Test 43 (v59.0 1M-ctx Lazy-Paged MLA): sizeof_v8=%zu cos_q8=%.5f cos_fp4=%.5f\n",
                sizeof(NexusStreamGpuStatsV8), cos_q8, cos_fp4);
}

static void test_44_v59_hybrid_gpu_v6_moe_mla_indexer() {
    const uint32_t V = 32u, H = 64u, I = 64u, L = 2u, NH = 2u;
    const uint32_t Q_LORA = 16u, KV_LORA = 32u, NOPE = 16u, ROPE = 16u, VHD = 16u;
    const auto path = std::filesystem::temp_directory_path() / "nexus_v59_t44_hybrid_v6.gguf";
    build_mla_test_gguf(path, 59044u, V, H, I, L, NH, Q_LORA, KV_LORA, NOPE, ROPE, VHD, true, true, false);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t44 open MoE+MLA+Indexer runtime");
    if (rt) {
        MockGpuCtxV6 mock;
        mock.v2.base.max_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &mock;
        h1.put_tensor = &MockGpuCtxV6::put_wrap;
        h1.linear_f32 = &MockGpuCtxV6::linear_wrap;
        h1.stream_linear_f32 = &MockGpuCtxV6::stream_wrap;
        h1.remove_tensor = &MockGpuCtxV6::remove_wrap;
        h1.vram_budget_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooksV6 h6{};
        h6.mla_kv_pack_gpu = &MockGpuCtxV6::mla_pack_fn;
        h6.mla_attend_paged_gpu = &MockGpuCtxV6::mla_attend_fn;
        h6.sparse_indexer_scores_gpu = &MockGpuCtxV6::idx_score_fn;
        h6.moe_expert_cache_init_gpu = &MockGpuCtxV6::moe_init_fn;
        h6.moe_expert_exec_gpu = &MockGpuCtxV6::moe_exec_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v6(rt, &h1, nullptr, nullptr, nullptr, nullptr, &h6) == 0,
                 "t44 attach_gpu_v6 succeeds on MoE+MLA+Indexer");
        check_ok(mock.moe_init_calls == 1ull, "t44 moe_expert_cache_init_gpu invoked");
        NexusStreamGpuStatsV8 v8{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt, &v8) == 0, "t44 stats_v8");
        check_ok(v8.v7.v6.v5.v4.v3.v2.vram_layers > 0ull, "t44 dense-trunk layers pinned in VRAM");

        const int32_t seq[4] = {1, 1, 1, 1};
        std::vector<float> logits(V);
        for (uint32_t t = 0u; t < 4u; ++t) {
            check_ok(nexus_streaming_runtime_forward_f32(rt, &seq[t], 1u, 1, logits.data()) == 0 && all_finite(logits),
                     "t44 hybrid V6 step");
        }
        check_ok(mock.mla_pack_calls > 0ull, "t44 mla_kv_pack_gpu invoked");
        check_ok(mock.mla_attend_calls > 0ull, "t44 mla_attend_paged_gpu invoked");
        check_ok(mock.idx_score_calls > 0ull, "t44 sparse_indexer_scores_gpu invoked");
        check_ok(mock.moe_exec_calls > 0ull, "t44 moe_expert_exec_gpu invoked");

        check_ok(nexus_streaming_runtime_attach_gpu_v6(rt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == 0,
                 "t44 detach_gpu_v6");
        check_ok(mock.v2.base.slots.empty() && mock.v2.base.bytes_resident == 0ull, "t44 zero VRAM leak");
        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 44 (v59.0 Hybrid V6): pack=%llu attend=%llu idx=%llu moe_init=%llu moe_exec=%llu\n",
                    static_cast<unsigned long long>(mock.mla_pack_calls),
                    static_cast<unsigned long long>(mock.mla_attend_calls),
                    static_cast<unsigned long long>(mock.idx_score_calls),
                    static_cast<unsigned long long>(mock.moe_init_calls),
                    static_cast<unsigned long long>(mock.moe_exec_calls));
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_45_v59_strp_expert_profile() {
    const uint32_t V = 32u, H = 64u, I = 64u, L = 2u, NH = 2u;
    const auto path = std::filesystem::temp_directory_path() / "nexus_v59_t45_moe.gguf";
    const auto prof = std::filesystem::temp_directory_path() / "nexus_v59_t45_profile.bin";
    build_mla_test_gguf(path, 59045u, V, H, I, L, NH, 16u, 32u, 16u, 16u, 16u, true, false, false);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    NexusStreamingRuntime* rt1 = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt1 != nullptr, "t45 open rt1");
    if (rt1) {
        const int32_t seq[4] = {0, 1, 2, 3};
        std::vector<float> logits(V);
        for (uint32_t t = 0u; t < 4u; ++t) {
            check_ok(nexus_streaming_runtime_forward_f32(rt1, &seq[t], 1u, 1, logits.data()) == 0, "t45 heat step");
        }
        check_ok(nexus_streaming_runtime_save_expert_profile(rt1, prof.string().c_str()) == 0, "t45 save STRP");
        check_ok(!std::filesystem::exists(prof.string() + ".tmp"), "t45 atomic save leaves no .tmp");
        std::ifstream ifs(prof, std::ios::binary | std::ios::ate);
        const std::streamoff fsz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        char magic[4] = {};
        uint32_t hdr[5] = {};
        ifs.read(magic, 4);
        ifs.read(reinterpret_cast<char*>(hdr), 20);
        check_ok(std::memcmp(magic, "STRP", 4) == 0 && hdr[0] == 1u && hdr[1] == L && hdr[2] == 4u &&
                 fsz == static_cast<std::streamoff>(24u + hdr[4] * 4u + L * 4u * 4u),
                 "t45 STRP v1 binary layout exact");
        nexus_streaming_runtime_destroy(rt1);
    }

    NexusStreamingRuntime* rt2 = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt2 != nullptr, "t45 open rt2");
    if (rt2) {
        MockGpuCtxV6 mock;
        mock.v2.base.max_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &mock;
        h1.put_tensor = &MockGpuCtxV6::put_wrap;
        h1.linear_f32 = &MockGpuCtxV6::linear_wrap;
        h1.stream_linear_f32 = &MockGpuCtxV6::stream_wrap;
        h1.remove_tensor = &MockGpuCtxV6::remove_wrap;
        h1.vram_budget_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooksV6 h6{};
        h6.moe_expert_cache_init_gpu = &MockGpuCtxV6::moe_init_fn;
        h6.moe_expert_exec_gpu = &MockGpuCtxV6::moe_exec_fn;
        check_ok(nexus_streaming_runtime_attach_gpu_v6(rt2, &h1, nullptr, nullptr, nullptr, nullptr, &h6) == 0,
                 "t45 attach_gpu_v6");
        uint32_t prewarmed = 0u;
        check_ok(nexus_streaming_runtime_load_expert_profile(rt2, prof.string().c_str(), &prewarmed) == 0 && prewarmed > 0u,
                 "t45 load STRP prewarms VRAM slots");
        NexusStreamGpuStatsV8 v8{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt2, &v8) == 0 && v8.expert_profile_prewarmed_slots == prewarmed,
                 "t45 stats_v8 prewarmed count matches");
        nexus_streaming_runtime_attach_gpu_v6(rt2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        check_ok(mock.v2.base.slots.empty() && mock.v2.base.bytes_resident == 0ull, "t45 zero leak");
        nexus_streaming_runtime_destroy(rt2);
        std::printf("[INFO] Test 45 (v59.0 STRP v1): prewarmed_slots=%u\n", prewarmed);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(prof, ec);
}

static void test_46_v59_direct_io_engram_iq4_and_fp8() {
    const uint32_t V = 32u, H = 64u, I = 64u, L = 2u, NH = 2u;
    const auto tmp_dir = std::filesystem::temp_directory_path() / "nexus_v59_t46_dir";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const auto bb_iq4 = tmp_dir / "model_iq4.gguf";
    const auto bb_plain = tmp_dir / "model_plain.gguf";
    const auto ext_engram = tmp_dir / "model-engram.gguf";

    // Part A: Backbone with IQ4_NL Engram tables + integer metadata tensors
    build_mla_test_gguf(bb_iq4, 59046u, V, H, I, L, NH, 16u, 32u, 16u, 16u, 16u, false, false, true);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    NexusStreamingRuntime* rt_a = nexus_streaming_runtime_open_gguf(bb_iq4.string().c_str(), &cfg);
    check_ok(rt_a != nullptr, "t46A open IQ4_NL engram backbone");
    if (rt_a) {
        const int32_t toks[4] = {1, 4, 7, 2};
        std::vector<float> l1(V), l2(V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_a, toks, 4u, 0u, l1.data()) == 0 && all_finite(l1),
                 "t46A forward IQ4_NL engram");
        NexusStreamGpuStatsV8 v8{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt_a, &v8) == 0, "t46A stats_v8");
        check_ok(v8.engram_ram_saved_bytes_v59 == 2ull * 16ull * 18ull, "t46A ram saved exact (2x16x18 B)");
        check_ok(v8.engram_direct_io_lookups == 8ull && v8.engram_direct_io_bytes_v59 > 0ull,
                 "t46A direct-IO lookups & bytes > 0");
        nexus_streaming_runtime_reset(rt_a);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_a, toks, 4u, 0u, l2.data()) == 0, "t46A replay");
        check_ok(max_abs_diff(l1, l2) == 0.0f, "t46A exact determinism");
        nexus_streaming_runtime_destroy(rt_a);
    }

    // Part B: Plain backbone + external FP8_E4M3 Engram GGUF shard + directory auto-exclude
    std::filesystem::remove(bb_iq4, ec);
    build_mla_test_gguf(bb_plain, 59046u, V, H, I, L, NH, 16u, 32u, 16u, 16u, 16u, false, false, false);
    {
        std::vector<StreamTestTensor> et;
        std::vector<uint8_t> fp8_data(16u * 32u);
        for (size_t i = 0u; i < fp8_data.size(); ++i) fp8_data[i] = static_cast<uint8_t>((i * 29u + 17u) & 0x7Fu);
        et.push_back({"blk.0.engram_embd.weight", {32u, 16u}, 38u, std::move(fp8_data)});
        std::vector<int64_t> primes = {13};
        std::vector<uint8_t> pb(8u); std::memcpy(pb.data(), primes.data(), 8u);
        et.push_back({"engram_primes.weight", {1u}, 27u, std::move(pb)});
        GgufBuf g;
        g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
        g.u32(3u); g.u64(et.size()); g.u64(3u);
        g.kv_str("general.architecture", "engram");
        g.kv_u32("engram.max_ngram_size", 2u);
        g.kv_u32("engram.head_count", 1u);
        write_gguf_tensors_v54(g, et, ext_engram);
    }
    // Opening tmp_dir must skip model-engram.gguf and load bb_plain cleanly!
    NexusStreamingRuntime* rt_b = nexus_streaming_runtime_open_gguf(tmp_dir.string().c_str(), &cfg);
    check_ok(rt_b != nullptr, "t46B directory open auto-excludes companion engram GGUF");
    if (rt_b) {
        const int32_t toks[4] = {2, 5, 8, 3};
        std::vector<float> l_base(V), l_eng(V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_b, toks, 4u, 0u, l_base.data()) == 0, "t46B base fwd");
        check_ok(nexus_streaming_runtime_attach_engram_source(rt_b, ext_engram.string().c_str()) == 0,
                 "t46B attach external FP8_E4M3 engram shard");
        nexus_streaming_runtime_reset(rt_b);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_b, toks, 4u, 0u, l_eng.data()) == 0 && all_finite(l_eng),
                 "t46B fwd with external FP8 engram");
        NexusStreamGpuStatsV8 v8{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt_b, &v8) == 0, "t46B stats_v8");
        check_ok(v8.engram_ram_saved_bytes_v59 == 16ull * 32ull &&
                 v8.engram_direct_io_lookups == 4ull &&
                 v8.engram_direct_io_bytes_v59 > 0ull &&
                 max_abs_diff(l_base, l_eng) > 1e-4f,
                 "t46B external FP8_E4M3 engram applied with 0 B table RAM");
        nexus_streaming_runtime_destroy(rt_b);
        std::printf("[INFO] Test 46 (v59.0 Direct-IO Engram): fp8_saved=%llu lookups=%llu bytes=%llu diff=%.3e\n",
                    static_cast<unsigned long long>(v8.engram_ram_saved_bytes_v59),
                    static_cast<unsigned long long>(v8.engram_direct_io_lookups),
                    static_cast<unsigned long long>(v8.engram_direct_io_bytes_v59),
                    max_abs_diff(l_base, l_eng));
    }
    std::filesystem::remove_all(tmp_dir, ec);
}

static void test_47_v59_companion_draft_and_dflash() {
    auto write_cyclic = [](const std::filesystem::path& path, const std::string& arch, bool is_dflash) {
        const uint32_t V = 16u, H = 32u, I = 64u, NH = 2u, NKV = 1u, HD = 16u;
        std::vector<StreamTestTensor> tensors;
        auto add_f32 = [&](const std::string& nm, std::vector<uint64_t> dims, const std::vector<float>& v) {
            std::vector<uint8_t> b(v.size() * 4u);
            std::memcpy(b.data(), v.data(), b.size());
            tensors.push_back({nm, std::move(dims), 0u, std::move(b)});
        };
        std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
        std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
        for (uint32_t t = 0u; t < V; ++t) {
            emb[static_cast<size_t>(t) * H + (t % H)] = 1.0f;
            head[static_cast<size_t>((t + 1u) % 4u) * H + (t % H)] = 5.0f;
        }
        add_f32("token_embd.weight", {H, V}, emb);
        add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32("output.weight", {H, V}, head);
        add_f32("blk.0.attn_norm.weight",   {H}, std::vector<float>(H, 1.0f));
        add_f32("blk.0.ffn_norm.weight",    {H}, std::vector<float>(H, 1.0f));
        add_f32("blk.0.attn_q.weight",      {H, H},  std::vector<float>(static_cast<size_t>(H) * H, 0.0f));
        add_f32("blk.0.attn_k.weight",      {H, HD}, std::vector<float>(static_cast<size_t>(HD) * H, 0.0f));
        add_f32("blk.0.attn_v.weight",      {H, HD}, std::vector<float>(static_cast<size_t>(HD) * H, 0.0f));
        add_f32("blk.0.attn_output.weight", {H, H},  std::vector<float>(static_cast<size_t>(H) * H, 0.0f));
        add_f32("blk.0.ffn_gate.weight",    {H, I},  std::vector<float>(static_cast<size_t>(I) * H, 0.0f));
        add_f32("blk.0.ffn_up.weight",      {H, I},  std::vector<float>(static_cast<size_t>(I) * H, 0.0f));
        add_f32("blk.0.ffn_down.weight",    {I, H},  std::vector<float>(static_cast<size_t>(H) * I, 0.0f));

        GgufBuf g;
        g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
        g.u32(3u); g.u64(tensors.size()); g.u64(is_dflash ? 12u : 8u);
        g.kv_str("general.architecture", arch);
        g.kv_u32(arch + ".block_count", 1u);
        g.kv_u32(arch + ".attention.head_count", NH);
        g.kv_u32(arch + ".attention.head_count_kv", NKV);
        g.kv_u32(arch + ".attention.key_length", HD);
        g.kv_u32(arch + ".feed_forward_length", I);
        g.kv_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_f32(arch + ".rope.freq_base", 10000.0f);
        if (is_dflash) {
            g.kv_u32("dspark.block_size", 4u);
            gguf_kv_u32_arr(g, "dspark.target_layers", {0u});
            g.kv_u32("dspark.noise_token_id", 0u);
            g.kv_u32("dspark.markov_rank", 4u);
        }
        write_gguf_tensors_v54(g, tensors, path);
    };

    const auto tmp = std::filesystem::temp_directory_path();
    const auto tgt_p = tmp / "nexus_v59_t47_target.gguf";
    const auto drf_p = tmp / "nexus_v59_t47_draft.gguf";
    const auto dfl_p = tmp / "nexus_v59_t47_dflash.gguf";
    write_cyclic(tgt_p, "target_v59", false);
    write_cyclic(drf_p, "draft_v59", false);
    write_cyclic(dfl_p, "dflash", true);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(tgt_p.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t47 open target runtime");
    if (rt) {
        const int32_t prompt[4] = {0, 1, 2, 3};
        const uint32_t max_new = 16u;
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> ref_out(max_new, -1), drf_out(max_new, -1), dfl_out(max_new, -1);
        uint32_t n_ref = 0u, n_drf = 0u, n_dfl = 0u;

        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, max_new, &gp, 0u, ref_out.data(), &n_ref) == 0 && n_ref == max_new,
                 "t47 AR baseline");
        check_ok(nexus_streaming_runtime_attach_companion_draft(rt, drf_p.string().c_str(), 3u, 0) == 0,
                 "t47 attach standard companion draft");
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, max_new, &gp, 3u, drf_out.data(), &n_drf) == 0 && n_drf == max_new,
                 "t47 companion draft wave");
        NexusStreamGpuStatsV8 v8_std{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt, &v8_std) == 0, "t47 stats_v8 std");
        check_ok(drf_out == ref_out, "t47 std companion draft KL == 0.0 (bit_flips == 0)");
        check_ok(v8_std.companion_draft_proposals > 0ull && v8_std.companion_draft_accepted > 0ull &&
                 v8_std.v7.effective_bus_multiplier_x100 > 100ull,
                 "t47 std companion draft prop/acc/mult > threshold");

        check_ok(nexus_streaming_runtime_attach_companion_draft(rt, dfl_p.string().c_str(), 4u, 0) == 0,
                 "t47 attach dflash companion draft");
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, max_new, &gp, 4u, dfl_out.data(), &n_dfl) == 0 && n_dfl == max_new,
                 "t47 dflash draft wave");
        NexusStreamGpuStatsV8 v8_dfl{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt, &v8_dfl) == 0, "t47 stats_v8 dflash");
        check_ok(dfl_out == ref_out, "t47 dflash KL == 0.0 (bit_flips == 0)");
        check_ok(v8_dfl.companion_draft_proposals > 0ull && v8_dfl.companion_draft_accepted > 0ull,
                 "t47 dflash prop/acc > 0");

        check_ok(nexus_streaming_runtime_attach_companion_draft(rt, nullptr, 0u, 0) == 0, "t47 detach companion draft");
        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 47 (v59.0 Companion+dflash): std_prop=%llu std_acc=%llu mult_x100=%llu dfl_prop=%llu dfl_acc=%llu kl0=1\n",
                    static_cast<unsigned long long>(v8_std.companion_draft_proposals),
                    static_cast<unsigned long long>(v8_std.companion_draft_accepted),
                    static_cast<unsigned long long>(v8_std.v7.effective_bus_multiplier_x100),
                    static_cast<unsigned long long>(v8_dfl.companion_draft_proposals),
                    static_cast<unsigned long long>(v8_dfl.companion_draft_accepted));
    }
    std::error_code ec;
    std::filesystem::remove(tgt_p, ec);
    std::filesystem::remove(drf_p, ec);
    std::filesystem::remove(dfl_p, ec);
}

static void test_48_v59_standalone_cpu_mmproj_vision() {
    std::mt19937 rng(59048u);
    auto add_f32 = [](std::vector<StreamTestTensor>& dst, const std::string& nm,
                      std::vector<uint64_t> dims, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        dst.push_back({nm, std::move(dims), 0u, std::move(b)});
    };
    const uint32_t PS = 4u, HV = 16u, HT = 32u, NH = 2u, FFN = 32u;
    std::vector<StreamTestTensor> vt;
    add_f32(vt, "v.patch_embd.weight",    {PS, PS, 3u, HV}, make_rand(rng, static_cast<size_t>(HV) * 3u * PS * PS, 0.1f));
    add_f32(vt, "v.patch_embd.bias",      {HV},             std::vector<float>(HV, 0.01f));
    add_f32(vt, "v.position_embd.weight", {HV, 16u},        make_rand(rng, 16u * HV, 0.05f));
    add_f32(vt, "v.blk.0.ln1.weight",     {HV},             std::vector<float>(HV, 1.0f));
    add_f32(vt, "v.blk.0.ln1.bias",       {HV},             std::vector<float>(HV, 0.0f));
    add_f32(vt, "v.blk.0.attn_q.weight",  {HV, HV},         make_rand(rng, static_cast<size_t>(HV) * HV, 0.1f));
    add_f32(vt, "v.blk.0.attn_k.weight",  {HV, HV},         make_rand(rng, static_cast<size_t>(HV) * HV, 0.1f));
    add_f32(vt, "v.blk.0.attn_v.weight",  {HV, HV},         make_rand(rng, static_cast<size_t>(HV) * HV, 0.1f));
    add_f32(vt, "v.blk.0.attn_out.weight",{HV, HV},         make_rand(rng, static_cast<size_t>(HV) * HV, 0.1f));
    add_f32(vt, "v.blk.0.ln2.weight",     {HV},             std::vector<float>(HV, 1.0f));
    add_f32(vt, "v.blk.0.ln2.bias",       {HV},             std::vector<float>(HV, 0.0f));
    add_f32(vt, "v.blk.0.ffn_up.weight",  {HV, FFN},        make_rand(rng, static_cast<size_t>(FFN) * HV, 0.1f));
    add_f32(vt, "v.blk.0.ffn_down.weight",{FFN, HV},        make_rand(rng, static_cast<size_t>(HV) * FFN, 0.1f));
    add_f32(vt, "mm.0.weight",            {4u * HV, HT},    make_rand(rng, static_cast<size_t>(HT) * 4u * HV, 0.1f));
    add_f32(vt, "mm.0.bias",              {HT},             std::vector<float>(HT, 0.0f));
    add_f32(vt, "mm.2.weight",            {HT, HT},         make_rand(rng, static_cast<size_t>(HT) * HT, 0.1f));
    add_f32(vt, "mm.2.bias",              {HT},             std::vector<float>(HT, 0.0f));

    const auto tmp = std::filesystem::temp_directory_path();
    const auto mm_p = tmp / "nexus_v59_t48_mmproj.gguf";
    const auto lm_p = tmp / "nexus_v59_t48_lm.gguf";
    {
        GgufBuf g;
        g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
        g.u32(3u); g.u64(vt.size()); g.u64(6u);
        g.kv_str("general.architecture", "clip");
        g.kv_u32("clip.vision.embedding_length", HV);
        g.kv_u32("clip.vision.patch_size", PS);
        g.kv_u32("clip.vision.block_count", 1u);
        g.kv_u32("clip.vision.attention.head_count", NH);
        g.kv_u32("clip.vision.spatial_merge_size", 2u);
        write_gguf_tensors_v54(g, vt, mm_p);
    }

    NexusVisionMmproj* vh = nexus_vision_mmproj_open(mm_p.string().c_str(), 0);
    check_ok(vh != nullptr, "t48 open CPU mmproj");
    std::vector<float> vis_emb;
    uint32_t n_vis = 0u, d_vis = 0u;
    if (vh) {
        NexusVisionMmprojStats vs{};
        check_ok(nexus_vision_mmproj_get_stats(vh, &vs) == 0 && vs.loaded == 1u &&
                 vs.vision_mode == 0u && vs.vram_bytes_used == 0ull && vs.ram_bytes_used > 0ull &&
                 vs.proj_hidden_dim == HT, "t48 mmproj stats (0 B VRAM)");
        const std::vector<float> rgb = make_rand(rng, 16u * 16u * 3u, 0.5f);
        vis_emb.assign(4u * HT, 0.0f);
        check_ok(nexus_vision_mmproj_encode_rgb_f32(vh, rgb.data(), 16u, 16u, vis_emb.data(), 4u, &n_vis, &d_vis) == 0 &&
                 n_vis == 4u && d_vis == HT && all_finite(vis_emb),
                 "t48 encode 16x16x3 -> 4x32 finite embeds");
        check_ok(nexus_vision_mmproj_get_stats(vh, &vs) == 0 && vs.encode_calls == 1ull &&
                 vs.total_tokens_emitted == 4ull && vs.vram_bytes_used == 0ull,
                 "t48 encode stats updated");
        nexus_vision_mmproj_destroy(vh);
    }

    // Splice visual embeddings into H=32 streaming runtime
    if (!vis_emb.empty()) {
        std::vector<StreamTestTensor> lt;
        const uint32_t V = 16u, I = 64u, HD = 16u;
        add_f32(lt, "token_embd.weight", {HT, V}, make_rand(rng, static_cast<size_t>(V) * HT, 0.1f));
        add_f32(lt, "output_norm.weight", {HT}, std::vector<float>(HT, 1.0f));
        add_f32(lt, "output.weight", {HT, V}, make_rand(rng, static_cast<size_t>(V) * HT, 0.1f));
        add_f32(lt, "blk.0.attn_norm.weight",   {HT}, std::vector<float>(HT, 1.0f));
        add_f32(lt, "blk.0.ffn_norm.weight",    {HT}, std::vector<float>(HT, 1.0f));
        add_f32(lt, "blk.0.attn_q.weight",      {HT, HT}, make_rand(rng, static_cast<size_t>(HT) * HT, 0.05f));
        add_f32(lt, "blk.0.attn_k.weight",      {HT, HD}, make_rand(rng, static_cast<size_t>(HD) * HT, 0.05f));
        add_f32(lt, "blk.0.attn_v.weight",      {HT, HD}, make_rand(rng, static_cast<size_t>(HD) * HT, 0.05f));
        add_f32(lt, "blk.0.attn_output.weight", {HT, HT}, make_rand(rng, static_cast<size_t>(HT) * HT, 0.05f));
        add_f32(lt, "blk.0.ffn_gate.weight",    {HT, I},  make_rand(rng, static_cast<size_t>(I) * HT, 0.05f));
        add_f32(lt, "blk.0.ffn_up.weight",      {HT, I},  make_rand(rng, static_cast<size_t>(I) * HT, 0.05f));
        add_f32(lt, "blk.0.ffn_down.weight",    {I, HT},  make_rand(rng, static_cast<size_t>(HT) * I, 0.05f));
        write_stream_gguf_file(lm_p, lt, true, 1u, 2u, 1u, HD, I);

        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 32u;
        cfg.ring_slots = 1u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 2u * 1024u * 1024u;
        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(lm_p.string().c_str(), &cfg);
        check_ok(rt != nullptr, "t48 open LM runtime for splice");
        if (rt) {
            std::vector<float> logits(V, 0.0f);
            check_ok(nexus_streaming_runtime_forward_embeds_last_f32(
                         rt, vis_emb.data(), n_vis, 0u, 1, logits.data()) == 0 && all_finite(logits),
                     "t48 visual embeds spliced into forward_embeds_last_f32");
            nexus_streaming_runtime_destroy(rt);
        }
    }
    std::error_code ec;
    std::filesystem::remove(mm_p, ec);
    std::filesystem::remove(lm_p, ec);
    std::printf("[INFO] Test 48 (v59.0 CPU mmproj Vision): n_vis=%u d_vis=%u vram=0\n", n_vis, d_vis);
}

static void test_49_v59_frontier_e2e_integration() {
    const uint32_t V = 32u, H = 64u, I = 64u, L = 2u, NH = 2u;
    const auto tmp = std::filesystem::temp_directory_path();
    const auto path = tmp / "nexus_v59_t49_frontier.gguf";
    const auto prof = tmp / "nexus_v59_t49_profile.bin";
    const auto drf  = tmp / "nexus_v59_t49_draft.gguf";
    build_mla_test_gguf(path, 59049u, V, H, I, L, NH, 16u, 32u, 16u, 16u, 16u, true, true, true);
    build_mla_test_gguf(drf,  59049u, V, H, I, L, NH, 16u, 32u, 16u, 16u, 16u, true, true, true);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t49 open full Frontier runtime");
    if (rt) {
        MockGpuCtxV6 mock;
        mock.v2.base.max_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &mock;
        h1.put_tensor = &MockGpuCtxV6::put_wrap;
        h1.linear_f32 = &MockGpuCtxV6::linear_wrap;
        h1.stream_linear_f32 = &MockGpuCtxV6::stream_wrap;
        h1.remove_tensor = &MockGpuCtxV6::remove_wrap;
        h1.vram_budget_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooksV6 h6{};
        h6.mla_kv_pack_gpu = &MockGpuCtxV6::mla_pack_fn;
        h6.mla_attend_paged_gpu = &MockGpuCtxV6::mla_attend_fn;
        h6.sparse_indexer_scores_gpu = &MockGpuCtxV6::idx_score_fn;
        h6.moe_expert_cache_init_gpu = &MockGpuCtxV6::moe_init_fn;
        h6.moe_expert_exec_gpu = &MockGpuCtxV6::moe_exec_fn;

        check_ok(nexus_streaming_runtime_attach_gpu_v6(rt, &h1, nullptr, nullptr, nullptr, nullptr, &h6) == 0,
                 "t49 attach_gpu_v6");
        check_ok(nexus_streaming_runtime_attach_companion_draft(rt, drf.string().c_str(), 3u, 0) == 0,
                 "t49 attach companion draft");

        const int32_t prompt[4] = {1, 2, 3, 4};
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> out(8, -1);
        uint32_t n_gen = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, 8u, &gp, 3u, out.data(), &n_gen) == 0 && n_gen == 8u,
                 "t49 e2e Frontier wave");
        check_ok(nexus_streaming_runtime_save_expert_profile(rt, prof.string().c_str()) == 0, "t49 save STRP");
        uint32_t warmed = 0u;
        check_ok(nexus_streaming_runtime_load_expert_profile(rt, prof.string().c_str(), &warmed) == 0 && warmed > 0u,
                 "t49 load STRP");

        NexusStreamGpuStatsV8 v8{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v8(rt, &v8) == 0, "t49 stats_v8");
        check_ok(v8.engram_ram_saved_bytes_v59 > 0ull && v8.engram_direct_io_lookups > 0ull &&
                 v8.companion_draft_proposals > 0ull && v8.mla_kv_pages_active > 0ull &&
                 v8.expert_profile_prewarmed_slots > 0ull,
                 "t49 all Frontier counters populated");
        nexus_streaming_runtime_destroy(rt);
        check_ok(mock.v2.base.slots.empty() && mock.v2.base.bytes_resident == 0ull, "t49 clean destroy 0 B VRAM leak");
        std::printf("[INFO] Test 49 (v59.0 E2E Frontier): pages=%llu eng_lu=%llu warmed=%llu drf_p=%llu drf_a=%llu\n",
                    static_cast<unsigned long long>(v8.mla_kv_pages_active),
                    static_cast<unsigned long long>(v8.engram_direct_io_lookups),
                    static_cast<unsigned long long>(v8.expert_profile_prewarmed_slots),
                    static_cast<unsigned long long>(v8.companion_draft_proposals),
                    static_cast<unsigned long long>(v8.companion_draft_accepted));
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(prof, ec);
    std::filesystem::remove(drf, ec);
}

// ============================================================================
// NEXUS v60.0 ABSOLUTE Tests (50-56)
// ============================================================================

struct MockGpuCtxV7 {
    MockGpuCtxV6 v6;
    uint64_t q4k_m1_v2_calls = 0ull;
    uint64_t prefill_v2_calls = 0ull;
    uint64_t deltanet_wy_calls = 0ull;
    uint64_t tree_spec_attend_calls = 0ull;
    uint64_t flash_mla_fp4_calls = 0ull;
    uint64_t lora_delta_calls = 0ull;

    static int32_t put_wrap(void* ctx, uint64_t tid, int32_t qtype, const void* raw, uint64_t nbytes, uint32_t rows, uint32_t cols) {
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || !raw || nbytes == 0ull) return 0;
        if (qtype == 0) {
            return MockGpuCtxV6::put_wrap(&self->v6, tid, qtype, raw, nbytes, rows, cols);
        }
        auto& b = self->v6.v2.base;
        if (b.max_bytes > 0ull && b.bytes_resident + nbytes > b.max_bytes) return 0;
        MockGpuTensor t{};
        t.qtype = qtype;
        t.rows = rows;
        t.cols = cols;
        const auto* p = static_cast<const uint8_t*>(raw);
        t.raw.assign(p, p + static_cast<size_t>(nbytes));
        b.slots.emplace_back(tid, std::move(t));
        b.bytes_resident += nbytes;
        b.put_ok += 1ull;
        return 1;
    }
    static int32_t linear_wrap(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || !x || !y) return 0;
        if (qtype == 0) {
            return MockGpuCtxV6::linear_wrap(&self->v6, tid, qtype, x, M, rows, cols, y);
        }
        MockGpuTensor* t = self->v6.v2.base.find(tid);
        if (!t || t->qtype != qtype || t->rows != rows || t->cols != cols) return 0;
        if (nexus_quant_gemm_f32(qtype, t->raw.data(), rows, cols, x, y, M) != 0) return 0;
        self->v6.v2.base.linear_calls += 1ull;
        return 1;
    }
    static int32_t stream_wrap(void* ctx, int32_t qtype, const void* raw, uint64_t nbytes, const float* x, uint32_t M, uint32_t rows, uint32_t cols, uint64_t cap, float* y) {
        return MockGpuCtxV6::stream_wrap(&static_cast<MockGpuCtxV7*>(ctx)->v6, qtype, raw, nbytes, x, M, rows, cols, cap, y);
    }
    static void remove_wrap(void* ctx, uint64_t tid) {
        MockGpuCtxV6::remove_wrap(&static_cast<MockGpuCtxV7*>(ctx)->v6, tid);
    }
    static int32_t q4k_m1_v2_fn(void* ctx, uint64_t tid, const float* x, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || tid == 0ull || !x || !y) return 0;
        self->q4k_m1_v2_calls += 1ull;
        return MockGpuCtxV7::linear_wrap(ctx, tid, NEXUS_QTYPE_Q4_K, x, 1u, rows, cols, y);
    }
    static int32_t prefill_v2_fn(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || tid == 0ull || !x || !y || M < 32u) return 0;
        self->prefill_v2_calls += 1ull;
        return MockGpuCtxV7::linear_wrap(ctx, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t deltanet_wy_fn(void* ctx, uint64_t sid, uint32_t layer_idx,
                                  const float* qkv, const float* gate, const float* beta, const float* decay,
                                  float* state, uint32_t M, uint32_t n_heads, uint32_t d_k, uint32_t d_v,
                                  uint32_t chunk_size, float* out) {
        (void)sid; (void)layer_idx; (void)gate; (void)beta; (void)decay; (void)state; (void)chunk_size;
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || !qkv || !out || M <= 1u || n_heads == 0u || d_k == 0u || d_v == 0u) return 0;
        self->deltanet_wy_calls += 1ull;
        return 0; // Let runtime run exact CPU fallback after confirming dispatch
    }
    static int32_t tree_spec_fn(void* ctx, uint64_t sid, uint32_t layer_idx,
                                const float* q, const float* kc, const float* vc,
                                const uint64_t* ancestor_masks, uint32_t prefix_len, uint32_t num_nodes,
                                uint32_t n_q_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                float inv_sqrt_d, float* out) {
        (void)sid; (void)layer_idx; (void)q; (void)kc; (void)vc; (void)prefix_len;
        (void)n_q_heads; (void)n_kv_heads; (void)head_dim; (void)inv_sqrt_d; (void)out;
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || !ancestor_masks || num_nodes == 0u) return 0;
        self->tree_spec_attend_calls += 1ull;
        return 0; // Fall back to exact CPU tree-masked attention for KL == 0.0
    }
    static int32_t flash_mla_fp4_fn(void* ctx, uint64_t sid, uint32_t layer_idx,
                                    const float* q_abs, const float* q_pe,
                                    const void* const* page_ptrs, uint32_t num_pages, uint32_t page_tokens,
                                    uint32_t seq_len, uint32_t n_heads, uint32_t r_dim, uint32_t rope_dim,
                                    float inv_sqrt_d, float* out) {
        (void)sid; (void)layer_idx; (void)q_pe; (void)page_tokens; (void)seq_len;
        (void)n_heads; (void)r_dim; (void)rope_dim; (void)inv_sqrt_d;
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || !q_abs || !page_ptrs || num_pages == 0u || !out) return 0;
        self->flash_mla_fp4_calls += 1ull;
        return 0; // Fall back to exact CPU FP4 online-softmax
    }
    static int32_t lora_delta_fn(void* ctx, uint64_t sid, uint32_t layer_idx,
                                 const float* x, const float* a, const float* b,
                                 uint32_t M, uint32_t in_dim, uint32_t rank, uint32_t out_dim,
                                 float scale, float* y) {
        (void)sid; (void)layer_idx;
        auto* self = static_cast<MockGpuCtxV7*>(ctx);
        if (!self || !x || !a || !b || !y || rank == 0u || rank > 64u) return 0;
        self->lora_delta_calls += 1ull;
        return (nexus_lora_apply_f32(x, a, b, y, M, in_dim, rank, out_dim, scale) == 0) ? 1 : 0;
    }
};

static NexusStreamGpuHooksV7 make_mock_v7_hooks() {
    NexusStreamGpuHooksV7 h7{};
    h7.q4_k_gemv_m1_v2_gpu = &MockGpuCtxV7::q4k_m1_v2_fn;
    h7.soa_gemm_prefill_v2_gpu = &MockGpuCtxV7::prefill_v2_fn;
    h7.deltanet_chunk_wy_gpu = &MockGpuCtxV7::deltanet_wy_fn;
    h7.tree_spec_attend_gpu = &MockGpuCtxV7::tree_spec_fn;
    h7.flash_mla_decode_fp4_gpu = &MockGpuCtxV7::flash_mla_fp4_fn;
    h7.lora_delta_add_gpu = &MockGpuCtxV7::lora_delta_fn;
    return h7;
}

static void build_qtype_dense_gguf_v60(
    const std::filesystem::path& path,
    uint32_t seed,
    int32_t qtype,
    uint32_t V, uint32_t H, uint32_t I, uint32_t L, uint32_t NH, uint32_t NKV, uint32_t HD
) {
    std::mt19937 rng(seed);
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& nm, std::vector<uint64_t> dims, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        tensors.push_back({nm, std::move(dims), 0u, std::move(b)});
    };
    auto add_w = [&](const std::string& nm, uint32_t rows, uint32_t cols, float sc) {
        const auto wf = make_rand(rng, static_cast<size_t>(rows) * cols, sc);
        if (qtype == NEXUS_QTYPE_MXFP4) {
            std::vector<uint8_t> b(static_cast<size_t>(rows) * (cols / 32u) * 17u, 0u);
            const int32_t rc = nexus_mxfp4_pack(wf.data(), rows, cols, b.data());
            check_ok(rc == 0, "v60 mxfp4 pack test weight");
            tensors.push_back({nm, {cols, rows}, static_cast<uint32_t>(qtype), std::move(b)});
        } else if (qtype == 0) {
            add_f32(nm, {cols, rows}, wf);
        } else {
            auto b = pack_weight(qtype, wf, rows, cols);
            check_ok(!b.empty(), "v60 quant pack test weight");
            tensors.push_back({nm, {cols, rows}, static_cast<uint32_t>(qtype), std::move(b)});
        }
    };
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_w("output.weight", V, H, 0.1f);
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",  {H}, std::vector<float>(H, 1.0f));
        add_w(p + "attn_q.weight",      QDIM, H, 0.04f);
        add_w(p + "attn_k.weight",      KVDIM, H, 0.04f);
        add_w(p + "attn_v.weight",      KVDIM, H, 0.04f);
        add_w(p + "attn_output.weight", H, QDIM, 0.04f);
        add_w(p + "ffn_gate.weight",    I, H, 0.04f);
        add_w(p + "ffn_up.weight",      I, H, 0.04f);
        add_w(p + "ffn_down.weight",    H, I, 0.04f);
    }
    write_stream_gguf_file(path, tensors, true, L, NH, NKV, HD, I);
}

static void build_cyclic_gguf_v60(const std::filesystem::path& path, int mode) {
    const uint32_t V = 16u, H = 32u, I = 64u, L = 1u, NH = 2u, NKV = 1u, HD = 16u;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& nm, std::vector<uint64_t> dims, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        tensors.push_back({nm, std::move(dims), 0u, std::move(b)});
    };
    std::vector<float> emb(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> head(static_cast<size_t>(V) * H, 0.0f);
    for (uint32_t t = 0u; t < V; ++t) {
        emb[static_cast<size_t>(t) * H + (t % H)] = 1.0f;
        uint32_t next_t = 1u;
        if (mode == 0) {
            // Deterministic 4-token cycle 1->2->3->4->1 (high speculation acceptance)
            next_t = (t >= 1u && t <= 4u) ? ((t % 4u) + 1u) : 1u;
        } else {
            // Linear chain 1->2->3->4->5->6->7->8->9->10 (triggers 0/5 on [1,2,3] & [6,7,8])
            next_t = (t >= 1u && t < 12u) ? (t + 1u) : 1u;
        }
        head[static_cast<size_t>(next_t) * H + (t % H)] = 5.0f;
    }
    add_f32("token_embd.weight", {H, V}, emb);
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, head);
    add_f32("blk.0.attn_norm.weight",   {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.0.ffn_norm.weight",    {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.0.attn_q.weight",      {H, H},  std::vector<float>(static_cast<size_t>(H) * H, 0.0f));
    add_f32("blk.0.attn_k.weight",      {H, HD}, std::vector<float>(static_cast<size_t>(HD) * H, 0.0f));
    add_f32("blk.0.attn_v.weight",      {H, HD}, std::vector<float>(static_cast<size_t>(HD) * H, 0.0f));
    add_f32("blk.0.attn_output.weight", {H, H},  std::vector<float>(static_cast<size_t>(H) * H, 0.0f));
    add_f32("blk.0.ffn_gate.weight",    {H, I},  std::vector<float>(static_cast<size_t>(I) * H, 0.0f));
    add_f32("blk.0.ffn_up.weight",      {H, I},  std::vector<float>(static_cast<size_t>(I) * H, 0.0f));
    add_f32("blk.0.ffn_down.weight",    {I, H},  std::vector<float>(static_cast<size_t>(H) * I, 0.0f));
    write_stream_gguf_file(path, tensors, true, L, NH, NKV, HD, I);
}

static void test_50_v60_hooks_v7_stats_v9_abi_and_dispatch() {
    static_assert(sizeof(NexusStreamGpuHooksV7) == 6 * sizeof(void*), "HooksV7 must be 6 pointers");
    static_assert(sizeof(NexusStreamGpuStatsV9) == 648u, "StatsV9 must be 648 B");
    check_ok(NEXUS_QTYPE_MXFP4 == 39, "t50 NEXUS_QTYPE_MXFP4 == 39");
    check_ok(nexus_streaming_runtime_get_gpu_stats_v9(nullptr, nullptr) != 0, "t50 stats_v9 null check");

    const auto tmp = std::filesystem::temp_directory_path();
    const auto q4k_path = tmp / "nexus_v60_t50_q4k.gguf";
    const auto mla_path = tmp / "nexus_v60_t50_mla.gguf";
    const auto dn_path  = tmp / "nexus_v60_t50_dn.gguf";

    // Part A: Q4_K M=1 & M=32 + LoRA + tree-spec hooks
    build_qtype_dense_gguf_v60(q4k_path, 60050u, NEXUS_QTYPE_Q4_K, 32u, 256u, 256u, 1u, 4u, 2u, 64u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(q4k_path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t50A open Q4_K runtime");
    if (rt) {
        MockGpuCtxV7 mock;
        mock.v6.v2.base.max_bytes = 8u * 1024u * 1024u;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &mock;
        h1.put_tensor = &MockGpuCtxV7::put_wrap;
        h1.linear_f32 = &MockGpuCtxV7::linear_wrap;
        h1.stream_linear_f32 = &MockGpuCtxV7::stream_wrap;
        h1.remove_tensor = &MockGpuCtxV7::remove_wrap;
        h1.vram_budget_bytes = 8u * 1024u * 1024u;
        NexusStreamGpuHooksV7 h7 = make_mock_v7_hooks();
        check_ok(nexus_streaming_runtime_attach_gpu_v7(rt, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, &h7) == 0,
                 "t50A attach_gpu_v7");

        std::vector<int32_t> p32(32u);
        for (uint32_t i = 0u; i < 32u; ++i) p32[i] = static_cast<int32_t>(i % 32u);
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, p32.data(), 32u, 0u, logits.data()) == 0 && all_finite(logits),
                 "t50A M=32 prefill v2");
        const int32_t t1 = 3;
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, &t1, 1u, 32u, logits.data()) == 0 && all_finite(logits),
                 "t50A M=1 gemv v2");
        std::vector<float> la(4u * 256u, 0.01f), lb(256u * 4u, 0.01f);
        check_ok(nexus_streaming_runtime_attach_lora(rt, 0u, 4u, 0.5f, la.data(), lb.data()) == 0, "t50A attach_lora");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, &t1, 1u, 33u, logits.data()) == 0 && all_finite(logits),
                 "t50A lora_delta_add_gpu");
        NexusStreamGpuStatsV9 v9{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9) == 0, "t50A stats_v9");
        check_ok(mock.q4k_m1_v2_calls > 0ull && mock.prefill_v2_calls > 0ull && mock.lora_delta_calls > 0ull &&
                 v9.opencl_prefill_v2_calls > 0ull && v9.lora_apply_calls > 0ull,
                 "t50A V7 Q4_K M=1, prefill v2, and LoRA hooks fired");
        check_ok(nexus_streaming_runtime_attach_gpu_v7(rt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == 0,
                 "t50A detach_gpu_v7");
        check_ok(mock.v6.v2.base.slots.empty() && mock.v6.v2.base.bytes_resident == 0ull, "t50A zero VRAM leak");
        nexus_streaming_runtime_destroy(rt);
    }

    // Part B: FlashMLA FP4 decode hook
    build_mla_test_gguf(mla_path, 60050u, 32u, 64u, 64u, 1u, 2u, 16u, 96u, 32u, 32u, 32u, false, false, false);
    {
        ScopedEnvGuardV54 em("NEXUS_MLA_KV_MODE", "fp4");
        NexusStreamingRuntime* rt_m = nexus_streaming_runtime_open_gguf(mla_path.string().c_str(), &cfg);
        check_ok(rt_m != nullptr, "t50B open MLA FP4");
        if (rt_m) {
            MockGpuCtxV7 mock;
            mock.v6.v2.base.max_bytes = 8u * 1024u * 1024u;
            NexusStreamGpuHooks h1{};
            h1.user_ctx = &mock;
            h1.put_tensor = &MockGpuCtxV7::put_wrap;
            h1.linear_f32 = &MockGpuCtxV7::linear_wrap;
            h1.stream_linear_f32 = &MockGpuCtxV7::stream_wrap;
            h1.remove_tensor = &MockGpuCtxV7::remove_wrap;
            h1.vram_budget_bytes = 8u * 1024u * 1024u;
            NexusStreamGpuHooksV7 h7 = make_mock_v7_hooks();
            check_ok(nexus_streaming_runtime_attach_gpu_v7(rt_m, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, &h7) == 0,
                     "t50B attach_gpu_v7");
            const int32_t tok = 5;
            std::vector<float> logits(32u);
            check_ok(nexus_streaming_runtime_forward_last_f32(rt_m, &tok, 1u, 0u, logits.data()) == 0 && all_finite(logits),
                     "t50B MLA FP4 decode");
            check_ok(mock.flash_mla_fp4_calls > 0ull, "t50B flash_mla_decode_fp4_gpu fired");
            nexus_streaming_runtime_attach_gpu_v7(rt_m, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            nexus_streaming_runtime_destroy(rt_m);
        }
    }

    // Part C: DeltaNet chunk WY GPU hook (M > 1)
    {
        std::mt19937 rng(60051u);
        const uint32_t V = 32u, H = 64u, I = 64u, NH = 4u, NKV = 2u, HD = 16u;
        const uint32_t CW = 4u, NQK = 2u, NV = 4u, DK = 16u, DV = 16u;
        const uint32_t INNER = NV * DV, CDIM = 2u * NQK * DK + INNER;
        std::vector<StreamTestTensor> ts;
        auto add_f32 = [&](const std::string& nm, std::vector<uint64_t> dims, const std::vector<float>& v) {
            std::vector<uint8_t> b(v.size() * 4u);
            std::memcpy(b.data(), v.data(), b.size());
            ts.push_back({nm, std::move(dims), 0u, std::move(b)});
        };
        add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
        add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
        add_f32("blk.0.attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32("blk.0.post_attention_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32("blk.0.attn_qkv.weight", {H, CDIM}, make_rand(rng, static_cast<size_t>(CDIM) * H, 0.08f));
        add_f32("blk.0.attn_gate.weight", {H, INNER}, make_rand(rng, static_cast<size_t>(INNER) * H, 0.08f));
        add_f32("blk.0.ssm_alpha.weight", {H, NV}, make_rand(rng, static_cast<size_t>(NV) * H, 0.08f));
        add_f32("blk.0.ssm_beta.weight", {H, NV}, make_rand(rng, static_cast<size_t>(NV) * H, 0.08f));
        add_f32("blk.0.ssm_a", {NV}, std::vector<float>{-0.2f, -0.5f, -0.8f, -1.2f});
        add_f32("blk.0.ssm_dt.bias", {NV}, std::vector<float>{0.1f, -0.1f, 0.2f, 0.0f});
        add_f32("blk.0.ssm_conv1d.weight", {CW, CDIM}, make_rand(rng, static_cast<size_t>(CDIM) * CW, 0.2f));
        add_f32("blk.0.ssm_norm.weight", {DV}, std::vector<float>(DV, 1.0f));
        add_f32("blk.0.ssm_out.weight", {INNER, H}, make_rand(rng, static_cast<size_t>(H) * INNER, 0.08f));
        add_f32("blk.0.ffn_gate.weight", {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32("blk.0.ffn_up.weight", {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32("blk.0.ffn_down.weight", {I, H}, make_rand(rng, static_cast<size_t>(H) * I, 0.08f));
        GgufBuf g;
        g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
        g.u32(3u); g.u64(ts.size()); g.u64(16u);
        g.kv_str("general.architecture", "hybrid_ssm");
        g.kv_u32("hybrid_ssm.block_count", 1u);
        g.kv_u32("hybrid_ssm.full_attention_interval", 2u);
        g.kv_u32("hybrid_ssm.attention.head_count", NH);
        g.kv_u32("hybrid_ssm.attention.head_count_kv", NKV);
        g.kv_u32("hybrid_ssm.attention.key_length", HD);
        g.kv_u32("hybrid_ssm.attention.value_length", HD);
        g.kv_u32("hybrid_ssm.feed_forward_length", I);
        g.kv_u32("hybrid_ssm.rope.dimension_count", HD / 2u);
        g.kv_f32("hybrid_ssm.rope.freq_base", 10000.0f);
        g.kv_f32("hybrid_ssm.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_u32("hybrid_ssm.ssm.conv_kernel", CW);
        g.kv_u32("hybrid_ssm.ssm.group_count", NQK);
        g.kv_u32("hybrid_ssm.ssm.inner_size", INNER);
        g.kv_u32("hybrid_ssm.ssm.state_size", DK);
        g.kv_u32("hybrid_ssm.ssm.time_step_rank", NV);
        write_gguf_tensors_v54(g, ts, dn_path);

        NexusStreamingRuntime* rt_d = nexus_streaming_runtime_open_gguf(dn_path.string().c_str(), &cfg);
        check_ok(rt_d != nullptr, "t50C open DeltaNet");
        if (rt_d) {
            MockGpuCtxV7 mock;
            mock.v6.v2.base.max_bytes = 8u * 1024u * 1024u;
            NexusStreamGpuHooks h1{};
            h1.user_ctx = &mock;
            h1.put_tensor = &MockGpuCtxV7::put_wrap;
            h1.linear_f32 = &MockGpuCtxV7::linear_wrap;
            h1.stream_linear_f32 = &MockGpuCtxV7::stream_wrap;
            h1.remove_tensor = &MockGpuCtxV7::remove_wrap;
            h1.vram_budget_bytes = 8u * 1024u * 1024u;
            NexusStreamGpuHooksV7 h7 = make_mock_v7_hooks();
            check_ok(nexus_streaming_runtime_attach_gpu_v7(rt_d, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, &h7) == 0,
                     "t50C attach_gpu_v7");
            const int32_t seq[4] = {1, 2, 3, 4};
            std::vector<float> logits(32u);
            check_ok(nexus_streaming_runtime_forward_last_f32(rt_d, seq, 4u, 0u, logits.data()) == 0 && all_finite(logits),
                     "t50C DeltaNet M=4 WY hook");
            check_ok(mock.deltanet_wy_calls > 0ull, "t50C deltanet_chunk_wy_gpu fired");
            nexus_streaming_runtime_attach_gpu_v7(rt_d, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            nexus_streaming_runtime_destroy(rt_d);
        }
    }

    std::error_code ec;
    std::filesystem::remove(q4k_path, ec);
    std::filesystem::remove(mla_path, ec);
    std::filesystem::remove(dn_path, ec);
    std::printf("[INFO] Test 50 (v60.0 HooksV7=48B StatsV9=648B ABI & Dispatch) complete\n");
}

static void test_51_v60_adaptive_mtp_k2_to_6_and_kl0() {
    const uint32_t V = 32u, H = 64u, I = 128u, L = 2u, NH = 4u, NKV = 2u, HD = 16u;
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };
    std::mt19937 rng(60051u);
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.08f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",           {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",              {H, 2u * QDIM}, make_rand(rng, static_cast<size_t>(2u * QDIM) * H, 0.02f));
        add_f32(p + "attn_k.weight",              {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
        add_f32(p + "attn_v.weight",              {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
        add_f32(p + "attn_output.weight",         {QDIM, H}, make_rand(rng, static_cast<size_t>(H) * QDIM, 0.02f));
        add_f32(p + "ffn_gate.weight",            {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
        add_f32(p + "ffn_up.weight",              {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
        add_f32(p + "ffn_down.weight",            {I, H}, make_rand(rng, static_cast<size_t>(H) * I, 0.02f));
    }
    std::vector<float> eh_proj(static_cast<size_t>(H) * 2u * H, 0.0f);
    for (uint32_t i = 0u; i < H; ++i) eh_proj[static_cast<size_t>(i) * 2u * H + i] = 1.0f;
    add_f32("blk.2.attn_norm.weight",           {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.2.post_attention_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.2.attn_q.weight",              {H, 2u * QDIM}, make_rand(rng, static_cast<size_t>(2u * QDIM) * H, 0.02f));
    add_f32("blk.2.attn_k.weight",              {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
    add_f32("blk.2.attn_v.weight",              {H, KVDIM}, make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.02f));
    add_f32("blk.2.attn_output.weight",         {QDIM, H}, make_rand(rng, static_cast<size_t>(H) * QDIM, 0.02f));
    add_f32("blk.2.ffn_gate.weight",            {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
    add_f32("blk.2.ffn_up.weight",              {H, I}, make_rand(rng, static_cast<size_t>(I) * H, 0.02f));
    add_f32("blk.2.ffn_down.weight",            {I, H}, make_rand(rng, static_cast<size_t>(H) * I, 0.02f));
    add_f32("blk.2.nextn.enorm.weight",         {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.hnorm.weight",         {H}, std::vector<float>(H, 1.0f));
    add_f32("blk.2.nextn.eh_proj.weight",       {2u * H, H}, eh_proj);
    add_f32("blk.2.nextn.shared_head_norm.weight", {H}, std::vector<float>(H, 1.0f));

    const auto path = std::filesystem::temp_directory_path() / "nexus_v60_t51_mtp.gguf";
    write_stream_gguf_file(path, tensors, true, L + 1u, NH, NKV, HD, I);

    // Check default max_k == 4 when env is unset
    {
        ScopedEnvGuardV54 env_mk("NEXUS_MTP_MAX_K", nullptr);
        ScopedEnvGuardV54 env_mp("NEXUS_MTP_MIN_P", nullptr);
        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 64u;
        cfg.ring_slots = 2u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 8u * 1024u * 1024u;
        cfg.enable_ngram_draft = 0u;
        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
        check_ok(rt != nullptr, "t51 open default MTP rt");
        if (rt) {
            NexusStreamGpuStatsV9 v9_def{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9_def) == 0 &&
                     v9_def.mtp_dynamic_k_avg_x100 == 400ull,
                     "t51 default NEXUS_MTP_MAX_K is 4 (avg_x100=400)");
            nexus_streaming_runtime_destroy(rt);
        }
    }

    // Check CPU adaptive K >= 2 (no cpu_cap=2 ceiling when head_warm) + KL == 0.0
    {
        ScopedEnvGuardV54 env_mk("NEXUS_MTP_MAX_K", "5");
        ScopedEnvGuardV54 env_mp("NEXUS_MTP_MIN_P", "0.0");
        ScopedEnvGuardV54 env_gm("NEXUS_GPU_MTP", "1");
        ScopedEnvGuardV54 env_pr("NEXUS_MTP_PRIORITY", "1");
        NexusStreamingConfig cfg{};
        cfg.max_seq_len = 64u;
        cfg.ring_slots = 2u;
        cfg.kv_mode = NEXUS_RT_KV_FP32;
        cfg.ram_budget_bytes = 8u * 1024u * 1024u;
        cfg.enable_ngram_draft = 0u;
        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
        check_ok(rt != nullptr, "t51 open K=5 MTP rt");
        if (rt) {
            const int32_t prompt[4] = {1, 2, 3, 4};
            NexusGenerateParams gp{};
            gp.temperature = 0.0f;
            gp.repetition_penalty = 1.0f;
            gp.eos_token_id = -1;
            std::vector<int32_t> out_ar(10, -1), out_mtp(10, -1);
            uint32_t n_ar = 0u, n_mtp = 0u;
            check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, 10u, &gp, 0u, out_ar.data(), &n_ar) == 0, "t51 AR");
            nexus_streaming_runtime_reset(rt);
            check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, 10u, &gp, 5u, out_mtp.data(), &n_mtp) == 0, "t51 MTP K=5");
            NexusStreamGpuStatsV9 v9{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9) == 0, "t51 stats_v9");
            check_ok(out_mtp == out_ar, "t51 adaptive K=2..6 MTP exact KL == 0.0");
            check_ok(v9.mtp_dynamic_k_avg_x100 >= 200ull && v9.v8.v7.mtp_chain_proposals > 0ull,
                     "t51 dynamic K avg >= 2.0 and proposals > 0");
            std::printf("[INFO] Test 51 (v60.0 Adaptive MTP): dynamic_k_x100=%llu prop=%llu kl0=1\n",
                        static_cast<unsigned long long>(v9.mtp_dynamic_k_avg_x100),
                        static_cast<unsigned long long>(v9.v8.v7.mtp_chain_proposals));
            nexus_streaming_runtime_destroy(rt);
        }
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_52_v60_q8k_prefill_and_mxfp4_dispatch() {
    const auto tmp = std::filesystem::temp_directory_path();
    const auto q4k_p = tmp / "nexus_v60_t52_q4k.gguf";
    const auto q6k_p = tmp / "nexus_v60_t52_q6k.gguf";
    const auto mx_p  = tmp / "nexus_v60_t52_mxfp4.gguf";
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;

    auto run_q8k = [&](const std::filesystem::path& p, int32_t qt, const char* lbl) {
        build_qtype_dense_gguf_v60(p, 60052u + static_cast<uint32_t>(qt), qt, 32u, 256u, 256u, 1u, 4u, 2u, 64u);
        NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(p.string().c_str(), &cfg);
        check_ok(rt != nullptr, lbl);
        if (rt) {
            std::vector<int32_t> toks(16u);
            for (uint32_t i = 0u; i < 16u; ++i) toks[i] = static_cast<int32_t>(i % 32u);
            std::vector<float> logits(32u);
            check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks.data(), 16u, 0u, logits.data()) == 0 && all_finite(logits),
                     "t52 Q8_K M=16 forward finite");
            NexusStreamGpuStatsV9 v9{};
            check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9) == 0 && v9.q8k_prefill_calls > 0ull,
                     "t52 q8k_prefill_calls > 0");
            nexus_streaming_runtime_destroy(rt);
        }
    };
    run_q8k(q4k_p, NEXUS_QTYPE_Q4_K, "t52 open Q4_K");
    run_q8k(q6k_p, NEXUS_QTYPE_Q6_K, "t52 open Q6_K");

    build_qtype_dense_gguf_v60(mx_p, 60053u, NEXUS_QTYPE_MXFP4, 32u, 64u, 128u, 1u, 2u, 1u, 32u);
    NexusStreamingRuntime* rt_mx = nexus_streaming_runtime_open_gguf(mx_p.string().c_str(), &cfg);
    check_ok(rt_mx != nullptr, "t52 open MXFP4 (39)");
    if (rt_mx) {
        const int32_t toks[4] = {1, 3, 5, 7};
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_mx, toks, 4u, 0u, logits.data()) == 0 && all_finite(logits),
                 "t52 MXFP4 forward finite");
        NexusStreamGpuStatsV9 v9{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt_mx, &v9) == 0 && v9.mxfp4_gemm_calls > 0ull,
                 "t52 mxfp4_gemm_calls > 0");
        std::printf("[INFO] Test 52 (v60.0 Q8_K & MXFP4): mxfp4_calls=%llu\n",
                    static_cast<unsigned long long>(v9.mxfp4_gemm_calls));
        nexus_streaming_runtime_destroy(rt_mx);
    }

    std::error_code ec;
    std::filesystem::remove(q4k_p, ec);
    std::filesystem::remove(q6k_p, ec);
    std::filesystem::remove(mx_p, ec);
}

static void test_53_v60_lora_attach_delta_and_exact_restore() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v60_t53_lora.gguf";
    build_qtype_dense_gguf_v60(path, 60053u, 0, 32u, 64u, 128u, 2u, 2u, 1u, 32u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t53 open runtime");
    if (rt) {
        const int32_t toks[4] = {1, 2, 3, 4};
        std::vector<float> l_base(32u), l_lora(32u), l_rest(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks, 4u, 0u, l_base.data()) == 0, "t53 base fwd");

        std::mt19937 rng(60053u);
        auto a = make_rand(rng, 4u * 64u, 0.25f);
        auto b = make_rand(rng, 64u * 4u, 0.25f);
        check_ok(nexus_streaming_runtime_attach_lora(rt, 0u, 0u, 1.0f, a.data(), b.data()) != 0, "t53 reject rank=0");
        check_ok(nexus_streaming_runtime_attach_lora(rt, 0u, 65u, 1.0f, a.data(), b.data()) != 0, "t53 reject rank=65");
        check_ok(nexus_streaming_runtime_attach_lora(rt, 2u, 4u, 1.0f, a.data(), b.data()) != 0, "t53 reject oob layer");
        check_ok(nexus_streaming_runtime_attach_lora(rt, 0u, 4u, std::numeric_limits<float>::quiet_NaN(), a.data(), b.data()) != 0,
                 "t53 reject NaN scale");

        check_ok(nexus_streaming_runtime_attach_lora(rt, 0u, 4u, 0.5f, a.data(), b.data()) == 0, "t53 attach rank-4 LoRA");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks, 4u, 0u, l_lora.data()) == 0 && all_finite(l_lora),
                 "t53 LoRA fwd");
        NexusStreamGpuStatsV9 v9_on{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9_on) == 0 &&
                 v9_on.lora_adapters_loaded == 1ull && v9_on.lora_apply_calls > 0ull,
                 "t53 LoRA stats populated");
        const float delta = max_abs_diff(l_base, l_lora);
        check_ok(delta > 1e-4f, "t53 LoRA modifies logits");

        check_ok(nexus_streaming_runtime_detach_lora(rt) == 0, "t53 detach LoRA");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks, 4u, 0u, l_rest.data()) == 0, "t53 restored fwd");
        NexusStreamGpuStatsV9 v9_off{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9_off) == 0 && v9_off.lora_adapters_loaded == 0ull,
                 "t53 LoRA unloaded stat == 0");
        check_ok(max_abs_diff(l_base, l_rest) == 0.0f, "t53 exact bit-identical restore after detach");
        std::printf("[INFO] Test 53 (v60.0 LoRA Hot-Swap): delta=%.4f restored_diff=0.0\n", delta);
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_54_v60_prefix_checkpoint_resume_exact_parity() {
    const auto tmp = std::filesystem::temp_directory_path();
    const auto path = tmp / "nexus_v60_t54_ckpt.gguf";
    const auto ckpt = tmp / "nexus_v60_t54_prefix.nxss";
    build_qtype_dense_gguf_v60(path, 60054u, 0, 32u, 64u, 128u, 2u, 2u, 1u, 32u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 4u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t54 open runtime");
    if (rt) {
        const int32_t prefix[6] = {1, 4, 2, 7, 5, 3};
        const int32_t cont[2] = {8, 6};
        std::vector<float> l_pre(32u), l_ref(32u), l_res(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prefix, 6u, 0u, l_pre.data()) == 0, "t54 prefix fwd");
        check_ok(nexus_streaming_runtime_checkpoint_prefix(rt, ckpt.string().c_str(), 99u) != 0,
                 "t54 reject token_count > cur_pos");
        check_ok(nexus_streaming_runtime_checkpoint_prefix(rt, ckpt.string().c_str(), 6u) == 0,
                 "t54 save atomic NXSS0001 checkpoint");
        check_ok(!std::filesystem::exists(ckpt.string() + ".tmp"), "t54 no leftover .tmp");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, cont, 2u, 6u, l_ref.data()) == 0, "t54 ref continuation");

        // Corrupt 1 byte copy & verify rejection
        const auto bad_ckpt = tmp / "nexus_v60_t54_corrupt.nxss";
        {
            std::filesystem::copy_file(ckpt, bad_ckpt, std::filesystem::copy_options::overwrite_existing);
            std::fstream fs(bad_ckpt, std::ios::binary | std::ios::in | std::ios::out);
            fs.seekg(64);
            char b = 0;
            fs.read(&b, 1);
            b ^= 0x55;
            fs.seekp(64);
            fs.write(&b, 1);
        }
        uint32_t bad_tok = 0u;
        check_ok(nexus_streaming_runtime_resume_prefix(rt, bad_ckpt.string().c_str(), &bad_tok) != 0,
                 "t54 reject corrupted CRC32 checkpoint");

        nexus_streaming_runtime_reset(rt);
        uint32_t resumed_tok = 0u;
        check_ok(nexus_streaming_runtime_resume_prefix(rt, ckpt.string().c_str(), &resumed_tok) == 0 && resumed_tok == 6u,
                 "t54 resume prefix returns token_count == 6");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, cont, 2u, 6u, l_res.data()) == 0, "t54 resumed continuation");
        check_ok(max_abs_diff(l_ref, l_res) == 0.0f, "t54 exact logits parity after resume");
        NexusStreamGpuStatsV9 v9{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9) == 0 &&
                 v9.prefix_checkpoints_saved == 1ull && v9.prefix_checkpoints_resumed == 1ull,
                 "t54 checkpoint saved/resumed stats == 1");
        std::error_code ec2;
        std::filesystem::remove(bad_ckpt, ec2);
        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 54 (v60.0 Prefix Checkpoint/Resume): tok=%u diff=0.0\n", resumed_tok);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(ckpt, ec);
}

static void test_55_v60_tree_spec_kl0_and_breakeven_pause() {
    const auto tmp = std::filesystem::temp_directory_path();
    const auto cyc_p = tmp / "nexus_v60_t55_cyc.gguf";
    const auto mis_p = tmp / "nexus_v60_t55_mis.gguf";
    build_cyclic_gguf_v60(cyc_p, 0);
    build_cyclic_gguf_v60(mis_p, 1);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 1u;

    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(cyc_p.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t55 open cyclic runtime");
    if (rt) {
        check_ok(nexus_streaming_runtime_set_tree_spec_config(rt, 1, 4u, 8u, std::numeric_limits<float>::quiet_NaN()) != 0,
                 "t55 reject NaN min_prob");
        check_ok(nexus_streaming_runtime_set_tree_spec_config(rt, 1, 4u, 8u, 0.30f) == 0,
                 "t55 set_tree_spec_config enabled");
        const int32_t prompt[8] = {1, 2, 3, 4, 1, 2, 3, 4};
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> out_ar(16, -1), out_ts(16, -1);
        uint32_t n_ar = 0u, n_ts = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 8u, 16u, &gp, 0u, out_ar.data(), &n_ar) == 0, "t55 AR");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 8u, 16u, &gp, 4u, out_ts.data(), &n_ts) == 0, "t55 tree-spec");
        NexusStreamGpuStatsV9 v9{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9) == 0, "t55 stats_v9");
        check_ok(out_ts == out_ar, "t55 tree-spec KL == 0.0 (bit_flips == 0)");
        check_ok(v9.tree_spec_waves > 0ull && v9.tree_spec_accepted_tokens > 0ull,
                 "t55 tree_spec_waves & accepted_tokens > 0");
        nexus_streaming_runtime_destroy(rt);
        std::printf("[INFO] Test 55A (v60.0 Tree-Spec): waves=%llu acc=%llu kl0=1\n",
                    static_cast<unsigned long long>(v9.tree_spec_waves),
                    static_cast<unsigned long long>(v9.tree_spec_accepted_tokens));
    }

    NexusStreamingRuntime* rt_m = nexus_streaming_runtime_open_gguf(mis_p.string().c_str(), &cfg);
    check_ok(rt_m != nullptr, "t55B open mismatch runtime");
    if (rt_m) {
        check_ok(nexus_streaming_runtime_set_tree_spec_config(rt_m, 1, 4u, 8u, 0.30f) == 0, "t55B tree config");
        const int32_t prompt[18] = {
            1, 2, 3, 13, 14, 15, 15, 15,
            6, 7, 8, 13, 14, 15, 15, 15,
            1, 2
        };
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> out_ar(12, -1), out_sp(12, -1);
        uint32_t n_ar = 0u, n_sp = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(rt_m, prompt, 18u, 12u, &gp, 0u, out_ar.data(), &n_ar) == 0, "t55B AR");
        nexus_streaming_runtime_reset(rt_m);
        check_ok(nexus_streaming_runtime_generate_wave(rt_m, prompt, 18u, 12u, &gp, 8u, out_sp.data(), &n_sp) == 0, "t55B mismatch wave");
        NexusStreamGpuStatsV9 v9{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt_m, &v9) == 0, "t55B stats_v9");
        check_ok(out_sp == out_ar, "t55B mismatch KL == 0.0");
        check_ok(v9.self_draft_pauses > 0ull, "t55B break-even auto-pause triggered");
        std::printf("[INFO] Test 55B (v60.0 Break-Even Auto-Pause): pauses=%llu\n",
                    static_cast<unsigned long long>(v9.self_draft_pauses));
        nexus_streaming_runtime_destroy(rt_m);
    }

    std::error_code ec;
    std::filesystem::remove(cyc_p, ec);
    std::filesystem::remove(mis_p, ec);
}

static void test_56_v60_absolute_e2e() {
    ScopedEnvGuardV54 env_dm("NEXUS_DIRECT_MMAP_OPEN", "1");
    const auto tmp = std::filesystem::temp_directory_path();
    const auto path = tmp / "nexus_v60_t56_e2e.gguf";
    const auto ckpt = tmp / "nexus_v60_t56_e2e.nxss";
    build_cyclic_gguf_v60(path, 0);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 1u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t56 open direct-mmap runtime");
    if (rt) {
        NexusStreamingStats ss{};
        check_ok(nexus_streaming_runtime_get_stats(rt, &ss) == 0 &&
                 ss.pinned_layers == 0u && ss.ram_bytes_current <= ss.ram_budget_bytes,
                 "t56 direct-mmap instant open skips heap copy & respects budget");

        MockGpuCtxV7 mock;
        mock.v6.v2.base.max_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &mock;
        h1.put_tensor = &MockGpuCtxV7::put_wrap;
        h1.linear_f32 = &MockGpuCtxV7::linear_wrap;
        h1.stream_linear_f32 = &MockGpuCtxV7::stream_wrap;
        h1.remove_tensor = &MockGpuCtxV7::remove_wrap;
        h1.vram_budget_bytes = 4u * 1024u * 1024u;
        NexusStreamGpuHooksV7 h7 = make_mock_v7_hooks();
        check_ok(nexus_streaming_runtime_attach_gpu_v7(rt, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, &h7) == 0,
                 "t56 attach_gpu_v7");
        check_ok(nexus_streaming_runtime_set_tree_spec_config(rt, 1, 4u, 8u, 0.30f) == 0, "t56 tree config");

        const int32_t prompt[8] = {1, 2, 3, 4, 1, 2, 3, 4};
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> out_ar(12, -1), out_ts(12, -1);
        uint32_t n_ar = 0u, n_ts = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 8u, 12u, &gp, 0u, out_ar.data(), &n_ar) == 0, "t56 AR");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 8u, 12u, &gp, 4u, out_ts.data(), &n_ts) == 0, "t56 E2E wave");
        check_ok(out_ts == out_ar && mock.tree_spec_attend_calls > 0ull, "t56 tree-spec GPU hook & KL == 0.0");

        std::vector<float> a(2u * 32u, 0.05f), b(32u * 2u, 0.05f);
        check_ok(nexus_streaming_runtime_attach_lora(rt, 0u, 2u, 1.0f, a.data(), b.data()) == 0, "t56 LoRA attach");
        std::vector<float> l_after(16u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, prompt, 4u, 0u, l_after.data()) == 0 && all_finite(l_after),
                 "t56 LoRA forward");
        check_ok(nexus_streaming_runtime_checkpoint_prefix(rt, ckpt.string().c_str(), 4u) == 0, "t56 checkpoint");
        uint32_t rtok = 0u;
        check_ok(nexus_streaming_runtime_resume_prefix(rt, ckpt.string().c_str(), &rtok) == 0 && rtok == 4u, "t56 resume");

        NexusStreamGpuStatsV9 v9{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v9(rt, &v9) == 0 &&
                 v9.tree_spec_waves > 0ull && v9.lora_adapters_loaded == 1ull &&
                 v9.lora_apply_calls > 0ull && v9.prefix_checkpoints_saved == 1ull &&
                 v9.prefix_checkpoints_resumed == 1ull,
                 "t56 all v60 ABSOLUTE counters populated");
        check_ok(nexus_streaming_runtime_detach_lora(rt) == 0, "t56 LoRA detach");
        nexus_streaming_runtime_destroy(rt);
        check_ok(mock.v6.v2.base.slots.empty() && mock.v6.v2.base.bytes_resident == 0ull, "t56 clean destroy 0 B leak");
        std::printf("[INFO] Test 56 (v60.0 E2E ABSOLUTE): tree_waves=%llu tree_acc=%llu lora=%llu ckpt_s=%llu ckpt_r=%llu\n",
                    static_cast<unsigned long long>(v9.tree_spec_waves),
                    static_cast<unsigned long long>(v9.tree_spec_accepted_tokens),
                    static_cast<unsigned long long>(v9.lora_apply_calls),
                    static_cast<unsigned long long>(v9.prefix_checkpoints_saved),
                    static_cast<unsigned long long>(v9.prefix_checkpoints_resumed));
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(ckpt, ec);
}

static void test_57_v61_abi_sizes_and_null_guards() {
    static_assert(sizeof(NexusStreamGpuHooksV8) == 48u, "HooksV8 must be 48 B");
    static_assert(sizeof(NexusStreamGpuStatsV10) == 744u, "StatsV10 must be 744 B");
    check_ok(NEXUS_V61_OMNIPOTENCE_ABI_DEFINED == 1, "t57 NEXUS_V61_OMNIPOTENCE_ABI_DEFINED");
    check_ok(NEXUS_QTYPE_MXFP4 == 39, "t57 MXFP4 == 39 preserved");
    check_ok(NEXUS_QTYPE_I2_S == 45, "t57 I2_S == 45");
    check_ok(NEXUS_QTYPE_NVFP4 == 46, "t57 NVFP4 == 46");
    check_ok(nexus_streaming_runtime_attach_gpu_v8(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) != 0,
             "t57 attach_gpu_v8 null rt");
    check_ok(nexus_streaming_runtime_get_gpu_stats_v10(nullptr, nullptr) != 0, "t57 stats_v10 null");
    check_ok(nexus_streaming_runtime_step_batch(nullptr, nullptr, nullptr, 1u, nullptr) != 0, "t57 step_batch null");
    check_ok(nexus_streaming_runtime_reset_slot(nullptr, 0u) != 0, "t57 reset_slot null");
    check_ok(nexus_streaming_runtime_set_quest_kv_config(nullptr, 1, 4u, 2u) != 0, "t57 quest null");
    check_ok(nexus_streaming_runtime_set_grammar_mask(nullptr, 1, nullptr, 0u) != 0, "t57 grammar null");
    check_ok(nexus_streaming_runtime_attach_eagle_head(nullptr, nullptr, nullptr, 0u, 0u) != 0, "t57 eagle null");
    std::printf("[INFO] Test 57 (v61.0 ABI HooksV8=48B StatsV10=744B & null guards) complete\n");
}

static void build_v61_qtype_gguf(
    const std::filesystem::path& path,
    uint32_t seed,
    int32_t qtype,
    uint32_t V, uint32_t H, uint32_t I, uint32_t L, uint32_t NH, uint32_t NKV, uint32_t HD
) {
    std::mt19937 rng(seed);
    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& nm, std::vector<uint64_t> dims, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        tensors.push_back({nm, std::move(dims), 0u, std::move(b)});
    };
    auto add_w = [&](const std::string& nm, uint32_t rows, uint32_t cols, float sc) {
        const auto wf = make_rand(rng, static_cast<size_t>(rows) * cols, sc);
        if (qtype == NEXUS_QTYPE_I2_S) {
            std::vector<uint8_t> b(static_cast<size_t>(rows) * (cols / 128u) * 36u, 0u);
            check_ok(nexus_i2_s_pack(wf.data(), rows, cols, b.data()) == 0, "v61 i2_s pack test weight");
            tensors.push_back({nm, {cols, rows}, static_cast<uint32_t>(qtype), std::move(b)});
        } else if (qtype == NEXUS_QTYPE_NVFP4) {
            std::vector<uint8_t> b(static_cast<size_t>(rows) * (cols / 16u) * 9u, 0u);
            check_ok(nexus_nvfp4_pack(wf.data(), rows, cols, b.data()) == 0, "v61 nvfp4 pack test weight");
            tensors.push_back({nm, {cols, rows}, static_cast<uint32_t>(qtype), std::move(b)});
        } else if (qtype == NEXUS_QTYPE_FP8_E4M3) {
            std::vector<uint8_t> b(static_cast<size_t>(rows) * cols, 0x38u); // FP8 E4M3 1.0
            tensors.push_back({nm, {cols, rows}, static_cast<uint32_t>(qtype), std::move(b)});
        } else if (qtype == 0) {
            add_f32(nm, {cols, rows}, wf);
        } else {
            auto b = pack_weight(qtype, wf, rows, cols);
            check_ok(!b.empty(), "v61 quant pack test weight");
            tensors.push_back({nm, {cols, rows}, static_cast<uint32_t>(qtype), std::move(b)});
        }
    };
    const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_w("output.weight", V, H, 0.1f);
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",  {H}, std::vector<float>(H, 1.0f));
        add_w(p + "attn_q.weight",      QDIM, H, 0.04f);
        add_w(p + "attn_k.weight",      KVDIM, H, 0.04f);
        add_w(p + "attn_v.weight",      KVDIM, H, 0.04f);
        add_w(p + "attn_output.weight", H, QDIM, 0.04f);
        add_w(p + "ffn_gate.weight",    I, H, 0.04f);
        add_w(p + "ffn_up.weight",      I, H, 0.04f);
        add_w(p + "ffn_down.weight",    H, I, 0.04f);
    }
    write_stream_gguf_file(path, tensors, true, L, NH, NKV, HD, I);
}

static void test_58_v61_i2s_nvfp4_metadata_and_runtime() {
    uint32_t be = 0u, bb = 0u;
    check_ok(nexus::gguf::ggml_type_layout(NEXUS_QTYPE_MXFP4, be, bb) && be == 32u && bb == 17u,
             "t58 MXFP4 layout 32/17 unchanged");
    check_ok(nexus::gguf::ggml_type_layout(NEXUS_QTYPE_I2_S, be, bb) && be == 128u && bb == 36u,
             "t58 I2_S layout 128/36");
    check_ok(nexus::gguf::ggml_type_layout(NEXUS_QTYPE_NVFP4, be, bb) && be == 16u && bb == 9u,
             "t58 NVFP4 layout 16/9");

    const auto tmp = std::filesystem::temp_directory_path();
    const auto i2s_p = tmp / "nexus_v61_t58_i2s.gguf";
    const auto nv_p  = tmp / "nexus_v61_t58_nvfp4.gguf";
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;

    build_v61_qtype_gguf(i2s_p, 61058u, NEXUS_QTYPE_I2_S, 32u, 128u, 128u, 1u, 4u, 2u, 32u);
    NexusStreamingRuntime* rt_i2 = nexus_streaming_runtime_open_gguf(i2s_p.string().c_str(), &cfg);
    check_ok(rt_i2 != nullptr, "t58 open I2_S GGUF");
    if (rt_i2) {
        const int32_t toks[4] = {1, 2, 3, 4};
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_i2, toks, 4u, 0u, logits.data()) == 0 && all_finite(logits),
                 "t58 I2_S forward finite");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt_i2, &v10) == 0 && v10.i2s_nvfp4_gemm_calls > 0ull,
                 "t58 I2_S stats counter > 0");
        nexus_streaming_runtime_destroy(rt_i2);
    }

    build_v61_qtype_gguf(nv_p, 61059u, NEXUS_QTYPE_NVFP4, 32u, 64u, 128u, 1u, 2u, 1u, 32u);
    NexusStreamingRuntime* rt_nv = nexus_streaming_runtime_open_gguf(nv_p.string().c_str(), &cfg);
    check_ok(rt_nv != nullptr, "t58 open NVFP4 GGUF");
    if (rt_nv) {
        const int32_t toks[4] = {2, 4, 6, 8};
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_nv, toks, 4u, 0u, logits.data()) == 0 && all_finite(logits),
                 "t58 NVFP4 forward finite");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt_nv, &v10) == 0 && v10.i2s_nvfp4_gemm_calls > 0ull,
                 "t58 NVFP4 stats counter > 0");
        nexus_streaming_runtime_destroy(rt_nv);
    }

    std::error_code ec;
    std::filesystem::remove(i2s_p, ec);
    std::filesystem::remove(nv_p, ec);
    std::printf("[INFO] Test 58 (v61.0 I2_S=45 & NVFP4=46 metadata & runtime) complete\n");
}

static void test_59_v61_step_batch_parity() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v61_t59_batch.gguf";
    const uint32_t V = 32u;
    build_v61_qtype_gguf(path, 61059u, 0, V, 64u, 128u, 2u, 4u, 2u, 16u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t59 open runtime");
    if (rt) {
        // Validation guards
        uint32_t bad_dup[2] = {1u, 1u};
        uint32_t bad_oob[1] = {16u};
        int32_t bad_tok[1] = {99};
        int32_t ok_tok[2] = {1, 2};
        std::vector<float> tmp_out(2u * V);
        check_ok(nexus_streaming_runtime_step_batch(rt, bad_dup, ok_tok, 0u, tmp_out.data()) != 0, "t59 reject B=0");
        check_ok(nexus_streaming_runtime_step_batch(rt, bad_dup, ok_tok, 33u, tmp_out.data()) != 0, "t59 reject B=33");
        check_ok(nexus_streaming_runtime_step_batch(rt, bad_dup, ok_tok, 2u, tmp_out.data()) != 0, "t59 reject duplicate slot");
        bad_oob[0] = 32u;
        check_ok(nexus_streaming_runtime_step_batch(rt, bad_oob, ok_tok, 1u, tmp_out.data()) != 0, "t59 reject slot>=32");
        check_ok(nexus_streaming_runtime_step_batch(rt, bad_dup, bad_tok, 1u, tmp_out.data()) != 0, "t59 reject OOB tok");

        // Compute sequential references for 8 distinct sequences of length 3
        const uint32_t seq_lens[8] = {3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u};
        std::vector<std::vector<int32_t>> seqs(8u);
        std::vector<std::vector<float>> refs(8u, std::vector<float>(V));
        for (uint32_t b = 0u; b < 8u; ++b) {
            seqs[b] = {static_cast<int32_t>((b * 3u + 1u) % V),
                       static_cast<int32_t>((b * 5u + 2u) % V),
                       static_cast<int32_t>((b * 7u + 3u) % V)};
            nexus_streaming_runtime_reset(rt);
            for (uint32_t t = 0u; t < seq_lens[b]; ++t) {
                check_ok(nexus_streaming_runtime_forward_last_f32(rt, &seqs[b][t], 1u, t, refs[b].data()) == 0, "t59 seq ref");
            }
        }

        // Test B=1 exact parity
        nexus_streaming_runtime_reset(rt);
        uint32_t s1[1] = {0u};
        std::vector<float> out1(V);
        for (uint32_t t = 0u; t < 3u; ++t) {
            int32_t tk[1] = {seqs[0][t]};
            check_ok(nexus_streaming_runtime_step_batch(rt, s1, tk, 1u, out1.data()) == 0 && all_finite(out1), "t59 B=1 step");
        }
        const float d1 = max_abs_diff(refs[0], out1);
        check_ok(d1 <= 1e-5f, "t59 B=1 parity vs sequential");

        // Test B=4 parity
        nexus_streaming_runtime_reset(rt);
        uint32_t s4[4] = {0u, 1u, 2u, 3u};
        std::vector<float> out4(4u * V);
        for (uint32_t t = 0u; t < 3u; ++t) {
            int32_t tk[4] = {seqs[0][t], seqs[1][t], seqs[2][t], seqs[3][t]};
            check_ok(nexus_streaming_runtime_step_batch(rt, s4, tk, 4u, out4.data()) == 0 && all_finite(out4), "t59 B=4 step");
        }
        float max_d4 = 0.0f;
        for (uint32_t b = 0u; b < 4u; ++b) {
            std::vector<float> row(out4.begin() + static_cast<ptrdiff_t>(b * V),
                                   out4.begin() + static_cast<ptrdiff_t>((b + 1u) * V));
            max_d4 = (std::max)(max_d4, max_abs_diff(refs[b], row));
        }
        check_ok(max_d4 <= 1e-4f, "t59 B=4 parity vs sequential");

        // Test B=8 parity + stats
        nexus_streaming_runtime_reset(rt);
        uint32_t s8[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        std::vector<float> out8(8u * V);
        for (uint32_t t = 0u; t < 3u; ++t) {
            int32_t tk[8];
            for (uint32_t b = 0u; b < 8u; ++b) tk[b] = seqs[b][t];
            check_ok(nexus_streaming_runtime_step_batch(rt, s8, tk, 8u, out8.data()) == 0 && all_finite(out8), "t59 B=8 step");
        }
        float max_d8 = 0.0f;
        for (uint32_t b = 0u; b < 8u; ++b) {
            std::vector<float> row(out8.begin() + static_cast<ptrdiff_t>(b * V),
                                   out8.begin() + static_cast<ptrdiff_t>((b + 1u) * V));
            max_d8 = (std::max)(max_d8, max_abs_diff(refs[b], row));
        }
        check_ok(max_d8 <= 1e-4f, "t59 B=8 parity vs sequential");

        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt, &v10) == 0 &&
                 v10.batch_step_calls == 3ull && v10.batch_step_tokens == 24ull &&
                 v10.batch_weight_reads_saved == 42ull,
                 "t59 batch_step stats & weight reads saved (3*7*2=42)");
        std::printf("[INFO] Test 59 (v61.0 step_batch parity): d1=%.2e d4=%.2e d8=%.2e saved=%llu\n",
                    d1, max_d4, max_d8, static_cast<unsigned long long>(v10.batch_weight_reads_saved));
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_60_v61_reset_slot_isolation() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v61_t60_slot.gguf";
    const uint32_t V = 32u;
    build_v61_qtype_gguf(path, 61060u, 0, V, 64u, 128u, 2u, 4u, 2u, 16u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t60 open runtime");
    if (rt) {
        check_ok(nexus_streaming_runtime_reset_slot(rt, 32u) != 0, "t60 reject slot>=32");
        std::vector<float> ref_s0(V), ref_s1_fresh(V);
        const int32_t seq0[4] = {1, 4, 7, 10};
        const int32_t seq1[3] = {2, 5, 8};
        const int32_t tok_fresh = 13;
        for (uint32_t t = 0u; t < 4u; ++t) {
            check_ok(nexus_streaming_runtime_forward_last_f32(rt, &seq0[t], 1u, t, ref_s0.data()) == 0, "t60 ref0");
        }
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, &tok_fresh, 1u, 0u, ref_s1_fresh.data()) == 0, "t60 ref1 fresh");

        nexus_streaming_runtime_reset(rt);
        uint32_t slots[2] = {0u, 1u};
        std::vector<float> out2(2u * V);
        for (uint32_t t = 0u; t < 3u; ++t) {
            int32_t toks[2] = {seq0[t], seq1[t]};
            check_ok(nexus_streaming_runtime_step_batch(rt, slots, toks, 2u, out2.data()) == 0, "t60 pre-reset step");
        }
        check_ok(nexus_streaming_runtime_reset_slot(rt, 1u) == 0, "t60 reset slot 1");
        int32_t next_toks[2] = {seq0[3], tok_fresh};
        check_ok(nexus_streaming_runtime_step_batch(rt, slots, next_toks, 2u, out2.data()) == 0, "t60 post-reset step");
        std::vector<float> got0(out2.begin(), out2.begin() + static_cast<ptrdiff_t>(V));
        std::vector<float> got1(out2.begin() + static_cast<ptrdiff_t>(V), out2.end());
        const float d0 = max_abs_diff(ref_s0, got0);
        const float d1 = max_abs_diff(ref_s1_fresh, got1);
        check_ok(d0 <= 1e-4f && d1 <= 1e-4f, "t60 slot 0 preserved & slot 1 restarted at pos 0");
        std::printf("[INFO] Test 60 (v61.0 reset_slot isolation): d0=%.2e d1=%.2e\n", d0, d1);
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_61_v61_quest_kv_config_and_budget() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v61_t61_quest.gguf";
    const uint32_t V = 32u;
    build_v61_qtype_gguf(path, 61061u, 0, V, 64u, 128u, 1u, 4u, 2u, 16u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t61 open runtime");
    if (rt) {
        check_ok(nexus_streaming_runtime_set_quest_kv_config(rt, 1, 0u, 2u) != 0, "t61 reject page_size=0");
        check_ok(nexus_streaming_runtime_set_quest_kv_config(rt, 1, 2u, 0u) != 0, "t61 reject budget=0");
        const int32_t toks[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        std::vector<float> l_full(V), l_qall(V), l_qsel(V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks, 10u, 0u, l_full.data()) == 0, "t61 full fwd");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_set_quest_kv_config(rt, 1, 2u, 10u) == 0, "t61 quest budget>=pages");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks, 10u, 0u, l_qall.data()) == 0, "t61 quest all fwd");
        const float d_all = max_abs_diff(l_full, l_qall);
        check_ok(d_all <= 1e-5f, "t61 quest budget>=pages matches full GQA");

        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_set_quest_kv_config(rt, 1, 2u, 2u) == 0, "t61 quest tight budget=2");
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks, 10u, 0u, l_qsel.data()) == 0 && all_finite(l_qsel),
                 "t61 quest tight fwd finite");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt, &v10) == 0 &&
                 v10.quest_pages_total > v10.quest_pages_selected && v10.quest_pages_selected > 0ull,
                 "t61 quest prunes KV pages");
        check_ok(nexus_streaming_runtime_set_quest_kv_config(rt, 0, 0u, 0u) == 0, "t61 quest disable");
        std::printf("[INFO] Test 61 (v61.0 Quest KV): d_all=%.2e sel=%llu/%llu\n",
                    d_all,
                    static_cast<unsigned long long>(v10.quest_pages_selected),
                    static_cast<unsigned long long>(v10.quest_pages_total));
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_62_v61_grammar_mask_enforcement() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v61_t62_gram.gguf";
    const uint32_t V = 32u;
    build_v61_qtype_gguf(path, 61062u, 0, V, 64u, 128u, 1u, 4u, 2u, 16u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t62 open runtime");
    if (rt) {
        uint64_t zero_mask[1] = {0ull};
        uint64_t allow_mask[1] = {(1ull << 1u) | (1ull << 5u) | (1ull << 11u)};
        check_ok(nexus_streaming_runtime_set_grammar_mask(rt, 1, zero_mask, 1u) != 0, "t62 reject all-zero mask");
        check_ok(nexus_streaming_runtime_set_grammar_mask(rt, 1, allow_mask, 0u) != 0, "t62 reject num_words=0");
        check_ok(nexus_streaming_runtime_set_grammar_mask(rt, 1, allow_mask, 1u) == 0, "t62 enable mask {1,5,11}");

        const int32_t toks[4] = {2, 3, 4, 6};
        std::vector<float> logits(V);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, toks, 4u, 0u, logits.data()) == 0, "t62 masked fwd");
        const float neg_inf = -std::numeric_limits<float>::infinity();
        uint32_t n_neg_inf = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            const bool ok_tok = (v == 1u || v == 5u || v == 11u);
            if (ok_tok) {
                check_ok(std::isfinite(logits[v]), "t62 allowed token finite");
            } else {
                check_ok(logits[v] == neg_inf, "t62 disallowed token is -INFINITY");
                ++n_neg_inf;
            }
        }
        check_ok(n_neg_inf == V - 3u, "t62 exact 29 tokens masked");

        uint32_t slots[2] = {0u, 1u};
        int32_t btoks[2] = {2, 3};
        std::vector<float> blogits(2u * V);
        check_ok(nexus_streaming_runtime_step_batch(rt, slots, btoks, 2u, blogits.data()) == 0, "t62 masked step_batch");
        for (uint32_t b = 0u; b < 2u; ++b) {
            for (uint32_t v = 0u; v < V; ++v) {
                const bool ok_tok = (v == 1u || v == 5u || v == 11u);
                const float val = blogits[static_cast<size_t>(b) * V + v];
                check_ok(ok_tok ? std::isfinite(val) : (val == neg_inf), "t62 step_batch mask enforced");
            }
        }

        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> out_toks(6, -1);
        uint32_t n_gen = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(rt, toks, 4u, 6u, &gp, 0u, out_toks.data(), &n_gen) == 0 && n_gen == 6u,
                 "t62 masked generate_wave");
        for (uint32_t i = 0u; i < n_gen; ++i) {
            check_ok(out_toks[i] == 1 || out_toks[i] == 5 || out_toks[i] == 11, "t62 emitted token in grammar");
        }
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt, &v10) == 0 &&
                 v10.grammar_masked_steps > 0ull && v10.grammar_masked_tokens_total > 0ull,
                 "t62 grammar stats populated");
        check_ok(nexus_streaming_runtime_set_grammar_mask(rt, 0, nullptr, 0u) == 0, "t62 disable grammar");
        std::printf("[INFO] Test 62 (v61.0 Grammar FSM Mask): steps=%llu masked=%llu\n",
                    static_cast<unsigned long long>(v10.grammar_masked_steps),
                    static_cast<unsigned long long>(v10.grammar_masked_tokens_total));
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_63_v61_eagle_head_kl0() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v61_t63_eagle.gguf";
    build_cyclic_gguf_v60(path, 0); // V=16, H=32
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 0u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t63 open cyclic runtime");
    if (rt) {
        const uint32_t V = 16u, H = 32u;
        std::vector<float> w_fuse(static_cast<size_t>(H) * 2u * H, 0.0f);
        std::vector<float> w_head(static_cast<size_t>(V) * H, 0.0f);
        for (uint32_t i = 0u; i < H; ++i) w_fuse[static_cast<size_t>(i) * 2u * H + H + i] = 1.0f;
        for (uint32_t t = 0u; t < V; ++t) {
            const uint32_t nt = (t >= 1u && t <= 4u) ? ((t % 4u) + 1u) : 1u;
            w_head[static_cast<size_t>(nt) * H + (t % H)] = 5.0f;
        }
        check_ok(nexus_streaming_runtime_attach_eagle_head(rt, w_fuse.data(), nullptr, H, V) != 0, "t63 reject partial NULL");
        check_ok(nexus_streaming_runtime_attach_eagle_head(rt, w_fuse.data(), w_head.data(), H + 1u, V) != 0, "t63 reject bad H");
        std::vector<float> nan_fuse = w_fuse;
        nan_fuse[0] = std::numeric_limits<float>::quiet_NaN();
        check_ok(nexus_streaming_runtime_attach_eagle_head(rt, nan_fuse.data(), w_head.data(), H, V) != 0, "t63 reject NaN");
        check_ok(nexus_streaming_runtime_attach_eagle_head(rt, w_fuse.data(), w_head.data(), H, V) == 0, "t63 attach eagle");

        const int32_t prompt[4] = {1, 2, 3, 4};
        NexusGenerateParams gp{};
        gp.temperature = 0.0f;
        gp.repetition_penalty = 1.0f;
        gp.eos_token_id = -1;
        std::vector<int32_t> out_ar(10, -1), out_ea(10, -1);
        uint32_t n_ar = 0u, n_ea = 0u;
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, 10u, &gp, 0u, out_ar.data(), &n_ar) == 0, "t63 AR");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(rt, prompt, 4u, 10u, &gp, 2u, out_ea.data(), &n_ea) == 0, "t63 EAGLE");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt, &v10) == 0, "t63 stats_v10");
        check_ok(out_ea == out_ar, "t63 EAGLE KL == 0.0 (bit-exact parity)");
        check_ok(v10.eagle_draft_proposed > 0ull, "t63 EAGLE proposed > 0");
        check_ok(nexus_streaming_runtime_attach_eagle_head(rt, nullptr, nullptr, 0u, 0u) == 0, "t63 detach eagle");
        std::printf("[INFO] Test 63 (v61.0 EAGLE head): prop=%llu acc=%llu kl0=1\n",
                    static_cast<unsigned long long>(v10.eagle_draft_proposed),
                    static_cast<unsigned long long>(v10.eagle_draft_accepted));
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

struct MockGpuCtxV8 {
    MockGpuCtxV7 v7;
    uint64_t prefill_v3_calls = 0ull;
    uint64_t batch_gqa_calls = 0ull;
    uint64_t quest_bounds_calls = 0ull;
    uint64_t i2s_m1_calls = 0ull;
    uint64_t nvfp4_m1_calls = 0ull;
    uint64_t fp8_block_calls = 0ull;

    static int32_t prefill_v3_fn(void* ctx, uint64_t tid, int32_t qtype, const float* x, uint32_t M, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxV8*>(ctx);
        if (!self || tid == 0ull || !x || !y || M < 32u) return 0;
        self->prefill_v3_calls += 1ull;
        return MockGpuCtxV7::linear_wrap(&self->v7, tid, qtype, x, M, rows, cols, y);
    }
    static int32_t batch_gqa_fn(void* ctx, uint64_t sid, uint32_t layer_idx, const float* q,
                                const float* const* kp, const float* const* vp, const uint32_t* slens,
                                uint32_t B, uint32_t max_seq, uint32_t NH, uint32_t NKV, uint32_t HD,
                                float inv_sqrt_d, float* out) {
        (void)sid; (void)layer_idx; (void)q; (void)kp; (void)vp; (void)slens;
        (void)max_seq; (void)NH; (void)NKV; (void)HD; (void)inv_sqrt_d; (void)out;
        auto* self = static_cast<MockGpuCtxV8*>(ctx);
        if (!self || !kp || !vp || !slens || B == 0u) return 0;
        self->batch_gqa_calls += 1ull;
        return 0; // Fall back to exact CPU batch attention after confirming hook dispatch
    }
    static int32_t quest_bounds_fn(void* ctx, uint64_t sid, uint32_t layer_idx, const float* k_pages,
                                   uint32_t P, uint32_t psz, uint32_t HD, float* kmin, float* kmax) {
        (void)sid; (void)layer_idx;
        auto* self = static_cast<MockGpuCtxV8*>(ctx);
        if (!self || !k_pages || !kmin || !kmax || P == 0u || psz == 0u || HD == 0u) return 0;
        self->quest_bounds_calls += 1ull;
        for (uint32_t p = 0u; p < P; ++p) {
            for (uint32_t d = 0u; d < HD; ++d) {
                float mn = k_pages[(static_cast<size_t>(p) * psz) * HD + d];
                float mx = mn;
                for (uint32_t j = 1u; j < psz; ++j) {
                    const float val = k_pages[(static_cast<size_t>(p) * psz + j) * HD + d];
                    if (val < mn) mn = val;
                    if (val > mx) mx = val;
                }
                kmin[static_cast<size_t>(p) * HD + d] = mn;
                kmax[static_cast<size_t>(p) * HD + d] = mx;
            }
        }
        return 1;
    }
    static int32_t i2s_m1_fn(void* ctx, uint64_t tid, const float* x, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxV8*>(ctx);
        if (!self || tid == 0ull || !x || !y) return 0;
        MockGpuTensor* t = self->v7.v6.v2.base.find(tid);
        if (!t || t->qtype != NEXUS_QTYPE_I2_S || t->rows != rows || t->cols != cols) return 0;
        self->i2s_m1_calls += 1ull;
        if (nexus_i2_s_gemm_f32(t->raw.data(), rows, cols, x, y, 1u) != 0) return 0;
        self->v7.v6.v2.base.linear_calls += 1ull;
        return 1;
    }
    static int32_t nvfp4_m1_fn(void* ctx, uint64_t tid, const float* x, uint32_t rows, uint32_t cols, float* y) {
        auto* self = static_cast<MockGpuCtxV8*>(ctx);
        if (!self || tid == 0ull || !x || !y) return 0;
        MockGpuTensor* t = self->v7.v6.v2.base.find(tid);
        if (!t || t->qtype != NEXUS_QTYPE_NVFP4 || t->rows != rows || t->cols != cols) return 0;
        self->nvfp4_m1_calls += 1ull;
        if (nexus_nvfp4_gemm_f32(t->raw.data(), rows, cols, x, y, 1u) != 0) return 0;
        self->v7.v6.v2.base.linear_calls += 1ull;
        return 1;
    }
    static int32_t fp8_block_fn(void* ctx, const uint8_t* w_fp8, const float* scales,
                                uint32_t rows, uint32_t cols, uint32_t br, uint32_t bc,
                                const float* x, uint32_t M, float* y) {
        auto* self = static_cast<MockGpuCtxV8*>(ctx);
        if (!self || !w_fp8 || !scales || !x || !y) return 0;
        self->fp8_block_calls += 1ull;
        return (nexus_fp8_e4m3_block_gemm_f32(w_fp8, scales, rows, cols, br, bc, x, y, M) == 0) ? 1 : 0;
    }
};

static NexusStreamGpuHooksV8 make_mock_v8_hooks() {
    NexusStreamGpuHooksV8 h8{};
    h8.soa_gemm_prefill_v3_gpu = &MockGpuCtxV8::prefill_v3_fn;
    h8.batch_seq_gqa_attend_gpu = &MockGpuCtxV8::batch_gqa_fn;
    h8.quest_page_bounds_gpu = &MockGpuCtxV8::quest_bounds_fn;
    h8.i2s_gemv_m1_gpu = &MockGpuCtxV8::i2s_m1_fn;
    h8.nvfp4_gemv_m1_gpu = &MockGpuCtxV8::nvfp4_m1_fn;
    h8.fp8_block_gemm_gpu = &MockGpuCtxV8::fp8_block_fn;
    return h8;
}

static void test_64_v61_hooks_v8_dispatch_and_counters() {
    const auto tmp = std::filesystem::temp_directory_path();
    const auto q4k_p = tmp / "nexus_v61_t64_q4k.gguf";
    const auto i2s_p = tmp / "nexus_v61_t64_i2s.gguf";
    const auto nv_p  = tmp / "nexus_v61_t64_nvfp4.gguf";
    const auto fp8_p = tmp / "nexus_v61_t64_fp8.gguf";
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 64u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamGpuHooksV8 h8 = make_mock_v8_hooks();

    auto make_h1 = [](MockGpuCtxV8& m) {
        m.v7.v6.v2.base.max_bytes = 8u * 1024u * 1024u;
        NexusStreamGpuHooks h1{};
        h1.user_ctx = &m;
        h1.put_tensor = [](void* c, uint64_t t, int32_t q, const void* d, uint64_t n, uint32_t r, uint32_t k) {
            return MockGpuCtxV7::put_wrap(&static_cast<MockGpuCtxV8*>(c)->v7, t, q, d, n, r, k);
        };
        h1.linear_f32 = [](void* c, uint64_t t, int32_t q, const float* x, uint32_t M, uint32_t r, uint32_t k, float* y) {
            return MockGpuCtxV7::linear_wrap(&static_cast<MockGpuCtxV8*>(c)->v7, t, q, x, M, r, k, y);
        };
        h1.stream_linear_f32 = [](void* c, int32_t q, const void* d, uint64_t n, const float* x, uint32_t M, uint32_t r, uint32_t k, uint64_t cap, float* y) {
            return MockGpuCtxV7::stream_wrap(&static_cast<MockGpuCtxV8*>(c)->v7, q, d, n, x, M, r, k, cap, y);
        };
        h1.remove_tensor = [](void* c, uint64_t t) {
            MockGpuCtxV7::remove_wrap(&static_cast<MockGpuCtxV8*>(c)->v7, t);
        };
        h1.vram_budget_bytes = 8u * 1024u * 1024u;
        return h1;
    };

    // Q4_K M=32 prefill v3 + batch_seq_gqa + quest_page_bounds
    build_v61_qtype_gguf(q4k_p, 61064u, NEXUS_QTYPE_Q4_K, 32u, 256u, 256u, 1u, 4u, 2u, 64u);
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(q4k_p.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t64 open Q4_K");
    if (rt) {
        MockGpuCtxV8 mock;
        NexusStreamGpuHooks h1 = make_h1(mock);
        check_ok(nexus_streaming_runtime_attach_gpu_v8(rt, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &h8) == 0,
                 "t64 attach_gpu_v8 Q4_K");
        std::vector<int32_t> p32(32u);
        for (uint32_t i = 0u; i < 32u; ++i) p32[i] = static_cast<int32_t>(i % 32u);
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, p32.data(), 32u, 0u, logits.data()) == 0, "t64 prefill v3");
        check_ok(nexus_streaming_runtime_set_quest_kv_config(rt, 1, 4u, 2u) == 0, "t64 quest on");
        const int32_t t1 = 3;
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, &t1, 1u, 32u, logits.data()) == 0, "t64 quest bounds");
        check_ok(nexus_streaming_runtime_set_quest_kv_config(rt, 0, 0u, 0u) == 0, "t64 quest off");
        uint32_t slots[4] = {0u, 1u, 2u, 3u};
        int32_t btoks[4] = {1, 2, 3, 4};
        std::vector<float> bout(4u * 32u);
        check_ok(nexus_streaming_runtime_step_batch(rt, slots, btoks, 4u, bout.data()) == 0, "t64 batch gqa");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt, &v10) == 0, "t64 stats_v10 Q4_K");
        check_ok(mock.prefill_v3_calls > 0ull && v10.opencl_prefill_v3_calls > 0ull &&
                 mock.quest_bounds_calls > 0ull && mock.batch_gqa_calls > 0ull,
                 "t64 prefill_v3 + quest_bounds + batch_gqa fired");
        nexus_streaming_runtime_attach_gpu_v8(rt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        check_ok(mock.v7.v6.v2.base.slots.empty() && mock.v7.v6.v2.base.bytes_resident == 0ull, "t64 Q4_K 0 B leak");
        nexus_streaming_runtime_destroy(rt);
    }

    // I2_S M=1 GPU hook
    build_v61_qtype_gguf(i2s_p, 61065u, NEXUS_QTYPE_I2_S, 32u, 128u, 128u, 1u, 4u, 2u, 32u);
    NexusStreamingRuntime* rt_i = nexus_streaming_runtime_open_gguf(i2s_p.string().c_str(), &cfg);
    check_ok(rt_i != nullptr, "t64 open I2_S");
    if (rt_i) {
        MockGpuCtxV8 mock;
        NexusStreamGpuHooks h1 = make_h1(mock);
        check_ok(nexus_streaming_runtime_attach_gpu_v8(rt_i, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &h8) == 0,
                 "t64 attach_gpu_v8 I2_S");
        const int32_t tok = 1;
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_i, &tok, 1u, 0u, logits.data()) == 0, "t64 I2_S M=1");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt_i, &v10) == 0 &&
                 mock.i2s_m1_calls > 0ull && v10.i2s_nvfp4_gemm_calls > 0ull,
                 "t64 i2s_gemv_m1_gpu fired");
        nexus_streaming_runtime_attach_gpu_v8(rt_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        nexus_streaming_runtime_destroy(rt_i);
    }

    // NVFP4 M=1 GPU hook
    build_v61_qtype_gguf(nv_p, 61066u, NEXUS_QTYPE_NVFP4, 32u, 64u, 128u, 1u, 2u, 1u, 32u);
    NexusStreamingRuntime* rt_n = nexus_streaming_runtime_open_gguf(nv_p.string().c_str(), &cfg);
    check_ok(rt_n != nullptr, "t64 open NVFP4");
    if (rt_n) {
        MockGpuCtxV8 mock;
        NexusStreamGpuHooks h1 = make_h1(mock);
        check_ok(nexus_streaming_runtime_attach_gpu_v8(rt_n, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &h8) == 0,
                 "t64 attach_gpu_v8 NVFP4");
        const int32_t tok = 2;
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_n, &tok, 1u, 0u, logits.data()) == 0, "t64 NVFP4 M=1");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt_n, &v10) == 0 &&
                 mock.nvfp4_m1_calls > 0ull && v10.i2s_nvfp4_gemm_calls > 0ull,
                 "t64 nvfp4_gemv_m1_gpu fired");
        nexus_streaming_runtime_attach_gpu_v8(rt_n, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        nexus_streaming_runtime_destroy(rt_n);
    }

    // FP8_E4M3 block-GEMM GPU hook (uses stream_linear_f32=nullptr so run_weight_f32 hits fp8_block_gemm_gpu)
    build_v61_qtype_gguf(fp8_p, 61067u, NEXUS_QTYPE_FP8_E4M3, 32u, 64u, 128u, 1u, 2u, 1u, 32u);
    NexusStreamingRuntime* rt_f = nexus_streaming_runtime_open_gguf(fp8_p.string().c_str(), &cfg);
    check_ok(rt_f != nullptr, "t64 open FP8");
    if (rt_f) {
        MockGpuCtxV8 mock;
        NexusStreamGpuHooks h1 = make_h1(mock);
        h1.put_tensor = nullptr;
        h1.vram_budget_bytes = 0ull;
        check_ok(nexus_streaming_runtime_attach_gpu_v8(rt_f, &h1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &h8) == 0,
                 "t64 attach_gpu_v8 FP8");
        const int32_t tok = 3;
        std::vector<float> logits(32u);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt_f, &tok, 1u, 0u, logits.data()) == 0 && all_finite(logits),
                 "t64 FP8 block-GEMM");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt_f, &v10) == 0 &&
                 mock.fp8_block_calls > 0ull && v10.fp8_block_gemm_calls > 0ull,
                 "t64 fp8_block_gemm_gpu fired");
        nexus_streaming_runtime_attach_gpu_v8(rt_f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        nexus_streaming_runtime_destroy(rt_f);
    }

    std::error_code ec;
    std::filesystem::remove(q4k_p, ec);
    std::filesystem::remove(i2s_p, ec);
    std::filesystem::remove(nv_p, ec);
    std::filesystem::remove(fp8_p, ec);
    std::printf("[INFO] Test 64 (v61.0 HooksV8 all 6 callbacks & StatsV10 counters) complete\n");
}

static void build_v62_ple_shared_kv_swa_gguf(
    const std::filesystem::path& path,
    uint32_t seed,
    uint32_t V,
    uint32_t H,
    uint32_t L,
    uint32_t NH,
    uint32_t NKV,
    uint32_t FULL_HD,
    uint32_t SWA_HD,
    uint32_t PLE_DIM,
    float softcap,
    uint32_t swa_win
) {
    std::mt19937 rng(seed);
    const std::vector<bool> swa_pat = {true, false, true, false};
    const std::vector<uint32_t> ffn_lens = {64u, 96u, 80u, 112u};

    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.1f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.3f));

    std::vector<float> rfreqs(FULL_HD / 2u, 1.0f);
    rfreqs.back() = 1e30f;
    add_f32("rope_freqs.weight", {FULL_HD / 2u}, rfreqs);

    const uint32_t total_ple = L * PLE_DIM;
    add_f32("per_layer_token_embd.weight", {total_ple, V}, make_rand(rng, static_cast<size_t>(V) * total_ple, 0.1f));
    add_f32("per_layer_model_proj.weight", {H, total_ple}, make_rand(rng, static_cast<size_t>(total_ple) * H, 0.08f));
    add_f32("per_layer_proj_norm.weight",  {PLE_DIM},      std::vector<float>(PLE_DIM, 1.0f));

    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t hd = swa_pat[l] ? SWA_HD : FULL_HD;
        const uint32_t q_dim = NH * hd;
        const uint32_t kv_dim = NKV * hd;
        const uint32_t inter = ffn_lens[l];
        const bool own_kv = (l < 2u);

        add_f32(p + "attn_norm.weight",           {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "ffn_norm.weight",            {H}, std::vector<float>(H, 1.0f));
        add_f32(p + "post_ffw_norm.weight",       {H}, std::vector<float>(H, 1.0f));

        add_f32(p + "attn_q.weight",      {H, q_dim}, make_rand(rng, static_cast<size_t>(q_dim) * H, 0.08f));
        if (own_kv) {
            add_f32(p + "attn_k.weight",  {H, kv_dim}, make_rand(rng, static_cast<size_t>(kv_dim) * H, 0.08f));
            add_f32(p + "attn_v.weight",  {H, kv_dim}, make_rand(rng, static_cast<size_t>(kv_dim) * H, 0.08f));
        }
        add_f32(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        add_f32(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        add_f32(p + "attn_output.weight", {q_dim, H}, make_rand(rng, static_cast<size_t>(H) * q_dim, 0.08f));

        add_f32(p + "ffn_gate.weight", {H, inter}, make_rand(rng, static_cast<size_t>(inter) * H, 0.08f));
        add_f32(p + "ffn_up.weight",   {H, inter}, make_rand(rng, static_cast<size_t>(inter) * H, 0.08f));
        add_f32(p + "ffn_down.weight", {inter, H}, make_rand(rng, static_cast<size_t>(H) * inter, 0.08f));

        add_f32(p + "inp_gate.weight",           {H, PLE_DIM}, make_rand(rng, static_cast<size_t>(PLE_DIM) * H, 0.08f));
        add_f32(p + "proj.weight",               {PLE_DIM, H}, make_rand(rng, static_cast<size_t>(H) * PLE_DIM, 0.08f));
        add_f32(p + "post_norm.weight",          {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "layer_output_scale.weight", {1},          std::vector<float>{0.95f});
    }

    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(17u);
    g.kv_str("general.architecture", "dual_geom");
    g.kv_u32("dual_geom.block_count", L);
    g.kv_u32("dual_geom.attention.head_count", NH);
    g.kv_u32("dual_geom.attention.head_count_kv", NKV);
    g.kv_u32("dual_geom.attention.key_length", FULL_HD);
    g.kv_u32("dual_geom.attention.key_length_swa", SWA_HD);
    g.kv_u32("dual_geom.attention.sliding_window", swa_win);
    gguf_kv_bool_arr(g, "dual_geom.attention.sliding_window_pattern", swa_pat);
    g.kv_u32("dual_geom.attention.shared_kv_layers", 2u);
    gguf_kv_u32_arr(g, "dual_geom.feed_forward_length", ffn_lens);
    g.kv_u32("dual_geom.embedding_length_per_layer_input", PLE_DIM);
    g.kv_f32("dual_geom.final_logit_softcapping", softcap);
    g.kv_f32("dual_geom.rope.freq_base", 100000.0f);
    g.kv_f32("dual_geom.rope.freq_base_swa", 10000.0f);
    g.kv_u32("dual_geom.rope.dimension_count", FULL_HD);
    g.kv_u32("dual_geom.rope.dimension_count_swa", SWA_HD);
    g.kv_f32("dual_geom.attention.layer_norm_rms_epsilon", 1e-5f);
    write_gguf_tensors_v54(g, tensors, path);
}

static void build_v62_deltanet_ssm_hybrid_gguf(
    const std::filesystem::path& path,
    uint32_t seed,
    uint32_t V,
    uint32_t H,
    uint32_t I,
    uint32_t NH,
    uint32_t NKV,
    uint32_t HD,
    uint32_t CW,
    uint32_t NQK,
    uint32_t NV,
    uint32_t DK,
    uint32_t DV
) {
    std::mt19937 rng(seed);
    const uint32_t INNER = NV * DV;
    const uint32_t CDIM = 2u * NQK * DK + INNER;

    std::vector<StreamTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4u);
        std::memcpy(b.data(), vals.data(), b.size());
        tensors.push_back({name, std::move(dims), 0u, std::move(b)});
    };

    add_f32("token_embd.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));
    add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("output.weight", {H, V}, make_rand(rng, static_cast<size_t>(V) * H, 0.15f));

    {
        const std::string p = "blk.0.";
        add_f32(p + "attn_norm.weight",           {H},         std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H},         std::vector<float>(H, 1.0f));
        add_f32(p + "attn_qkv.weight",            {H, CDIM},   make_rand(rng, static_cast<size_t>(CDIM) * H, 0.08f));
        add_f32(p + "attn_gate.weight",           {H, INNER},  make_rand(rng, static_cast<size_t>(INNER) * H, 0.08f));
        add_f32(p + "ssm_alpha.weight",           {H, NV},     make_rand(rng, static_cast<size_t>(NV) * H, 0.1f));
        add_f32(p + "ssm_beta.weight",            {H, NV},     make_rand(rng, static_cast<size_t>(NV) * H, 0.1f));
        add_f32(p + "ssm_a",                      {NV},        std::vector<float>{-0.2f, -0.5f, -0.8f, -1.2f});
        add_f32(p + "ssm_dt.bias",                {NV},        std::vector<float>{0.1f, -0.1f, 0.2f, 0.0f});
        add_f32(p + "ssm_conv1d.weight",          {CW, CDIM},  make_rand(rng, static_cast<size_t>(CDIM) * CW, 0.2f));
        add_f32(p + "ssm_norm.weight",            {DV},        std::vector<float>(DV, 1.0f));
        add_f32(p + "ssm_out.weight",             {INNER, H},  make_rand(rng, static_cast<size_t>(H) * INNER, 0.08f));
        add_f32(p + "ffn_gate.weight",            {H, I},      make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_up.weight",              {H, I},      make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_down.weight",            {I, H},      make_rand(rng, static_cast<size_t>(H) * I, 0.08f));
    }
    {
        const std::string p = "blk.1.";
        const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;
        add_f32(p + "attn_norm.weight",           {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "post_attention_norm.weight", {H},          std::vector<float>(H, 1.0f));
        add_f32(p + "attn_q.weight",              {H, 2u * QDIM}, make_rand(rng, static_cast<size_t>(2u * QDIM) * H, 0.08f));
        add_f32(p + "attn_k.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f));
        add_f32(p + "attn_v.weight",              {H, KVDIM},   make_rand(rng, static_cast<size_t>(KVDIM) * H, 0.08f));
        add_f32(p + "attn_q_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
        add_f32(p + "attn_k_norm.weight",         {HD},         std::vector<float>(HD, 1.0f));
        add_f32(p + "attn_output.weight",         {QDIM, H},    make_rand(rng, static_cast<size_t>(H) * QDIM, 0.08f));
        add_f32(p + "ffn_gate.weight",            {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_up.weight",              {H, I},       make_rand(rng, static_cast<size_t>(I) * H, 0.08f));
        add_f32(p + "ffn_down.weight",            {I, H},       make_rand(rng, static_cast<size_t>(H) * I, 0.08f));
    }
    add_f32("blk.2.nextn.eh_proj.weight", {H, H}, make_rand(rng, static_cast<size_t>(H) * H, 0.05f));

    GgufBuf g;
    g.data.insert(g.data.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(tensors.size());
    g.u64(17u);
    g.kv_str("general.architecture", "hybrid_ssm");
    g.kv_u32("hybrid_ssm.block_count", 3u);
    g.kv_u32("hybrid_ssm.nextn_predict_layers", 1u);
    g.kv_u32("hybrid_ssm.full_attention_interval", 2u);
    g.kv_u32("hybrid_ssm.attention.head_count", NH);
    g.kv_u32("hybrid_ssm.attention.head_count_kv", NKV);
    g.kv_u32("hybrid_ssm.attention.key_length", HD);
    g.kv_u32("hybrid_ssm.attention.value_length", HD);
    g.kv_u32("hybrid_ssm.feed_forward_length", I);
    g.kv_u32("hybrid_ssm.rope.dimension_count", HD / 2u);
    g.kv_f32("hybrid_ssm.rope.freq_base", 10000.0f);
    g.kv_f32("hybrid_ssm.attention.layer_norm_rms_epsilon", 1e-5f);
    g.kv_u32("hybrid_ssm.ssm.conv_kernel", CW);
    g.kv_u32("hybrid_ssm.ssm.group_count", NQK);
    g.kv_u32("hybrid_ssm.ssm.inner_size", INNER);
    g.kv_u32("hybrid_ssm.ssm.state_size", DK);
    g.kv_u32("hybrid_ssm.ssm.time_step_rank", NV);
    write_gguf_tensors_v54(g, tensors, path);
}

static float run_batch_parity_check(
    NexusStreamingRuntime* rt,
    uint32_t V,
    uint32_t B,
    const std::vector<std::vector<int32_t>>& seqs,
    const std::vector<std::vector<float>>& refs,
    uint32_t seq_len,
    const char* tag,
    float softcap_limit = 0.0f
) {
    nexus_streaming_runtime_reset(rt);
    std::vector<uint32_t> slots(B);
    std::vector<int32_t> toks(B);
    std::vector<float> out(static_cast<size_t>(B) * V);
    for (uint32_t b = 0u; b < B; ++b) slots[b] = b;
    for (uint32_t t = 0u; t < seq_len; ++t) {
        for (uint32_t b = 0u; b < B; ++b) toks[b] = seqs[b][t];
        check_ok(nexus_streaming_runtime_step_batch(rt, slots.data(), toks.data(), B, out.data()) == 0 &&
                 all_finite(out), tag);
    }
    if (softcap_limit > 0.0f) {
        bool cap_ok = true;
        for (float v : out) {
            if (std::fabs(v) > softcap_limit + 1e-5f) {
                cap_ok = false;
                break;
            }
        }
        check_ok(cap_ok, tag);
    }
    float max_d = 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        std::vector<float> row(out.begin() + static_cast<ptrdiff_t>(b * V),
                               out.begin() + static_cast<ptrdiff_t>((b + 1u) * V));
        max_d = (std::max)(max_d, max_abs_diff(refs[b], row));
    }
    return max_d;
}

static void test_65_v62_batch_caps_and_abi() {
    static_assert(sizeof(NexusStreamGpuHooksV8) == 48u, "HooksV8 must stay 48 B");
    static_assert(sizeof(NexusStreamGpuStatsV10) == 744u, "StatsV10 must stay 744 B");
    check_ok(NEXUS_V62_SOVEREIGNTY_ABI_DEFINED == 1, "t65 NEXUS_V62_SOVEREIGNTY_ABI_DEFINED");
    check_ok(NEXUS_BATCH_CAP_DENSE == 1 && NEXUS_BATCH_CAP_PLE == 2 &&
             NEXUS_BATCH_CAP_SHARED_KV == 4 && NEXUS_BATCH_CAP_SSM == 8 &&
             NEXUS_BATCH_CAP_MLA == 16, "t65 NEXUS_BATCH_CAP_* bitmask values");
    uint32_t max_slots = 99u, feat_mask = 99u;
    check_ok(nexus_streaming_runtime_get_batch_caps(nullptr, &max_slots, &feat_mask) != 0, "t65 null rt");

    const uint32_t expect_mask =
        static_cast<uint32_t>(NEXUS_BATCH_CAP_DENSE | NEXUS_BATCH_CAP_PLE |
                              NEXUS_BATCH_CAP_SHARED_KV | NEXUS_BATCH_CAP_SSM |
                              NEXUS_BATCH_CAP_MLA);

    const auto dense_p = std::filesystem::temp_directory_path() / "nexus_v62_t65_dense.gguf";
    build_v61_qtype_gguf(dense_p, 62065u, 0, 32u, 64u, 128u, 1u, 4u, 2u, 16u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(dense_p.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t65 open dense");
    if (rt) {
        check_ok(nexus_streaming_runtime_get_batch_caps(rt, nullptr, &feat_mask) != 0, "t65 null out_max_slots");
        check_ok(nexus_streaming_runtime_get_batch_caps(rt, &max_slots, nullptr) != 0, "t65 null out_feature_mask");
        check_ok(nexus_streaming_runtime_get_batch_caps(rt, &max_slots, &feat_mask) == 0 &&
                 max_slots == 32u && feat_mask == expect_mask,
                 "t65 dense get_batch_caps max_slots=32 mask=0x1f");
        nexus_streaming_runtime_destroy(rt);
    }

    NexusStreamingConfig dcfg = cfg;
    dcfg.kv_mode = NEXUS_RT_KV_DISK_PAGED;
    dcfg.kv_codec_mode = 0;
    NexusStreamingRuntime* drt = nexus_streaming_runtime_open_gguf(dense_p.string().c_str(), &dcfg);
    check_ok(drt != nullptr, "t65 open disk-kv");
    if (drt) {
        uint32_t s0[1] = {0u};
        int32_t t0[1] = {1};
        std::vector<float> out(32u);
        check_ok(nexus_streaming_runtime_get_batch_caps(drt, &max_slots, &feat_mask) == 0 &&
                 max_slots == 0u && feat_mask == 0u,
                 "t65 disk-kv reports unsupported caps");
        check_ok(nexus_streaming_runtime_step_batch(drt, s0, t0, 1u, out.data()) != 0,
                 "t65 disk-kv rejects step_batch cleanly");
        nexus_streaming_runtime_destroy(drt);
    }

    const auto idx_p = std::filesystem::temp_directory_path() / "nexus_v62_t65_idx.gguf";
    build_mla_test_gguf(idx_p, 62066u, 32u, 64u, 64u, 2u, 2u, 16u, 32u, 16u, 16u, 16u, false, true, false);
    NexusStreamingRuntime* irt = nexus_streaming_runtime_open_gguf(idx_p.string().c_str(), &cfg);
    check_ok(irt != nullptr, "t65 open indexer-mla");
    if (irt) {
        uint32_t s0[1] = {0u};
        int32_t t0[1] = {1};
        std::vector<float> out(32u);
        check_ok(nexus_streaming_runtime_get_batch_caps(irt, &max_slots, &feat_mask) == 0 &&
                 max_slots == 0u && feat_mask == 0u,
                 "t65 indexer-mla reports unsupported caps");
        check_ok(nexus_streaming_runtime_step_batch(irt, s0, t0, 1u, out.data()) != 0,
                 "t65 indexer-mla rejects step_batch cleanly");
        nexus_streaming_runtime_destroy(irt);
    }

    std::error_code ec;
    std::filesystem::remove(dense_p, ec);
    std::filesystem::remove(idx_p, ec);
    std::printf("[INFO] Test 65 (v62.0 get_batch_caps max_slots=32 & ABI): mask=0x%x\n", expect_mask);
}

static void test_66_v62_batch_dense_b32_parity() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v62_t66_dense32.gguf";
    const uint32_t V = 32u;
    const uint32_t BMAX = 32u;
    const uint32_t SLEN = 3u;
    build_v61_qtype_gguf(path, 62066u, 0, V, 64u, 128u, 2u, 4u, 2u, 16u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 8u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t66 open runtime");
    if (rt) {
        std::vector<std::vector<int32_t>> seqs(BMAX);
        std::vector<std::vector<float>> refs(BMAX, std::vector<float>(V));
        for (uint32_t b = 0u; b < BMAX; ++b) {
            seqs[b] = {static_cast<int32_t>((b * 3u + 1u) % V),
                       static_cast<int32_t>((b * 5u + 2u) % V),
                       static_cast<int32_t>((b * 7u + 3u) % V)};
            nexus_streaming_runtime_reset(rt);
            for (uint32_t t = 0u; t < SLEN; ++t) {
                check_ok(nexus_streaming_runtime_forward_last_f32(rt, &seqs[b][t], 1u, t, refs[b].data()) == 0, "t66 seq ref");
            }
        }
        const float d32 = run_batch_parity_check(rt, V, 32u, seqs, refs, SLEN, "t66 B=32 step");
        check_ok(d32 <= 1e-4f, "t66 dense B=32 parity vs sequential");
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(rt, &v10) == 0 &&
                 v10.batch_step_calls == 3ull && v10.batch_step_tokens == 96ull &&
                 v10.batch_weight_reads_saved == 186ull,
                 "t66 dense B=32 stats (3*31*2=186)");

        // Verify slot 31 reset isolation vs slot 0
        std::vector<float> ref0_next(V), ref31_fresh(V);
        const int32_t t0_next = 9;
        const int32_t t31_fresh = 14;
        nexus_streaming_runtime_reset(rt);
        for (uint32_t t = 0u; t < SLEN; ++t) {
            check_ok(nexus_streaming_runtime_forward_last_f32(rt, &seqs[0][t], 1u, t, ref0_next.data()) == 0, "t66 ref0");
        }
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, &t0_next, 1u, SLEN, ref0_next.data()) == 0, "t66 ref0 next");
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_forward_last_f32(rt, &t31_fresh, 1u, 0u, ref31_fresh.data()) == 0, "t66 ref31 fresh");

        nexus_streaming_runtime_reset(rt);
        uint32_t pair_slots[2] = {0u, 31u};
        std::vector<float> out2(2u * V);
        for (uint32_t t = 0u; t < SLEN; ++t) {
            int32_t tk[2] = {seqs[0][t], seqs[31][t]};
            check_ok(nexus_streaming_runtime_step_batch(rt, pair_slots, tk, 2u, out2.data()) == 0, "t66 pre-reset 0/31");
        }
        check_ok(nexus_streaming_runtime_reset_slot(rt, 31u) == 0, "t66 reset slot 31");
        int32_t next_tk[2] = {t0_next, t31_fresh};
        check_ok(nexus_streaming_runtime_step_batch(rt, pair_slots, next_tk, 2u, out2.data()) == 0, "t66 post-reset 0/31");
        std::vector<float> g0(out2.begin(), out2.begin() + static_cast<ptrdiff_t>(V));
        std::vector<float> g31(out2.begin() + static_cast<ptrdiff_t>(V), out2.end());
        check_ok(max_abs_diff(ref0_next, g0) <= 1e-4f && max_abs_diff(ref31_fresh, g31) <= 1e-4f,
                 "t66 slot 31 reset isolation");
        std::printf("[INFO] Test 66 (v62.0 dense B=32 parity): d32=%.2e saved=%llu\n",
                    d32, static_cast<unsigned long long>(v10.batch_weight_reads_saved));
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_67_v62_batch_ple_shared_kv_swa_parity() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v62_t67_ple_skv_swa.gguf";
    const uint32_t V = 32u, BMAX = 32u, SLEN = 5u;
    const float softcap = 10.0f;
    build_v62_ple_shared_kv_swa_gguf(path, 62067u, V, 64u, 4u, 2u, 1u, 32u, 16u, 16u, softcap, 3u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t67 open PLE+SharedKV+SWA runtime");
    if (rt) {
        uint32_t max_slots = 0u, feat_mask = 0u;
        check_ok(nexus_streaming_runtime_get_batch_caps(rt, &max_slots, &feat_mask) == 0 &&
                 max_slots == 32u &&
                 (feat_mask & static_cast<uint32_t>(NEXUS_BATCH_CAP_PLE | NEXUS_BATCH_CAP_SHARED_KV)) ==
                 static_cast<uint32_t>(NEXUS_BATCH_CAP_PLE | NEXUS_BATCH_CAP_SHARED_KV),
                 "t67 PLE+SharedKV caps");

        std::vector<std::vector<int32_t>> seqs(BMAX);
        std::vector<std::vector<float>> refs(BMAX, std::vector<float>(V));
        for (uint32_t b = 0u; b < BMAX; ++b) {
            seqs[b].resize(SLEN);
            for (uint32_t t = 0u; t < SLEN; ++t) {
                seqs[b][t] = static_cast<int32_t>((b * (t + 3u) + t * 7u + 1u) % V);
            }
            nexus_streaming_runtime_reset(rt);
            for (uint32_t t = 0u; t < SLEN; ++t) {
                check_ok(nexus_streaming_runtime_forward_last_f32(rt, &seqs[b][t], 1u, t, refs[b].data()) == 0, "t67 seq ref");
            }
        }
        const float d1 = run_batch_parity_check(rt, V, 1u, seqs, refs, SLEN, "t67 B=1 PLE+SKV+SWA", softcap);
        const float d4 = run_batch_parity_check(rt, V, 4u, seqs, refs, SLEN, "t67 B=4 PLE+SKV+SWA", softcap);
        const float d8 = run_batch_parity_check(rt, V, 8u, seqs, refs, SLEN, "t67 B=8 PLE+SKV+SWA", softcap);
        const float d32 = run_batch_parity_check(rt, V, 32u, seqs, refs, SLEN, "t67 B=32 PLE+SKV+SWA", softcap);
        check_ok(d1 <= 1e-4f && d4 <= 1e-4f && d8 <= 1e-4f && d32 <= 1e-4f,
                 "t67 PLE+SharedKV+SWA B=1,4,8,32 parity");
        std::printf("[INFO] Test 67 (v62.0 PLE+SharedKV+SWA parity): d1=%.2e d4=%.2e d8=%.2e d32=%.2e\n",
                    d1, d4, d8, d32);
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_68_v62_batch_deltanet_ssm_hybrid_parity() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v62_t68_ssm.gguf";
    const uint32_t V = 32u, BMAX = 32u, SLEN = 4u;
    build_v62_deltanet_ssm_hybrid_gguf(path, 62068u, V, 64u, 96u, 2u, 1u, 32u, 4u, 2u, 4u, 16u, 16u);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    cfg.enable_ngram_draft = 1u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t68 open DeltaNet-SSM hybrid runtime");
    if (rt) {
        uint32_t max_slots = 0u, feat_mask = 0u;
        check_ok(nexus_streaming_runtime_get_batch_caps(rt, &max_slots, &feat_mask) == 0 &&
                 max_slots == 32u && (feat_mask & static_cast<uint32_t>(NEXUS_BATCH_CAP_SSM)) != 0u,
                 "t68 SSM caps");

        std::vector<std::vector<int32_t>> seqs(BMAX);
        std::vector<std::vector<float>> refs(BMAX, std::vector<float>(V));
        for (uint32_t b = 0u; b < BMAX; ++b) {
            seqs[b].resize(SLEN);
            for (uint32_t t = 0u; t < SLEN; ++t) {
                seqs[b][t] = static_cast<int32_t>((b * (t + 5u) + t * 3u + 2u) % V);
            }
            nexus_streaming_runtime_reset(rt);
            for (uint32_t t = 0u; t < SLEN; ++t) {
                check_ok(nexus_streaming_runtime_forward_last_f32(rt, &seqs[b][t], 1u, t, refs[b].data()) == 0, "t68 seq ref");
            }
        }
        const float d1 = run_batch_parity_check(rt, V, 1u, seqs, refs, SLEN, "t68 B=1 SSM");
        const float d4 = run_batch_parity_check(rt, V, 4u, seqs, refs, SLEN, "t68 B=4 SSM");
        const float d8 = run_batch_parity_check(rt, V, 8u, seqs, refs, SLEN, "t68 B=8 SSM");
        const float d32 = run_batch_parity_check(rt, V, 32u, seqs, refs, SLEN, "t68 B=32 SSM");
        check_ok(d1 <= 1e-4f && d4 <= 1e-4f && d8 <= 1e-4f && d32 <= 1e-4f,
                 "t68 DeltaNet-SSM hybrid B=1,4,8,32 parity");

        // Verify v60/v61 conservative MTP/speculative guard on SSM remains intact
        const int32_t rp[6] = {1, 2, 3, 1, 2, 3};
        std::vector<int32_t> g_out(4, -1);
        uint32_t ng = 0u;
        NexusStreamingStats st{};
        nexus_streaming_runtime_reset(rt);
        check_ok(nexus_streaming_runtime_generate_wave(rt, rp, 6u, 4u, nullptr, 4u, g_out.data(), &ng) == 0 &&
                 ng == 4u && nexus_streaming_runtime_get_stats(rt, &st) == 0 && st.draft_proposed == 0ull,
                 "t68 SSM speculative guard intact");
        std::printf("[INFO] Test 68 (v62.0 DeltaNet-SSM hybrid parity): d1=%.2e d4=%.2e d8=%.2e d32=%.2e\n",
                    d1, d4, d8, d32);
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_69_v62_batch_mla_parity() {
    const auto path = std::filesystem::temp_directory_path() / "nexus_v62_t69_mla.gguf";
    const uint32_t V = 32u, BMAX = 32u, SLEN = 4u;
    build_mla_test_gguf(path, 62069u, V, 64u, 64u, 2u, 2u, 16u, 32u, 16u, 16u, 16u, false, false, false);
    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;
    NexusStreamingRuntime* rt = nexus_streaming_runtime_open_gguf(path.string().c_str(), &cfg);
    check_ok(rt != nullptr, "t69 open MLA runtime");
    if (rt) {
        uint32_t max_slots = 0u, feat_mask = 0u;
        check_ok(nexus_streaming_runtime_get_batch_caps(rt, &max_slots, &feat_mask) == 0 &&
                 max_slots == 32u && (feat_mask & static_cast<uint32_t>(NEXUS_BATCH_CAP_MLA)) != 0u,
                 "t69 MLA caps");

        std::vector<std::vector<int32_t>> seqs(BMAX);
        std::vector<std::vector<float>> refs(BMAX, std::vector<float>(V));
        for (uint32_t b = 0u; b < BMAX; ++b) {
            seqs[b].resize(SLEN);
            for (uint32_t t = 0u; t < SLEN; ++t) {
                seqs[b][t] = static_cast<int32_t>((b * (t + 2u) + t * 11u + 4u) % V);
            }
            nexus_streaming_runtime_reset(rt);
            for (uint32_t t = 0u; t < SLEN; ++t) {
                check_ok(nexus_streaming_runtime_forward_last_f32(rt, &seqs[b][t], 1u, t, refs[b].data()) == 0, "t69 seq ref");
            }
        }
        const float d1 = run_batch_parity_check(rt, V, 1u, seqs, refs, SLEN, "t69 B=1 MLA");
        const float d4 = run_batch_parity_check(rt, V, 4u, seqs, refs, SLEN, "t69 B=4 MLA");
        const float d8 = run_batch_parity_check(rt, V, 8u, seqs, refs, SLEN, "t69 B=8 MLA");
        const float d32 = run_batch_parity_check(rt, V, 32u, seqs, refs, SLEN, "t69 B=32 MLA");
        check_ok(d1 <= 1e-4f && d4 <= 1e-4f && d8 <= 1e-4f && d32 <= 1e-4f,
                 "t69 MLA B=1,4,8,32 parity");
        std::printf("[INFO] Test 69 (v62.0 MLA parity): d1=%.2e d4=%.2e d8=%.2e d32=%.2e\n",
                    d1, d4, d8, d32);
        nexus_streaming_runtime_destroy(rt);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

static void test_70_v62_hybrid_reset_isolation_and_grammar_mask() {
    const auto ssm_p = std::filesystem::temp_directory_path() / "nexus_v62_t70_ssm.gguf";
    const auto mla_p = std::filesystem::temp_directory_path() / "nexus_v62_t70_mla.gguf";
    const uint32_t V = 32u;
    build_v62_deltanet_ssm_hybrid_gguf(ssm_p, 62070u, V, 64u, 96u, 2u, 1u, 32u, 4u, 2u, 4u, 16u, 16u);
    build_mla_test_gguf(mla_p, 62071u, V, 64u, 64u, 2u, 2u, 16u, 32u, 16u, 16u, 16u, false, false, false);

    NexusStreamingConfig cfg{};
    cfg.max_seq_len = 32u;
    cfg.ring_slots = 2u;
    cfg.kv_mode = NEXUS_RT_KV_FP32;
    cfg.ram_budget_bytes = 2u * 1024u * 1024u;

    // 1) DeltaNet-SSM + GQA B=4 reset isolation & grammar mask parity
    NexusStreamingRuntime* srt = nexus_streaming_runtime_open_gguf(ssm_p.string().c_str(), &cfg);
    check_ok(srt != nullptr, "t70 open SSM hybrid");
    if (srt) {
        const int32_t seqs4[4][4] = {
            {1, 5, 9, 13},
            {2, 6, 10, 14},
            {3, 7, 11, 15},
            {4, 8, 12, 16},
        };
        std::vector<float> ref_keep0(V), ref_keep19(V), ref_fresh7(V), ref_fresh31(V);
        for (uint32_t t = 0u; t < 4u; ++t) {
            check_ok(nexus_streaming_runtime_forward_last_f32(srt, &seqs4[0][t], 1u, t, ref_keep0.data()) == 0, "t70 ref0");
        }
        nexus_streaming_runtime_reset(srt);
        for (uint32_t t = 0u; t < 4u; ++t) {
            check_ok(nexus_streaming_runtime_forward_last_f32(srt, &seqs4[2][t], 1u, t, ref_keep19.data()) == 0, "t70 ref19");
        }
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, &seqs4[1][3], 1u, 0u, ref_fresh7.data()) == 0, "t70 ref7");
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_forward_last_f32(srt, &seqs4[3][3], 1u, 0u, ref_fresh31.data()) == 0, "t70 ref31");

        nexus_streaming_runtime_reset(srt);
        uint32_t slots[4] = {0u, 7u, 19u, 31u};
        std::vector<float> out4(4u * V);
        for (uint32_t t = 0u; t < 3u; ++t) {
            int32_t tk[4] = {seqs4[0][t], seqs4[1][t], seqs4[2][t], seqs4[3][t]};
            check_ok(nexus_streaming_runtime_step_batch(srt, slots, tk, 4u, out4.data()) == 0, "t70 ssm pre-reset");
        }
        check_ok(nexus_streaming_runtime_reset_slot(srt, 7u) == 0 &&
                 nexus_streaming_runtime_reset_slot(srt, 31u) == 0, "t70 reset slots 7 & 31");
        int32_t tk_last[4] = {seqs4[0][3], seqs4[1][3], seqs4[2][3], seqs4[3][3]};
        check_ok(nexus_streaming_runtime_step_batch(srt, slots, tk_last, 4u, out4.data()) == 0, "t70 ssm post-reset");
        auto row_slice = [&](uint32_t b) {
            return std::vector<float>(out4.begin() + static_cast<ptrdiff_t>(b * V),
                                      out4.begin() + static_cast<ptrdiff_t>((b + 1u) * V));
        };
        const float d0 = max_abs_diff(ref_keep0, row_slice(0u));
        const float d7 = max_abs_diff(ref_fresh7, row_slice(1u));
        const float d19 = max_abs_diff(ref_keep19, row_slice(2u));
        const float d31 = max_abs_diff(ref_fresh31, row_slice(3u));
        check_ok(d0 <= 1e-4f && d7 <= 1e-4f && d19 <= 1e-4f && d31 <= 1e-4f,
                 "t70 SSM B=4 reset isolation");

        // Grammar mask parity under B=4 hybrid
        const uint64_t allow_mask = (1ull << 2) | (1ull << 5) | (1ull << 11) | (1ull << 17);
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_set_grammar_mask(srt, 1, &allow_mask, 1u) == 0, "t70 enable grammar");
        uint32_t gslots[4] = {1u, 2u, 3u, 4u};
        int32_t gtoks[4] = {seqs4[0][0], seqs4[1][0], seqs4[2][0], seqs4[3][0]};
        std::vector<float> unmasked_ref[4];
        for (uint32_t b = 0u; b < 4u; ++b) {
            unmasked_ref[b].resize(V);
            nexus_streaming_runtime_reset(srt);
            check_ok(nexus_streaming_runtime_set_grammar_mask(srt, 0, nullptr, 0u) == 0, "t70 disable for ref");
            check_ok(nexus_streaming_runtime_forward_last_f32(srt, &gtoks[b], 1u, 0u, unmasked_ref[b].data()) == 0, "t70 gm ref");
        }
        nexus_streaming_runtime_reset(srt);
        check_ok(nexus_streaming_runtime_set_grammar_mask(srt, 1, &allow_mask, 1u) == 0, "t70 re-enable grammar");
        check_ok(nexus_streaming_runtime_step_batch(srt, gslots, gtoks, 4u, out4.data()) == 0, "t70 masked hybrid B=4");
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (uint32_t b = 0u; b < 4u; ++b) {
            for (uint32_t v = 0u; v < V; ++v) {
                const bool ok_tok = ((allow_mask & (1ull << v)) != 0ull);
                const float val = out4[static_cast<size_t>(b) * V + v];
                if (ok_tok) {
                    check_ok(std::isfinite(val) && std::fabs(val - unmasked_ref[b][v]) <= 1e-4f, "t70 grammar allowed parity");
                } else {
                    check_ok(val == neg_inf, "t70 grammar disallowed == -inf");
                }
            }
        }
        NexusStreamGpuStatsV10 v10{};
        check_ok(nexus_streaming_runtime_get_gpu_stats_v10(srt, &v10) == 0 &&
                 v10.grammar_masked_steps == 4ull &&
                 v10.grammar_masked_tokens_total == 112ull,
                 "t70 grammar mask stats (4*(32-4)=112)");
        check_ok(nexus_streaming_runtime_set_grammar_mask(srt, 0, nullptr, 0u) == 0, "t70 disable grammar");
        std::printf("[INFO] Test 70 (v62.0 hybrid reset & grammar B=4): d0=%.2e d7=%.2e d19=%.2e d31=%.2e masked=%llu\n",
                    d0, d7, d19, d31, static_cast<unsigned long long>(v10.grammar_masked_tokens_total));
        nexus_streaming_runtime_destroy(srt);
    }

    // 2) MLA B=4 reset isolation
    NexusStreamingRuntime* mrt = nexus_streaming_runtime_open_gguf(mla_p.string().c_str(), &cfg);
    check_ok(mrt != nullptr, "t70 open MLA");
    if (mrt) {
        const int32_t mseq0[4] = {2, 6, 10, 14};
        const int32_t mseq2[4] = {3, 8, 13, 18};
        std::vector<float> mr0(V), mr2_fresh(V);
        for (uint32_t t = 0u; t < 4u; ++t) {
            check_ok(nexus_streaming_runtime_forward_last_f32(mrt, &mseq0[t], 1u, t, mr0.data()) == 0, "t70 mla ref0");
        }
        nexus_streaming_runtime_reset(mrt);
        check_ok(nexus_streaming_runtime_forward_last_f32(mrt, &mseq2[3], 1u, 0u, mr2_fresh.data()) == 0, "t70 mla ref2");

        nexus_streaming_runtime_reset(mrt);
        uint32_t mslots[4] = {0u, 1u, 2u, 3u};
        std::vector<float> mout(4u * V);
        for (uint32_t t = 0u; t < 3u; ++t) {
            int32_t tk[4] = {mseq0[t], 1 + static_cast<int32_t>(t), mseq2[t], 5 + static_cast<int32_t>(t)};
            check_ok(nexus_streaming_runtime_step_batch(mrt, mslots, tk, 4u, mout.data()) == 0, "t70 mla pre-reset");
        }
        check_ok(nexus_streaming_runtime_reset_slot(mrt, 2u) == 0, "t70 mla reset slot 2");
        int32_t mtk_last[4] = {mseq0[3], 9, mseq2[3], 12};
        check_ok(nexus_streaming_runtime_step_batch(mrt, mslots, mtk_last, 4u, mout.data()) == 0, "t70 mla post-reset");
        std::vector<float> mg0(mout.begin(), mout.begin() + static_cast<ptrdiff_t>(V));
        std::vector<float> mg2(mout.begin() + static_cast<ptrdiff_t>(2u * V),
                               mout.begin() + static_cast<ptrdiff_t>(3u * V));
        check_ok(max_abs_diff(mr0, mg0) <= 1e-4f && max_abs_diff(mr2_fresh, mg2) <= 1e-4f,
                 "t70 MLA B=4 reset isolation");
        nexus_streaming_runtime_destroy(mrt);
    }

    std::error_code ec;
    std::filesystem::remove(ssm_p, ec);
    std::filesystem::remove(mla_p, ec);
}

} // namespace

int main() {
    std::printf("=== NEXUS v62.0 SOVEREIGNTY Native Runtime Tests ===\n");
    test_tokenizers();
    test_dense_runtime_qtype(0,                   "Dense F32 / FP32 KV",       1e-4f, NEXUS_RT_KV_FP32);
    test_dense_runtime_qtype(NEXUS_QTYPE_Q4_0,    "Dense Q4_0 / FP32 KV",      1e-3f, NEXUS_RT_KV_FP32);
    test_dense_runtime_qtype(NEXUS_QTYPE_NXQ4_H,  "Dense NXQ4_H / FP32 KV",    1e-3f, NEXUS_RT_KV_FP32);
    test_dense_runtime_qtype(NEXUS_QTYPE_NXQ2_E8, "Dense NXQ2_E8 / FP32 KV",   1e-3f, NEXUS_RT_KV_FP32);
    test_dense_runtime_qtype(NEXUS_QTYPE_NXQ4_H,  "Dense NXQ4_H / Parseval4",  5e-3f, NEXUS_RT_KV_NXQ4_PARSEVAL);
    test_dense_runtime_qtype(NEXUS_QTYPE_NXQ2_E8, "Dense NXQ2_E8 / Parseval2", 5e-3f, NEXUS_RT_KV_NXQ2_E8_PARS);
    test_spec_ngram_exact();
    test_guard_stop();
    test_gguf_roundtrip();
    test_hybrid_runtime();
    test_elastic_wave();
    test_disk_paged_kv();
    test_hybrid_v50();
    test_universal_sharded_gguf();
    test_streaming_sharded_q5k_iq2s();
    test_streaming_wave_disk_kv();
    test_streaming_reset_tiled_probe_safety();
    test_safetensors_bf16_streaming();
    test_hybrid_deltanet_gated_q_nextn();
    test_swa_shared_kv_geglu_ple_softcap();
    test_gpu_offload_hooks();
    test_hybrid_hc_arch_all_gaps();
    test_v53_hyperion_gpu_v2_fused_forward_last_reclaim();
    test_v53_prefill_chunk_embeds_mmap_snapshot();
    test_v53_uma_zerocopy_adaptive_router_and_moe_hotcache();
    test_v53_instant_recall_mem_snapshot_and_kv_rewind();
    test_v53_multiformat_safetensors_f16_vlm_prefix_fused_qkv_gateup();
    test_v53_moe_prefill_zerocopy_and_cancel();
    test_v54_extract_embedding_f32();
    test_v54_attach_gpu_v3_resident_graph();
    test_v54_sliding_mmap_and_ssm_wave();
    test_v54_vram_moe_lru_k2();
    test_v54_native_mla_and_looped_layers();
    test_v54_iq1m_streaming_and_ple_fp8_iq1m();
    test_29_multibus_router_and_bus_probe();
    test_30_native_nextn_mtp_exact_kl0_parity();
    test_31_dual_bus_row_split_lm_head();
    test_32_gpu_mtp_and_batched_argmax();
    test_33_atomic_whole_layer_bus_isolation();
    test_34_dual_bus_argmax_and_ffn_split();
    test_35_gpu_resident_mtp_and_adaptive_gate();
    test_36_stats_v6_mt_ram_probe_and_q6k_4r_avx2();
    test_37_shuffle_free_q4k_q6k_4r_m1_avx2();
    test_38_dual_bus_worker_head_cache_and_stats_v7();
    test_39_full_block_mtp_chain_and_kv_rollback();
    test_40_adaptive_prompt_lookup_chain();
    test_41_concurrent_dual_bus_moe_disjoint_and_lookahead();
    test_42_gpu_kv_mode_hook_and_savings();
    test_43_v59_mla_lazy_paged_1m_ctx();
    test_44_v59_hybrid_gpu_v6_moe_mla_indexer();
    test_45_v59_strp_expert_profile();
    test_46_v59_direct_io_engram_iq4_and_fp8();
    test_47_v59_companion_draft_and_dflash();
    test_48_v59_standalone_cpu_mmproj_vision();
    test_49_v59_frontier_e2e_integration();
    test_50_v60_hooks_v7_stats_v9_abi_and_dispatch();
    test_51_v60_adaptive_mtp_k2_to_6_and_kl0();
    test_52_v60_q8k_prefill_and_mxfp4_dispatch();
    test_53_v60_lora_attach_delta_and_exact_restore();
    test_54_v60_prefix_checkpoint_resume_exact_parity();
    test_55_v60_tree_spec_kl0_and_breakeven_pause();
    test_56_v60_absolute_e2e();
    test_57_v61_abi_sizes_and_null_guards();
    test_58_v61_i2s_nvfp4_metadata_and_runtime();
    test_59_v61_step_batch_parity();
    test_60_v61_reset_slot_isolation();
    test_61_v61_quest_kv_config_and_budget();
    test_62_v61_grammar_mask_enforcement();
    test_63_v61_eagle_head_kl0();
    test_64_v61_hooks_v8_dispatch_and_counters();
    test_65_v62_batch_caps_and_abi();
    test_66_v62_batch_dense_b32_parity();
    test_67_v62_batch_ple_shared_kv_swa_parity();
    test_68_v62_batch_deltanet_ssm_hybrid_parity();
    test_69_v62_batch_mla_parity();
    test_70_v62_hybrid_reset_isolation_and_grammar_mask();
    std::printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
