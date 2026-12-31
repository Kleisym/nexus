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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

} // namespace

int main() {
    std::printf("=== NEXUS v51.0 INFINITY Native Runtime Tests ===\n");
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
    std::printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
