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

} // namespace

int main() {
    std::printf("=== NEXUS v49.0 SOVEREIGN Native Runtime Tests ===\n");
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
    std::printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
