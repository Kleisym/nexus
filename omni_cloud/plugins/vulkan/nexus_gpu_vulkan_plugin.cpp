// NEXUS v58.0 SUPERNOVA Vulkan Compute Backend Plugin (ABI v3 + v2, default OFF).
// Uses 27 build-time compiled GLSL subgroup compute shaders via cmake/embed_spv.cmake (zero committed .spv).
// Features:
//   - Persistent scratch buffers (scratch_x, scratch_y, scratch_x_rot, scratch_ids, scratch_argmax_parts, d_e8_lut)
//   - Reusable command buffer + fence (replaces per-dispatch alloc/free + vkQueueWaitIdle)
//   - DEVICE_LOCAL weight staging buffers with host-visible staging fallback
//   - Quantized & dense formats: F16 (1), Q4_0 (2), Q8_0 (8), Q3_K (11), Q4_K (12), Q6_K (14),
//     IQ4_XS (23), BF16 (30), NXQ4_H (40), NXQ2_H (41), NXQ2_E8 (43) + FWHT-32
//   - Device primitives: rmsnorm, silu_mul, add_inplace, rope_and_kv_write, qkv_norm_rope_kv,
//     gqa_attention, deltanet_recur, argmax_rows, batch_argmax, ple_combine_norm, res_norm_chain_scaled,
//     ple_tail_chain, row_argmax_prob, kv_write_k8v4_rot, gqa_swa_attend_k8v4_rot

#include "cloud/nexus_gpu_plugin_abi.h"
#include "kernels/nexus_nxq_tables.hpp"

#include <vulkan/vulkan.h>

#if defined(NEXUS_VK_HAS_SPV) && NEXUS_VK_HAS_SPV
#include "q4_0_gemv_spv.hpp"
#include "q8_0_gemv_spv.hpp"
#include "bf16_gemv_spv.hpp"
#include "f16_gemv_spv.hpp"
#include "q4_k_gemv_spv.hpp"
#include "q6_k_gemv_spv.hpp"
#include "iq4_xs_gemv_spv.hpp"
#include "q3_k_gemv_spv.hpp"
#include "rmsnorm_spv.hpp"
#include "silu_mul_spv.hpp"
#include "add_inplace_spv.hpp"
#include "fwht32_spv.hpp"
#include "nxq4_h_gemv_spv.hpp"
#include "nxq2_h_gemv_spv.hpp"
#include "nxq2_e8_gemv_spv.hpp"
#include "rope_kv_spv.hpp"
#include "qkv_norm_rope_kv_spv.hpp"
#include "gqa_attn_spv.hpp"
#include "deltanet_recur_spv.hpp"
#include "argmax_spv.hpp"
#include "batch_argmax_spv.hpp"
#include "ple_combine_norm_spv.hpp"
#include "res_norm_chain_scaled_spv.hpp"
#include "ple_tail_chain_spv.hpp"
#include "row_argmax_prob_spv.hpp"
#include "kv_write_k8v4_rot_spv.hpp"
#include "gqa_swa_attend_k8v4_rot_spv.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define NEXUS_PLUGIN_API extern "C" __declspec(dllexport)
#else
#define NEXUS_PLUGIN_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

// v58.0 SUPERNOVA compute shader registry (27 shaders total; compiled at build time, zero committed .spv).
[[maybe_unused]] constexpr const char* kVkShaderRegistry[] = {
    "q4_0_gemv", "q8_0_gemv", "bf16_gemv", "f16_gemv",
    "q4_k_gemv", "q6_k_gemv", "iq4_xs_gemv", "q3_k_gemv",
    "rmsnorm", "silu_mul", "add_inplace", "fwht32",
    "nxq4_h_gemv", "nxq2_h_gemv", "nxq2_e8_gemv",
    "rope_kv", "qkv_norm_rope_kv", "gqa_attn", "deltanet_recur",
    "argmax", "batch_argmax",
    "ple_combine_norm", "res_norm_chain_scaled",
    "ple_tail_chain", "row_argmax_prob",
    "kv_write_k8v4_rot", "gqa_swa_attend_k8v4_rot"
};
static_assert(sizeof(kVkShaderRegistry) / sizeof(kVkShaderRegistry[0]) == 27u,
              "NEXUS v58.0 SUPERNOVA Vulkan plugin must register 27 shaders");

static void set_err(char* err_buf, uint32_t err_cap, const std::string& msg) noexcept {
    if (!err_buf || err_cap == 0u) return;
    std::snprintf(err_buf, err_cap, "%s", msg.c_str());
}

static inline bool vk_is_nxq(int32_t qtype) noexcept {
    return qtype == 40 || qtype == 41 || qtype == 43;
}

static inline uint64_t vk_quant_row_bytes(int32_t qtype, uint32_t cols) noexcept {
    if (qtype == 1 || qtype == 30) return static_cast<uint64_t>(cols) * 2ull;
    if (qtype == 2 || qtype == 40) return static_cast<uint64_t>(cols / 32u) * 18ull;
    if (qtype == 8) return static_cast<uint64_t>(cols / 32u) * 34ull;
    if (qtype == 11) return static_cast<uint64_t>(cols / 256u) * 110ull;
    if (qtype == 12) return static_cast<uint64_t>(cols / 256u) * 144ull;
    if (qtype == 14) return static_cast<uint64_t>(cols / 256u) * 210ull;
    if (qtype == 23) return static_cast<uint64_t>(cols / 256u) * 136ull;
    if (qtype == 41 || qtype == 43) return static_cast<uint64_t>(cols / 32u) * 10ull;
    return 0ull;
}

static inline bool vk_quant_valid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    if (qtype == 1 || qtype == 30) return true;
    if (qtype == 2 || qtype == 8 || qtype == 40 || qtype == 41 || qtype == 43) {
        return (cols % 32u) == 0u;
    }
    if (qtype == 11 || qtype == 12 || qtype == 14 || qtype == 23) {
        return cols >= 256u && (cols % 256u) == 0u;
    }
    return false;
}

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    size_t bytes = 0u;
    void* mapped = nullptr;
    bool device_local = false;
};

struct VkQuantTensor {
    int32_t qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    VkBuf storage{};
};

struct VkPipe {
    VkShaderModule mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t num_bindings = 0u;
};

struct VulkanCtx {
    std::mutex mu;
    bool ready = false;
    uint32_t device_index = 0u;
    uint32_t compute_family = 0u;
    uint64_t vram_total = 0ull;
    uint64_t vram_budget = 0ull;
    uint64_t vram_used = 0ull;
    uint64_t gemm_calls = 0ull;
    uint64_t next_buf_id = 1ull;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue compute_queue = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkFence cmd_fence = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPipe p_q4{}, p_q8{}, p_rms{}, p_silu{}, p_add{}, p_fwht{};
    VkPipe p_nxq4{}, p_nxq2{}, p_nxq2_e8{}, p_rope{}, p_gqa{}, p_argmax{};
    VkPipe p_bf16{}, p_f16{}, p_q4k{}, p_q6k{}, p_iq4xs{}, p_q3k{}, p_deltanet{};
    VkPipe p_qkv_norm_rope_kv{}, p_batch_argmax{};
    VkPipe p_ple_combine_norm{}, p_res_norm_chain_scaled{};
    VkPipe p_ple_tail_chain{}, p_row_argmax_prob{};
    VkPipe p_kv_write_k8v4_rot{}, p_gqa_swa_attend_k8v4_rot{};
    VkBuf scratch_x{}, scratch_y{}, scratch_x_rot{}, scratch_ids{}, scratch_argmax_parts{}, d_e8_lut{};
    std::unordered_map<uint64_t, VkQuantTensor> quant_tensors;
    std::unordered_map<uint64_t, VkBuf> f32_bufs;
    std::unordered_map<uint64_t, VkBuf> bf16_bufs;
    std::unordered_map<uint64_t, VkBuf> u32_bufs;

    void destroy_buf(VkBuf& b) noexcept {
        if (device == VK_NULL_HANDLE) return;
        if (b.mapped && b.mem != VK_NULL_HANDLE) { vkUnmapMemory(device, b.mem); b.mapped = nullptr; }
        if (b.buf != VK_NULL_HANDLE) { vkDestroyBuffer(device, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem != VK_NULL_HANDLE) { vkFreeMemory(device, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        b.bytes = 0u;
        b.device_local = false;
    }

    void destroy_pipe(VkPipe& p) noexcept {
        if (device == VK_NULL_HANDLE) return;
        if (p.pipe != VK_NULL_HANDLE) { vkDestroyPipeline(device, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
        if (p.layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
        if (p.dsl != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
        if (p.mod != VK_NULL_HANDLE) { vkDestroyShaderModule(device, p.mod, nullptr); p.mod = VK_NULL_HANDLE; }
        p.num_bindings = 0u;
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const noexcept {
        for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        return UINT32_MAX;
    }

    bool submit_and_wait_fence() noexcept {
        if (cmd_buf == VK_NULL_HANDLE || cmd_fence == VK_NULL_HANDLE) return false;
        (void)vkResetFences(device, 1u, &cmd_fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd_buf;
        if (vkQueueSubmit(compute_queue, 1u, &si, cmd_fence) != VK_SUCCESS) return false;
        return vkWaitForFences(device, 1u, &cmd_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool create_host_buf(size_t bytes, const void* init, VkBuf& out, VkBufferUsageFlags extra_usage = 0u) noexcept {
        const size_t alloc_b = std::max<size_t>((bytes + 3u) & ~size_t(3u), 16u);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = alloc_b;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra_usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, out.buf, &mr);
        const uint32_t mt = find_mem_type(mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) { destroy_buf(out); return false; }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(device, &mai, nullptr, &out.mem) != VK_SUCCESS ||
            vkBindBufferMemory(device, out.buf, out.mem, 0u) != VK_SUCCESS ||
            vkMapMemory(device, out.mem, 0u, alloc_b, 0u, &out.mapped) != VK_SUCCESS) {
            destroy_buf(out);
            return false;
        }
        out.bytes = bytes;
        out.device_local = false;
        if (init && bytes > 0u) std::memcpy(out.mapped, init, bytes);
        else std::memset(out.mapped, 0, alloc_b);
        return true;
    }

    // Stages weights into DEVICE_LOCAL VRAM via host-visible staging buffer; falls back to host-visible if unavailable.
    bool create_device_buf_staged(size_t bytes, const void* init, VkBuf& out) noexcept {
        const size_t alloc_b = std::max<size_t>((bytes + 3u) & ~size_t(3u), 16u);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = alloc_b;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &out.buf) == VK_SUCCESS) {
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(device, out.buf, &mr);
            const uint32_t mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt != UINT32_MAX) {
                VkMemoryAllocateInfo mai{};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize = mr.size;
                mai.memoryTypeIndex = mt;
                if (vkAllocateMemory(device, &mai, nullptr, &out.mem) == VK_SUCCESS &&
                    vkBindBufferMemory(device, out.buf, out.mem, 0u) == VK_SUCCESS) {
                    out.bytes = bytes;
                    out.device_local = true;
                    if (!init || bytes == 0u) return true;
                    VkBuf stg{};
                    if (create_host_buf(bytes, init, stg)) {
                        (void)vkResetCommandBuffer(cmd_buf, 0u);
                        VkCommandBufferBeginInfo cbbi{};
                        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                        bool ok = (vkBeginCommandBuffer(cmd_buf, &cbbi) == VK_SUCCESS);
                        if (ok) {
                            VkBufferCopy cp{0u, 0u, alloc_b};
                            vkCmdCopyBuffer(cmd_buf, stg.buf, out.buf, 1u, &cp);
                            ok = (vkEndCommandBuffer(cmd_buf) == VK_SUCCESS) && submit_and_wait_fence();
                        }
                        destroy_buf(stg);
                        if (ok) return true;
                    }
                }
            }
            destroy_buf(out);
        }
        return create_host_buf(bytes, init, out);
    }

    bool ensure_scratch(VkBuf& b, size_t need) noexcept {
        if (b.buf != VK_NULL_HANDLE && b.bytes >= need) return true;
        destroy_buf(b);
        return create_host_buf(std::max<size_t>(need, 64u * 1024u), nullptr, b);
    }

    bool create_pipe(const uint32_t* code, size_t code_bytes, uint32_t num_bindings, uint32_t push_bytes, VkPipe& out) noexcept {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code_bytes;
        smci.pCode = code;
        if (vkCreateShaderModule(device, &smci, nullptr, &out.mod) != VK_SUCCESS) return false;
        std::vector<VkDescriptorSetLayoutBinding> bs(num_bindings);
        for (uint32_t i = 0u; i < num_bindings; ++i) {
            bs[i].binding = i;
            bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bs[i].descriptorCount = 1u;
            bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dlci{};
        dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dlci.bindingCount = num_bindings;
        dlci.pBindings = bs.data();
        if (vkCreateDescriptorSetLayout(device, &dlci, nullptr, &out.dsl) != VK_SUCCESS) { destroy_pipe(out); return false; }
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0u;
        pcr.size = push_bytes;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &out.dsl;
        plci.pushConstantRangeCount = push_bytes ? 1u : 0u;
        plci.pPushConstantRanges = push_bytes ? &pcr : nullptr;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &out.layout) != VK_SUCCESS) { destroy_pipe(out); return false; }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.layout = out.layout;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = out.mod;
        cpci.stage.pName = "main";
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &out.pipe) != VK_SUCCESS) {
            destroy_pipe(out);
            return false;
        }
        out.num_bindings = num_bindings;
        return true;
    }

    bool dispatch_n(const VkPipe& p, const VkBuf* const* bufs, uint32_t nb,
                    const void* pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) noexcept {
        if (p.pipe == VK_NULL_HANDLE || nb != p.num_bindings || nb > 10u ||
            desc_pool == VK_NULL_HANDLE || cmd_buf == VK_NULL_HANDLE || cmd_fence == VK_NULL_HANDLE) {
            return false;
        }
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &dsai, &ds) != VK_SUCCESS) return false;
        VkDescriptorBufferInfo bi[10]{};
        VkWriteDescriptorSet ws[10]{};
        for (uint32_t i = 0u; i < nb; ++i) {
            bi[i] = {bufs[i]->buf, 0u, VK_WHOLE_SIZE};
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds;
            ws[i].dstBinding = i;
            ws[i].descriptorCount = 1u;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(device, nb, ws, 0u, nullptr);

        (void)vkResetCommandBuffer(cmd_buf, 0u);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        bool ok = (vkBeginCommandBuffer(cmd_buf, &cbbi) == VK_SUCCESS);
        if (ok) {
            vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0u, 1u, &ds, 0u, nullptr);
            if (pc && pc_bytes > 0u) vkCmdPushConstants(cmd_buf, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, pc_bytes, pc);
            vkCmdDispatch(cmd_buf, gx, gy, gz);
            ok = (vkEndCommandBuffer(cmd_buf) == VK_SUCCESS) && submit_and_wait_fence();
        }
        (void)vkFreeDescriptorSets(device, desc_pool, 1u, &ds);
        return ok;
    }

    bool dispatch3(const VkPipe& p, const VkBuf& b0, const VkBuf& b1, const VkBuf& b2,
                   const void* pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) noexcept {
        const VkBuf* bs[3]{&b0, &b1, &b2};
        return dispatch_n(p, bs, 3u, pc, pc_bytes, gx, gy, gz);
    }

    bool dispatch_fwht32(const VkBuf& src_x, const VkBuf& dst_x_rot, uint32_t M, uint32_t K) noexcept {
        if (p_fwht.pipe == VK_NULL_HANDLE || (K & 31u) != 0u) return false;
        const uint32_t total_blocks = M * (K >> 5u);
        const VkBuf* bs[2]{&src_x, &dst_x_rot};
        return dispatch_n(p_fwht, bs, 2u, &total_blocks, sizeof(total_blocks),
                          (total_blocks + 7u) / 8u, 1u, 1u);
    }

    bool dispatch_deltanet_recur(const VkBuf& qkv, const VkBuf& z,
                                 const VkBuf& alpha, const VkBuf& beta,
                                 const VkBuf& ssm_a, const VkBuf* dt_bias, const VkBuf* ssm_norm,
                                 const VkBuf& s_state_in, const VkBuf& s_state_out, const VkBuf& out_y,
                                 uint32_t M, uint32_t nqk, uint32_t nv, uint32_t dk, uint32_t dv,
                                 float rms_eps, bool a_is_log) noexcept {
        if (p_deltanet.pipe == VK_NULL_HANDLE || M == 0u || nqk == 0u || nv == 0u ||
            dk == 0u || dv == 0u || dk > 256u || dv > 256u) {
            return false;
        }
        const VkBuf& dtb = dt_bias ? *dt_bias : ssm_a;
        const VkBuf& nrm = ssm_norm ? *ssm_norm : ssm_a;
        struct {
            uint32_t M, nqk, nv, dk, dv;
            float rms_eps;
            uint32_t a_is_log, has_dt_bias, has_norm;
        } pc{M, nqk, nv, dk, dv, rms_eps, a_is_log ? 1u : 0u, dt_bias ? 1u : 0u, ssm_norm ? 1u : 0u};
        const VkBuf* bs[10]{&qkv, &z, &alpha, &beta, &ssm_a, &dtb, &nrm, &s_state_in, &s_state_out, &out_y};
        return dispatch_n(p_deltanet, bs, 10u, &pc, sizeof(pc), nv, 1u, 1u);
    }

    bool dispatch_qkv_norm_rope_kv(const VkBuf& q, const VkBuf& k, const VkBuf& v,
                                   const VkBuf* q_norm_w, const VkBuf* k_norm_w, const VkBuf* v_norm_w,
                                   const VkBuf* cos_tbl, const VkBuf* sin_tbl,
                                   const VkBuf& k_cache, const VkBuf& v_cache,
                                   uint32_t M, uint32_t pos_offset, uint32_t n_heads, uint32_t n_kv_heads,
                                   uint32_t head_dim, uint32_t max_seq, uint32_t rope_dim, uint32_t rope_stride,
                                   float eps, float rope_theta, bool interleaved,
                                   bool apply_q_norm, bool apply_k_norm, bool apply_v_norm,
                                   bool apply_rope, bool use_rope_tables) noexcept {
        if (p_qkv_norm_rope_kv.pipe == VK_NULL_HANDLE || M == 0u || head_dim == 0u ||
            n_kv_heads > (UINT32_MAX / 2u) || n_heads > (UINT32_MAX - 2u * n_kv_heads)) {
            return false;
        }
        const uint32_t total_h = n_heads + 2u * n_kv_heads;
        if (total_h == 0u || total_h > props.limits.maxComputeWorkGroupCount[0] ||
            M > props.limits.maxComputeWorkGroupCount[1]) {
            return false;
        }
        const uint32_t eff_dim = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
        if (use_rope_tables && (!cos_tbl || !sin_tbl)) return false;
        if (apply_rope && use_rope_tables && rope_stride < (eff_dim >> 1u)) return false;
        const VkBuf& qnw = q_norm_w ? *q_norm_w : q;
        const VkBuf& knw = k_norm_w ? *k_norm_w : k;
        const VkBuf& vnw = v_norm_w ? *v_norm_w : v;
        const VkBuf& ct = cos_tbl ? *cos_tbl : q;
        const VkBuf& st = sin_tbl ? *sin_tbl : q;
        const uint32_t flags =
            (interleaved ? (1u << 0) : 0u) |
            (apply_q_norm ? (1u << 1) : 0u) |
            (apply_k_norm ? (1u << 2) : 0u) |
            (apply_v_norm ? (1u << 3) : 0u) |
            ((q_norm_w != nullptr) ? (1u << 4) : 0u) |
            ((k_norm_w != nullptr) ? (1u << 5) : 0u) |
            ((v_norm_w != nullptr) ? (1u << 6) : 0u) |
            (apply_rope ? (1u << 7) : 0u) |
            (use_rope_tables ? (1u << 8) : 0u);
        struct PushParams {
            uint32_t M, pos_offset, n_heads, n_kv_heads, head_dim, max_seq, rope_dim, rope_stride;
            float eps, rope_theta;
            uint32_t flags;
        } pc{M, pos_offset, n_heads, n_kv_heads, head_dim, max_seq, rope_dim, rope_stride, eps, rope_theta, flags};
        static_assert(sizeof(PushParams) == 44u, "qkv_norm_rope_kv push constants must be 44 bytes");
        const VkBuf* bs[10]{&q, &k, &v, &qnw, &knw, &vnw, &ct, &st, &k_cache, &v_cache};
        return dispatch_n(p_qkv_norm_rope_kv, bs, 10u, &pc, sizeof(pc), total_h, M, 1u);
    }

    bool dispatch_batch_argmax(const VkBuf& logits, const VkBuf& out_pairs, uint32_t M, uint32_t V) noexcept {
        if (p_batch_argmax.pipe == VK_NULL_HANDLE || M == 0u || V == 0u ||
            M > props.limits.maxComputeWorkGroupCount[1]) {
            return false;
        }
        if (static_cast<uint64_t>(out_pairs.bytes) < static_cast<uint64_t>(M) * 8ull ||
            static_cast<uint64_t>(logits.bytes) < static_cast<uint64_t>(M) * static_cast<uint64_t>(V) * sizeof(float)) {
            return false;
        }
        const uint32_t pc[2]{M, V};
        const VkBuf* bs[2]{&logits, &out_pairs};
        return dispatch_n(p_batch_argmax, bs, 2u, pc, sizeof(pc), 1u, M, 1u);
    }

    bool dispatch_ple_combine_norm(const VkBuf& proj_in, const VkBuf& ple_tok_in,
                                   const VkBuf* norm_w, const VkBuf& ple_out,
                                   uint32_t M, uint32_t L, uint32_t PD, float eps) noexcept {
        if (p_ple_combine_norm.pipe == VK_NULL_HANDLE || M == 0u || L == 0u || PD == 0u ||
            L > props.limits.maxComputeWorkGroupCount[0] ||
            M > props.limits.maxComputeWorkGroupCount[1]) {
            return false;
        }
        if (static_cast<uint64_t>(M) > (UINT32_MAX / static_cast<uint64_t>(L))) return false;
        const uint64_t ml = static_cast<uint64_t>(M) * static_cast<uint64_t>(L);
        if (ml > (UINT32_MAX / static_cast<uint64_t>(PD))) return false;
        const uint64_t total_bytes = ml * static_cast<uint64_t>(PD) * sizeof(float);
        if (static_cast<uint64_t>(proj_in.bytes) < total_bytes ||
            static_cast<uint64_t>(ple_tok_in.bytes) < total_bytes ||
            static_cast<uint64_t>(ple_out.bytes) < total_bytes ||
            (norm_w != nullptr && static_cast<uint64_t>(norm_w->bytes) < static_cast<uint64_t>(PD) * sizeof(float))) {
            return false;
        }
        const VkBuf& nw = norm_w ? *norm_w : proj_in;
        struct PushParams {
            uint32_t M, L, PD;
            float eps;
            uint32_t has_norm_w;
        } pc{M, L, PD, eps, norm_w ? 1u : 0u};
        static_assert(sizeof(PushParams) == 20u, "ple_combine_norm push constants must be 20 bytes");
        const VkBuf* bs[4]{&proj_in, &ple_tok_in, &nw, &ple_out};
        return dispatch_n(p_ple_combine_norm, bs, 4u, &pc, sizeof(pc), L, M, 1u);
    }

    bool dispatch_res_norm_chain_scaled(const VkBuf& dst_x, const VkBuf& src_sub,
                                        const VkBuf* w_post, const VkBuf* w_next,
                                        const VkBuf& out_h, uint32_t M, uint32_t H,
                                        float eps, float out_scale, bool has_post_norm) noexcept {
        if (p_res_norm_chain_scaled.pipe == VK_NULL_HANDLE || M == 0u || H == 0u ||
            M > props.limits.maxComputeWorkGroupCount[0]) {
            return false;
        }
        if (static_cast<uint64_t>(M) > (UINT32_MAX / static_cast<uint64_t>(H))) return false;
        const uint64_t total_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(H) * sizeof(float);
        const bool use_post_w = has_post_norm && (w_post != nullptr);
        if (static_cast<uint64_t>(dst_x.bytes) < total_bytes ||
            static_cast<uint64_t>(src_sub.bytes) < total_bytes ||
            static_cast<uint64_t>(out_h.bytes) < total_bytes ||
            (use_post_w && static_cast<uint64_t>(w_post->bytes) < static_cast<uint64_t>(H) * sizeof(float)) ||
            (w_next != nullptr && static_cast<uint64_t>(w_next->bytes) < static_cast<uint64_t>(H) * sizeof(float))) {
            return false;
        }
        const VkBuf& wp = use_post_w ? *w_post : src_sub;
        const VkBuf& wn = w_next ? *w_next : src_sub;
        struct PushParams {
            uint32_t M, H;
            float eps, out_scale;
            uint32_t has_post_norm, has_post_w, has_next_w;
        } pc{M, H, eps, out_scale, has_post_norm ? 1u : 0u, use_post_w ? 1u : 0u, w_next ? 1u : 0u};
        static_assert(sizeof(PushParams) == 28u, "res_norm_chain_scaled push constants must be 28 bytes");
        const VkBuf* bs[5]{&dst_x, &src_sub, &wp, &wn, &out_h};
        return dispatch_n(p_res_norm_chain_scaled, bs, 5u, &pc, sizeof(pc), M, 1u, 1u);
    }

    bool dispatch_ple_tail_chain(const VkBuf& dst_x, const VkBuf& ple_p,
                                 const VkBuf* ple_post_w, const VkBuf* next_attn_w,
                                 const VkBuf& out_h, uint32_t M, uint32_t H,
                                 float rms_eps, float layer_output_scale,
                                 bool has_ple_post_norm, bool has_next_attn_norm) noexcept {
        if (p_ple_tail_chain.pipe == VK_NULL_HANDLE || M == 0u || H == 0u ||
            M > props.limits.maxComputeWorkGroupCount[0]) {
            return false;
        }
        if (static_cast<uint64_t>(M) > (UINT32_MAX / static_cast<uint64_t>(H))) return false;
        const uint64_t total_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(H) * sizeof(float);
        const bool use_post_w = has_ple_post_norm && (ple_post_w != nullptr);
        const bool use_next_w = has_next_attn_norm && (next_attn_w != nullptr);
        if (static_cast<uint64_t>(dst_x.bytes) < total_bytes ||
            static_cast<uint64_t>(ple_p.bytes) < total_bytes ||
            (has_next_attn_norm && static_cast<uint64_t>(out_h.bytes) < total_bytes) ||
            (use_post_w && static_cast<uint64_t>(ple_post_w->bytes) < static_cast<uint64_t>(H) * sizeof(float)) ||
            (use_next_w && static_cast<uint64_t>(next_attn_w->bytes) < static_cast<uint64_t>(H) * sizeof(float))) {
            return false;
        }
        const VkBuf& wp = use_post_w ? *ple_post_w : ple_p;
        const VkBuf& wn = use_next_w ? *next_attn_w : ple_p;
        struct PushParams {
            uint32_t M, H;
            float rms_eps, layer_output_scale;
            uint32_t has_ple_post_norm, has_ple_post_w, has_next_attn_norm, has_next_attn_w;
        } pc{
            M, H, rms_eps, layer_output_scale,
            has_ple_post_norm ? 1u : 0u, use_post_w ? 1u : 0u,
            has_next_attn_norm ? 1u : 0u, use_next_w ? 1u : 0u
        };
        static_assert(sizeof(PushParams) == 32u, "ple_tail_chain push constants must be 32 bytes");
        const VkBuf* bs[5]{&dst_x, &ple_p, &wp, &wn, &out_h};
        return dispatch_n(p_ple_tail_chain, bs, 5u, &pc, sizeof(pc), M, 1u, 1u);
    }

    bool dispatch_row_argmax_prob(const VkBuf& logits, const VkBuf& out_results,
                                  uint32_t M, uint32_t V) noexcept {
        if (p_row_argmax_prob.pipe == VK_NULL_HANDLE || M == 0u || V == 0u ||
            V > 0x7FFFFFFEu || M > props.limits.maxComputeWorkGroupCount[1]) {
            return false;
        }
        const uint64_t logits_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(V) * sizeof(float);
        const uint64_t out_bytes = static_cast<uint64_t>(M) * 12ull;
        if (static_cast<uint64_t>(logits.bytes) < logits_bytes ||
            static_cast<uint64_t>(out_results.bytes) < out_bytes) {
            return false;
        }
        const uint32_t n_parts = std::min<uint32_t>(64u, (V + 255u) / 256u);
        if (n_parts == 0u || n_parts > props.limits.maxComputeWorkGroupCount[0]) return false;
        const size_t part_bytes = static_cast<size_t>(M) * static_cast<size_t>(n_parts) * 16u;
        if (!ensure_scratch(scratch_argmax_parts, part_bytes)) return false;
        struct PushParams {
            uint32_t M, V, n_parts, stage;
        } pc0{M, V, n_parts, 0u};
        static_assert(sizeof(PushParams) == 16u, "row_argmax_prob push constants must be 16 bytes");
        const VkBuf* bs[3]{&logits, &scratch_argmax_parts, &out_results};
        if (!dispatch_n(p_row_argmax_prob, bs, 3u, &pc0, sizeof(pc0), n_parts, M, 1u)) return false;
        if (n_parts > 1u) {
            const PushParams pc1{M, V, n_parts, 1u};
            return dispatch_n(p_row_argmax_prob, bs, 3u, &pc1, sizeof(pc1), 1u, M, 1u);
        }
        return true;
    }

    bool dispatch_kv_write_k8v4_rot(const VkBuf& k_in, const VkBuf& v_in,
                                    const VkBuf& k_q, const VkBuf& k_s,
                                    const VkBuf& v_q, const VkBuf& v_s,
                                    uint32_t M, uint32_t pos_offset,
                                    uint32_t n_kv_heads, uint32_t head_dim,
                                    uint32_t max_seq) noexcept {
        if (p_kv_write_k8v4_rot.pipe == VK_NULL_HANDLE || M == 0u || n_kv_heads == 0u ||
            max_seq == 0u || head_dim == 0u || (head_dim & 31u) != 0u ||
            pos_offset > max_seq || M > (max_seq - pos_offset)) {
            return false;
        }
        const uint32_t n_blk = head_dim >> 5u;
        if (n_kv_heads > (UINT32_MAX / n_blk)) return false;
        const uint32_t gx = n_kv_heads * n_blk;
        if (gx > props.limits.maxComputeWorkGroupCount[0] ||
            M > props.limits.maxComputeWorkGroupCount[1]) {
            return false;
        }
        const uint64_t in_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(n_kv_heads) *
                                  static_cast<uint64_t>(head_dim) * sizeof(float);
        const uint64_t cache_blks = static_cast<uint64_t>(n_kv_heads) *
                                    static_cast<uint64_t>(max_seq) * static_cast<uint64_t>(n_blk);
        if (static_cast<uint64_t>(k_in.bytes) < in_bytes ||
            static_cast<uint64_t>(v_in.bytes) < in_bytes ||
            static_cast<uint64_t>(k_q.bytes) < cache_blks * 32ull ||
            static_cast<uint64_t>(k_s.bytes) < cache_blks * 4ull ||
            static_cast<uint64_t>(v_q.bytes) < cache_blks * 16ull ||
            static_cast<uint64_t>(v_s.bytes) < cache_blks * 4ull) {
            return false;
        }
        struct PushParams {
            uint32_t M, pos_offset, n_kv_heads, head_dim, max_seq;
        } pc{M, pos_offset, n_kv_heads, head_dim, max_seq};
        static_assert(sizeof(PushParams) == 20u, "kv_write_k8v4_rot push constants must be 20 bytes");
        const VkBuf* bs[6]{&k_in, &v_in, &k_q, &k_s, &v_q, &v_s};
        return dispatch_n(p_kv_write_k8v4_rot, bs, 6u, &pc, sizeof(pc), gx, M, 1u);
    }

    bool dispatch_gqa_swa_attend_k8v4_rot(const VkBuf& q,
                                          const VkBuf& k_q, const VkBuf& k_s,
                                          const VkBuf& v_q, const VkBuf& v_s,
                                          const VkBuf* q_gate, const VkBuf& out,
                                          uint32_t M, uint32_t pos_offset,
                                          uint32_t n_heads, uint32_t n_kv_heads,
                                          uint32_t head_dim, uint32_t max_seq,
                                          uint32_t win, float inv_sqrt_d,
                                          bool is_gated_q) noexcept {
        if (p_gqa_swa_attend_k8v4_rot.pipe == VK_NULL_HANDLE || M == 0u ||
            n_heads == 0u || n_kv_heads == 0u || max_seq == 0u ||
            head_dim == 0u || head_dim > 512u || (head_dim & 31u) != 0u ||
            pos_offset > max_seq || M > (max_seq - pos_offset) ||
            n_heads > props.limits.maxComputeWorkGroupCount[0] ||
            M > props.limits.maxComputeWorkGroupCount[1]) {
            return false;
        }
        if (is_gated_q && q_gate == nullptr) return false;
        const uint64_t q_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(n_heads) *
                                 static_cast<uint64_t>(head_dim) * sizeof(float);
        const uint64_t cache_blks = static_cast<uint64_t>(n_kv_heads) *
                                    static_cast<uint64_t>(max_seq) *
                                    static_cast<uint64_t>(head_dim >> 5u);
        if (static_cast<uint64_t>(q.bytes) < q_bytes ||
            static_cast<uint64_t>(out.bytes) < q_bytes ||
            static_cast<uint64_t>(k_q.bytes) < cache_blks * 32ull ||
            static_cast<uint64_t>(k_s.bytes) < cache_blks * 4ull ||
            static_cast<uint64_t>(v_q.bytes) < cache_blks * 16ull ||
            static_cast<uint64_t>(v_s.bytes) < cache_blks * 4ull ||
            (is_gated_q && static_cast<uint64_t>(q_gate->bytes) < q_bytes)) {
            return false;
        }
        const VkBuf& qg = is_gated_q ? *q_gate : q;
        const float eff_inv_sd = (inv_sqrt_d > 0.0f) ? inv_sqrt_d : (1.0f / std::sqrt(static_cast<float>(head_dim)));
        struct PushParams {
            uint32_t M, pos_offset, n_heads, n_kv_heads, head_dim, max_seq, win;
            float inv_sqrt_d;
            uint32_t is_gated_q;
        } pc{M, pos_offset, n_heads, n_kv_heads, head_dim, max_seq, win, eff_inv_sd, is_gated_q ? 1u : 0u};
        static_assert(sizeof(PushParams) == 36u, "gqa_swa_attend_k8v4_rot push constants must be 36 bytes");
        const VkBuf* bs[7]{&q, &k_q, &k_s, &v_q, &v_s, &qg, &out};
        return dispatch_n(p_gqa_swa_attend_k8v4_rot, bs, 7u, &pc, sizeof(pc), n_heads, M, 1u);
    }

    void release_locked() noexcept {
        if (device != VK_NULL_HANDLE) {
            (void)vkDeviceWaitIdle(device);
            for (auto& kv : quant_tensors) destroy_buf(kv.second.storage);
            quant_tensors.clear();
            for (auto& kv : f32_bufs) destroy_buf(kv.second);
            f32_bufs.clear();
            for (auto& kv : bf16_bufs) destroy_buf(kv.second);
            bf16_bufs.clear();
            for (auto& kv : u32_bufs) destroy_buf(kv.second);
            u32_bufs.clear();
            destroy_buf(scratch_x);
            destroy_buf(scratch_y);
            destroy_buf(scratch_x_rot);
            destroy_buf(scratch_ids);
            destroy_buf(scratch_argmax_parts);
            destroy_buf(d_e8_lut);
            destroy_pipe(p_q4); destroy_pipe(p_q8); destroy_pipe(p_rms); destroy_pipe(p_silu);
            destroy_pipe(p_add); destroy_pipe(p_fwht); destroy_pipe(p_nxq4); destroy_pipe(p_nxq2);
            destroy_pipe(p_nxq2_e8); destroy_pipe(p_rope); destroy_pipe(p_gqa); destroy_pipe(p_argmax);
            destroy_pipe(p_bf16); destroy_pipe(p_f16); destroy_pipe(p_q4k); destroy_pipe(p_q6k);
            destroy_pipe(p_iq4xs); destroy_pipe(p_q3k); destroy_pipe(p_deltanet);
            destroy_pipe(p_qkv_norm_rope_kv); destroy_pipe(p_batch_argmax);
            destroy_pipe(p_ple_combine_norm); destroy_pipe(p_res_norm_chain_scaled);
            destroy_pipe(p_ple_tail_chain); destroy_pipe(p_row_argmax_prob);
            destroy_pipe(p_kv_write_k8v4_rot); destroy_pipe(p_gqa_swa_attend_k8v4_rot);
            if (cmd_fence != VK_NULL_HANDLE) { vkDestroyFence(device, cmd_fence, nullptr); cmd_fence = VK_NULL_HANDLE; }
            if (cmd_buf != VK_NULL_HANDLE && cmd_pool != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(device, cmd_pool, 1u, &cmd_buf);
                cmd_buf = VK_NULL_HANDLE;
            }
            if (desc_pool != VK_NULL_HANDLE) { vkDestroyDescriptorPool(device, desc_pool, nullptr); desc_pool = VK_NULL_HANDLE; }
            if (cmd_pool != VK_NULL_HANDLE) { vkDestroyCommandPool(device, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        compute_queue = VK_NULL_HANDLE;
        phys = VK_NULL_HANDLE;
        if (instance != VK_NULL_HANDLE) { vkDestroyInstance(instance, nullptr); instance = VK_NULL_HANDLE; }
        vram_total = 0ull;
        vram_budget = 0ull;
        vram_used = 0ull;
        ready = false;
    }
};

static uint64_t vk_caps() noexcept {
    uint64_t caps = NEXUS_GPU_CAP_U32_BUF;
#if defined(NEXUS_VK_HAS_SPV) && NEXUS_VK_HAS_SPV
    caps |= NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_NXQ4_H | NEXUS_GPU_CAP_NXQ2_H | NEXUS_GPU_CAP_NXQ2_E8;
#endif
    return caps;
}

static int32_t vk_init(void* raw, uint32_t device_index, uint64_t vram_budget_bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<VulkanCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "nexus_gpu_vulkan";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkResult rc = vkCreateInstance(&ici, nullptr, &c->instance);
    if (rc != VK_SUCCESS || c->instance == VK_NULL_HANDLE) { set_err(err_buf, err_cap, "vkCreateInstance failed"); return 0; }
    uint32_t count = 0u;
    if (vkEnumeratePhysicalDevices(c->instance, &count, nullptr) != VK_SUCCESS || count == 0u || device_index >= count) {
        c->release_locked();
        set_err(err_buf, err_cap, "Vulkan device_index out of range or no devices available");
        return 0;
    }
    std::vector<VkPhysicalDevice> devs(count);
    (void)vkEnumeratePhysicalDevices(c->instance, &count, devs.data());
    c->phys = devs[device_index];
    vkGetPhysicalDeviceProperties(c->phys, &c->props);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);
    uint32_t qfc = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qfc, qfs.data());
    uint32_t comp_idx = qfc;
    for (uint32_t i = 0u; i < qfc; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { comp_idx = i; break; }
    if (comp_idx >= qfc) { c->release_locked(); set_err(err_buf, err_cap, "No Vulkan compute queue"); return 0; }
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = comp_idx;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(c->phys, &dci, nullptr, &c->device) != VK_SUCCESS) {
        c->release_locked();
        set_err(err_buf, err_cap, "vkCreateDevice failed");
        return 0;
    }
    vkGetDeviceQueue(c->device, comp_idx, 0u, &c->compute_queue);
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = comp_idx;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(c->device, &cpci, nullptr, &c->cmd_pool) != VK_SUCCESS) {
        c->release_locked();
        set_err(err_buf, err_cap, "vkCreateCommandPool failed");
        return 0;
    }
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = c->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkAllocateCommandBuffers(c->device, &cbai, &c->cmd_buf) != VK_SUCCESS ||
        vkCreateFence(c->device, &fci, nullptr, &c->cmd_fence) != VK_SUCCESS) {
        c->release_locked();
        set_err(err_buf, err_cap, "Vulkan reusable cmdbuf/fence init failed");
        return 0;
    }
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256u};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 64u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &dps;
    (void)vkCreateDescriptorPool(c->device, &dpci, nullptr, &c->desc_pool);

    // Pre-allocate persistent scratch buffers + canonical 4096 B E8 codebook LUT.
    (void)c->ensure_scratch(c->scratch_x, 64u * 1024u);
    (void)c->ensure_scratch(c->scratch_y, 64u * 1024u);
    (void)c->ensure_scratch(c->scratch_x_rot, 64u * 1024u);
    (void)c->ensure_scratch(c->scratch_ids, 4096u);
    (void)c->create_device_buf_staged(sizeof(nexus::nxq::kNxq2E8Lut512.e8),
                                      nexus::nxq::kNxq2E8Lut512.e8, c->d_e8_lut);

#if defined(NEXUS_VK_HAS_SPV) && NEXUS_VK_HAS_SPV
    (void)c->create_pipe(nexus::vk_spv::k_q4_0_gemv_spv, sizeof(nexus::vk_spv::k_q4_0_gemv_spv), 3u, 16u, c->p_q4);
    (void)c->create_pipe(nexus::vk_spv::k_q8_0_gemv_spv, sizeof(nexus::vk_spv::k_q8_0_gemv_spv), 3u, 16u, c->p_q8);
    (void)c->create_pipe(nexus::vk_spv::k_bf16_gemv_spv, sizeof(nexus::vk_spv::k_bf16_gemv_spv), 3u, 16u, c->p_bf16);
    (void)c->create_pipe(nexus::vk_spv::k_f16_gemv_spv, sizeof(nexus::vk_spv::k_f16_gemv_spv), 3u, 16u, c->p_f16);
    (void)c->create_pipe(nexus::vk_spv::k_q4_k_gemv_spv, sizeof(nexus::vk_spv::k_q4_k_gemv_spv), 3u, 16u, c->p_q4k);
    (void)c->create_pipe(nexus::vk_spv::k_q6_k_gemv_spv, sizeof(nexus::vk_spv::k_q6_k_gemv_spv), 3u, 16u, c->p_q6k);
    (void)c->create_pipe(nexus::vk_spv::k_iq4_xs_gemv_spv, sizeof(nexus::vk_spv::k_iq4_xs_gemv_spv), 3u, 16u, c->p_iq4xs);
    (void)c->create_pipe(nexus::vk_spv::k_q3_k_gemv_spv, sizeof(nexus::vk_spv::k_q3_k_gemv_spv), 3u, 16u, c->p_q3k);
    (void)c->create_pipe(nexus::vk_spv::k_rmsnorm_spv, sizeof(nexus::vk_spv::k_rmsnorm_spv), 3u, 16u, c->p_rms);
    (void)c->create_pipe(nexus::vk_spv::k_silu_mul_spv, sizeof(nexus::vk_spv::k_silu_mul_spv), 3u, 4u, c->p_silu);
    (void)c->create_pipe(nexus::vk_spv::k_add_inplace_spv, sizeof(nexus::vk_spv::k_add_inplace_spv), 2u, 4u, c->p_add);
    (void)c->create_pipe(nexus::vk_spv::k_fwht32_spv, sizeof(nexus::vk_spv::k_fwht32_spv), 2u, 4u, c->p_fwht);
    (void)c->create_pipe(nexus::vk_spv::k_nxq4_h_gemv_spv, sizeof(nexus::vk_spv::k_nxq4_h_gemv_spv), 3u, 16u, c->p_nxq4);
    (void)c->create_pipe(nexus::vk_spv::k_nxq2_h_gemv_spv, sizeof(nexus::vk_spv::k_nxq2_h_gemv_spv), 3u, 16u, c->p_nxq2);
    (void)c->create_pipe(nexus::vk_spv::k_nxq2_e8_gemv_spv, sizeof(nexus::vk_spv::k_nxq2_e8_gemv_spv), 4u, 16u, c->p_nxq2_e8);
    (void)c->create_pipe(nexus::vk_spv::k_rope_kv_spv, sizeof(nexus::vk_spv::k_rope_kv_spv), 5u, 28u, c->p_rope);
    (void)c->create_pipe(nexus::vk_spv::k_qkv_norm_rope_kv_spv, sizeof(nexus::vk_spv::k_qkv_norm_rope_kv_spv), 10u, 44u, c->p_qkv_norm_rope_kv);
    (void)c->create_pipe(nexus::vk_spv::k_gqa_attn_spv, sizeof(nexus::vk_spv::k_gqa_attn_spv), 4u, 24u, c->p_gqa);
    (void)c->create_pipe(nexus::vk_spv::k_deltanet_recur_spv, sizeof(nexus::vk_spv::k_deltanet_recur_spv), 10u, 36u, c->p_deltanet);
    (void)c->create_pipe(nexus::vk_spv::k_argmax_spv, sizeof(nexus::vk_spv::k_argmax_spv), 2u, 8u, c->p_argmax);
    (void)c->create_pipe(nexus::vk_spv::k_batch_argmax_spv, sizeof(nexus::vk_spv::k_batch_argmax_spv), 2u, 8u, c->p_batch_argmax);
    (void)c->create_pipe(nexus::vk_spv::k_ple_combine_norm_spv, sizeof(nexus::vk_spv::k_ple_combine_norm_spv), 4u, 20u, c->p_ple_combine_norm);
    (void)c->create_pipe(nexus::vk_spv::k_res_norm_chain_scaled_spv, sizeof(nexus::vk_spv::k_res_norm_chain_scaled_spv), 5u, 28u, c->p_res_norm_chain_scaled);
    (void)c->create_pipe(nexus::vk_spv::k_ple_tail_chain_spv, sizeof(nexus::vk_spv::k_ple_tail_chain_spv), 5u, 32u, c->p_ple_tail_chain);
    (void)c->create_pipe(nexus::vk_spv::k_row_argmax_prob_spv, sizeof(nexus::vk_spv::k_row_argmax_prob_spv), 3u, 16u, c->p_row_argmax_prob);
    (void)c->create_pipe(nexus::vk_spv::k_kv_write_k8v4_rot_spv, sizeof(nexus::vk_spv::k_kv_write_k8v4_rot_spv), 6u, 20u, c->p_kv_write_k8v4_rot);
    (void)c->create_pipe(nexus::vk_spv::k_gqa_swa_attend_k8v4_rot_spv, sizeof(nexus::vk_spv::k_gqa_swa_attend_k8v4_rot_spv), 7u, 36u, c->p_gqa_swa_attend_k8v4_rot);
#endif
    uint64_t dev_local = 0ull;
    for (uint32_t i = 0u; i < c->mem_props.memoryHeapCount; ++i) {
        if (c->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            dev_local += static_cast<uint64_t>(c->mem_props.memoryHeaps[i].size);
        }
    }
    c->device_index = device_index;
    c->compute_family = comp_idx;
    c->vram_total = dev_local;
    c->vram_budget = (vram_budget_bytes > 0ull)
        ? std::min<uint64_t>(vram_budget_bytes, (dev_local * 85ull) / 100ull)
        : ((dev_local * 80ull) / 100ull);
    c->ready = true;
    return 1;
}

static void vk_shutdown(void* raw) {
    auto* c = static_cast<VulkanCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
}
static int32_t vk_is_ready(void* raw) { auto* c = static_cast<VulkanCtx*>(raw); return (c && c->ready) ? 1 : 0; }
static int32_t vk_summary(void* raw, NexusGpuDeviceSummaryC* out) {
    auto* c = static_cast<VulkanCtx*>(raw);
    if (!c || !out) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    std::memset(out, 0, sizeof(*out));
    out->available = c->ready ? 1u : 0u;
    out->device_index = c->device_index;
    std::snprintf(out->platform_name, sizeof(out->platform_name), "Vulkan");
    std::snprintf(out->device_name, sizeof(out->device_name), "%s", c->ready ? c->props.deviceName : "");
    out->tensors_resident = static_cast<uint32_t>(c->quant_tensors.size());
    out->vram_total_bytes = c->vram_total;
    out->max_alloc_bytes = c->vram_total;
    out->vram_budget_bytes = c->vram_budget;
    out->vram_used_bytes = c->vram_used;
    out->gemm_calls = c->gemm_calls;
    out->capabilities = vk_caps();
    return 1;
}
static uint64_t vk_capabilities(void*) { return vk_caps(); }
static void vk_flush(void*) {}
static void vk_finish(void* raw) {
    auto* c = static_cast<VulkanCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    if (c->ready && c->device != VK_NULL_HANDLE && c->cmd_fence != VK_NULL_HANDLE) {
        (void)vkWaitForFences(c->device, 1u, &c->cmd_fence, VK_TRUE, UINT64_MAX);
    }
}
static int32_t vk_unimpl(char* e, uint32_t ec, const char* op) noexcept {
    set_err(e, ec, std::string("Vulkan shader not available for ") + op);
    return 0;
}

static uint64_t vk_create_any(VulkanCtx* c, std::unordered_map<uint64_t, VkBuf>& m, size_t bytes, const void* init, char* e, uint32_t ec) {
    if (!c || bytes == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(e, ec, "Vulkan backend not initialized"); return 0ull; }
    VkBuf b{};
    if (!c->create_host_buf(bytes, init, b)) { set_err(e, ec, "Vulkan buffer alloc failed"); return 0ull; }
    const uint64_t id = c->next_buf_id++;
    m[id] = b;
    c->vram_used += bytes;
    return id;
}

static uint64_t vk_create_f32(void* r, size_t n, const float* d, char* e, uint32_t ec) { return vk_create_any(static_cast<VulkanCtx*>(r), static_cast<VulkanCtx*>(r)->f32_bufs, n * sizeof(float), d, e, ec); }
static int32_t vk_write_f32(void* r, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    std::memcpy(static_cast<float*>(it->second.mapped) + off, src, cnt * sizeof(float)); return 1;
}
static int32_t vk_read_f32(void* r, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    std::memcpy(dst, static_cast<const float*>(it->second.mapped) + off, cnt * sizeof(float)); return 1;
}
static void vk_destroy_f32(void* r, uint64_t id) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id); if (it == c->f32_bufs.end()) return;
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->destroy_buf(it->second); c->f32_bufs.erase(it);
}

static uint64_t vk_create_bf16(void* r, size_t n, const uint16_t* d, char* e, uint32_t ec) { return vk_create_any(static_cast<VulkanCtx*>(r), static_cast<VulkanCtx*>(r)->bf16_bufs, n * sizeof(uint16_t), d, e, ec); }
static int32_t vk_write_bf16(void* r, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    std::memcpy(static_cast<uint16_t*>(it->second.mapped) + off, src, cnt * sizeof(uint16_t)); return 1;
}
static int32_t vk_read_bf16(void* r, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    std::memcpy(dst, static_cast<const uint16_t*>(it->second.mapped) + off, cnt * sizeof(uint16_t)); return 1;
}
static void vk_destroy_bf16(void* r, uint64_t id) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id); if (it == c->bf16_bufs.end()) return;
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->destroy_buf(it->second); c->bf16_bufs.erase(it);
}

static uint64_t vk_create_u32(void* r, size_t n, const uint32_t* d, char* e, uint32_t ec) { return vk_create_any(static_cast<VulkanCtx*>(r), static_cast<VulkanCtx*>(r)->u32_bufs, n * sizeof(uint32_t), d, e, ec); }
static int32_t vk_write_u32(void* r, uint64_t id, size_t off, const uint32_t* src, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->u32_bufs.find(id);
    if (!c->ready || it == c->u32_bufs.end() || (off + cnt) * sizeof(uint32_t) > it->second.bytes) return 0;
    std::memcpy(static_cast<uint32_t*>(it->second.mapped) + off, src, cnt * sizeof(uint32_t)); return 1;
}
static void vk_destroy_u32(void* r, uint64_t id) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->u32_bufs.find(id); if (it == c->u32_bufs.end()) return;
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->destroy_buf(it->second); c->u32_bufs.erase(it);
}

static int32_t vk_put_quant(void* r, uint64_t tid, int32_t qtype, const uint8_t* data, uint64_t bytes, uint32_t rows, uint32_t cols, char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || !data || rows == 0u || !vk_quant_valid(qtype, cols)) {
        return vk_unimpl(e, ec, "put_tensor_quant (unsupported qtype)");
    }
    const uint64_t need = static_cast<uint64_t>(rows) * vk_quant_row_bytes(qtype, cols);
    if (bytes < need) { set_err(e, ec, "Vulkan put_tensor_quant: buffer too small"); return 0; }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) return 0;
    VkBuf b{};
    if (!c->create_device_buf_staged(static_cast<size_t>(need), data, b)) {
        set_err(e, ec, "Vulkan quant buffer alloc failed");
        return 0;
    }
    auto old = c->quant_tensors.find(tid);
    if (old != c->quant_tensors.end()) {
        if (c->vram_used >= old->second.storage.bytes) c->vram_used -= old->second.storage.bytes;
        c->destroy_buf(old->second.storage);
    }
    c->quant_tensors[tid] = VkQuantTensor{qtype, rows, cols, b};
    c->vram_used += need;
    return 1;
}

static bool vk_dispatch_quant_locked(VulkanCtx* c, const VkQuantTensor& qt, const VkBuf& bx, const VkBuf& by,
                                     uint32_t M, uint32_t N, uint32_t K, int32_t add_to_y, char* e, uint32_t ec) noexcept {
    const VkBuf* x_use = &bx;
    if (vk_is_nxq(qt.qtype)) {
        if (!c->ensure_scratch(c->scratch_x_rot, static_cast<size_t>(M) * K * sizeof(float)) ||
            !c->dispatch_fwht32(bx, c->scratch_x_rot, M, K)) {
            set_err(e, ec, "Vulkan FWHT-32 dispatch failed");
            return false;
        }
        x_use = &c->scratch_x_rot;
    }
    const uint32_t pc[4]{M, N, K, add_to_y ? 1u : 0u};
    bool ok = false;
    if (qt.qtype == 1) ok = c->dispatch3(c->p_f16, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 2) ok = c->dispatch3(c->p_q4, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 8) ok = c->dispatch3(c->p_q8, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 11) ok = c->dispatch3(c->p_q3k, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 12) ok = c->dispatch3(c->p_q4k, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 14) ok = c->dispatch3(c->p_q6k, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 23) ok = c->dispatch3(c->p_iq4xs, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 30) ok = c->dispatch3(c->p_bf16, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 40) ok = c->dispatch3(c->p_nxq4, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 41) ok = c->dispatch3(c->p_nxq2, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 43) {
        const VkBuf* bs[4]{&qt.storage, x_use, &by, &c->d_e8_lut};
        ok = c->dispatch_n(c->p_nxq2_e8, bs, 4u, pc, sizeof(pc), N, M, 1u);
    }
    if (!ok) {
        (void)vk_unimpl(e, ec, "linear_quant_dev (compile .comp shaders with glslc)");
        return false;
    }
    c->gemm_calls++;
    return true;
}

static int32_t vk_lin_q_dev(void* r, uint64_t tid, uint64_t dx, uint64_t dy, uint32_t M, uint32_t N, uint32_t K, uint64_t, int32_t add_to_y, char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    auto ix = c->f32_bufs.find(dx);
    auto iy = c->f32_bufs.find(dy);
    if (!c->ready || it == c->quant_tensors.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "Vulkan linear_quant_dev: missing tensor or buffer"); return 0;
    }
    return vk_dispatch_quant_locked(c, it->second, ix->second, iy->second, M, N, K, add_to_y, e, ec) ? 1 : 0;
}

static int32_t vk_lin_quant(void* r, uint64_t tid, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || !x || !y || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (!c->ready || it == c->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(e, ec, "Vulkan linear_quant_host: missing tensor or shape mismatch");
        return 0;
    }
    const size_t x_b = static_cast<size_t>(M) * K * sizeof(float);
    const size_t y_b = static_cast<size_t>(M) * N * sizeof(float);
    if (!c->ensure_scratch(c->scratch_x, x_b) || !c->ensure_scratch(c->scratch_y, y_b)) {
        set_err(e, ec, "Vulkan scratch alloc failed");
        return 0;
    }
    std::memcpy(c->scratch_x.mapped, x, x_b);
    if (!vk_dispatch_quant_locked(c, it->second, c->scratch_x, c->scratch_y, M, N, K, 0, e, ec)) return 0;
    std::memcpy(y, c->scratch_y.mapped, y_b);
    return 1;
}

static int32_t vk_has_quant(void* r, uint64_t tid) { auto* c = static_cast<VulkanCtx*>(r); if (!c) return 0; std::lock_guard<std::mutex> lk(c->mu); return c->quant_tensors.count(tid) ? 1 : 0; }
static void vk_rm_quant(void* r, uint64_t tid) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->quant_tensors.find(tid); if (it == c->quant_tensors.end()) return;
    if (c->vram_used >= it->second.storage.bytes) c->vram_used -= it->second.storage.bytes; else c->vram_used = 0ull;
    c->destroy_buf(it->second.storage); c->quant_tensors.erase(it);
}

static int32_t vk_rmsnorm_dev(void* r, uint64_t dx, uint64_t dw, uint64_t dout, uint32_t M, uint32_t H, float eps) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || c->p_rms.pipe == VK_NULL_HANDLE || !c->f32_bufs.count(dx) || !c->f32_bufs.count(dout)) return 0;
    const VkBuf& wb = (dw != 0ull && c->f32_bufs.count(dw)) ? c->f32_bufs[dw] : c->f32_bufs[dx];
    struct { uint32_t M, H; float eps; uint32_t has_w; } pc{M, H, eps, (dw != 0ull && c->f32_bufs.count(dw)) ? 1u : 0u};
    return c->dispatch3(c->p_rms, c->f32_bufs[dx], wb, c->f32_bufs[dout], &pc, sizeof(pc), M, 1u, 1u) ? 1 : 0;
}

static int32_t vk_silu_mul_dev(void* r, uint64_t dg, uint64_t du, uint64_t dout, uint32_t total) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || c->p_silu.pipe == VK_NULL_HANDLE || !c->f32_bufs.count(dg) || !c->f32_bufs.count(du) || !c->f32_bufs.count(dout)) return 0;
    return c->dispatch3(c->p_silu, c->f32_bufs[dg], c->f32_bufs[du], c->f32_bufs[dout], &total, sizeof(total), (total + 127u) / 128u, 1u, 1u) ? 1 : 0;
}

static int32_t vk_add_inplace_dev(void* r, uint64_t ddst, uint64_t dsrc, uint32_t total) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || c->p_add.pipe == VK_NULL_HANDLE || !c->f32_bufs.count(ddst) || !c->f32_bufs.count(dsrc)) return 0;
    const VkBuf* bs[2]{&c->f32_bufs[ddst], &c->f32_bufs[dsrc]};
    return c->dispatch_n(c->p_add, bs, 2u, &total, sizeof(total), (total + 127u) / 128u, 1u, 1u) ? 1 : 0;
}

static int32_t vk_rope_kv_dev(void* r, uint64_t dq, uint64_t dk, uint64_t dv, uint64_t dkc, uint64_t dvc,
                              uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv, uint32_t hd,
                              uint32_t max_seq, float theta) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || c->p_rope.pipe == VK_NULL_HANDLE ||
        !c->f32_bufs.count(dq) || !c->f32_bufs.count(dk) || !c->f32_bufs.count(dv) ||
        !c->f32_bufs.count(dkc) || !c->f32_bufs.count(dvc)) return 0;
    struct { uint32_t M, pos_start, nh, nkv, hd, max_seq; float theta; } pc{M, pos_start, nh, nkv, hd, max_seq, theta};
    const VkBuf* bs[5]{&c->f32_bufs[dq], &c->f32_bufs[dk], &c->f32_bufs[dv], &c->f32_bufs[dkc], &c->f32_bufs[dvc]};
    return c->dispatch_n(c->p_rope, bs, 5u, &pc, sizeof(pc), ((hd >> 1u) + 63u) / 64u, M, 1u) ? 1 : 0;
}

static int32_t vk_gqa_attn_dev(void* r, uint64_t dq, uint64_t dkc, uint64_t dvc, uint64_t dout,
                               uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t max_seq) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || c->p_gqa.pipe == VK_NULL_HANDLE ||
        !c->f32_bufs.count(dq) || !c->f32_bufs.count(dkc) || !c->f32_bufs.count(dvc) || !c->f32_bufs.count(dout)) return 0;
    struct { uint32_t M, pos_start, nh, nkv, hd, max_seq; } pc{M, pos_start, nh, nkv, hd, max_seq};
    const VkBuf* bs[4]{&c->f32_bufs[dq], &c->f32_bufs[dkc], &c->f32_bufs[dvc], &c->f32_bufs[dout]};
    return c->dispatch_n(c->p_gqa, bs, 4u, &pc, sizeof(pc), nh, M, 1u) ? 1 : 0;
}

static int32_t vk_argmax_rows_dev(void* r, uint64_t dlogits, uint32_t M, uint32_t V, int32_t* out_ids) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || !out_ids || M == 0u || V == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto il = c->f32_bufs.find(dlogits);
    if (!c->ready || c->p_argmax.pipe == VK_NULL_HANDLE || il == c->f32_bufs.end()) return 0;
    if (!c->ensure_scratch(c->scratch_ids, static_cast<size_t>(M) * sizeof(int32_t))) return 0;
    const uint32_t pc[2]{M, V};
    const VkBuf* bs[2]{&il->second, &c->scratch_ids};
    if (!c->dispatch_n(c->p_argmax, bs, 2u, pc, sizeof(pc), M, 1u, 1u)) return 0;
    std::memcpy(out_ids, c->scratch_ids.mapped, static_cast<size_t>(M) * sizeof(int32_t));
    return 1;
}

static int32_t vk_enumerate_devices(void*, NexusGpuDeviceInfoC* out_devs, uint32_t max_devs, uint32_t* out_count) {
    VkApplicationInfo app{}; app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { if (out_count) *out_count = 0u; return 0; }
    uint32_t count = 0u;
    (void)vkEnumeratePhysicalDevices(inst, &count, nullptr);
    if (out_count) *out_count = count;
    if (out_devs && max_devs > 0u && count > 0u) {
        std::vector<VkPhysicalDevice> ds(count);
        (void)vkEnumeratePhysicalDevices(inst, &count, ds.data());
        const uint32_t n = std::min<uint32_t>(max_devs, count);
        for (uint32_t i = 0u; i < n; ++i) {
            VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(ds[i], &p);
            std::memset(&out_devs[i], 0, sizeof(out_devs[i]));
            out_devs[i].index = i;
            std::snprintf(out_devs[i].platform_name, sizeof(out_devs[i].platform_name), "Vulkan");
            std::snprintf(out_devs[i].device_name, sizeof(out_devs[i].device_name), "%s", p.deviceName);
            out_devs[i].capabilities = vk_caps();
        }
    }
    vkDestroyInstance(inst, nullptr);
    return 1;
}

static int32_t vk_put_bf16(void*, uint64_t, const uint16_t*, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "put_tensor_bf16"); }
static int32_t vk_put_nx12(void*, uint64_t, const uint8_t*, size_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "put_tensor_nx12"); }
static int32_t vk_has_tensor(void*, uint64_t) { return 0; }
static void vk_rm_tensor(void*, uint64_t) {}
static int32_t vk_set_bias(void*, uint64_t, const float*, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "set_tensor_bias"); }
static int32_t vk_lin_host(void*, uint64_t, const float*, float*, uint32_t, uint32_t, uint32_t, const float*, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_host"); }
static int32_t vk_lin_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_host_begin"); }
static int32_t vk_lin_end(void*, float*, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_host_end"); }
static int32_t vk_lin_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_host_end_strided"); }
static int32_t vk_lin_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_host_bf16io"); }
static int32_t vk_lin_q_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host_begin"); }
static int32_t vk_lin_q_end(void*, float*, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host_end"); }
static int32_t vk_lin_q_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host_end_strided"); }
static int32_t vk_lin_q_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host_bf16io"); }
static int32_t vk_decode_layer(void*, const void*, const void*, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "decode_layer_dev"); }
static int32_t vk_can_peer(void*, uint32_t) { return 0; }
static int32_t vk_p2p_copy(void*, uint64_t, void*, uint64_t, size_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "p2p_copy_buf"); }

}  // namespace

NEXUS_PLUGIN_API int32_t nexus_gpu_plugin_query_v2(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx) {
    if (requested_abi != NEXUS_GPU_PLUGIN_ABI_VERSION_V2 || !out_vtable || !out_ctx) return 0;
    auto* ctx = new (std::nothrow) VulkanCtx();
    if (!ctx) return 0;
    NexusGpuPluginVTableV2 vt{};
    vt.struct_size = sizeof(NexusGpuPluginVTableV2);
    vt.abi_version = NEXUS_GPU_PLUGIN_ABI_VERSION_V2;
    vt.init = vk_init;
    vt.shutdown = vk_shutdown;
    vt.is_ready = vk_is_ready;
    vt.summary = vk_summary;
    vt.capabilities = vk_capabilities;
    vt.flush = vk_flush;
    vt.finish = vk_finish;
    vt.put_tensor_bf16 = vk_put_bf16;
    vt.put_tensor_nx12 = vk_put_nx12;
    vt.has_tensor = vk_has_tensor;
    vt.remove_tensor = vk_rm_tensor;
    vt.set_tensor_bias = vk_set_bias;
    vt.linear_host = vk_lin_host;
    vt.linear_host_begin = vk_lin_begin;
    vt.linear_host_end = vk_lin_end;
    vt.linear_host_end_strided = vk_lin_end_s;
    vt.linear_host_bf16io = vk_lin_bf16io;
    vt.create_f32_buffer = vk_create_f32;
    vt.write_f32_buffer = vk_write_f32;
    vt.read_f32_buffer = vk_read_f32;
    vt.destroy_buffer = vk_destroy_f32;
    vt.create_bf16_buffer = vk_create_bf16;
    vt.write_bf16_buffer = vk_write_bf16;
    vt.read_bf16_buffer = vk_read_bf16;
    vt.destroy_bf16_buffer = vk_destroy_bf16;
    vt.put_tensor_quant = vk_put_quant;
    vt.linear_quant_host = vk_lin_quant;
    vt.linear_quant_host_begin = vk_lin_q_begin;
    vt.linear_quant_host_end = vk_lin_q_end;
    vt.linear_quant_host_end_strided = vk_lin_q_end_s;
    vt.linear_quant_dev = vk_lin_q_dev;
    vt.has_quant_tensor = vk_has_quant;
    vt.remove_quant_tensor = vk_rm_quant;
    vt.linear_quant_host_bf16io = vk_lin_q_bf16io;
    vt.decode_layer_dev = vk_decode_layer;
    vt.can_access_peer = vk_can_peer;
    vt.p2p_copy_buf = vk_p2p_copy;
    *out_vtable = vt;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v2(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<VulkanCtx*>(ctx);
    vk_shutdown(c);
    delete c;
}

NEXUS_PLUGIN_API int32_t nexus_gpu_plugin_query_v3(uint32_t requested_abi, NexusGpuPluginVTableV3* out_vtable, void** out_ctx) {
    if (requested_abi != NEXUS_GPU_PLUGIN_ABI_VERSION_V3 || !out_vtable || !out_ctx) return 0;
    NexusGpuPluginVTableV2 v2{};
    void* ctx = nullptr;
    if (!nexus_gpu_plugin_query_v2(NEXUS_GPU_PLUGIN_ABI_VERSION_V2, &v2, &ctx)) return 0;
    NexusGpuPluginVTableV3 vt3{};
    vt3.v2 = v2;
    vt3.v3_struct_size = sizeof(NexusGpuPluginVTableV3);
    vt3.v3_abi_version = NEXUS_GPU_PLUGIN_ABI_VERSION_V3;
    vt3.enumerate_devices = vk_enumerate_devices;
    vt3.create_u32_buffer = vk_create_u32;
    vt3.write_u32_buffer = vk_write_u32;
    vt3.destroy_u32_buffer = vk_destroy_u32;
    vt3.rmsnorm_dev = vk_rmsnorm_dev;
    vt3.rope_and_kv_write_dev = vk_rope_kv_dev;
    vt3.gqa_attention_dev = vk_gqa_attn_dev;
    vt3.silu_mul_dev = vk_silu_mul_dev;
    vt3.add_inplace_dev = vk_add_inplace_dev;
    vt3.argmax_rows_dev = vk_argmax_rows_dev;
    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
