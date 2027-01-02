// NEXUS v61.0 OMNIPOTENCE Vulkan Compute Backend Plugin (ABI v4.1/v4/v3.1/v2, default OFF).
// Uses 40 build-time compiled GLSL compute shaders via cmake/embed_spv.cmake (zero committed .spv).
// Features:
//   - Persistent scratch buffers (scratch_x, scratch_y, scratch_x_rot, scratch_ids, scratch_argmax_parts, d_e8_lut, d_iq1_grid)
//   - Reusable command buffer + fence (replaces per-dispatch alloc/free + vkQueueWaitIdle)
//   - DEVICE_LOCAL weight staging buffers with host-visible staging fallback
//   - Quantized & dense formats: F16 (1), Q4_0 (2), Q8_0 (8), Q3_K (11), Q4_K (12), Q6_K (14),
//     IQ4_XS (23), IQ1_M (29), BF16 (30), FP8_E4M3 (38 block-GEMM), MXFP4 (39),
//     NXQ4_H (40), NXQ2_H (41), NXQ2_E8 (43), I2_S (45), NVFP4 (46) + FWHT-32
//   - Device primitives: rmsnorm, silu_mul, add_inplace, rope_and_kv_write, qkv_norm_rope_kv,
//     gqa_attention, deltanet_recur, deltanet_chunk_wy, tree_spec_attend, argmax_rows, batch_argmax,
//     ple_combine_norm, res_norm_chain_scaled, ple_tail_chain, row_argmax_prob, kv_write_k8v4_rot,
//     gqa_swa_attend_k8v4_rot, mla_kv_pack_q4, mla_attend_paged_q4, flash_mla_decode_fp4,
//     sparse_indexer_scores, quest_page_bounds, iq1_m_gemv_w64, lora_delta_add,
//     mxfp4_gemv_w64, i2s_gemv_m1, nvfp4_gemv_m1, fp8_block_gemm

#include "cloud/nexus_gpu_plugin_abi.h"
#include "kernels/nexus_iq_tables.hpp"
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
#include "mla_kv_pack_q4_spv.hpp"
#include "mla_attend_paged_q4_spv.hpp"
#include "sparse_indexer_scores_spv.hpp"
#include "iq1_m_gemv_w64_spv.hpp"
#include "deltanet_chunk_wy_spv.hpp"
#include "tree_spec_attend_spv.hpp"
#include "flash_mla_decode_fp4_spv.hpp"
#include "lora_delta_add_spv.hpp"
#include "mxfp4_gemv_w64_spv.hpp"
#include "i2s_gemv_m1_spv.hpp"
#include "nvfp4_gemv_m1_spv.hpp"
#include "fp8_block_gemm_spv.hpp"
#include "quest_page_bounds_spv.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define NEXUS_PLUGIN_API extern "C" __declspec(dllexport)
#else
#define NEXUS_PLUGIN_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

// v61.0 OMNIPOTENCE compute shader registry (40 shaders total; compiled at build time, zero committed .spv).
[[maybe_unused]] constexpr const char* kVkShaderRegistry[] = {
    "q4_0_gemv", "q8_0_gemv", "bf16_gemv", "f16_gemv",
    "q4_k_gemv", "q6_k_gemv", "iq4_xs_gemv", "q3_k_gemv",
    "rmsnorm", "silu_mul", "add_inplace", "fwht32",
    "nxq4_h_gemv", "nxq2_h_gemv", "nxq2_e8_gemv",
    "rope_kv", "qkv_norm_rope_kv", "gqa_attn", "deltanet_recur",
    "argmax", "batch_argmax",
    "ple_combine_norm", "res_norm_chain_scaled",
    "ple_tail_chain", "row_argmax_prob",
    "kv_write_k8v4_rot", "gqa_swa_attend_k8v4_rot",
    "mla_kv_pack_q4", "mla_attend_paged_q4",
    "sparse_indexer_scores", "iq1_m_gemv_w64",
    "deltanet_chunk_wy", "tree_spec_attend",
    "flash_mla_decode_fp4", "lora_delta_add",
    "mxfp4_gemv_w64",
    "i2s_gemv_m1", "nvfp4_gemv_m1",
    "fp8_block_gemm", "quest_page_bounds"
};
static_assert(sizeof(kVkShaderRegistry) / sizeof(kVkShaderRegistry[0]) == 40u,
              "NEXUS v61.0 OMNIPOTENCE Vulkan plugin must register 40 shaders");

static void set_err(char* err_buf, uint32_t err_cap, const std::string& msg) noexcept {
    if (!err_buf || err_cap == 0u) return;
    std::snprintf(err_buf, err_cap, "%s", msg.c_str());
}

static inline bool vk_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ull && b > (UINT64_MAX / a)) return false;
    out = a * b;
    return true;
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
    if (qtype == 29) return static_cast<uint64_t>(cols / 256u) * 56ull;
    if (qtype == 39) return static_cast<uint64_t>(cols / 32u) * 17ull;
    if (qtype == 41 || qtype == 43) return static_cast<uint64_t>(cols / 32u) * 10ull;
    if (qtype == 45) return static_cast<uint64_t>(cols / 128u) * 36ull;
    if (qtype == 46) return static_cast<uint64_t>(cols / 16u) * 9ull;
    return 0ull;
}

static inline bool vk_quant_valid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    if (qtype == 1 || qtype == 30) return true;
    if (qtype == 46) return (cols % 16u) == 0u;
    if (qtype == 2 || qtype == 8 || qtype == 39 || qtype == 40 || qtype == 41 || qtype == 43) {
        return (cols % 32u) == 0u;
    }
    if (qtype == 45) return (cols % 128u) == 0u;
    if (qtype == 11 || qtype == 12 || qtype == 14 || qtype == 23 || qtype == 29) {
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

struct VkMoeExpertCache {
    uint32_t num_slots = 0u;
    uint32_t H = 0u;
    uint32_t F = 0u;
    int32_t gate_up_qtype = 0;
    int32_t down_qtype = 0;
    size_t slot_gu_bytes = 0u;
    size_t slot_down_bytes = 0u;
    size_t total_bytes = 0u;
    std::vector<VkBuf> gate_slots;
    std::vector<VkBuf> up_slots;
    std::vector<VkBuf> down_slots;
    std::vector<uint8_t> populated;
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
    VkPipe p_mla_kv_pack_q4{}, p_mla_attend_paged_q4{};
    VkPipe p_sparse_indexer_scores{}, p_iq1_m{};
    VkPipe p_deltanet_chunk_wy{}, p_tree_spec_attend{};
    VkPipe p_flash_mla_decode_fp4{}, p_lora_delta_add{}, p_mxfp4_gemv_w64{};
    VkPipe p_i2s_gemv_m1{}, p_nvfp4_gemv_m1{}, p_fp8_block_gemm{}, p_quest_page_bounds{};
    VkBuf scratch_x{}, scratch_y{}, scratch_x_rot{}, scratch_ids{}, scratch_argmax_parts{}, d_e8_lut{}, d_iq1_grid{};
    VkBuf scratch_gate{}, scratch_up{}, scratch_act{};
    std::unordered_map<uint64_t, VkQuantTensor> quant_tensors;
    std::unordered_map<uint64_t, VkBuf> f32_bufs;
    std::unordered_map<uint64_t, VkBuf> bf16_bufs;
    std::unordered_map<uint64_t, VkBuf> u32_bufs;
    std::unordered_map<uint64_t, VkMoeExpertCache> moe_caches;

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
            for (auto& kv : moe_caches) {
                for (auto& b : kv.second.gate_slots) destroy_buf(b);
                for (auto& b : kv.second.up_slots) destroy_buf(b);
                for (auto& b : kv.second.down_slots) destroy_buf(b);
            }
            moe_caches.clear();
            destroy_buf(scratch_x);
            destroy_buf(scratch_y);
            destroy_buf(scratch_x_rot);
            destroy_buf(scratch_ids);
            destroy_buf(scratch_argmax_parts);
            destroy_buf(scratch_gate);
            destroy_buf(scratch_up);
            destroy_buf(scratch_act);
            destroy_buf(d_e8_lut);
            destroy_buf(d_iq1_grid);
            destroy_pipe(p_q4); destroy_pipe(p_q8); destroy_pipe(p_rms); destroy_pipe(p_silu);
            destroy_pipe(p_add); destroy_pipe(p_fwht); destroy_pipe(p_nxq4); destroy_pipe(p_nxq2);
            destroy_pipe(p_nxq2_e8); destroy_pipe(p_rope); destroy_pipe(p_gqa); destroy_pipe(p_argmax);
            destroy_pipe(p_bf16); destroy_pipe(p_f16); destroy_pipe(p_q4k); destroy_pipe(p_q6k);
            destroy_pipe(p_iq4xs); destroy_pipe(p_q3k); destroy_pipe(p_deltanet);
            destroy_pipe(p_qkv_norm_rope_kv); destroy_pipe(p_batch_argmax);
            destroy_pipe(p_ple_combine_norm); destroy_pipe(p_res_norm_chain_scaled);
            destroy_pipe(p_ple_tail_chain); destroy_pipe(p_row_argmax_prob);
            destroy_pipe(p_kv_write_k8v4_rot); destroy_pipe(p_gqa_swa_attend_k8v4_rot);
            destroy_pipe(p_mla_kv_pack_q4); destroy_pipe(p_mla_attend_paged_q4);
            destroy_pipe(p_sparse_indexer_scores); destroy_pipe(p_iq1_m);
            destroy_pipe(p_deltanet_chunk_wy); destroy_pipe(p_tree_spec_attend);
            destroy_pipe(p_flash_mla_decode_fp4); destroy_pipe(p_lora_delta_add);
            destroy_pipe(p_mxfp4_gemv_w64);
            destroy_pipe(p_i2s_gemv_m1); destroy_pipe(p_nvfp4_gemv_m1);
            destroy_pipe(p_fp8_block_gemm); destroy_pipe(p_quest_page_bounds);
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
    caps |= NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_NXQ4_H | NEXUS_GPU_CAP_NXQ2_H |
            NEXUS_GPU_CAP_NXQ2_E8 | NEXUS_GPU_CAP_MLA_PAGED_Q4 |
            NEXUS_GPU_CAP_SPARSE_INDEXER | NEXUS_GPU_CAP_MOE_EXPERT_CACHE |
            NEXUS_GPU_CAP_IQ1_M_NATIVE | NEXUS_GPU_CAP_FLASH_MLA_FP4 |
            NEXUS_GPU_CAP_DELTANET_WY | NEXUS_GPU_CAP_TREE_SPEC_VERIFY |
            NEXUS_GPU_CAP_MXFP4_NATIVE | NEXUS_GPU_CAP_I2_S |
            NEXUS_GPU_CAP_NVFP4 | NEXUS_GPU_CAP_FP8_BLOCK |
            NEXUS_GPU_CAP_QUEST_KV;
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
    (void)c->create_device_buf_staged(sizeof(nexus::iq::kIq1SGrid),
                                      nexus::iq::kIq1SGrid, c->d_iq1_grid);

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
    (void)c->create_pipe(nexus::vk_spv::k_mla_kv_pack_q4_spv, sizeof(nexus::vk_spv::k_mla_kv_pack_q4_spv), 3u, 16u, c->p_mla_kv_pack_q4);
    (void)c->create_pipe(nexus::vk_spv::k_mla_attend_paged_q4_spv, sizeof(nexus::vk_spv::k_mla_attend_paged_q4_spv), 8u, 36u, c->p_mla_attend_paged_q4);
    (void)c->create_pipe(nexus::vk_spv::k_sparse_indexer_scores_spv, sizeof(nexus::vk_spv::k_sparse_indexer_scores_spv), 4u, 28u, c->p_sparse_indexer_scores);
    (void)c->create_pipe(nexus::vk_spv::k_iq1_m_gemv_w64_spv, sizeof(nexus::vk_spv::k_iq1_m_gemv_w64_spv), 4u, 16u, c->p_iq1_m);
    (void)c->create_pipe(nexus::vk_spv::k_deltanet_chunk_wy_spv, sizeof(nexus::vk_spv::k_deltanet_chunk_wy_spv), 7u, 28u, c->p_deltanet_chunk_wy);
    (void)c->create_pipe(nexus::vk_spv::k_tree_spec_attend_spv, sizeof(nexus::vk_spv::k_tree_spec_attend_spv), 6u, 32u, c->p_tree_spec_attend);
    (void)c->create_pipe(nexus::vk_spv::k_flash_mla_decode_fp4_spv, sizeof(nexus::vk_spv::k_flash_mla_decode_fp4_spv), 8u, 36u, c->p_flash_mla_decode_fp4);
    (void)c->create_pipe(nexus::vk_spv::k_lora_delta_add_spv, sizeof(nexus::vk_spv::k_lora_delta_add_spv), 4u, 20u, c->p_lora_delta_add);
    (void)c->create_pipe(nexus::vk_spv::k_mxfp4_gemv_w64_spv, sizeof(nexus::vk_spv::k_mxfp4_gemv_w64_spv), 3u, 16u, c->p_mxfp4_gemv_w64);
    (void)c->create_pipe(nexus::vk_spv::k_i2s_gemv_m1_spv, sizeof(nexus::vk_spv::k_i2s_gemv_m1_spv), 4u, 20u, c->p_i2s_gemv_m1);
    (void)c->create_pipe(nexus::vk_spv::k_nvfp4_gemv_m1_spv, sizeof(nexus::vk_spv::k_nvfp4_gemv_m1_spv), 4u, 20u, c->p_nvfp4_gemv_m1);
    (void)c->create_pipe(nexus::vk_spv::k_fp8_block_gemm_spv, sizeof(nexus::vk_spv::k_fp8_block_gemm_spv), 5u, 28u, c->p_fp8_block_gemm);
    (void)c->create_pipe(nexus::vk_spv::k_quest_page_bounds_spv, sizeof(nexus::vk_spv::k_quest_page_bounds_spv), 3u, 16u, c->p_quest_page_bounds);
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

static uint64_t vk_create_f32(void* r, size_t n, const float* d, char* e, uint32_t ec) {
    uint64_t bytes = 0ull;
    if (!vk_mul_u64(static_cast<uint64_t>(n), sizeof(float), bytes) || bytes > SIZE_MAX) {
        set_err(e, ec, "Vulkan buffer size overflow");
        return 0ull;
    }
    return vk_create_any(static_cast<VulkanCtx*>(r), static_cast<VulkanCtx*>(r)->f32_bufs, static_cast<size_t>(bytes), d, e, ec);
}
static int32_t vk_write_f32(void* r, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(float);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(static_cast<float*>(it->second.mapped) + off, src, cnt * sizeof(float)); return 1;
}
static int32_t vk_read_f32(void* r, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(float);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(dst, static_cast<const float*>(it->second.mapped) + off, cnt * sizeof(float)); return 1;
}
static void vk_destroy_f32(void* r, uint64_t id) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id); if (it == c->f32_bufs.end()) return;
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->destroy_buf(it->second); c->f32_bufs.erase(it);
}

static uint64_t vk_create_bf16(void* r, size_t n, const uint16_t* d, char* e, uint32_t ec) {
    uint64_t bytes = 0ull;
    if (!vk_mul_u64(static_cast<uint64_t>(n), sizeof(uint16_t), bytes) || bytes > SIZE_MAX) {
        set_err(e, ec, "Vulkan buffer size overflow");
        return 0ull;
    }
    return vk_create_any(static_cast<VulkanCtx*>(r), static_cast<VulkanCtx*>(r)->bf16_bufs, static_cast<size_t>(bytes), d, e, ec);
}
static int32_t vk_write_bf16(void* r, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint16_t);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(static_cast<uint16_t*>(it->second.mapped) + off, src, cnt * sizeof(uint16_t)); return 1;
}
static int32_t vk_read_bf16(void* r, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint16_t);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(dst, static_cast<const uint16_t*>(it->second.mapped) + off, cnt * sizeof(uint16_t)); return 1;
}
static void vk_destroy_bf16(void* r, uint64_t id) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id); if (it == c->bf16_bufs.end()) return;
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->destroy_buf(it->second); c->bf16_bufs.erase(it);
}

static uint64_t vk_create_u32(void* r, size_t n, const uint32_t* d, char* e, uint32_t ec) {
    uint64_t bytes = 0ull;
    if (!vk_mul_u64(static_cast<uint64_t>(n), sizeof(uint32_t), bytes) || bytes > SIZE_MAX) {
        set_err(e, ec, "Vulkan buffer size overflow");
        return 0ull;
    }
    return vk_create_any(static_cast<VulkanCtx*>(r), static_cast<VulkanCtx*>(r)->u32_bufs, static_cast<size_t>(bytes), d, e, ec);
}
static int32_t vk_write_u32(void* r, uint64_t id, size_t off, const uint32_t* src, size_t cnt) {
    auto* c = static_cast<VulkanCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->u32_bufs.find(id);
    if (!c->ready || it == c->u32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint32_t);
    if (off > cap || cnt > cap - off) return 0;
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
    else if (qt.qtype == 29) {
        const VkBuf* bs[4]{&qt.storage, x_use, &by, &c->d_iq1_grid};
        ok = c->dispatch_n(c->p_iq1_m, bs, 4u, pc, sizeof(pc), N, M, 1u);
    }
    else if (qt.qtype == 30) ok = c->dispatch3(c->p_bf16, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 39) ok = c->dispatch3(c->p_mxfp4_gemv_w64, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 40) ok = c->dispatch3(c->p_nxq4, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 41) ok = c->dispatch3(c->p_nxq2, qt.storage, *x_use, by, pc, sizeof(pc), N, M, 1u);
    else if (qt.qtype == 43) {
        const VkBuf* bs[4]{&qt.storage, x_use, &by, &c->d_e8_lut};
        ok = c->dispatch_n(c->p_nxq2_e8, bs, 4u, pc, sizeof(pc), N, M, 1u);
    } else if (qt.qtype == 45) {
        const uint32_t pc5[5]{M, N, K, add_to_y ? 1u : 0u, 0u};
        const VkBuf* bs[4]{&qt.storage, x_use, &by, x_use};
        ok = c->dispatch_n(c->p_i2s_gemv_m1, bs, 4u, pc5, sizeof(pc5), N, M, 1u);
    } else if (qt.qtype == 46) {
        const uint32_t pc5[5]{M, N, K, add_to_y ? 1u : 0u, 0u};
        const VkBuf* bs[4]{&qt.storage, x_use, &by, x_use};
        ok = c->dispatch_n(c->p_nvfp4_gemv_m1, bs, 4u, pc5, sizeof(pc5), N, M, 1u);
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

static int32_t vk_mla_kv_pack_q4(void* r, uint64_t d_ckv_in, uint64_t d_slab_q4,
                                 uint64_t d_slot_mapping, uint32_t M, uint32_t d_latent,
                                 uint32_t page_size, uint32_t slab_stride_bytes,
                                 char* e, uint32_t ec) {
    (void)page_size;
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || d_latent == 0u || (d_latent & 31u) != 0u) {
        set_err(e, ec, "Vulkan mla_kv_pack_q4: invalid args");
        return 0;
    }
    const uint32_t n_blk = d_latent >> 5u;
    const uint32_t min_stride = n_blk * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) {
        set_err(e, ec, "Vulkan mla_kv_pack_q4: slab_stride_bytes too small");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto ic = c->f32_bufs.find(d_ckv_in);
    auto is = c->u32_bufs.find(d_slab_q4);
    if (!c->ready || c->p_mla_kv_pack_q4.pipe == VK_NULL_HANDLE ||
        ic == c->f32_bufs.end() || is == c->u32_bufs.end()) {
        return vk_unimpl(e, ec, "mla_kv_pack_q4");
    }
    if (ic->second.bytes < static_cast<size_t>(M) * d_latent * sizeof(float)) {
        set_err(e, ec, "Vulkan mla_kv_pack_q4: input buffer too small");
        return 0;
    }
    const bool has_sm = (d_slot_mapping != 0ull);
    const VkBuf* sm_buf = &is->second;
    if (has_sm) {
        auto im = c->u32_bufs.find(d_slot_mapping);
        if (im == c->u32_bufs.end() || im->second.bytes < static_cast<size_t>(M) * sizeof(uint32_t)) {
            set_err(e, ec, "Vulkan mla_kv_pack_q4: invalid slot_mapping");
            return 0;
        }
        sm_buf = &im->second;
    } else if (is->second.bytes < static_cast<size_t>(M) * stride) {
        set_err(e, ec, "Vulkan mla_kv_pack_q4: slab buffer too small");
        return 0;
    }
    const uint32_t pc[4]{M, d_latent, stride, has_sm ? 1u : 0u};
    const VkBuf* bs[3]{&ic->second, sm_buf, &is->second};
    if (!c->dispatch_n(c->p_mla_kv_pack_q4, bs, 3u, pc, sizeof(pc), n_blk, M, 1u)) {
        set_err(e, ec, "Vulkan mla_kv_pack_q4 dispatch failed");
        return 0;
    }
    return 1;
}

static int32_t vk_mla_attend_paged_q4(void* r, uint64_t d_q_nope, uint64_t d_q_pe,
                                      uint64_t d_slab_q4, uint64_t d_kpe,
                                      uint64_t d_block_table, uint64_t d_seq_lens,
                                      uint64_t d_out, uint32_t M, uint32_t n_heads,
                                      uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                      uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                      float scale, uint64_t d_tree_mask, int32_t io_bf16,
                                      char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || n_heads == 0u || d_latent == 0u || (d_latent & 31u) != 0u ||
        d_latent > 1024u || page_size == 0u) {
        set_err(e, ec, "Vulkan mla_attend_paged_q4: invalid args");
        return 0;
    }
    const uint32_t min_stride = (d_latent >> 5u) * 18u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) {
        set_err(e, ec, "Vulkan mla_attend_paged_q4: slab_stride_bytes too small");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iqn = c->f32_bufs.find(d_q_nope);
    auto islab = c->u32_bufs.find(d_slab_q4);
    auto iout = c->f32_bufs.find(d_out);
    if (!c->ready || c->p_mla_attend_paged_q4.pipe == VK_NULL_HANDLE ||
        iqn == c->f32_bufs.end() || islab == c->u32_bufs.end() || iout == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "mla_attend_paged_q4");
    }
    const VkBuf* b_qp = &iqn->second;
    const VkBuf* b_kp = &iqn->second;
    if (d_rope > 0u) {
        auto iqp = c->f32_bufs.find(d_q_pe);
        auto ikp = c->f32_bufs.find(d_kpe);
        if (iqp == c->f32_bufs.end() || ikp == c->f32_bufs.end()) {
            set_err(e, ec, "Vulkan mla_attend_paged_q4: missing q_pe/kpe");
            return 0;
        }
        b_qp = &iqp->second;
        b_kp = &ikp->second;
    }
    const bool has_bt = (d_block_table != 0ull && c->u32_bufs.count(d_block_table) != 0u);
    const bool has_sl = (d_seq_lens != 0ull && c->u32_bufs.count(d_seq_lens) != 0u);
    const bool has_tm = (d_tree_mask != 0ull && c->u32_bufs.count(d_tree_mask) != 0u);
    const VkBuf* b_bt = has_bt ? &c->u32_bufs[d_block_table] : &islab->second;
    const VkBuf* b_sl = has_sl ? &c->u32_bufs[d_seq_lens] : &islab->second;
    const VkBuf* b_tm = has_tm ? &c->u32_bufs[d_tree_mask] : &islab->second;
    const uint32_t flags = (has_bt ? 1u : 0u) | (has_sl ? 2u : 0u) | (has_tm ? 4u : 0u) | (io_bf16 ? 8u : 0u);
    struct PushParams {
        uint32_t M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, slab_stride_bytes;
        float scale;
        uint32_t flags;
    } pc{M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, stride, scale, flags};
    static_assert(sizeof(PushParams) == 36u, "mla_attend_paged_q4 push constants must be 36 bytes");
    const VkBuf* bs[8]{&iqn->second, b_qp, &islab->second, b_kp, b_bt, b_sl, b_tm, &iout->second};
    if (!c->dispatch_n(c->p_mla_attend_paged_q4, bs, 8u, &pc, sizeof(pc), n_heads, M, 1u)) {
        set_err(e, ec, "Vulkan mla_attend_paged_q4 dispatch failed");
        return 0;
    }
    return 1;
}

static int32_t vk_sparse_indexer_scores(void* r, uint64_t d_q_idx, uint64_t d_k_idx,
                                        uint64_t d_weights, uint64_t d_scores,
                                        uint32_t M, uint32_t n_idx_heads, uint32_t d_idx,
                                        uint32_t kv_len, uint32_t seq_offset, float scale,
                                        int32_t causal, char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || n_idx_heads == 0u || d_idx == 0u || kv_len == 0u) {
        set_err(e, ec, "Vulkan sparse_indexer_scores: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iq = c->f32_bufs.find(d_q_idx);
    auto ik = c->f32_bufs.find(d_k_idx);
    auto iw = c->f32_bufs.find(d_weights);
    auto isc = c->f32_bufs.find(d_scores);
    if (!c->ready || c->p_sparse_indexer_scores.pipe == VK_NULL_HANDLE ||
        iq == c->f32_bufs.end() || ik == c->f32_bufs.end() ||
        iw == c->f32_bufs.end() || isc == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "sparse_indexer_scores");
    }
    if (iq->second.bytes < static_cast<size_t>(M) * n_idx_heads * d_idx * sizeof(float) ||
        ik->second.bytes < static_cast<size_t>(kv_len) * d_idx * sizeof(float) ||
        iw->second.bytes < static_cast<size_t>(M) * n_idx_heads * sizeof(float) ||
        isc->second.bytes < static_cast<size_t>(M) * kv_len * sizeof(float)) {
        set_err(e, ec, "Vulkan sparse_indexer_scores: buffer too small");
        return 0;
    }
    struct PushParams {
        uint32_t M, n_idx_heads, d_idx, kv_len, seq_offset;
        float scale;
        uint32_t causal;
    } pc{M, n_idx_heads, d_idx, kv_len, seq_offset, scale, causal ? 1u : 0u};
    static_assert(sizeof(PushParams) == 28u, "sparse_indexer_scores push constants must be 28 bytes");
    const VkBuf* bs[4]{&iq->second, &ik->second, &iw->second, &isc->second};
    if (!c->dispatch_n(c->p_sparse_indexer_scores, bs, 4u, &pc, sizeof(pc), (kv_len + 3u) / 4u, M, 1u)) {
        set_err(e, ec, "Vulkan sparse_indexer_scores dispatch failed");
        return 0;
    }
    return 1;
}

static int32_t vk_moe_expert_cache_init(void* r, uint64_t cache_id, uint32_t num_slots,
                                        uint32_t H, uint32_t F, int32_t gate_up_qtype,
                                        int32_t down_qtype, uint64_t slot_bytes_hint,
                                        char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || cache_id == 0ull || num_slots == 0u || H == 0u || F == 0u ||
        (H & 31u) != 0u || (F & 31u) != 0u ||
        (gate_up_qtype != 2 && gate_up_qtype != 8) ||
        (down_qtype != 2 && down_qtype != 8)) {
        set_err(e, ec, "Vulkan moe_expert_cache_init: invalid args");
        return 0;
    }
    const size_t min_gu = static_cast<size_t>(F) * static_cast<size_t>(vk_quant_row_bytes(gate_up_qtype, H));
    const size_t min_dn = static_cast<size_t>(H) * static_cast<size_t>(vk_quant_row_bytes(down_qtype, F));
    const size_t slot_gu = (slot_bytes_hint >= min_gu) ? static_cast<size_t>(slot_bytes_hint) : min_gu;
    const size_t slot_dn = (slot_bytes_hint >= min_dn) ? static_cast<size_t>(slot_bytes_hint) : min_dn;
    const size_t total = (slot_gu * 2u + slot_dn) * static_cast<size_t>(num_slots);
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(e, ec, "Vulkan backend not initialized"); return 0; }
    uint64_t old_b = 0ull;
    auto old = c->moe_caches.find(cache_id);
    if (old != c->moe_caches.end()) old_b = old->second.total_bytes;
    const uint64_t net = (c->vram_used >= old_b) ? (c->vram_used - old_b) : 0ull;
    if (net + total > c->vram_budget) {
        set_err(e, ec, "Vulkan moe_expert_cache_init: VRAM budget exceeded");
        return 0;
    }
    VkMoeExpertCache mc{};
    mc.num_slots = num_slots;
    mc.H = H;
    mc.F = F;
    mc.gate_up_qtype = gate_up_qtype;
    mc.down_qtype = down_qtype;
    mc.slot_gu_bytes = slot_gu;
    mc.slot_down_bytes = slot_dn;
    mc.total_bytes = total;
    mc.gate_slots.resize(num_slots);
    mc.up_slots.resize(num_slots);
    mc.down_slots.resize(num_slots);
    mc.populated.assign(num_slots, 0u);
    bool ok = true;
    for (uint32_t s = 0u; s < num_slots && ok; ++s) {
        ok = c->create_host_buf(slot_gu, nullptr, mc.gate_slots[s]) &&
             c->create_host_buf(slot_gu, nullptr, mc.up_slots[s]) &&
             c->create_host_buf(slot_dn, nullptr, mc.down_slots[s]);
    }
    if (!ok) {
        for (auto& b : mc.gate_slots) c->destroy_buf(b);
        for (auto& b : mc.up_slots) c->destroy_buf(b);
        for (auto& b : mc.down_slots) c->destroy_buf(b);
        set_err(e, ec, "Vulkan moe_expert_cache_init: buffer alloc failed");
        return 0;
    }
    if (old != c->moe_caches.end()) {
        for (auto& b : old->second.gate_slots) c->destroy_buf(b);
        for (auto& b : old->second.up_slots) c->destroy_buf(b);
        for (auto& b : old->second.down_slots) c->destroy_buf(b);
        c->moe_caches.erase(old);
    }
    c->moe_caches.emplace(cache_id, std::move(mc));
    c->vram_used = net + total;
    return 1;
}

static int32_t vk_moe_expert_exec_slot(void* r, uint64_t cache_id, uint32_t slot_idx,
                                       uint64_t d_x, uint64_t d_y, uint32_t H, uint32_t F,
                                       int32_t act_kind, int32_t add_to_y, float route_weight,
                                       const uint8_t* opt_gate, uint64_t opt_gate_bytes,
                                       const uint8_t* opt_up, uint64_t opt_up_bytes,
                                       const uint8_t* opt_down, uint64_t opt_down_bytes,
                                       char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c) return 0;
    if (act_kind != 0) {
        set_err(e, ec, "Vulkan moe_expert_exec_slot supports act_kind=0 (SwiGLU) only");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto ic = c->moe_caches.find(cache_id);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || ic == c->moe_caches.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "Vulkan moe_expert_exec_slot: missing cache or buffer");
        return 0;
    }
    auto& mc = ic->second;
    if (slot_idx >= mc.num_slots || H != mc.H || F != mc.F) {
        set_err(e, ec, "Vulkan moe_expert_exec_slot: slot or shape mismatch");
        return 0;
    }
    if (opt_gate || opt_up || opt_down) {
        if (!opt_gate || !opt_up || !opt_down) {
            set_err(e, ec, "Vulkan moe_expert_exec_slot: partial host weight upload rejected");
            return 0;
        }
        const size_t min_gu = static_cast<size_t>(F) * static_cast<size_t>(vk_quant_row_bytes(mc.gate_up_qtype, H));
        const size_t min_dn = static_cast<size_t>(H) * static_cast<size_t>(vk_quant_row_bytes(mc.down_qtype, F));
        if (opt_gate_bytes < min_gu || opt_up_bytes < min_gu || opt_down_bytes < min_dn ||
            min_gu > mc.slot_gu_bytes || min_dn > mc.slot_down_bytes) {
            set_err(e, ec, "Vulkan moe_expert_exec_slot: host weight size mismatch");
            return 0;
        }
        std::memcpy(mc.gate_slots[slot_idx].mapped, opt_gate, min_gu);
        std::memcpy(mc.up_slots[slot_idx].mapped, opt_up, min_gu);
        std::memcpy(mc.down_slots[slot_idx].mapped, opt_down, min_dn);
        mc.populated[slot_idx] = 1u;
    } else if (!mc.populated[slot_idx]) {
        set_err(e, ec, "Vulkan moe_expert_exec_slot: slot not populated");
        return 0;
    }
    const VkPipe& p_gu = (mc.gate_up_qtype == 2) ? c->p_q4 : c->p_q8;
    const VkPipe& p_dn = (mc.down_qtype == 2) ? c->p_q4 : c->p_q8;
    if (p_gu.pipe == VK_NULL_HANDLE || p_dn.pipe == VK_NULL_HANDLE || c->p_silu.pipe == VK_NULL_HANDLE) {
        return vk_unimpl(e, ec, "moe_expert_exec_slot");
    }
    const size_t f_b = static_cast<size_t>(F) * sizeof(float);
    const size_t h_b = static_cast<size_t>(H) * sizeof(float);
    if (!c->ensure_scratch(c->scratch_gate, f_b) ||
        !c->ensure_scratch(c->scratch_up, f_b) ||
        !c->ensure_scratch(c->scratch_act, f_b) ||
        !c->ensure_scratch(c->scratch_y, h_b)) {
        set_err(e, ec, "Vulkan moe_expert_exec_slot: scratch alloc failed");
        return 0;
    }
    const uint32_t pc_gu[4]{1u, F, H, 0u};
    const uint32_t pc_dn[4]{1u, H, F, 0u};
    if (!c->dispatch3(p_gu, mc.gate_slots[slot_idx], ix->second, c->scratch_gate, pc_gu, sizeof(pc_gu), F, 1u, 1u) ||
        !c->dispatch3(p_gu, mc.up_slots[slot_idx], ix->second, c->scratch_up, pc_gu, sizeof(pc_gu), F, 1u, 1u) ||
        !c->dispatch3(c->p_silu, c->scratch_gate, c->scratch_up, c->scratch_act, &F, sizeof(F), (F + 127u) / 128u, 1u, 1u) ||
        !c->dispatch3(p_dn, mc.down_slots[slot_idx], c->scratch_act, c->scratch_y, pc_dn, sizeof(pc_dn), H, 1u, 1u)) {
        set_err(e, ec, "Vulkan moe_expert_exec_slot: dispatch failed");
        return 0;
    }
    const auto* src = static_cast<const float*>(c->scratch_y.mapped);
    auto* dst = static_cast<float*>(iy->second.mapped);
    if (add_to_y) {
        for (uint32_t h = 0u; h < H; ++h) dst[h] += src[h] * route_weight;
    } else {
        for (uint32_t h = 0u; h < H; ++h) dst[h] = src[h] * route_weight;
    }
    c->gemm_calls++;
    return 1;
}

static int32_t vk_flash_mla_decode_fp4(void* r, uint64_t d_q_nope, uint64_t d_q_pe,
                                       uint64_t d_ckv_fp4, uint64_t d_kpe,
                                       uint64_t d_block_table, uint64_t d_seq_lens,
                                       uint64_t d_out, uint32_t M, uint32_t n_heads,
                                       uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                       uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                       float scale, uint64_t d_tree_mask, int32_t io_bf16,
                                       char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || n_heads == 0u || d_latent == 0u || (d_latent & 31u) != 0u ||
        d_latent > 1024u || page_size == 0u) {
        set_err(e, ec, "Vulkan flash_mla_decode_fp4: invalid args");
        return 0;
    }
    const uint32_t min_stride = (d_latent >> 5u) * 17u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) {
        set_err(e, ec, "Vulkan flash_mla_decode_fp4: slab_stride_bytes too small");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iqn = c->f32_bufs.find(d_q_nope);
    auto islab = c->u32_bufs.find(d_ckv_fp4);
    auto iout = c->f32_bufs.find(d_out);
    if (!c->ready || c->p_flash_mla_decode_fp4.pipe == VK_NULL_HANDLE ||
        iqn == c->f32_bufs.end() || islab == c->u32_bufs.end() || iout == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "flash_mla_decode_fp4");
    }
    const VkBuf* b_qp = &iqn->second;
    const VkBuf* b_kp = &iqn->second;
    if (d_rope > 0u) {
        auto iqp = c->f32_bufs.find(d_q_pe);
        auto ikp = c->f32_bufs.find(d_kpe);
        if (iqp == c->f32_bufs.end() || ikp == c->f32_bufs.end()) {
            set_err(e, ec, "Vulkan flash_mla_decode_fp4: missing q_pe/kpe");
            return 0;
        }
        b_qp = &iqp->second;
        b_kp = &ikp->second;
    }
    const bool has_bt = (d_block_table != 0ull && c->u32_bufs.count(d_block_table) != 0u);
    const bool has_sl = (d_seq_lens != 0ull && c->u32_bufs.count(d_seq_lens) != 0u);
    const bool has_tm = (d_tree_mask != 0ull && c->u32_bufs.count(d_tree_mask) != 0u);
    const VkBuf* b_bt = has_bt ? &c->u32_bufs[d_block_table] : &islab->second;
    const VkBuf* b_sl = has_sl ? &c->u32_bufs[d_seq_lens] : &islab->second;
    const VkBuf* b_tm = has_tm ? &c->u32_bufs[d_tree_mask] : &islab->second;
    const uint32_t flags = (has_bt ? 1u : 0u) | (has_sl ? 2u : 0u) | (has_tm ? 4u : 0u) | (io_bf16 ? 8u : 0u);
    struct PushParams {
        uint32_t M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, slab_stride_bytes;
        float scale;
        uint32_t flags;
    } pc{M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, stride, scale, flags};
    static_assert(sizeof(PushParams) == 36u, "flash_mla_decode_fp4 push constants must be 36 bytes");
    const VkBuf* bs[8]{&iqn->second, b_qp, &islab->second, b_kp, b_bt, b_sl, b_tm, &iout->second};
    if (!c->dispatch_n(c->p_flash_mla_decode_fp4, bs, 8u, &pc, sizeof(pc), n_heads, M, 1u)) {
        set_err(e, ec, "Vulkan flash_mla_decode_fp4 dispatch failed");
        return 0;
    }
    return 1;
}

static int32_t vk_deltanet_chunk_wy(void* r, uint64_t d_q, uint64_t d_k, uint64_t d_v,
                                    uint64_t d_beta, uint64_t d_decay, uint64_t d_state_io,
                                    uint64_t d_out, uint32_t M, uint32_t nqk, uint32_t nv,
                                    uint32_t dk, uint32_t dv, uint32_t chunk_size,
                                    char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || nqk == 0u || nv == 0u || dk == 0u || dv == 0u) {
        set_err(e, ec, "Vulkan deltanet_chunk_wy: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iq = c->f32_bufs.find(d_q);
    auto ik = c->f32_bufs.find(d_k);
    auto iv = c->f32_bufs.find(d_v);
    auto ib = c->f32_bufs.find(d_beta);
    auto id = c->f32_bufs.find(d_decay);
    auto is = c->f32_bufs.find(d_state_io);
    auto io = c->f32_bufs.find(d_out);
    if (!c->ready || c->p_deltanet_chunk_wy.pipe == VK_NULL_HANDLE ||
        iq == c->f32_bufs.end() || ik == c->f32_bufs.end() || iv == c->f32_bufs.end() ||
        ib == c->f32_bufs.end() || id == c->f32_bufs.end() || is == c->f32_bufs.end() ||
        io == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "deltanet_chunk_wy");
    }
    struct PushParams {
        uint32_t M, nqk, nv, dk, dv, chunk_size, flags;
    } pc{M, nqk, nv, dk, dv, chunk_size, 0u};
    static_assert(sizeof(PushParams) == 28u, "deltanet_chunk_wy push constants must be 28 bytes");
    const VkBuf* bs[7]{&iq->second, &ik->second, &iv->second, &ib->second, &id->second, &is->second, &io->second};
    if (!c->dispatch_n(c->p_deltanet_chunk_wy, bs, 7u, &pc, sizeof(pc), nv, 1u, 1u)) {
        set_err(e, ec, "Vulkan deltanet_chunk_wy dispatch failed");
        return 0;
    }
    return 1;
}

static int32_t vk_tree_spec_attend(void* r, uint64_t d_q, uint64_t d_kc, uint64_t d_vc,
                                   uint64_t d_tree_mask, uint64_t d_pos_ids, uint64_t d_out,
                                   uint32_t M, uint32_t prefix_len, uint32_t n_heads,
                                   uint32_t n_kv_heads, uint32_t head_dim, uint32_t max_seq,
                                   float scale, char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || n_heads == 0u || n_kv_heads == 0u ||
        (n_heads % n_kv_heads) != 0u || head_dim == 0u || max_seq == 0u) {
        set_err(e, ec, "Vulkan tree_spec_attend: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iq = c->f32_bufs.find(d_q);
    auto ik = c->f32_bufs.find(d_kc);
    auto iv = c->f32_bufs.find(d_vc);
    auto io = c->f32_bufs.find(d_out);
    if (!c->ready || c->p_tree_spec_attend.pipe == VK_NULL_HANDLE ||
        iq == c->f32_bufs.end() || ik == c->f32_bufs.end() ||
        iv == c->f32_bufs.end() || io == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "tree_spec_attend");
    }
    const bool has_tm = (d_tree_mask != 0ull && c->u32_bufs.count(d_tree_mask) != 0u);
    const bool has_pid = (d_pos_ids != 0ull && c->u32_bufs.count(d_pos_ids) != 0u);
    const VkBuf* b_tm = has_tm ? &c->u32_bufs[d_tree_mask] : &iq->second;
    const VkBuf* b_pid = has_pid ? &c->u32_bufs[d_pos_ids] : &iq->second;
    const uint32_t flags = (has_tm ? 1u : 0u) | (has_pid ? 2u : 0u);
    struct PushParams {
        uint32_t M, prefix_len, n_heads, n_kv_heads, head_dim, max_seq;
        float scale;
        uint32_t flags;
    } pc{M, prefix_len, n_heads, n_kv_heads, head_dim, max_seq, scale, flags};
    static_assert(sizeof(PushParams) == 32u, "tree_spec_attend push constants must be 32 bytes");
    const VkBuf* bs[6]{&iq->second, &ik->second, &iv->second, b_tm, b_pid, &io->second};
    if (!c->dispatch_n(c->p_tree_spec_attend, bs, 6u, &pc, sizeof(pc), n_heads, M, 1u)) {
        set_err(e, ec, "Vulkan tree_spec_attend dispatch failed");
        return 0;
    }
    return 1;
}

static int32_t vk_mxfp4_gemv_m1(void* r, uint64_t d_w_mxfp4, uint64_t d_x,
                                uint64_t d_y, uint32_t N, uint32_t K,
                                uint64_t d_bias_or_zero, int32_t add_to_y,
                                char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || N == 0u || K == 0u || (K & 31u) != 0u) {
        set_err(e, ec, "Vulkan mxfp4_gemv_m1: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_mxfp4);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || c->p_mxfp4_gemv_w64.pipe == VK_NULL_HANDLE ||
        iw == c->u32_bufs.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "mxfp4_gemv_m1");
    }
    const bool has_bias = (d_bias_or_zero != 0ull);
    const VkBuf* bias_buf = nullptr;
    if (has_bias) {
        auto ib = c->f32_bufs.find(d_bias_or_zero);
        if (ib == c->f32_bufs.end() || ib->second.bytes < static_cast<size_t>(N) * sizeof(float)) {
            set_err(e, ec, "Vulkan mxfp4_gemv_m1: invalid bias buffer");
            return 0;
        }
        if (!ib->second.mapped || !iy->second.mapped) {
            return vk_unimpl(e, ec, "mxfp4_gemv_m1 bias on unmapped DEVICE_LOCAL buffers");
        }
        bias_buf = &ib->second;
    }
    const uint32_t pc[4]{1u, N, K, add_to_y ? 1u : 0u};
    if (!c->dispatch3(c->p_mxfp4_gemv_w64, iw->second, ix->second, iy->second, pc, sizeof(pc), N, 1u, 1u)) {
        set_err(e, ec, "Vulkan mxfp4_gemv_m1 dispatch failed");
        return 0;
    }
    if (bias_buf) {
        const auto* bp = static_cast<const float*>(bias_buf->mapped);
        auto* yp = static_cast<float*>(iy->second.mapped);
        for (uint32_t i = 0u; i < N; ++i) yp[i] += bp[i];
    }
    c->gemm_calls++;
    return 1;
}

static int32_t vk_lora_delta_add(void* r, uint64_t d_x, uint64_t d_a, uint64_t d_b,
                                 uint64_t d_y, uint32_t M, uint32_t K, uint32_t N,
                                 uint32_t rank, float scale, char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || K == 0u || N == 0u || rank == 0u) {
        set_err(e, ec, "Vulkan lora_delta_add: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto ix = c->f32_bufs.find(d_x);
    auto ia = c->f32_bufs.find(d_a);
    auto ib = c->f32_bufs.find(d_b);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || c->p_lora_delta_add.pipe == VK_NULL_HANDLE ||
        ix == c->f32_bufs.end() || ia == c->f32_bufs.end() ||
        ib == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "lora_delta_add");
    }
    struct PushParams {
        uint32_t M, K, N, rank;
        float scale;
    } pc{M, K, N, rank, scale};
    static_assert(sizeof(PushParams) == 20u, "lora_delta_add push constants must be 20 bytes");
    const VkBuf* bs[4]{&ix->second, &ia->second, &ib->second, &iy->second};
    if (!c->dispatch_n(c->p_lora_delta_add, bs, 4u, &pc, sizeof(pc), M, 1u, 1u)) {
        set_err(e, ec, "Vulkan lora_delta_add dispatch failed");
        return 0;
    }
    return 1;
}

static int32_t vk_i2s_gemv_m1(void* r, uint64_t d_w_i2s, uint64_t d_x,
                              uint64_t d_y, uint32_t N, uint32_t K,
                              uint64_t d_bias_or_zero, int32_t add_to_y,
                              char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || N == 0u || K == 0u || (K & 127u) != 0u) {
        set_err(e, ec, "Vulkan i2s_gemv_m1: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_i2s);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || c->p_i2s_gemv_m1.pipe == VK_NULL_HANDLE ||
        iw == c->u32_bufs.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "i2s_gemv_m1");
    }
    uint64_t need_w = 0ull, need_x = 0ull, need_y = 0ull;
    if (!vk_mul_u64(static_cast<uint64_t>(N), static_cast<uint64_t>(K >> 7u) * 36ull, need_w) ||
        !vk_mul_u64(static_cast<uint64_t>(K), sizeof(float), need_x) ||
        !vk_mul_u64(static_cast<uint64_t>(N), sizeof(float), need_y)) {
        set_err(e, ec, "Vulkan i2s_gemv_m1: size overflow");
        return 0;
    }
    if (iw->second.bytes < need_w || ix->second.bytes < need_x || iy->second.bytes < need_y) {
        set_err(e, ec, "Vulkan i2s_gemv_m1: buffer too small");
        return 0;
    }
    uint32_t flags = 0u;
    const VkBuf* b_bias = &ix->second;
    if (d_bias_or_zero != 0ull) {
        auto ib = c->f32_bufs.find(d_bias_or_zero);
        if (ib == c->f32_bufs.end() || ib->second.bytes < need_y) {
            set_err(e, ec, "Vulkan i2s_gemv_m1: invalid bias buffer");
            return 0;
        }
        b_bias = &ib->second;
        flags = 1u;
    }
    struct PushParams {
        uint32_t M, N, K, add_to_y, flags;
    } pc{1u, N, K, add_to_y ? 1u : 0u, flags};
    static_assert(sizeof(PushParams) == 20u, "i2s_gemv_m1 push constants must be 20 bytes");
    const VkBuf* bs[4]{&iw->second, &ix->second, &iy->second, b_bias};
    if (!c->dispatch_n(c->p_i2s_gemv_m1, bs, 4u, &pc, sizeof(pc), N, 1u, 1u)) {
        set_err(e, ec, "Vulkan i2s_gemv_m1 dispatch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
}

static int32_t vk_nvfp4_gemv_m1(void* r, uint64_t d_w_nvfp4, uint64_t d_x,
                                uint64_t d_y, uint32_t N, uint32_t K,
                                uint64_t d_bias_or_zero, int32_t add_to_y,
                                char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || N == 0u || K == 0u || (K & 15u) != 0u) {
        set_err(e, ec, "Vulkan nvfp4_gemv_m1: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_nvfp4);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || c->p_nvfp4_gemv_m1.pipe == VK_NULL_HANDLE ||
        iw == c->u32_bufs.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "nvfp4_gemv_m1");
    }
    uint64_t need_w = 0ull, need_x = 0ull, need_y = 0ull;
    if (!vk_mul_u64(static_cast<uint64_t>(N), static_cast<uint64_t>(K >> 4u) * 9ull, need_w) ||
        !vk_mul_u64(static_cast<uint64_t>(K), sizeof(float), need_x) ||
        !vk_mul_u64(static_cast<uint64_t>(N), sizeof(float), need_y)) {
        set_err(e, ec, "Vulkan nvfp4_gemv_m1: size overflow");
        return 0;
    }
    if (iw->second.bytes < need_w || ix->second.bytes < need_x || iy->second.bytes < need_y) {
        set_err(e, ec, "Vulkan nvfp4_gemv_m1: buffer too small");
        return 0;
    }
    uint32_t flags = 0u;
    const VkBuf* b_bias = &ix->second;
    if (d_bias_or_zero != 0ull) {
        auto ib = c->f32_bufs.find(d_bias_or_zero);
        if (ib == c->f32_bufs.end() || ib->second.bytes < need_y) {
            set_err(e, ec, "Vulkan nvfp4_gemv_m1: invalid bias buffer");
            return 0;
        }
        b_bias = &ib->second;
        flags = 1u;
    }
    struct PushParams {
        uint32_t M, N, K, add_to_y, flags;
    } pc{1u, N, K, add_to_y ? 1u : 0u, flags};
    static_assert(sizeof(PushParams) == 20u, "nvfp4_gemv_m1 push constants must be 20 bytes");
    const VkBuf* bs[4]{&iw->second, &ix->second, &iy->second, b_bias};
    if (!c->dispatch_n(c->p_nvfp4_gemv_m1, bs, 4u, &pc, sizeof(pc), N, 1u, 1u)) {
        set_err(e, ec, "Vulkan nvfp4_gemv_m1 dispatch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
}

static int32_t vk_fp8_block_gemm(void* r, uint64_t d_w_fp8, uint64_t d_scales,
                                 uint64_t d_x, uint64_t d_y,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 uint32_t block_r, uint32_t block_c,
                                 uint64_t d_bias_or_zero, int32_t add_to_y,
                                 char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || M == 0u || N == 0u || K == 0u) {
        set_err(e, ec, "Vulkan fp8_block_gemm: invalid args");
        return 0;
    }
    const uint32_t br = (block_r == 0u) ? 128u : block_r;
    const uint32_t bc = (block_c == 0u) ? 128u : block_c;
    const uint64_t sc_r = (static_cast<uint64_t>(N) - 1ull) / br + 1ull;
    const uint64_t sc_c = (static_cast<uint64_t>(K) - 1ull) / bc + 1ull;
    uint64_t need_w = 0ull, sc_el = 0ull, need_sc = 0ull, x_el = 0ull, need_x = 0ull, y_el = 0ull, need_y = 0ull, need_b = 0ull;
    if (!vk_mul_u64(N, K, need_w) || !vk_mul_u64(sc_r, sc_c, sc_el) || !vk_mul_u64(sc_el, sizeof(float), need_sc) ||
        !vk_mul_u64(M, K, x_el) || !vk_mul_u64(x_el, sizeof(float), need_x) ||
        !vk_mul_u64(M, N, y_el) || !vk_mul_u64(y_el, sizeof(float), need_y) ||
        !vk_mul_u64(N, sizeof(float), need_b)) {
        set_err(e, ec, "Vulkan fp8_block_gemm: size overflow");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_fp8);
    auto is = c->f32_bufs.find(d_scales);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || c->p_fp8_block_gemm.pipe == VK_NULL_HANDLE ||
        iw == c->u32_bufs.end() || is == c->f32_bufs.end() ||
        ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "fp8_block_gemm");
    }
    if (iw->second.bytes < need_w || is->second.bytes < need_sc ||
        ix->second.bytes < need_x || iy->second.bytes < need_y) {
        set_err(e, ec, "Vulkan fp8_block_gemm: buffer too small");
        return 0;
    }
    uint32_t flags = 0u;
    const VkBuf* b_bias = &ix->second;
    if (d_bias_or_zero != 0ull) {
        auto ib = c->f32_bufs.find(d_bias_or_zero);
        if (ib == c->f32_bufs.end() || ib->second.bytes < need_b) {
            set_err(e, ec, "Vulkan fp8_block_gemm: invalid bias buffer");
            return 0;
        }
        b_bias = &ib->second;
        flags = 1u;
    }
    struct PushParams {
        uint32_t M, N, K, block_r, block_c, add_to_y, flags;
    } pc{M, N, K, br, bc, add_to_y ? 1u : 0u, flags};
    static_assert(sizeof(PushParams) == 28u, "fp8_block_gemm push constants must be 28 bytes");
    const VkBuf* bs[5]{&iw->second, &is->second, &ix->second, &iy->second, b_bias};
    if (!c->dispatch_n(c->p_fp8_block_gemm, bs, 5u, &pc, sizeof(pc), N, M, 1u)) {
        set_err(e, ec, "Vulkan fp8_block_gemm dispatch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
}

static int32_t vk_quest_page_bounds(void* r, uint64_t d_k_pages,
                                    uint64_t d_out_k_min, uint64_t d_out_k_max,
                                    uint32_t num_pages, uint32_t page_size, uint32_t head_dim,
                                    char* e, uint32_t ec) {
    auto* c = static_cast<VulkanCtx*>(r);
    if (!c || num_pages == 0u || page_size == 0u || head_dim == 0u) {
        set_err(e, ec, "Vulkan quest_page_bounds: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto ik = c->f32_bufs.find(d_k_pages);
    auto imn = c->f32_bufs.find(d_out_k_min);
    auto imx = c->f32_bufs.find(d_out_k_max);
    if (!c->ready || c->p_quest_page_bounds.pipe == VK_NULL_HANDLE ||
        ik == c->f32_bufs.end() || imn == c->f32_bufs.end() || imx == c->f32_bufs.end()) {
        return vk_unimpl(e, ec, "quest_page_bounds");
    }
    uint64_t pd = 0ull, k_el = 0ull, need_k = 0ull, need_out = 0ull;
    if (!vk_mul_u64(num_pages, head_dim, pd) ||
        !vk_mul_u64(pd, page_size, k_el) ||
        !vk_mul_u64(k_el, sizeof(float), need_k) ||
        !vk_mul_u64(pd, sizeof(float), need_out)) {
        set_err(e, ec, "Vulkan quest_page_bounds: size overflow");
        return 0;
    }
    if (ik->second.bytes < need_k || imn->second.bytes < need_out || imx->second.bytes < need_out) {
        set_err(e, ec, "Vulkan quest_page_bounds: buffer too small");
        return 0;
    }
    struct PushParams {
        uint32_t num_pages, page_size, head_dim, flags;
    } pc{num_pages, page_size, head_dim, 0u};
    static_assert(sizeof(PushParams) == 16u, "quest_page_bounds push constants must be 16 bytes");
    const VkBuf* bs[3]{&ik->second, &imn->second, &imx->second};
    if (!c->dispatch_n(c->p_quest_page_bounds, bs, 3u, &pc, sizeof(pc), (head_dim + 63u) / 64u, num_pages, 1u)) {
        set_err(e, ec, "Vulkan quest_page_bounds dispatch failed");
        return 0;
    }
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
    vt3.mla_kv_pack_q4 = vk_mla_kv_pack_q4;
    vt3.mla_attend_paged_q4 = vk_mla_attend_paged_q4;
    vt3.sparse_indexer_scores = vk_sparse_indexer_scores;
    vt3.moe_expert_cache_init = vk_moe_expert_cache_init;
    vt3.moe_expert_exec_slot = vk_moe_expert_exec_slot;
    vt3.flash_mla_decode_fp4 = vk_flash_mla_decode_fp4;
    vt3.deltanet_chunk_wy = vk_deltanet_chunk_wy;
    vt3.tree_spec_attend = vk_tree_spec_attend;
    vt3.mxfp4_gemv_m1 = vk_mxfp4_gemv_m1;
    vt3.lora_delta_add = vk_lora_delta_add;
    vt3.i2s_gemv_m1 = vk_i2s_gemv_m1;
    vt3.nvfp4_gemv_m1 = vk_nvfp4_gemv_m1;
    vt3.fp8_block_gemm = vk_fp8_block_gemm;
    vt3.quest_page_bounds = vk_quest_page_bounds;
    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
