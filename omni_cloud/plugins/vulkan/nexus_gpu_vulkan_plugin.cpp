// NEXUS v42.0 OMEGA Vulkan Compute Backend Plugin (ABI v3 + v2, default OFF).
// Uses build-time compiled GLSL subgroup compute shaders via cmake/embed_spv.cmake (zero committed .spv).
// Provides real VkInstance/VkDevice enumeration, VRAM buffers, Q4_0/Q8_0/RMSNorm/SiLU*Mul compute dispatch,
// and honest error reporting for ops whose shaders are not compiled or not yet present.

#include "cloud/nexus_gpu_plugin_abi.h"

#include <vulkan/vulkan.h>

#if defined(NEXUS_VK_HAS_SPV) && NEXUS_VK_HAS_SPV
#include "q4_0_gemv_spv.hpp"
#include "q8_0_gemv_spv.hpp"
#include "rmsnorm_spv.hpp"
#include "silu_mul_spv.hpp"
#endif

#include <algorithm>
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

static void set_err(char* err_buf, uint32_t err_cap, const std::string& msg) noexcept {
    if (!err_buf || err_cap == 0u) return;
    std::snprintf(err_buf, err_cap, "%s", msg.c_str());
}

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    size_t bytes = 0u;
    void* mapped = nullptr;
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
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPipe p_q4{}, p_q8{}, p_rms{}, p_silu{};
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
    }

    void destroy_pipe(VkPipe& p) noexcept {
        if (device == VK_NULL_HANDLE) return;
        if (p.pipe != VK_NULL_HANDLE) { vkDestroyPipeline(device, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
        if (p.layout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
        if (p.dsl != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
        if (p.mod != VK_NULL_HANDLE) { vkDestroyShaderModule(device, p.mod, nullptr); p.mod = VK_NULL_HANDLE; }
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const noexcept {
        for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        return UINT32_MAX;
    }

    bool create_host_buf(size_t bytes, const void* init, VkBuf& out) noexcept {
        const size_t alloc_b = std::max<size_t>((bytes + 3u) & ~size_t(3u), 16u);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = alloc_b;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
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
        if (init && bytes > 0u) std::memcpy(out.mapped, init, bytes);
        else std::memset(out.mapped, 0, alloc_b);
        return true;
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
        return true;
    }

    bool dispatch3(const VkPipe& p, const VkBuf& b0, const VkBuf& b1, const VkBuf& b2,
                   const void* pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) noexcept {
        if (p.pipe == VK_NULL_HANDLE || desc_pool == VK_NULL_HANDLE || cmd_pool == VK_NULL_HANDLE) return false;
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &dsai, &ds) != VK_SUCCESS) return false;
        VkDescriptorBufferInfo bi[3]{
            {b0.buf, 0u, VK_WHOLE_SIZE},
            {b1.buf, 0u, VK_WHOLE_SIZE},
            {b2.buf, 0u, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet ws[3]{};
        for (uint32_t i = 0u; i < 3u; ++i) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds;
            ws[i].dstBinding = i;
            ws[i].descriptorCount = 1u;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(device, 3u, ws, 0u, nullptr);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        bool ok = (vkAllocateCommandBuffers(device, &cbai, &cb) == VK_SUCCESS);
        if (ok) {
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cb, &cbbi);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0u, 1u, &ds, 0u, nullptr);
            if (pc && pc_bytes > 0u) vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, pc_bytes, pc);
            vkCmdDispatch(cb, gx, gy, gz);
            vkEndCommandBuffer(cb);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1u;
            si.pCommandBuffers = &cb;
            ok = (vkQueueSubmit(compute_queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS) &&
                 (vkQueueWaitIdle(compute_queue) == VK_SUCCESS);
            vkFreeCommandBuffers(device, cmd_pool, 1u, &cb);
        }
        (void)vkFreeDescriptorSets(device, desc_pool, 1u, &ds);
        return ok;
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
            destroy_pipe(p_q4); destroy_pipe(p_q8); destroy_pipe(p_rms); destroy_pipe(p_silu);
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
    caps |= NEXUS_GPU_CAP_QUANT;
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
    (void)vkCreateCommandPool(c->device, &cpci, nullptr, &c->cmd_pool);
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96u};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 32u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &dps;
    (void)vkCreateDescriptorPool(c->device, &dpci, nullptr, &c->desc_pool);
#if defined(NEXUS_VK_HAS_SPV) && NEXUS_VK_HAS_SPV
    (void)c->create_pipe(nexus::vk_spv::k_q4_0_gemv_spv, sizeof(nexus::vk_spv::k_q4_0_gemv_spv), 3u, 16u, c->p_q4);
    (void)c->create_pipe(nexus::vk_spv::k_q8_0_gemv_spv, sizeof(nexus::vk_spv::k_q8_0_gemv_spv), 3u, 16u, c->p_q8);
    (void)c->create_pipe(nexus::vk_spv::k_rmsnorm_spv, sizeof(nexus::vk_spv::k_rmsnorm_spv), 3u, 16u, c->p_rms);
    (void)c->create_pipe(nexus::vk_spv::k_silu_mul_spv, sizeof(nexus::vk_spv::k_silu_mul_spv), 3u, 4u, c->p_silu);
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
    if (c->ready && c->device != VK_NULL_HANDLE) (void)vkDeviceWaitIdle(c->device);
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
    if (!c || !data || rows == 0u || cols == 0u || (cols % 32u) != 0u || (qtype != 2 && qtype != 8)) {
        return vk_unimpl(e, ec, "put_tensor_quant (unsupported qtype)");
    }
    const uint64_t need = static_cast<uint64_t>(rows) * (cols / 32u) * (qtype == 2 ? 18ull : 34ull);
    if (bytes < need) { set_err(e, ec, "Vulkan put_tensor_quant: buffer too small"); return 0; }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) return 0;
    VkBuf b{};
    if (!c->create_host_buf(static_cast<size_t>(need), data, b)) { set_err(e, ec, "Vulkan quant buffer alloc failed"); return 0; }
    auto old = c->quant_tensors.find(tid);
    if (old != c->quant_tensors.end()) {
        if (c->vram_used >= old->second.storage.bytes) c->vram_used -= old->second.storage.bytes;
        c->destroy_buf(old->second.storage);
    }
    c->quant_tensors[tid] = VkQuantTensor{qtype, rows, cols, b};
    c->vram_used += need;
    return 1;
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
    const VkPipe& p = (it->second.qtype == 2) ? c->p_q4 : c->p_q8;
    if (p.pipe == VK_NULL_HANDLE) return vk_unimpl(e, ec, "linear_quant_dev (compile .comp shaders with glslc)");
    const uint32_t pc[4]{M, N, K, add_to_y ? 1u : 0u};
    if (!c->dispatch3(p, it->second.storage, ix->second, iy->second, pc, sizeof(pc), N, M, 1u)) {
        set_err(e, ec, "Vulkan compute dispatch failed"); return 0;
    }
    c->gemm_calls++;
    return 1;
}

static int32_t vk_lin_quant(void* r, uint64_t tid, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, char* e, uint32_t ec) {
    const uint64_t dx = vk_create_f32(r, static_cast<size_t>(M) * K, x, e, ec);
    const uint64_t dy = vk_create_f32(r, static_cast<size_t>(M) * N, nullptr, e, ec);
    int32_t ok = (dx && dy) ? vk_lin_q_dev(r, tid, dx, dy, M, N, K, 0ull, 0, e, ec) : 0;
    if (ok) ok = vk_read_f32(r, dy, 0u, y, static_cast<size_t>(M) * N);
    if (dx) vk_destroy_f32(r, dx);
    if (dy) vk_destroy_f32(r, dy);
    return ok;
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
    vt3.silu_mul_dev = vk_silu_mul_dev;
    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
