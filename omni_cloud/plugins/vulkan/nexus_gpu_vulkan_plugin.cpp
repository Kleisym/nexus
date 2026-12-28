// NEXUS v39.0 ECLIPSE Vulkan Compute Backend Plugin (ABI v2.1 skeleton, default OFF).
// Performs real VkInstance / physical device enumeration, strict device_index validation,
// VkDevice + compute queue initialization, and real VRAM introspection.
// Zero silent fake stubs: unimplemented shader ops return 0 with a descriptive err_buf.

#include "cloud/nexus_gpu_plugin_abi.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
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

struct VulkanCtx {
    std::mutex mu;
    bool ready = false;
    uint32_t device_index = 0u;
    uint32_t compute_family = 0u;
    uint64_t vram_total = 0ull;
    uint64_t vram_budget = 0ull;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue compute_queue = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};

    void release_locked() noexcept {
        if (device != VK_NULL_HANDLE) {
            (void)vkDeviceWaitIdle(device);
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        compute_queue = VK_NULL_HANDLE;
        phys = VK_NULL_HANDLE;
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
        vram_total = 0ull;
        vram_budget = 0ull;
        ready = false;
    }
};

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
    if (rc != VK_SUCCESS || c->instance == VK_NULL_HANDLE) {
        set_err(err_buf, err_cap, "vkCreateInstance failed rc=" + std::to_string(static_cast<int>(rc)));
        return 0;
    }

    uint32_t count = 0u;
    rc = vkEnumeratePhysicalDevices(c->instance, &count, nullptr);
    if (rc != VK_SUCCESS || count == 0u) {
        c->release_locked();
        set_err(err_buf, err_cap, "No Vulkan physical devices available");
        return 0;
    }
    if (device_index >= count) {
        c->release_locked();
        set_err(err_buf, err_cap,
                "Vulkan device_index " + std::to_string(device_index) +
                " out of range (found " + std::to_string(count) + " device(s))");
        return 0;
    }
    std::vector<VkPhysicalDevice> devs(count);
    rc = vkEnumeratePhysicalDevices(c->instance, &count, devs.data());
    if (rc != VK_SUCCESS) {
        c->release_locked();
        set_err(err_buf, err_cap, "vkEnumeratePhysicalDevices failed rc=" + std::to_string(static_cast<int>(rc)));
        return 0;
    }
    c->phys = devs[device_index];
    vkGetPhysicalDeviceProperties(c->phys, &c->props);

    uint32_t qf_count = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qf_count, qfs.data());
    uint32_t comp_idx = qf_count;
    for (uint32_t i = 0u; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
            comp_idx = i;
            break;
        }
    }
    if (comp_idx >= qf_count) {
        c->release_locked();
        set_err(err_buf, err_cap, "Vulkan device exposes no compute queue family");
        return 0;
    }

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

    rc = vkCreateDevice(c->phys, &dci, nullptr, &c->device);
    if (rc != VK_SUCCESS || c->device == VK_NULL_HANDLE) {
        c->release_locked();
        set_err(err_buf, err_cap, "vkCreateDevice failed rc=" + std::to_string(static_cast<int>(rc)));
        return 0;
    }
    vkGetDeviceQueue(c->device, comp_idx, 0u, &c->compute_queue);

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
    uint64_t dev_local = 0ull;
    for (uint32_t i = 0u; i < mp.memoryHeapCount; ++i) {
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
            dev_local += static_cast<uint64_t>(mp.memoryHeaps[i].size);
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

static int32_t vk_is_ready(void* raw) {
    auto* c = static_cast<VulkanCtx*>(raw);
    return (c && c->ready) ? 1 : 0;
}

static int32_t vk_summary(void* raw, NexusGpuDeviceSummaryC* out) {
    auto* c = static_cast<VulkanCtx*>(raw);
    if (!c || !out) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    std::memset(out, 0, sizeof(*out));
    out->available = c->ready ? 1u : 0u;
    out->device_index = c->device_index;
    std::snprintf(out->platform_name, sizeof(out->platform_name), "Vulkan");
    std::snprintf(out->device_name, sizeof(out->device_name), "%s", c->ready ? c->props.deviceName : "");
    out->vram_total_bytes = c->vram_total;
    out->max_alloc_bytes = c->vram_total;
    out->vram_budget_bytes = c->vram_budget;
    return 1;
}

static uint64_t vk_capabilities(void*) { return 0ull; }
static void vk_flush(void*) {}
static void vk_finish(void* raw) {
    auto* c = static_cast<VulkanCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    if (c->ready && c->device != VK_NULL_HANDLE) (void)vkDeviceWaitIdle(c->device);
}

static int32_t vk_unimpl(char* err_buf, uint32_t err_cap, const char* op) noexcept {
    set_err(err_buf, err_cap, std::string("Vulkan SPIR-V compute shaders not yet implemented for ") + op);
    return 0;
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
static uint64_t vk_create_f32(void*, size_t, const float*, char* e, uint32_t ec) { (void)vk_unimpl(e, ec, "create_f32_buffer"); return 0ull; }
static int32_t vk_write_f32(void*, uint64_t, size_t, const float*, size_t) { return 0; }
static int32_t vk_read_f32(void*, uint64_t, size_t, float*, size_t) { return 0; }
static void vk_destroy_f32(void*, uint64_t) {}
static uint64_t vk_create_bf16(void*, size_t, const uint16_t*, char* e, uint32_t ec) { (void)vk_unimpl(e, ec, "create_bf16_buffer"); return 0ull; }
static int32_t vk_write_bf16(void*, uint64_t, size_t, const uint16_t*, size_t) { return 0; }
static int32_t vk_read_bf16(void*, uint64_t, size_t, uint16_t*, size_t) { return 0; }
static void vk_destroy_bf16(void*, uint64_t) {}
static int32_t vk_put_quant(void*, uint64_t, int32_t, const uint8_t*, uint64_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "put_tensor_quant"); }
static int32_t vk_lin_quant(void*, uint64_t, const float*, float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host"); }
static int32_t vk_lin_q_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host_begin"); }
static int32_t vk_lin_q_end(void*, float*, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host_end"); }
static int32_t vk_lin_q_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_host_end_strided"); }
static int32_t vk_lin_q_dev(void*, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, int32_t, char* e, uint32_t ec) { return vk_unimpl(e, ec, "linear_quant_dev"); }
static int32_t vk_has_quant(void*, uint64_t) { return 0; }
static void vk_rm_quant(void*, uint64_t) {}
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
    vt.ffn_chain_bf16_x12_f32_u64 = nullptr;
    vt.ffn_chain_bf16_x12_bf16io = nullptr;
    vt.ffn_chain_quant_bf16io = nullptr;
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
