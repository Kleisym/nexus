#include <metal_stdlib>
using namespace metal;

struct QuestBoundsParams {
    uint num_pages;
    uint page_size;
    uint head_dim;
    uint flags;
};

// Quest per-page key min/max bounds extractor.
// k_pages: [num_pages, page_size, head_dim] -> out_k_min, out_k_max: [num_pages, head_dim].
kernel void quest_page_bounds(device const float* k_pages   [[buffer(0)]],
                              device float* out_k_min       [[buffer(1)]],
                              device float* out_k_max       [[buffer(2)]],
                              constant QuestBoundsParams& pc [[buffer(3)]],
                              uint2 gid                     [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint p = gid.y;
    if (p >= pc.num_pages || d >= pc.head_dim || pc.page_size == 0u) return;

    ulong base = ulong(p) * ulong(pc.page_size) * ulong(pc.head_dim) + d;
    bool valid = false;
    float mn = 0.0f;
    float mx = 0.0f;
    for (uint t = 0u; t < pc.page_size; ++t) {
        float v = k_pages[base + ulong(t) * pc.head_dim];
        if (!isnan(v)) {
            if (!valid) {
                mn = v;
                mx = v;
                valid = true;
            } else {
                mn = min(mn, v);
                mx = max(mx, v);
            }
        }
    }
    ulong out_i = ulong(p) * pc.head_dim + d;
    out_k_min[out_i] = mn;
    out_k_max[out_i] = mx;
}
