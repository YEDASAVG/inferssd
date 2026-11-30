// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"

#include <cstdint>
#include <limits>

namespace llama_magi2 {
inline constexpr char resident_planar_cpy[] = "magi2.resident.planar_gate_up.cpy";
inline constexpr char resident_planar_glu[] = "magi2.resident.planar_gate_up.glu";

// Only the contiguous BF16 projection boundary is converted. The following
// two row-padded plane views alias one ordinary GGML F32 allocation.
inline bool resident_planar_gate_up_shape(const ggml_tensor * fused) {
    return fused && fused->type == GGML_TYPE_BF16 && fused->ne[0] >= 4 &&
        (fused->ne[0] % 2 == 0) && fused->ne[0] <= std::numeric_limits<int32_t>::max() &&
        fused->ne[1] > 0 && fused->ne[1] <= std::numeric_limits<int32_t>::max() &&
        fused->ne[2] == 1 && fused->ne[3] == 1 &&
        uint64_t(fused->ne[0]) <= uint64_t(SIZE_MAX) / sizeof(float) / uint64_t(fused->ne[1]) &&
        ggml_is_contiguous(fused);
}

inline ggml_tensor * routed_interleaved_swiglu7(ggml_context * ctx, ggml_tensor * fused, bool planewise = false) {
    const int64_t inner = fused->ne[0] / 2, rows = fused->ne[1];
    if (planewise && resident_planar_gate_up_shape(fused)) {
        auto * pair = ggml_reshape_3d(ctx, fused, 2, inner, rows);
        auto * planes = ggml_cast(ctx, ggml_permute(ctx, pair, 1, 0, 2, 3), GGML_TYPE_F32);
        ggml_set_name(planes, resident_planar_cpy);
        auto * gate = ggml_view_2d(ctx, planes, inner, rows, planes->nb[2], 0);
        auto * up = ggml_view_2d(ctx, planes, inner, rows, planes->nb[2], planes->nb[1]);
        auto * activated = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
        ggml_set_name(activated, resident_planar_glu);
        return ggml_cast(ctx, activated, GGML_TYPE_BF16);
    }

    // Incumbent operation sequence and descriptors, used by default.
    auto * f = ggml_cast(ctx, fused, GGML_TYPE_F32);
    auto * pair = ggml_reshape_3d(ctx, f, 2, inner, rows);
    auto * gate = ggml_view_3d(ctx, pair, 1, inner, rows, pair->nb[1], pair->nb[2], 0);
    auto * up = ggml_view_3d(ctx, pair, 1, inner, rows, pair->nb[1], pair->nb[2], pair->nb[0]);
    gate = ggml_reshape_2d(ctx, ggml_cont(ctx, gate), inner, rows);
    up = ggml_reshape_2d(ctx, ggml_cont(ctx, up), inner, rows);
    return ggml_cast(ctx, ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f), GGML_TYPE_BF16);
}
} // namespace llama_magi2
