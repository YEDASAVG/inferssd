// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml.h"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llama_ssd {
enum class router_score { softmax, sigmoid };
struct head_routes {
    ggml_tensor * ids;
    ggml_tensor * weights;
};

// Head-local top-k for models with per-head expert matrices. [latent, heads, rows] input;
// [latent, experts_per_head, heads] F32 gate; optional [experts_per_head, heads] F32 bias. The bias
// changes selection, never the scores that weight the experts. Output [slots, heads, rows] fits the
// engine's shared multihead expert graph node, without giving any routing/placement state to the model.
inline head_routes build_head_routes(ggml_context * ctx, ggml_tensor * input, ggml_tensor * gate,
        ggml_tensor * bias, int k, router_score kind, bool normalize, float scale) {
    if (!input || !gate || (input->type != GGML_TYPE_BF16 && input->type != GGML_TYPE_F32) ||
            gate->type != GGML_TYPE_F32 || input->ne[0] != gate->ne[0] || input->ne[1] != gate->ne[2] ||
            input->ne[3] != 1 || gate->ne[3] != 1 || k <= 0 || k > 16 || k > gate->ne[1] ||
            !std::isfinite(scale) || scale < 0.0f) {
        throw std::runtime_error("invalid head-local expert router");
    }
    const auto rows = input->ne[2], heads = input->ne[1], experts = gate->ne[1];
    auto * x = input->type == GGML_TYPE_F32 ? input : ggml_cast(ctx, input, GGML_TYPE_F32);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));  // [latent, rows, heads]
    auto * logits = ggml_mul_mat(ctx, gate, x);               // [experts, rows, heads]
    auto * scores = kind == router_score::sigmoid ? ggml_sigmoid(ctx, logits) : ggml_soft_max(ctx, logits);
    auto * selection = scores;
    if (bias) {
        if (bias->type != GGML_TYPE_F32 || bias->ne[0] != experts || bias->ne[1] != heads ||
                bias->ne[2] != 1 || bias->ne[3] != 1) {
            throw std::runtime_error("invalid head-local router bias");
        }
        selection = ggml_add(ctx, scores, ggml_reshape_3d(ctx, ggml_cont(ctx, bias), experts, 1, heads));
    }
    auto * ids = ggml_top_k(ctx, selection, k);
    auto * weights = ggml_get_rows(ctx, ggml_reshape_4d(ctx, scores, 1, experts, rows, heads), ids);
    weights = ggml_reshape_3d(ctx, weights, k, rows, heads);
    if (normalize) {
        auto * norm = ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 1e-12f, std::numeric_limits<float>::max());
        weights = ggml_div(ctx, weights, norm);
    }
    if (scale != 1.0f) { weights = ggml_scale(ctx, weights, scale); }
    return {ggml_cont(ctx, ggml_permute(ctx, ids, 0, 2, 1, 3)),
        ggml_cont(ctx, ggml_permute(ctx, weights, 0, 2, 1, 3))};
}
}  // namespace llama_ssd
