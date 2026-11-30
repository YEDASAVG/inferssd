// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama.h"

#include "magi2-dense.h"
#include "magi2-mhc.h"
#include "magi2-routed-ffn.h"
#include "store/index.h"

#include <functional>

namespace llama_magi2 {
constexpr int32_t preview_layers = 40;
constexpr int32_t preview_hidden = 3072;
constexpr int32_t preview_streams = 4;
constexpr int32_t preview_head_dim = 128;
constexpr int32_t preview_attention_heads = 24;
constexpr int32_t preview_routed_heads = 12;
constexpr int32_t preview_experts_per_head = 256;

// Exact published MAGI-2 Preview checkpoint schema, not a generic runtime geometry.
bool preview_layer_is_dense(int32_t layer);
std::vector<ssd::store::safetensor_resident_tensor> preview_block_parameter_specs(int32_t layer);
std::vector<ssd::store::safetensor_expert_tensor> preview_block_expert_specs(int32_t layer);

struct preview_block_weights {
    int32_t layer = -1;
    llama_magi2_mhc_weights mhc_attention, mhc_mlp;
    llama_magi2_attention_weights attention;
    llama_magi2_dense_weights dense;
    routed_ffn_weights routed{};
};

using preview_parameter_lookup = std::function<ggml_tensor *(const std::string &)>;
// Lookup uses the stable name published by source_index and reversed GGML dimensions.
preview_block_weights bind_preview_block(int32_t layer, const preview_parameter_lookup & lookup);

// Model graph only. The owner reserves/executes it on its existing scheduler and preserves
// grouped BF16 residual, routing state and source/cache ownership across all 40 blocks.
ggml_tensor * build_preview_block(
        ggml_context * ctx, ggml_backend_sched_t scheduler, ggml_backend_t cpu,
        std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> & nodes, llama_ssd_cpu_sink_runtime & runtime,
        ggml_tensor * grouped_residual, const preview_block_weights & weights, const llama_magi2_row_order & row_order,
        ggml_tensor * sin, ggml_tensor * cos, const int64_t * sample_offsets, int64_t samples,
        llama_ssd::head_routes * observed_routes = nullptr, routed_resident_full40_witness * witness = nullptr);
} // namespace llama_magi2
