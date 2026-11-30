// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "magi2-resident-gate-up.h"
#include "ssd/cpu-runtime.h"
#include "ssd/head-router.h"

#include <array>

namespace llama_magi2 {
// Resident weights in normal ggml input-inner layout. The three modality projections share one tensor, in
// video/audio/text order. Their raw Safetensors leading dimensions are concatenated output blocks.
struct routed_ffn_weights {
    ggml_tensor * pre_norm;
    ggml_tensor * split;
    ggml_tensor * merge;
    ggml_tensor * shared_up_gate;
    ggml_tensor * shared_down;
    ggml_tensor * modality_up_gate;
    ggml_tensor * modality_down;
    ggml_tensor * router_gate;  // F32 [latent, experts_per_head, heads]
    ggml_tensor * router_bias;  // F32 [experts_per_head, heads]
};

inline ggml_tensor * routed_linear_bf16(ggml_context * ctx, ggml_tensor * weight, ggml_tensor * input) {
    auto * f32 = input->type == GGML_TYPE_F32 ? input : ggml_cast(ctx, input, GGML_TYPE_F32);
    return ggml_cast(ctx, ggml_mul_mat(ctx, weight, f32), GGML_TYPE_BF16);
}

// Owned full-original proof only. All pointers borrow one current graph.
struct routed_resident_branch_view {
    ggml_tensor * up_weight, * down_weight, * up_bf16, * glu_bf16, * down_bf16;
};
struct routed_resident_full40_witness {
    bool planar = false;
    std::array<routed_resident_branch_view,4> branches{};
    ggml_tensor * expert_root = nullptr;
    ggml_tensor * resident_root = nullptr;
};

inline ggml_tensor * routed_add_bf16(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    return ggml_cast(ctx, ggml_add(ctx, ggml_cast(ctx, a, GGML_TYPE_F32), ggml_cast(ctx, b, GGML_TYPE_F32)), GGML_TYPE_BF16);
}

// One official routed FFN block after the caller has grouped its rows by modality. The caller also owns the
// outer MHC mixing/residual and inverses the grouping when the model's packed sample order is needed.
// All experts are executed by the same native shared SSD node as before. Nothing is initialized or dispatched here.
inline ggml_tensor * build_routed_ffn(
        ggml_context * ctx, ggml_backend_sched_t scheduler, ggml_backend_t cpu,
        std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> & owned, llama_ssd_cpu_sink_runtime & runtime,
        int32_t layer, ggml_tensor * states, const std::array<int64_t, 3> & counts, const routed_ffn_weights & w,
        llama_ssd::head_routes * observed_routes = nullptr, routed_resident_full40_witness * witness = nullptr) {
    constexpr int modalities = 3;
    const auto & geometry = *runtime.layout.abi();
    const auto * rg = w.router_gate;
    if (!states || states->type != GGML_TYPE_BF16 || !ggml_is_contiguous(states) || states->ne[2] != 1 ||
            states->ne[3] != 1 || !rg || rg->ne[0] != geometry.latent ||
            rg->ne[1] * rg->ne[2] != geometry.experts ||
            std::any_of(counts.begin(), counts.end(), [](int64_t n) { return n < 0; }) ||
            counts[0] + counts[1] + counts[2] != states->ne[1]) {
        throw std::runtime_error("invalid MAGI-2 routed FFN rows or router geometry");
    }
    const int64_t width = states->ne[0], rows = states->ne[1], routed_width = rg->ne[0] * rg->ne[2];
    const int64_t inner = w.shared_down ? w.shared_down->ne[0] : 0;
    const int64_t modal_inner = w.modality_down ? w.modality_down->ne[0] : 0;
    const auto shape = [](const ggml_tensor * tensor, ggml_type type, int64_t in, int64_t out) {
        return tensor && tensor->type == type && ggml_is_contiguous(tensor) && tensor->ne[0] == in &&
            tensor->ne[1] == out && tensor->ne[2] == 1 && tensor->ne[3] == 1;
    };
    if (!rows || !inner || !modal_inner ||
            !shape(w.pre_norm, GGML_TYPE_F32, modalities * width, 1) ||
            !shape(w.split, GGML_TYPE_BF16, width, routed_width) ||
            !shape(w.merge, GGML_TYPE_BF16, routed_width, width) ||
            !shape(w.shared_up_gate, GGML_TYPE_BF16, width, 2 * inner) ||
            !shape(w.shared_down, GGML_TYPE_BF16, inner, width) ||
            !shape(w.modality_up_gate, GGML_TYPE_BF16, width, 2 * modal_inner * modalities) ||
            !shape(w.modality_down, GGML_TYPE_BF16, modal_inner, width * modalities)) {
        throw std::runtime_error("invalid MAGI-2 routed FFN resident tensor shapes");
    }
    ggml_tensor * normed = nullptr;
    std::array<ggml_tensor *, modalities> by_modality = {};
    int64_t first = 0;
    for (int m = 0; m < modalities; ++m) {
        if (!counts[m]) { continue; }
        auto * slice = ggml_view_2d(ctx, states, width, counts[m], states->nb[1], size_t(first) * states->nb[1]);
        auto * gain = ggml_view_1d(ctx, w.pre_norm, width, size_t(m) * width * w.pre_norm->nb[0]);
        auto * f32 = ggml_rms_norm(ctx, ggml_cast(ctx, slice, GGML_TYPE_F32), 1e-6f);
        by_modality[m] = ggml_cast(ctx, ggml_mul(ctx, f32, ggml_scale_bias(ctx, gain, 1.0f, 1.0f)), GGML_TYPE_BF16);
        normed = normed ? ggml_concat(ctx, normed, by_modality[m], 1) : by_modality[m];
        first += counts[m];
    }
    auto * split = routed_linear_bf16(ctx, w.split, normed);
    auto * heads = ggml_reshape_3d(ctx, split, rg->ne[0], rg->ne[2], rows);
    const auto routes = llama_ssd::build_head_routes(ctx, heads, w.router_gate, w.router_bias,
        6, llama_ssd::router_score::sigmoid, true, 4.9f);
    if (observed_routes) { *observed_routes = routes; }
    const auto activation = ssd_cpu_sink_activation{SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16, 0, 0, 7, nullptr, 0};
    auto * experts = llama_ssd_multihead_expert_graph_node(ctx, scheduler, cpu, owned, runtime, layer,
        activation, static_cast<int32_t>(rg->ne[1]), heads, routes.ids, routes.weights);
    ggml_set_name(experts->view_src ? experts->view_src : experts, "magi2.phase.shared_ssd_experts");
    auto * merged = routed_linear_bf16(ctx, w.merge, ggml_reshape_2d(ctx,
        ggml_cast(ctx, experts, GGML_TYPE_BF16), routed_width, rows));
    const auto resident_branch=[&](size_t group, ggml_tensor * up, ggml_tensor * down, ggml_tensor * in) {
        auto * up_bf16 = routed_linear_bf16(ctx, up, in);
        auto * glu_bf16 = routed_interleaved_swiglu7(ctx, up_bf16, witness && witness->planar);
        auto * down_bf16 = routed_linear_bf16(ctx, down, glu_bf16);
        if (witness) witness->branches[group]={up,down,up_bf16,glu_bf16,down_bf16};
        return down_bf16;
    };
    auto * common = resident_branch(0, w.shared_up_gate, w.shared_down, normed);
    ggml_tensor * modal = nullptr;
    for (int m = 0; m < modalities; ++m) {
        if (!by_modality[m]) { continue; }
        auto * up = ggml_view_2d(ctx, w.modality_up_gate, width, 2 * modal_inner, w.modality_up_gate->nb[1],
            size_t(m) * 2 * modal_inner * w.modality_up_gate->nb[1]);
        auto * down = ggml_view_2d(ctx, w.modality_down, modal_inner, width, w.modality_down->nb[1],
            size_t(m) * width * w.modality_down->nb[1]);
        auto * out = resident_branch(size_t(m+1), up, down, by_modality[m]);
        modal = modal ? ggml_concat(ctx, modal, out, 1) : out;
    }
    auto * resident = routed_add_bf16(ctx, common, modal);
    if (witness) {
        witness->expert_root=experts;
        witness->resident_root=resident;
    }
    return routed_add_bf16(ctx, merged, resident);
}
} // namespace llama_magi2
