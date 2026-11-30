// SPDX-License-Identifier: Apache-2.0
#include "magi2-transformer.h"

#include <stdexcept>
#include <utility>

namespace llama_magi2 {
namespace {
constexpr uint32_t hidden = preview_hidden, streams = preview_streams, d = preview_head_dim,
    attention_heads = preview_attention_heads, expert_heads = preview_routed_heads,
    experts_per_head = preview_experts_per_head, modal_count = 3, expert_width = hidden / expert_heads,
    shared_hidden = 1280, dense_hidden = 8192;

std::string prefix_for_layer(int32_t layer) {
    if (layer < 0 || layer >= preview_layers) {
        throw std::invalid_argument("invalid MAGI-2 Preview layer");
    }
    return "block.layers." + std::to_string(layer) + ".";
}

// One source of truth: the declarations used by source_index and the GGML bindings
// cannot drift. Keep original Safetensors axes and per-modality concatenation.
template<typename Tensor>
preview_block_weights describe(int32_t layer, const Tensor & tensor) {
    const std::string p = prefix_for_layer(layer);
    const bool dense = preview_layer_is_dense(layer);
    const uint32_t m = dense ? modal_count : 1;
    const auto f = [&](const std::string & name, std::vector<uint32_t> && shape, const std::string & preferred = "") {
        return tensor(ssd::store::safetensor_resident_tensor{p + name, std::move(shape), "F32",
            preferred.empty() ? "" : p + preferred});
    };
    const auto bf = [&](const std::string & name, std::vector<uint32_t> && shape) {
        return tensor(ssd::store::safetensor_resident_tensor{p + name, std::move(shape), "BF16"});
    };

    preview_block_weights out;
    out.layer = layer;
    auto * mhc_norm = f("mhc_norm.weight", {hidden * streams * m});
    const auto mhc = [&](const std::string & suffix) {
        return llama_magi2_mhc_weights{mhc_norm, f("mhc_phi_fused_" + suffix, {hidden * streams, 2 * streams + streams * streams}),
            f("mhc_alpha_pre_" + suffix, {1}), f("mhc_alpha_post_" + suffix, {1}), f("mhc_alpha_res_" + suffix, {1}),
            f("mhc_bias_pre_" + suffix, {streams}), f("mhc_bias_post_" + suffix, {streams}),
            f("mhc_bias_res_" + suffix, {streams, streams}), m};
    };
    out.mhc_attention = mhc("attn");
    out.mhc_mlp = mhc("mlp");
    out.attention = {f("attention.pre_norm.weight", {hidden * m}), f("attention.q_norm.weight", {d * m}),
        f("attention.k_norm.weight", {d * m}), bf("attention.linear_qkv.weight", {3 * hidden * m, hidden}),
        bf("attention.linear_g.weight", {attention_heads * m, hidden}),
        bf("attention.linear_proj.weight", {hidden * m, attention_heads * d}), f("attention.sinks", {1, attention_heads}), m};
    if (dense) {
        out.dense = {f("mlp.pre_norm.weight", {hidden * m}), bf("mlp.up_gate_proj.weight", {2 * dense_hidden * m, hidden}),
            bf("mlp.down_proj.weight", {hidden * m, dense_hidden}), m};
    } else {
        constexpr uint32_t total_experts = expert_heads * experts_per_head;
        constexpr char bias[] = "mlp.moe_mlp.router.expert_bias";
        out.routed = {f("mlp.pre_norm.weight", {hidden * modal_count}), bf("mlp.split_linear.weight", {hidden, hidden}),
            bf("mlp.merge_linear.weight", {hidden, hidden}), bf("mlp.shared_expert_fc1.weight", {2 * shared_hidden, hidden}),
            bf("mlp.shared_expert_fc2.weight", {hidden, shared_hidden}),
            bf("mlp.modality_specific_shared_expert_fc1.weight", {2 * shared_hidden * modal_count, hidden}),
            bf("mlp.modality_specific_shared_expert_fc2.weight", {hidden * modal_count, shared_hidden}),
            f("mlp.moe_mlp.gate", {total_experts, expert_width}), f(bias, {total_experts}, std::string(bias) + "_ema")};
    }
    return out;
}
} // namespace

bool preview_layer_is_dense(int32_t layer) {
    (void) prefix_for_layer(layer);
    return layer < 2 || layer >= preview_layers - 2;
}

std::vector<ssd::store::safetensor_resident_tensor> preview_block_parameter_specs(int32_t layer) {
    std::vector<ssd::store::safetensor_resident_tensor> out;
    describe(layer, [&](ssd::store::safetensor_resident_tensor spec) -> ggml_tensor * {
        out.push_back(std::move(spec));
        return nullptr;
    });
    return out;
}

std::vector<ssd::store::safetensor_expert_tensor> preview_block_expert_specs(int32_t layer) {
    if (preview_layer_is_dense(layer)) {
        return {};
    }
    const std::string p = prefix_for_layer(layer) + "mlp.moe_mlp.";
    constexpr uint32_t n = expert_heads * experts_per_head;
    return {{p + "W_gate", n, expert_width, shared_hidden}, {p + "W_up", n, expert_width, shared_hidden},
        {p + "W_down", n, shared_hidden, expert_width}};
}

preview_block_weights bind_preview_block(int32_t layer, const preview_parameter_lookup & lookup) {
    if (!lookup) {
        throw std::invalid_argument("missing MAGI-2 Preview parameter lookup");
    }
    return describe(layer, [&](const ssd::store::safetensor_resident_tensor & spec) {
        auto * t = lookup(spec.name);
        const auto type = spec.dtype == "F32" ? GGML_TYPE_F32 : GGML_TYPE_BF16;
        bool ok = t && t->type == type && ggml_is_contiguous(t);
        for (int i = 0; ok && i < GGML_MAX_DIMS; ++i) {
            const int64_t n = size_t(i) < spec.shape.size() ? spec.shape[spec.shape.size() - 1 - i] : 1;
            ok = t->ne[i] == n;
        }
        if (!ok) {
            throw std::runtime_error("MAGI-2 Preview resident tensor mismatch: " + spec.name);
        }
        return t;
    });
}

ggml_tensor * build_preview_block(
        ggml_context * ctx, ggml_backend_sched_t scheduler, ggml_backend_t cpu,
        std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> & nodes, llama_ssd_cpu_sink_runtime & runtime,
        ggml_tensor * residual, const preview_block_weights & w, const llama_magi2_row_order & order,
        ggml_tensor * sin, ggml_tensor * cos, const int64_t * offsets, int64_t samples, llama_ssd::head_routes * observed_routes,
        routed_resident_full40_witness * witness) {
    if (!residual || residual->type != GGML_TYPE_BF16 || residual->ne[0] != hidden * streams) {
        throw std::invalid_argument("MAGI-2 Preview block needs grouped four-stream BF16 state");
    }
    const bool dense = preview_layer_is_dense(w.layer);
    if (witness && (dense || w.layer<2 || w.layer>37))
        throw std::runtime_error("routed resident planar witness escaped L2-L37");
    const auto * hc_fused = runtime.settings.integer("model.hc_fused");
    const bool fused_pre = hc_fused && *hc_fused != 0;
    auto am = llama_magi2_mhc_prepare(ctx, residual, w.mhc_attention, order.counts, streams, fused_pre);
    if (!am.input) {
        throw std::runtime_error("invalid MAGI-2 Preview attention residual mix");
    }
    ggml_set_name(am.input, "magi2.phase.mhc_attention_input");
    auto * attention = llama_magi2_build_attention_layer(ctx, am.input, w.attention, order,
        d, attention_heads, attention_heads, sin, cos, offsets, samples);
    if (attention) { ggml_set_name(attention, "magi2.phase.attention_output"); }
    auto * state = attention ? llama_magi2_mhc_finish(ctx, residual, attention, am) : nullptr;
    if (!state) {
        throw std::runtime_error("invalid MAGI-2 Preview attention graph");
    }
    ggml_set_name(state, "magi2.phase.mhc_attention_residual");
    auto mm = llama_magi2_mhc_prepare(ctx, state, w.mhc_mlp, order.counts, streams, fused_pre);
    if (!mm.input) {
        throw std::runtime_error("invalid MAGI-2 Preview MLP residual mix");
    }
    ggml_set_name(mm.input, "magi2.phase.mhc_mlp_input");
    ggml_tensor * mlp = nullptr;
    if (dense) {
        mlp = llama_magi2_build_dense_ffn(ctx, mm.input, w.dense, order.counts);
    } else {
        auto rw = w.routed;
        rw.router_gate = ggml_reshape_3d(ctx, rw.router_gate, expert_width, experts_per_head, expert_heads);
        rw.router_bias = ggml_reshape_2d(ctx, rw.router_bias, experts_per_head, expert_heads);
        mlp = build_routed_ffn(ctx, scheduler, cpu, nodes, runtime, w.layer, mm.input, order.counts, rw, observed_routes, witness);
    }
    if (mlp) { ggml_set_name(mlp, "magi2.phase.mlp_output"); }
    auto * out = mlp ? llama_magi2_mhc_finish(ctx, state, mlp, mm) : nullptr;
    if (!out) {
        throw std::runtime_error("invalid MAGI-2 Preview MLP graph");
    }
    ggml_set_name(out, "magi2.phase.mhc_mlp_residual");
    return out;
}
} // namespace llama_magi2
