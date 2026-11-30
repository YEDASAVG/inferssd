#pragma once

#include <array>
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

struct llama_magi2_mhc_weights {
    ggml_tensor * norm = nullptr; // F32 [hidden*streams*M]
    ggml_tensor * phi = nullptr;  // F32 [2*streams+streams^2,hidden*streams], raw checkpoint layout
    ggml_tensor * alpha_pre = nullptr;
    ggml_tensor * alpha_post = nullptr;
    ggml_tensor * alpha_res = nullptr;
    ggml_tensor * bias_pre = nullptr;
    ggml_tensor * bias_post = nullptr;
    ggml_tensor * bias_res = nullptr; // F32 [streams,streams]
    int64_t modalities = 1;
};

struct llama_magi2_mhc_stage {
    ggml_tensor * input = nullptr; // BF16 [hidden,rows], block activation
    ggml_tensor * post = nullptr;  // BF16 [streams,rows], post block gate
    ggml_tensor * mix = nullptr;   // BF16 [in streams,out streams,rows]
};

// MHC is row-local; all inputs and outputs remain in modality-grouped order.
// Do once for attention, then again after its residual mix for the MLP.
llama_magi2_mhc_stage llama_magi2_mhc_prepare(
        ggml_context * ctx, ggml_tensor * residual, const llama_magi2_mhc_weights & w,
        const std::array<int64_t, 3> & counts, int64_t streams, bool fused_pre = false);

ggml_tensor * llama_magi2_mhc_finish(
        ggml_context * ctx, ggml_tensor * residual, ggml_tensor * block_output,
        const llama_magi2_mhc_stage & stage);
