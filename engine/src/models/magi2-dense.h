#pragma once

#include <array>
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

// Original input modalities are video=0, audio=1, text=2, time=3 (grouped with
// text). The maps are stable, length rows, and must be separate arrays.
bool llama_magi2_prepare_row_order(int64_t rows, const int32_t * modality,
        int32_t * grouped_to_original, int32_t * original_to_grouped, std::array<int64_t, 3> & counts);

struct llama_magi2_row_order {
    std::array<int64_t, 3> counts{};
    // I32 [rows] inputs. Both may be null to indicate identity.
    ggml_tensor * grouped_to_original = nullptr;
    ggml_tensor * original_to_grouped = nullptr;
};

struct llama_magi2_attention_weights {
    // Logical ggml shapes with packed output rows per modality:
    // norms [hidden*M], [head_dim*M], [head_dim*M] F32.
    ggml_tensor * pre_norm = nullptr;
    ggml_tensor * q_norm = nullptr;
    ggml_tensor * k_norm = nullptr;
    // qkv [hidden,(hq+2*hkv)*head_dim*M], gate [hidden,hq*M],
    // out [hq*head_dim,hidden*M], all BF16.
    ggml_tensor * qkv = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * out = nullptr;
    ggml_tensor * sinks = nullptr; // [hq] F32
    int64_t modalities = 1;
};

// [hidden,rows] modality-grouped input/output. Rotary phases and sequence
// offsets are in original request order, not grouped order. Returns BF16.
ggml_tensor * llama_magi2_build_attention_layer(
        ggml_context * ctx, ggml_tensor * input, const llama_magi2_attention_weights & w,
        const llama_magi2_row_order & order, int64_t head_dim, int64_t q_heads, int64_t kv_heads,
        ggml_tensor * sin, ggml_tensor * cos, const int64_t * offsets, int64_t samples);

struct llama_magi2_dense_weights {
    ggml_tensor * pre_norm = nullptr; // [hidden*M] F32
    ggml_tensor * up_gate = nullptr;  // [hidden,2*intermediate*M] BF16; gate,linear interleaved
    ggml_tensor * down = nullptr;     // [intermediate,hidden*M] BF16
    int64_t modalities = 1;
};

// The original four nonrouted MAGI-2 Preview MLPs. Preserves grouped order.
ggml_tensor * llama_magi2_build_dense_ffn(
        ggml_context * ctx, ggml_tensor * input, const llama_magi2_dense_weights & w,
        const std::array<int64_t, 3> & counts);

// Shared MAGI RMSNorm requires the original F32 (1+w) convention, not w.
ggml_tensor * llama_magi2_build_norm(
        ggml_context * ctx, ggml_tensor * input, ggml_tensor * f32_weight);
