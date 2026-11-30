#pragma once

#include <cstdint>

struct ggml_context;
struct ggml_tensor;

// coords [9, rows] = t,h,w,T,H,W,refT,refH,refW. The nonaliasing outputs
// are F32 [3*(head_dim/8), rows], axis-major within each row. The published
// model supplies its original checkpoint bands [head_dim/8].
bool llama_magi2_prepare_rotary(int64_t head_dim, int64_t rows,
        const float * coords, float * sin, float * cos, const float * checkpoint_bands = nullptr);

// q/k/v [head_dim, heads, rows] in original packed order; q/k are already
// RMS-normalized. F32 head sinks contribute only softmax mass, no value.
// gate [1, q_heads, rows] is pre-sigmoid. offsets has samples+1 entries,
// beginning at 0 and ending at rows. Returns BF16 [head_dim*q_heads, rows].
ggml_tensor * llama_magi2_build_attention(
        ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * gate, ggml_tensor * sinks, ggml_tensor * sin, ggml_tensor * cos,
        const int64_t * offsets, int64_t samples);
