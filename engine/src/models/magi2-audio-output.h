// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct ggml_context;
struct ggml_tensor;

// Model graph fragments only. The caller owns the graph, source-backed weights,
// backend scheduling and memory admission. All tensors use F32 and B=1.

// SnakeBeta: x [L,C]; each log-parameter has C values.
ggml_tensor * llama_magi2_build_audio_snake(ggml_context * ctx, ggml_tensor * x,
        ggml_tensor * alpha_log, ggml_tensor * beta_log);

// PyTorch weight_norm(dim=0): storage [K,rows,outer]; weight_g has outer
// values. This applies to both Conv1d [K,Cin,Cout] and transpose
// convolution [K,Cout,Cin]. Returns the same weight geometry.
ggml_tensor * llama_magi2_build_audio_weight_norm(ggml_context * ctx,
        ggml_tensor * weight_v, ggml_tensor * weight_g);

// Stable Audio Oobleck upsample: x [L,Cin], weight_v [2*s,Cout,Cin],
// weight_g/alpha_log/beta_log with Cin values, bias with Cout values.
// Returns [L*s,Cout]. Exact PyTorch weight_norm(dim=0), SnakeBeta and
// ConvTranspose1d(stride=s,padding=s/2,dilation=1) for Preview's s=2,4,8.
// Uses one native matmul and phase overlap/interleave instead of the
// quadratic scalar transpose-convolution kernel.
ggml_tensor * llama_magi2_build_audio_upsample(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha_log,
        ggml_tensor * beta_log, ggml_tensor * weight_v, ggml_tensor * weight_g,
        ggml_tensor * bias, int stride);

// A regular stride-1 residual convolution after weight normalization:
// x [L,Cin], weight [K,Cin,Cout], no bias in this primitive.
// Odd K and dilation=1,3,9 preserve L with symmetric zero padding.
// Returns [L,Cout], using F32 im2col instead of ggml_conv_1d's F16 scratch.
// Long sequences use bounded time tiles with exact dilated receptive-field context.
ggml_tensor * llama_magi2_build_audio_conv(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, int dilation,
        int64_t time_tile = 32768);

// Conv1d weight_norm(dim=0) + native F32 convolution + optional bias.
ggml_tensor * llama_magi2_build_audio_conv_bias(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight_v,
        ggml_tensor * weight_g, ggml_tensor * bias, int dilation,
        int64_t time_tile = 32768);
