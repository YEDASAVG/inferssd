// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <functional>
#include <string>

struct ggml_context;
struct ggml_tensor;

namespace llama_magi2 {

using audio_parameter_lookup = std::function<ggml_tensor *(const std::string &)>;

enum class magi2_audio_stage { input, up0, up1, up2, up3, up4, output };

// Exact original Stable Audio Oobleck decoder. F32 time-inner [L,Cin].
// Per-stage channels: 64→2048→1024→512→256→128→128→2.
// Upsampling strides in decoder order: 8,8,4,4,2. Each up block includes
// SnakeBeta, weight-normed transpose and residual units at dilation 1,3,9.
// Model graph only; no execution, admission, decoder cache or IO.
ggml_tensor * build_magi2_audio_stage(ggml_context * ctx, ggml_tensor * x,
        magi2_audio_stage stage, const audio_parameter_lookup & lookup,
        int64_t time_tile = 32768);

} // namespace llama_magi2
