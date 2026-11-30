// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "magi2-turbo-windows.h"

struct ggml_context;
struct ggml_tensor;

namespace llama_magi2 {

using turbo_parameter_lookup = std::function<ggml_tensor *(const std::string &)>;

// The caller owns the existing graph context, resident parameters,
// scheduler and shared memory admission. These stages contain no execution,
// prefetch, independent buffers or resource policy.
enum class turbo_decoder_stage {
    input, mid, up0, up1, up2, up3, output,
};

// Channel-axis RMSNorm (affine-free) and phase interleaving, also testable
// independently on small tensors. All layouts are F32 [W,H,T,C].
ggml_tensor * build_turbo_channel_norm(ggml_context * ctx, ggml_tensor * x, float eps);
ggml_tensor * build_turbo_temporal_unpack(ggml_context * ctx, ggml_tensor * phases, bool first);

// Execute one graph stage at a time if a whole-window graph is too large.
// input channels by stage: 48,512,512,512,256,128,64.
// output channels by stage: 512,512,512,256,128,64,3 (output is unpatched RGB).
// time_tile is the caller-selected maximum number of temporal planes per
// im2col graph node, not a separate scheduler or resource budget.
ggml_tensor * build_turbo_decoder_stage(ggml_context * ctx, ggml_tensor * x,
        turbo_decoder_stage stage, bool first, const turbo_parameter_lookup & lookup,
        int64_t time_tile = 4);

// Complete decoder graph for one *denormalized* window, no sliding-window
// logic or execution. Shapes: x [W,H,T,48], output
// [16W,16H,first ? 4T-3 : 4T,3]. All 80 EMA weights are used.
ggml_tensor * build_turbo_decoder_window(ggml_context * ctx, ggml_tensor * x,
        bool first, const turbo_parameter_lookup & lookup, int64_t time_tile = 4);

// Compose denormalization, the complete decoder and window output crop in
// the caller's graph. 'normalized' is decoder-layout [W,H,total_T,48]
// (use turbo_packed_video_to_decoder_layout on the native packed latent).
// Use the individual stage builders instead when the shared admission
// cannot reserve the whole-window graph.
ggml_tensor * build_turbo_video_window(ggml_context * ctx, ggml_tensor * normalized,
        ggml_tensor * mean, ggml_tensor * inverse_std, const turbo_window & window,
        const turbo_parameter_lookup & lookup, int64_t time_tile = 4);

} // namespace llama_magi2
