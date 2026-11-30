#pragma once

#include "magi2-preview-pipeline.h"

struct ggml_cgraph;

namespace llama_magi2 {

constexpr int64_t preview_text_channels = 5120;
constexpr int64_t preview_time_channels = 64;

struct preview_linear {
    ggml_tensor * weight; // original F32 [input, output] in GGML order
    ggml_tensor * bias;
};

struct preview_pre_weights {
    preview_linear video, audio, text;
};

struct preview_pre_inputs {
    ggml_tensor * video;
    ggml_tensor * audio;
    ggml_tensor * cond_text;
    ggml_tensor * uncond_text; // null when its declared length is zero
    ggml_tensor * diffusion_time; // per-step F32 [64] sinusoidal embedding
    ggml_tensor * clean_time;     // immutable F32 [64] sinusoidal embedding at zero
};

struct preview_post_weights {
    ggml_tensor * video_norm;
    ggml_tensor * audio_norm;
    ggml_tensor * video_proj;
    ggml_tensor * audio_proj;
};

struct preview_grouped_prediction {
    ggml_tensor * video; // F32 [48, positive video followed by negative video]
    ggml_tensor * audio; // F32 [64, positive audio followed by negative audio]
};

std::array<float, preview_time_channels> preview_time_embedding(float normalized_timestep);

// Append ordered GGML copies into a single grouped BF16 stream tensor.
// Group order: vid(+,-), audio(+,-), text(+,-), stable within each group.
// Both denoiser conditions begin with identical latent+time inputs for
// video/audio; project those once, without changing later attention groups.
// Destination: contiguous BF16 [hidden width, packed_rows]. The request
// owner reserves and binds it to its backend with existing GGML scheduling
// or a preallocated buffer. Build dependent graph operations after this call.
ggml_tensor * build_preview_pre_adapter(ggml_context * ctx, ggml_cgraph * graph,
        const preview_t2v_layout & layout, const preview_pre_weights & weights,
        const preview_pre_inputs & inputs, ggml_tensor * destination, int64_t tile_rows = 1024);

// Apply each modality's original F32 RMS weight+1 and projection, without
// undoing the model row grouping or allocating dummy text/zero columns. Bind
// both destination tensors to their backend as for the pre-adapter output.
preview_grouped_prediction build_preview_post_adapter(ggml_context * ctx, ggml_cgraph * graph,
        const preview_t2v_layout & layout, const preview_post_weights & weights,
        ggml_tensor * grouped_hidden, const preview_grouped_prediction & destination,
        int64_t tile_rows = 1024);

// Append both latent updates to the same graph, without allocating a padded
// output projection or permuting all the denoiser's residual streams.
preview_cfg_step build_preview_grouped_cfg_step(ggml_context * ctx,
        const preview_t2v_layout & layout, const llama_diffusion::flow_unipc_schedule & schedule,
        size_t index, const preview_grouped_prediction & prediction, ggml_tensor * video, ggml_tensor * audio,
        const llama_diffusion::flow_history & video_history = {},
        const llama_diffusion::flow_history & audio_history = {});

} // namespace llama_magi2
