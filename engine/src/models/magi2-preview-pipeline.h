#pragma once

#include "llama-diffusion-sampling.h"

#include <array>
#include <cstdint>

namespace llama_magi2 {

// Official 10-second MAGI-2 Preview text-to-video profile (not the refiner).
constexpr int32_t preview_training_steps = 1000;
constexpr int32_t preview_inference_steps = 100;
constexpr double preview_flow_shift = 7.0;
constexpr float preview_video_cfg = 5.0f;
constexpr float preview_audio_cfg = 7.0f;
constexpr int64_t preview_video_channels = 48;
constexpr int64_t preview_audio_channels = 64;
constexpr int64_t preview_audio_rows = 250; // 25 audio latent rows/sec, fixed 10 seconds
constexpr int32_t preview_text_max_rows = 7000;

struct preview_t2v_segment {
    int64_t video_begin;
    int64_t audio_begin;
    int64_t text_begin;
    int64_t end;
};

class preview_t2v_layout {
public:
    // Each half stores [video(T,H,W), audio, its own unpadded text].
    // No image/reference rows or time token in this profile.
    preview_t2v_layout(int32_t width, int32_t height,
            int32_t cond_text_rows, int32_t uncond_text_rows);

    int64_t grid_w() const { return grid_w_; }
    int64_t grid_h() const { return grid_h_; }
    int64_t grid_t() const { return 32; } // ceil(250 source frames / temporal stride 8)
    int64_t video_rows() const { return grid_w() * grid_h() * grid_t(); }
    int64_t audio_rows() const { return preview_audio_rows; }
    int64_t packed_rows() const { return segments_[1].end; }

    // Positive prompt first, negative/empty prompt second. Attention MUST
    // respect these as independent sequences, not one cross-attending group.
    const std::array<preview_t2v_segment, 2> & segments() const { return segments_; }

private:
    int64_t grid_w_, grid_h_;
    std::array<preview_t2v_segment, 2> segments_{};
};

// Fill already-reserved host input spans for the same native request.
// Draw video first (channel-major), transpose into [48,video_rows], then
// draw audio directly into [64,audio_rows]. Reuse the same spans in both
// CFG halves. Uses deterministic native Gaussian noise from the supplied
// per-sample seed, not the PyTorch/CUDA generator. Reference parity calls
// should instead supply the separately recorded identical initial tensors.
void initialize_preview_noise(const preview_t2v_layout & layout, uint64_t seed,
        float * video, size_t video_elements, float * audio, size_t audio_elements);

// Immutable per-request F32 [9, packed_rows] and I32 [packed_rows] inputs
// for shared RoPE/attention and row-dispatch builders. Coordinate order is
// (t,h,w,T,H,W,refT,refH,refW); modality IDs are video=0, audio=1, text=2.
constexpr int64_t preview_coordinate_width = 9;
void fill_preview_row_metadata(const preview_t2v_layout & layout,
        float * coordinates, size_t coordinate_elements, int32_t * modalities, size_t modality_elements);

struct preview_cfg_step {
    llama_diffusion::flow_step video;
    llama_diffusion::flow_step audio;
};

// Append output slicing, default CFG and one solver update to the caller's
// existing denoise graph. No execution or host staging is done here. Expected
// final projection: contiguous F32 [64, packed_rows]. Latents: F32 in packed
// position order, [48, video_rows] and [64, audio_rows] respectively.
preview_cfg_step build_preview_cfg_step(ggml_context * ctx,
        const preview_t2v_layout & layout, const llama_diffusion::flow_unipc_schedule & schedule,
        size_t index, ggml_tensor * prediction, ggml_tensor * video, ggml_tensor * audio,
        const llama_diffusion::flow_history & video_history = {},
        const llama_diffusion::flow_history & audio_history = {});

} // namespace llama_magi2
