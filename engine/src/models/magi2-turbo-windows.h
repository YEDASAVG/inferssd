// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

namespace llama_magi2 {

// Official TinyShallow 7/7: pad the latent sequence to a multiple of seven
// with its last frame, attach one context latent to each available side,
// and crop the corresponding four pixel frames after decoding.
struct turbo_window_plan {
    int64_t latent_frames = 0;
    int64_t padded_frames = 0;
    int64_t window_count = 0;
    int64_t output_frames = 0;
};

struct turbo_window {
    bool first = false;
    int64_t latent_begin = 0;
    int64_t latent_count = 0;
    int64_t latent_valid = 0; // remaining latent_count frames repeat the original final frame
    int64_t decoded_count = 0;
    int64_t output_begin = 0; // crop in this decoded window
    int64_t output_count = 0;
    int64_t dest_frame = 0;   // offset in the final uncropped video
};

bool plan_turbo_windows(int64_t latent_frames, turbo_window_plan & plan);
bool get_turbo_window(const turbo_window_plan & plan, int64_t index, turbo_window & window);

// Fixed official F32 latent denormalization: normalized / inverse_std + mean.
// The caller may use these constants to populate its already-admitted inputs.
const std::array<float, 48> & turbo_latent_mean();
const std::array<float, 48> & turbo_latent_inverse_std();

// Materialize a single denormalized decoder input into a caller-owned span, using
// original and destination channel-major [W,H,T,C=48] ggml logical layout.
// Source and destination spans must not overlap. No buffers or weights allocated.
bool prepare_turbo_window_latents(const turbo_window & window, const float * normalized,
        size_t src_elements, int64_t w, int64_t h, int64_t latent_frames,
        float * dst, size_t dst_elements);

// Bridge the native Preview video latent [48,W*H*T] in packed row order
// (width fastest) to Turbo's contiguous channel-major [W,H,T,48] layout.
// The caller retains graph allocation/admission ownership.
ggml_tensor * turbo_packed_video_to_decoder_layout(ggml_context * ctx, ggml_tensor * packed,
        int64_t w, int64_t h, int64_t t);

// Equivalent native graph seam. normalized [W,H,T,48], mean/inverse_std each
// 48 contiguous F32 values, all caller-owned. Output [W,H,latent_count,48].
// The caller's scheduler owns every graph intermediate and its admission.
ggml_tensor * build_turbo_window_latents(ggml_context * ctx, ggml_tensor * normalized,
        ggml_tensor * mean, ggml_tensor * inverse_std, const turbo_window & window);

// Crop a decoded F32 [W,H,decoded_count,3] window to
// [W,H,output_count,3], contiguous for the existing turbo_rgb8 conversion.
ggml_tensor * crop_turbo_window_output(ggml_context * ctx, ggml_tensor * decoded,
        const turbo_window & window);

// Byte range for writing a cropped window's interleaved RGB8 directly into
// the final caller-owned output span. No stitching copies required; caller
// invokes turbo_rgb8() on the cropped window and dst + byte_offset.
bool turbo_window_rgb8_span(const turbo_window & window, int64_t w, int64_t h,
        size_t final_bytes, size_t & byte_offset, size_t & byte_count);

} // namespace llama_magi2
