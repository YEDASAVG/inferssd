// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama-ssd.h"

#ifdef __cplusplus
extern "C" {
#endif

// Native conditioned MAGI-2 Preview denoiser. This API does not encode text
// or convert latents into media. Use the original Preview safetensors index.
struct llama_magi2_preview_session;
#define LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS 5120

struct llama_magi2_const_f32 {
    const float * data;
    size_t count;
};

struct llama_magi2_f32 {
    float * data;
    size_t count;
};

struct llama_magi2_preview_request {
    int32_t width, height, steps;
    int32_t cond_rows, uncond_rows;
    struct llama_magi2_const_f32 initial_video, initial_audio;
    struct llama_magi2_const_f32 cond_text, uncond_text; // [5120, respective row count], no padding
    struct llama_magi2_f32 result_video, result_audio;   // [48, video rows], [64, audio rows]
};

struct llama_magi2_preview_stats {
    uint64_t expert_calls, expert_reads, expert_read_bytes; // runtime-accounted read bytes
    uint64_t preparation_us, denoise_us;
    size_t peak_device_workspace_bytes; // scheduled graph + persistent request buffers, not process peak
};

enum llama_magi2_preview_status {
    LLAMA_MAGI2_PREVIEW_OK = 0,
    LLAMA_MAGI2_PREVIEW_ERROR = 1,
    LLAMA_MAGI2_PREVIEW_CANCELLED = 2,
};

// Called synchronously after a completed block; false cancels without
// publishing output tensors. The callback may not call back into this session.
typedef bool (*llama_magi2_preview_progress)(size_t step, int32_t layer, uint64_t wall_us, void * userdata);

// Use one device identified by its exact GGML name. An unavailable device
// or incompatible SSD GPU provider is an error, not a silent CPU downgrade.
// SSD settings are copied; the caller keeps ownership of the options object.
LLAMA_API struct llama_magi2_preview_session * llama_magi2_preview_open(
    const char * manifest, const char * exact_device, int32_t cpu_threads,
    const struct llama_ssd_options * options, char * error, size_t error_size);
LLAMA_API void llama_magi2_preview_close(struct llama_magi2_preview_session * session);
// Actual resident GGML buffer size only; excludes request workspace/experts.
LLAMA_API size_t llama_magi2_preview_resident_buffer_bytes(const struct llama_magi2_preview_session * session);

// Explicit experimental first-step all 40 window-only native probe.
// This session stores only adapters between layers; it publishes full latents
// only after all 40 layers, the native solver and normal cleanup finish. It is not selected by the ordinary open/denoise API.
struct llama_magi2_preview_window_receipt {
    uint64_t fixed_read_bytes, fixed_read_calls, fixed_admitted_bytes, fixed_buffer_bytes;
    uint64_t layer_read_bytes[40], layer_read_calls[40], layer_admitted_bytes[40], layer_buffer_bytes[40];
    uint64_t layer_released_bytes[40], layer_compute_wall_us[40];
    uint64_t layer_pending_before[40], layer_pending_after_publish[40], layer_pending_after_release[40];
    uint64_t layer_device_free_before[40], layer_device_free_after_publish[40], layer_device_free_after_release[40];
    uint64_t layer_live_footprint_before[40], layer_live_footprint_published[40];
    uint64_t layer_live_footprint_after_graph[40], layer_live_footprint_after_release[40];
    uint64_t layer_expert_reads[40], layer_expert_read_bytes[40];
    uint64_t layer_main_scheduler_target_bytes[40], layer_main_scheduler_cpu_bytes[40];
    uint64_t device_total_bytes;
    uint64_t peak_live_weight_buffer_bytes, peak_device_workspace_bytes;
    uint64_t expert_calls, expert_reads, expert_read_bytes;
    uint64_t request_prepare_us, denoise_graph_us;
};
typedef bool (*llama_magi2_preview_window_boundary)(
    int32_t layer, size_t offset, const void * bytes, size_t count, size_t total, void * userdata);
LLAMA_API struct llama_magi2_preview_session * llama_magi2_preview_window_open(
    const char * manifest, const char * exact_device, int32_t cpu_threads,
    const struct llama_ssd_options * options, char * error, size_t error_size);
LLAMA_API bool llama_magi2_preview_window_full_step(
    struct llama_magi2_preview_session * session, const struct llama_magi2_preview_request * request,
    struct llama_magi2_preview_window_receipt * receipt, char * error, size_t error_size);


// Counts are float elements, not bytes. This API represents the official
// Preview 10-second T2V geometry with caller-selected compatible resolution.
LLAMA_API bool llama_magi2_preview_latent_sizes(
    int32_t width, int32_t height, size_t * video, size_t * audio, char * error, size_t error_size);
LLAMA_API bool llama_magi2_preview_initialize_noise(
    int32_t width, int32_t height, uint64_t seed, struct llama_magi2_f32 video, struct llama_magi2_f32 audio,
    char * error, size_t error_size);

// Inputs and outputs are contiguous, disjoint and caller-owned for the
// duration of this synchronous call. A session processes one request at a time.
LLAMA_API enum llama_magi2_preview_status llama_magi2_preview_denoise(
    struct llama_magi2_preview_session * session, const struct llama_magi2_preview_request * request,
    struct llama_magi2_preview_stats * stats, llama_magi2_preview_progress progress, void * userdata,
    char * error, size_t error_size);

// Decode the Preview video latent with verified Turbo decoder weights on the
// same native session/scheduler. For the 10s geometry, output is 125 packed
// RGB8 frames (12.5 fps), exactly width*height*125*3 caller-owned bytes.
// This does not decode audio or encode a media container.
struct llama_magi2_preview_video_stats {
    uint64_t graph_wall_us, readback_us, stages;
    size_t peak_persistent_bytes, peak_graph_bytes;
};
LLAMA_API bool llama_magi2_preview_decode_video_rgb8(
    struct llama_magi2_preview_session * session, const char * turbo_manifest, int32_t width, int32_t height,
    struct llama_magi2_const_f32 denoised_video, uint8_t * rgb, size_t rgb_bytes,
    struct llama_magi2_preview_video_stats * stats, char * error, size_t error_size);

// Decode the paired 250-row audio latent with the original Stable Audio
// output graph on the same session. The caller supplies exactly 882000
// interleaved float samples: 441000 stereo frames at 44100 Hz.
// This returns raw PCM, not a media container.
struct llama_magi2_preview_audio_stats {
    uint64_t resident_load_us, graph_wall_us, readback_us, resample_us, stages;
    size_t peak_persistent_bytes, peak_graph_bytes;
};
LLAMA_API bool llama_magi2_preview_decode_audio_pcm(
    struct llama_magi2_preview_session * session, const char * audio_manifest,
    struct llama_magi2_const_f32 denoised_audio, struct llama_magi2_f32 stereo,
    struct llama_magi2_preview_audio_stats * stats, char * error, size_t error_size);

#ifdef __cplusplus
}
#endif
