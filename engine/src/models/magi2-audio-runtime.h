// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "magi2-audio-decoder.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

struct llama_ssd_cpu_sink_runtime;

namespace llama_magi2 {
constexpr size_t magi2_audio_raw_per_latent = 2048;
constexpr size_t magi2_audio_pcm_per_latent = 1764;
constexpr int magi2_audio_sample_rate = 44100;

struct magi2_audio_stats {
    uint64_t resident_load_us = 0, graph_wall_us = 0, readback_us = 0, resample_us = 0, stages = 0;
    size_t resident_bytes = 0, peak_persistent_bytes = 0, peak_graph_bytes = 0;
    size_t raw_samples_per_channel = 0, pcm_samples_per_channel = 0;
};
using magi2_audio_progress = std::function<void(magi2_audio_stage,uint64_t)>;

// Native input [64,L] packed rows from the completed denoiser, F32.
// Raw result planar [2048*L,2] as Stable Audio decoder emits it. Both caller
// spans are already-admitted. Uses original decoder-only resident schema,
// current request's shared ticket and existing native scheduler, not a
// secondary inference runtime.
magi2_audio_stats run_magi2_audio_native_raw(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target, const std::string & manifest,
        size_t latent_frames, const float * packed, size_t packed_elements,
        float * planar, size_t planar_elements, int64_t time_tile = 32768,
        const magi2_audio_progress & progress = {});

// Official FFT resample to interleaved stereo F32 PCM, 44.1kHz,
// exactly 1764*L samples per channel. Output span belongs to the caller.
// No WAV/AAC quantization, gain, or muxing is performed.
magi2_audio_stats run_magi2_audio_native_pcm(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target, const std::string & manifest,
        size_t latent_frames, const float * packed, size_t packed_elements,
        float * stereo, size_t stereo_elements, int64_t time_tile = 32768,
        const magi2_audio_progress & progress = {});
} // namespace llama_magi2
