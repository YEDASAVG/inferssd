// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "magi2-turbo-decoder.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

struct llama_ssd_cpu_sink_runtime;

namespace llama_magi2 {

struct turbo_decode_stats {
    uint64_t graph_wall_us = 0; // preparation and synchronization included
    uint64_t readback_us = 0;
    uint64_t stages = 0;
    size_t peak_persistent_bytes = 0;
    size_t peak_graph_bytes = 0;
};

using turbo_decode_progress = std::function<void(size_t, turbo_decoder_stage, uint64_t)>;

// Execute one denormalized F32 window through the caller's existing scheduler
// and native SSD admission. Uses two admitted persistent activation banks and
// the same seven stage graph builders; no new scheduler, cache or executor.
// The caller owns/admits input/output host spans and the resident parameters.
// x and out use GGML channel-major layout.
turbo_decode_stats run_turbo_native_window(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target,
        const turbo_parameter_lookup & lookup,
        int64_t w, int64_t h, int64_t t, bool first,
        const float * input, size_t input_elements, float * output, size_t output_elements,
        int64_t time_tile = 4, const turbo_decode_progress & progress = {});

// Complete Preview video output from already-denoised packed [48,W*H*T]
// F32 host latent. The current request owns and admits the caller input/output
// spans. This function admits all its own resident weights, window staging,
// activation banks and shared graph reservations using only the given runtime
// and scheduler. Returns raw RGB8, not an encoded media container.
turbo_decode_stats run_turbo_native_video(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target, const std::string & manifest,
        int64_t w, int64_t h, int64_t t, const float * packed, size_t packed_elements,
        uint8_t * rgb, size_t rgb_bytes, int64_t time_tile = 4,
        const turbo_decode_progress & progress = {});

// The same admitted resident set may be reused by a caller across windows.
struct turbo_native_weights;
std::shared_ptr<turbo_native_weights> load_turbo_native_weights(
        llama_ssd_cpu_sink_runtime & runtime, ggml_backend_t target, const std::string & manifest);
turbo_parameter_lookup turbo_native_weight_lookup(const std::shared_ptr<turbo_native_weights> & weights);

} // namespace llama_magi2
