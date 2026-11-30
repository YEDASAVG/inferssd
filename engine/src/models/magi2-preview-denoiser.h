// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "magi2-preview-pipeline.h"
#include "ggml-backend.h"
#include "llama-magi2.h"

#include <functional>

class llama_magi2_preview_model;
struct llama_ssd_cpu_sink_runtime;
struct llama_ssd_context;

namespace llama_magi2 {
constexpr size_t preview_graph_nodes = 4096;
struct preview_replay_inputs {
    // Contiguous F32, in GGML row order. Sizes must match the declared layout.
    const float * video = nullptr;
    const float * audio = nullptr;
    const float * cond_text = nullptr;
    const float * uncond_text = nullptr;
    size_t video_elements = 0, audio_elements = 0, cond_elements = 0, uncond_elements = 0;
};

struct preview_denoise_outputs {
    float * video = nullptr;
    float * audio = nullptr;
    size_t video_elements = 0, audio_elements = 0;
};

struct preview_denoise_stats {
    uint64_t expert_calls = 0, expert_reads = 0, expert_read_bytes = 0; // runtime-accounted, not device counters
    uint64_t preparation_us = 0, denoise_us = 0;
    size_t peak_device_workspace_bytes = 0; // request buffers + peak GGML reservation, excludes weights and sink
};
struct preview_window_only {
    llama_ssd_context & context;
    llama_magi2_preview_window_receipt & receipt;
};
using preview_block_progress = std::function<void(size_t step, int32_t layer, uint64_t wall_us)>;

// One denoiser request on the caller's existing native graph scheduler,
// SSD context, and device. The materialized model and the same sink survive
// all steps (and may survive this request). Does not encode text or media.
// Output buffers are distinct and caller-owned; no synthetic condition is
// quietly substituted when replaying a reference request.
preview_denoise_stats run_preview_denoiser(
        const llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps,
        const preview_replay_inputs & input, const preview_denoise_outputs & output,
        const preview_block_progress & progress = {}, preview_window_only * probe = nullptr);
} // namespace llama_magi2
