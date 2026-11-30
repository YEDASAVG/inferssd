#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace llama_diffusion {

// Deterministic F32 flow-prediction UniPC (BH2, order up to two, x0 prediction,
// lower order on the final step, terminal sigma zero). This is the subset used
// by MAGI-2 Preview. It creates ordinary graph nodes, never submits a graph or
// owns a backend, weights, or request-lifetime buffers.
class flow_unipc_schedule;

// The callback must pack two independent groups in one model graph: prompt
// conditioned first and unconditional second. Once unpacked, pass video and
// audio separately, each with the same index, and keep its history separate.
struct flow_history {
    ggml_tensor * previous_sample = nullptr; // previous corrected sample
    ggml_tensor * previous_x0     = nullptr;
    ggml_tensor * older_x0        = nullptr; // needed for a second-order corrector
};

struct flow_step {
    ggml_tensor * next_sample = nullptr;
    flow_history history;
};

class flow_unipc_schedule {
public:
    flow_unipc_schedule(int32_t training_steps, int32_t inference_steps, double shift);

    size_t size() const { return timesteps_.size(); }
    float sigma(size_t index) const { return sigmas_.at(index); }
    int32_t timestep(size_t index) const { return timesteps_.at(index); }

    // The denoiser sees the truncated training timestep normalized by the
    // training length; it does not receive the (untruncated) solver sigma.
    float normalized_timestep(size_t index) const;

    // A caller can reserve just the history that each index needs.
    int corrector_order(size_t index) const;

    // Append one modality's fixed CFG and solver nodes to the enclosing
    // runtime graph. Inputs are identically shaped contiguous F32 tensors. The returned
    // history must remain alive until the next graph consumes it; reserve or
    // copy via the enclosing request/backend graph, never overwrite borrowed
    // history in-place. An absent optional modality is not stepped.
    flow_step build_step(ggml_context * ctx, size_t index,
            ggml_tensor * sample, ggml_tensor * cond, ggml_tensor * uncond,
            float guidance_scale, const flow_history & history = {}) const;

private:
    struct weights {
        float sample = 0;
        float x0 = 0;
        float diff0 = 0;
        float diff1 = 0;
        float older_inv_r = 0;
    };

    struct step_weights {
        weights predictor;
        weights corrector;
        bool terminal = false;
        int corrector_order = 0;
        int predictor_order = 0;
    };

    std::vector<int32_t> timesteps_;
    std::vector<float> sigmas_;
    std::vector<step_weights> weights_;
    int32_t training_steps_;
};

} // namespace llama_diffusion
