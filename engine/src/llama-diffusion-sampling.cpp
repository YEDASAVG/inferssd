#include "llama-diffusion-sampling.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace llama_diffusion {

flow_unipc_schedule::flow_unipc_schedule(int32_t training_steps, int32_t inference_steps, double shift)
    : training_steps_(training_steps) {
    if (training_steps < 2 || inference_steps < 1 || inference_steps > training_steps ||
            !std::isfinite(shift) || shift <= 0.0) {
        throw std::invalid_argument("invalid flow UniPC schedule");
    }

    sigmas_.reserve(static_cast<size_t>(inference_steps) + 1);
    timesteps_.reserve(inference_steps);
    // The source linspace starts at the float32 highest training sigma;
    // timestep truncation occurs before casting shifted sigmas to float32.
    const double highest = static_cast<float>(1.0 - 1.0 / training_steps);
    const double stride = -highest / inference_steps;
    for (int32_t i = 0; i < inference_steps; ++i) {
        const double base = highest + stride * i;
        const double shifted = shift * base / (1.0 + (shift - 1.0) * base);
        const float sigma = static_cast<float>(shifted);
        if (!(sigma > 0.0f && sigma < 1.0f) || (!sigmas_.empty() && sigma >= sigmas_.back())) {
            throw std::invalid_argument("flow UniPC sigmas must strictly decrease in (0, 1)");
        }
        timesteps_.push_back(static_cast<int32_t>(shifted * training_steps));
        sigmas_.push_back(sigma);
    }
    // The reference picks the second occurrence when initializing with an
    // ambiguous first timestep; a full-from-noise run must not silently skip.
    if (timesteps_.size() > 1 && timesteps_[0] == timesteps_[1]) {
        throw std::invalid_argument("ambiguous initial flow UniPC timestep");
    }
    sigmas_.push_back(0.0f);

    auto lambda = [&](size_t i) {
        const float s = sigmas_[i];
        return std::log(1.0f - s) - std::log(s);
    };

    auto transition = [&](size_t from, size_t to, int order, bool corrector) {
        const float alpha = 1.0f - sigmas_[to];
        const float h = lambda(to) - lambda(from);
        const float b_h = std::expm1(-h);
        weights w;
        w.sample = sigmas_[to] / sigmas_[from];
        w.x0 = -alpha * b_h;

        if (order == 2) {
            const float r = (lambda(from - 1) - lambda(from)) / h;
            w.older_inv_r = 1.0f / r;
            if (corrector) {
                // Solve the two-row BH2 coefficient system analytically:
                // rho_0 + rho_1 = b_0, r*rho_0 + rho_1 = b_1.
                const float phi2 = b_h / (-h) - 1.0f;
                const float phi3 = phi2 / (-h) - 0.5f;
                const float b0 = phi2 / b_h;
                const float b1 = (2.0f * phi3) / b_h;
                w.diff0 = (b1 - b0) / (r - 1.0f);
                w.diff1 = b0 - w.diff0;
            } else {
                w.diff0 = 0.5f;
            }
        } else if (corrector) {
            w.diff1 = 0.5f;
        }

        if (!std::isfinite(w.sample) || !std::isfinite(w.x0) ||
                !std::isfinite(w.diff0) || !std::isfinite(w.diff1) ||
                !std::isfinite(w.older_inv_r)) {
            throw std::invalid_argument("non-finite flow UniPC coefficients");
        }
        return w;
    };

    weights_.resize(timesteps_.size());
    for (size_t i = 0; i < size(); ++i) {
        auto & w = weights_[i];
        w.terminal = i + 1 == size();
        w.predictor_order = (i == 0 || w.terminal) ? 1 : 2;
        if (!w.terminal) {
            w.predictor = transition(i, i + 1, w.predictor_order, false);
        }
        if (i > 0 && !w.terminal) {
            w.corrector_order = weights_[i - 1].predictor_order;
            w.corrector = transition(i - 1, i, w.corrector_order, true);
        }
    }
}

float flow_unipc_schedule::normalized_timestep(size_t index) const {
    return static_cast<float>(timestep(index)) / static_cast<float>(training_steps_);
}

int flow_unipc_schedule::corrector_order(size_t index) const {
    return weights_.at(index).corrector_order;
}

flow_step flow_unipc_schedule::build_step(ggml_context * ctx, size_t index,
        ggml_tensor * sample, ggml_tensor * cond, ggml_tensor * uncond,
        float guidance_scale, const flow_history & history) const {
    const auto & w = weights_.at(index);
    const auto matches = [&](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && ggml_are_same_shape(sample, t) &&
               ggml_is_contiguous(t) && ggml_nelements(t) > 0;
    };

    if (!ctx || !sample || !matches(sample) || !matches(cond) || !matches(uncond) ||
            !std::isfinite(guidance_scale) ||
            (w.corrector_order > 0 && (!matches(history.previous_sample) || !matches(history.previous_x0))) ||
            (w.corrector_order == 2 && !matches(history.older_x0))) {
        throw std::invalid_argument("invalid flow UniPC tensor or history");
    }

    auto scaled = [&](ggml_tensor * a, float c) { return ggml_scale(ctx, a, c); };
    auto add = [&](ggml_tensor * a, ggml_tensor * b) { return ggml_add(ctx, a, b); };
    auto sub = [&](ggml_tensor * a, ggml_tensor * b) { return ggml_sub(ctx, a, b); };

    ggml_tensor * velocity = add(uncond, scaled(sub(cond, uncond), guidance_scale));
    // Crucial: reference converts the prediction using the incoming sample,
    // before the corrector replaces that sample.
    ggml_tensor * x0 = sub(sample, scaled(velocity, sigma(index)));

    // The last order-one predictor at sigma=0 simplifies exactly to x0.
    // Its corrector's result/history is not consumed by any later step.
    if (w.terminal) {
        return {x0, {}};
    }

    ggml_tensor * corrected = sample;
    if (w.corrector_order > 0) {
        const auto & c = w.corrector;
        ggml_tensor * update = scaled(sub(x0, history.previous_x0), c.diff1);
        if (w.corrector_order == 2) {
            auto * old_delta = scaled(sub(history.older_x0, history.previous_x0), c.older_inv_r);
            update = add(scaled(old_delta, c.diff0), update);
        }
        corrected = add(add(scaled(history.previous_sample, c.sample),
                            scaled(history.previous_x0, c.x0)), scaled(update, c.x0));
    }

    const auto & p = w.predictor;
    ggml_tensor * predicted = add(scaled(corrected, p.sample), scaled(x0, p.x0));
    if (w.predictor_order == 2) {
        auto * delta = scaled(sub(history.previous_x0, x0), p.older_inv_r);
        predicted = add(predicted, scaled(scaled(delta, p.diff0), p.x0));
    }

    return {predicted, {corrected, x0, history.previous_x0}};
}

} // namespace llama_diffusion
