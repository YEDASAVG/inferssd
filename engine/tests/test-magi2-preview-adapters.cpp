#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "models/magi2-preview-adapters.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace llama_magi2;

namespace {

constexpr int64_t width = preview_time_channels + 4;
constexpr int64_t tile_rows = 64;

float feature(float base, int64_t col, int64_t row) {
    return base + float(col % 5) * 0.125f + float(row % 8) * 0.25f;
}

std::vector<float> make_features(int64_t channels, int64_t rows, float base) {
    std::vector<float> data(channels * rows);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < channels; ++c) {
            data[r * channels + c] = feature(base, c, r);
        }
    }
    return data;
}

float projection_factor(int64_t col) {
    return 0.125f * float(col + 1);
}

float projection_bias(int64_t col) {
    return 1.0f + 0.5f * float(col);
}

void set_vector(ggml_tensor * t, const float * p) {
    ggml_backend_tensor_set(t, p, 0, ggml_nbytes(t));
}

void set_features(ggml_tensor * t, float base) {
    const auto v = make_features(t->ne[0], t->ne[1], base);
    if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> b(v.size());
        ggml_fp32_to_bf16_row(v.data(), b.data(), b.size());
        ggml_backend_tensor_set(t, b.data(), 0, ggml_nbytes(t));
    } else {
        set_vector(t, v.data());
    }
}

void set_pre_weights(const preview_linear & linear) {
    const auto channels = linear.weight->ne[0];
    std::vector<float> w(channels * width, 0.0f);
    std::vector<float> b(width, 1234.0f); // overwritten first 64 must not leak
    for (int64_t j = 0; j < width - preview_time_channels; ++j) {
        w[(preview_time_channels + j) * channels + j] = projection_factor(j);
        b[preview_time_channels + j] = projection_bias(j);
    }
    set_vector(linear.weight, w.data());
    set_vector(linear.bias, b.data());
}

float post_weight(int64_t col) {
    return 0.0625f * float(col % 4);
}

void set_post_weights(ggml_tensor * norm, ggml_tensor * weight) {
    std::vector<float> n(width), w(ggml_nelements(weight), 0.0f);
    for (int64_t j = 0; j < width; ++j) {
        n[j] = post_weight(j);
    }
    for (int64_t j = 0; j < weight->ne[1]; ++j) {
        w[j * width + (j + 3) % width] = 0.5f;
    }
    set_vector(norm, n.data());
    set_vector(weight, w.data());
}

void check_blobs(ggml_tensor * tensor, int64_t start, int64_t rows, float base,
        const std::array<float, preview_time_channels> & time) {
    std::vector<ggml_bf16_t> data(width * rows);
    GGML_ASSERT(tensor->type == GGML_TYPE_BF16);
    ggml_backend_tensor_get(tensor, data.data(), start * tensor->nb[1], data.size() * sizeof(ggml_bf16_t));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < width; ++c) {
            const int64_t q = c - preview_time_channels;
            const float want = q < 0 ? time[c] : projection_factor(q) * feature(base, q, r) + projection_bias(q);
            GGML_ASSERT(data[r * width + c].bits == ggml_fp32_to_bf16(want).bits);
        }
    }
}

void check_predict(ggml_tensor * tensor, const std::array<float, preview_time_channels> & time,
        float base, bool check_latent, float sigma) {
    std::vector<float> data(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
    const auto rows = check_latent ? tensor->ne[1] : tensor->ne[1] / 2;
    const auto channels = tensor->ne[0];

    for (int64_t r = 0; r < rows; ++r) {
        std::array<float, width> samples;
        float sumsq = 0.0f;
        for (int64_t c = 0; c < width; ++c) {
            const int64_t q = c - preview_time_channels;
            const float want = q < 0 ? time[c] : projection_factor(q) * feature(base, q, r) + projection_bias(q);
            samples[c] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(want));
            sumsq += samples[c] * samples[c];
        }
        for (int64_t c = 0; c < channels; ++c) {
            const int64_t j = (c + 3) % width;
            const float pred = 0.5f * ((samples[j] / std::sqrt(sumsq / width + 1.0e-6f)) * (1.0f + post_weight(j)));
            const float want = check_latent ? feature(base, c, r) - sigma * pred : pred;
            auto check_value = [&](float got) {
                if (!std::isfinite(got) || std::fabs(got - want) > 2e-5f) {
                    std::fprintf(stderr, "r=%lld c=%lld, got %g, expected %g\n",
                         (long long) r, (long long) c, got, want);
                    GGML_ABORT("projection or grouped CFG mismatch");
                }
            };
            check_value(data[r * channels + c]);
            if (!check_latent) {
                check_value(data[(r + rows) * channels + c]);
            }
        }
    }
}

} // namespace

int main() {
    const preview_t2v_layout layout(16, 16, 2, 1);
    const int64_t nv = layout.video_rows(), na = layout.audio_rows();
    const auto & seg = layout.segments();
    const int64_t nc = seg[0].end - seg[0].text_begin, nu = seg[1].end - seg[1].text_begin;

    const llama_diffusion::flow_unipc_schedule schedule(preview_training_steps, 1, preview_flow_shift);
    const auto time = preview_time_embedding(schedule.normalized_timestep(0));
    const auto clean = preview_time_embedding(0.0f);
    GGML_ASSERT(std::fabs(time[0] - std::cos(999.0f)) < 1e-6f);
    GGML_ASSERT(std::fabs(time[32] - std::sin(999.0f)) < 1e-6f);
    for (int i = 0; i < 32; ++i) {
        GGML_ASSERT(clean[i] == 1.0f && clean[32 + i] == 0.0f);
    }

    constexpr size_t max_nodes = 1024;
    ggml_init_params params{ggml_tensor_overhead() * max_nodes +
        ggml_graph_overhead_custom(max_nodes, false), nullptr, true};
    auto * ctx = ggml_init(params);
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, max_nodes, false);
    auto input = [&](int64_t cols, int64_t rows, ggml_type type = GGML_TYPE_F32) {
        auto * result = ggml_new_tensor_2d(ctx, type, cols, rows);
        ggml_set_input(result);
        return result;
    };
    auto linear = [&](int64_t in) { return preview_linear{input(in, width), input(width, 1)}; };
    const preview_pre_weights pre{linear(preview_video_channels), linear(preview_audio_channels), linear(preview_text_channels)};
    const preview_pre_inputs inputs{input(preview_video_channels, nv), input(preview_audio_channels, na),
        input(preview_text_channels, nc, GGML_TYPE_BF16), input(preview_text_channels, nu),
        input(preview_time_channels, 1), input(preview_time_channels, 1)};
    auto * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, width, layout.packed_rows());
    GGML_ASSERT(build_preview_pre_adapter(ctx, graph, layout, pre, inputs, hidden, tile_rows) == hidden);
    int input_projections = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i)->op == GGML_OP_MUL_MAT) {
            ++input_projections;
        }
    }
    GGML_ASSERT(input_projections == 1 + 4 + 1 + 1); // video/audio not projected twice for CFG
    ggml_set_output(hidden);
    const preview_post_weights post{input(width, 1), input(width, 1),
        input(width, preview_video_channels), input(width, preview_audio_channels)};
    const preview_grouped_prediction prediction_storage{
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, preview_video_channels, 2 * nv),
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, preview_audio_channels, 2 * na)};
    const auto predictions = build_preview_post_adapter(ctx, graph, layout, post, hidden, prediction_storage, tile_rows);
    ggml_set_output(predictions.video);
    ggml_set_output(predictions.audio);
    const auto step = build_preview_grouped_cfg_step(ctx, layout, schedule, 0, predictions, inputs.video, inputs.audio);
    for (auto * result : {step.video.next_sample, step.audio.next_sample}) {
        ggml_set_output(result);
        ggml_build_forward_expand(graph, result);
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, max_nodes, false, false);
    GGML_ASSERT(sched);
    for (auto * destination : {hidden, predictions.video, predictions.audio}) {
        ggml_backend_sched_set_tensor_backend(sched, destination, cpu);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));

    set_pre_weights(pre.video);
    set_pre_weights(pre.audio);
    set_pre_weights(pre.text);
    set_post_weights(post.video_norm, post.video_proj);
    set_post_weights(post.audio_norm, post.audio_proj);
    set_features(inputs.video, 0.25f);
    set_features(inputs.audio, 0.50f);
    set_features(inputs.cond_text, 1.25f);
    set_features(inputs.uncond_text, -1.5f);
    set_vector(inputs.diffusion_time, time.data());
    set_vector(inputs.clean_time, clean.data());
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);

    check_blobs(hidden, 0, nv, 0.25f, time);
    check_blobs(hidden, nv, nv, 0.25f, time);
    check_blobs(hidden, 2 * nv, na, 0.5f, time);
    check_blobs(hidden, 2 * nv + na, na, 0.5f, time);
    check_blobs(hidden, 2 * (nv + na), nc, 1.25f, clean);
    check_blobs(hidden, 2 * (nv + na) + nc, nu, -1.5f, clean);
    check_predict(predictions.video, time, 0.25f, false, schedule.sigma(0));
    check_predict(predictions.audio, time, 0.50f, false, schedule.sigma(0));
    check_predict(step.video.next_sample, time, 0.25f, true, schedule.sigma(0));
    check_predict(step.audio.next_sample, time, 0.50f, true, schedule.sigma(0));

    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}
