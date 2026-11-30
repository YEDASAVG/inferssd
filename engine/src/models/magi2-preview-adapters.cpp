#include "magi2-preview-adapters.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace llama_magi2 {

namespace {

bool matrix(const ggml_tensor * t, ggml_type type, int64_t columns, int64_t rows) {
    return t && t->type == type && ggml_is_contiguous(t) && t->ne[0] == columns &&
        t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1;
}

ggml_tensor * view(ggml_context * ctx, ggml_tensor * t,
        int64_t col, int64_t columns, int64_t row, int64_t rows) {
    const size_t offset = static_cast<size_t>(row) * t->nb[1] + static_cast<size_t>(col) * t->nb[0];
    return ggml_view_2d(ctx, t, columns, rows, t->nb[1], offset);
}

void append_copy(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * src, ggml_tensor * dst) {
    // The established scheduler assigns a write-through-view to the backend
    // that owns its destination, and keeps the copy as a graph dependency.
    ggml_build_forward_expand(graph, ggml_cpy(ctx, src, dst));
}

} // namespace

std::array<float, preview_time_channels> preview_time_embedding(float normalized_timestep) {
    if (!std::isfinite(normalized_timestep)) {
        throw std::invalid_argument("invalid MAGI-2 Preview time");
    }
    std::array<float, preview_time_channels> result;
    constexpr int64_t half = preview_time_channels / 2;
    const float position = normalized_timestep * preview_training_steps;
    for (int64_t j = 0; j < half; ++j) {
        const float phase = position * std::exp(-std::log(10000.0f) * float(j) / float(half));
        result[j] = std::cos(phase);
        result[j + half] = std::sin(phase);
    }
    return result;
}

ggml_tensor * build_preview_pre_adapter(ggml_context * ctx, ggml_cgraph * graph,
        const preview_t2v_layout & layout, const preview_pre_weights & weights,
        const preview_pre_inputs & inputs, ggml_tensor * destination, int64_t tile_rows) {
    const auto & segment = layout.segments();
    const auto nv = layout.video_rows(), na = layout.audio_rows();
    const auto nc = segment[0].end - segment[0].text_begin, nu = segment[1].end - segment[1].text_begin;
    const auto width = weights.video.weight ? weights.video.weight->ne[1] : 0;
    auto linear = [width](const preview_linear & p, int64_t channels) {
        return matrix(p.weight, GGML_TYPE_F32, channels, width) && matrix(p.bias, GGML_TYPE_F32, width, 1);
    };
    auto text = [](const ggml_tensor * t, int64_t rows) {
        return rows == 0 ? t == nullptr : matrix(t, GGML_TYPE_F32, preview_text_channels, rows) ||
            matrix(t, GGML_TYPE_BF16, preview_text_channels, rows);
    };
    if (!ctx || !graph || tile_rows <= 0 || width <= preview_time_channels ||
            !matrix(destination, GGML_TYPE_BF16, width, layout.packed_rows()) ||
            !linear(weights.video, preview_video_channels) || !linear(weights.audio, preview_audio_channels) ||
            !linear(weights.text, preview_text_channels) || !text(inputs.cond_text, nc) ||
            !text(inputs.uncond_text, nu) || !matrix(inputs.video, GGML_TYPE_F32, preview_video_channels, nv) ||
            !matrix(inputs.audio, GGML_TYPE_F32, preview_audio_channels, na) ||
            !matrix(inputs.diffusion_time, GGML_TYPE_F32, preview_time_channels, 1) ||
            !matrix(inputs.clean_time, GGML_TYPE_F32, preview_time_channels, 1)) {
        throw std::invalid_argument("invalid MAGI-2 Preview input projection tensors");
    }

    const int64_t tail = width - preview_time_channels;
    const int64_t audio_start = 2 * nv;
    const int64_t text_start = audio_start + 2 * na;

    auto project = [&](const preview_linear & p, ggml_tensor * in, ggml_tensor * time,
            int64_t rows, int64_t start, bool duplicate) {
        if (rows == 0) {
            return;
        }
        // The official call overwrites the first 64 output columns before
        // BF16 conversion. Drop those projection columns, not the time data.
        auto * tail_weight = view(ctx, p.weight, 0, in->ne[0], preview_time_channels, tail);
        auto * tail_bias = ggml_view_1d(ctx, p.bias, tail, preview_time_channels * p.bias->nb[0]);
        for (int64_t begin = 0; begin < rows; begin += tile_rows) {
            const int64_t n = std::min(tile_rows, rows - begin);
            auto * tile = view(ctx, in, 0, in->ne[0], begin, n);
            if (tile->type != GGML_TYPE_F32) {
                tile = ggml_cast(ctx, tile, GGML_TYPE_F32);
            }
            auto * projection = ggml_add(ctx, ggml_mul_mat(ctx, tail_weight, tile), tail_bias);
            auto * time_rows = ggml_repeat_4d(ctx, time, preview_time_channels, n, 1, 1);
            auto copy_to = [&](int64_t dst) {
                append_copy(ctx, graph, time_rows, view(ctx, destination, 0, preview_time_channels, dst, n));
                append_copy(ctx, graph, projection, view(ctx, destination, preview_time_channels, tail, dst, n));
            };
            copy_to(start + begin);
            if (duplicate) {
                copy_to(start + rows + begin);
            }
        }
    };

    project(weights.video, inputs.video, inputs.diffusion_time, nv, 0, true);
    project(weights.audio, inputs.audio, inputs.diffusion_time, na, audio_start, true);
    project(weights.text, inputs.cond_text, inputs.clean_time, nc, text_start, false);
    project(weights.text, inputs.uncond_text, inputs.clean_time, nu, text_start + nc, false);
    return destination;
}

preview_grouped_prediction build_preview_post_adapter(ggml_context * ctx, ggml_cgraph * graph,
        const preview_t2v_layout & layout, const preview_post_weights & weights,
        ggml_tensor * grouped_hidden, const preview_grouped_prediction & destination, int64_t tile_rows) {
    const auto width = grouped_hidden ? grouped_hidden->ne[0] : 0;
    const auto video_rows = 2 * layout.video_rows();
    const auto audio_rows = 2 * layout.audio_rows();
    if (!ctx || !graph || tile_rows <= 0 || width <= 0 ||
            !matrix(grouped_hidden, GGML_TYPE_BF16, width, layout.packed_rows()) ||
            !matrix(destination.video, GGML_TYPE_F32, preview_video_channels, video_rows) ||
            !matrix(destination.audio, GGML_TYPE_F32, preview_audio_channels, audio_rows) ||
            !matrix(weights.video_norm, GGML_TYPE_F32, width, 1) ||
            !matrix(weights.audio_norm, GGML_TYPE_F32, width, 1) ||
            !matrix(weights.video_proj, GGML_TYPE_F32, width, preview_video_channels) ||
            !matrix(weights.audio_proj, GGML_TYPE_F32, width, preview_audio_channels)) {
        throw std::invalid_argument("invalid MAGI-2 Preview output projection tensors");
    }

    auto project = [&](ggml_tensor * norm_weight, ggml_tensor * projection,
            int64_t start, int64_t rows, ggml_tensor * out) {
        auto * norm_scale = ggml_scale_bias(ctx, norm_weight, 1.0f, 1.0f);
        for (int64_t begin = 0; begin < rows; begin += tile_rows) {
            const int64_t n = std::min(tile_rows, rows - begin);
            auto * piece = view(ctx, grouped_hidden, 0, width, start + begin, n);
            auto * f32 = ggml_cast(ctx, piece, GGML_TYPE_F32);
            auto * normed = ggml_mul(ctx, ggml_rms_norm(ctx, f32, 1.0e-6f), norm_scale);
            auto * pred = ggml_mul_mat(ctx, projection, normed);
            append_copy(ctx, graph, pred, view(ctx, out, 0, out->ne[0], begin, n));
        }
    };
    project(weights.video_norm, weights.video_proj, 0, video_rows, destination.video);
    project(weights.audio_norm, weights.audio_proj, video_rows, audio_rows, destination.audio);
    return destination;
}

preview_cfg_step build_preview_grouped_cfg_step(ggml_context * ctx,
        const preview_t2v_layout & layout, const llama_diffusion::flow_unipc_schedule & schedule,
        size_t index, const preview_grouped_prediction & prediction, ggml_tensor * video, ggml_tensor * audio,
        const llama_diffusion::flow_history & video_history,
        const llama_diffusion::flow_history & audio_history) {
    const auto nv = layout.video_rows(), na = layout.audio_rows();
    if (!ctx || !matrix(video, GGML_TYPE_F32, preview_video_channels, nv) ||
            !matrix(audio, GGML_TYPE_F32, preview_audio_channels, na) ||
            !matrix(prediction.video, GGML_TYPE_F32, preview_video_channels, 2 * nv) ||
            !matrix(prediction.audio, GGML_TYPE_F32, preview_audio_channels, 2 * na)) {
        throw std::invalid_argument("invalid MAGI-2 Preview grouped CFG tensors");
    }

    auto integrate = [&](ggml_tensor * sample, ggml_tensor * pred, float cfg,
            const llama_diffusion::flow_history & history) {
        const auto n = sample->ne[1];
        auto * cond = view(ctx, pred, 0, pred->ne[0], 0, n);
        auto * uncond = view(ctx, pred, 0, pred->ne[0], n, n);
        return schedule.build_step(ctx, index, sample, cond, uncond, cfg, history);
    };

    return {integrate(video, prediction.video, preview_video_cfg, video_history),
            integrate(audio, prediction.audio, preview_audio_cfg, audio_history)};
}

} // namespace llama_magi2
