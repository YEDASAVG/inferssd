#include "magi2-preview-pipeline.h"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace llama_magi2 {

preview_t2v_layout::preview_t2v_layout(int32_t width, int32_t height,
        int32_t cond_text_rows, int32_t uncond_text_rows)
    : grid_w_(width / 16), grid_h_(height / 16) {
    if (grid_w() <= 0 || grid_h() <= 0 || width % 16 != 0 || height % 16 != 0 ||
            cond_text_rows <= 0 || uncond_text_rows < 0 ||
            cond_text_rows > preview_text_max_rows || uncond_text_rows > preview_text_max_rows) {
        throw std::invalid_argument("invalid MAGI-2 Preview text-to-video layout");
    }

    const auto v = video_rows();
    const auto a = audio_rows();
    const auto uncond_begin = v + a + cond_text_rows;
    // Native route tensors use I32 IDs; their row axis is expanded by the
    // checkpoint's 12 expert heads. Check before building graph views.
    if (uncond_begin + v + a + uncond_text_rows > std::numeric_limits<int32_t>::max() / 12) {
        throw std::invalid_argument("MAGI-2 Preview packed rows exceed native route indexing");
    }

    segments_ = {{{0, v, v + a, uncond_begin},
                  {uncond_begin, uncond_begin + v, uncond_begin + v + a,
                   uncond_begin + v + a + uncond_text_rows}}};
}

void initialize_preview_noise(const preview_t2v_layout & layout, uint64_t seed,
        float * video, size_t video_elements, float * audio, size_t audio_elements) {
    const auto v_rows = static_cast<uint64_t>(layout.video_rows());
    const auto a_rows = static_cast<uint64_t>(layout.audio_rows());
    if (!video || !audio || video == audio || video_elements != v_rows * preview_video_channels ||
            audio_elements != a_rows * preview_audio_channels) {
        throw std::invalid_argument("invalid MAGI-2 Preview noise input spans");
    }

    // Do not use std::normal_distribution; its algorithm and stream
    // consumption are not specified and differ between C++ libraries.
    std::seed_seq words{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    std::mt19937 bits(words);
    bool has_spare = false;
    float spare = 0.0f;
    auto normal = [&]() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        constexpr double two_pi = 6.283185307179586476925286766559;
        constexpr double cardinality = 4294967296.0;
        const double u = (static_cast<double>(bits()) + 0.5) / cardinality;
        const double v = (static_cast<double>(bits()) + 0.5) / cardinality;
        const double radius = std::sqrt(-2.0 * std::log(u));
        const double theta = two_pi * v;
        spare = static_cast<float>(radius * std::sin(theta));
        has_spare = true;
        return static_cast<float>(radius * std::cos(theta));
    };

    for (int64_t c = 0; c < preview_video_channels; ++c) {
        for (uint64_t row = 0; row < v_rows; ++row) {
            video[row * preview_video_channels + c] = normal();
        }
    }
    for (size_t i = 0; i < audio_elements; ++i) {
        audio[i] = normal();
    }
}

void fill_preview_row_metadata(const preview_t2v_layout & layout,
        float * coordinates, size_t coordinate_elements, int32_t * modalities, size_t modality_elements) {
    const auto rows = static_cast<uint64_t>(layout.packed_rows());
    if (!coordinates || !modalities || coordinate_elements != rows * preview_coordinate_width ||
            modality_elements != rows) {
        throw std::invalid_argument("invalid MAGI-2 Preview row metadata spans");
    }

    auto put_row = [&](int64_t row, int32_t modality, const std::array<int64_t, 9> & source) {
        std::transform(source.begin(), source.end(), coordinates + row * preview_coordinate_width,
                       [](int64_t n) { return static_cast<float>(n); });
        modalities[row] = modality;
    };
    const int64_t t = layout.grid_t(), h = layout.grid_h(), w = layout.grid_w();
    const int64_t audio_rows = layout.audio_rows(), audio_ref_t = (audio_rows - 1) / 8 + 1;
    for (const auto & s : layout.segments()) {
        int64_t row = s.video_begin;
        for (int64_t tt = 0; tt < t; ++tt) {
            for (int64_t yy = 0; yy < h; ++yy) {
                for (int64_t xx = 0; xx < w; ++xx) {
                    // Preview config 'extra' retains the feature shape as
                    // its own spatial reference, not the 'inter' 32×32.
                    put_row(row++, 0, {tt, yy, xx, t, h, w, t, h, w});
                }
            }
        }
        for (int64_t a = 0; a < audio_rows; ++a) {
            put_row(s.audio_begin + a, 1, {a, 0, 0, audio_rows, 1, 1, audio_ref_t, 1, 1});
        }
        const int64_t text_rows = s.end - s.text_begin;
        for (int64_t i = 0; i < text_rows; ++i) {
            put_row(s.text_begin + i, 2, {i - text_rows, 0, 0, text_rows, 1, 1, 1, 1, 1});
        }
    }
}

preview_cfg_step build_preview_cfg_step(ggml_context * ctx,
        const preview_t2v_layout & layout, const llama_diffusion::flow_unipc_schedule & schedule,
        size_t index, ggml_tensor * prediction, ggml_tensor * video, ggml_tensor * audio,
        const llama_diffusion::flow_history & video_history,
        const llama_diffusion::flow_history & audio_history) {
    auto matches = [](const ggml_tensor * t, int64_t width, int64_t rows) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            t->ne[0] == width && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1;
    };
    if (!ctx || !matches(prediction, preview_audio_channels, layout.packed_rows()) ||
            !matches(video, preview_video_channels, layout.video_rows()) ||
            !matches(audio, preview_audio_channels, layout.audio_rows())) {
        throw std::invalid_argument("invalid MAGI-2 Preview projection or latent shapes");
    }

    auto slice = [&](int64_t channels, int64_t rows, int64_t offset) {
        auto * view = ggml_view_2d(ctx, prediction, channels, rows,
                                  prediction->nb[1], static_cast<size_t>(offset) * prediction->nb[1]);
        return ggml_is_contiguous(view) ? view : ggml_cont(ctx, view);
    };

    const auto & cond = layout.segments()[0];
    const auto & uncond = layout.segments()[1];
    auto * cond_video = slice(preview_video_channels, layout.video_rows(), cond.video_begin);
    auto * uncond_video = slice(preview_video_channels, layout.video_rows(), uncond.video_begin);
    auto * cond_audio = slice(preview_audio_channels, layout.audio_rows(), cond.audio_begin);
    auto * uncond_audio = slice(preview_audio_channels, layout.audio_rows(), uncond.audio_begin);

    return {
        schedule.build_step(ctx, index, video, cond_video, uncond_video, preview_video_cfg, video_history),
        schedule.build_step(ctx, index, audio, cond_audio, uncond_audio, preview_audio_cfg, audio_history),
    };
}

} // namespace llama_magi2
