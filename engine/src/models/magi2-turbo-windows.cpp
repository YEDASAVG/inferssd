// SPDX-License-Identifier: Apache-2.0
#include "magi2-turbo-windows.h"

#include "ggml.h"

#include <algorithm>
#include <initializer_list>
#include <limits>

namespace llama_magi2 {
namespace {

constexpr int64_t chunk = 7;
constexpr int64_t ratio = 4;

bool same_plan(const turbo_window_plan & a, const turbo_window_plan & b) {
    return a.latent_frames == b.latent_frames && a.padded_frames == b.padded_frames &&
           a.window_count == b.window_count && a.output_frames == b.output_frames;
}

bool same_window(const turbo_window & a, const turbo_window & b) {
    return a.first == b.first && a.latent_begin == b.latent_begin &&
           a.latent_count == b.latent_count && a.latent_valid == b.latent_valid &&
           a.decoded_count == b.decoded_count && a.output_begin == b.output_begin &&
           a.output_count == b.output_count && a.dest_frame == b.dest_frame;
}

bool valid_input_window(const turbo_window & window, int64_t latent_frames) {
    turbo_window_plan plan;
    if (!plan_turbo_windows(latent_frames, plan)) { return false; }
    if (window.first) {
        if (window.latent_begin != 0) { return false; }
    } else {
        if (window.latent_begin < chunk-1 ||
                window.latent_begin == std::numeric_limits<int64_t>::max() ||
                (window.latent_begin+1)%chunk) { return false; }
    }
    const int64_t index = window.first ? 0 : (window.latent_begin+1)/chunk;
    turbo_window expected;
    return get_turbo_window(plan, index, expected) && same_window(window, expected);
}

bool checked_elements(int64_t w, int64_t h, int64_t t, int64_t c, size_t & result) {
    if (w <= 0 || h <= 0 || t <= 0 || c <= 0) { return false; }
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    size_t n = 1;
    for (int64_t d : {w,h,t,c}) {
        if (uint64_t(d) > limit || size_t(d) > limit/n) { return false; }
        n *= size_t(d);
    }
    result = n;
    return true;
}

bool f32_contiguous(const ggml_tensor * x) {
    return x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
           x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] > 0 && x->ne[3] > 0;
}

ggml_tensor * time_view(ggml_context * ctx, ggml_tensor * x, int64_t begin, int64_t count) {
    return ggml_view_4d(ctx, x, x->ne[0], x->ne[1], count, x->ne[3],
            x->nb[1], x->nb[2], x->nb[3], size_t(begin)*x->nb[2]);
}

} // namespace

bool plan_turbo_windows(int64_t latent_frames, turbo_window_plan & plan) {
    const auto limit = std::numeric_limits<int64_t>::max();
    if (latent_frames < 1 || latent_frames > limit-(chunk-1)) { return false; }
    const auto padded = ((latent_frames+(chunk-1))/chunk)*chunk;
    if (padded > limit/ratio) { return false; }
    plan = {latent_frames, padded, padded/chunk, ratio*latent_frames-3};
    return true;
}

bool get_turbo_window(const turbo_window_plan & plan, int64_t index, turbo_window & window) {
    turbo_window_plan expected;
    if (!plan_turbo_windows(plan.latent_frames, expected) || !same_plan(plan, expected) ||
            index < 0 || index >= plan.window_count) { return false; }

    const bool first = index == 0;
    const bool last = index+1 == plan.window_count;
    const int64_t begin = first ? 0 : index*chunk-1;
    const int64_t count = chunk + (first ? 0 : 1) + (last ? 0 : 1);
    const int64_t decoded = ratio*count - (first ? 3 : 0);
    const int64_t output_begin = first ? 0 : ratio;
    const int64_t output_count = decoded-output_begin-(last ? 0 : ratio) -
            (last ? ratio*(plan.padded_frames-plan.latent_frames) : 0);
    const int64_t dest = first ? 0 : ratio*chunk*index-3;

    window = {first, begin, count, std::min(count, plan.latent_frames-begin),
              decoded, output_begin, output_count, dest};
    return true;
}

const std::array<float, 48> & turbo_latent_mean() {
    static const std::array<float, 48> mean = {
            -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f,
            -0.1382f, 0.0542f, 0.2813f, 0.0891f, 0.1570f, -0.0098f, 0.0375f, -0.1825f,
            -0.2246f, -0.1207f, -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f,
            -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f, -0.2799f, -0.1230f,
            -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.0520f, 0.3748f,
            0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f,
    };
    return mean;
}

const std::array<float, 48> & turbo_latent_inverse_std() {
    static const auto inverse_std = [] {
        std::array<float, 48> out = {
            0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
            0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
            0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
            0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
            0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
            0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f,
        };
        for (auto & x : out) { x = 1.0f/x; }
        return out;
    }();
    return inverse_std;
}

bool prepare_turbo_window_latents(const turbo_window & window, const float * normalized,
        size_t src_elements, int64_t w, int64_t h, int64_t t, float * dst, size_t dst_elements) {
    size_t src_count = 0, dst_count = 0;
    if (!normalized || !dst || normalized == dst || !valid_input_window(window, t) ||
            !checked_elements(w,h,t,48,src_count) ||
            !checked_elements(w,h,window.latent_count,48,dst_count) ||
            src_count != src_elements || dst_count != dst_elements ||
            src_count > std::numeric_limits<size_t>::max()/sizeof(float) ||
            dst_count > std::numeric_limits<size_t>::max()/sizeof(float)) { return false; }

    const size_t plane = size_t(w)*size_t(h);
    const auto & mean = turbo_latent_mean();
    const auto & inverse_std = turbo_latent_inverse_std();
    for (int64_t c = 0; c < 48; ++c) {
        for (int64_t local = 0; local < window.latent_count; ++local) {
            const int64_t frame = std::min(t-1, window.latent_begin+local);
            const float * src = normalized + (size_t(c)*size_t(t)+size_t(frame))*plane;
            float * out = dst + (size_t(c)*size_t(window.latent_count)+size_t(local))*plane;
            for (size_t i = 0; i < plane; ++i) {
                out[i] = src[i]/inverse_std[size_t(c)] + mean[size_t(c)];
            }
        }
    }
    return true;
}

ggml_tensor * turbo_packed_video_to_decoder_layout(ggml_context * ctx, ggml_tensor * packed,
        int64_t w, int64_t h, int64_t t) {
    size_t count = 0;
    if (!ctx || !f32_contiguous(packed) || packed->ne[0] != 48 ||
            packed->ne[2] != 1 || packed->ne[3] != 1 ||
            !checked_elements(w,h,t,48,count) ||
            count > size_t(std::numeric_limits<int>::max())/sizeof(float) ||
            packed->ne[1] != int64_t(count/48)) { return nullptr; }
    return ggml_cont_4d(ctx, ggml_transpose(ctx, packed), w,h,t,48);
}

ggml_tensor * build_turbo_window_latents(ggml_context * ctx, ggml_tensor * normalized,
        ggml_tensor * mean, ggml_tensor * inverse_std, const turbo_window & window) {
    size_t count = 0;
    if (!ctx || !f32_contiguous(normalized) || normalized->ne[3] != 48 ||
            !valid_input_window(window, normalized->ne[2]) ||
            !f32_contiguous(mean) || !f32_contiguous(inverse_std) ||
            ggml_nelements(mean) != 48 || ggml_nelements(inverse_std) != 48 ||
            !checked_elements(normalized->ne[0],normalized->ne[1],window.latent_count,48,count) ||
            count > size_t(std::numeric_limits<int>::max())/sizeof(float)) { return nullptr; }

    auto * x = ggml_cont(ctx, time_view(ctx, normalized, window.latent_begin, window.latent_valid));
    if (window.latent_valid != window.latent_count) {
        auto * final_frame = time_view(ctx, normalized, normalized->ne[2]-1, 1);
        for (int64_t i = window.latent_valid; i < window.latent_count; ++i) {
            x = ggml_concat(ctx, x, final_frame, 2);
        }
    }
    auto * scale = ggml_reshape_4d(ctx, inverse_std, 1,1,1,48);
    auto * shift = ggml_reshape_4d(ctx, mean, 1,1,1,48);
    return ggml_add(ctx, ggml_div(ctx, x, scale), shift);
}

ggml_tensor * crop_turbo_window_output(ggml_context * ctx, ggml_tensor * decoded,
        const turbo_window & window) {
    if (!ctx || !f32_contiguous(decoded) || decoded->ne[3] != 3 ||
            decoded->ne[2] != window.decoded_count || window.output_begin < 0 ||
            window.output_count <= 0 || window.output_count > window.decoded_count ||
            window.output_begin > window.decoded_count-window.output_count) { return nullptr; }
    if (window.output_count == window.decoded_count) { return decoded; }
    return ggml_cont(ctx, time_view(ctx, decoded, window.output_begin, window.output_count));
}

bool turbo_window_rgb8_span(const turbo_window & window, int64_t w, int64_t h,
        size_t final_bytes, size_t & byte_offset, size_t & byte_count) {
    size_t frame_bytes = 0;
    if (window.dest_frame < 0 || window.output_count <= 0 ||
            !checked_elements(w,h,1,3,frame_bytes) ||
            final_bytes%frame_bytes ||
            uint64_t(window.dest_frame) > final_bytes/frame_bytes ||
            uint64_t(window.output_count) > final_bytes/frame_bytes-uint64_t(window.dest_frame)) { return false; }
    byte_offset = size_t(window.dest_frame)*frame_bytes;
    byte_count = size_t(window.output_count)*frame_bytes;
    return true;
}

} // namespace llama_magi2
