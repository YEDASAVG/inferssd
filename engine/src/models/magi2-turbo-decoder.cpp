// SPDX-License-Identifier: Apache-2.0
#include "magi2-turbo-decoder.h"
#include "magi2-turbo-output.h"

#include "ggml.h"

#include <array>
#include <cmath>
#include <limits>

namespace llama_magi2 {
namespace {

constexpr int64_t element_limit = std::numeric_limits<int>::max()/int64_t(sizeof(float));

bool valid(const ggml_tensor * x) {
    return x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
           x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] > 0 && x->ne[3] > 0 &&
           ggml_nelements(x) <= element_limit;
}

bool shape(const ggml_tensor * x, int64_t a, int64_t b, int64_t c, int64_t d) {
    return valid(x) && x->ne[0] == a && x->ne[1] == b && x->ne[2] == c && x->ne[3] == d;
}

enum class activation { none, silu, relu };

ggml_tensor * norm_act(ggml_context * ctx, ggml_tensor * x, float eps, activation act) {
    if (!ctx || !valid(x) || !std::isfinite(eps) || eps <= 0.0f) { return nullptr; }
    // ggml RMSNorm reduces ne[0]. Move C from axis 3 to axis 0, then
    // apply the activation in the same contiguous layout before moving back.
    auto * y = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 3, 0));
    y = ggml_rms_norm(ctx, y, eps);
    if (act == activation::silu) { y = ggml_silu(ctx, y); }
    if (act == activation::relu) { y = ggml_relu(ctx, y); }
    return ggml_cont(ctx, ggml_permute(ctx, y, 3, 0, 1, 2));
}

ggml_tensor * conv3d(ggml_context * ctx, ggml_tensor * x,
        const turbo_parameter_lookup & lookup, const std::string & prefix,
        int64_t cout, int64_t kw, int64_t kh, int64_t kt, int64_t tile) {
    if (!valid(x) || x->ne[3] > element_limit/cout) { return nullptr; }
    auto * w = lookup(prefix + ".weight");
    auto * b = lookup(prefix + ".bias");
    if (!shape(w, kw, kh, kt, x->ne[3]*cout) || !shape(b, cout, 1, 1, 1)) {
        return nullptr;
    }
    return build_turbo_conv3d(ctx, x, w, b, tile);
}

ggml_tensor * resnet(ggml_context * ctx, ggml_tensor * x, const turbo_parameter_lookup & lookup,
        const std::string & prefix, int64_t cout, bool modified, int64_t tile) {
    if (!valid(x)) { return nullptr; }
    const auto cin = x->ne[3];
    auto * y = norm_act(ctx, x, 1e-8f, modified ? activation::relu : activation::silu);
    y = conv3d(ctx, y, lookup, prefix + ".conv1.conv", cout, 3, 3, 3, tile);
    y = norm_act(ctx, y, 1e-8f, activation::silu);
    y = conv3d(ctx, y, lookup, prefix + ".conv2.conv", cout, 3, 3, 3, tile);
    if (!y) { return nullptr; }
    // Only a channel-changing block has a learned shortcut. Its norm
    // uses config eps=1e-6 (not the fixed main-branch eps) and no activation.
    auto * skip = x;
    if (cin != cout) {
        skip = norm_act(ctx, skip, 1e-6f, activation::none);
        skip = conv3d(ctx, skip, lookup, prefix + ".conv_shortcut.conv", cout, 1, 1, 1, tile);
    }
    if (!skip || !ggml_are_same_shape(y, skip)) { return nullptr; }
    return ggml_add(ctx, y, skip);
}

ggml_tensor * spatial_up(ggml_context * ctx, ggml_tensor * x,
        const turbo_parameter_lookup & lookup, const std::string & prefix, int64_t tile) {
    if (!valid(x) || ggml_nelements(x) > element_limit/4) { return nullptr; }
    const auto c = x->ne[3];
    auto * w = lookup(prefix + ".resample.1.weight");
    auto * b = lookup(prefix + ".resample.1.bias");
    if (!shape(w, 3, 3, c, c) || !shape(b, c, 1, 1, 1)) { return nullptr; }
    // Integer factor two: nearest and PyTorch nearest-exact have the same
    // source index floor(output_index/2).
    auto * larger = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
    auto * kernel = ggml_reshape_4d(ctx, w, 3, 3, 1, c*c);
    return build_turbo_conv3d(ctx, larger, kernel, b, tile);
}

ggml_tensor * up_block(ggml_context * ctx, ggml_tensor * x,
        const turbo_parameter_lookup & lookup, int block, bool first, int64_t tile) {
    constexpr std::array<int64_t, 4> channels{512, 256, 128, 64};
    constexpr std::array<int, 4> counts{3, 2, 2, 2};
    const auto cout = channels[block];
    const auto prefix = "decoder.up_blocks." + std::to_string(block);
    if (!valid(x)) { return nullptr; }
    if (x->ne[3] != cout) {
        x = resnet(ctx, x, lookup, prefix + ".conv_in", cout, false, tile);
    }
    if (block < 2) {
        const auto up = prefix + ".upsamplers.0";
        // Torch time_conv is [2C,C,3,1,1] and stores phase-major channels.
        auto * phases = conv3d(ctx, x, lookup, up + ".time_conv.conv", 2*cout, 1, 1, 3, tile);
        x = build_turbo_temporal_unpack(ctx, phases, first);
    }
    if (block < 3) {
        x = spatial_up(ctx, x, lookup, prefix + ".upsamplers.0", tile);
    }
    for (int i = 0; i < counts[block]; ++i) {
        // The upsampled blocks use ReLU only in norm1's activation; norm2 is
        // always SiLU. The transition block above is never modified.
        x = resnet(ctx, x, lookup, prefix + ".resnets." + std::to_string(i), cout, block < 3, tile);
        if (!x) { return nullptr; }
    }
    return x;
}
} // namespace

ggml_tensor * build_turbo_channel_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    return norm_act(ctx, x, eps, activation::none);
}

ggml_tensor * build_turbo_temporal_unpack(ggml_context * ctx, ggml_tensor * phases, bool first) {
    if (!ctx || !valid(phases) || phases->ne[3] % 2) { return nullptr; }
    const auto w = phases->ne[0], h = phases->ne[1], t = phases->ne[2], c = phases->ne[3]/2;
    auto view = [&](int p) {
        auto * v = ggml_view_4d(ctx, phases, w, h, t, c,
                phases->nb[1], phases->nb[2], phases->nb[3], size_t(p)*size_t(c)*phases->nb[3]);
        return ggml_reshape_4d(ctx, v, w*h, 1, t, c);
    };
    // PyTorch (n_split c) and (t n_split): interleave the two phases for
    // each original frame, then remove the leading frame in first chunks.
    auto * y = ggml_reshape_4d(ctx, ggml_concat(ctx, view(0), view(1), 1), w, h, 2*t, c);
    if (first) {
        y = ggml_cont(ctx, ggml_view_4d(ctx, y, w, h, 2*t-1, c,
                    y->nb[1], y->nb[2], y->nb[3], y->nb[2]));
    }
    return y;
}

ggml_tensor * build_turbo_decoder_stage(ggml_context * ctx, ggml_tensor * x,
        turbo_decoder_stage stage, bool first, const turbo_parameter_lookup & lookup, int64_t tile) {
    if (!ctx || !valid(x) || !lookup || tile <= 0) { return nullptr; }
    switch (stage) {
        case turbo_decoder_stage::input:
            return x->ne[3] == 48 ? conv3d(ctx, x, lookup, "decoder.conv_in.conv", 512, 3, 3, 3, tile) : nullptr;
        case turbo_decoder_stage::mid:
            if (x->ne[3] != 512) { return nullptr; }
            for (int i = 0; i < 3; ++i) {
                x = resnet(ctx, x, lookup, "decoder.mid_block.resnets." + std::to_string(i), 512, false, tile);
                if (!x) { return nullptr; }
            }
            return x;
        case turbo_decoder_stage::up0:
            return x->ne[3] == 512 ? up_block(ctx, x, lookup, 0, first, tile) : nullptr;
        case turbo_decoder_stage::up1:
            return x->ne[3] == 512 ? up_block(ctx, x, lookup, 1, first, tile) : nullptr;
        case turbo_decoder_stage::up2:
            return x->ne[3] == 256 ? up_block(ctx, x, lookup, 2, first, tile) : nullptr;
        case turbo_decoder_stage::up3:
            return x->ne[3] == 128 ? up_block(ctx, x, lookup, 3, first, tile) : nullptr;
        case turbo_decoder_stage::output:
            if (x->ne[3] != 64) { return nullptr; }
            x = norm_act(ctx, x, 1e-8f, activation::silu);
            x = conv3d(ctx, x, lookup, "decoder.conv_out.conv", 12, 3, 3, 3, tile);
            return build_turbo_unpatchify(ctx, x);
        default:
            return nullptr;
    }
}

ggml_tensor * build_turbo_decoder_window(ggml_context * ctx, ggml_tensor * x,
        bool first, const turbo_parameter_lookup & lookup, int64_t tile) {
    constexpr std::array<turbo_decoder_stage, 7> stages{
        turbo_decoder_stage::input, turbo_decoder_stage::mid, turbo_decoder_stage::up0,
        turbo_decoder_stage::up1, turbo_decoder_stage::up2, turbo_decoder_stage::up3,
        turbo_decoder_stage::output};
    for (auto stage : stages) {
        x = build_turbo_decoder_stage(ctx, x, stage, first, lookup, tile);
        if (!x) { return nullptr; }
    }
    return x;
}

ggml_tensor * build_turbo_video_window(ggml_context * ctx, ggml_tensor * normalized,
        ggml_tensor * mean, ggml_tensor * inverse_std, const turbo_window & window,
        const turbo_parameter_lookup & lookup, int64_t tile) {
    auto * input = build_turbo_window_latents(ctx, normalized, mean, inverse_std, window);
    if (!input) { return nullptr; }
    auto * decoded = build_turbo_decoder_window(ctx, input, window.first, lookup, tile);
    return crop_turbo_window_output(ctx, decoded, window);
}

} // namespace llama_magi2
