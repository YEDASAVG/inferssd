// SPDX-License-Identifier: Apache-2.0
#include "magi2-turbo-output.h"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace llama_magi2 {

const std::vector<ssd::store::safetensor_resident_tensor> & turbo_decoder_parameter_specs() {
    // TinyShallow 7/7, checkpoint-340000 EMA. Raw normalized Safetensors
    // shapes, not GGML's reversed shape. Conv3D [OC,IC,KT,KH,KW] has
    // its first two dimensions flattened without changing weight bytes.
    static const std::vector<ssd::store::safetensor_resident_tensor> specs = {
        {"decoder.conv_in.conv.weight", {24576, 3, 3, 3}, "F32"},
        {"decoder.conv_in.conv.bias", {512}, "F32"},
        {"decoder.mid_block.resnets.0.conv1.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.mid_block.resnets.0.conv1.conv.bias", {512}, "F32"},
        {"decoder.mid_block.resnets.0.conv2.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.mid_block.resnets.0.conv2.conv.bias", {512}, "F32"},
        {"decoder.mid_block.resnets.1.conv1.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.mid_block.resnets.1.conv1.conv.bias", {512}, "F32"},
        {"decoder.mid_block.resnets.1.conv2.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.mid_block.resnets.1.conv2.conv.bias", {512}, "F32"},
        {"decoder.mid_block.resnets.2.conv1.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.mid_block.resnets.2.conv1.conv.bias", {512}, "F32"},
        {"decoder.mid_block.resnets.2.conv2.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.mid_block.resnets.2.conv2.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.0.upsamplers.0.resample.1.weight", {512, 512, 3, 3}, "F32"},
        {"decoder.up_blocks.0.upsamplers.0.resample.1.bias", {512}, "F32"},
        {"decoder.up_blocks.0.upsamplers.0.time_conv.conv.weight", {524288, 3, 1, 1}, "F32"},
        {"decoder.up_blocks.0.upsamplers.0.time_conv.conv.bias", {1024}, "F32"},
        {"decoder.up_blocks.0.resnets.0.conv1.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.0.resnets.0.conv1.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.0.resnets.0.conv2.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.0.resnets.0.conv2.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.0.resnets.1.conv1.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.0.resnets.1.conv1.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.0.resnets.1.conv2.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.0.resnets.1.conv2.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.0.resnets.2.conv1.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.0.resnets.2.conv1.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.0.resnets.2.conv2.conv.weight", {262144, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.0.resnets.2.conv2.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.1.conv_in.conv1.conv.weight", {131072, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.1.conv_in.conv1.conv.bias", {256}, "F32"},
        {"decoder.up_blocks.1.conv_in.conv2.conv.weight", {65536, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.1.conv_in.conv2.conv.bias", {256}, "F32"},
        {"decoder.up_blocks.1.conv_in.conv_shortcut.conv.weight", {131072, 1, 1, 1}, "F32"},
        {"decoder.up_blocks.1.conv_in.conv_shortcut.conv.bias", {256}, "F32"},
        {"decoder.up_blocks.1.upsamplers.0.resample.1.weight", {256, 256, 3, 3}, "F32"},
        {"decoder.up_blocks.1.upsamplers.0.resample.1.bias", {256}, "F32"},
        {"decoder.up_blocks.1.upsamplers.0.time_conv.conv.weight", {131072, 3, 1, 1}, "F32"},
        {"decoder.up_blocks.1.upsamplers.0.time_conv.conv.bias", {512}, "F32"},
        {"decoder.up_blocks.1.resnets.0.conv1.conv.weight", {65536, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.1.resnets.0.conv1.conv.bias", {256}, "F32"},
        {"decoder.up_blocks.1.resnets.0.conv2.conv.weight", {65536, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.1.resnets.0.conv2.conv.bias", {256}, "F32"},
        {"decoder.up_blocks.1.resnets.1.conv1.conv.weight", {65536, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.1.resnets.1.conv1.conv.bias", {256}, "F32"},
        {"decoder.up_blocks.1.resnets.1.conv2.conv.weight", {65536, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.1.resnets.1.conv2.conv.bias", {256}, "F32"},
        {"decoder.up_blocks.2.conv_in.conv1.conv.weight", {32768, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.2.conv_in.conv1.conv.bias", {128}, "F32"},
        {"decoder.up_blocks.2.conv_in.conv2.conv.weight", {16384, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.2.conv_in.conv2.conv.bias", {128}, "F32"},
        {"decoder.up_blocks.2.conv_in.conv_shortcut.conv.weight", {32768, 1, 1, 1}, "F32"},
        {"decoder.up_blocks.2.conv_in.conv_shortcut.conv.bias", {128}, "F32"},
        {"decoder.up_blocks.2.upsamplers.0.resample.1.weight", {128, 128, 3, 3}, "F32"},
        {"decoder.up_blocks.2.upsamplers.0.resample.1.bias", {128}, "F32"},
        {"decoder.up_blocks.2.resnets.0.conv1.conv.weight", {16384, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.2.resnets.0.conv1.conv.bias", {128}, "F32"},
        {"decoder.up_blocks.2.resnets.0.conv2.conv.weight", {16384, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.2.resnets.0.conv2.conv.bias", {128}, "F32"},
        {"decoder.up_blocks.2.resnets.1.conv1.conv.weight", {16384, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.2.resnets.1.conv1.conv.bias", {128}, "F32"},
        {"decoder.up_blocks.2.resnets.1.conv2.conv.weight", {16384, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.2.resnets.1.conv2.conv.bias", {128}, "F32"},
        {"decoder.up_blocks.3.conv_in.conv1.conv.weight", {8192, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.3.conv_in.conv1.conv.bias", {64}, "F32"},
        {"decoder.up_blocks.3.conv_in.conv2.conv.weight", {4096, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.3.conv_in.conv2.conv.bias", {64}, "F32"},
        {"decoder.up_blocks.3.conv_in.conv_shortcut.conv.weight", {8192, 1, 1, 1}, "F32"},
        {"decoder.up_blocks.3.conv_in.conv_shortcut.conv.bias", {64}, "F32"},
        {"decoder.up_blocks.3.resnets.0.conv1.conv.weight", {4096, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.3.resnets.0.conv1.conv.bias", {64}, "F32"},
        {"decoder.up_blocks.3.resnets.0.conv2.conv.weight", {4096, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.3.resnets.0.conv2.conv.bias", {64}, "F32"},
        {"decoder.up_blocks.3.resnets.1.conv1.conv.weight", {4096, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.3.resnets.1.conv1.conv.bias", {64}, "F32"},
        {"decoder.up_blocks.3.resnets.1.conv2.conv.weight", {4096, 3, 3, 3}, "F32"},
        {"decoder.up_blocks.3.resnets.1.conv2.conv.bias", {64}, "F32"},
        {"decoder.conv_out.conv.weight", {768, 3, 3, 3}, "F32"},
        {"decoder.conv_out.conv.bias", {12}, "F32"},
    };
    return specs;
}

namespace {

bool f32_contiguous(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0;
}

bool kernel_dim(int64_t d) { return d == 1 || d == 3; }

// Slice along time without changing the outer channel stride.
ggml_tensor * time_view(ggml_context * ctx, ggml_tensor * x, int64_t begin, int64_t count) {
    return ggml_view_4d(ctx, x, x->ne[0], x->ne[1], count, x->ne[3],
                       x->nb[1], x->nb[2], x->nb[3], size_t(begin)*x->nb[2]);
}
} // namespace

ggml_tensor * build_turbo_conv3d(ggml_context * ctx, ggml_tensor * x,
        ggml_tensor * weight, ggml_tensor * bias, int64_t time_tile) {
    if (!ctx || time_tile <= 0 || !f32_contiguous(x) || !f32_contiguous(weight) ||
            !kernel_dim(weight->ne[0]) || !kernel_dim(weight->ne[1]) ||
            !kernel_dim(weight->ne[2]) || weight->ne[3] % x->ne[3]) {
        return nullptr;
    }
    const int64_t w = x->ne[0], h = x->ne[1], t = x->ne[2], cin = x->ne[3];
    const int64_t kw = weight->ne[0], kh = weight->ne[1], kt = weight->ne[2];
    const int64_t cout = weight->ne[3]/cin;
    if (bias && (!f32_contiguous(bias) || ggml_nelements(bias) != cout)) {
        return nullptr;
    }
    // GGML permute metadata uses int byte strides on this baseline. Bound the
    // full activations and each im2col scratch, not the product of every time
    // frame and all kernel taps. A caller may select a narrower time tile.
    constexpr int64_t limit = std::numeric_limits<int>::max()/int64_t(sizeof(float));
    const int64_t xe = ggml_nelements(x);
    const int64_t single = xe/t;
    if (xe > limit || single > limit/(kw*kh) ||
            (kt == 3 && (t > limit-2 || single > limit/(t+2))) ||
            ggml_nelements(weight) > limit || xe/cin > limit/cout) {
        return nullptr;
    }
    const int64_t tile = std::min({time_tile, t, limit/(single*kw*kh)});
    if (tile <= 0) { return nullptr; }

    // Time padding in official TurboVAED is replicate, not zero. For T=1
    // all three views refer to the same original frame.
    auto * padded = x;
    if (kt == 3) {
        padded = ggml_concat(ctx, ggml_concat(ctx, time_view(ctx, x, 0, 1), x, 2),
                            time_view(ctx, x, t-1, 1), 2);
    }
    std::array<ggml_tensor *, 3> kernels{};
    for (int64_t z = 0; z < kt; ++z) {
        auto * tap = ggml_view_4d(ctx, weight, kw, kh, 1, cin*cout,
                                 weight->nb[1], weight->nb[2], weight->nb[3], size_t(z)*weight->nb[2]);
        kernels[size_t(z)] = ggml_reshape_4d(ctx, ggml_cont(ctx, tap), kw, kh, cin, cout);
    }
    ggml_tensor * sum = nullptr;
    for (int64_t begin = 0; begin < t; begin += tile) {
        const int64_t count = std::min(tile, t-begin);
        ggml_tensor * part = nullptr;
        for (int64_t z = 0; z < kt; ++z) {
            auto * frames = time_view(ctx, padded, begin+z, count);
            // ggml_conv_2d consumes [W,H,Cin,B]; use time as its batch.
            auto * images = ggml_cont(ctx, ggml_permute(ctx, frames, 0, 1, 3, 2));
            auto * convolved = ggml_conv_2d(ctx, kernels[size_t(z)], images, 1, 1,
                                            int(kw/2), int(kh/2), 1, 1);
            auto * original = ggml_cont(ctx, ggml_permute(ctx, convolved, 0, 1, 3, 2));
            part = part ? ggml_add(ctx, part, original) : original;
        }
        if (bias) {
            part = ggml_add(ctx, part, ggml_reshape_4d(ctx, bias, 1, 1, 1, cout));
        }
        sum = sum ? ggml_concat(ctx, sum, part, 2) : part;
    }
    return sum;
}

ggml_tensor * build_turbo_unpatchify(ggml_context * ctx, ggml_tensor * packed) {
    if (!ctx || !f32_contiguous(packed) || packed->ne[3] != 12 ||
            ggml_nelements(packed) > std::numeric_limits<int>::max()/int64_t(sizeof(float))) {
        return nullptr;
    }
    const int64_t w = packed->ne[0], h = packed->ne[1], t = packed->ne[2];
    auto plane = [&](int channel) {
        auto * v = ggml_view_3d(ctx, packed, w, h, t, packed->nb[1], packed->nb[2],
                                size_t(channel)*packed->nb[3]);
        return ggml_reshape_4d(ctx, v, 1, w, h, t);
    };
    ggml_tensor * result = nullptr;
    for (int c = 0; c < 3; ++c) {
        // Interleave dx first, then dy. The patch channel order is dx-major,
        // not the conventional dy-major pixel_shuffle.
        auto * y0 = ggml_reshape_4d(ctx,
                ggml_concat(ctx, plane(4*c), plane(4*c+2), 0), 2*w, 1, h, t);
        auto * y1 = ggml_reshape_4d(ctx,
                ggml_concat(ctx, plane(4*c+1), plane(4*c+3), 0), 2*w, 1, h, t);
        auto * rgb = ggml_reshape_4d(ctx, ggml_concat(ctx, y0, y1, 1), 2*w, 2*h, t, 1);
        result = result ? ggml_concat(ctx, result, rgb, 3) : rgb;
    }
    return result;
}

bool turbo_rgb8(const float * src, size_t src_elements, int64_t w, int64_t h,
        int64_t t, uint8_t * dst, size_t dst_bytes) {
    if (!src || !dst || w <= 0 || h <= 0 || t <= 0) { return false; }
    constexpr auto limit = std::numeric_limits<size_t>::max();
    if (uint64_t(w) > limit || uint64_t(h) > limit || uint64_t(t) > limit ||
            size_t(w) > limit/size_t(h) || size_t(w)*size_t(h) > limit/size_t(t) ||
            size_t(w)*size_t(h)*size_t(t) > limit/3) { return false; }
    const size_t pixels = size_t(w)*size_t(h)*size_t(t);
    if (src_elements != 3*pixels || dst_bytes != 3*pixels) { return false; }
    for (size_t pixel = 0; pixel < pixels; ++pixel) {
        for (size_t c = 0; c < 3; ++c) {
            const float v = src[c*pixels+pixel];
            if (!std::isfinite(v)) { return false; }
            dst[3*pixel+c] = static_cast<uint8_t>(255.0f*std::clamp(0.5f*v+0.5f, 0.0f, 1.0f));
        }
    }
    return true;
}

} // namespace llama_magi2
