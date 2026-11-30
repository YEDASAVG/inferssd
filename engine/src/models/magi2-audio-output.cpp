// SPDX-License-Identifier: Apache-2.0
#include "magi2-audio-output.h"

#include "ggml.h"

#include <algorithm>
#include <limits>

namespace {
// GGML permute metadata on the native baseline uses int byte strides.
constexpr int64_t element_limit = std::numeric_limits<int>::max()/int64_t(sizeof(float));

bool f32_contiguous(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0 &&
           ggml_nelements(t) <= element_limit;
}

bool channel_values(const ggml_tensor * t, int64_t count) {
    return f32_contiguous(t) && ggml_nelements(t) == count;
}

ggml_tensor * channel_row(ggml_context * ctx, ggml_tensor * t, int64_t count) {
    return ggml_reshape_2d(ctx, t, 1, count);
}
} // namespace

ggml_tensor * llama_magi2_build_audio_snake(ggml_context * ctx, ggml_tensor * x,
        ggml_tensor * alpha_log, ggml_tensor * beta_log) {
    if (!ctx || !f32_contiguous(x) || !ggml_is_matrix(x) ||
            !channel_values(alpha_log,x->ne[1]) || !channel_values(beta_log,x->ne[1])) {
        return nullptr;
    }
    const auto c = x->ne[1];
    auto * alpha = ggml_exp(ctx, channel_row(ctx, alpha_log, c));
    auto * beta = ggml_scale_bias(ctx, ggml_exp(ctx, channel_row(ctx, beta_log, c)), 1.0f, 1e-9f);
    return ggml_add(ctx, x,
            ggml_div(ctx, ggml_sqr(ctx, ggml_sin(ctx, ggml_mul(ctx, x, alpha))), beta));
}

ggml_tensor * llama_magi2_build_audio_weight_norm(ggml_context * ctx, ggml_tensor * v,
        ggml_tensor * g) {
    if (!ctx || !f32_contiguous(v) || v->ne[3] != 1 ||
            !channel_values(g, v->ne[2])) {
        return nullptr;
    }
    // Torch dim=0 is GGML's outer (slowest) axis in the reversed shape.
    auto * flat = ggml_reshape_2d(ctx, v, v->ne[0]*v->ne[1], v->ne[2]);
    auto * norm = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, flat)));
    auto * weight = ggml_mul(ctx, ggml_div(ctx, flat, norm), channel_row(ctx, g, v->ne[2]));
    return ggml_reshape_3d(ctx, weight, v->ne[0], v->ne[1], v->ne[2]);
}

ggml_tensor * llama_magi2_build_audio_upsample(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha_log,
        ggml_tensor * beta_log, ggml_tensor * v, ggml_tensor * g,
        ggml_tensor * bias, int stride) {
    if (!ctx || !f32_contiguous(x) || !f32_contiguous(v) ||
            !ggml_is_matrix(x) || v->ne[3] != 1 ||
            (stride != 2 && stride != 4 && stride != 8) ||
            v->ne[0] != 2*stride || v->ne[2] != x->ne[1]) {
        return nullptr;
    }
    const int64_t length = x->ne[0], cin = x->ne[1], cout = v->ne[1], k = v->ne[0];
    if (!channel_values(bias, cout) || cout > element_limit/k ||
            length > element_limit/(k*cout)) {
        return nullptr;
    }
    auto * activated = llama_magi2_build_audio_snake(ctx,x,alpha_log,beta_log);
    auto * weight = llama_magi2_build_audio_weight_norm(ctx,v,g);
    if (!activated || !weight) { return nullptr; }

    // For every input frame the matmul generates the 2*s kernel phases
    // for every output channel simultaneously: [Cin,2*s*Cout] × [Cin,L].
    // Reshape/permute its result to phase-fast [2*s,L,Cout].
    auto * a = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx,weight,k*cout,cin)));
    auto * b = ggml_cont(ctx, ggml_transpose(ctx, activated));
    auto * phases = ggml_cont(ctx, ggml_permute(ctx,
            ggml_reshape_3d(ctx, ggml_mul_mat(ctx,a,b), k,cout,length), 0,2,1,3));

    // K=2*s: only two neighboring input frames overlap. Raw output block
    // j contains the low s phases from frame j and the high s from frame
    // j-1. At each boundary only one frame contributes. Concatenate the
    // materialized [s,L+1,Cout] blocks with phase as the innermost dimension.
    const auto slice = [&](int64_t phase, int64_t begin, int64_t count) {
        return ggml_cont(ctx, ggml_view_3d(ctx, phases, stride,count,cout,
                phases->nb[1], phases->nb[2],
                size_t(phase)*sizeof(float)+size_t(begin)*phases->nb[1]));
    };
    auto * raw = slice(0,0,1);
    if (length > 1) {
        auto * middle = ggml_add(ctx, slice(0,1,length-1), slice(stride,0,length-1));
        raw = ggml_concat(ctx,raw,middle,1);
    }
    raw = ggml_concat(ctx,raw,slice(stride,length-1,1),1);
    raw = ggml_reshape_2d(ctx,raw,(length+1)*stride,cout);

    // Symmetric Torch padding s/2: remove s/2 from each end of the raw
    // phase-interleaved sequence before adding the learned bias.
    auto * crop = ggml_cont(ctx, ggml_view_2d(ctx, raw, length*stride, cout, raw->nb[1],
                                             size_t(stride/2)*sizeof(float)));
    return ggml_add(ctx, crop, channel_row(ctx, bias, cout));
}

ggml_tensor * llama_magi2_build_audio_conv(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, int dilation, int64_t time_tile) {
    if (!ctx || time_tile <= 0 || !f32_contiguous(x) || !f32_contiguous(weight) ||
            !ggml_is_matrix(x) || weight->ne[3] != 1 || weight->ne[1] != x->ne[1] ||
            weight->ne[0] % 2 != 1 ||
            (dilation != 1 && dilation != 3 && dilation != 9) ||
            weight->ne[0]/2 > std::numeric_limits<int>::max()/2/dilation) {
        return nullptr;
    }
    const int64_t k = weight->ne[0], cin = weight->ne[1], length = x->ne[0];
    const int64_t cout = weight->ne[2];
    if (k > element_limit/cin || cout > element_limit/length) { return nullptr; }
    const int padding = int(k/2)*dilation;
    const int64_t max_columns = element_limit/(k*cin);
    int64_t tile = std::min(time_tile,length);
    if (length > max_columns) {
        if (max_columns <= 2*int64_t(padding)) { return nullptr; }
        tile = std::min(tile, max_columns-2*int64_t(padding));
    }
    auto * matrix = ggml_reshape_2d(ctx,weight,k*cin,cout);
    ggml_tensor * result = nullptr;
    for (int64_t begin = 0; begin < length; begin += tile) {
        const int64_t keep = std::min(tile,length-begin);
        // Preserve the entire receptive field on both sides of interior
        // tiles. The native op's zero padding then applies only to true
        // sequence boundaries in the retained output.
        const int64_t left = std::max<int64_t>(0,begin-padding);
        const int64_t right = std::min(length,begin+keep+padding);
        const int64_t span = right-left;
        if (span > max_columns) { return nullptr; }
        auto * input = x;
        if (left != 0 || span != length) {
            input = ggml_cont(ctx,ggml_view_2d(ctx,x,span,cin,x->nb[1],
                                              size_t(left)*sizeof(float)));
        }
        auto * cols = ggml_im2col(ctx, weight, input, 1, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
        // Same orientation as ggml_conv_1d: [K*Cin,span] x [K*Cin,Cout].
        auto * y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, cols, k*cin, span), matrix);
        if (span != keep) {
            y = ggml_cont(ctx,ggml_view_2d(ctx,y,keep,cout,y->nb[1],
                                          size_t(begin-left)*sizeof(float)));
        }
        result = result ? ggml_concat(ctx,result,y,0) : y;
    }
    return result;
}

ggml_tensor * llama_magi2_build_audio_conv_bias(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * bias, int dilation, int64_t time_tile) {
    if (!ctx || !f32_contiguous(x) || !f32_contiguous(v) ||
            v->ne[1] != x->ne[1] || (bias && !channel_values(bias,v->ne[2]))) {
        return nullptr;
    }
    auto * weight = llama_magi2_build_audio_weight_norm(ctx,v,g);
    auto * y = llama_magi2_build_audio_conv(ctx,x,weight,dilation,time_tile);
    return y && bias ? ggml_add(ctx,y,channel_row(ctx,bias,v->ne[2])) : y;
}
