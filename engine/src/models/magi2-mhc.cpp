#include "magi2-mhc.h"
#include "magi2-dense.h"

#include "ggml.h"

#include <cmath>
#include <limits>

namespace {
constexpr float sk_epsilon = 1e-12f;
constexpr int sk_iters = 20;

bool f32_matrix(const ggml_tensor * t, int64_t w, int64_t h) {
    return t && t->type == GGML_TYPE_F32 && t->ne[0] == w && t->ne[1] == h &&
           t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
}

bool state_matrix(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_BF16 && ggml_is_contiguous(t) &&
           t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] == 1 && t->ne[3] == 1;
}

ggml_tensor * f32(ggml_context * ctx, ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx, t, GGML_TYPE_F32);
}

ggml_tensor * packed_transpose(ggml_context * ctx, ggml_tensor * t) {
    return ggml_cont(ctx, ggml_transpose(ctx, t));
}

ggml_tensor * state_transpose(ggml_context * ctx, ggml_tensor * residual, int64_t s) {
    // Preserve BF16 in the transpose. Q/V and dense projection paths already
    // use the same native matmul. Keep the F32 working copy at its output only.
    return packed_transpose(ctx, ggml_reshape_3d(ctx, residual, residual->ne[0]/s, s, residual->ne[1]));
}

ggml_tensor * sinkhorn(ggml_context * ctx, ggml_tensor * logit, int64_t s, int64_t rows) {
    auto * idx = ggml_reshape_2d(ctx, ggml_argmax(ctx, logit), 1, rows);
    auto * ymax = ggml_get_rows(ctx, ggml_reshape_3d(ctx, logit, 1, s*s, rows), idx);
    auto * m = ggml_exp(ctx, ggml_sub(ctx, logit, ggml_reshape_2d(ctx, ymax, 1, rows)));
    m = ggml_reshape_3d(ctx, m, s, s, rows);
    auto normalize = [&](ggml_tensor * x) {
        auto * sum = ggml_scale_bias(ctx, ggml_sum_rows(ctx, x), 1.0f, sk_epsilon);
        return ggml_div(ctx, x, sum);
    };
    for (int i = 0; i < sk_iters; ++i) {
        // Checkpoint ordering is [input stream,output stream]. First normalize
        // each column (same input), then each row (same output).
        m = normalize(packed_transpose(ctx, m));
        m = normalize(packed_transpose(ctx, m));
    }
    return ggml_cast(ctx, m, GGML_TYPE_BF16);
}
} // namespace

llama_magi2_mhc_stage llama_magi2_mhc_prepare(
        ggml_context * ctx, ggml_tensor * residual, const llama_magi2_mhc_weights & w,
        const std::array<int64_t, 3> & counts, int64_t s, bool fused_pre) {
    // Current preview fixes this at four streams. Keep shape validation close
    // to the graph, since incorrect mHC weights silently alter every layer.
    constexpr int64_t limit = std::numeric_limits<int32_t>::max();
    if (!ctx || !state_matrix(residual) || s != 4 || residual->ne[0] % s ||
            residual->ne[0] > limit || residual->ne[1] > limit ||
            (w.modalities != 1 && w.modalities != 3)) {
        return {};
    }
    const int64_t m = w.modalities, width = residual->ne[0], rows = residual->ne[1];
    const int64_t p = 2*s+s*s;
    if (!f32_matrix(w.norm, width*m, 1) || !f32_matrix(w.phi, p, width) ||
            !f32_matrix(w.alpha_pre, 1, 1) || !f32_matrix(w.alpha_post, 1, 1) ||
            !f32_matrix(w.alpha_res, 1, 1) || !f32_matrix(w.bias_pre, s, 1) ||
            !f32_matrix(w.bias_post, s, 1) || !f32_matrix(w.bias_res, s, s)) {
        return {};
    }
    if (m == 3) {
        int64_t remain = rows;
        for (int64_t n : counts) {
            if (n < 0 || n > remain) {
                return {};
            }
            remain -= n;
        }
        if (remain != 0) {
            return {};
        }
    }

    auto * phi = packed_transpose(ctx, w.phi);
    // The shared hyper-connection reduction uses F32. Convert the exact BF16
    // values once and reuse that view for the existing modality RMS transforms.
    auto * normalized_source = fused_pre ? f32(ctx, residual) : residual;
    ggml_tensor * fused = nullptr;
    int64_t at = 0;
    for (int64_t g = 0; g < m; ++g) {
        const int64_t n = m == 1 ? rows : counts[g];
        if (!n) {
            continue;
        }
        auto * x = m == 1 ? normalized_source :
            ggml_view_2d(ctx, normalized_source, width, n, normalized_source->nb[1], at*normalized_source->nb[1]);
        auto * norm = m == 1 ? w.norm : ggml_view_1d(ctx, w.norm, width, g*width*w.norm->nb[0]);
        auto * g_fused = ggml_mul_mat(ctx, phi, llama_magi2_build_norm(ctx, x, norm));
        ggml_mul_mat_set_prec(g_fused, GGML_PREC_F32);
        fused = fused ? ggml_concat(ctx, fused, g_fused, 1) : g_fused;
        at += n;
    }

    const float scale = 1.0f/std::sqrt(float(width));
    auto affine = [&](int64_t from, int64_t len, ggml_tensor * alpha, ggml_tensor * bias) {
        auto * slice = ggml_view_2d(ctx, fused, len, rows, fused->nb[1], from*fused->nb[0]);
        return ggml_add(ctx, ggml_mul(ctx, slice, ggml_scale(ctx, alpha, scale)), bias);
    };
    auto * pre = ggml_cast(ctx, ggml_sigmoid(ctx, affine(0, s, w.alpha_pre, w.bias_pre)), GGML_TYPE_BF16);
    auto * post = ggml_cast(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, affine(s, s, w.alpha_post, w.bias_post)), 2.0f),
            GGML_TYPE_BF16);
    auto * mix = sinkhorn(ctx, affine(2*s, s*s, w.alpha_res, ggml_reshape_1d(ctx, w.bias_res, s*s)), s, rows);

    ggml_set_name(pre, "magi2.phase.mhc_pre_coefficients");
    // Reuse the exact native DeepSeek/Qwen four-stream weighted reduction
    // without materializing a BF16 state transpose and dispatching a tiny
    // four-wide GEMM for each row. MAGI coefficients and BF16 result rounding
    // remain unchanged; the different model's Sinkhorn is not used.
    auto * weighted = fused_pre
        ? ggml_dsv4_hc_pre(ctx, ggml_reshape_3d(ctx, normalized_source, width/s, s, rows), f32(ctx, pre))
        : ggml_mul_mat(ctx, state_transpose(ctx, residual, s), f32(ctx, ggml_reshape_3d(ctx, pre, s, 1, rows)));
    auto * input = ggml_cast(ctx, ggml_reshape_2d(ctx, weighted, width/s, rows), GGML_TYPE_BF16);
    return {input, post, mix};
}

ggml_tensor * llama_magi2_mhc_finish(
        ggml_context * ctx, ggml_tensor * residual, ggml_tensor * out, const llama_magi2_mhc_stage & stage) {
    if (!ctx || !state_matrix(residual) || !state_matrix(out) || !stage.post || !stage.mix ||
            stage.post->type != GGML_TYPE_BF16 || stage.mix->type != GGML_TYPE_BF16 ||
            !ggml_is_contiguous(stage.post) || !ggml_is_contiguous(stage.mix)) {
        return nullptr;
    }
    const int64_t h = out->ne[0], rows = out->ne[1], s = stage.post->ne[0];
    if (s != 4 || h > std::numeric_limits<int64_t>::max()/s || residual->ne[0] != h*s ||
            residual->ne[1] != rows || stage.post->ne[1] != rows ||
            stage.post->ne[2] != 1 || stage.post->ne[3] != 1 ||
            stage.mix->ne[0] != s || stage.mix->ne[1] != s ||
            stage.mix->ne[2] != rows || stage.mix->ne[3] != 1) {
        return nullptr;
    }

    auto * blended = ggml_mul_mat(ctx, state_transpose(ctx, residual, s), f32(ctx, stage.mix));
    auto * block_mix = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, out, 1, h, rows),
            f32(ctx, ggml_reshape_3d(ctx, stage.post, 1, s, rows)));
    auto * next = ggml_add_inplace(ctx, blended, block_mix);
    return ggml_cast(ctx, ggml_reshape_2d(ctx, next, h*s, rows), GGML_TYPE_BF16);
}
