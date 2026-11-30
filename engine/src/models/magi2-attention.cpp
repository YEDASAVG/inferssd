#include "magi2-attention.h"

#include "ggml.h"

#include <cmath>
#include <limits>
#include <vector>

namespace {
bool fp_input(const ggml_tensor * t) {
    return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16) &&
           t->nb[0] == ggml_type_size(t->type);
}

ggml_tensor * cast(ggml_context * ctx, ggml_tensor * src, ggml_type type) {
    return src->type == type ? src : ggml_cast(ctx, src, type);
}

ggml_tensor * rotary(ggml_context * ctx, ggml_tensor * x, ggml_tensor * sin, ggml_tensor * cos) {
    x = cast(ctx, x, GGML_TYPE_F32);
    const int64_t f = sin->ne[0], h = x->ne[1], n = x->ne[2];
    sin = ggml_reshape_3d(ctx, sin, f, 1, n);
    cos = ggml_reshape_3d(ctx, cos, f, 1, n);
    auto split = [&](int64_t offset, int64_t width) {
        return ggml_view_3d(ctx, x, width, h, n, x->nb[1], x->nb[2], offset*x->nb[0]);
    };
    // Noninterleaved halves cover all three axes together; the tail is untouched.
    auto * a = ggml_cont(ctx, split(0, f));
    auto * b = ggml_cont(ctx, split(f, f));
    auto * lo = ggml_sub(ctx, ggml_mul(ctx, a, cos), ggml_mul(ctx, b, sin));
    auto * hi = ggml_add(ctx, ggml_mul(ctx, b, cos), ggml_mul(ctx, a, sin));
    return ggml_concat(ctx, ggml_concat(ctx, lo, hi, 0), split(2*f, x->ne[0] - 2*f), 0);
}
} // namespace

bool llama_magi2_prepare_rotary(int64_t d, int64_t n, const float * coords, float * sin, float * cos, const float * checkpoint_bands) {
    if (!coords || !sin || !cos || d < 8 || d % 8 || n < 1 ||
            n > std::numeric_limits<int64_t>::max()/9 || n > std::numeric_limits<int64_t>::max()/d) {
        return false;
    }
    const int64_t f = d/8;
    std::vector<float> bands(f);
    for (int64_t j = 0; j < f; ++j) {
        bands[j] = checkpoint_bands ? checkpoint_bands[j] : 1.0f/std::pow(10000.0f, float(j)/float(f));
        if (!std::isfinite(bands[j])) { return false; }
    }
    for (int64_t row = 0; row < n; ++row) {
        for (int a = 0; a < 3; ++a) {
            const float p = coords[9*row+a], size = coords[9*row+3+a], ref = coords[9*row+6+a];
            if (!std::isfinite(p) || !std::isfinite(size) || !std::isfinite(ref) ||
                    size < 1.0f || ref < 1.0f || (size == 1.0f && ref != 1.0f)) {
                return false;
            }
            const float scale = size == 1.0f ? 1.0f : (ref-1.0f)/(size-1.0f);
            const float pos = (p - (a == 0 ? 0.0f : (size-1.0f)/2.0f))*scale;
            if (!std::isfinite(pos)) {
                return false;
            }
            for (int64_t j = 0; j < f; ++j) {
                const float t = pos*bands[j];
                const auto i = (3*row+a)*f+j;
                sin[i] = std::sin(t);
                cos[i] = std::cos(t);
            }
        }
    }
    return true;
}

ggml_tensor * llama_magi2_build_attention(
        ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * gate, ggml_tensor * sinks, ggml_tensor * sin, ggml_tensor * cos,
        const int64_t * offsets, int64_t samples) {
    if (!ctx || !fp_input(q) || !fp_input(k) || !fp_input(v) || !fp_input(gate) ||
            !sinks || !sin || !cos || !offsets || samples < 1) {
        return nullptr;
    }
    const int64_t d = q->ne[0], h = q->ne[1], n = q->ne[2], hk = k->ne[1];
    if (d < 8 || d % 8 || h < 1 || hk < 1 || h % hk ||
            h > std::numeric_limits<int64_t>::max()/d ||
            n < 1 || samples > n || offsets[0] != 0 || offsets[samples] != n ||
            q->ne[3] != 1 || k->ne[3] != 1 || k->ne[0] != d || k->ne[2] != n ||
            !ggml_are_same_shape(k, v) ||
            gate->ne[0] != 1 || gate->ne[1] != h || gate->ne[2] != n || gate->ne[3] != 1 ||
            sinks->type != GGML_TYPE_F32 || sinks->ne[0] != h || ggml_nelements(sinks) != h ||
            !ggml_is_contiguous(sinks) ||
            sin->type != GGML_TYPE_F32 || cos->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(sin) || !ggml_is_contiguous(cos) ||
            sin->ne[0] != 3*(d/8) || sin->ne[1] != n || sin->ne[2] != 1 || sin->ne[3] != 1 ||
            !ggml_are_same_shape(sin, cos)) {
        return nullptr;
    }
    for (int64_t i = 0; i < samples; ++i) {
        if (offsets[i+1] <= offsets[i] || offsets[i+1] > n) {
            return nullptr;
        }
    }

    auto round_bf16 = [&](ggml_tensor * t) { return cast(ctx, cast(ctx, t, GGML_TYPE_BF16), GGML_TYPE_F32); };
    // Metal/CPU FlashAttention accept a F32 query. Round to the official BF16
    // boundary before passing it, while K/V stay BF16.
    q = round_bf16(rotary(ctx, q, sin, cos));
    k = cast(ctx, rotary(ctx, k, sin, cos), GGML_TYPE_BF16);
    v = cast(ctx, v, GGML_TYPE_BF16);
    const float scale = 1.0f/std::sqrt(float(d));
    ggml_tensor * all = nullptr;
    for (int64_t i = 0; i < samples; ++i) {
        const int64_t start = offsets[i], count = offsets[i+1] - start;
        auto select = [&](ggml_tensor * t) {
            if (samples > 1) {
                t = ggml_view_3d(ctx, t, t->ne[0], t->ne[1], count, t->nb[1], t->nb[2], start*t->nb[2]);
            }
            return ggml_permute(ctx, t, 0, 2, 1, 3);
        };
        // One bidirectional block per sample: no quadratic dense mask or scores.
        auto * a = ggml_flash_attn_ext(ctx, select(q), select(k), select(v), nullptr, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(a, sinks);
        ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
        ggml_format_name(a, "magi2.phase.flash.%lld", static_cast<long long>(i));
        all = all ? ggml_concat(ctx, all, a, 2) : a;
    }
    auto * g = round_bf16(ggml_sigmoid(ctx, cast(ctx, gate, GGML_TYPE_F32)));
    auto * x = ggml_mul(ctx, round_bf16(all), g);
    return cast(ctx, ggml_reshape_2d(ctx, x, d*h, n), GGML_TYPE_BF16);
}
