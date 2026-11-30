#include "magi2-dense.h"
#include "magi2-attention.h"

#include "ggml.h"

#include <limits>

namespace {
constexpr float norm_eps = 1e-6f;

bool matrix(const ggml_tensor * t, ggml_type type, int64_t w, int64_t n) {
    return t && t->type == type && t->ne[0] == w && t->ne[1] == n && t->ne[2] == 1 &&
           t->ne[3] == 1 && ggml_is_contiguous(t);
}

bool groups_fit(int64_t m, int64_t rows, const std::array<int64_t, 3> & counts) {
    if (m == 1) {
        return true;
    }
    if (m != 3) {
        return false;
    }
    for (int64_t c : counts) {
        if (c < 0 || c > rows) {
            return false;
        }
        rows -= c;
    }
    return rows == 0;
}

bool layout_ok(const ggml_tensor * input, int64_t m, const std::array<int64_t,3> & counts) {
    return input && input->ne[0] > 0 && input->ne[0] <= std::numeric_limits<int32_t>::max() &&
           input->ne[1] > 0 && input->ne[1] <= std::numeric_limits<int32_t>::max() &&
           (input->type == GGML_TYPE_BF16 || input->type == GGML_TYPE_F32) &&
           matrix(input, input->type, input->ne[0], input->ne[1]) && groups_fit(m, input->ne[1], counts);
}

ggml_tensor * as(ggml_context * ctx, ggml_tensor * t, ggml_type type) {
    return t->type == type ? t : ggml_cast(ctx, t, type);
}

ggml_tensor * round_bf(ggml_context * ctx, ggml_tensor * t) {
    return as(ctx, as(ctx, t, GGML_TYPE_BF16), GGML_TYPE_F32);
}

ggml_tensor * cols(ggml_context * ctx, ggml_tensor * t, int64_t off, int64_t n) {
    return off == 0 && n == t->ne[1] ? t : ggml_view_2d(ctx, t, t->ne[0], n, t->nb[1], off*t->nb[1]);
}

ggml_tensor * norm_piece(ggml_context * ctx, ggml_tensor * t, int64_t i, int64_t w) {
    return i == 0 && w == t->ne[0] ? t : ggml_view_1d(ctx, t, w, i*w*t->nb[0]);
}

ggml_tensor * join_rows(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    return a ? ggml_concat(ctx, a, b, 1) : b;
}

ggml_tensor * proj(ggml_context * ctx, ggml_tensor * packed_w, int64_t m, int64_t width, ggml_tensor * x) {
    // Keep the kernel-compatible F32 activation carrier, but preserve the
    // reference's BF16 inputs and result boundaries before the next op.
    return ggml_mul_mat(ctx, cols(ctx, packed_w, m*width, width), as(ctx, x, GGML_TYPE_F32));
}

ggml_tensor * gather(ggml_context * ctx, ggml_tensor * t, ggml_tensor * ids) {
    return ids ? ggml_get_rows(ctx, as(ctx, t, GGML_TYPE_F32), ids) : t;
}
} // namespace

bool llama_magi2_prepare_row_order(int64_t n, const int32_t * modality, int32_t * g2o, int32_t * o2g,
        std::array<int64_t, 3> & counts) {
    if (n < 1 || n > std::numeric_limits<int32_t>::max() || !modality || !g2o || !o2g) {
        return false;
    }
    counts = {};
    for (int64_t i = 0; i < n; ++i) {
        const int32_t m = modality[i];
        if (m < 0 || m > 3) {
            return false;
        }
        ++counts[m == 3 ? 2 : m];
    }
    std::array<int64_t, 3> pos{0, counts[0], counts[0]+counts[1]};
    for (int64_t i = 0; i < n; ++i) {
        const int32_t m = modality[i];
        const int64_t j = pos[m == 3 ? 2 : m]++;
        g2o[j] = static_cast<int32_t>(i);
        o2g[i] = static_cast<int32_t>(j);
    }
    return true;
}

ggml_tensor * llama_magi2_build_norm(ggml_context * ctx, ggml_tensor * input, ggml_tensor * w) {
    if (!ctx || !input || !matrix(w, GGML_TYPE_F32, input->ne[0], 1)) {
        return nullptr;
    }
    auto * n = ggml_rms_norm(ctx, as(ctx, input, GGML_TYPE_F32), norm_eps);
    return ggml_mul(ctx, n, ggml_scale_bias(ctx, w, 1.0f, 1.0f));
}

ggml_tensor * llama_magi2_build_attention_layer(
        ggml_context * ctx, ggml_tensor * input, const llama_magi2_attention_weights & w,
        const llama_magi2_row_order & order, int64_t d, int64_t hq, int64_t hk,
        ggml_tensor * sin, ggml_tensor * cos, const int64_t * offsets, int64_t samples) {
    constexpr int64_t limit = std::numeric_limits<int32_t>::max();
    if (!ctx || !layout_ok(input, w.modalities, order.counts) ||
            d < 8 || d % 8 || d > limit || hq < 1 || hk < 1 || hq > limit || hk > limit || hq % hk) {
        return nullptr;
    }
    const int64_t m = w.modalities, h = input->ne[0], n = input->ne[1];
    // Restrict the complete projection width before multiplying by modality count.
    if (hq + 2*hk > limit/d || (order.grouped_to_original == nullptr) != (order.original_to_grouped == nullptr)) {
        return nullptr;
    }
    const int64_t qd = hq*d, kd = hk*d, p = qd + 2*kd;
    if (!matrix(w.pre_norm, GGML_TYPE_F32, m*h, 1) || !matrix(w.q_norm, GGML_TYPE_F32, m*d, 1) ||
            !matrix(w.k_norm, GGML_TYPE_F32, m*d, 1) || !matrix(w.qkv, GGML_TYPE_BF16, h, m*p) ||
            !matrix(w.gate, GGML_TYPE_BF16, h, m*hq) || !matrix(w.out, GGML_TYPE_BF16, qd, m*h) ||
            (order.grouped_to_original && (!matrix(order.grouped_to_original, GGML_TYPE_I32, n, 1) ||
                         !matrix(order.original_to_grouped, GGML_TYPE_I32, n, 1)))) {
        return nullptr;
    }

    ggml_tensor * packed_qkv = nullptr;
    ggml_tensor * packed_gate = nullptr;
    int64_t start = 0;
    for (int64_t g = 0; g < m; ++g) {
        const int64_t count = m == 1 ? n : order.counts[g];
        if (!count) {
            continue;
        }
        auto * x = cols(ctx, input, start, count);
        auto * ne = norm_piece(ctx, w.pre_norm, g, h);
        x = round_bf(ctx, llama_magi2_build_norm(ctx, x, ne));

        auto * qkv = round_bf(ctx, proj(ctx, w.qkv, g, p, x));
        auto project_slice = [&](int64_t offset, int64_t heads) {
            return ggml_view_3d(ctx, qkv, d, heads, count, d*qkv->nb[0], qkv->nb[1], offset*qkv->nb[0]);
        };
        auto * q = llama_magi2_build_norm(ctx, project_slice(0, hq), norm_piece(ctx, w.q_norm, g, d));
        auto * k = llama_magi2_build_norm(ctx, project_slice(qd, hk), norm_piece(ctx, w.k_norm, g, d));
        auto * v = ggml_cont(ctx, project_slice(qd+kd, hk));
        auto * qk = ggml_concat(ctx, ggml_reshape_2d(ctx, q, qd, count), ggml_reshape_2d(ctx, k, kd, count), 0);
        auto * qkv_norm = ggml_concat(ctx, qk, ggml_reshape_2d(ctx, v, kd, count), 0);
        packed_qkv = join_rows(ctx, packed_qkv, qkv_norm);
        packed_gate = join_rows(ctx, packed_gate, round_bf(ctx, proj(ctx, w.gate, g, hq, x)));
        start += count;
    }
    auto * original_qkv = gather(ctx, packed_qkv, order.original_to_grouped);
    ggml_set_name(original_qkv, "magi2.phase.qkv");
    auto qkv_view = [&](int64_t offset, int64_t heads) {
        return ggml_view_3d(ctx, original_qkv, d, heads, n, d*original_qkv->nb[0],
                original_qkv->nb[1], offset*original_qkv->nb[0]);
    };
    auto * gate = ggml_reshape_3d(ctx, gather(ctx, packed_gate, order.original_to_grouped), 1, hq, n);
    auto * y = llama_magi2_build_attention(ctx, qkv_view(0, hq), qkv_view(qd, hk), qkv_view(qd+kd, hk),
            gate, w.sinks, sin, cos, offsets, samples);
    if (!y) {
        return nullptr;
    }
    y = gather(ctx, y, order.grouped_to_original);
    ggml_tensor * output = nullptr;
    start = 0;
    for (int64_t g = 0; g < m; ++g) {
        const int64_t count = m == 1 ? n : order.counts[g];
        if (count) {
            output = join_rows(ctx, output, proj(ctx, w.out, g, h, cols(ctx, y, start, count)));
            start += count;
        }
    }
    return as(ctx, output, GGML_TYPE_BF16);
}

ggml_tensor * llama_magi2_build_dense_ffn(ggml_context * ctx, ggml_tensor * input,
        const llama_magi2_dense_weights & w, const std::array<int64_t, 3> & counts) {
    if (!ctx || !layout_ok(input, w.modalities, counts) || !w.down) {
        return nullptr;
    }
    const int64_t m = w.modalities, h = input->ne[0], n = input->ne[1], f = w.down->ne[0];
    if (f < 1 || f > std::numeric_limits<int32_t>::max() ||
            !matrix(w.pre_norm, GGML_TYPE_F32, m*h, 1) || !matrix(w.up_gate, GGML_TYPE_BF16, h, 2*m*f) ||
            !matrix(w.down, GGML_TYPE_BF16, f, m*h)) {
        return nullptr;
    }
    ggml_tensor * output = nullptr;
    int64_t start = 0;
    for (int64_t g = 0; g < m; ++g) {
        const int64_t count = m == 1 ? n : counts[g];
        if (!count) {
            continue;
        }
        auto * ne = norm_piece(ctx, w.pre_norm, g, h);
        auto * x = round_bf(ctx, llama_magi2_build_norm(ctx, cols(ctx, input, start, count), ne));
        auto * up = round_bf(ctx, proj(ctx, w.up_gate, g, 2*f, x));
        auto part = [&](int64_t shift) {
            return ggml_cont_2d(ctx, ggml_view_3d(ctx, up, 1, f, count, 2*up->nb[0],
                    up->nb[1], shift*up->nb[0]), f, count);
        };
        auto * activated = round_bf(ctx, ggml_swiglu_oai(ctx, part(0), part(1), 1.702f, 7.0f));
        output = join_rows(ctx, output, proj(ctx, w.down, g, h, activated));
        start += count;
    }
    return as(ctx, output, GGML_TYPE_BF16);
}
