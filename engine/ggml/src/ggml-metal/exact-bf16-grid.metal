// SPDX-License-Identifier: Apache-2.0
// The harness concatenates exact-bf16-grid.h ahead of this source.
using namespace metal;
using namespace exact_bf16_grid;

struct Geometry {
    uint rows;
    uint columns;
};

kernel void exact_weight_spans(
        device const Word * weights [[buffer(0)]],
        device Span * spans [[buffer(1)]],
        constant Geometry & geometry [[buffer(2)]],
        uint row [[thread_position_in_grid]]) {
    if (row >= geometry.rows) {
        return;
    }
    Span span = empty();
    for (uint k = 0; k < features; ++k) {
        span = include(span, weights[k * geometry.rows + row]);
    }
    spans[row] = span;
}

kernel void exact_input_spans(
        device const Word * input [[buffer(0)]],
        device Span * spans [[buffer(1)]],
        constant Geometry & geometry [[buffer(2)]],
        uint column [[thread_position_in_grid]]) {
    if (column >= geometry.columns) {
        return;
    }
    Span span = empty();
    for (uint k = 0; k < features; ++k) {
        span = include(span, input[column * features + k]);
    }
    spans[column] = span;
}

kernel void exact_grid_upper(
        device const Word * weights [[buffer(0)]],
        device const Word * input [[buffer(1)]],
        device const Span * weight_spans [[buffer(2)]],
        device const Span * input_spans [[buffer(3)]],
        device uint * bits [[buffer(4)]],
        constant Geometry & geometry [[buffer(5)]],
        uint2 coordinate [[thread_position_in_grid]]) {
    const uint row = coordinate.x;
    const uint column = coordinate.y;
    if (row >= geometry.rows || column >= geometry.columns) {
        return;
    }
    const uint index = column * geometry.rows + row;
    // Preserve the CPU's unpaired final column and pair-wide fallback.
    if (column >= (geometry.columns & ~1u)) {
        bits[index] = fallback;
        return;
    }
    const Span w = weight_spans[row];
    const Span x = input_spans[column];
    if (!eligible(w, x) || !eligible(w, input_spans[column ^ 1])) {
        bits[index] = fallback;
        return;
    }
    if (w.last == 0 || x.last == 0) {
        bits[index] = 0;
        return;
    }
    const uint biased_first = w.first + x.first;
    I64 sum = 0;
    for (uint k = 0; k < features; ++k) {
        sum += product(weights[k * geometry.rows + row], input[column * features + k], biased_first);
    }
    bits[index] = round_fp32_bits(sum, int(biased_first) - 268);
}

kernel void exact_weight_digits(
        device const Word * weights [[buffer(0)]],
        device const Span * spans [[buffer(1)]],
        device half * digits [[buffer(2)]],
        constant Geometry & geometry [[buffer(3)]],
        uint2 point [[thread_position_in_grid]]) {
    if (point.x >= geometry.rows || point.y >= features) {
        return;
    }
    const uint area = geometry.rows * features;
    const uint index = point.y * geometry.rows + point.x;
    for (uint plane = 0; plane < max_digits; ++plane) {
        digits[plane * area + index] = half(digit(weights[index], spans[point.x], plane));
    }
}

kernel void exact_input_digits(
        device const Word * input [[buffer(0)]],
        device const Span * spans [[buffer(1)]],
        device half * digits [[buffer(2)]],
        constant Geometry & geometry [[buffer(3)]],
        uint2 point [[thread_position_in_grid]]) {
    const uint padded = (geometry.columns + 7) & ~7u;
    if (point.x >= features || point.y >= padded) {
        return;
    }
    const uint index = point.y * features + point.x;
    for (uint plane = 0; plane < max_digits; ++plane) {
        const int value = point.y >= geometry.columns ? 0 :
            digit(input[index], spans[point.y], plane);
        digits[plane * padded * features + index] = half(value);
    }
}

// One 32-lane SIMD group per 8x8 tile. Weight rows must be a multiple of
// eight. Input is padded by the digit kernel; only original results are stored.
kernel void exact_grid_upper_matrix(
        device const half * weights [[buffer(0)]],
        device const half * input [[buffer(1)]],
        device const Span * weight_spans [[buffer(2)]],
        device const Span * input_spans [[buffer(3)]],
        device uint * bits [[buffer(4)]],
        constant Geometry & geometry [[buffer(5)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint begin_row = 8 * tile.x;
    const uint begin_column = 8 * tile.y;
    const uint row = begin_row + lane % 8;
    const uint c0 = begin_column + lane / 8;
    const uint c1 = c0 + 4;
    const Span zero = empty();
    const Span w = weight_spans[row];
    const Span x0 = c0 < geometry.columns ? input_spans[c0] : zero;
    const Span x1 = c1 < geometry.columns ? input_spans[c1] : zero;
    const uint pair_limit = geometry.columns & ~1u;
    const bool use0 = c0 < pair_limit &&
        eligible(w, x0) && eligible(w, input_spans[c0 ^ 1]);
    const bool use1 = c1 < pair_limit &&
        eligible(w, x1) && eligible(w, input_spans[c1 ^ 1]);
    const uint w_planes = simd_max(digit_count(w));
    const uint x_planes = simd_max(max(digit_count(x0), digit_count(x1)));
    const uint weight_area = geometry.rows * features;
    const uint input_area = ((geometry.columns + 7) & ~7u) * features;
    threadgroup float partial[64];
    I64 total0 = 0;
    I64 total1 = 0;
    for (uint p = 0; p < w_planes; ++p) {
        for (uint q = 0; q < x_planes && p + q <= 5; ++q) {
            simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (uint k = 0; k < features; k += 8) {
                simdgroup_half8x8 a;
                simdgroup_half8x8 b;
                simdgroup_load(a, input + q * input_area + begin_column * features + k, features);
                simdgroup_load(b, weights + p * weight_area + k * geometry.rows + begin_row, geometry.rows);
                simdgroup_multiply_accumulate(sum, a, b, sum);
            }
            simdgroup_store(sum, partial, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Each exact float dot is bounded by 256 * 255 * 255 < 2^24.
            const I64 scale = I64(1) << (8 * (p + q));
            if (use0) {
                total0 += I64(int(partial[lane])) * scale;
            }
            if (use1) {
                total1 += I64(int(partial[lane + 32])) * scale;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (c0 < geometry.columns) {
        bits[c0 * geometry.rows + row] = use0 ?
            round_fp32_bits(total0, int(w.first + x0.first) - 268) : fallback;
    }
    if (c1 < geometry.columns) {
        bits[c1 * geometry.rows + row] = use1 ?
            round_fp32_bits(total1, int(w.first + x1.first) - 268) : fallback;
    }
}
