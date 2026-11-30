#pragma once

#include "ggml.h"

#include <arm_neon.h>
#include <cstdint>
#include <cstring>

namespace ssd::cpu_prefill_bf16 {

inline float32x4_t to_f32(uint16x4_t value) {
    return vreinterpretq_f32_u32(vshll_n_u16(value, 16));
}

inline float64x2_t append_features(float64x2_t sum, float32x4_t first, float32x4_t second) {
    const float32x4_t low = vzip1q_f32(first, second);
    const float32x4_t high = vzip2q_f32(first, second);
    sum = vaddq_f64(sum, vcvt_f64_f32(vget_low_f32(low)));
    sum = vaddq_f64(sum, vcvt_high_f64_f32(low));
    sum = vaddq_f64(sum, vcvt_f64_f32(vget_low_f32(high)));
    return vaddq_f64(sum, vcvt_high_f64_f32(high));
}

inline uint16x8_t load_bf16(const void * values) {
    static_assert(sizeof(ggml_bf16_t)==sizeof(uint16_t));
    uint16x8_t result;
    std::memcpy(&result, values, sizeof(result));
    return result;
}

inline bool within_bf16_guard(const void * values, size_t count) {
    const auto * bytes = static_cast<const char *>(values);
    uint16x8_t magnitude = vdupq_n_u16(0);
    const uint16x8_t mask = vdupq_n_u16(0x7fff);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        magnitude = vmaxq_u16(magnitude, vandq_u16(load_bf16(bytes + i * sizeof(ggml_bf16_t)), mask));
    }
    if (vmaxvq_u16(magnitude) > 0x5f00) { return false; }
    for (; i < count; ++i) {
        uint16_t value;
        std::memcpy(&value, bytes + i * sizeof(ggml_bf16_t), sizeof(value));
        if ((value & 0x7fff) > 0x5f00) { return false; }
    }
    return true;
}

// The fixed original geometry has dimensions divisible by eight. The
// caller has checked that all five packed operands fit the BF16 bound.
inline void dot_neon_quad_bounded(int n, float * out, const ggml_bf16_t * weights,
        const ggml_bf16_t * first, const ggml_bf16_t * second,
        const ggml_bf16_t * third, const ggml_bf16_t * fourth) {
    float64x2_t sum01 = vdupq_n_f64(0.0);
    float64x2_t sum23 = vdupq_n_f64(0.0);
    for (int i = 0; i < n; i += 8) {
        const uint16x8_t x = load_bf16(weights + i);
        const uint16x8_t y0 = load_bf16(first + i);
        const uint16x8_t y1 = load_bf16(second + i);
        const uint16x8_t y2 = load_bf16(third + i);
        const uint16x8_t y3 = load_bf16(fourth + i);
        const float32x4_t xl = to_f32(vget_low_u16(x));
        const float32x4_t xh = to_f32(vget_high_u16(x));
        sum01 = append_features(sum01, vmulq_f32(xl, to_f32(vget_low_u16(y0))),
                                        vmulq_f32(xl, to_f32(vget_low_u16(y1))));
        sum23 = append_features(sum23, vmulq_f32(xl, to_f32(vget_low_u16(y2))),
                                        vmulq_f32(xl, to_f32(vget_low_u16(y3))));
        sum01 = append_features(sum01, vmulq_f32(xh, to_f32(vget_high_u16(y0))),
                                        vmulq_f32(xh, to_f32(vget_high_u16(y1))));
        sum23 = append_features(sum23, vmulq_f32(xh, to_f32(vget_high_u16(y2))),
                                        vmulq_f32(xh, to_f32(vget_high_u16(y3))));
    }
    vst1q_f32(out, vcombine_f32(vcvt_f32_f64(sum01), vcvt_f32_f64(sum23)));
}

inline bool dot_neon_pair(int n, float * out, const ggml_bf16_t * weights,
                          const ggml_bf16_t * first, const ggml_bf16_t * second) {
    if (n != 256 && n != 1280) { return false; }
    float64x2_t sum = vdupq_n_f64(0.0);
    uint16x8_t magnitude = vdupq_n_u16(0);
    const uint16x8_t mask = vdupq_n_u16(0x7fff);
    for (int i = 0; i < n; i += 8) {
        const uint16x8_t x = load_bf16(weights + i);
        const uint16x8_t y0 = load_bf16(first + i);
        const uint16x8_t y1 = load_bf16(second + i);
        magnitude = vmaxq_u16(magnitude, vmaxq_u16(vandq_u16(x, mask),
            vmaxq_u16(vandq_u16(y0, mask), vandq_u16(y1, mask))));
        const float32x4_t xl = to_f32(vget_low_u16(x));
        const float32x4_t xh = to_f32(vget_high_u16(x));
        sum = append_features(sum, vmulq_f32(xl, to_f32(vget_low_u16(y0))),
                             vmulq_f32(xl, to_f32(vget_low_u16(y1))));
        sum = append_features(sum, vmulq_f32(xh, to_f32(vget_high_u16(y0))),
                             vmulq_f32(xh, to_f32(vget_high_u16(y1))));
    }
    // Both BF16 operands stay at or below 2^63 on the fast path, so
    // each float product and the complete double accumulation stay finite.
    if (vmaxvq_u16(magnitude) > 0x5f00) { return false; }
    vst1_f32(out, vcvt_f32_f64(sum));
    return true;
}

} // namespace ssd::cpu_prefill_bf16
