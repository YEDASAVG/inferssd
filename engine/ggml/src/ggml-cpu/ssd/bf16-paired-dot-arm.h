// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__APPLE__) && defined(__aarch64__) && !defined(__FAST_MATH__)
#define SSD_ORDERED_BF16_NEON_PAIR

#include <arm_neon.h>
#include <cstdint>
#include <cstring>

namespace ssd::cpu_prefill_bf16 {

inline bool ordered_math_mode() {
    uint64_t fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr) : : "memory");
    // Use the scalar dot under non-default rounding, denormal handling or
    // exception traps. Check on the worker that performs the arithmetic.
    constexpr uint64_t incompatible = (0x7ull << 22) | (1ull << 19) | (1ull << 15) | (0x1full << 8) | 3;
    return (fpcr & incompatible) == 0;
}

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
    uint16x8_t result;
    std::memcpy(&result, values, sizeof(result));
    return result;
}

// The scalar BF16 dot multiplies in FP32 and adds each product to a FP64
// accumulator in feature order. Keep that order in each of the two lanes.
inline bool dot_neon_pair(int n, float * out, const void * weights, const void * first, const void * second) {
    if (n != 256 && n != 1280) { return false; }
    float64x2_t sum = vdupq_n_f64(0.0);
    uint16x8_t magnitude = vdupq_n_u16(0);
    const uint16x8_t mask = vdupq_n_u16(0x7fff);
    for (int i = 0; i < n; i += 8) {
        const uint16x8_t x = load_bf16(static_cast<const char *>(weights) + i * sizeof(uint16_t));
        const uint16x8_t y0 = load_bf16(static_cast<const char *>(first) + i * sizeof(uint16_t));
        const uint16x8_t y1 = load_bf16(static_cast<const char *>(second) + i * sizeof(uint16_t));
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
#endif
