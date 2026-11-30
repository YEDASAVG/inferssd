// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bf16-paired-dot-arm.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>

namespace ssd::cpu_prefill_bf16 {

struct down_interval {
    float lower = 0, upper = 0;
};

inline bool ieee_nearest_mode() {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    // FZ, RMode, AH and FIZ. The latter two are reserved on early ARM64.
    return (fpcr & ((uint64_t(7) << 22) | 3u)) == 0;
}

inline bool cover_ordered_down_sum(float estimate, float absolute, down_interval & output) {
    if (!std::isfinite(estimate) || !std::isfinite(absolute)) { return false; }
    // The two paths use identical rounded FP32 products. The longest FP32
    // sum path is 160 lane contributions, one low/high join and the
    // horizontal tree. With u=2^-24, gamma_164 < 1.001*164*u. The measured
    // absolute sum itself has the same path error. The factor 9/8 times
    // 164*u leaves margin for that correction, the original 1280-term
    // FP64 accumulation (gamma < 2^-42), and rounding both interval endpoints.
    // The additive radius covers every potential FP32 underflow term.
    constexpr double scale = 164 * 0x1.2p-24;
    constexpr double underflow = 4096 * 0x1p-149;
    const double radius = double(absolute) * scale + underflow;
    output.lower = float(double(estimate) - radius);
    output.upper = float(double(estimate) + radius);
    return std::isfinite(output.lower) && std::isfinite(output.upper);
}

// Both activation inputs and weights have passed the lane's magnitude checks.
inline bool certified_down_pair(const ggml_bf16_t * weights, const ggml_bf16_t * first,
        const ggml_bf16_t * second, down_interval (&output)[2]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    float32x4_t sums[2][2]{};
    float32x4_t magnitudes[2][2]{};
    for (int i = 0; i < 1280; i += 8) {
        const uint16x8_t w = load_bf16(weights+i);
        const float32x4_t wlo = to_f32(vget_low_u16(w));
        const float32x4_t whi = to_f32(vget_high_u16(w));
        const uint16x8_t inputs[] = {load_bf16(first+i), load_bf16(second+i)};
        for (int column = 0; column < 2; ++column) {
            const auto lo = vmulq_f32(wlo,to_f32(vget_low_u16(inputs[column])));
            const auto hi = vmulq_f32(whi,to_f32(vget_high_u16(inputs[column])));
            sums[column][0] = vaddq_f32(sums[column][0],lo);
            sums[column][1] = vaddq_f32(sums[column][1],hi);
            magnitudes[column][0] = vaddq_f32(magnitudes[column][0],vabsq_f32(lo));
            magnitudes[column][1] = vaddq_f32(magnitudes[column][1],vabsq_f32(hi));
        }
    }
    for (int column = 0; column < 2; ++column) {
        const float estimate = vaddvq_f32(vaddq_f32(sums[column][0],sums[column][1]));
        const float magnitude = vaddvq_f32(vaddq_f32(magnitudes[column][0],magnitudes[column][1]));
        if (!cover_ordered_down_sum(estimate,magnitude,output[column])) { return false; }
    }
    return true;
}

inline ggml_bf16_t scaled_down_bf16(float product, float weight) {
    volatile float scaled = product * weight;
    return ggml_compute_fp32_to_bf16(scaled);
}

inline bool commit_down_interval(down_interval value, float weight, ggml_bf16_t & output) {
    // The original casts and scale are monotone in either direction for finite
    // weights. Keep the signed-zero boundary on the original ordered kernel.
    if ((value.lower <= 0 && value.upper >= 0) || !std::isfinite(weight)) { return false; }
    const auto first = scaled_down_bf16(value.lower,weight);
    const auto last = scaled_down_bf16(value.upper,weight);
    if (first.bits != last.bits) { return false; }
    output = first;
    return true;
}

} // namespace ssd::cpu_prefill_bf16
