// SPDX-License-Identifier: Apache-2.0
#ifndef SSD_EXACT_BF16_GRID_H
#define SSD_EXACT_BF16_GRID_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#else
#include <cstdint>
#endif

namespace exact_bf16_grid {

#if defined(__METAL_VERSION__)
using U64 = ulong;
using I64 = long;
using Word = ushort;
#else
using U64 = std::uint64_t;
using I64 = std::int64_t;
using Word = std::uint16_t;
#endif

static_assert(sizeof(I64) == 8, "the exact accumulator needs a 64-bit integer");

enum : unsigned {
    features = 256,
    max_digits = 5,
    fallback = 0x7fc00001,
};

struct Span {
    unsigned first;
    unsigned last;
};

constexpr Span empty() {
    return {255, 0};
}

inline Span include(Span span, Word word) {
    const unsigned magnitude = word & 0x7fff;
    if (magnitude == 0) {
        return span;
    }
    if (span.last == 255 || magnitude < 0x0080 || magnitude > 0x5f00) {
        return {255, 255};
    }
    const unsigned exponent = magnitude >> 7;
    return {exponent < span.first ? exponent : span.first,
            exponent > span.last ? exponent : span.last};
}

inline bool eligible(Span weights, Span input) {
    if (weights.last == 255 || input.last == 255) {
        return false;
    }
    if (weights.last == 0 || input.last == 0) {
        return true;
    }
    const int first = int(weights.first + input.first) - 254;
    const int last = int(weights.last + input.last) - 254;
    return first >= -126 && last <= 126 && last - first <= 29;
}

inline unsigned digit_count(Span span) {
    if (span.last == 0 || span.last == 255 || span.last - span.first > 29) {
        return 0;
    }
    return 1 + (span.last - span.first + 7) / 8;
}

inline int digit(Word word, Span span, unsigned plane) {
    if ((word & 0x7fff) == 0 || plane >= digit_count(span)) {
        return 0;
    }
    const unsigned exponent = (word & 0x7fff) >> 7;
    const U64 mantissa = U64(128 + (word & 127)) << (exponent - span.first);
    const int value = int((mantissa >> (8 * plane)) & 255);
    return (word & 0x8000) != 0 ? -value : value;
}

inline I64 product(Word weights, Word input, unsigned biased_first) {
    if ((weights & 0x7fff) == 0 || (input & 0x7fff) == 0) {
        return 0;
    }
    const unsigned exponent = ((weights & 0x7fff) >> 7) + ((input & 0x7fff) >> 7);
    const unsigned mantissa = (128 + (weights & 127)) * (128 + (input & 127));
    const I64 aligned = I64(U64(mantissa) << (exponent - biased_first));
    return ((weights ^ input) & 0x8000) != 0 ? -aligned : aligned;
}

inline unsigned clz32(unsigned bits) {
#if defined(__METAL_VERSION__)
    return metal::clz(bits);
#else
    return __builtin_clz(bits);
#endif
}

// Every accepted BF16 product is an exact normal FP32 value or zero. The
// common grid occupies at most 53 bits after summing all 256 products.
inline unsigned round_fp32_bits(I64 total, int base_exponent) {
    if (total == 0) {
        return 0;
    }
    const unsigned sign = total < 0 ? 0x80000000 : 0;
    const U64 magnitude = U64(total < 0 ? -total : total);
    const unsigned high = unsigned(magnitude >> 32);
    const int top = high != 0 ? 63 - int(clz32(high)) : 31 - int(clz32(unsigned(magnitude)));
    int exponent = base_exponent + top;
    if (exponent < -126) {
        // The accepted base exponent is at least -140. Any subnormal
        // surviving cancellation is already an exact FP32 multiple.
        return sign | unsigned(magnitude << (base_exponent + 149));
    }
    const int shift = top - 23;
    unsigned normalized;
    if (shift > 0) {
        const U64 halfway = U64(1) << (shift - 1);
        const U64 remainder = magnitude & ((halfway << 1) - 1);
        normalized = unsigned(magnitude >> shift);
        if (remainder > halfway || (remainder == halfway && (normalized & 1) != 0)) {
            ++normalized;
        }
        if (normalized == 0x1000000) {
            normalized >>= 1;
            ++exponent;
        }
    } else {
        normalized = unsigned(magnitude << -shift);
    }
    if (exponent > 127) {
        return sign | 0x7f800000;
    }
    return sign | (unsigned(exponent + 127) << 23) | (normalized & 0x7fffff);
}

} // namespace exact_bf16_grid

#endif // SSD_EXACT_BF16_GRID_H
