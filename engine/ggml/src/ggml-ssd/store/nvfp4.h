// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-impl.h"

#include <array>
#include <cmath>
#include <cstring>

namespace ssd { namespace store {

// Input is [output, input] with the earlier element in the high nibble. The
// scale tensor uses the cuBLAS 128-row by 4-group swizzle. BF16 consumers use
// the original Safetensors orientation [input, output].
inline bool unpack_nvfp4(int columns, int rows, const uint8_t * packed, const uint8_t * scales,
        float global_scale, ggml_bf16_t * output) {
    constexpr std::array<float, 16> e2m1 = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };
    static const auto e4m3 = [] {
        std::array<float, 127> values{};
        for (int i = 0; i < int(values.size()); ++i) {
            const int exp = i >> 3, mantissa = i & 7;
            values[i] = exp ? std::ldexp(float(8 + mantissa), exp - 10) : std::ldexp(float(mantissa), -9);
        }
        return values;
    }();
    if (!std::isfinite(global_scale) || global_scale < 0.0f) { return false; }
    // The FP4 by FP8 product is exact in F32. Apply the expert scale and
    // BF16 rounding once per code pair of values, not for each weight.
    ggml_bf16_t values[127][16];
    for (size_t scale = 0; scale < e4m3.size(); ++scale) {
        for (size_t code = 0; code < e2m1.size(); ++code) {
            values[scale][code] = GGML_FP32_TO_BF16((e2m1[code] * e4m3[scale]) * global_scale);
        }
    }

    // Decode one block across 32 output rows into L1 scratch, then write
    // whole contiguous 64-byte spans of the input-major destination.
    constexpr int tile_rows = 32;
    constexpr int group_columns = 16;
    const int groups = columns / 16;
    const size_t row_bytes = size_t(columns / 2);
    for (int first = 0; first < rows; first += tile_rows) {
        const size_t tile = size_t(first / 128) * size_t(groups / 4) * 512;
        const size_t warp = size_t((first % 128) / tile_rows) * 4;
        for (int group = 0; group < groups; ++group) {
            const auto * block = scales + tile + size_t(group / 4) * 512 + warp + size_t(group % 4);
            const auto * weight = packed + size_t(first) * row_bytes + group * (group_columns / 2);
            ggml_bf16_t decoded[group_columns][tile_rows];
            for (int lane = 0; lane < tile_rows; ++lane) {
                const uint8_t code = block[lane * 16];
                if (code >= e4m3.size()) { return false; }
                const auto & lookup = values[code];
                const auto * row = weight + size_t(lane) * row_bytes;
                for (int pair = 0; pair < group_columns / 2; ++pair) {
                    const uint8_t codes = row[pair];
                    decoded[pair * 2][lane] = lookup[codes >> 4];
                    decoded[pair * 2 + 1][lane] = lookup[codes & 15];
                }
            }
            auto * dst = output + size_t(group * group_columns) * size_t(rows) + first;
            for (int col = 0; col < group_columns; ++col) {
                std::memcpy(dst + size_t(col) * size_t(rows), decoded[col], sizeof(decoded[col]));
            }
        }
    }
    return true;
}

} }
