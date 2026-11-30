// Isolated fixed-work single-residual trial, not an engine default.
#pragma once
#include <cstdint>

namespace magi2_private_lowram {
inline constexpr std::uint64_t own_cap = 9950ull << 20;
inline constexpr std::uint64_t pre_touch_spare = 1ull << 30;
inline constexpr std::uint64_t preflight_spare = 64ull << 20;
inline constexpr std::uint64_t single_residual_bytes = 727818240;
inline constexpr std::uint64_t persistent_bytes = 759766528;
static_assert(own_cap == 10433331200ull);
}
