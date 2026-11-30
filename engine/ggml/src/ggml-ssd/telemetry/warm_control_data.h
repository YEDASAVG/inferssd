#pragma once

#if defined(SSD_MAGI2_WARM_CONTROL_HEADER)
#include SSD_MAGI2_WARM_CONTROL_HEADER
#else
#include <array>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
namespace ssd::clock_closure::warm_control {
struct layer_descriptor {
    size_t request_count, gpu_count, wave_count;
    const uint8_t *table, *widths;
    const uint16_t *gpu_requests;
    const uint32_t *gpu_rows;
    const uint16_t *io_order;
    const uint8_t *planner_sha, *roles_sha;
};

inline const layer_descriptor & recorded(int) {
    throw std::runtime_error("MAGI-2 fixed-work replay needs GGML_SSD_MAGI2_WARM_CONTROL_HEADER at build time");
}
} // namespace ssd::clock_closure::warm_control
#endif
