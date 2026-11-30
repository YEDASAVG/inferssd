// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ssd::io {

// Logical ranks remain in the original recorded order. Each consumer has an
// independent FIFO and a stable set of physical slots for its raw pointers.
class partitioned_issue {
public:
    static constexpr size_t depth = 8;

    struct request {
        size_t rank;
        size_t slot;
        bool gpu;
    };

    void reset(size_t gpu_slots = 0) {
        gpu_slots_ = gpu_slots;
        head_.fill(0);
        for (auto & ranks : ranks_) { ranks.clear(); }
    }

    bool active() const { return gpu_slots_ != 0; }
    size_t gpu_slots() const { return gpu_slots_; }

    static size_t slot_for(size_t gpu_slots, bool gpu, size_t ordinal) {
        const size_t cpu_slots = depth - gpu_slots;
        return gpu ? cpu_slots + ordinal % gpu_slots : ordinal % cpu_slots;
    }

    size_t append(uint16_t rank, bool gpu) {
        auto & order = ranks_[gpu];
        const size_t slot = slot_for(gpu_slots_, gpu, order.size());
        order.push_back(rank);
        return slot;
    }

    template<typename Free>
    std::optional<request> next(Free && is_free) const {
        std::optional<request> first;
        for (bool gpu : {false, true}) {
            const size_t ordinal = head_[gpu];
            if (ordinal == ranks_[gpu].size()) { continue; }
            const size_t rank = ranks_[gpu][ordinal];
            const size_t slot = slot_for(gpu_slots_,gpu,ordinal);
            if ((!first || rank < first->rank) && is_free(slot)) {
                first = request{rank,slot,gpu};
            }
        }
        return first;
    }

    void issued(const request & next) { ++head_[next.gpu]; }

private:
    size_t gpu_slots_ = 0;
    std::array<std::vector<uint16_t>, 2> ranks_;
    std::array<size_t, 2> head_{};
};

} // namespace ssd::io
