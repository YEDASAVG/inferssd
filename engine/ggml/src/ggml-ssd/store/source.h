// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// The three arrays of an NVFP4 expert share the same verified shard.
struct ssd_nvfp4_extent {
    int32_t scales_fd;
    uint64_t block_scales;
    uint64_t expert_scale;
};

#ifdef __cplusplus
#include <cstddef>
namespace ssd { namespace store {
// Borrow the immutable index and its descriptors until all readers have joined.
// The executor keeps its existing physical alignment and owns no source FD.
struct source_view {
    void * userdata = nullptr;
    bool (*resolve)(void *, const char *, int, size_t, int64_t,
                    int *, uint64_t *, size_t *) noexcept = nullptr;
    // Exactly contiguous blocks 0..N-1, equal logical bytes, no extra entries.
    size_t (*dense_blocks)(void *, const char *, size_t, size_t *) noexcept = nullptr;
    bool (*resolve_nvfp4)(void *, const char *, int, size_t, int64_t,
                         int *, uint64_t *, ssd_nvfp4_extent *) noexcept = nullptr;
};
} }
#endif
