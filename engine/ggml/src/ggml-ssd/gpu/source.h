// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../platform/file.h"
#include "../store/expert-layout.h"
#include <stddef.h>
#include <stdint.h>

// Borrowed descriptors must remain open until run returns. No tensor payload is
// accessed: resolve the packed expert by its tensor name and expert index.
struct ssd_cpu_sink_source {
    int fd_direct;
    uint64_t offset;
    size_t nbytes;
    size_t data_offset;
    size_t payload_nbytes;
    ssd::platform::file_identity file; // of fd_direct, filled in by the sink as it resolves
    const ssd_nvfp4_extent * nvfp4 = nullptr;
    const ssd_expert_role * format = nullptr;
    size_t packed_offset = 0; // packed payload's offset in the physical read

    size_t source_offset() const { return nvfp4 ? packed_offset : data_offset; }
    size_t required_bytes() const {
        const size_t payload = nvfp4 ? payload_nbytes / 4 : payload_nbytes;
        return payload ? source_offset() + payload : nbytes;
    }
    size_t disk_bytes() const { return nbytes + (nvfp4 ? payload_nbytes / 32 + sizeof(float) : 0); }
    char * read_target(void * buffer) const {
        // A tiled NVFP4 role's BF16 byte count is a multiple of the read unit.
        return static_cast<char *>(buffer) + (nvfp4 ? payload_nbytes : 0);
    }
};
