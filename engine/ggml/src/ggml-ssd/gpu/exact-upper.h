// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-backend.h"
#include <cstring>

#define SSD_EXACT_UPPER_FEATURES 256u
#define SSD_EXACT_UPPER_ROWS 1280u
#define SSD_EXACT_UPPER_MIN_COLUMNS 16u
#define SSD_EXACT_UPPER_MAX_COLUMNS 512u
#define SSD_EXACT_UPPER_BUCKETS 5u
#define SSD_EXACT_UPPER_FALLBACK UINT32_C(0x7fc00001)

enum ssd_exact_upper_kernel {
    SSD_EXACT_UPPER_INTEGER = 1,
    SSD_EXACT_UPPER_MATRIX = 2,
};

static inline unsigned ssd_exact_upper_bucket(unsigned columns) {
    unsigned bucket = 0;
    for (unsigned limit = 32; columns > limit && bucket + 1 < SSD_EXACT_UPPER_BUCKETS; limit *= 2) {
        ++bucket;
    }
    return bucket;
}

struct ssd_exact_upper_result {
    const uint32_t * up;
    const uint32_t * gate;
    uint64_t gpu_begin_ns;
    uint64_t gpu_end_ns;
};

// Buffers belong to one grouped prefill owner. The CPU may read the results
// until the next submit, and populate input only while no command is pending.
struct ssd_exact_upper_api_v1 {
    size_t workspace_bytes;
    void * (*create)(ggml_backend_dev_t device);
    void (*destroy)(void * context);
    void * (*input)(void * context);
    bool (*submit)(void * context, const void * up, const void * gate, unsigned columns,
                   enum ssd_exact_upper_kernel kernel);
    bool (*collect)(void * context, struct ssd_exact_upper_result * result);
};

typedef const struct ssd_exact_upper_api_v1 * (*ssd_exact_upper_provider_fn)(void);

inline const ssd_exact_upper_api_v1 * ssd_exact_upper_for_bound_device(ggml_backend_dev_t device) {
    if (!device || std::strcmp(ggml_backend_dev_name(device), "MTL0")) {
        return nullptr;
    }
    const auto registry = ggml_backend_dev_backend_reg(device);
    const auto provider = registry ? reinterpret_cast<ssd_exact_upper_provider_fn>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_exact_upper_v1")) : nullptr;
    return provider ? provider() : nullptr;
}
