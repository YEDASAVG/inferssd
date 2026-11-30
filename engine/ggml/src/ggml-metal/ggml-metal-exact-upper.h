// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-metal-device.h"
#include "ggml-ssd/gpu/exact-upper.h"

#ifdef __cplusplus
extern "C" {
#endif

void * ggml_metal_exact_upper_create(ggml_metal_device_t device);
void ggml_metal_exact_upper_destroy(void * context);
void * ggml_metal_exact_upper_input(void * context);
bool ggml_metal_exact_upper_submit(void * context, const void * up, const void * gate, unsigned columns,
                                  enum ssd_exact_upper_kernel kernel);
bool ggml_metal_exact_upper_collect(void * context, struct ssd_exact_upper_result * result);

// All buffers use the unified pool. The sum of their individual 16 KiB
// page-rounded sizes is below this reservation, including the digit scratch.
#define GGML_METAL_EXACT_UPPER_WORKSPACE (16u * 1024u * 1024u)

#ifdef __cplusplus
}
#endif
