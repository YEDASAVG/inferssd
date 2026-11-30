// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ggml-ssd/store/index.h"

struct ggml_context;
struct ggml_tensor;

namespace llama_magi2 {

// Verified, normalized 80-tensor EMA decoder schema. Model intake opens
// this declaration against the converted manifest using the existing
// source_index; no weights are allocated/read by the schema.
const std::vector<ssd::store::safetensor_resident_tensor> & turbo_decoder_parameter_specs();

// TurboVAED noncausal, stride-1, zero-spatial / replicated-temporal Conv3d.
// F32 x [W,H,T,Cin], weight [KW,KH,KT,Cin*Cout] (flattened Torch [Cout,Cin,KT,KH,KW]),
// optional bias [Cout]. Kernel dimensions are 1 or 3. Returns [W,H,T,Cout].
// The caller owns weight admission, the graph, backend selection and workspace.
// This F32 graph composition uses the same existing native 2D-convolution
// operator on Metal and CUDA; exact BF16 parity remains a separate gate.
// time_tile caps the temporal extent of each im2col node; the shared caller
// still reserves the entire actual graph workspace.
ggml_tensor * build_turbo_conv3d(ggml_context * ctx, ggml_tensor * x,
        ggml_tensor * weight, ggml_tensor * bias, int64_t time_tile = 4);

// Official patch_size=2: out[c,t,2h+dy,2w+dx] = in[c*4+2*dx+dy,t,h,w].
// F32 [W,H,T,12] -> [2W,2H,T,3] in ggml channel-major storage.
ggml_tensor * build_turbo_unpatchify(ggml_context * ctx, ggml_tensor * packed);

// Materialized F32 [W,H,T,3] -> RGB8 THWC in caller-owned output span.
// Official clamp(0.5*x+0.5)*255, truncation (not rounding).
bool turbo_rgb8(const float * src, size_t src_elements, int64_t w, int64_t h,
        int64_t t, uint8_t * dst, size_t dst_bytes);

} // namespace llama_magi2
