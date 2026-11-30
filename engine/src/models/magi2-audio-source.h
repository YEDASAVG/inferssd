// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-ssd/store/index.h"
#include <vector>

namespace llama_magi2 {

// Exact resident decoder-only schema of the original Stable Audio Open 1.0
// checkpoint used by MAGI-2 Preview. Raw Safetensors dimensions, not GGML
// reversed axes. No encoder, text conditioner, or diffusion parameters.
const std::vector<ssd::store::safetensor_resident_tensor> & magi2_audio_decoder_specs();

} // namespace llama_magi2
