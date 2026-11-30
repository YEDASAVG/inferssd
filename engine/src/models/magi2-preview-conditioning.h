// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "llama.h"

#include <cstddef>
#include <cstdint>

// Native Preview plain-text conditioning. No model/backend/scheduler is
// created here. Load the existing Qwen3.5 model using tokenizer.ggml.pre
// "magi2-qwen35" (GGUF metadata or llama_model_params.kv_overrides).
constexpr uint32_t llama_magi2_preview_text_layer = 62;
constexpr int32_t llama_magi2_preview_text_width = 5120;
constexpr int32_t llama_magi2_preview_text_limit = 7000;

// Input must already be NFC and, for structured prompts, transformed by the
// reference JSON-to-text mapping. No chat template/BOS/EOS; recognize special
// tokens and truncate right. Same capacity convention as llama_tokenize;
// INT32_MIN means invalid input/incompatible model. Accepts vocab-only model.
LLAMA_API int32_t llama_magi2_preview_text_tokenize(const llama_model * model,
        const char * prompt, int32_t prompt_bytes, llama_token * tokens, int32_t capacity);

// Independent causal prompt on dedicated, already-loaded Qwen3.5 context.
// Clears its hybrid memory before decode. One sequence, no ordinary embedding
// output; n_batch/n_ctx_seq >= token count. Caller supplies already-admitted
// F32 [5120,token_count] destination, rounded through BF16 at the conditioning
// boundary. Failure leaves output invalid. No sampler/generation loop.
// Numerical parity of native Qwen3.5 vs reference BF16 still requires testing.
LLAMA_API bool llama_magi2_preview_text_encode(llama_context * ctx,
        const llama_token * tokens, size_t token_count, float * output, size_t output_count,
        char * error, size_t error_size);

// Default negative conditioning from the SandAI MAGI-2 Preview profile.
LLAMA_API const char * llama_magi2_preview_default_negative_prompt();
