// SPDX-License-Identifier: Apache-2.0
#include "magi2-preview-conditioning.h"
#include "llama-context.h"
#include "llama-model.h"
#include "llama-vocab.h"
#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
bool preview_vocab(const llama_model * model) {
    return model && model->arch == LLM_ARCH_QWEN35 &&
        model->vocab.get_pre_type() == LLAMA_VOCAB_PRE_TYPE_MAGI2_QWEN35;
}
void error_text(char * output, size_t size, const char * text) {
    if (output && size) { std::snprintf(output, size, "%s", text); }
}
} // namespace

int32_t llama_magi2_preview_text_tokenize(const llama_model * model,
        const char * prompt, int32_t prompt_bytes, llama_token * tokens, int32_t capacity) {
    constexpr int32_t invalid = std::numeric_limits<int32_t>::min();
    try {
        if (!preview_vocab(model) || prompt_bytes < 0 || capacity < 0 ||
                (prompt_bytes && !prompt) || (capacity && !tokens)) { return invalid; }
        if (!prompt_bytes) { return 0; }
        auto ids = model->vocab.tokenize(std::string(prompt, size_t(prompt_bytes)), false, true);
        if (ids.size() > size_t(llama_magi2_preview_text_limit)) { ids.resize(llama_magi2_preview_text_limit); }
        const auto count = static_cast<int32_t>(ids.size());
        if (count > capacity) { return -count; }
        if (count) { std::copy(ids.begin(), ids.end(), tokens); }
        return count;
    } catch (...) { return invalid; }
}

bool llama_magi2_preview_text_encode(llama_context * ctx,
        const llama_token * tokens, size_t count, float * output, size_t output_count,
        char * error, size_t error_size) {
    error_text(error, error_size, "");
    try {
        if (!ctx || !preview_vocab(llama_get_model(ctx)) || count > size_t(llama_magi2_preview_text_limit) ||
                output_count != count * size_t(llama_magi2_preview_text_width) || (count && (!tokens || !output))) {
            throw std::invalid_argument("invalid MAGI-2 Preview text conditioning extent/model");
        }
        const auto & model = ctx->get_model();
        const auto & cp = ctx->get_cparams();
        if (model.hparams.n_layer != 64 || model.hparams.n_embd != llama_magi2_preview_text_width ||
                !llama_get_memory(ctx) || !cp.causal_attn || cp.embeddings || cp.embeddings_nextn ||
                ctx->n_seq_max() != 1 || ctx->n_ctx_seq() < count || ctx->n_batch() < count) {
            throw std::invalid_argument("MAGI-2 text requires a dedicated full Qwen3.5 causal context and sufficient batch");
        }
        if (!count) { return true; } // optional empty negative branch has zero rows
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] < 0 || uint32_t(tokens[i]) >= model.vocab.n_tokens()) {
                throw std::invalid_argument("MAGI-2 text token outside encoder vocabulary");
            }
        }
        // Qwen3.5 is causal, not a bidirectional llama_encode model. The
        // native token batch broadcasts positions into all M-RoPE sections.
        // One last-output logit avoids N*vocab output; layer-input exports all rows.
        std::vector<llama_token> input(tokens, tokens + count);
        std::vector<llama_pos> positions(count);
        std::vector<int8_t> logits(count, 0);
        for (size_t i = 0; i < count; ++i) { positions[i] = static_cast<llama_pos>(i); }
        logits.back() = 1;
        auto batch = llama_batch_get_one(input.data(), static_cast<int32_t>(count));
        batch.pos = positions.data();
        batch.logits = logits.data();

        llama_synchronize(ctx);
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!cp.embeddings_layer_inp.at(llama_magi2_preview_text_layer)) {
            llama_set_embeddings_layer_inp(ctx, llama_magi2_preview_text_layer, true);
        }
        const auto status = llama_decode(ctx, batch);
        if (status != 0) {
            llama_synchronize(ctx);
            llama_memory_clear(llama_get_memory(ctx), true);
            throw std::runtime_error("native Qwen3.5 conditioning decode failed: " + std::to_string(status));
        }
        // Getter synchronizes execution; copy before the next branch resets its
        // memory and reuses the output buffer.
        const float * features = llama_get_embeddings_layer_inp(ctx, llama_magi2_preview_text_layer);
        if (!features) { throw std::runtime_error("native Qwen3.5 layer-input export missing"); }
        for (size_t i = 0; i < output_count; ++i) {
            if (!std::isfinite(features[i])) { throw std::runtime_error("non-finite native Qwen3.5 conditioning"); }
            output[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(features[i]));
        }
        return true;
    } catch (const std::exception & e) { error_text(error, error_size, e.what()); }
      catch (...) { error_text(error, error_size, "native Qwen3.5 conditioning failed"); }
    return false;
}

const char * llama_magi2_preview_default_negative_prompt() {
    return R"MAGI(Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards, low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, disorganized, messy, cheap sound, emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, off-key, autotune artifacts)MAGI";
}
