// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama-batch.h"
#include "llama-hparams.h"

// Exact bounded replay from JustVugg/colibri PR #2376, pinned at
// a58611eac0d0a949fb28d6771b7c2c7219dd71a3 (v41_prefill_tail).
// This is an independent graph adaptation; no approximate tail override.
struct dsv41_prefill_tail_plan {
    int32_t after = -1;
    int64_t rows = 0;
};

inline dsv41_prefill_tail_plan dsv41_prefill_tail_layout(const llama_hparams & hp, int32_t candidate_source = 20) {
    int32_t p = -1;
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (hp.dsv4_compress_ratios[i] == 1) { p = int32_t(i); break; }
    }
    if (hp.swa_type != LLAMA_SWA_TYPE_STANDARD || hp.n_swa < 2 || p < 0 || p + 1 >= int32_t(hp.n_layer) ||
            !hp.dsv41_is_kv_source(p) || !hp.dsv41_owns_index_k(p)) {
        return {};
    }
    // Every global dependency must have been published before the cut. Later
    // index queries are local to a row; their keys must still be the source's.
    for (uint32_t i = p + 1; i < hp.n_layer; ++i) {
        if (!hp.is_swa(i) || hp.dsv41_is_kv_source(i) || hp.dsv41_owns_index_k(i) ||
                (hp.dsv4_compress_ratios[i] != 0 &&
                 (hp.dsv41_kv_source[i] != p || hp.dsv41_index_key_source[i] != p))) {
            return {};
        }
    }
    if (candidate_source < int32_t(hp.n_layer) && hp.dsv41_is_index_source(candidate_source) && candidate_source > p) {
        return {};
    }
    return {p, int64_t(hp.n_layer - 1 - p)*(hp.n_swa - 1) + 1};
}

inline bool dsv41_prefill_tail_batch(
        const llama_cparams & cp, const llama_ubatch & batch, uint32_t n_outputs,
        const dsv41_prefill_tail_plan & plan) {
    if (!cp.dsv41_prefill_tail || cp.n_seq_max != 1 || cp.warmup || !cp.causal_attn || cp.embeddings ||
            cp.embeddings_nextn || cp.embeddings_nextn_masked ||
            plan.rows <= 0 || plan.rows > (int64_t(1) << 24) ||
            int64_t(batch.n_tokens) - plan.rows < 64 || n_outputs != 1 ||
            batch.n_seqs_unq != 1 || batch.n_pos != 1 ||
            !batch.token || batch.embd || !batch.pos || !batch.output || !batch.n_seq_id || !batch.seq_id) {
        return false;
    }
    for (bool requested : cp.embeddings_layer_inp) { if (requested) { return false; } }
    // Restrict the first implementation to a cold contiguous prompt. This also
    // excludes speculative verification and rollback/replay batches.
    // split_simple reports n_seqs == n_tokens even for one sequence; use the
    // unique IDs and per-token memberships, rather than that splitter's shape.
    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.pos[i] != int64_t(i) || batch.n_seq_id[i] != 1 ||
                batch.seq_id[i][0] != batch.seq_id[0][0] || bool(batch.output[i]) != (i + 1 == batch.n_tokens)) {
            return false;
        }
    }
    return true;
}
