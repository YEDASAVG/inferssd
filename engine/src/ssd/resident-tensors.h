// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-ssd/store/index.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/settings/result.h"
#include "resident-window.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

// Optional actual materialization receipt (logical successful source reads,
 // actual backend allocation). No changes to source, storage or default path.
struct llama_ssd_resident_read_receipt {
    uint64_t tensors=0, read_calls=0, read_bytes=0, admitted_bytes=0, buffer_bytes=0;
};

using llama_ssd_reserve_bytes = std::function<ssd::result<ssd::host::allocation_ticket>(uint64_t, uint64_t)>;

struct llama_ssd_admitted_tensor_set {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    ggml_tensor * get(const char * name) const { return ctx && name ? ggml_get_tensor(ctx.get(), name) : nullptr; }
};

// Optional ownership-only window contract. Existing materialization/admission,
// placement, and the scheduler remain responsible for actual resources.
using llama_ssd_resident_window = ssd::resident::window<llama_ssd_admitted_tensor_set>;

// Shared resident intake: a verified source_index, existing context's room
// callback and one existing buffer type. No new source reader, ledger or
// scheduling. The caller owns the context and keeps this set alive until
// all backend consumers have synchronized.
inline llama_ssd_admitted_tensor_set llama_ssd_materialize_resident_set(
        const ssd::store::source_index & source,
        const std::vector<ssd::store::safetensor_resident_tensor> & specs,
        ggml_backend_buffer_type_t buft, const llama_ssd_reserve_bytes & reserve,
        const std::function<void()> & note_memory_change,
        ssd::host::allocation_ticket * deferred_room = nullptr,
        llama_ssd_resident_read_receipt * receipt = nullptr) {
    if (!buft || !reserve || specs.empty() || (deferred_room && *deferred_room)) { throw std::invalid_argument("invalid resident tensor set"); }
    if (receipt) { *receipt={}; receipt->tensors=specs.size(); }
    // Destroy the owner before cancelling an uncommitted resident grant.
    ssd::host::allocation_ticket resident_room;
    llama_ssd_admitted_tensor_set out;
    out.ctx.reset(ggml_init({ggml_tensor_overhead()*(specs.size()+1), nullptr, true}));
    if (!out.ctx) { throw std::runtime_error("resident tensor metadata allocation"); }
    for (const auto & spec : specs) {
        if (spec.shape.empty() || spec.shape.size() > GGML_MAX_DIMS || spec.name.empty() ||
                spec.name.size() >= GGML_MAX_NAME ||
                std::any_of(spec.shape.begin(), spec.shape.end(), [](uint32_t d) { return d == 0; })) { throw std::invalid_argument("resident tensor shape/name"); }
        int64_t ne[GGML_MAX_DIMS] = {1,1,1,1};
        std::reverse_copy(spec.shape.begin(), spec.shape.end(), ne);
        ggml_type type;
        if (spec.dtype == "F32") { type = GGML_TYPE_F32; }
        else if (spec.dtype == "BF16") { type = GGML_TYPE_BF16; }
        else if (spec.dtype == "F16") { type = GGML_TYPE_F16; }
        else { throw std::invalid_argument("unsupported resident tensor dtype"); }
        ggml_set_name(ggml_new_tensor(out.ctx.get(), type, int(spec.shape.size()), ne), spec.name.c_str());
    }
    const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(out.ctx.get(), buft);
    if (receipt) { receipt->admitted_bytes=bytes; }
    const bool host = ggml_backend_buft_is_host(buft);
    auto room = reserve(host ? bytes : 0, host ? 0 : bytes);
    if (!room) { throw std::runtime_error("resident weight admission: " + room.error); }
    resident_room = std::move(room.value);
    if (!host) {
        auto * dev = ggml_backend_buft_get_device(buft);
        size_t free = 0, total = 0;
        if (!dev) { throw std::runtime_error("resident device unavailable"); }
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0 && bytes > free) { throw std::runtime_error("resident weight working set exceeds device memory"); }
    }
    out.buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(out.ctx.get(), buft));
    if (!out.buffer) { throw std::runtime_error("resident tensor buffer allocation"); }
    ggml_backend_buffer_set_usage(out.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (receipt) { receipt->buffer_bytes=ggml_backend_buffer_get_size(out.buffer.get()); }
    {
        constexpr size_t staging_bytes = 4u << 20;
        auto stage = reserve(staging_bytes, 0);
        if (!stage) { throw std::runtime_error("resident staging admission: " + stage.error); }
        std::vector<uint8_t> staging(staging_bytes);
        stage.value.commit();
        for (auto * t = ggml_get_first_tensor(out.ctx.get()); t; t = ggml_get_next_tensor(out.ctx.get(), t)) {
            const size_t n = ggml_nbytes(t);
            for (size_t off = 0; off < n; ) {
                const size_t take = std::min(staging.size(), n-off);
                if (!source.read_resident(ggml_get_name(t), n, off, staging.data(), take)) {
                    throw std::runtime_error(std::string("verified resident read failed: ") + ggml_get_name(t));
                }
                if (receipt) { ++receipt->read_calls; receipt->read_bytes+=take; }
                ggml_backend_tensor_set(t, staging.data(), off, take);
                off += take;
            }
        }
    }
    if (deferred_room) {
        // Blocking stores completed; the optional window producer transfers
        // the actual grant only after its checked first-touch acknowledgment.
        *deferred_room = std::move(resident_room);
    } else {
        resident_room.commit();
        if (note_memory_change) { note_memory_change(); }
    }
    return out;
}
