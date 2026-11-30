// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "resident-tensors.h"

namespace ssd::resident {

// The caller's one existing control lane serializes these calls; no executor,
// new resource ledger or backend is owned here. This is a blocking-producer
// seam only: an asynchronous producer must not transfer an in-flight owner.
enum class blocking_store {
    unsupported = 0, host_store = 1, metal_shared_store = 2, cuda_blocking_store = 3
};

// A genuine host-arbiter ticket, not a synthetic byte counter and not a
// long-lived lease. A discrete device's separate capacity check remains in
// the existing materializer. Commit after all first touches, not at allocation.
template<class Owner> class admitted_production {
public:
    using owner_ptr = typename window<Owner>::owner_ptr;
    admitted_production() = default;
    admitted_production(const admitted_production &) = delete;
    admitted_production & operator=(const admitted_production &) = delete;
    ~admitted_production() {
        if (grant_ || owner_) { std::terminate(); } // explicit drain, never silently cancel pending work
    }

    bool empty() const noexcept { return !grant_ && !owner_; }

    bool accept(host::allocation_ticket & grant, owner_ptr & owner) noexcept {
        if (grant_ || owner_ || !grant || !owner) { return false; }
        grant_ = std::move(grant);
        owner_ = std::move(owner);
        return true;
    }

    // Caller has confirmed the actual blocking producer first touch. Check
    // the precise generation BEFORE committing the grant. On cancellation its
    // exact late owner is discarded by the same lifetime machine.
    publication publish(window<Owner> & w, const load_ticket & load,
            completion c, host::context_client & budget_owner) noexcept {
        if (!grant_ || !owner_ || c != completion::confirmed_finished ||
                !w.accepts_producer(load)) { return publication::refused; }
        // Same existing client used by take; invalidate known-change intervals
        // after first touch, while pending still protects the allocation.
        if (!budget_owner.note_known_memory_change()) { return publication::refused; }
        grant_.commit();
        // No callbacks or new work occur between identity check and publish;
        // if a late result is discarded, release hooks note the actual free.
        const auto r = w.publish(load, owner_, c);
        if (r == publication::refused) { std::terminate(); }
        return r;
    }

    // A failed/cancelled producer may cancel a pending grant only AFTER the
    // actual allocation is freed, with a trusted quiescence receipt.
    bool abandon(window<Owner> & w, const load_ticket & load,
            completion c) noexcept {
        if (!grant_ || !owner_ || !final(c) || !w.accepts_producer(load)) { return false; }
        if (!w.producer_failed(load, owner_, c)) { return false; }
        grant_.cancel();
        return true;
    }

private:
    host::allocation_ticket grant_;
    owner_ptr owner_;
};

// Earliest blocking producer: exactly the existing source_index and
// materializer, same spec extents, buffer type, reserve callback. No additional
// reader or copy API. The runtime MUST verify the actual backend/buft contract
// before selecting mode; Metal private blit is deliberately unsupported.
// A mode is not discovered by string/name guessing nor by unified memory alone.
using store_certificate_fn = bool (*)(ggml_backend_t, ggml_backend_buffer_type_t, blocking_store) noexcept;
// Optional same-build registry evidence. The source-only companion backend
// patch exports these observational functions; absent capability is a HOLD.
// No fallback to names, unified flags, or an assumed CUDA graph policy.
inline bool registry_store_certificate(ggml_backend_t target, ggml_backend_buffer_type_t buft,
        blocking_store mode) noexcept {
    if (!target || !buft || mode == blocking_store::unsupported) { return false; }
    auto * device = ggml_backend_get_device(target);
    auto * reg = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    if (!reg) { return false; }
    using query_fn = int (*)(ggml_backend_t, ggml_backend_buffer_type_t);
    auto query = reinterpret_cast<query_fn>(ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_ssd_resident_window_store_v1"));
    return query && query(target, buft) == static_cast<int>(mode);
}
inline bool registry_refs_finished(ggml_backend_t target) noexcept {
    if (!target) { return false; }
    auto * device = ggml_backend_get_device(target);
    auto * reg = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    if (!reg) { return false; }
    using query_fn = bool (*)(ggml_backend_t);
    auto query = reinterpret_cast<query_fn>(ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_ssd_resident_window_refs_v1"));
    return query && query(target); // only after existing full scheduler synchronization
}

inline bool prepare_native_resident_owner(
        llama_ssd_resident_window & w, const load_ticket & load,
        blocking_store mode, ggml_backend_t target, store_certificate_fn certify,
        const ssd::store::source_index & source,
        const std::vector<ssd::store::safetensor_resident_tensor> & specs,
        ggml_backend_buffer_type_t buft, const llama_ssd_reserve_bytes & take,
        admitted_production<llama_ssd_admitted_tensor_set> & production,
        llama_ssd_resident_read_receipt * receipt = nullptr) {
    if (!production.empty() || !w.accepts_producer(load) || load.source != &source || !buft || !target || !certify ||
            ggml_backend_buft_get_device(buft) != ggml_backend_get_device(target) ||
            ggml_backend_get_default_buffer_type(target) != buft ||
            (mode != blocking_store::host_store && mode != blocking_store::metal_shared_store &&
             mode != blocking_store::cuda_blocking_store) ||
            (ggml_backend_buft_is_host(buft) != (mode == blocking_store::host_store)) ||
            !certify(target, buft, mode)) { return false; }
    host::allocation_ticket grant;
    // Declare grant before pointer: failure frees the owner before cancellation.
    auto owner = std::make_unique<llama_ssd_admitted_tensor_set>(
        llama_ssd_materialize_resident_set(source, specs, buft, take, {}, &grant, receipt));
    if (!production.accept(grant, owner)) { std::terminate(); }
    return true;
}

// Native consumer discharge is explicit: sync all scheduler backends, check
// independently checked finality/retirement of backend references, reset the
// EXISTING scheduler, then drop all caller-side graph descriptors/bindings.
// For CUDA, cached captures owning old addresses must already be excluded or
// retired. A void synchronize alone is NOT proof of checked status on Metal.
// Call only with the same graph/control epoch; no overlapping graph submission.
using receipt_fn = bool (*)(void *) noexcept;
enum class graph_submission { confirmed_not_submitted, submitted };

template<class Owner> bool discharge_native_pin(window<Owner> & w,
        const pin_ticket & pin, ggml_backend_sched_t sched,
        graph_submission submission, receipt_fn exact_graph_epoch,
        receipt_fn checked_backend_and_refs,
        receipt_fn drop_graph_and_bindings, void * ctx) noexcept {
    if (!w.holds_pin(pin) || !sched || !exact_graph_epoch || !checked_backend_and_refs || !drop_graph_and_bindings ||
            !exact_graph_epoch(ctx)) { return false; }
    if (submission == graph_submission::submitted) { ggml_backend_sched_synchronize(sched); }
    else if (submission != graph_submission::confirmed_not_submitted) { return false; }
    if (!checked_backend_and_refs(ctx)) { return false; }
    ggml_backend_sched_reset(sched);
    if (!drop_graph_and_bindings(ctx)) { return false; }
    return w.unpin(pin, submission == graph_submission::submitted ?
        completion::confirmed_finished : completion::confirmed_not_submitted);
}
} // namespace ssd::resident
