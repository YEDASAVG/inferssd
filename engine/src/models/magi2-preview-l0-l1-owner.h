// SPDX-License-Identifier: Apache-2.0
#pragma once
// Explicit source/producer seam for first-step L0 and L1 only. The normal
// denoiser is deliberately not refactored to call it until device acceptance.
#include "magi2-preview-l0-l1-partition.h"
#include "magi2-transformer.h"
#include "ssd/resident-window-native.h"
#include "ssd/options.h"
#include "ssd/cpu-runtime.h"

namespace llama_magi2 {
inline bool prepare_preview_l0_l1_owner(
        const llama_magi2_preview_model & model, llama_ssd_context & context,
        llama_ssd_cpu_sink_runtime & executor, ggml_backend_t target,
        llama_ssd_resident_window & window, const ssd::resident::load_ticket & ticket,
        ssd::resident::admitted_production<llama_ssd_admitted_tensor_set> & producer,
        llama_ssd_resident_read_receipt * receipt = nullptr) {
    using namespace ssd::resident;
    auto * source=model.l0_l1_probe_source();
    if (!source || context.source_owner.get()!=source || target!=model.l0_l1_probe_target() ||
        !target || ticket.source!=source || ticket.owner_epoch!=executor.epoch ||
        ticket.item.step!=0 || ticket.item.group>39 || ticket.slot!=0 || window.state(1).has_value() ||
        executor.calls!=(ticket.item.group<=2?0:std::min(uint64_t(36),ticket.item.group-2)) || executor.read_errors ||
        executor.fallback_count || !executor.services.host || !executor.services.gpu ||
        &executor.services!=&context.services_for(ggml_backend_get_device(target)) ||
        context.additional_devices.size()!=0) {
        return false;
    }
    const auto buft=ggml_backend_get_default_buffer_type(target);
    auto mode=blocking_store::unsupported;
    if (registry_store_certificate(target,buft,blocking_store::metal_shared_store)) {
        mode=blocking_store::metal_shared_store;
    } else if (registry_store_certificate(target,buft,blocking_store::cuda_blocking_store)) {
        mode=blocking_store::cuda_blocking_store;
    } else { return false; }
    const auto specs=preview_block_parameter_specs(int32_t(ticket.item.group));
    // Same source_owner held by model/context and shared expert executor;
    // existing runtime admission drains its own prefetch / protects leases.
    // This function is permitted only on the serialized graph control thread
    // after prior graph retirement; NEVER called from a graph, progress callback,
    // concurrent expert epoch or second backend/device.
    return prepare_native_resident_owner(window,ticket,mode,target,registry_store_certificate,
        *source,specs,buft,
        [&](uint64_t h,uint64_t d) { return executor.take_room(h,d); },producer,receipt);
}

// Exact existing graph boundary, not a new executor. The caller already ran
// ordinary stock compute and owns its graph/binding lifetime. For CUDA,
// any capture phase close is the original backend's phase contract and must
// precede this function; the native registry query only observes retirement.
// In the actual loop clear selected local block bindings, NOT expert caches,
// in drop_graph_and_binding. Unknown or error retains the pin and slot.
inline bool retire_preview_l0_l1_owner(
        const llama_magi2_preview_model & model, llama_ssd_resident_window & window,
        const ssd::resident::pin_ticket & pin, ggml_backend_sched_t scheduler,
        ggml_backend_t target, ggml_status same_graph_status,
        ssd::resident::receipt_fn exact_graph_epoch,
        ssd::resident::receipt_fn drop_graph_and_binding, void * graph_owner) noexcept {
    using namespace ssd::resident;
    if (!model.l0_l1_probe_source() || target!=model.l0_l1_probe_target() ||
        pin.load.source!=model.l0_l1_probe_source() || pin.load.item.step!=0 ||
        pin.load.item.group>39 || pin.load.slot!=0 || window.state(1).has_value() ||
        same_graph_status!=GGML_STATUS_SUCCESS || !window.holds_pin(pin) ||
        !scheduler || !exact_graph_epoch || !drop_graph_and_binding ||
        !exact_graph_epoch(graph_owner)) { return false; }
    // Mark retirement while still pinned, so failure of the checked native
    // proof cannot reclaim it or admit the next allocation.
    if (!window.retire(pin.load)) { return false; }
    struct receipt {
        ggml_backend_t target;
        receipt_fn exact;
        receipt_fn drop;
        void * graph_owner;
    } r{target,exact_graph_epoch,drop_graph_and_binding,graph_owner};
    return discharge_native_pin(window,pin,scheduler,graph_submission::submitted,
        +[](void * p) noexcept { auto & x=*static_cast<receipt*>(p); return x.exact(x.graph_owner); },
        +[](void * p) noexcept { return registry_refs_finished(static_cast<receipt*>(p)->target); },
        +[](void * p) noexcept { auto & x=*static_cast<receipt*>(p); return x.drop(x.graph_owner); },&r);
}

} // namespace llama_magi2
