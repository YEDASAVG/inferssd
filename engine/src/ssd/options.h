// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama-ssd.h"
#include "telemetry.h"
#include "ggml-ssd/settings/settings.h"
#include "ggml-ssd/telemetry/telemetry.h"
#include "ggml-ssd/runtime-services.h"
#include "ggml-ssd/store/source.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/stream/runtime.h"

#include <atomic>
#include <memory>
#include <map>

namespace ssd { namespace store { class source_index; } }

inline uint64_t llama_ssd_next_context_epoch() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

struct llama_ssd_options {
    ssd::settings::snapshot settings;
    ssd::telemetry::debug_channels debug;
    std::string telemetry_file;
    // The executors' events for each layer and each prompt graph go to the telemetry file. Without them the file
    // holds the settings and the contract line alone.
    bool layer_events = true;
};

struct llama_ssd_source_delete {
    void (*close)(void *) noexcept = nullptr;
    void operator()(void * source) const noexcept { if (source) { close(source); } }
};

// Declare this owner before executors in llama_context. Reverse destruction
// then joins every borrowed publisher before closing the event stream, also
// when construction of a later member throws.
struct llama_ssd_context {
    const ssd::settings::snapshot settings;
    const ssd::telemetry::debug_channels debug;
    std::shared_ptr<ssd::host::process_arbiter> host_owner;
    std::unique_ptr<ssd::host::context_client> host;
    // A native model's verified source may also be owned by its weights. The
    // context keeps it alive until its executors and graph consumers have drained.
    std::shared_ptr<ssd::store::source_index> source_owner;
    ssd::store::source_view sources;
    std::unique_ptr<ssd::telemetry::writer> events;
    llama_ssd_telemetry diagnostics;
    ssd::runtime_services services;
    std::unique_ptr<void, llama_ssd_source_delete> gpu_transport;
    ssd::stream::runtime stream;

    explicit llama_ssd_context(const llama_ssd_options & options,
            std::shared_ptr<ssd::store::source_index> model_source = {},
            const std::string & model_manifest = {});
    struct device_binding {
        std::unique_ptr<ssd::host::context_client> host;
        ssd::runtime_services services;
        std::unique_ptr<void, llama_ssd_source_delete> transport;
    };
    std::map<ggml_backend_dev_t, device_binding> additional_devices;
    void attach_backend(ggml_backend_t backend, llama_split_mode mode);
    const ssd::runtime_services & services_for(ggml_backend_dev_t device) const;
};

struct llama_ssd_host_reservation {
    ssd::host::allocation_ticket ticket;
};
