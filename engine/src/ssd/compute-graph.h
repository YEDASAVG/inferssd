// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama.h"
#include "llama-impl.h"
#include "ssd/cpu-runtime.h"
#include "ssd/host-gather.h"
#include "ggml-ssd/gpu/shared-memory.h"

#include <functional>
#include <map>

// Ordinary GGML compute buffers for any SSD-backed graph. The model may
// check node placement between these two phases, but admission, page touching
// and unified device/host budgeting use the same path for every frontend.
inline bool llama_ssd_prepare_compute_graph(ggml_backend_sched_t sched, ggml_cgraph * graph,
        std::vector<size_t> & required, const std::function<void()> & note_memory_change) {
    ggml_backend_sched_set_auto_reserve(sched, false);
    ggml_backend_sched_set_host_prefault(sched, llama_host_page_size());
    // The existing size probe may release an undersized buffer. Invalidate
    // learning before that known free, including another context's interval.
    const int count = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < count; ++i) {
        auto * backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_sched_get_buffer_size(sched, backend)) {
            if (note_memory_change) { note_memory_change(); }
            break;
        }
    }
    required.assign(size_t(count), 0);
    return ggml_backend_sched_prepare_graph(sched, graph, required.data());
}

inline bool llama_ssd_reserve_prepared_compute_graph(ggml_backend_sched_t sched, ggml_cgraph * graph,
        const std::vector<size_t> & required, llama_ssd_cpu_sink_runtime & runtime,
        uint64_t pages, const std::function<void()> & admitted) {
    uint64_t host_bytes = 0, device_bytes = 0;
    std::map<ggml_backend_dev_t, uint64_t> shared_bytes; // the growth on each device that shares the host's memory
    for (size_t i = 0; i < required.size(); ++i) {
        auto * backend = ggml_backend_sched_get_backend(sched, int(i));
        // Query AFTER the probe: it can have released chunks even when the
        // replacement's total bytes fit inside the previous aggregate size.
        if (required[i] > ggml_backend_sched_get_buffer_size(sched, backend)) {
            const bool host = ggml_backend_buft_is_host(ggml_backend_sched_get_buffer_type(sched, backend));
            auto & bytes = host ? host_bytes : device_bytes;
            if (required[i] > UINT64_MAX - bytes) {
                ggml_backend_sched_reset(sched);
                return false;
            }
            bytes += required[i];
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            if (!host && dev && ssd::gpu::shares_host_memory(dev)) {
                shared_bytes[dev] += required[i];
            }
        }
    }
    auto room = runtime.take_room(host_bytes, device_bytes, pages);
    if (!room) {
        const auto & observed = room.value.observation();
        LLAMA_LOG_ERROR("%s: host budget refused the graph's %.1f MiB on the host and %.1f MiB on devices (%.1f MiB short "
                "of the limits, %.1f MiB left in the envelope): %s\n", __func__, host_bytes/1048576.0,
                device_bytes/1048576.0, observed.limits_shortage/1048576.0, observed.cgroup_surplus/1048576.0,
                room.error.c_str());
        ggml_backend_sched_reset(sched);
        return false;
    }
    // A device that shares the host's memory has a limit of its own beside the host's: Metal keeps at most its
    // recommended working set resident, and past it a command buffer fails when it runs, though the allocation went
    // through. So the graph's growth on such a device fits what the device reports free, once the host's room is taken
    // (where the GPU tier is on unified memory, it has given back its blocks by then); a graph that does not is
    // refused as one that gets no memory. A discrete device's allocation fails by itself when the device is full.
    for (const auto & [dev, bytes] : shared_bytes) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0 && bytes > free) {
            LLAMA_LOG_ERROR("%s: %s refused: the graph needs %.1f MiB more of it, %.1f of %.1f MiB are free\n",
                __func__, ggml_backend_dev_name(dev), bytes / 1048576.0, free / 1048576.0, total / 1048576.0);
            ggml_backend_sched_reset(sched);
            return false;
        }
    }
    // the room is taken, the pages the graph gathers among it: what reads them may start
    if (admitted) { admitted(); }
    if (!ggml_backend_sched_reserve_prepared(sched, graph)) { return false; }
    // New host COMPUTE chunks have already been touched by the allocator.
    room.value.commit();
    return true;
}
