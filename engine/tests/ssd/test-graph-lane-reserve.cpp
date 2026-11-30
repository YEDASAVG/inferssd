// SPDX-License-Identifier: Apache-2.0
// Test pre-I/O reservation in the real shared graph lane, using a CPU backend
// solely for the host-pointer import. No expert weights, GPU or read ring.
#include "declared-layout.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "gpu/graph-lane.h"
#include "host/arbiter.h"
#include "runtime-services.h"
#if defined(__APPLE__) || defined(_WIN32)
#include "host/ledger-native.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace {
constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t pass_budget = 96 * MiB;
constexpr int width = 256, hidden = 1280;
constexpr int large_pass = 81920, small_pass = 16384;

void require(bool condition, const char * what) {
    if (!condition) {
        std::fprintf(stderr, "test-graph-lane-reserve: %s\n", what);
        std::exit(1);
    }
}

#if defined(__APPLE__) || defined(_WIN32)
uint64_t process_use() {
    uint64_t bytes = 0;
    require(ssd::host::native::process_use(bytes), "native process memory query");
    return bytes;
}
#endif

struct trace {
    ssd::host::context_client * client = nullptr;
    decltype(ggml_backend_device_i::buffer_from_host_ptr) original_import = nullptr;
    uint64_t output_bytes = 0;
    size_t import_bytes = 0;
    unsigned imports = 0;
    bool refuse = false;
#if defined(__APPLE__)
    uint64_t usage_at_import = 0;
#endif
};
trace * active = nullptr; // test-local hook, called synchronously by reserve_pass

ggml_backend_buffer_t observe_import(ggml_backend_dev_t dev, void * ptr, size_t bytes, size_t max_tensor_size) {
    auto & t = *active;
    ++t.imports;
    t.import_bytes = bytes;
    const auto state = t.client->state();
    require(bool(state) && state.value.pending_bytes == bytes + t.output_bytes,
        "the joint scratch/output ticket must remain pending during import");
#if defined(__APPLE__)
    t.usage_at_import = process_use();
#endif
    return t.refuse ? nullptr : t.original_import(dev, ptr, bytes, max_tensor_size);
}
} // namespace

int main() {
    const auto cpu = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(ggml_backend_cpu_init(), ggml_backend_free);
    require(bool(cpu), "CPU backend initialization");
    const auto provider = ssd::gpu::graph_lane_provider();
    // Use a private device descriptor so the import hook cannot change the actual CPU backend's registration.
    ggml_backend_dev_t original = ggml_backend_get_device(cpu.get());
    ggml_backend_device device = *original;
    trace t;
    active = &t;
    t.original_import = device.iface.buffer_from_host_ptr;
    require(t.original_import != nullptr, "CPU host-pointer import");
    device.iface.buffer_from_host_ptr = observe_import;
    cpu->device = &device;
    const int ordinal = provider->device_ordinal(cpu.get());
    cpu->device = original;
    require(ordinal >= 0, "graph lane refused test device");

#if defined(__APPLE__) || defined(_WIN32)
    const auto owner = std::make_shared<ssd::host::process_arbiter>();
#else
    // Leave the same pass budget as on native platforms after the arbiter's cgroup reserve.
    const auto owner = std::make_shared<ssd::host::process_arbiter>([](const std::string & path, std::string & out) {
        if (path == "/proc/self/cgroup") { out = "0::/fixture\n"; }
        else if (path == "/sys/fs/cgroup/fixture/memory.max") {
            const ssd::host::client_config defaults;
            out = std::to_string(defaults.reserve_bytes + pass_budget);
        }
        else if (path == "/sys/fs/cgroup/fixture/memory.current") { out = "0"; }
        else if (path == "/sys/fs/cgroup/fixture/memory.stat") { out = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n"; }
        else if (path == "/proc/meminfo") { out = "MemAvailable: 8388608 kB\n"; }
        else { return false; }
        return true;
    });
#endif
    auto client = owner->make_client();
    require(bool(client), "host client");
    t.client = client.value.get();
    ssd::runtime_services services;
    services.host = t.client;
    services.gpu = provider;
    services.gpu_device = ordinal;
    char error[512] = {};
    auto lane = std::unique_ptr<void, decltype(provider->api->destroy)>(
        provider->settings->create(nullptr, &services, error, sizeof(error)), provider->api->destroy);
    require(bool(lane), error);
    declared_layout layout(width, hidden, 1, {{GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16}});
    layout.formats[0].output_inner_roles = 7;
    require(!provider->api->declare(lane.get(), &layout.c, error, sizeof(error)), error);
    ssd_vram_request request = {};
    int slot = -2;
    require(!provider->prefill->prepare(lane.get(), &request, 1, &slot, error, sizeof(error)), error);
    ssd_vram_prefill_lane info = {};
    provider->prefill->lane(lane.get(), &info);
    require(info.engine == SSD_VRAM_PREFILL_ENGINE_BATCHED && slot == -1, "unsupported test layout");

    ssd::host::client_config config;
#if defined(__APPLE__) || defined(_WIN32)
    // Both the ~30 MiB scratch and ~80 MiB output fit alone, but not together.
    config.budget_bytes = process_use() + pass_budget;
#endif
    require(bool(t.client->configure(config)), "configure host budget");
    const auto output_bytes = [](int rows) { return uint64_t(rows) * (width * sizeof(float) + sizeof(uint8_t)); };
    {
        auto only_output = t.client->take(output_bytes(large_pass));
        require(bool(only_output), "large output must fit alone");
        only_output.value.cancel();
    }
    auto reserve = [&](int rows, bool ready) {
        t.output_bytes = output_bytes(rows);
        require(!provider->elastic->reserve_accumulate(lane.get(), rows, 1, error, sizeof(error)), error);
        require(bool(provider->prefill->transient_available(lane.get())) == ready, "unexpected lane availability");
        const auto state = t.client->state();
        require(bool(state) && state.value.pending_bytes == 0, "reservation leaked a pending ticket");
    };
    reserve(large_pass, false);
    require(t.imports == 0, "over-budget pass allocated/imported scratch before refusing the whole pass");

    // Import failure must release the partial reservation and leave the optional lane unavailable before any I/O.
#if defined(__APPLE__)
    const uint64_t before_scratch = process_use();
#endif
    t.refuse = true;
    reserve(small_pass, false);
    require(t.imports == 1 && t.import_bytes > 16 * MiB && t.import_bytes + output_bytes(small_pass) < pass_budget,
        "import failure was not exercised");
#if defined(__APPLE__)
    require(t.usage_at_import + 4 * MiB >= before_scratch + t.import_bytes,
        "scratch was not first-touched before import");
#endif

    // The same smaller reservation now succeeds, including accumulator pages, with no outstanding ticket.
    t.refuse = false;
    reserve(small_pass, true);
    require(t.imports == 2, "import was not retried after failure");
#if defined(__APPLE__)
    require(process_use() + 4 * MiB >= t.usage_at_import + output_bytes(small_pass),
        "accumulator was not first-touched before the pass became ready");
#endif
    reserve(small_pass / 2, true);
    require(t.imports == 2, "smaller pass unexpectedly replaced reserved work");
    require(!provider->elastic->phase_complete(lane.get(), true, error, sizeof(error)), error);
    require(!provider->prefill->transient_available(lane.get()), "released pass still available");
    std::printf("GRAPH_LANE_RESERVE_PASS imports=%u scratch=%zu output=%llu\n", t.imports, t.import_bytes,
        (unsigned long long) output_bytes(small_pass));
    return 0;
}
