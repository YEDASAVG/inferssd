// SPDX-License-Identifier: Apache-2.0
#include "../../src/models/magi2-turbo-runtime.h"
#include "../../src/models/magi2-turbo-output.h"
#include "llama.h"
#include "../../src/ssd/cpu-runtime.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/settings/settings.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

static void require(bool ok, const char * msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

int main(int argc, char ** argv) {
    if (argc != 2 && !(argc == 3 && std::strcmp(argv[2], "--official-window") == 0)) {
        std::fprintf(stderr, "usage: %s <converted-full-EMA-manifest> [--official-window]\n", argv[0]);
        return 1;
    }
    try {
        auto * cpu = ggml_backend_cpu_init();
        require(cpu != nullptr, "CPU init");
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu_owner(cpu, ggml_backend_free);
        ggml_backend_cpu_set_n_threads(cpu, 1);
        ggml_backend_t backends[] = {cpu};
        ggml_backend_buffer_type_t bufts[] = {ggml_backend_cpu_buffer_type()};
        std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
            ggml_backend_sched_new(backends, bufts, 1, 4096, false, false), ggml_backend_sched_free);
        require(bool(sched), "native CPU scheduler");
        auto configured = ssd::settings::parse("", "");
        require(bool(configured), "settings");
        // Same shared host arbiter and native CPU API. The fixture does not
        // invoke a routed expert or create an SSD sink/read ring.
        auto arbiter = std::make_shared<ssd::host::process_arbiter>();
        auto client = arbiter->make_client();
        require(bool(client), "host admission client");
        ssd::runtime_services services{};
        services.host = client.value.get();
        std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(
            ggml_init({ggml_tensor_overhead()*4, nullptr, true}), ggml_free);
        std::array<ggml_tensor *, 3> roles{};
        for (size_t i = 0; i < roles.size(); ++i) {
            roles[i] = ggml_new_tensor_3d(metadata.get(), GGML_TYPE_F32, 2, 2, 1);
            ggml_set_name(roles[i], "fixture_unread_expert");
        }
        ssd::store::source_view unread;
        unread.resolve = [](void *, const char *, int, size_t n, int64_t, int * fd,
                           uint64_t * offset, size_t * logical) noexcept {
            *fd = 0; *offset = 0; *logical = n; return true;
        };
        const std::vector<ssd::store::expert_layout::routed_layer> routed{{0, {roles[0], roles[1], roles[2]}}};
        llama_ssd_cpu_sink_runtime runtime(1, routed, configured.value, services, unread);
        runtime.bind_provider(ggml_backend_cpu_reg());
        if (argc == 3) {
            // Whole official 7/7 padding, decoder, crop and RGB8 request
            // for W=H=1, T=1 normalized latent (padded to T=7).
            std::array<float,48> latent{};
            for (size_t i = 0; i < latent.size(); ++i) { latent[i] = float(int(i%7)-3)*0.05f; }
            std::array<uint8_t,16*16*3> rgb{};
            auto stats = llama_magi2::run_turbo_native_video(runtime, sched.get(), cpu, argv[1],
                1,1,1,latent.data(),latent.size(),rgb.data(),rgb.size(),4,
                [](size_t win, llama_magi2::turbo_decoder_stage s, uint64_t us) {
                    std::printf("official window %zu stage %d: %llu us graph wall\n", win, int(s), (unsigned long long)us);
                    std::fflush(stdout);
                });
            require(stats.stages == 7, "official padded window stages");
            uint64_t hash = 1469598103934665603ull;
            unsigned total = 0;
            for (auto byte : rgb) { hash = (hash ^ byte)*1099511628211ull; total += byte; }
            require(total > 0 && total < 255*rgb.size(), "nontrivial RGB output");
            require(runtime.calls == 0 && runtime.read_requests == 0, "unexpected expert execution");
            std::printf("real EMA official padded 7/7 native CPU window: 16x16x1 RGB, pixel_sum=%u fnv=%016llx stages=%llu graph_wall_us=%llu readback_us=%llu persistent=%zu graph_peak=%zu\n",
                total,(unsigned long long)hash,(unsigned long long)stats.stages,(unsigned long long)stats.graph_wall_us,
                (unsigned long long)stats.readback_us,stats.peak_persistent_bytes,stats.peak_graph_bytes);
            return 0;
        }
        auto weights = llama_magi2::load_turbo_native_weights(runtime, cpu, argv[1]);
        auto lookup = llama_magi2::turbo_native_weight_lookup(weights);
        // Small *complete decoder chunk*, not an official 7/7 Preview request.
        // Real 80 EMA parameters, W=H=T=1, one CPU thread.
        std::array<float,48> latent{};
        for (size_t i = 0; i < latent.size(); ++i) { latent[i] = float(int(i%7)-3)*0.05f; }
        std::array<float,16*16*3> output{};
        const auto stats = llama_magi2::run_turbo_native_window(runtime, sched.get(), cpu, lookup,
            1,1,1,true,latent.data(),latent.size(),output.data(),output.size(),4,
            [](size_t, llama_magi2::turbo_decoder_stage s, uint64_t us) {
                std::printf("Turbo stage %d: %llu us graph wall\n", int(s), (unsigned long long)us);
                std::fflush(stdout);
            });
        require(stats.stages == 7, "all seven stages");
        double sum = 0, sq = 0;
        for (float x : output) {
            require(std::isfinite(x), "nonfinite full decoder output");
            sum += x; sq += double(x)*x;
        }
        require(sq > 0, "zero full decoder output");
        std::array<uint8_t,16*16*3> rgb{};
        require(llama_magi2::turbo_rgb8(output.data(),output.size(),16,16,1,rgb.data(),rgb.size()), "RGB8");
        std::printf("real EMA complete native CPU decode chunk 1x1x1: output 16x16x1 RGB, sum=%.9g square_sum=%.9g stages=%llu graph_wall_us=%llu readback_us=%llu persistent=%zu graph_peak=%zu\n",
            sum,sq,(unsigned long long)stats.stages,(unsigned long long)stats.graph_wall_us,
            (unsigned long long)stats.readback_us,stats.peak_persistent_bytes,stats.peak_graph_bytes);
        require(runtime.calls == 0 && runtime.read_requests == 0, "unexpected expert execution");
        return 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "test-magi2-turbo-runtime: %s\n", ex.what());
        return 1;
    }
}
