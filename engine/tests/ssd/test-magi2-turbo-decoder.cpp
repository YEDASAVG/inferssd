// SPDX-License-Identifier: Apache-2.0
#include "../../src/models/magi2-turbo-decoder.h"
#include "../../src/models/magi2-turbo-output.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

namespace {
void require(bool ok, const char * message) {
    if (!ok) { std::fprintf(stderr, "test-magi2-turbo-decoder: %s\n", message); std::exit(1); }
}

void topology(int W, int H, int T, bool first, bool request = false) {
    auto * ctx = ggml_init({64u << 20, nullptr, true});
    require(ctx != nullptr, "metadata context");
    std::map<std::string, ggml_tensor *> parameters;
    std::set<std::string> used;
    for (const auto & spec : llama_magi2::turbo_decoder_parameter_specs()) {
        int64_t ne[4] = {1,1,1,1};
        std::reverse_copy(spec.shape.begin(), spec.shape.end(), ne);
        auto * t = ggml_new_tensor(ctx, GGML_TYPE_F32, int(spec.shape.size()), ne);
        ggml_set_name(t, spec.name.c_str());
        parameters.emplace(spec.name, t);
    }
    auto lookup = [&](const std::string & name) -> ggml_tensor * {
        auto it = parameters.find(name);
        if (it == parameters.end()) { return nullptr; }
        used.insert(name);
        return it->second;
    };
    ggml_tensor * y = nullptr;
    int64_t expected_t = 4*T-(first ? 3 : 0);
    if (request) {
        // From exactly the native denoiser's packed latent, the second
        // official 7/7 window with both context sides and output crop.
        llama_magi2::turbo_window_plan plan;
        llama_magi2::turbo_window win;
        require(llama_magi2::plan_turbo_windows(T, plan) && llama_magi2::get_turbo_window(plan, 1, win),
                "request window plan");
        auto * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 48, int64_t(W)*H*T);
        auto * x = llama_magi2::turbo_packed_video_to_decoder_layout(ctx, packed, W,H,T);
        auto * mean = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 48);
        auto * inverse_std = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 48);
        y = llama_magi2::build_turbo_video_window(ctx, x, mean, inverse_std, win, lookup, 4);
        expected_t = win.output_count;
    } else {
        auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, T, 48);
        y = llama_magi2::build_turbo_decoder_window(ctx, x, first, lookup, 4);
    }
    require(y && y->ne[0] == 16*W && y->ne[1] == 16*H &&
            y->ne[2] == expected_t && y->ne[3] == 3, "complete decoder output geometry");
    require(parameters.size() == 80 && used.size() == parameters.size(), "decoder did not use every EMA tensor");
    auto * graph = ggml_new_graph_custom(ctx, 32768, false);
    ggml_build_forward_expand(graph, y);
    require(ggml_graph_n_nodes(graph) > 0, "complete decoder graph");
    std::printf("turbo topology %dx%dx%d first=%d: %zu EMA tensors, %d graph nodes, output %lldx%lldx%lld; metadata only\n",
        W, H, T, int(first), used.size(), ggml_graph_n_nodes(graph),
        (long long)y->ne[0], (long long)y->ne[1], (long long)y->ne[2]);
    ggml_free(ctx);
}

void stage_topology() {
    // Largest 272p middle window. The production session reuses its
    // existing 4096-node scheduler, not the monolithic 10500-node graph.
    int64_t w=30, h=17, t=9, c=48;
    int largest = 0;
    for (int i = 0; i < 7; ++i) {
        auto * ctx = ggml_init({64u << 20, nullptr, true});
        require(ctx != nullptr, "stage metadata context");
        std::map<std::string, ggml_tensor *> params;
        for (const auto & spec : llama_magi2::turbo_decoder_parameter_specs()) {
            int64_t ne[4] = {1,1,1,1};
            std::reverse_copy(spec.shape.begin(),spec.shape.end(),ne);
            params.emplace(spec.name,ggml_new_tensor(ctx,GGML_TYPE_F32,int(spec.shape.size()),ne));
        }
        const auto lookup = [&](const std::string & name) -> ggml_tensor * {
            auto it = params.find(name);
            return it == params.end() ? nullptr : it->second;
        };
        auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,w,h,t,c);
        auto * y = llama_magi2::build_turbo_decoder_stage(ctx,x,
                static_cast<llama_magi2::turbo_decoder_stage>(i),false,lookup,4);
        require(y != nullptr, "272p stage geometry");
        auto * graph = ggml_new_graph_custom(ctx,32768,false);
        ggml_build_forward_expand(graph,y);
        const int n = ggml_graph_n_nodes(graph);
        largest = std::max(largest,n);
        require(n+16 <= 4096, "stage exceeds existing scheduler capacity including output copy");
        w=y->ne[0]; h=y->ne[1]; t=y->ne[2]; c=y->ne[3];
        ggml_free(ctx);
    }
    require(w==480 && h==272 && t==36 && c==3, "272p staged output geometry");
    std::printf("turbo 272p middle-window max stage nodes=%d (existing scheduler capacity=4096); metadata only\n",largest);
}

template<size_t N>
void compare(ggml_tensor * t, const std::array<float, N> & expected, const char * name) {
    require(t && ggml_is_contiguous(t) && ggml_nbytes(t) == N*sizeof(float), "fixture extent");
    std::array<float, N> actual{};
    ggml_backend_tensor_get(t, actual.data(), 0, ggml_nbytes(t));
    for (size_t i = 0; i < N; ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i]-expected[i]) > 1e-5f) {
            std::fprintf(stderr, "%s mismatch %zu: %g expected %g\n", name, i, actual[i], expected[i]);
            std::exit(1);
        }
    }
}

void primitives(ggml_backend_t backend) {
    auto * ctx = ggml_init({2u << 20, nullptr, true});
    require(ctx != nullptr, "metadata context");
    auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 2, 2);
    auto * phases = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 2, 4);
    ggml_set_input(x); ggml_set_input(phases);
    auto * norm = llama_magi2::build_turbo_channel_norm(ctx, x, 1e-8f);
    auto * first = llama_magi2::build_turbo_temporal_unpack(ctx, phases, true);
    auto * later = llama_magi2::build_turbo_temporal_unpack(ctx, phases, false);
    require(norm && first && later && first->ne[2] == 3 && later->ne[2] == 4 && later->ne[3] == 2,
            "norm/temporal shape");
    ggml_set_output(norm); ggml_set_output(first); ggml_set_output(later);
    if (later->view_src) { ggml_set_output(later->view_src); }
    auto * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, norm);
    ggml_build_forward_expand(graph, first);
    ggml_build_forward_expand(graph, later);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, node)) {
            std::fprintf(stderr, "%s lacks required op %s\n", ggml_backend_name(backend), ggml_op_desc(node));
            std::exit(1);
        }
    }
    auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(alloc && ggml_gallocr_alloc_graph(alloc, graph), "native graph allocation");
    const std::array<float, 8> input{1,2,3,4, 2,0,-1,-2};
    const std::array<float, 16> phase{0,1,2,3, 10,11,12,13, 20,21,22,23, 30,31,32,33};
    ggml_backend_tensor_set(x, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(phases, phase.data(), 0, sizeof(phase));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native graph compute");
    std::array<float, 8> expected{};
    for (size_t i = 0; i < 4; ++i) {
        const float scale = 1.0f/std::sqrt(0.5f*(input[i]*input[i]+input[4+i]*input[4+i])+1e-8f);
        expected[i] = input[i]*scale; expected[4+i] = input[4+i]*scale;
    }
    compare(norm, expected, "channel RMSNorm");
    compare(first, std::array<float, 12>{20,21,2,3,22,23, 30,31,12,13,32,33}, "first temporal crop");
    compare(later, std::array<float, 16>{0,1,20,21,2,3,22,23, 10,11,30,31,12,13,32,33}, "temporal phases");
    std::printf("turbo %s channel RMSNorm and temporal phases OK\n", ggml_backend_name(backend));
    ggml_gallocr_free(alloc); ggml_free(ctx);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && !(argc == 3 && std::strcmp(argv[1], "--device") == 0)) {
        std::fprintf(stderr, "usage: %s [--device <GGML device name>]\n", argv[0]); return 1;
    }
    // Model metadata only: true 272p middle chunk and minimal first chunk.
    topology(1,1,1,true);
    topology(30,17,32,false,true);
    stage_topology();
    ggml_backend_t backend = nullptr;
    if (argc == 1 || std::strcmp(argv[2], "CPU") == 0) {
        backend = ggml_backend_cpu_init();
    } else {
        ggml_backend_load_all();
        backend = ggml_backend_init_by_name(argv[2], nullptr);
    }
    require(backend != nullptr, "requested native backend unavailable");
    if (ggml_backend_is_cpu(backend)) { ggml_backend_cpu_set_n_threads(backend, 1); }
    primitives(backend);
    ggml_backend_free(backend);
}
