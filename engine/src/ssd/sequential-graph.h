// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ssd/compute-graph.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// Common sequential dense-model graph seam: caller's one existing scheduler,
// resident tensors and SSD admission. Model adapters provide only tensor
// shapes and graph builders. Intermediate activations use two bank allocations
// and graph buffers use the same prepared/reserve path as the denoiser.
using llama_ssd_stage_dims = std::array<int64_t, 4>;
struct llama_ssd_stage_stats {
    uint64_t graph_wall_us = 0, readback_us = 0, stages = 0;
    size_t peak_persistent_bytes = 0, peak_graph_bytes = 0;
};

inline size_t llama_ssd_stage_elements(const llama_ssd_stage_dims & d) {
    constexpr int64_t limit = std::numeric_limits<int>::max()/int64_t(sizeof(float));
    int64_t n = 1;
    for (auto v : d) {
        if (v <= 0 || v > limit/n) { throw std::invalid_argument("native stage activation extent"); }
        n *= v;
    }
    return size_t(n);
}

inline void llama_ssd_stage_note_memory(llama_ssd_cpu_sink_runtime & runtime) {
    if (runtime.services.host) { (void) runtime.services.host->note_known_memory_change(); }
}

using llama_ssd_stage_builder = std::function<ggml_tensor *(ggml_context *, ggml_tensor *, size_t)>;
using llama_ssd_stage_progress = std::function<void(size_t, uint64_t)>;

inline llama_ssd_stage_stats llama_ssd_run_native_stages(
        llama_ssd_cpu_sink_runtime & runtime, ggml_backend_sched_t sched, ggml_backend_t target,
        const llama_ssd_stage_dims * dims, size_t count, size_t graph_nodes,
        const float * input, size_t input_elements, float * output, size_t output_elements,
        const llama_ssd_stage_builder & build, const llama_ssd_stage_progress & progress = {}) {
    if (!sched || !target || !runtime.services.host || !dims || count < 2 || !graph_nodes ||
            !build || !input || !output || input_elements != llama_ssd_stage_elements(dims[0]) ||
            output_elements != llama_ssd_stage_elements(dims[count-1])) {
        throw std::invalid_argument("native staged graph request spans/context");
    }
    auto * buft = ggml_backend_sched_get_buffer_type(sched, target);
    if (!buft) { throw std::invalid_argument("native stage target missing from scheduler"); }
    const bool host = ggml_backend_buft_is_host(buft);
    struct memory_guard {
        llama_ssd_cpu_sink_runtime & runtime;
        ~memory_guard() { llama_ssd_stage_note_memory(runtime); }
    } memory{runtime};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> store(
            ggml_init({ggml_tensor_overhead()*(count+8), nullptr, true}), ggml_free);
    if (!store) { throw std::runtime_error("native stage activation metadata"); }

    std::array<size_t,2> bank_size{};
    for (size_t i = 0; i < count; ++i) { bank_size[i%2] = std::max(bank_size[i%2], llama_ssd_stage_elements(dims[i])); }
    std::array<ggml_tensor *,2> bank{
        ggml_new_tensor_1d(store.get(), GGML_TYPE_F32, int64_t(bank_size[0])),
        ggml_new_tensor_1d(store.get(), GGML_TYPE_F32, int64_t(bank_size[1]))};
    std::vector<ggml_tensor *> view(count);
    for (size_t i = 0; i < count; ++i) {
        const auto & d = dims[i];
        const size_t nb1=size_t(d[0])*sizeof(float), nb2=nb1*size_t(d[1]), nb3=nb2*size_t(d[2]);
        view[i] = ggml_view_4d(store.get(), bank[i%2],d[0],d[1],d[2],d[3],nb1,nb2,nb3,0);
    }
    const auto persist = ggml_backend_alloc_ctx_tensors_from_buft_size(store.get(), buft);
    auto room = runtime.take_room(host ? persist : 0, host ? 0 : persist);
    if (!room) { throw std::runtime_error("native stage activation admission: " + room.error); }
    if (!host) {
        size_t free=0,total=0;
        ggml_backend_dev_memory(ggml_backend_get_device(target), &free,&total);
        if (total > 0 && persist > free) { throw std::runtime_error("native stage activation banks exceed target working set"); }
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors_from_buft(store.get(), buft), ggml_backend_buffer_free);
    if (!buffer) { throw std::runtime_error("native stage activation bank allocation"); }
    ggml_backend_buffer_clear(buffer.get(),0);
    room.value.commit();
    ggml_backend_tensor_set(view[0],input,0,ggml_nbytes(view[0]));

    llama_ssd_stage_stats stats;
    stats.peak_persistent_bytes = persist;
    for (size_t i=0; i+1<count; ++i) {
        const auto begin=ggml_time_us();
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ggml_tensor_overhead()*(graph_nodes+32)+ggml_graph_overhead_custom(graph_nodes,false),nullptr,true}),ggml_free);
        if (!ctx) { throw std::runtime_error("native stage graph metadata"); }
        struct sched_guard {
            ggml_backend_sched_t sched;
            ~sched_guard() {
                ggml_backend_sched_synchronize(sched);
                ggml_backend_sched_reset(sched);
            }
        } guard{sched};
        ggml_backend_sched_reset(sched);
        auto * y = build(ctx.get(),view[i],i);
        if (!y || !ggml_are_same_shape(y,view[i+1])) { throw std::runtime_error("native stage geometry " + std::to_string(i)); }
        auto * graph=ggml_new_graph_custom(ctx.get(),graph_nodes,false);
        ggml_build_forward_expand(graph,ggml_cpy(ctx.get(),y,view[i+1]));
        std::vector<size_t> required;
        if (!llama_ssd_prepare_compute_graph(sched,graph,required,[&] { llama_ssd_stage_note_memory(runtime); })) {
            throw std::runtime_error("native stage graph preparation " + std::to_string(i));
        }
        for (int n=0;n<ggml_graph_n_nodes(graph);++n) {
            auto * node=ggml_graph_node(graph,n);
            const auto op=node->op;
            if (op != GGML_OP_NONE && op != GGML_OP_VIEW && op != GGML_OP_RESHAPE &&
                    op != GGML_OP_PERMUTE && op != GGML_OP_TRANSPOSE &&
                    ggml_backend_sched_get_tensor_backend(sched,node) != target) {
                throw std::runtime_error(std::string("native stage falls back from requested target: ")+ggml_op_desc(node));
            }
        }
        if (!llama_ssd_reserve_prepared_compute_graph(sched,graph,required,runtime,UINT64_MAX,{}) ||
                !ggml_backend_sched_alloc_prepared(sched,graph)) {
            throw std::runtime_error("native stage graph admission " + std::to_string(i));
        }
        stats.peak_graph_bytes=std::max(stats.peak_graph_bytes,ggml_backend_sched_get_buffer_size(sched,target));
        if (ggml_backend_sched_graph_compute(sched,graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("native stage execution " + std::to_string(i));
        }
        const auto elapsed=uint64_t(ggml_time_us()-begin);
        stats.graph_wall_us+=elapsed;
        ++stats.stages;
        if (progress) { progress(i,elapsed); }
    }
    const auto read=ggml_time_us();
    ggml_backend_tensor_get(view.back(),output,0,ggml_nbytes(view.back()));
    stats.readback_us=uint64_t(ggml_time_us()-read);
    return stats;
}
