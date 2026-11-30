// SPDX-License-Identifier: Apache-2.0
#include "magi2-turbo-runtime.h"

#if defined(LLAMA_SSD_STORE)
#include "magi2-turbo-output.h"
#include "ssd/sequential-graph.h"
#include "ssd/resident-tensors.h"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace llama_magi2 {
namespace {
constexpr size_t graph_nodes = 4096;
constexpr int64_t element_limit = std::numeric_limits<int>::max()/int64_t(sizeof(float));
using dims = std::array<int64_t, 4>;

size_t elements(const dims & d) {
    int64_t n = 1;
    for (auto v : d) {
        if (v <= 0 || v > element_limit/n) { throw std::invalid_argument("Turbo activation extent"); }
        n *= v;
    }
    return size_t(n);
}

std::array<dims, 8> shapes(int64_t w, int64_t h, int64_t t, bool first) {
    if (w <= 0 || h <= 0 || t <= 0 || w > element_limit/16 ||
            h > element_limit/16 || t > element_limit/4) {
        throw std::invalid_argument("Turbo window geometry");
    }
    const auto t1 = 2*t-(first ? 1 : 0), t2 = 2*t1-(first ? 1 : 0);
    return {dims{w,h,t,48}, dims{w,h,t,512}, dims{w,h,t,512},
            dims{2*w,2*h,t1,512}, dims{4*w,4*h,t2,256}, dims{8*w,8*h,t2,128},
            dims{8*w,8*h,t2,64}, dims{16*w,16*h,t2,3}};
}

void note(llama_ssd_cpu_sink_runtime & runtime) {
    if (runtime.services.host) { (void) runtime.services.host->note_known_memory_change(); }
}

struct memory_scope {
    llama_ssd_cpu_sink_runtime & runtime;
    ~memory_scope() { note(runtime); }
};


void merge(turbo_decode_stats & dst, const turbo_decode_stats & src) {
    dst.graph_wall_us += src.graph_wall_us;
    dst.readback_us += src.readback_us;
    dst.stages += src.stages;
    dst.peak_persistent_bytes = std::max(dst.peak_persistent_bytes, src.peak_persistent_bytes);
    dst.peak_graph_bytes = std::max(dst.peak_graph_bytes, src.peak_graph_bytes);
}

} // namespace

struct turbo_native_weights {
    llama_ssd_admitted_tensor_set resident;
};

std::shared_ptr<turbo_native_weights> load_turbo_native_weights(
        llama_ssd_cpu_sink_runtime & runtime, ggml_backend_t target, const std::string & manifest) {
    if (!target || manifest.empty() || !runtime.services.host) { throw std::invalid_argument("Turbo native resident context"); }
    auto opened = ssd::store::source_index::open_safetensors(manifest, {}, turbo_decoder_parameter_specs());
    if (!opened) { throw std::runtime_error("Turbo verified source: " + opened.error); }
    auto weights = std::make_shared<turbo_native_weights>();
    weights->resident = llama_ssd_materialize_resident_set(*opened.value, turbo_decoder_parameter_specs(),
            ggml_backend_get_default_buffer_type(target),
            [&](uint64_t host, uint64_t device) { return runtime.take_room(host, device); },
            [&] { note(runtime); });
    return weights;
}

turbo_parameter_lookup turbo_native_weight_lookup(const std::shared_ptr<turbo_native_weights> & weights) {
    return [weights](const std::string & name) -> ggml_tensor * {
        return weights ? weights->resident.get(name.c_str()) : nullptr;
    };
}

turbo_decode_stats run_turbo_native_window(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target, const turbo_parameter_lookup & lookup,
        int64_t w, int64_t h, int64_t t, bool first,
        const float * input, size_t input_elements, float * output, size_t output_elements,
        int64_t tile, const turbo_decode_progress & progress) {
    if (!sched || !target || !runtime.services.host || !lookup || !input || !output || tile <= 0) {
        throw std::invalid_argument("Turbo decoder requires the existing native context and admitted spans");
    }
    const auto dims_set = shapes(w,h,t,first);
    if (input_elements != elements(dims_set.front()) || output_elements != elements(dims_set.back())) {
        throw std::invalid_argument("Turbo window span extent");
    }
    constexpr std::array<turbo_decoder_stage,7> stages{
        turbo_decoder_stage::input,turbo_decoder_stage::mid,turbo_decoder_stage::up0,
        turbo_decoder_stage::up1,turbo_decoder_stage::up2,turbo_decoder_stage::up3,turbo_decoder_stage::output};
    const auto observed = llama_ssd_run_native_stages(runtime,sched,target,
        dims_set.data(),dims_set.size(),graph_nodes,input,input_elements,output,output_elements,
        [&](ggml_context * ctx,ggml_tensor * x,size_t i) {
            return build_turbo_decoder_stage(ctx,x,stages[i],first,lookup,tile);
        },
        [&](size_t i,uint64_t us) { if (progress) { progress(0,stages[i],us); } });
    turbo_decode_stats stats{observed.graph_wall_us,observed.readback_us,observed.stages,
                             observed.peak_persistent_bytes,observed.peak_graph_bytes};
    return stats;
}

turbo_decode_stats run_turbo_native_video(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target, const std::string & manifest,
        int64_t w, int64_t h, int64_t t, const float * packed, size_t packed_elements,
        uint8_t * rgb, size_t rgb_bytes, int64_t tile, const turbo_decode_progress & progress) {
    turbo_window_plan plan;
    if (!packed || !rgb || !plan_turbo_windows(t, plan) || packed_elements != elements({w,h,t,48}) ||
            w > element_limit/16 || h > element_limit/16 ||
            rgb_bytes != elements({16*w,16*h,plan.output_frames,3})) {
        throw std::invalid_argument("Turbo complete video extent");
    }
    memory_scope memory{runtime};
    auto weights = load_turbo_native_weights(runtime, target, manifest);
    auto lookup = turbo_native_weight_lookup(weights);
    size_t max_in = 0, max_out = 0, max_crop = 0;
    for (int64_t i = 0; i < plan.window_count; ++i) {
        turbo_window win;
        if (!get_turbo_window(plan, i, win)) { throw std::runtime_error("Turbo window plan"); }
        max_in = std::max(max_in, elements({w,h,win.latent_count,48}));
        max_out = std::max(max_out, elements({16*w,16*h,win.decoded_count,3}));
        max_crop = std::max(max_crop, elements({16*w,16*h,win.output_count,3}));
    }
    auto room = runtime.take_room((max_in+max_out+max_crop)*sizeof(float), 0);
    if (!room) { throw std::runtime_error("Turbo video staging admission: " + room.error); }
    std::vector<float> latents(max_in), decoded(max_out), cropped(max_crop);
    room.value.commit();
    const auto & mean = turbo_latent_mean();
    const auto & inverse = turbo_latent_inverse_std();
    const size_t plane = size_t(w)*size_t(h), pixels = size_t(16*w)*size_t(16*h);
    turbo_decode_stats stats;
    for (int64_t i = 0; i < plan.window_count; ++i) {
        turbo_window win;
        if (!get_turbo_window(plan, i, win)) { throw std::runtime_error("Turbo window plan"); }
        // The denoiser result is host-packed by row. Materialize only this
        // decoder input window into the admitted staging bank.
        for (int64_t c = 0; c < 48; ++c) for (int64_t f = 0; f < win.latent_count; ++f) {
            const auto original = std::min(t-1, win.latent_begin+f);
            for (size_t p = 0; p < plane; ++p) {
                latents[(size_t(c)*size_t(win.latent_count)+size_t(f))*plane+p] =
                    packed[(size_t(original)*plane+p)*48+size_t(c)]/inverse[size_t(c)] + mean[size_t(c)];
            }
        }
        const auto observed = run_turbo_native_window(runtime, sched, target, lookup, w,h,win.latent_count,win.first,
            latents.data(), elements({w,h,win.latent_count,48}), decoded.data(),
            elements({16*w,16*h,win.decoded_count,3}), tile,
            [&](size_t, turbo_decoder_stage stage, uint64_t us) { if (progress) { progress(size_t(i), stage, us); } });
        merge(stats, observed);
        const size_t n = size_t(win.output_count)*pixels;
        for (size_t c = 0; c < 3; ++c) {
            const size_t offset = (c*size_t(win.decoded_count)+size_t(win.output_begin))*pixels;
            std::copy_n(decoded.data()+offset, n, cropped.data()+c*n);
        }
        size_t byte_offset = 0, byte_count = 0;
        if (!turbo_window_rgb8_span(win,16*w,16*h,rgb_bytes,byte_offset,byte_count) ||
                !turbo_rgb8(cropped.data(), 3*n, 16*w,16*h,win.output_count,rgb+byte_offset,byte_count)) {
            throw std::runtime_error("Turbo window RGB8 output");
        }
    }
    return stats;
}
} // namespace llama_magi2
#endif
