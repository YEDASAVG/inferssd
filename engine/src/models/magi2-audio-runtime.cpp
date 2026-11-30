// SPDX-License-Identifier: Apache-2.0
#include "magi2-audio-runtime.h"

#if defined(LLAMA_SSD_STORE)
#include "magi2-audio-source.h"
#include "magi2-audio-pcm.h"
#include "ssd/resident-tensors.h"
#include "ssd/sequential-graph.h"

#include <array>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace llama_magi2 {
namespace {
constexpr size_t graph_nodes = 4096;
constexpr size_t limit = size_t(std::numeric_limits<int>::max())/sizeof(float);
using dims = llama_ssd_stage_dims;

std::array<dims,8> audio_shapes(size_t l) {
    if (!l || l > limit/(2048*128)) { throw std::invalid_argument("Stable Audio latent length exceeds native stage extent"); }
    const int64_t n=int64_t(l);
    return {dims{n,64,1,1}, dims{n,2048,1,1}, dims{8*n,1024,1,1}, dims{64*n,512,1,1},
            dims{256*n,256,1,1}, dims{1024*n,128,1,1}, dims{2048*n,128,1,1}, dims{2048*n,2,1,1}};
}
struct memory_scope {
    llama_ssd_cpu_sink_runtime & runtime;
    ~memory_scope() { llama_ssd_stage_note_memory(runtime); }
};
} // namespace

magi2_audio_stats run_magi2_audio_native_raw(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target, const std::string & manifest,
        size_t l, const float * packed, size_t packed_elements,
        float * planar, size_t planar_elements, int64_t tile, const magi2_audio_progress & progress) {
    const auto shapes=audio_shapes(l);
    if (!runtime.services.host || !sched || !target || !packed || !planar || manifest.empty() || tile<=0 ||
            packed_elements!=llama_ssd_stage_elements(shapes.front()) ||
            planar_elements!=llama_ssd_stage_elements(shapes.back())) {
        throw std::invalid_argument("Stable Audio native request spans/context");
    }
    memory_scope memory{runtime};
    const auto start=ggml_time_us();
    const auto & specs=magi2_audio_decoder_specs();
    auto opened=ssd::store::source_index::open_safetensors(manifest,{},specs);
    if (!opened) { throw std::runtime_error("Stable Audio verified source: "+opened.error); }
    auto * buft=ggml_backend_sched_get_buffer_type(sched,target);
    if (!buft) { throw std::invalid_argument("Stable Audio target missing from native scheduler"); }
    auto weights=llama_ssd_materialize_resident_set(*opened.value,specs,buft,
            [&](uint64_t host,uint64_t device) { return runtime.take_room(host,device); },
            [&] { llama_ssd_stage_note_memory(runtime); });
    magi2_audio_stats stats;
    stats.resident_load_us=uint64_t(ggml_time_us()-start);
    stats.resident_bytes=ggml_backend_buffer_get_size(weights.buffer.get());
    const audio_parameter_lookup lookup=[&](const std::string & name) { return weights.get(name.c_str()); };

    // The denoiser output has channels contiguous within a row. Only the
    // admitted model input staging switches to time-inner Oobleck layout.
    auto host=runtime.take_room(packed_elements*sizeof(float),0);
    if (!host) { throw std::runtime_error("Stable Audio input staging admission: "+host.error); }
    std::vector<float> input(packed_elements);
    host.value.commit();
    for (size_t c=0;c<64;++c) for (size_t t=0;t<l;++t) {
        input[c*l+t]=packed[t*64+c]; // official rescale mean=0/std=1
    }
    constexpr std::array<magi2_audio_stage,7> stages{
        magi2_audio_stage::input,magi2_audio_stage::up0,magi2_audio_stage::up1,magi2_audio_stage::up2,
        magi2_audio_stage::up3,magi2_audio_stage::up4,magi2_audio_stage::output};
    const auto observed=llama_ssd_run_native_stages(runtime,sched,target,
            shapes.data(),shapes.size(),graph_nodes,input.data(),input.size(),planar,planar_elements,
            [&](ggml_context * ctx,ggml_tensor * x,size_t i) { return build_magi2_audio_stage(ctx,x,stages[i],lookup,tile); },
            [&](size_t i,uint64_t us) { if (progress) { progress(stages[i],us); } });
    stats.graph_wall_us=observed.graph_wall_us;
    stats.readback_us=observed.readback_us;
    stats.stages=observed.stages;
    stats.peak_persistent_bytes=observed.peak_persistent_bytes;
    stats.peak_graph_bytes=observed.peak_graph_bytes;
    stats.raw_samples_per_channel=2048*l;
    return stats;
}

magi2_audio_stats run_magi2_audio_native_pcm(llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t target, const std::string & manifest,
        size_t l,const float * packed,size_t packed_elements,float * stereo,size_t stereo_elements,
        int64_t tile,const magi2_audio_progress & progress) {
    const auto shapes=audio_shapes(l);
    const size_t raw_count=llama_ssd_stage_elements(shapes.back());
    if (!stereo || stereo_elements!=2*1764*l) { throw std::invalid_argument("Stable Audio stereo output extent"); }
    const size_t scratch_elements=magi2_audio_resample_scratch_elements(l);
    if (!scratch_elements || scratch_elements>(std::numeric_limits<size_t>::max()-raw_count*sizeof(float))/sizeof(std::complex<double>)) {
        throw std::invalid_argument("Stable Audio FFT scratch extent");
    }
    memory_scope memory{runtime};
    const auto bytes=raw_count*sizeof(float)+scratch_elements*sizeof(std::complex<double>);
    auto room=runtime.take_room(bytes,0);
    if (!room) { throw std::runtime_error("Stable Audio raw/FFT staging admission: "+room.error); }
    std::vector<float> raw(raw_count);
    std::vector<std::complex<double>> scratch(scratch_elements);
    room.value.commit();
    auto stats=run_magi2_audio_native_raw(runtime,sched,target,manifest,l,packed,packed_elements,
            raw.data(),raw.size(),tile,progress);
    const auto start=ggml_time_us();
    if (!magi2_audio_resample_pcm(raw.data(),raw.size(),l,scratch.data(),scratch.size(),stereo,stereo_elements)) {
        throw std::runtime_error("Stable Audio FFT resample failed");
    }
    stats.resample_us=uint64_t(ggml_time_us()-start);
    stats.pcm_samples_per_channel=1764*l;
    return stats;
}
} // namespace llama_magi2
#endif
