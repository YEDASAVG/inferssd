// SPDX-License-Identifier: Apache-2.0
#include "llama-magi2.h"

#include "ggml-backend.h"
#include "models/magi2-preview-denoiser.h"

#include <cstdio>
#include <memory>
#include <stdexcept>

#if defined(LLAMA_SSD_STORE)
#include "models/magi2-preview-model.h"
#include "models/magi2-turbo-runtime.h"
#include "models/magi2-audio-runtime.h"
#include "ssd/options.h"
#include "ssd/cpu-runtime.h"
#include "ssd/resident-tensors.h"

struct llama_magi2_preview_session {
    // Same teardown order as llama_context: graph and sink release borrowed
    // backends/sources before their owners; shared process admission survives.
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu{nullptr, ggml_backend_free};
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu{nullptr, ggml_backend_free};
    ggml_backend_t target = nullptr;
    bool window_only = false, window_used = false;
    llama_ssd_resident_read_receipt fixed_receipt{};
    std::unique_ptr<llama_magi2_preview_model> model;
    std::unique_ptr<llama_ssd_context> runtime;
    llama_ssd_executor_group experts;
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched{nullptr, ggml_backend_sched_free};
};
#endif

namespace {
void error_to(char * error, size_t n, const char * msg) noexcept {
    if (error && n) { std::snprintf(error, n, "%s", msg); }
}
struct request_cancelled {};
} // namespace

bool llama_magi2_preview_latent_sizes(int32_t width, int32_t height, size_t * video, size_t * audio,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
    try {
        if (!video || !audio || video == audio) { throw std::invalid_argument("missing or aliased latent sizes"); }
        const llama_magi2::preview_t2v_layout layout(width, height, 1, 0);
        *video = layout.video_rows() * llama_magi2::preview_video_channels;
        *audio = layout.audio_rows() * llama_magi2::preview_audio_channels;
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
        return false;
    }
}

bool llama_magi2_preview_initialize_noise(int32_t width, int32_t height, uint64_t seed,
        llama_magi2_f32 video, llama_magi2_f32 audio, char * error, size_t error_size) {
    error_to(error, error_size, "");
    try {
        const llama_magi2::preview_t2v_layout layout(width, height, 1, 0);
        llama_magi2::initialize_preview_noise(layout, seed, video.data, video.count, audio.data, audio.count);
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
        return false;
    }
}

static llama_magi2_preview_session * preview_open_impl(
        const char * manifest, const char * device, int32_t cpu_threads,
        const llama_ssd_options * options, char * error, size_t error_size, bool window_only) {
    error_to(error, error_size, "");
#if defined(LLAMA_SSD_STORE)
    try {
        if (!manifest || !manifest[0] || !device || !device[0] || cpu_threads < 1) {
            throw std::invalid_argument("missing MAGI-2 Preview manifest, exact device name or CPU thread count");
        }
        ggml_backend_load_all();
        auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto * target_device = ggml_backend_dev_by_name(device);
        if (!cpu_device || !target_device) {
            throw std::runtime_error("requested MAGI-2 backend or required CPU support is unavailable");
        }
        auto result = std::make_unique<llama_magi2_preview_session>();
        result->cpu.reset(ggml_backend_dev_init(cpu_device, nullptr));
        if (!result->cpu) { throw std::runtime_error("cannot initialize MAGI-2 CPU backend"); }
        auto * reg = ggml_backend_dev_backend_reg(cpu_device);
        const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (set_threads) { set_threads(result->cpu.get(), cpu_threads); }
        if (target_device == cpu_device) {
            result->target = result->cpu.get();
        } else {
            const auto type = ggml_backend_dev_type(target_device);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                throw std::invalid_argument("MAGI-2 Preview expects one CPU or GPU device");
            }
            result->gpu.reset(ggml_backend_dev_init(target_device, nullptr));
            result->target = result->gpu.get();
            if (!result->target) { throw std::runtime_error("cannot initialize requested MAGI-2 GPU"); }
        }

        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> defaults(nullptr, llama_ssd_options_free);
        if (!options) {
            char msg[512]{};
            const llama_ssd_override automatic[] = {{"vram.budget", "auto"}};
            defaults.reset(llama_ssd_options_create(nullptr, automatic, 1, nullptr, msg, sizeof(msg)));
            if (!defaults) { throw std::runtime_error(msg); }
            options = defaults.get();
        }
        result->model = llama_magi2_preview_model::open(manifest);
        result->runtime = result->model->make_runtime(*options);
        if (result->gpu) {
            result->runtime->attach_backend(result->target, LLAMA_SPLIT_MODE_NONE);
            if (!result->runtime->services.gpu) {
                throw std::runtime_error("requested GPU lacks a native InferSSD expert provider");
            }
        }
        ggml_backend_t backends[] = {result->target, result->cpu.get()};
        ggml_backend_buffer_type_t bufts[] = {ggml_backend_get_default_buffer_type(result->target),
            ggml_backend_get_default_buffer_type(result->cpu.get())};
        result->window_only=window_only;
        if (window_only) {
            result->model->materialize_l0_l1_probe_fixed(*result->runtime,result->cpu.get(),
                    result->target,result->fixed_receipt);
        } else {
            result->model->materialize(*result->runtime, result->cpu.get(), bufts[0]);
        }
        result->model->bind_experts(*result->runtime, result->experts, llama_ssd_next_context_epoch());
        result->sched.reset(ggml_backend_sched_new(backends, bufts, result->gpu ? 2 : 1,
            llama_magi2::preview_graph_nodes, false, false));
        if (!result->sched) { throw std::runtime_error("cannot create native MAGI-2 graph scheduler"); }
        return result.release();
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 open error");
    }
#else
    (void) manifest; (void) device; (void) cpu_threads; (void) options; (void) window_only;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return nullptr;
}

llama_magi2_preview_session * llama_magi2_preview_open(
        const char * manifest, const char * device, int32_t cpu_threads,
        const llama_ssd_options * options, char * error, size_t error_size) {
    return preview_open_impl(manifest,device,cpu_threads,options,error,error_size,false);
}

llama_magi2_preview_session * llama_magi2_preview_window_open(
        const char * manifest, const char * device, int32_t cpu_threads,
        const llama_ssd_options * options, char * error, size_t error_size) {
    return preview_open_impl(manifest,device,cpu_threads,options,error,error_size,true);
}

void llama_magi2_preview_close(llama_magi2_preview_session * session) {
#if defined(LLAMA_SSD_STORE)
    delete session;
#else
    (void) session;
#endif
}

size_t llama_magi2_preview_resident_buffer_bytes(const llama_magi2_preview_session * session) {
#if defined(LLAMA_SSD_STORE)
    return session && session->model ? session->model->resident_buffer_bytes() : 0;
#else
    (void) session; return 0;
#endif
}

bool llama_magi2_preview_window_full_step(llama_magi2_preview_session * session,
        const llama_magi2_preview_request * request, llama_magi2_preview_window_receipt * receipt,
        char * error, size_t error_size) {
    error_to(error,error_size,"");
    if (receipt) { *receipt={}; }
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session || !session->window_only || session->window_used || !request || !receipt ||
            request->width!=448 || request->height!=256 || request->steps!=1 ||
            request->cond_rows!=14 || request->uncond_rows!=429) {
            throw std::invalid_argument("window probe requires the exact original 448 first-step case");
        }
        session->window_used=true;
        const auto & r=*request;
        const llama_magi2::preview_t2v_layout layout(r.width,r.height,r.cond_rows,r.uncond_rows);
        const llama_magi2::preview_replay_inputs input{r.initial_video.data,r.initial_audio.data,
            r.cond_text.data,r.uncond_text.data,r.initial_video.count,r.initial_audio.count,r.cond_text.count,r.uncond_text.count};
        const llama_magi2::preview_denoise_outputs output{r.result_video.data,r.result_audio.data,r.result_video.count,r.result_audio.count};
        const auto & f=session->fixed_receipt;
        receipt->fixed_read_bytes=f.read_bytes; receipt->fixed_read_calls=f.read_calls;
        receipt->fixed_admitted_bytes=f.admitted_bytes; receipt->fixed_buffer_bytes=f.buffer_bytes;
        llama_magi2::preview_window_only probe{*session->runtime,*receipt};
        (void) llama_magi2::run_preview_denoiser(*session->model,session->experts.primary(),
            session->sched.get(),session->cpu.get(),session->target,layout,1,input,output,{},&probe);
        if (session->runtime->events) { (void) session->runtime->events->flush(); }
        return true;
    } catch (const std::exception & e) { error_to(error,error_size,e.what()); }
    catch (...) { error_to(error,error_size,"unknown native window probe error"); }
#else
    (void) session; (void) request;
    error_to(error,error_size,"this build lacks the native InferSSD source store");
#endif
    return false;
}

enum llama_magi2_preview_status llama_magi2_preview_denoise(
        llama_magi2_preview_session * session, const llama_magi2_preview_request * request,
        llama_magi2_preview_stats * stats, llama_magi2_preview_progress progress, void * userdata,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
    if (stats) { *stats = {}; }
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session || !request) { throw std::invalid_argument("missing native MAGI-2 session or request"); }
        const auto & r = *request;
        const llama_magi2::preview_t2v_layout layout(r.width, r.height, r.cond_rows, r.uncond_rows);
        const llama_magi2::preview_replay_inputs input{r.initial_video.data, r.initial_audio.data,
            r.cond_text.data, r.uncond_text.data, r.initial_video.count, r.initial_audio.count, r.cond_text.count, r.uncond_text.count};
        const llama_magi2::preview_denoise_outputs output{r.result_video.data, r.result_audio.data,
            r.result_video.count, r.result_audio.count};
        const llama_magi2::preview_block_progress on_progress = [=](size_t step, int32_t layer, uint64_t wall) {
            if (progress && !progress(step, layer, wall, userdata)) { throw request_cancelled{}; }
        };
        const auto observed = llama_magi2::run_preview_denoiser(*session->model, session->experts.primary(),
            session->sched.get(), session->cpu.get(), session->target, layout, r.steps, input, output, on_progress);
        if (session->runtime->events) { (void) session->runtime->events->flush(); }
        if (stats) {
            *stats = {observed.expert_calls, observed.expert_reads, observed.expert_read_bytes,
                observed.preparation_us, observed.denoise_us, observed.peak_device_workspace_bytes};
        }
        return LLAMA_MAGI2_PREVIEW_OK;
    } catch (const request_cancelled &) {
        if (session->runtime->events) { (void) session->runtime->events->flush(); }
        return LLAMA_MAGI2_PREVIEW_CANCELLED;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 request error");
    }
#else
    (void) session; (void) request; (void) progress; (void) userdata;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return LLAMA_MAGI2_PREVIEW_ERROR;
}

bool llama_magi2_preview_decode_video_rgb8(llama_magi2_preview_session * session, const char * turbo_manifest,
        int32_t width, int32_t height, llama_magi2_const_f32 denoised_video, uint8_t * rgb, size_t rgb_bytes,
        llama_magi2_preview_video_stats * stats, char * error, size_t error_size) {
    error_to(error, error_size, "");
    if (stats) { *stats = {}; }
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session || !turbo_manifest || !turbo_manifest[0]) {
            throw std::invalid_argument("missing MAGI-2 session or Turbo Video VAE manifest");
        }
        const llama_magi2::preview_t2v_layout layout(width, height, 1, 0);
        auto result = llama_magi2::run_turbo_native_video(session->experts.primary(), session->sched.get(),
            session->target, turbo_manifest, layout.grid_w(), layout.grid_h(), layout.grid_t(),
            denoised_video.data, denoised_video.count, rgb, rgb_bytes);
        if (stats) {
            *stats = {result.graph_wall_us, result.readback_us, result.stages, result.peak_persistent_bytes, result.peak_graph_bytes};
        }
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 video decode error");
    }
#else
    (void) session; (void) turbo_manifest; (void) width; (void) height;
    (void) denoised_video; (void) rgb; (void) rgb_bytes;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return false;
}

bool llama_magi2_preview_decode_audio_pcm(llama_magi2_preview_session * session, const char * audio_manifest,
        llama_magi2_const_f32 denoised_audio, llama_magi2_f32 stereo,
        llama_magi2_preview_audio_stats * stats, char * error, size_t error_size) {
    error_to(error, error_size, "");
    if (stats) { *stats = {}; }
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session || !audio_manifest || !audio_manifest[0]) {
            throw std::invalid_argument("missing MAGI-2 session or Stable Audio manifest");
        }
        auto result = llama_magi2::run_magi2_audio_native_pcm(session->experts.primary(), session->sched.get(),
            session->target, audio_manifest, llama_magi2::preview_audio_rows, denoised_audio.data, denoised_audio.count,
            stereo.data, stereo.count);
        if (stats) {
            *stats = {result.resident_load_us, result.graph_wall_us, result.readback_us, result.resample_us,
                result.stages, result.peak_persistent_bytes, result.peak_graph_bytes};
        }
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 audio decode error");
    }
#else
    (void) session; (void) audio_manifest; (void) denoised_audio; (void) stereo;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return false;
}
