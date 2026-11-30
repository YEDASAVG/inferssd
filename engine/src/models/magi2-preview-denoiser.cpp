// SPDX-License-Identifier: Apache-2.0
#include "magi2-preview-denoiser.h"

#if defined(LLAMA_SSD_STORE)
#include "magi2-attention.h"
#include "magi2-preview-adapters.h"
#include "magi2-preview-model.h"
#include "magi2-transformer.h"
#include "ggml-alloc.h"
#include "llama-graph.h"
#include "ssd/compute-graph.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace llama_magi2 {
namespace {
constexpr int64_t phase_count = 3 * preview_head_dim / 8;
constexpr int64_t weight_bands = preview_head_dim / 8;
constexpr int64_t residual_width = preview_hidden * preview_streams;

struct modality_state {
    std::array<ggml_tensor *, 2> sample{}, corrected{};
    std::array<ggml_tensor *, 3> x0{};
};

struct request_tensors {
    std::array<ggml_tensor *, 2> residual{};
    ggml_tensor * cond = nullptr, * uncond = nullptr;
    ggml_tensor * time = nullptr, * clean_time = nullptr;
    ggml_tensor * sin = nullptr, * cos = nullptr;
    llama_magi2_row_order order;
    preview_grouped_prediction prediction{};
    modality_state video, audio;
};

void append_copy(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * src, ggml_tensor * dst) {
    ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));
}

llama_diffusion::flow_history history_for(const modality_state & m, size_t step, int order) {
    return {
        order > 0 ? m.corrected[(step - 1) % m.corrected.size()] : nullptr,
        order > 0 ? m.x0[(step - 1) % m.x0.size()] : nullptr,
        order > 1 ? m.x0[(step - 2) % m.x0.size()] : nullptr,
    };
}

void save_step(ggml_context * ctx, ggml_cgraph * gf, const llama_diffusion::flow_step & step,
        const modality_state & m, size_t i) {
    append_copy(ctx, gf, step.next_sample, m.sample[(i + 1) % m.sample.size()]);
    if (step.history.previous_sample) {
        append_copy(ctx, gf, step.history.previous_sample, m.corrected[i % m.corrected.size()]);
        append_copy(ctx, gf, step.history.previous_x0, m.x0[i % m.x0.size()]);
    }
}

struct scheduler_scope {
    ggml_backend_sched_t sched;
    ~scheduler_scope() {
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_reset(sched);
    }
};

struct request_phase {
    llama_ssd_cpu_sink_runtime & runtime;
    bool completed = false;
    ~request_phase() { if (!completed) { (void) runtime.phase_complete(false); } }
};
// Only the shared opt-in profile channel inserts these observation fences.
struct phase_profile {
    ggml_backend_sched_t scheduler;
    ggml_backend_t target;
    ssd::telemetry::writer * events;
    size_t step;
    int32_t layer;
    int64_t previous = ggml_time_us();
};

bool phase_eval(ggml_tensor * t, bool ask, void * data) {
    constexpr char prefix[] = "magi2.phase.";
    const auto * name = ggml_get_name(t);
    // GGML propagates names to generated '(view)' and '(copy)' nodes. They
    // are not user-defined stage barriers and would perturb this probe.
    if (std::strncmp(name, prefix, sizeof(prefix) - 1) != 0 || std::strchr(name, ' ')) { return false; }
    if (ask) { return true; }
    auto & p = *static_cast<phase_profile *>(data);
    const auto now = ggml_time_us();
    auto * device = ggml_backend_sched_get_tensor_backend(p.scheduler, t);
    double active = -1.0, scheduled = -1.0, queued = -1.0;
    if (device && device == p.target &&
            ggml_backend_dev_type(ggml_backend_get_device(device)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(device));
        using graph_times = bool (*)(ggml_backend_t, double *, double *, double *);
        const auto times = reinterpret_cast<graph_times>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_graph_times"));
        if (times && !times(device, &active, &scheduled, &queued)) { active = scheduled = queued = -1.0; }
    }
    const auto number = [](double v) { return v < 0 ? std::string("null") : std::to_string(v); };
    const auto recorded = p.events->event("ssd.magi2.graph.phase", "{\"step\":" + std::to_string(p.step) +
        ",\"layer\":" + std::to_string(p.layer) + ",\"phase\":\"" + (name + sizeof(prefix) - 1) +
        "\",\"backend\":\"" + (device == p.target ? "target" : "host_or_other") +
        "\",\"wall_us\":" + std::to_string(now - p.previous) +
        ",\"gpu_command_active_us\":" + number(active) + ",\"driver_schedule_us\":" + number(scheduled) +
        ",\"post_schedule_queue_us\":" + number(queued) + "}");
    if (!recorded) { throw std::runtime_error(recorded.error); }
    p.previous = ggml_time_us();
    return true;
}
} // namespace

preview_denoise_stats run_preview_denoiser(
        const llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps,
        const preview_replay_inputs & input, const preview_denoise_outputs & output,
        const preview_block_progress & progress) {
    const auto started = ggml_time_us();
    const int64_t rows = layout.packed_rows();
    const int64_t nv = layout.video_rows(), na = layout.audio_rows();
    const auto & segments = layout.segments();
    const int64_t nc = segments[0].end - segments[0].text_begin;
    const int64_t nu = segments[1].end - segments[1].text_begin;
    const size_t n_v = size_t(nv * preview_video_channels), n_a = size_t(na * preview_audio_channels);
    const size_t n_c = size_t(nc * preview_text_channels), n_u = size_t(nu * preview_text_channels);
    if (!model.materialized() || !sched || !cpu || !target ||
            rows <= 0 || rows > INT32_MAX / preview_routed_heads ||
            !input.video || input.video_elements != n_v || !input.audio || input.audio_elements != n_a ||
            !input.cond_text || input.cond_elements != n_c || (n_u && !input.uncond_text) || input.uncond_elements != n_u ||
            !output.video || output.video_elements != n_v || !output.audio || output.audio_elements != n_a) {
        throw std::invalid_argument("invalid materialized model or MAGI-2 Preview request tensor spans");
    }
    const auto * layout_abi = runtime.layout.abi();
    if (!layout_abi || layout_abi->n_layers != preview_layers - 4 ||
            (target != cpu && !runtime.services.gpu)) {
        throw std::invalid_argument("MAGI-2 Preview must use its native SSD context and requested GPU provider");
    }
    const llama_diffusion::flow_unipc_schedule schedule(preview_training_steps, steps, preview_flow_shift);
    const ggml_backend_buffer_type_t buft = ggml_backend_sched_get_buffer_type(sched, target);
    if (!buft) {
        throw std::invalid_argument("MAGI-2 Preview target is not in the native scheduler");
    }
    const auto note_memory_change = [&] {
        if (runtime.services.host) { (void) runtime.services.host->note_known_memory_change(); }
    };
    const auto parameter = [&](const std::string & name) {
        auto * t = model.resident(name.c_str());
        if (!t) { throw std::runtime_error("missing MAGI-2 Preview resident parameter: " + name); }
        return t;
    };
    const auto linear = [&](const char * name) {
        const auto prefix = std::string("pre_adapter.") + name + "_embedder";
        return preview_linear{parameter(prefix + ".weight"), parameter(prefix + ".bias")};
    };
    const preview_pre_weights pre{linear("video"), linear("audio"), linear("text")};
    const preview_post_weights post{
        parameter("post_adapter.final_norm_video.weight"), parameter("post_adapter.final_norm_audio.weight"),
        parameter("post_adapter.final_linear_video.weight"), parameter("post_adapter.final_linear_audio.weight")};
    std::array<preview_block_weights, preview_layers> blocks;
    for (int32_t i = 0; i < preview_layers; ++i) { blocks[i] = bind_preview_block(i, parameter); }

    // Only the request's latents, current/next residual, conditioning and
    // solver history span graphs. Everything else is ordinary GGML scratch.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> store(
        ggml_init({64 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!store) { throw std::runtime_error("MAGI-2 Preview request metadata allocation failed"); }
    auto * s = store.get();
    const auto f32 = [&](int64_t n, int64_t l = 1) { return ggml_new_tensor_2d(s, GGML_TYPE_F32, n, l); };
    request_tensors t;
    t.cond = f32(preview_text_channels, nc);
    if (nu) { t.uncond = f32(preview_text_channels, nu); }
    t.time = f32(preview_time_channels);
    t.clean_time = f32(preview_time_channels);
    t.sin = f32(phase_count, rows);
    t.cos = f32(phase_count, rows);
    t.order.grouped_to_original = ggml_new_tensor_1d(s, GGML_TYPE_I32, rows);
    t.order.original_to_grouped = ggml_new_tensor_1d(s, GGML_TYPE_I32, rows);
    for (auto & dst : t.residual) { dst = ggml_new_tensor_2d(s, GGML_TYPE_BF16, residual_width, rows); }
    t.prediction = {f32(preview_video_channels, nv * 2), f32(preview_audio_channels, na * 2)};
    const auto states = [&](modality_state & m, int64_t cols, int64_t count) {
        for (auto & x : m.sample) { x = f32(cols, count); }
        if (schedule.size() > 1) {
            for (auto & x : m.corrected) { x = f32(cols, count); }
            for (auto & x : m.x0)        { x = f32(cols, count); }
        }
    };
    states(t.video, preview_video_channels, nv);
    states(t.audio, preview_audio_channels, na);
    const auto persist_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(s, buft);
    const bool is_host = ggml_backend_buft_is_host(buft);
    auto room = runtime.take_room(is_host ? persist_bytes : 0, is_host ? 0 : persist_bytes);
    if (!room) { throw std::runtime_error("MAGI-2 Preview request buffer admission: " + room.error); }
    if (!is_host) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(target), &free, &total);
        if (total > 0 && persist_bytes > free) {
            throw std::runtime_error("MAGI-2 Preview request buffers exceed the target working set");
        }
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(s, buft), ggml_backend_buffer_free);
    if (!buffer) { throw std::runtime_error("MAGI-2 Preview request buffer allocation failed"); }
    ggml_backend_buffer_clear(buffer.get(), 0); // materialize all pages before releasing shared admission
    room.value.commit();

    auto init_room = runtime.take_room(uint64_t(rows) *
        ((preview_coordinate_width + 2 * phase_count) * sizeof(float) + 3 * sizeof(int32_t)));
    if (!init_room) { throw std::runtime_error("MAGI-2 Preview request staging admission: " + init_room.error); }
    {
        std::vector<float> coords(size_t(rows * preview_coordinate_width)), sin(size_t(rows * phase_count)), cos(sin.size());
        std::vector<int32_t> mod(static_cast<size_t>(rows)), g2o(mod.size()), o2g(mod.size());
        init_room.value.commit();
        fill_preview_row_metadata(layout, coords.data(), coords.size(), mod.data(), mod.size());
        std::array<float, weight_bands> bands;
        auto * rope = parameter("pre_adapter.rope.bands");
        if (rope->type != GGML_TYPE_F32 || ggml_nbytes(rope) != sizeof(bands)) {
            throw std::runtime_error("invalid MAGI-2 Preview rotary frequency bands");
        }
        ggml_backend_tensor_get(rope, bands.data(), 0, sizeof(bands));
        if (!llama_magi2_prepare_rotary(preview_head_dim, rows, coords.data(), sin.data(), cos.data(), bands.data()) ||
                !llama_magi2_prepare_row_order(rows, mod.data(), g2o.data(), o2g.data(), t.order.counts)) {
            throw std::runtime_error("invalid MAGI-2 Preview row coordinates");
        }
        ggml_backend_tensor_set(t.sin, sin.data(), 0, sin.size() * sizeof(float));
        ggml_backend_tensor_set(t.cos, cos.data(), 0, cos.size() * sizeof(float));
        ggml_backend_tensor_set(t.order.grouped_to_original, g2o.data(), 0, g2o.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t.order.original_to_grouped, o2g.data(), 0, o2g.size() * sizeof(int32_t));
    }
    note_memory_change();
    ggml_backend_tensor_set(t.video.sample[0], input.video, 0, n_v * sizeof(float));
    ggml_backend_tensor_set(t.audio.sample[0], input.audio, 0, n_a * sizeof(float));
    ggml_backend_tensor_set(t.cond, input.cond_text, 0, n_c * sizeof(float));
    if (nu) { ggml_backend_tensor_set(t.uncond, input.uncond_text, 0, n_u * sizeof(float)); }
    const auto clean = preview_time_embedding(0.0f);
    ggml_backend_tensor_set(t.clean_time, clean.data(), 0, sizeof(clean));

    llm_graph_result graph(preview_graph_nodes);
    scheduler_scope guard{sched};
    std::vector<size_t> required;
    size_t peak_device_workspace = is_host ? 0 : persist_bytes;
    const auto compute = [&](const std::string & label, size_t step = 0, int32_t layer = -1) {
        auto * gf = graph.get_gf();
        if (!llama_ssd_prepare_compute_graph(sched, gf, required, note_memory_change)) {
            throw std::runtime_error("cannot prepare native MAGI-2 graph: " + label);
        }
        int target_nodes = 0, other_nodes = 0, target_matmul = 0, target_flash = 0;
        const bool profile = layer >= 0 && runtime.services.events && runtime.services.debug && runtime.services.debug->profile;
        for (int32_t n = 0; n < ggml_graph_n_nodes(gf); ++n) {
            auto * node = ggml_graph_node(gf, n);
            const bool on_target = ggml_backend_sched_get_tensor_backend(sched, node) == target;
            const bool matmul = node->op == GGML_OP_MUL_MAT, flash = node->op == GGML_OP_FLASH_ATTN_EXT;
            if (target != cpu && (matmul || flash || node->op == GGML_OP_DSV4_HC_PRE) && !on_target) {
                throw std::runtime_error("MAGI-2 matrix/attention would fall back from the requested GPU: " + label);
            }
            if (profile) {
                switch (node->op) {
                    case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE:
                    case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: continue;
                    default: break;
                }
                (on_target ? target_nodes : other_nodes)++;
                if (on_target && matmul) { ++target_matmul; }
                if (on_target && flash) { ++target_flash; }
            }
        }
        if (!llama_ssd_reserve_prepared_compute_graph(sched, gf, required, runtime, UINT64_MAX, {}) ||
                !ggml_backend_sched_alloc_prepared(sched, gf)) {
            throw std::runtime_error("cannot reserve native MAGI-2 graph: " + label);
        }
        if (!is_host) {
            peak_device_workspace = std::max(peak_device_workspace,
                persist_bytes + ggml_backend_sched_get_buffer_size(sched, target));
        }
        if (profile) {
            const auto recorded = runtime.services.events->event("ssd.magi2.graph.placement", "{\"step\":" + std::to_string(step) +
                ",\"layer\":" + std::to_string(layer) + ",\"target_nodes\":" + std::to_string(target_nodes) +
                ",\"other_nodes\":" + std::to_string(other_nodes) + ",\"target_matmul\":" + std::to_string(target_matmul) +
                ",\"target_flash_attn\":" + std::to_string(target_flash) + "}");
            if (!recorded) { throw std::runtime_error(recorded.error); }
        }
        phase_profile event{sched, target, runtime.services.events, step, layer};
        if (profile) { ggml_backend_sched_set_eval_callback(sched, phase_eval, &event); }
        const auto status = ggml_backend_sched_graph_compute(sched, gf);
        if (profile) { ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr); }
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("native MAGI-2 compute failed: " + label);
        }
        ggml_backend_sched_reset(sched);
        graph.reset();
    };

    auto * registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    runtime.prepare_graph(registry);
    runtime.begin_request();
    request_phase phase{runtime};
    const auto read_start = runtime.read_requests, bytes_start = runtime.read_bytes,
        calls_start = runtime.calls, errors_start = runtime.read_errors, fallback_start = runtime.fallback_count;
    if (!runtime.reserve_pass(uint32_t(rows * preview_routed_heads))) {
        throw std::runtime_error("cannot reserve shared MAGI-2 expert pass");
    }
    ggml_backend_sched_reset(sched);
    const auto denoise_start = ggml_time_us();
    const std::array<int64_t, 3> offsets{0, segments[0].end, rows};
    for (size_t i = 0; i < schedule.size(); ++i) {
        const auto emb = preview_time_embedding(schedule.normalized_timestep(i));
        ggml_backend_tensor_set(t.time, emb.data(), 0, sizeof(emb));
        auto * v = t.video.sample[i % t.video.sample.size()];
        auto * a = t.audio.sample[i % t.audio.sample.size()];
        const preview_pre_inputs in{v, a, t.cond, t.uncond, t.time, t.clean_time};
        build_preview_pre_adapter(graph.get_ctx(), graph.get_gf(), layout, pre, in, t.residual[0]);
        compute("pre-adapter");
        for (int32_t layer = 0; layer < preview_layers; ++layer) {
            const auto before = ggml_time_us();
            auto * ctx = graph.get_ctx();
            auto * state = build_preview_block(ctx, sched, cpu, graph.cpu_sink_nodes, runtime, t.residual[layer % 2],
                blocks[layer], t.order, t.sin, t.cos, offsets.data(), 2);
            append_copy(ctx, graph.get_gf(), state, t.residual[(layer + 1) % 2]);
            compute("block " + std::to_string(layer), i, layer);
            if (progress) { progress(i, layer, uint64_t(ggml_time_us() - before)); }
        }
        auto * ctx = graph.get_ctx();
        auto * gf = graph.get_gf();
        const auto prediction = build_preview_post_adapter(ctx, gf, layout, post, t.residual[preview_layers % 2], t.prediction);
        const int order = schedule.corrector_order(i);
        const auto update = build_preview_grouped_cfg_step(ctx, layout, schedule, i, prediction, v, a,
            history_for(t.video, i, order), history_for(t.audio, i, order));
        save_step(ctx, gf, update.video, t.video, i);
        save_step(ctx, gf, update.audio, t.audio, i);
        compute("post-adapter and solver");
    }

    if (runtime.calls - calls_start != schedule.size() * (preview_layers - 4) ||
            runtime.read_errors != errors_start || runtime.fallback_count != fallback_start) {
        throw std::runtime_error("MAGI-2 Preview did not complete the expected shared expert passes without errors");
    }
    if (!runtime.phase_complete(false)) {
        throw std::runtime_error("MAGI-2 Preview could not complete the shared SSD request phase");
    }
    phase.completed = true;
    const auto denoise_end = ggml_time_us();
    ggml_backend_tensor_get(t.video.sample[schedule.size() % t.video.sample.size()], output.video, 0, n_v * sizeof(float));
    ggml_backend_tensor_get(t.audio.sample[schedule.size() % t.audio.sample.size()], output.audio, 0, n_a * sizeof(float));
    return {runtime.calls - calls_start, runtime.read_requests - read_start, runtime.read_bytes - bytes_start,
        uint64_t(denoise_start - started), uint64_t(denoise_end - denoise_start),
        peak_device_workspace};
}
} // namespace llama_magi2
#endif // LLAMA_SSD_STORE
