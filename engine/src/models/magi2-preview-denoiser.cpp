// SPDX-License-Identifier: Apache-2.0
#include "magi2-preview-denoiser.h"
#include "ssd/magi2-private-lowram-budget.h"

#if defined(LLAMA_SSD_STORE)
#include "magi2-attention.h"
#include "magi2-preview-adapters.h"
#include "magi2-preview-model.h"
#include "magi2-preview-l0-l1-owner.h"
#include "ggml-ssd/telemetry/same-run-export.h"
#include "ggml-ssd/host/ledger-native.h"
#include "magi2-main-phase-ownership.h"
#include <optional>
#include <cstdlib>
#include "magi2-transformer.h"
#include "magi2-routed-resident-planar-proof.h"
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
    void close() {
        if (!sched) return;
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_reset(sched);
        ggml_backend_sched_set_ssd_resident_prefix(sched, false, false);
        sched=nullptr;
    }
    ~scheduler_scope() { close(); }
};

struct request_phase {
    llama_ssd_cpu_sink_runtime & runtime;
    bool completed = false;
    ~request_phase() { if (!completed) { (void) runtime.phase_complete(false); } }
};
// Only the shared opt-in profile channel inserts these observation fences.
struct main_phase_graph_view {
    ggml_cgraph * graph;
    size_t size() const noexcept { return size_t(ggml_graph_n_nodes(graph)); }
    const void * node(size_t i) const noexcept { return ggml_graph_node(graph,int(i)); }
    size_t max_sources() const noexcept { return GGML_MAX_SRC; }
    const void * source(const void * p, size_t j) const noexcept {
        return static_cast<const ggml_tensor *>(p)->src[j];
    }
    const char * name(const void * p) const noexcept {
        return static_cast<const ggml_tensor *>(p)->name;
    }
    bool is_self_copy_edge(const void * p, size_t j) const noexcept {
        const auto * t=static_cast<const ggml_tensor *>(p);
        return j==1 && t->op==GGML_OP_CPY && t->src[1]==t;
    }
    bool is_flash(const void * p) const noexcept {
        return static_cast<const ggml_tensor *>(p)->op==GGML_OP_FLASH_ATTN_EXT;
    }
};
using main_interval_begin = bool (*)(ggml_backend_t, struct ggml_ssd_main_receipt *);
using main_interval_end = void (*)(ggml_backend_t, struct ggml_ssd_main_receipt *);
struct main_interval_guard {
    ggml_backend_t target;
    main_interval_end end;
    struct ggml_ssd_main_receipt receipt{};
    bool active = false;
    main_interval_guard(ggml_backend_t t, main_interval_begin b, main_interval_end e, const main_phase_map<> * map) : target(t), end(e) {
        if (map && map->valid) {
            receipt.phase_env=map; receipt.phase_lookup=&main_phase_map<>::lookup_void;
        }
        active = b && e && b(t, &receipt);
    }
    void close() {
        if (active) { end(target, &receipt); active = false; }
    }
    ~main_interval_guard() { close(); }
};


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
// A plain half-open address range. The checked backend must actually own
// both tensors; these checks do not authorize cross-queue aliases.
bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) { return false; }
    const auto l = reinterpret_cast<uintptr_t>(a->data);
    const auto r = reinterpret_cast<uintptr_t>(b->data);
    return l <= r ? r - l < ggml_nbytes(a) : l - r < ggml_nbytes(b);
}


bool terminal_residual_safe(ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        ggml_cgraph * gf, const ggml_tensor * state, ggml_tensor * cp, bool dense) {
    if (!cp || !state || !state->buffer || !state->data || cp->op != GGML_OP_CPY || cp->view_src != state ||
            cp->view_offs != 0 || cp->src[1] != state || cp->data != state->data || cp->buffer != state->buffer ||
            ggml_graph_node(gf, -1) != cp ||
            ggml_backend_sched_get_tensor_backend(sched, cp) != target) { return false; }
    const auto * next = cp->src[0];
    if (!next || !next->buffer || !next->data || next->type != GGML_TYPE_BF16 || next->view_src ||
            !ggml_is_contiguous(state) || !ggml_is_contiguous(next) || !ggml_are_same_shape(state, next) ||
            overlaps(state, next) || ggml_backend_sched_get_tensor_backend(sched, cp->src[0]) != target) { return false; }

    // The terminal CPY was the sole graph root; all operations leading to it
    // are computed before it. No other compute destination or CPU SSD worker
    // input may share its old residual range. GGML metadata views may read it.
    unsigned cpu_custom = 0;
    for (int n = 0; n < ggml_graph_n_nodes(gf) - 1; ++n) {
        auto * node = ggml_graph_node(gf, n);
        switch (node->op) {
            case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: continue;
            default: break;
        }
        if (!node->data || !node->buffer || overlaps(state, node)) { return false; }
        auto * backend = ggml_backend_sched_get_tensor_backend(sched, node);
        if (node->op == GGML_OP_CUSTOM) {
            if (backend != cpu || !node->src[0] || !node->src[1] || !node->src[2] ||
                    node->src[3] || node->src[4]) { return false; }
            for (const auto * src : node->src) {
                if (src && (!src->data || !src->buffer || overlaps(state, src))) { return false; }
            }
            ++cpu_custom;
        } else if (backend != target) {
            return false; // no unknown CPU reads or side callbacks
        }
    }
    return cpu_custom == (dense ? 0u : 1u);
}
} // namespace

preview_denoise_stats run_preview_denoiser(
        const llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps,
        const preview_replay_inputs & input, const preview_denoise_outputs & output,
        const preview_block_progress & progress, preview_window_only * probe) {
    const auto started = ggml_time_us();
    const int64_t rows = layout.packed_rows();
    const int64_t nv = layout.video_rows(), na = layout.audio_rows();
    const auto & segments = layout.segments();
    const int64_t nc = segments[0].end - segments[0].text_begin;
    const int64_t nu = segments[1].end - segments[1].text_begin;
    const size_t n_v = size_t(nv * preview_video_channels), n_a = size_t(na * preview_audio_channels);
    const size_t n_c = size_t(nc * preview_text_channels), n_u = size_t(nu * preview_text_channels);
    if ((probe ? !model.l0_l1_probe_source() : !model.materialized()) || !sched || !cpu || !target ||
            rows <= 0 || rows > INT32_MAX / preview_routed_heads ||
            !input.video || input.video_elements != n_v || !input.audio || input.audio_elements != n_a ||
            !input.cond_text || input.cond_elements != n_c || (n_u && !input.uncond_text) || input.uncond_elements != n_u ||
            !output.video || output.video_elements != n_v || !output.audio || output.audio_elements != n_a) {
        throw std::invalid_argument("invalid materialized model or MAGI-2 Preview request tensor spans");
    }
    if (probe && (steps!=1 || rows!=29615 || nc!=14 || nu!=429 ||
            target!=model.l0_l1_probe_target() ||
            probe->receipt.fixed_read_bytes!=262914112ull)) {
        throw std::invalid_argument("invalid original forty-layer window probe contract");
    }
    const auto * layout_abi = runtime.layout.abi();
    if (!layout_abi || layout_abi->n_layers != preview_layers - 4 ||
            (target != cpu && !runtime.services.gpu)) {
        throw std::invalid_argument("MAGI-2 Preview must use its native SSD context and requested GPU provider");
    }
    ssd::clock_closure::same_run_data * clock=nullptr;
    if (probe) {
        if (!runtime.services.debug || !runtime.services.debug->same_run || !runtime.services.events ||
            !runtime.services.debug->main_intervals || runtime.services.debug->trace || runtime.services.debug->profile ||
            runtime.services.debug->same_run->data) {
            throw std::runtime_error("rolling original prefix requires admitted native joint clock");
        }
        const auto * wave_width=runtime.settings.integer("prefill.graph_lane_scratch_owners");
        const auto * wave_origin=runtime.settings.find("prefill.graph_lane_scratch_owners");
        if (!wave_width || *wave_width!=2 || !wave_origin || wave_origin->origin=="default")
            throw std::runtime_error("explicit strict width2 must be selected for this bounded full owner");
        auto recorder_room=runtime.take_room(ssd::clock_closure::recorder_cap_bytes);
        if (!recorder_room) throw std::runtime_error("rolling joint 64MiB recorder not admitted");
        auto allocated=std::make_unique<ssd::clock_closure::same_run_data>();
        constexpr auto deferred_bytes=ssd::clock_closure::ordinary_telemetry_cap_bytes;
        auto spool=runtime.services.events->start_private_spool(std::make_unique<char[]>(deferred_bytes),deferred_bytes);
        if (!spool) throw std::runtime_error(spool.error);
        runtime.services.debug->same_run->data=std::move(allocated);
        recorder_room.value.commit();
        clock=runtime.services.debug->same_run->data.get();
    }
    const bool resident_warm=clock && runtime.services.debug->same_run->warm_control;
    const auto * replay = clock ? runtime.services.debug->same_run.get() : nullptr;
    const bool resident_planar = replay && replay->routed_resident_test_planar;
    bool overlap_resident = false;
#if defined(__APPLE__) && defined(__aarch64__)
    if (const char * mode = replay ? replay->setting("INFERSSD_TEST_MTL0_REAL_WARM_RESIDENT_OVERLAP_V1") : nullptr) {
        if (std::strcmp(mode,"0") && (std::strcmp(mode,"1") || !resident_planar)) {
            throw std::runtime_error("early resident FFN requires the original planar Metal trial");
        }
        overlap_resident = mode[0]=='1';
    }
#endif
    if (resident_warm || resident_planar) {
        const auto dev=ggml_backend_get_device(target);
        const auto reg=dev?ggml_backend_dev_backend_reg(dev):nullptr;
        if (!resident_warm || !runtime.services.debug->same_run->fixed_work || target==cpu || !reg ||
                std::strcmp(ggml_backend_dev_name(dev),"MTL0") || std::strcmp(ggml_backend_reg_name(reg),"MTL"))
            throw std::runtime_error("routed resident proof requires requested exact native warm MTL0");
    }
    std::array<resident_planar_native_row,36> resident_proof{};
    const auto stamp=[&]() {return clock?ssd::clock_closure::host_now_ns():uint64_t(0);};
    const auto full_start=stamp();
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
    if (!probe) { for (int32_t i = 0; i < preview_layers; ++i) { blocks[i] = bind_preview_block(i, parameter); } }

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
    // This private whole-step replay reuses the incoming bank only at the
    // checked terminal copy. Ordinary requests in this build still use two.
    const bool single_residual = clock != nullptr;
    const char * tail_trial = replay ? replay->setting("INFERSSD_TEST_MTL0_RELEASE_ROUTED_BEFORE_DENSE_TAIL_V1") : nullptr;
    const bool release_routed_before_dense_tail = single_residual && tail_trial &&
        std::strcmp(tail_trial,"1")==0;
    t.residual[0] = ggml_new_tensor_2d(s, GGML_TYPE_BF16, residual_width, rows);
    t.residual[1] = single_residual ? t.residual[0] : ggml_new_tensor_2d(s, GGML_TYPE_BF16, residual_width, rows);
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
    if (single_residual && (ggml_nbytes(t.residual[0]) != magi2_private_lowram::single_residual_bytes ||
                            persist_bytes != magi2_private_lowram::persistent_bytes)) {
        throw std::runtime_error("unexpected fixed-work single-residual geometry");
    }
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
    if (single_residual) {
        std::fprintf(stderr,"MAGI2_LOWRAM_SINGLE_RESIDUAL persistent=%zu residual=%zu\n",
            persist_bytes,ggml_nbytes(t.residual[0]));
    }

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
    if (replay) {
        const char * audit = replay->setting("INFERSSD_TEST_MTL0_REAL_WARM_RESIDENT_CUT_AUDIT_V1");
        ggml_backend_sched_set_ssd_resident_prefix(sched, overlap_resident, audit && std::strcmp(audit, "1") == 0);
    }
    std::vector<size_t> required;
    size_t peak_device_workspace = is_host ? 0 : persist_bytes;
    main_interval_begin main_begin=nullptr;
    main_interval_end main_end=nullptr;
    if (clock) {
        auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target));
        main_begin=reinterpret_cast<main_interval_begin>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_ssd_main_intervals_begin_v2"));
        main_end=reinterpret_cast<main_interval_end>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_ssd_main_intervals_end_v2"));
        if (!main_begin || !main_end) throw std::runtime_error("rolling exact MTL0 native interval scope unsupported");
    }
    const auto compute = [&](const std::string & label, size_t step = 0, int32_t layer = -1,
                             bool retain_graph = false, uint64_t m_build=0,
                             const routed_resident_full40_witness * resident=nullptr,
                             const routed_ffn_weights * resident_weights=nullptr,
                             resident_planar_native_row * checked_resident=nullptr) {
        const auto m_phase=stamp();
        auto * gf = graph.get_gf();
        std::optional<main_phase_map<>> phases;
        if (clock && layer>=0) {
            phases.emplace();
            phases->build(main_phase_graph_view{gf});
        }
        const auto m_plan=stamp();
        int native_custom=0;
        if (!llama_ssd_prepare_compute_graph(sched, gf, required, note_memory_change)) {
            throw std::runtime_error("cannot prepare native MAGI-2 graph: " + label);
        }
        int target_nodes = 0, other_nodes = 0, target_matmul = 0, target_flash = 0;
        const bool profile = layer >= 0 && runtime.services.events && runtime.services.debug && runtime.services.debug->profile;
        for (int32_t n = 0; n < ggml_graph_n_nodes(gf); ++n) {
            auto * node = ggml_graph_node(gf, n);
            const auto designated=ggml_backend_sched_get_tensor_backend(sched,node);
            const bool on_target=designated==target;
            if (clock && node->op==GGML_OP_CUSTOM) {
                // Fresh graph has no next-layer prediction edge: with the
                // unchanged native lookahead policy this proves no hint was
                // submitted. The terminal wrapper independently verifies
                // native no-plan/no-issue receipts for both expected layers.
                if (designated!=cpu || node->src[4]) throw std::runtime_error("rolling routing sink placement/hint not exact");
                ++native_custom;
            }
            const bool matmul = node->op == GGML_OP_MUL_MAT, flash = node->op == GGML_OP_FLASH_ATTN_EXT;
            if (target != cpu && (matmul || flash || (node->op == GGML_OP_DSV4_HC_PRE || (clock && node->op == GGML_OP_DSV4_HC_POST))) && !on_target) {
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
        if (clock && native_custom!=int(layer>=2 && layer<=37))
            throw std::runtime_error("rolling scope native CUSTOM count wrong");
        const auto m_admit=stamp();
        if (resident) {
            const bool scope=layer>=2 && layer<=37 && retain_graph && resident_weights && checked_resident &&
                resident_warm && resident->planar==resident_planar && required.size()==2;
            resident_planar_require(scope,"unexpected original routed planar residency/scheduling scope");
            for(size_t j=0;j<required.size();++j) {
                const auto backend=ggml_backend_sched_get_backend(sched,int(j));
                const uint64_t cap=backend==target?resident_full40_target_cap:backend==cpu?resident_full40_cpu_cap:0;
                resident_planar_require(cap && required[j]<=cap &&
                    ggml_backend_sched_get_buffer_size(sched,backend)<=cap,
                    "routed native planned arena exceeds matched stock bound before allocation");
            }
        }
        if (!llama_ssd_reserve_prepared_compute_graph(sched, gf, required, runtime, UINT64_MAX, {}) ||
                !ggml_backend_sched_alloc_prepared(sched, gf)) {
            throw std::runtime_error("cannot reserve native MAGI-2 graph: " + label);
        }
        if (single_residual && retain_graph && layer >= 0 && layer < preview_layers) {
            auto * terminal = ggml_graph_node(gf, -1);
            if (!terminal_residual_safe(sched,cpu,target,gf,t.residual[0],terminal,preview_layer_is_dense(layer)))
                throw std::runtime_error("single residual terminal owner rejected: " + label);
        }
        if (resident) {
            auto r=verify_resident_planar_bound(*resident,*resident_weights,gf,sched,target,buft);
            r.target_bytes=ggml_backend_sched_get_buffer_size(sched,target);
            r.cpu_bytes=ggml_backend_sched_get_buffer_size(sched,cpu);
            resident_planar_require(r.target_bytes>0 && r.target_bytes<=resident_full40_target_cap &&
                r.cpu_bytes>0 && r.cpu_bytes<=resident_full40_cpu_cap,
                "routed native bound arena exceeds matched stock receipt");
            *checked_resident=r;
        }
        if (clock && retain_graph && layer>=0 && layer<preview_layers) {
            probe->receipt.layer_main_scheduler_target_bytes[layer]=ggml_backend_sched_get_buffer_size(sched,target);
            probe->receipt.layer_main_scheduler_cpu_bytes[layer]=ggml_backend_sched_get_buffer_size(sched,cpu);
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
        ggml_status status;
        if (clock) {
            if (layer< -1 || layer>preview_layers || step!=0 || profile) {
                throw std::runtime_error("rolling scope escaped separate no-eval prefix");
            }
            const auto m_setup=stamp();
            main_interval_guard native(target,main_begin,main_end,phases ? &*phases : nullptr);
            const bool accepted=native.active;
            const auto m_dispatch=stamp();
            status=ggml_backend_sched_graph_compute_async(sched,gf);
            const auto m_wait=stamp();
            ggml_backend_sched_synchronize(sched); // Existing wrapper's ordinary unconditional wait.
            const auto m_checked=stamp();
            native.close();
            const auto m_cleanup=stamp();
            if (!retain_graph && status==GGML_STATUS_SUCCESS) {
                ggml_backend_sched_reset(sched);graph.reset();
            }
            const auto m_cleaned=stamp();
            const auto scope_slot=ssd::clock_closure::main_scope_slot(layer);
            if (scope_slot<0) throw std::runtime_error("rolling full40 observer scope escaped");
            auto & m=clock->main[size_t(scope_slot)];
            m.host={m_build,m_phase,m_plan,m_admit,m_setup,m_dispatch,m_wait,m_checked,m_cleanup,m_cleaned};
            m.move(native.receipt,accepted);
            if (resident && !m.complete)
                throw std::runtime_error("routed planar checked Metal main command receipt incomplete");
        } else {
            status = ggml_backend_sched_graph_compute(sched,gf);
        }
        if (profile) { ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr); }
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("native MAGI-2 compute failed: " + label);
        }
        if (!clock && !retain_graph) { ggml_backend_sched_reset(sched); graph.reset(); }
        return status;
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
    // Explicit full-one-step probe only. Existing scheduler and the shared runtime
    // own graph/prefetch/admission; this local owner holds exactly one slot.
    using namespace ssd::resident;
    struct release_observation {
        llama_ssd_cpu_sink_runtime * runtime=nullptr;
        llama_magi2_preview_window_receipt * receipt=nullptr;
        int layer=-1;
        uint64_t bytes=0;
    } released{&runtime,probe ? &probe->receipt : nullptr,-1,0};
    std::unique_ptr<llama_ssd_resident_window> window;
    if (probe) {
        window=std::make_unique<llama_ssd_resident_window>(1,runtime.epoch,model.l0_l1_probe_source(),
            +[](void * p,const llama_ssd_admitted_tensor_set & owner) noexcept {
                auto & x=*static_cast<release_observation*>(p);
                if (!owner.buffer || x.layer<0 || x.layer>=preview_layers || x.bytes) { std::terminate(); }
                x.bytes=ggml_backend_buffer_get_size(owner.buffer.get());
                if (x.bytes!=x.receipt->layer_buffer_bytes[x.layer]) { std::terminate(); }
            },
            +[](void * p) noexcept {
                auto & x=*static_cast<release_observation*>(p);
                if (!x.runtime->services.host->note_known_memory_change()) { std::terminate(); }
                x.receipt->layer_released_bytes[x.layer]=x.bytes; x.bytes=0;
            },&released);
        if (!window->begin_request(1)) { throw std::runtime_error("window request admission"); }
    }
    // Closed native CUDA capture phase required before old references can
    // retire. Metal uses its normal completion receipt, never CUDA transport.
    using begin_fn=void (*)(ggml_backend_t,int);
    using end_fn=void (*)(ggml_backend_t,int,bool);
    begin_fn begin_capture=nullptr; end_fn end_capture=nullptr;
    if (probe && registry_store_certificate(target,buft,blocking_store::cuda_blocking_store)) {
        auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target));
        begin_capture=reinterpret_cast<begin_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_graph_cache_begin_phase"));
        end_capture=reinterpret_cast<end_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_graph_cache_end_phase"));
        if (bool(begin_capture)!=bool(end_capture) || (!begin_capture && !registry_refs_finished(target))) {
            throw std::runtime_error("CUDA capture retirement unavailable");
        }
        if (begin_capture) { begin_capture(target,1); }
    }
    const auto denoise_start = ggml_time_us();
    const auto initial_graphs_ready=stamp();
    if (clock) { clock->start_ns=full_start; clock->rolling_residency=true; }
    std::array<std::array<uint64_t,6>,preview_layers> window_spans{};
    uint64_t final_graph_checked=0;
    const auto footprint=[]() {
        uint64_t used=0;
        if(!ssd::host::native::process_use(used)||!used||used>magi2_private_lowram::own_cap)
            throw std::runtime_error("rolling-owned live footprint unreadable");
        return used;
    };
    const std::array<int64_t, 3> offsets{0, segments[0].end, rows};
    for (size_t i = 0; i < schedule.size(); ++i) {
        const auto emb = preview_time_embedding(schedule.normalized_timestep(i));
        ggml_backend_tensor_set(t.time, emb.data(), 0, sizeof(emb));
        auto * v = t.video.sample[i % t.video.sample.size()];
        auto * a = t.audio.sample[i % t.audio.sample.size()];
        const preview_pre_inputs in{v, a, t.cond, t.uncond, t.time, t.clean_time};
        const auto pre_m=stamp();
        build_preview_pre_adapter(graph.get_ctx(), graph.get_gf(), layout, pre, in, t.residual[0]);
        compute("pre-adapter",0,-1,false,pre_m);
        for (int32_t layer = 0; layer < preview_layers; ++layer) {
            if (probe) {
                auto & r=probe->receipt;
                if (layer>0 && begin_capture) { begin_capture(target,1); }
                auto & pt=window_spans[size_t(layer)];
                pt[0]=stamp();
                r.layer_live_footprint_before[layer]=footprint();
                const auto claim=window->begin(0,{1,i,uint64_t(layer)});
                if (!claim) { throw std::runtime_error("old resident window not drained"); }
                released.layer=layer;
                const auto observe=[&](uint64_t & pending,uint64_t & free_bytes) {
                    auto observed=runtime.services.host->state();
                    if (!observed) { throw std::runtime_error("native budget observation unavailable"); }
                    pending=observed.value.pending_bytes;
                    size_t free=0,total=0;
                    ggml_backend_dev_memory(ggml_backend_get_device(target),&free,&total);
                    if (!total || free>total || (r.device_total_bytes && r.device_total_bytes!=total)) {
                        throw std::runtime_error("native device budget observation unavailable");
                    }
                    r.device_total_bytes=total; free_bytes=free;
                };
                try { observe(r.layer_pending_before[layer],r.layer_device_free_before[layer]); }
                catch (...) {
                    llama_ssd_resident_window::owner_ptr none;
                    if (!window->producer_failed(*claim,none,completion::confirmed_not_submitted)) { std::terminate(); }
                    throw;
                }
                admitted_production<llama_ssd_admitted_tensor_set> producer;
                llama_ssd_resident_read_receipt intake;
                const auto abandon_empty=[&] {
                    llama_ssd_resident_window::owner_ptr none;
                    if (!window->producer_failed(*claim,none,completion::confirmed_not_submitted)) { std::terminate(); }
                };
                bool prepared=false;
                try { prepared=prepare_preview_l0_l1_owner(model,probe->context,runtime,target,*window,*claim,producer,&intake); }
                catch (...) { if (producer.empty()) { abandon_empty(); } throw; }
                if (!prepared) { abandon_empty(); throw std::runtime_error("native layer producer admission refused"); }
                r.layer_read_bytes[layer]=intake.read_bytes; r.layer_read_calls[layer]=intake.read_calls;
                r.layer_admitted_bytes[layer]=intake.admitted_bytes; r.layer_buffer_bytes[layer]=intake.buffer_bytes;
                const bool routed=!preview_layer_is_dense(layer);
                if (intake.tensors!=(routed?31:25) || intake.read_bytes!=(routed?213382456ull:682503480ull) ||
                   intake.read_calls!=(routed?76:184) ||
                   !intake.buffer_bytes || intake.buffer_bytes>intake.admitted_bytes) {
                    if (!producer.abandon(*window,*claim,completion::confirmed_finished)) { std::terminate(); }
                    throw std::runtime_error("native layer source read conservation failed");
                }
                if (producer.publish(*window,*claim,completion::confirmed_finished,*runtime.services.host)!=publication::ready) {
                    if (!producer.abandon(*window,*claim,completion::confirmed_finished)) { std::terminate(); }
                    throw std::runtime_error("native layer producer publication refused");
                }
                try { observe(r.layer_pending_after_publish[layer],r.layer_device_free_after_publish[layer]); }
                catch (...) { if (!window->retire(*claim)) { std::terminate(); } throw; }
                if (r.layer_pending_after_publish[layer]!=r.layer_pending_before[layer]) {
                    if (!window->retire(*claim)) { std::terminate(); }
                    throw std::runtime_error("resident grant did not commit in controlled admission lane");
                }
                r.peak_live_weight_buffer_bytes=std::max(r.peak_live_weight_buffer_bytes,
                        r.fixed_buffer_bytes+intake.buffer_bytes);
                r.layer_live_footprint_published[layer]=footprint();
                pt[1]=stamp(); // owner admitted and published before any native graph borrow.
                auto borrowed=window->pin(*claim);
                if (!borrowed) { std::terminate(); }
                const auto before=ggml_time_us();
                const auto build_stamp=stamp();
                // Keep all old layer bindings scoped to the pin; no blocks[40] refs.
                auto weights=bind_preview_block(layer,[&](const std::string & name) {
                    auto * t=borrowed->owner->get(name.c_str());
                    if (!t) { throw std::runtime_error("missing window resident tensor: "+name); }
                    return t;
                });
                const bool resident_checked_scope=resident_warm && routed;
                routed_resident_full40_witness resident_witness{resident_planar,{}};
                resident_planar_native_row resident_checked{};
                auto * ctx=graph.get_ctx();
                auto * state=build_preview_block(ctx,sched,cpu,graph.cpu_sink_nodes,runtime,t.residual[layer%2],
                    weights,t.order,t.sin,t.cos,offsets.data(),2,nullptr,resident_checked_scope?&resident_witness:nullptr);
                if (overlap_resident && resident_checked_scope) {
                    resident_planar_require(resident_witness.expert_root && resident_witness.resident_root,
                        "routed roots unavailable for native resident FFN overlap");
                    // The allocator now sees the actual lifetime order on the
                    // Metal successor: resident FFN, routed merge, final add.
                    ggml_set_name(resident_witness.resident_root,"magi2.phase.resident_ffn_overlap_cut");
                    ggml_build_forward_expand(graph.get_gf(),resident_witness.expert_root);
                    ggml_build_forward_expand(graph.get_gf(),resident_witness.resident_root);
                }
                append_copy(ctx,graph.get_gf(),state,t.residual[(layer+1)%2]);
                const auto status=compute("block "+std::to_string(layer),i,layer,true,build_stamp,
                    resident_checked_scope?&resident_witness:nullptr,
                    resident_checked_scope?&weights.routed:nullptr,
                    resident_checked_scope?&resident_checked:nullptr);
                resident_witness={}; // do not retain pointers through window/graph retirement
                pt[2]=stamp();
                if (routed) {
                    const auto & actual=clock->io[size_t(layer-2)];
                    const auto & device=clock->device[size_t(layer-2)];
                    uint64_t completed_bytes=0;
                    for (size_t j=0;j<actual.count;++j)
                        for (const auto & role:actual.reads[j]) completed_bytes+=role.verified;
                    uint64_t cumul_roles=0,cumul_bytes=0;
                    for (int32_t l=2;l<layer;++l) {
                       cumul_roles+=r.layer_expert_reads[l];
                       cumul_bytes+=r.layer_expert_read_bytes[l];
                    }
                    // Require the actual native CPU CUSTOM return, original GPU
                    // child completion, role/ACK drains and owner counts.
                    // A changed adaptive assignment is never force-corrected.
                    if (!actual.closed || !device.closed || !actual.checked || !completed_bytes ||
                        runtime.calls-calls_start!=uint64_t(layer-1) || runtime.read_errors!=errors_start ||
                        runtime.fallback_count!=fallback_start ||
                        runtime.read_requests-read_start!=cumul_roles+actual.checked ||
                        runtime.read_bytes-bytes_start!=cumul_bytes+completed_bytes) {
                       std::terminate(); // owner pin stays live on unknown completion, child fails closed.
                    }
                    r.layer_expert_reads[layer]=actual.checked;
                    r.layer_expert_read_bytes[layer]=completed_bytes;
                }
                r.layer_live_footprint_after_graph[layer]=footprint();
                if (end_capture) { end_capture(target,1,false); }
                state=nullptr; ctx=nullptr;
                struct binding_scope {
                    llm_graph_result * graph; preview_block_weights * weights;
                    ggml_cgraph * expected; int layer; bool live;
                } local{&graph,&weights,graph.get_gf(),layer,true};
                if (!retire_preview_l0_l1_owner(model,*window,borrowed->ticket,sched,target,status,
                    +[](void * p) noexcept {
                        auto & b=*static_cast<binding_scope*>(p);
                        return b.live && b.graph->get_gf()==b.expected && b.weights->layer==b.layer;
                    },
                    +[](void * p) noexcept {
                        auto & b=*static_cast<binding_scope*>(p);
                        try { b.graph->reset(); *b.weights={}; b.expected=nullptr; b.live=false; return true; }
                        catch (...) { return false; }
                    },&local)) {
                    // An unknown backend status cannot unwrap to deallocation.
                    std::terminate();
                }
                borrowed.reset();
                pt[3]=stamp();
                r.layer_live_footprint_after_release[layer]=footprint();
                r.layer_compute_wall_us[layer]=uint64_t(ggml_time_us()-before);
                observe(r.layer_pending_after_release[layer],r.layer_device_free_after_release[layer]);
                if (!window->drained() || r.layer_released_bytes[layer]!=intake.buffer_bytes ||
                    r.layer_pending_after_release[layer]!=r.layer_pending_before[layer]) {
                    throw std::runtime_error("old window did not retire exactly once");
                }
                if (release_routed_before_dense_tail && layer == 37) {
                    if (!routed || runtime.calls-calls_start!=36 || i!=0 || schedule.size()!=1) {
                        throw std::runtime_error("cannot stop shared routed scratch before dense tail");
                    }
                    const uint64_t before = footprint();
                    {
                        std::lock_guard<std::mutex> lock(runtime.mutex);
                        runtime.prefill.reset();
                    }
                    // The native CUSTOM, role ACKs, GPU waves and main graph
                    // have all drained. The two remaining blocks are dense.
                    if (!runtime.phase_complete(true)) {
                        throw std::runtime_error("cannot release shared expert arena before dense tail");
                    }
                    note_memory_change();
                    std::fprintf(stderr,
                        "MAGI2_RELEASE_ROUTED_WORK_AFTER_LAYER37 before=%llu after=%llu\n",
                        static_cast<unsigned long long>(before),static_cast<unsigned long long>(footprint()));
                }
                if (resident_checked_scope) {
                    auto &row=resident_proof[size_t(layer-2)];
                    resident_planar_require(!row.checked_branches && resident_checked.checked_branches==4 &&
                        r.layer_released_bytes[layer]==resident_full40_weight_cap,
                        "duplicate routed planar terminal proof or resident ownership release changed");
                    resident_checked.weight_bytes=r.layer_released_bytes[layer];
                    row=resident_checked;
                }
                // The full diagnostic never copies intermediate 727MB
                // states. Native request-owned persistent BF16 remains live
                // into the next graph exactly as in the proven short prefix.
                pt[4]=stamp();
                std::printf("MAGI2_ROLLING_FULL40_LAYER layer=%d graph_and_retire_us=%llu live_at_drained_graph_bytes=%llu\n",
                    layer, (unsigned long long)r.layer_compute_wall_us[layer],
                    (unsigned long long)r.layer_live_footprint_after_graph[layer]);
                std::fflush(stdout);
                if (progress) { progress(i,layer,r.layer_compute_wall_us[layer]); }
                pt[5]=stamp();
                continue;
            }
            const auto before = ggml_time_us();
            auto * ctx = graph.get_ctx();
            auto * state = build_preview_block(ctx, sched, cpu, graph.cpu_sink_nodes, runtime, t.residual[layer % 2],
                blocks[layer], t.order, t.sin, t.cos, offsets.data(), 2);
            append_copy(ctx, graph.get_gf(), state, t.residual[(layer + 1) % 2]);
            compute("block " + std::to_string(layer), i, layer);
            if (progress) { progress(i, layer, uint64_t(ggml_time_us() - before)); }
        }
        if (probe) {
            auto & r=probe->receipt;
            uint64_t resident_bytes=r.fixed_read_bytes,resident_reads=r.fixed_read_calls,expert_roles=0,expert_bytes=0;
            for (int32_t l=0;l<preview_layers;++l) {
                resident_bytes+=r.layer_read_bytes[l];resident_reads+=r.layer_read_calls[l];
                expert_roles+=r.layer_expert_reads[l];expert_bytes+=r.layer_expert_read_bytes[l];
            }
            if (!window->finish_request(1) || !window->drained() ||
                resident_bytes!=10674696448ull || resident_reads!=3542 || runtime.calls-calls_start!=36 ||
                runtime.read_requests-read_start!=expert_roles || runtime.read_bytes-bytes_start!=expert_bytes ||
                runtime.read_errors!=errors_start || runtime.fallback_count!=fallback_start) {
                throw std::runtime_error("rolling full first-step resident/source conservation failed");
            }
        }
        const auto post_build=stamp();
        auto * ctx = graph.get_ctx();
        auto * gf = graph.get_gf();
        const auto prediction = build_preview_post_adapter(ctx, gf, layout, post, t.residual[preview_layers % 2], t.prediction);
        const int order = schedule.corrector_order(i);
        const auto update = build_preview_grouped_cfg_step(ctx, layout, schedule, i, prediction, v, a,
            history_for(t.video, i, order), history_for(t.audio, i, order));
        save_step(ctx, gf, update.video, t.video, i);
        save_step(ctx, gf, update.audio, t.audio, i);
        compute("post-adapter and solver",i,probe ? preview_layers : -1,false,post_build);
        final_graph_checked=stamp();
    }

    if (runtime.calls - calls_start != schedule.size() * (preview_layers - 4) ||
            runtime.read_errors != errors_start || runtime.fallback_count != fallback_start) {
        throw std::runtime_error("MAGI-2 Preview did not complete the expected shared expert passes without errors");
    }
    const auto before_phase_done=stamp();
    if (!runtime.phase_complete(false)) {
        throw std::runtime_error("MAGI-2 Preview could not complete the shared SSD request phase");
    }
    phase.completed = true;
    const auto end_phase=stamp();
    const auto denoise_end = ggml_time_us();
    ggml_backend_tensor_get(t.video.sample[schedule.size() % t.video.sample.size()], output.video, 0, n_v * sizeof(float));
    const auto video_ready=stamp();
    ggml_backend_tensor_get(t.audio.sample[schedule.size() % t.audio.sample.size()], output.audio, 0, n_a * sizeof(float));
    if (clock) {
        const auto latent_ready=stamp();
        // The original scheduler_scope cleanup already executes these exact
        // calls upon return; run that scope now once, before seal/export.
        guard.close();
        clock->stop_ns=stamp();
        const auto emit=[&](const std::string & name,const std::string & payload) {
            const auto sent=runtime.services.events->event(name,payload);
            if (!sent) throw std::runtime_error(sent.error);
        };
        for (size_t q=0;q<window_spans.size();++q) {
            const auto & tt=window_spans[q];
            clock->resident[q]={tt[0],tt[1],tt[2],tt[3]};
            std::string scalars="[";
            for (size_t k=0;k<tt.size();++k) { if(k) scalars+=",";scalars+=std::to_string(tt[k]); }
            emit("ssd.probe.rolling_resident.window","{\"layer\":"+std::to_string(q)+",\"mach_ns\":"+scalars+"]}");
        }
        emit("ssd.probe.rolling_resident.phases","{\"start_ns\":"+std::to_string(full_start)+
             ",\"request_ready_ns\":"+std::to_string(initial_graphs_ready)+
             ",\"final_graph_checked_ns\":"+std::to_string(final_graph_checked)+
             ",\"shared_phase_done_ns\":"+std::to_string(end_phase)+
             ",\"full_latents_ready_ns\":"+std::to_string(latent_ready)+
             ",\"scheduler_closed_ns\":"+std::to_string(clock->stop_ns)+"}");
        // Terminal captures include phase drain and video output; exact
        // audio-ready and subsequent existing scheduler cleanup are separately
        // named in the adjacent same-run top-level phase receipt.
        clock->terminal={before_phase_done,end_phase,video_ready,clock->stop_ns};
        if (!ssd::clock_closure::seal_after_native_drain(*clock,
             {runtime.calls-calls_start,runtime.read_requests-read_start,runtime.read_bytes-bytes_start,
              runtime.read_errors-errors_start,runtime.fallback_count-fallback_start,true,true,true,true})) {
            throw std::runtime_error("full40 exact post-solver terminal drain/clock refused");
        }
        if (resident_warm) {
            for (const auto &row:resident_proof)
                resident_planar_require(row.checked_branches==4 && row.matmuls==8 && row.glus==4 &&
                    row.cont==(resident_planar?0u:8u) && row.planes==(resident_planar?4u:0u) &&
                    row.aliases==row.planes && row.weight_bytes==resident_full40_weight_cap,
                    "incomplete original 36-layer routed planar terminal proof");
        }
        ssd::clock_closure::publish_window(*clock,*runtime.services.events);
        if (resident_warm) {
            for(size_t n=0;n<resident_proof.size();++n) {
                const auto &x=resident_proof[n];
                emit("ssd.probe.magi2.routed_resident_planar_checked",
                     "{\"layer\":"+std::to_string(n+2)+",\"device\":\"MTL0\",\"mode\":"+std::to_string(int(resident_planar))+
                     ",\"native_post_drain\":true,\"branch_rows\":[29615,28672,500,443],\"checked_branches\":"+std::to_string(x.checked_branches)+
                     ",\"matmuls\":"+std::to_string(x.matmuls)+",\"glu\":"+std::to_string(x.glus)+
                     ",\"target_cont\":"+std::to_string(x.cont)+",\"target_planar_cpy\":"+std::to_string(x.planes)+
                     ",\"bound_planar_aliases\":"+std::to_string(x.aliases)+",\"target_arena_bytes\":"+std::to_string(x.target_bytes)+
                     ",\"cpu_arena_bytes\":"+std::to_string(x.cpu_bytes)+",\"resident_released_bytes\":"+std::to_string(x.weight_bytes)+"}");
            }
        }
        auto & r=probe->receipt;
        r.peak_device_workspace_bytes=peak_device_workspace;
        r.expert_calls=runtime.calls-calls_start;r.expert_reads=runtime.read_requests-read_start;
        r.expert_read_bytes=runtime.read_bytes-bytes_start;r.request_prepare_us=uint64_t(denoise_start-started);
        r.denoise_graph_us=uint64_t(denoise_end-denoise_start);
    }
    return {runtime.calls - calls_start, runtime.read_requests - read_start, runtime.read_bytes - bytes_start,
        uint64_t(denoise_start - started), uint64_t(denoise_end - denoise_start),
        peak_device_workspace};
}
} // namespace llama_magi2
#endif // LLAMA_SSD_STORE
