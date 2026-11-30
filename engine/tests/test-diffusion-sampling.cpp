#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-diffusion-sampling.h"
#include "models/magi2-preview-pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>

using llama_diffusion::flow_history;
using llama_diffusion::flow_step;
using llama_diffusion::flow_unipc_schedule;

namespace {

using latent = std::array<float, 4>;

struct modality {
    latent sample;
    latent previous_sample{};
    latent previous_x0{};
    latent older_x0{};
};

struct predictions {
    ggml_tensor * cond;
    ggml_tensor * uncond;
};

struct graph_input {
    ggml_tensor * sample;
    flow_history history;
};

graph_input make_input(ggml_context * ctx, int order) {
    auto input = [ctx]() {
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
        ggml_set_input(x);
        return x;
    };
    return {input(), {order ? input() : nullptr, order ? input() : nullptr, order == 2 ? input() : nullptr}};
}

predictions fake_denoiser(ggml_context * ctx, ggml_tensor * state, int step, bool audio) {
    // Deliberately depend on the current latent AND step so a stale latent,
    // missing corrector, swapped CFG halves or shared modality history fails.
    if (audio) {
        return {ggml_scale_bias(ctx, state, -0.10f, (step + 0.5f) * 0.02f),
                ggml_scale_bias(ctx, state,  0.12f, -(step + 1) * 0.01f)};
    }
    return {ggml_scale_bias(ctx, state,  0.15f, (step + 1) * 0.03f),
            ggml_scale_bias(ctx, state, -0.08f, (step - 2) * 0.02f)};
}

void execute_step(ggml_backend_t cpu, const flow_unipc_schedule & schedule,
        size_t i, modality & video, modality & audio) {
    constexpr size_t max_nodes = 128;
    ggml_init_params params{ggml_tensor_overhead() * max_nodes +
        ggml_graph_overhead_custom(max_nodes, false), nullptr, true};
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx);
    auto * graph = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, max_nodes, false, false);
    GGML_ASSERT(sched);

    const auto make_step = [&](const graph_input & in, bool is_audio) {
        const auto vel = fake_denoiser(ctx, in.sample, static_cast<int>(i), is_audio);
        auto step = schedule.build_step(ctx, i, in.sample, vel.cond, vel.uncond,
                                       is_audio ? 7.0f : 5.0f, in.history);
        // Mark both caller-owned history outputs as live through the graph.
        ggml_set_output(step.next_sample);
        ggml_build_forward_expand(graph, step.next_sample);
        if (step.history.previous_sample) {
            ggml_set_output(step.history.previous_sample);
            ggml_set_output(step.history.previous_x0);
        }
        return step;
    };

    int order = schedule.corrector_order(i);
    const auto v_in = make_input(ctx, order);
    const auto a_in = make_input(ctx, order);
    const auto v_out = make_step(v_in, false);
    const auto a_out = make_step(a_in, true);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));

    auto set = [](ggml_tensor * dst, const latent & values) {
        if (dst) {
            ggml_backend_tensor_set(dst, values.data(), 0, sizeof(values));
        }
    };
    auto set_inputs = [&](const graph_input & in, const modality & m) {
        set(in.sample, m.sample);
        set(in.history.previous_sample, m.previous_sample);
        set(in.history.previous_x0, m.previous_x0);
        set(in.history.older_x0, m.older_x0);
    };
    set_inputs(v_in, video);
    set_inputs(a_in, audio);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);

    auto get = [](const ggml_tensor * src, latent & values) {
        if (src) {
            ggml_backend_tensor_get(src, values.data(), 0, sizeof(values));
        }
    };
    auto get_outputs = [&](const flow_step & out, modality & m) {
        m.older_x0 = m.previous_x0;
        get(out.history.previous_sample, m.previous_sample);
        get(out.history.previous_x0, m.previous_x0);
        get(out.next_sample, m.sample);
    };
    get_outputs(v_out, video);
    get_outputs(a_out, audio);

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
}

void check(const latent & actual, const latent & expected, float tolerance) {
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > tolerance) {
            std::fprintf(stderr, "latent[%zu] actual %.9f, expected %.9f (tolerance %.3g)\n",
                         i, actual[i], expected[i], tolerance);
            GGML_ABORT("flow UniPC reference mismatch");
        }
    }
}

template<typename Fn> void must_reject(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    }
    GGML_ABORT("invalid flow UniPC configuration was accepted");
}


void check_packed_preview(ggml_backend_t cpu) {
    using namespace llama_magi2;
    constexpr int32_t cond_text_rows = 21, uncond_text_rows = 37;
    const preview_t2v_layout layout(448, 256, cond_text_rows, uncond_text_rows);
    GGML_ASSERT(layout.grid_t() == 32 && layout.grid_h() == 16 && layout.grid_w() == 28);
    GGML_ASSERT(layout.video_rows() == 14336 && layout.audio_rows() == 250);
    const auto v_rows = layout.video_rows(), a_rows = layout.audio_rows();
    const auto & seg = layout.segments();
    GGML_ASSERT(seg[0].video_begin == 0 && seg[0].audio_begin == v_rows &&
        seg[0].text_begin == v_rows + a_rows && seg[0].end == v_rows + a_rows + cond_text_rows);
    GGML_ASSERT(seg[1].video_begin == seg[0].end && seg[1].audio_begin == seg[0].end + v_rows &&
        seg[1].text_begin == seg[0].end + v_rows + a_rows &&
        layout.packed_rows() == 2 * (v_rows + a_rows) + cond_text_rows + uncond_text_rows);

    constexpr size_t max_nodes = 64;
    ggml_init_params params{ggml_tensor_overhead() * max_nodes +
        ggml_graph_overhead_custom(max_nodes, false), nullptr, true};
    auto * ctx = ggml_init(params);
    GGML_ASSERT(ctx);
    auto * projected = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, preview_audio_channels, layout.packed_rows());
    auto * video = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, preview_video_channels, v_rows);
    auto * audio = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, preview_audio_channels, a_rows);
    for (auto * tensor : {projected, video, audio}) {
        ggml_set_input(tensor);
    }

    const flow_unipc_schedule schedule(preview_training_steps, 1, preview_flow_shift);
    const auto step = build_preview_cfg_step(ctx, layout, schedule, 0, projected, video, audio);
    auto * graph = ggml_new_graph_custom(ctx, max_nodes, false);
    for (auto * tensor : {step.video.next_sample, step.audio.next_sample}) {
        ggml_set_output(tensor);
        ggml_build_forward_expand(graph, tensor);
    }
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, max_nodes, false, false);
    GGML_ASSERT(sched && ggml_backend_sched_alloc_graph(sched, graph));

    std::vector<float> raw(ggml_nelements(projected), 999.0f);
    auto write_rows = [&](int64_t begin, int64_t rows, int64_t channels, float base) {
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < channels; ++c) {
                raw[(begin + r) * preview_audio_channels + c] = base + float((r + c) % 4) * 0.125f;
            }
        }
    };
    write_rows(seg[0].video_begin, v_rows, preview_video_channels, 0.25f);
    write_rows(seg[1].video_begin, v_rows, preview_video_channels, 0.50f);
    write_rows(seg[0].audio_begin, a_rows, preview_audio_channels, 0.75f);
    write_rows(seg[1].audio_begin, a_rows, preview_audio_channels, 0.125f);
    ggml_backend_tensor_set(projected, raw.data(), 0, ggml_nbytes(projected));

    auto set_constant = [](ggml_tensor * t, float value) {
        std::vector<float> data(ggml_nelements(t), value);
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    };
    set_constant(video, 1.0f);
    set_constant(audio, -1.0f);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);

    auto check_output = [&](ggml_tensor * t, float initial, float cond, float uncond, float guidance) {
        std::vector<float> data(ggml_nelements(t));
        ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        for (int64_t r = 0; r < t->ne[1]; ++r) {
            for (int64_t c = 0; c < t->ne[0]; ++c) {
                const float vel = uncond + float((r + c) % 4) * 0.125f + guidance * (cond - uncond);
                const float want = initial - schedule.sigma(0) * vel;
                GGML_ASSERT(std::fabs(data[r * t->ne[0] + c] - want) < 1e-6f);
            }
        }
    };
    check_output(step.video.next_sample, 1.0f, 0.25f, 0.50f, preview_video_cfg);
    check_output(step.audio.next_sample, -1.0f, 0.75f, 0.125f, preview_audio_cfg);
    must_reject([&] { build_preview_cfg_step(ctx, layout, schedule, 0, projected, audio, video); });

    ggml_backend_sched_free(sched);
    ggml_free(ctx);

    must_reject([] { preview_t2v_layout bad(15, 256, 2, 2); });
    must_reject([] { preview_t2v_layout bad(448, 256, 0, 2); });
    must_reject([] { preview_t2v_layout bad(448, 256, 2, -1); });
    must_reject([] { preview_t2v_layout bad(INT32_MAX, INT32_MAX, 2, 2); });
    const preview_t2v_layout high(896, 512, 21, 0);
    GGML_ASSERT(high.video_rows() == 4 * v_rows && high.segments()[1].text_begin == high.packed_rows());
}

void check_row_metadata() {
    using namespace llama_magi2;
    const preview_t2v_layout layout(448, 256, 23, 41);
    std::vector<float> coords(layout.packed_rows() * preview_coordinate_width, 9e9f);
    std::vector<int32_t> mods(layout.packed_rows(), -1);
    fill_preview_row_metadata(layout, coords.data(), coords.size(), mods.data(), mods.size());

    auto check_pos = [&](int64_t row, int32_t modality, const std::array<float, 9> & expected) {
        GGML_ASSERT(mods[row] == modality);
        GGML_ASSERT(std::equal(expected.begin(), expected.end(), coords.data() + row * 9));
    };
    for (const auto & s : layout.segments()) {
        const auto ntext = static_cast<float>(s.end - s.text_begin);
        check_pos(s.video_begin, 0, {0, 0, 0, 32, 16, 28, 32, 16, 28});
        check_pos(s.video_begin + 28, 0, {0, 1, 0, 32, 16, 28, 32, 16, 28});
        check_pos(s.video_begin + 28 * 16, 0, {1, 0, 0, 32, 16, 28, 32, 16, 28});
        check_pos(s.audio_begin - 1, 0, {31, 15, 27, 32, 16, 28, 32, 16, 28});
        check_pos(s.audio_begin, 1, {0, 0, 0, 250, 1, 1, 32, 1, 1});
        check_pos(s.text_begin - 1, 1, {249, 0, 0, 250, 1, 1, 32, 1, 1});
        check_pos(s.text_begin, 2, {-ntext, 0, 0, ntext, 1, 1, 1, 1, 1});
        check_pos(s.end - 1, 2, {-1, 0, 0, ntext, 1, 1, 1, 1, 1});
    }
    GGML_ASSERT(std::all_of(mods.begin(), mods.end(), [](int32_t m) { return m >= 0 && m <= 2; }));
    must_reject([&] { fill_preview_row_metadata(layout, coords.data(), coords.size() - 1, mods.data(), mods.size()); });
}

void check_preview_noise() {
    using namespace llama_magi2;
    const preview_t2v_layout layout(16, 16, 2, 3);
    const auto vn = static_cast<size_t>(layout.video_rows() * preview_video_channels);
    const auto an = static_cast<size_t>(layout.audio_rows() * preview_audio_channels);
    std::vector<float> video(vn), audio(an), v2(vn), a2(an);
    initialize_preview_noise(layout, 42, video.data(), vn, audio.data(), an);
    initialize_preview_noise(layout, 42, v2.data(), vn, a2.data(), an);
    GGML_ASSERT(video == v2 && audio == a2);
    initialize_preview_noise(layout, (uint64_t{1} << 32) + 42, v2.data(), vn, a2.data(), an);
    GGML_ASSERT(video != v2 && audio != a2);

    // Oracle uses the standard MT generator's serial stream explicitly rather
    // than the request helper's ordering; the first pair of video samples
    // occupies different rows, not channels, and audio starts after the
    // complete video draw even though the tensors are separate.
    std::seed_seq words{42u, 0u};
    std::mt19937 rng(words);
    auto pair = [&]() {
        constexpr double quantum = 4294967296.0;
        const double u = (rng() + 0.5) / quantum, v = (rng() + 0.5) / quantum;
        const double radius = std::sqrt(-2 * std::log(u)), phase = 2 * std::acos(-1.0) * v;
        return std::array<float, 2>{static_cast<float>(radius * std::cos(phase)),
                                    static_cast<float>(radius * std::sin(phase))};
    };
    const auto first_video = pair();
    GGML_ASSERT(std::fabs(video[0] - first_video[0]) < 1e-7f);
    GGML_ASSERT(std::fabs(video[preview_video_channels] - first_video[1]) < 1e-7f);
    rng.discard(vn - 2);
    const auto first_audio = pair();
    GGML_ASSERT(std::fabs(audio[0] - first_audio[0]) < 1e-7f);
    GGML_ASSERT(std::fabs(audio[1] - first_audio[1]) < 1e-7f);

    must_reject([&] { initialize_preview_noise(layout, 42, video.data(), vn - 1, audio.data(), an); });
    must_reject([&] { initialize_preview_noise(layout, 42, video.data(), vn, nullptr, an); });
    must_reject([] { preview_t2v_layout bad(448, 256, 2, preview_text_max_rows + 1); });
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu);
    // Expected results obtained from the released SandAI sampler's CPU
    // FlowUniPCMultistepScheduler (f68a0f9, F32 latents, fixed video/audio CFG).
    const latent expected_v4[] = {
        {2.173960447f, -0.870298147f, 3.886355639f, 1.698294997f},
        {1.960354686f, -0.829215705f, 3.529487610f, 1.524484277f},
        {1.533358693f, -0.766208291f, 2.826864719f, 1.174051404f},
        {0.021478415f, -0.556402266f, 0.346536160f, -0.068815589f},
    };
    const latent expected_a4[] = {
        {0.100545824f, 2.123265028f, 1.271593809f, -1.602796674f},
        {0.080184460f, 2.336284876f, 1.386347771f, -1.819689393f},
        {-0.019873591f, 2.836673021f, 1.633916378f, -2.425386429f},
        {-0.550415576f, 5.144402027f, 2.746583700f, -5.346051216f},
    };
    for (int steps : {1, 4, 100}) {
        const flow_unipc_schedule schedule(1000, steps, 7.0);
        GGML_ASSERT(schedule.size() == static_cast<size_t>(steps) && schedule.sigma(steps) == 0.0f);
        GGML_ASSERT(schedule.timestep(0) == 999 && schedule.normalized_timestep(0) == 0.999f);
        GGML_ASSERT(std::fabs(schedule.sigma(0) - 0.999857008f) < 1e-7f);
        if (steps == 4) {
            GGML_ASSERT(schedule.timestep(1) == 954 && schedule.timestep(2) == 874 && schedule.timestep(3) == 699);
            GGML_ASSERT(schedule.corrector_order(0) == 0 && schedule.corrector_order(1) == 1 &&
                        schedule.corrector_order(2) == 2 && schedule.corrector_order(3) == 0);
        }
        if (steps == 100) {
            GGML_ASSERT(schedule.timestep(1) == 998 && schedule.timestep(99) == 65);
        }

        modality v{{2.3f, -0.9f, 4.1f, 1.8f}}, a{{0.1f, 2.0f, 1.2f, -1.5f}};
        for (int i = 0; i < steps; ++i) {
            execute_step(cpu, schedule, i, v, a);
            if (steps == 4) {
                check(v.sample, expected_v4[i], 4e-6f);
                check(a.sample, expected_a4[i], 4e-6f);
            }
        }
        if (steps == 1) {
            check(v.sample, {-0.470603704f, -0.247093439f, -0.596328259f, -0.435680389f}, 1e-6f);
            check(a.sample, {0.111998297f, 4.709612370f, 2.773775101f, -3.759677172f}, 1e-6f);
        }
        if (steps == 100) {
            check(v.sample, {-3.033989906f, -4.132038593f, -2.416339159f, -3.205560684f}, 1e-4f);
            check(a.sample, {-30.845678329f, -22.990848541f, -26.298141479f, -37.460250854f}, 1e-4f);
        }
    }

    must_reject([] { flow_unipc_schedule bad(1000, 0, 7.0); });
    must_reject([] { flow_unipc_schedule bad(1000, 1000, 7.0); });
    must_reject([] { flow_unipc_schedule bad(1000, 4, -1.0); });
    const flow_unipc_schedule schedule(1000, 4, 7.0);
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
    GGML_ASSERT(ctx);
    auto * row = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    auto * wrong = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 4);
    must_reject([&] { schedule.build_step(ctx, 0, row, wrong, row, 5.0f); });
    must_reject([&] { schedule.build_step(ctx, 2, row, row, row, 5.0f, {row, row, nullptr}); });
    ggml_free(ctx);

    check_packed_preview(cpu);
    check_preview_noise();
    check_row_metadata();
    ggml_backend_free(cpu);
}
