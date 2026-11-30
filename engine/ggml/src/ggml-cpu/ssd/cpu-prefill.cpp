#include "ggml-ssd/telemetry/fixed-work-v1.h"
#include "ggml-ssd/telemetry/warm_control_data.h"
#include "ggml-ssd/telemetry/same-run-window.h"
#include "ggml-ssd/platform/memory.h"
#include "ssd/cpu-prefill.h"
#include "ssd/cpu-sink-internal.h"
#include "../../ggml-ssd/io/ring-types.h"
#include "../quants.h"
#include "../vec.h"
#if defined(__APPLE__) && defined(__aarch64__)
#include "bf16-down-certified-arm.h"
#include "ggml-ssd/gpu/exact-upper.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using prefill_clock = std::chrono::steady_clock;
static double elapsed_us(prefill_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(prefill_clock::now() - start).count();
}

static void prefill_error(char * dst, size_t size, const char * message) {
    if (dst && size) { std::snprintf(dst, size, "%s", message); }
}

static bool prefill_activation_valid(const ssd_cpu_sink_activation * activation) {
    if (!activation || (activation->post_exp_norm &&
            (!std::isfinite(activation->post_exp_norm_eps) || activation->post_exp_norm_eps <= 0.0f))) { return false; }
    switch (activation->kind) {
        case SSD_CPU_SINK_ACTIVATION_SITU:
            return std::isfinite(activation->situ_beta) && activation->situ_beta > 0.0f &&
                std::isfinite(activation->situ_linear_beta);
        case SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP:
            return !std::isnan(activation->swiglu_limit) && activation->swiglu_limit > 1e-6f;
        case SSD_CPU_SINK_ACTIVATION_SWIGLU:
            return true;
        case SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16:
            return !activation->post_exp_norm && std::isfinite(activation->swiglu_limit) && activation->swiglu_limit > 0.0f;
        default:
            return false;
    }
}

static void prefill_mxfp4_dot_pair(ggml_vec_dot_t dot, int n, float * out,
        const void * weights, const void * input0, const void * input1) {
#if defined(__x86_64__) || defined(_M_X64)
    (void) dot;
    ggml_vec_dot_mxfp4_q8_0_2x(n, out, weights, input0, input1);
#else
    dot(n, out + 0, 0, weights, 0, input0, 0, 1);
    dot(n, out + 1, 0, weights, 0, input1, 0, 1);
#endif
}

static void prefill_mxfp4_dot_quad(ggml_vec_dot_t dot, int n, float * out,
        const void * weights, const void * input0, const void * input1,
        const void * input2, const void * input3) {
#if defined(__x86_64__) || defined(_M_X64)
    (void) dot;
    ggml_vec_dot_mxfp4_q8_0_4x(n, out, weights, input0, input1, input2, input3);
#else
    dot(n, out + 0, 0, weights, 0, input0, 0, 1);
    dot(n, out + 1, 0, weights, 0, input1, 0, 1);
    dot(n, out + 2, 0, weights, 0, input2, 0, 1);
    dot(n, out + 3, 0, weights, 0, input3, 0, 1);
#endif
}

static void prefill_bf16_dot_pair(ggml_vec_dot_t dot, int n, float * out,
        const void * weights, const void * input0, const void * input1) {
#ifdef GGML_BF16_AVX2_PAIR
    (void) dot;
    ggml_vec_dot_bf16_2x(n, out, static_cast<const ggml_bf16_t *>(weights),
        static_cast<const ggml_bf16_t *>(input0), static_cast<const ggml_bf16_t *>(input1));
#else
    dot(n, out + 0, 0, weights, 0, input0, 0, 1);
    dot(n, out + 1, 0, weights, 0, input1, 0, 1);
#endif
}

struct prefill_column {
    int token;
    std::vector<int> slots; // original flattened token/slot positions
};

struct prefill_group {
    int32_t expert;
    std::vector<prefill_column> columns;
};

} // namespace

struct ssd_cpu_prefill {
    ssd_cpu_sink * sink;
    std::mutex mutex;
    std::vector<prefill_group> groups;
    std::vector<int32_t> expert_ids;
    std::vector<int32_t> group_of_expert; // expert ID -> group, -1 while untouched
    std::vector<int32_t> route_request_index;
    std::vector<uint8_t> consumed; // groups the CPU computed; the GPU tier added the others into output
    // activation_up: SWIGLU's u beside g in activation until the chunk is gated
    std::vector<float> activation, activation_up, routed_output, post_exp_output;
    std::vector<ggml_bf16_t> routed_output_bf16;
    static constexpr int private_bf16_latent = 256;
    bool use_private_bf16_slots = false;
    bool use_sparse_bf16_slots = false;
    bool use_exact_bf16_pairs = false;
    bool use_exact_bf16_quads = false;
#if defined(__APPLE__) && defined(__aarch64__)
    bool report_certified_down = false, use_certified_down = false;
    std::atomic<uint64_t> down_interval_pairs{0}, down_fallback_pairs{0}, down_certified_slots{0};
    const ssd_exact_upper_api_v1 * exact_upper_api = nullptr;
    void * exact_upper_context = nullptr;
    void * exact_upper_ahead_context = nullptr;
    bool exact_upper_ahead_attempted = false, exact_upper_ahead_requested = false;
    struct pending_upper_projection {
        void * context = nullptr;
        size_t request = 0, columns = 0, previous = 0;
        ssd_exact_upper_kernel kernel = SSD_EXACT_UPPER_INTEGER;
        uint64_t ahead_submit_ns = 0;
    } pending_upper;
    ssd_exact_upper_result exact_upper_result{};
    struct cpu_tail_stages {
        size_t groups = 0;
        double up_gate_us = 0, hidden_quantize_us = 0, down_us = 0;
    } cpu_tail;
    bool observe_exact_upper = false, use_exact_upper = false;
    std::array<ssd_exact_upper_kernel, SSD_EXACT_UPPER_BUCKETS> exact_upper_kernels{};
    std::array<unsigned, SSD_EXACT_UPPER_MAX_COLUMNS + 1> exact_upper_widths{};
    uint64_t exact_upper_commands = 0, exact_upper_failures = 0, exact_upper_gpu_ns = 0;
    std::atomic<uint64_t> exact_upper_dots{0};
    struct exact_upper_command {
        uint64_t begin, end;
        size_t expert, columns;
        ssd_exact_upper_kernel kernel;
        size_t previous;
        uint64_t ahead_submit_ns;
    };
    std::array<exact_upper_command, 3072> exact_upper_intervals{};
#endif
    bool bf16_input_bounded = false, bf16_hidden_bounded = false;
    std::array<bool, SSD_EXPERT_ROLES> bf16_weights_bounded{};
    std::atomic<uint64_t> exact_bf16_pairs{0};
    std::atomic<uint64_t> exact_bf16_quads{0};
    std::array<bool,3072> expected_gpu{};
    std::vector<uint32_t> sparse_slot_index;
    std::vector<uint8_t> quant_input, quant_hidden;
    size_t quant_input_offset = 0, quant_input_mapping = 0;

    uint8_t * packed_input_data() { return quant_input.data() + quant_input_offset; }
    std::array<std::vector<ggml_bf16_t>, SSD_EXPERT_ROLES> canonical_weights;
    uint32_t output_inner_roles = 0;
    // up and gate may be of different types, each with its own vec_dot, against one quantized input
    ggml_vec_dot_t dot_up = nullptr, dot_gate = nullptr, dot_down = nullptr;
    ggml_from_float_t quantize_input = nullptr, quantize_hidden = nullptr;
    int latent = 0, hidden = 0;
    int ntokens = 0, nslots = 0;
    int max_graph_rows = 0, top1_graph_rows = 0, top2_graph_rows = 0;
    size_t row_bytes_up = 0, row_bytes_gate = 0, row_bytes_down = 0;
    size_t quant_bytes_input = 0, quant_bytes_hidden = 0;
    const char * up_data = nullptr, * gate_data = nullptr, * down_data = nullptr;
    const float * weights = nullptr;
    float * output = nullptr;
    const prefill_group * active_group = nullptr;
    ssd_cpu_sink_activation activation_config = {};

    // Threads claim row chunks from a shared counter instead of a static
    // rows*ith/nth split, so a slow core (e.g. an LP-E core) no longer gates
    // every expert. Rows stay independent, so the arithmetic and the per-row
    // accumulation order are unchanged. A chunk starts at a multiple of 16 rows,
    // a multiple of every fixed ggml_vec_swiglu_f32 vector width (the predicated
    // ones have no scalar tail), and ends 16 rows later or at the row's end: gated
    // alone, it splits into vector body and scalar tail as the whole row would.
    // The final slot-order sums claim whole tokens from the same counter.
    static constexpr int row_chunk = 16;
    int column_block = 16; // 0 keeps the row-major order
    std::atomic<int> dynamic_next{0};
    bool down_phase = false;
    int mxfp4_gemm = 2; // 0: scalar, 1: two columns, 2: four columns
    int active_mxfp4_gemm = 0;
    ssd_cpu_sink_parallel_fn compute_rows = parallel_rows<false>;
    bool group_trace = false;
    ssd_cpu_prefill_stats current = {};

    explicit ssd_cpu_prefill(ssd_cpu_sink * shared_sink) : sink(shared_sink) {
        group_trace = ssd_cpu_sink_debug(sink).trace;
        if (!sink) { throw std::runtime_error("CPU prefill needs a sink"); }
    }

    // The workspace of a pass of `ntokens` tokens through a layer of kernels `k`, with `nslots` routes a token and
    // `columns` tokens for the expert that takes the most: activation, activation_up (SWIGLU's u beside g),
    // post_exp_output and routed_output in floats, then quant_hidden and quant_input in bytes. Each CPU route's
    // weighted output (routed_output) is kept for the graph's slot-order sum per token; a route the GPU tier serves
    // is never written or read there.
    struct workspace_sizes {
        size_t floats[4], bytes[2];
        std::array<size_t, SSD_EXPERT_ROLES> canonical{};
    };
    void set_canonical_sizes(workspace_sizes & sizes, uint32_t roles) const {
        for (int r = 0; r < SSD_EXPERT_ROLES; ++r) {
            if (ssd::store::output_inner(roles, r)) {
                sizes.canonical[r] = size_t(latent) * size_t(hidden);
            }
        }
    }
    workspace_sizes sizes_of(size_t columns, size_t ntokens, size_t nslots, const ssd_cpu_expert_kernels & k,
            bool swiglu, bool post_exp_norm) const {
        return {
            { columns * size_t(hidden), swiglu ? columns * size_t(hidden) : 0,
              post_exp_norm ? columns * size_t(latent) : 0, ntokens * nslots * size_t(latent) },
            { columns * k.hidden_row_bytes, ntokens * k.input_row_bytes },
        };
    }

    // The workspace at `sizes`, as host memory outside the caches: the sink's host-memory ledger makes room for what
    // it adds before any read and refuses only what the envelope cannot hold. A buffer that grows is replaced whole,
    // the old one alive until the new one holds its values, so each is priced at its new size. `exact` gives back
    // what a buffer holds beyond its size first, for a pass reserved with its graph (ssd::host::requester::pass).
    void hold(const workspace_sizes & sizes, bool exact) {
        std::vector<float> * floats[] = { &activation, &activation_up, &post_exp_output, &routed_output };
        std::vector<uint8_t> * bytes[] = { &quant_hidden, &quant_input };
        uint64_t growth = 0;
        for (size_t i = 0; i < 4; ++i) {
            if (exact && floats[i]->capacity() > sizes.floats[i]) { std::vector<float>().swap(*floats[i]); }
            if (sizes.floats[i] > floats[i]->capacity()) { growth += uint64_t(sizes.floats[i]) * sizeof(float); }
        }
        for (size_t i = 0; i < 2; ++i) {
            if (exact && bytes[i]->capacity() > sizes.bytes[i]) { std::vector<uint8_t>().swap(*bytes[i]); }
            if (sizes.bytes[i] > bytes[i]->capacity()) { growth += uint64_t(sizes.bytes[i]); }
        }
        for (int r = 0; r < SSD_EXPERT_ROLES; ++r) {
            auto & buffer = canonical_weights[r];
            if (exact && buffer.capacity() > sizes.canonical[r]) { std::vector<ggml_bf16_t>().swap(buffer); }
            if (sizes.canonical[r] > buffer.capacity()) { growth += uint64_t(sizes.canonical[r]) * sizeof(ggml_bf16_t); }
        }
        ssd_cpu_sink_host_grow(sink, growth, [&] {
            // reserve allocates exactly the priced size; resize then writes every new element
            for (size_t i = 0; i < 4; ++i) { floats[i]->reserve(sizes.floats[i]); floats[i]->resize(sizes.floats[i]); }
            for (size_t i = 0; i < 2; ++i) { bytes[i]->reserve(sizes.bytes[i]); bytes[i]->resize(sizes.bytes[i]); }
            for (int r = 0; r < SSD_EXPERT_ROLES; ++r) {
                canonical_weights[r].reserve(sizes.canonical[r]);
                canonical_weights[r].resize(sizes.canonical[r]);
            }
        }, exact);
    }

    // Before a prompt pass of `ntokens` tokens: the workspace the pass can need on any of the sink's routed layers,
    // one expert taking every token, held at exactly that size. A run of the pass then grows nothing.
    void reserve(int ntokens, int nslots, bool swiglu, bool post_exp_norm) {
        const ssd_expert_layout & layout = ssd_cpu_sink_layout(sink);
        latent = layout.latent; hidden = layout.hidden;
        workspace_sizes most = {};
        for (int i = 0; i < layout.n_layers; ++i) {
            const ssd_cpu_expert_kernels * k = ssd_cpu_sink_kernels(sink, layout.layers[i].id);
            if (!k) { continue; }
            const auto sizes = sizes_of(size_t(ntokens), size_t(ntokens), size_t(nslots), *k, swiglu, post_exp_norm);
            set_canonical_sizes(most, k->output_inner_roles);
            for (size_t j = 0; j < 4; ++j) { most.floats[j] = std::max(most.floats[j], sizes.floats[j]); }
            for (size_t j = 0; j < 2; ++j) { most.bytes[j] = std::max(most.bytes[j], sizes.bytes[j]); }
        }
        hold(most, true);
    }

    ~ssd_cpu_prefill() {
#if defined(__APPLE__) && defined(__aarch64__)
        if (exact_upper_ahead_context) {
            exact_upper_api->destroy(exact_upper_ahead_context);
        }
        if (exact_upper_context) {
            exact_upper_api->destroy(exact_upper_context);
        }
#endif
    }

    size_t bf16_slot_offset(int route) const {
        return size_t(use_sparse_bf16_slots ? sparse_slot_index[size_t(route)] : uint32_t(route)) * size_t(latent);
    }

#if defined(__APPLE__)
    const char * replay_setting(const char * name) const noexcept {
        const auto & replay = ssd_cpu_sink_debug(sink).same_run;
        return replay ? replay->setting(name) : nullptr;
    }
#endif

    // A pass of routed layer `layer`: its format's kernels, which the sink chose when it was created.
    void prepare(int32_t layer, const int32_t * ids, const float * route_weights, int nslots, int ntokens) {
        const ssd_cpu_expert_kernels * k = ssd_cpu_sink_kernels(sink, layer);
        if (!k) { throw std::runtime_error("CPU prefill of a layer that is not a routed layer"); }
        if (activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16 && !k->bf16) {
            throw std::runtime_error("OAI SwiGLU BF16 requires BF16 expert projections");
        }
        output_inner_roles = k->output_inner_roles;
        const ssd_expert_layout & layout = ssd_cpu_sink_layout(sink);
        latent = layout.latent; hidden = layout.hidden;
#if defined(__APPLE__)
        const char * trial = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CPU_BF16_SLOTS_V1");
        if (trial && std::strcmp(trial, "1") == 0) {
            const char * fixed = replay_setting("INFERSSD_TEST_MTL0_FULL40_FIXED_WORK_V1");
            const char * warm = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CONTROL_V1");
            if (!fixed || std::strcmp(fixed, "1") != 0 || !warm || std::strcmp(warm, "1") != 0 ||
                    layer < 2 || layer > 37 || ntokens != 355380 || nslots != 6 ||
                    latent != private_bf16_latent || hidden != 1280 ||
                    activation_config.kind != SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16 ||
                    activation_config.post_exp_norm || !routed_output.empty()) {
                throw std::runtime_error("invalid private MAGI-2 BF16 CPU slot scope");
            }
            use_private_bf16_slots = true;
        }
#endif
#if defined(__x86_64__) || defined(_M_X64)
        active_mxfp4_gemm = k->mxfp4 ? mxfp4_gemm : 0;
#else
        active_mxfp4_gemm = 0;
#endif
#ifdef GGML_BF16_AVX2_PAIR
        const bool pair = activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16 &&
                latent % 32 == 0 && hidden % 32 == 0;
        compute_rows = pair ? parallel_rows<true> : parallel_rows<false>;
#endif
        dot_up = k->dot[SSD_EXPERT_UP];
        dot_gate = k->dot[SSD_EXPERT_GATE];
        dot_down = k->dot[SSD_EXPERT_DOWN];
        quantize_input = k->quantize_input;
        quantize_hidden = k->quantize_hidden;
        row_bytes_up = k->row_bytes[SSD_EXPERT_UP];
        row_bytes_gate = k->row_bytes[SSD_EXPERT_GATE];
        row_bytes_down = k->row_bytes[SSD_EXPERT_DOWN];
        quant_bytes_input = k->input_row_bytes;
        quant_bytes_hidden = k->hidden_row_bytes;
        weights = route_weights;
        groups.clear(); expert_ids.clear();
        group_of_expert.assign(static_cast<size_t>(layout.experts), -1);
        route_request_index.assign(static_cast<size_t>(ntokens) * nslots, -1);
        // Groups in deterministic first-touch order, the order of disk streaming.
        for (int token = 0; token < ntokens; ++token) {
            for (int slot = 0; slot < nslots; ++slot) {
                const int route = token * nslots + slot;
                const int32_t expert = ids[route];
                if (expert < 0) { continue; }
                if (expert >= layout.experts || !std::isfinite(weights[route]) || weights[route] < 0.0f) {
                    throw std::runtime_error("invalid CPU prefill expert ID or weight");
                }
                ++current.routed_slots;
                int32_t & index = group_of_expert[size_t(expert)];
                if (index < 0) {
                    index = int32_t(groups.size());
                    groups.push_back({ expert, {} });
                    expert_ids.push_back(expert);
                }
                auto group = groups.begin() + index;
                route_request_index[size_t(route)] = index;
                // Tokens are visited in order, so repeated slots for the same
                // expert/token are adjacent in this expert's column list.
                if (group->columns.empty() || group->columns.back().token != token) {
                    group->columns.push_back({ token, {} });
                    ++current.expert_token_pairs;
                }
                group->columns.back().slots.push_back(route);
                current.max_group_tokens = std::max(current.max_group_tokens,
                        static_cast<uint64_t>(group->columns.size()));
            }
        }
        // A shared graph holds no more distinct experts than the read ring. Bound its rows by that many largest
        // disjoint groups (their duplicate slots already share one column), clipped to the graph lane's token limit.
        std::array<size_t, ssd::io::expert_ring_depth> busiest{};
        for (const auto & group : groups) {
            size_t rows = group.columns.size();
            for (auto & top : busiest) {
                if (rows > top) { std::swap(top, rows); }
            }
        }
        size_t graph_rows = 0;
        for (size_t rows : busiest) { graph_rows += rows; }
        max_graph_rows = static_cast<int>(std::min(size_t(ntokens), graph_rows));
        top1_graph_rows = static_cast<int>(std::min(size_t(ntokens), busiest[0]));
        top2_graph_rows = static_cast<int>(std::min(size_t(ntokens), busiest[0]+busiest[1]));
        const size_t columns = static_cast<size_t>(current.max_group_tokens);
        const bool swiglu = activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU;
        // Each CPU route's weighted output (routed_output), for the graph's slot-order sum per token; a route the
        // GPU tier serves is never written or read there. The workspace grows with the pass, as host memory outside
        // the caches: before any read, the sink's host-memory ledger makes room for what it adds and refuses only
        // what the envelope cannot hold. A buffer that grows is replaced whole, the old one alive until the new one
        // holds its values, so each is priced at its new size.
        const size_t routes = static_cast<size_t>(ntokens) * size_t(nslots) * size_t(latent);
        const size_t input_payload = size_t(ntokens) * quant_bytes_input;
        size_t input_page = 1;
#if defined(__APPLE__) && defined(__aarch64__)
        if (const char * mode = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_INDEXED_INPUT_V1");
                mode && std::strcmp(mode,"1") == 0) {
            input_page = ssd::platform::page_size();
            if (input_page <= 1 || input_payload > SIZE_MAX - 2 * input_page) {
                throw std::runtime_error("invalid mapped BF16 input allocation extent");
            }
        }
#endif
        const size_t rounded_input = (input_payload + input_page - 1) / input_page * input_page;
        const size_t sizes[] = {
            columns * size_t(hidden), swiglu ? columns * size_t(hidden) : 0,
            activation_config.post_exp_norm ? columns * size_t(latent) : 0, use_private_bf16_slots ? 0 : routes,
            columns * quant_bytes_hidden, rounded_input + input_page - 1,
        };
        std::vector<float> * floats[] = { &activation, &activation_up, &post_exp_output, &routed_output };
        std::vector<uint8_t> * bytes[] = { &quant_hidden, &quant_input };
        uint64_t growth = 0;
        for (size_t i = 0; i < 4; ++i) {
            if (sizes[i] > floats[i]->capacity()) { growth += uint64_t(sizes[i]) * sizeof(float); }
        }
        for (size_t i = 0; i < 2; ++i) {
            if (sizes[4 + i] > bytes[i]->capacity()) { growth += uint64_t(sizes[4 + i]); }
        }
        size_t cpu_slots = size_t(ntokens)*size_t(nslots);
        size_t index_count = 0;
#if defined(__APPLE__)
        const char * sparse_trial = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CPU_SPARSE_BF16_SLOTS_V1");
        use_sparse_bf16_slots = sparse_trial && std::strcmp(sparse_trial,"1")==0;
        if (use_sparse_bf16_slots) {
            if (!use_private_bf16_slots) { throw std::runtime_error("sparse slots need the private BF16 path"); }
            const auto & plan = ssd::clock_closure::warm_control::recorded(layer);
            if (plan.request_count!=groups.size() || plan.request_count>expected_gpu.size() ||
                    plan.gpu_count>plan.request_count || !plan.gpu_requests) {
                throw std::runtime_error("invalid sparse slots placement extent");
            }
            expected_gpu.fill(false);
            for (size_t i=0; i<plan.gpu_count; ++i) {
                const size_t id = plan.gpu_requests[i];
                if (id>=plan.request_count || expected_gpu[id]) {
                    throw std::runtime_error("invalid sparse slots GPU owner");
                }
                expected_gpu[id]=true;
            }
            index_count = cpu_slots;
            cpu_slots = 0;
            for (const int32_t group : route_request_index) {
                if (group>=0 && !expected_gpu[size_t(group)]) { ++cpu_slots; }
            }
            if (!cpu_slots || index_count!=route_request_index.size()) {
                throw std::runtime_error("invalid sparse CPU leaf extent");
            }
        }
#endif
        const size_t bf16_slots = use_private_bf16_slots ? cpu_slots*size_t(latent) : 0;
        if (index_count > sparse_slot_index.capacity()) {
            growth += uint64_t(index_count) * sizeof(uint32_t);
        }
        if (bf16_slots > routed_output_bf16.capacity()) {
            growth += uint64_t(bf16_slots) * sizeof(ggml_bf16_t);
        }
        use_exact_bf16_pairs = false;
        use_exact_bf16_quads = false;
        exact_bf16_pairs.store(0, std::memory_order_relaxed);
        exact_bf16_quads.store(0, std::memory_order_relaxed);
#if defined(__APPLE__) && defined(__aarch64__)
        if (const char * mode = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CPU_BF16_PAIRS_V1")) {
            if (std::strcmp(mode, "0") && std::strcmp(mode, "1")) {
                throw std::runtime_error("invalid CPU BF16 pair mode");
            }
            use_exact_bf16_pairs = mode[0] == '1';
            if (use_exact_bf16_pairs && (!use_sparse_bf16_slots || !k->bf16 ||
                    k->input_type != GGML_TYPE_BF16 || k->hidden_type != GGML_TYPE_BF16 ||
                    latent != 256 || hidden != 1280)) {
                throw std::runtime_error("CPU BF16 pair requires exact original warm grouped work");
            }
        }
        if (const char * mode = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CPU_BF16_QUADS_V1")) {
            if (std::strcmp(mode, "0") && std::strcmp(mode, "1")) {
                throw std::runtime_error("invalid CPU BF16 quad mode");
            }
            use_exact_bf16_quads = mode[0] == '1';
            if (use_exact_bf16_quads && (!use_exact_bf16_pairs ||
                    activation_config.kind != SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16)) {
                throw std::runtime_error("CPU BF16 quads require original paired OAI expert work");
            }
        }
        report_certified_down = use_certified_down = false;
        down_interval_pairs.store(0,std::memory_order_relaxed);
        down_fallback_pairs.store(0,std::memory_order_relaxed);
        down_certified_slots.store(0,std::memory_order_relaxed);
        if (const char * mode = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CPU_CERTIFIED_DOWN_V1")) {
            if ((std::strcmp(mode,"0") && std::strcmp(mode,"1")) || !use_exact_bf16_pairs ||
                    use_exact_bf16_quads || latent != 256 || hidden != 1280 ||
                    activation_config.kind != SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16) {
                throw std::runtime_error("certified CPU down requires the original paired BF16 expert lane");
            }
            report_certified_down = true;
            use_certified_down = mode[0] == '1';
        }
        const char * upper_mode = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CPU_EXACT_UPPER_V1");
        observe_exact_upper = upper_mode != nullptr;
        use_exact_upper = upper_mode && std::strcmp(upper_mode, "1") == 0;
        const char * ahead_mode = replay_setting("INFERSSD_TEST_MTL0_PIPELINED_EXACT_UPPER_V1");
        exact_upper_ahead_requested = ahead_mode && std::strcmp(ahead_mode,"1") == 0;
        if ((ahead_mode && !exact_upper_ahead_requested && std::strcmp(ahead_mode,"0")) ||
                (exact_upper_ahead_requested && !use_exact_upper) || pending_upper.context) {
            throw std::runtime_error("pipelined CPU projection requires a clean original Metal tail");
        }
        exact_upper_commands = exact_upper_failures = exact_upper_gpu_ns = 0;
        cpu_tail = {};
        exact_upper_dots.store(0, std::memory_order_relaxed);
        if (observe_exact_upper) {
            exact_upper_widths.fill(0);
        }
        if (upper_mode && std::strcmp(upper_mode, "0") && !use_exact_upper) {
            throw std::runtime_error("invalid original CPU exact upper mode");
        }
        if (use_exact_upper) {
            const char * kernels = replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_CPU_EXACT_UPPER_KERNELS_V1");
            if (!kernels || std::strlen(kernels) != exact_upper_kernels.size()) {
                throw std::runtime_error("exact upper requires the recorded native width policy");
            }
            for (size_t i = 0; i < exact_upper_kernels.size(); ++i) {
                const auto kernel = kernels[i];
                if (kernel != 'i' && kernel != 'm') {
                    throw std::runtime_error("invalid exact upper width policy");
                }
                exact_upper_kernels[i] = kernel == 'i' ? SSD_EXACT_UPPER_INTEGER : SSD_EXACT_UPPER_MATRIX;
            }
            if (!use_sparse_bf16_slots || !use_exact_bf16_pairs || use_exact_bf16_quads || !use_certified_down ||
                    !k->bf16 || k->input_type != GGML_TYPE_BF16 || latent != SSD_EXACT_UPPER_FEATURES ||
                    hidden != SSD_EXACT_UPPER_ROWS || quant_bytes_input != size_t(latent) * sizeof(ggml_bf16_t) ||
                    !ssd::store::output_inner(output_inner_roles, SSD_EXPERT_UP) ||
                    !ssd::store::output_inner(output_inner_roles, SSD_EXPERT_GATE)) {
                throw std::runtime_error("exact upper requires original checked raw BF16 CPU experts");
            }
            if (!exact_upper_context) {
                auto * device = ssd_cpu_sink_bound_device(sink);
                exact_upper_api = ssd_exact_upper_for_bound_device(device);
                if (!exact_upper_api) {
                    throw std::runtime_error("original Metal exact upper provider is unavailable");
                }
                ssd_cpu_sink_host_grow(sink, exact_upper_api->workspace_bytes, [&] {
                    exact_upper_context = exact_upper_api->create(device);
                    if (!exact_upper_context) {
                        throw std::runtime_error("failed to prepare exact upper Metal workspace");
                    }
                });
            }
            if (exact_upper_ahead_requested && !exact_upper_ahead_attempted) {
                exact_upper_ahead_attempted = true;
                auto * device = ssd_cpu_sink_bound_device(sink);
                try {
                    ssd_cpu_sink_host_grow(sink, exact_upper_api->workspace_bytes, [&] {
                        exact_upper_ahead_context = exact_upper_api->create(device);
                        if (!exact_upper_ahead_context) {
                            throw std::runtime_error("could not allocate second exact upper workspace");
                        }
                    });
                } catch (const std::runtime_error &) {
                    // Continue with the original one admitted projection lane.
                    if (exact_upper_ahead_context) { throw; }
                }
            }
        }
#endif
        const size_t role_elements = size_t(latent) * size_t(hidden);
        for (int r = 0; r < SSD_EXPERT_ROLES; ++r) {
            if (ssd::store::output_inner(output_inner_roles, r) && role_elements > canonical_weights[r].capacity()) {
                growth += uint64_t(role_elements) * sizeof(ggml_bf16_t);
            }
        }
        ssd_cpu_sink_host_grow(sink, growth, [&] {
            // reserve allocates exactly the priced size; resize then writes every new element
            for (size_t i = 0; i < 4; ++i) { floats[i]->reserve(sizes[i]); floats[i]->resize(sizes[i]); }
            for (size_t i = 0; i < 2; ++i) { bytes[i]->reserve(sizes[4 + i]); bytes[i]->resize(sizes[4 + i]); }
            // The complete pages exposed to Metal belong to this admitted
            // vector, including the padding around the immutable token rows.
            quant_input_offset = (input_page - uintptr_t(quant_input.data()) % input_page) % input_page;
            quant_input_mapping = input_page > 1 ? rounded_input : 0;
            routed_output_bf16.reserve(bf16_slots);
            routed_output_bf16.resize(bf16_slots);
            if (use_sparse_bf16_slots) {
                sparse_slot_index.reserve(index_count);
                sparse_slot_index.resize(index_count);
                uint32_t next = 0;
                for (size_t route=0; route<index_count; ++route) {
                    const auto group = route_request_index[route];
                    sparse_slot_index[route] = group>=0 && !expected_gpu[size_t(group)] ? next++ : UINT32_MAX;
                }
                if (size_t(next)!=cpu_slots) { throw std::runtime_error("sparse BF16 leaf map mismatch"); }
            }
            for (int r = 0; r < SSD_EXPERT_ROLES; ++r) {
                const size_t elements = ssd::store::output_inner(output_inner_roles, r) ? role_elements : 0;
                canonical_weights[r].reserve(elements);
                canonical_weights[r].resize(elements);
            }
        });
        consumed.assign(groups.size(), 0);
        size_t workspace = (activation.capacity() + activation_up.capacity()) * sizeof(float) +
                quant_hidden.capacity() + quant_input.capacity() + routed_output.capacity() * sizeof(float) +
                routed_output_bf16.capacity() * sizeof(ggml_bf16_t) + post_exp_output.capacity() * sizeof(float) +
                groups.capacity() * sizeof(prefill_group) + expert_ids.capacity() * sizeof(int32_t);
        for (const auto & role : canonical_weights) { workspace += role.capacity() * sizeof(ggml_bf16_t); }
        workspace += (route_request_index.capacity() + group_of_expert.capacity()) * sizeof(int32_t) +
                consumed.capacity() + sparse_slot_index.capacity()*sizeof(uint32_t);
        if (use_sparse_bf16_slots) {
            std::fprintf(stderr,"MAGI2_SPARSE_CPU_BF16_SLOTS layer=%d cpu_slots=%zu payload_capacity_bytes=%zu index_capacity_bytes=%zu\n",
                layer,cpu_slots,routed_output_bf16.capacity()*sizeof(ggml_bf16_t),
                sparse_slot_index.capacity()*sizeof(uint32_t));
        }
        for (const auto & group : groups) {
            workspace += group.columns.capacity() * sizeof(prefill_column);
            for (const auto & column : group.columns) { workspace += column.slots.capacity() * sizeof(int); }
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (exact_upper_context) {
            workspace += exact_upper_api->workspace_bytes;
        }
#endif
        current.workspace_bytes = workspace;
    }

    template<bool Bf16Pair>
    static void parallel_rows(void * userdata, int, int) {
        auto & self = *static_cast<ssd_cpu_prefill *>(userdata);
        const auto & columns = self.active_group->columns;
        const int rows = self.down_phase ? self.latent : self.hidden;
        uint64_t paired_dots = 0;
        uint64_t quad_dots = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        uint64_t interval_pairs = 0, fallback_pairs = 0, certified_slots = 0;
        uint64_t metal_upper_dots = 0;
        const bool use_metal_upper = !self.down_phase && self.exact_upper_result.up &&
            ssd::cpu_prefill_bf16::ieee_nearest_mode();
        const bool can_certify = self.down_phase && self.use_certified_down &&
            self.bf16_weights_bounded[SSD_EXPERT_DOWN] && self.bf16_hidden_bounded &&
            ssd::cpu_prefill_bf16::ieee_nearest_mode();
#endif
        const auto dot_pair = [&](ggml_vec_dot_t dot, int n, float * out,
                                  const void * weights, const void * first, const void * second) {
#if defined(__APPLE__) && defined(__aarch64__)
            if (self.use_exact_bf16_pairs) {
                if (ssd::cpu_prefill_bf16::dot_neon_pair(n, out, static_cast<const ggml_bf16_t *>(weights),
                        static_cast<const ggml_bf16_t *>(first), static_cast<const ggml_bf16_t *>(second))) {
                    ++paired_dots;
                } else {
                    dot(n, out, 0, weights, 0, first, 0, 1);
                    dot(n, out + 1, 0, weights, 0, second, 0, 1);
                }
                return;
            }
#endif
            if constexpr (Bf16Pair) {
                prefill_bf16_dot_pair(dot, n, out, weights, first, second);
            } else {
                prefill_mxfp4_dot_pair(dot, n, out, weights, first, second);
            }
        };
        const auto dot_quad = [&](ggml_vec_dot_t dot, int n, float * out, int role,
                                  const void * weights, const void * const (&input)[4]) {
#if defined(__APPLE__) && defined(__aarch64__)
            if (self.use_exact_bf16_quads) {
                const bool input_bounded = self.down_phase ? self.bf16_hidden_bounded : self.bf16_input_bounded;
                if (self.bf16_weights_bounded[role] && input_bounded) {
                    ssd::cpu_prefill_bf16::dot_neon_quad_bounded(n, out, static_cast<const ggml_bf16_t *>(weights),
                        static_cast<const ggml_bf16_t *>(input[0]), static_cast<const ggml_bf16_t *>(input[1]),
                        static_cast<const ggml_bf16_t *>(input[2]), static_cast<const ggml_bf16_t *>(input[3]));
                    ++quad_dots;
                } else {
                    dot_pair(dot, n, out, weights, input[0], input[1]);
                    dot_pair(dot, n, out + 2, weights, input[2], input[3]);
                }
                return;
            }
#else
            (void)role;
#endif
            prefill_mxfp4_dot_quad(dot, n, out, weights, input[0], input[1], input[2], input[3]);
        };
        auto compute_range = [&](int begin, int end) {
        // Keep a weight row hot across token columns while preserving each dot's reductions.
        const size_t tile = Bf16Pair ? 2 : self.use_exact_bf16_quads || self.active_mxfp4_gemm == 2 ? 4 :
                            self.use_exact_bf16_pairs || self.active_mxfp4_gemm == 1 ? 2 : 1;
        auto compute_row_columns = [&](int row, size_t first, size_t last) {
            for (size_t column = first; column < last; column += tile) {
                const size_t count = std::min(tile, last - column);
                if (!self.down_phase) {
                    float u[4], g[4];
                    const void * up = self.up_data + row * self.row_bytes_up;
                    const void * gate = self.gate_data + row * self.row_bytes_gate;
                    if (count == 4) {
                        const void * input[4];
                        for (size_t offset = 0; offset < 4; ++offset) {
                            input[offset] = self.packed_input_data() + columns[column + offset].token * self.quant_bytes_input;
                        }
                        dot_quad(self.dot_up, self.latent, u, SSD_EXPERT_UP, up, input);
                        dot_quad(self.dot_gate, self.latent, g, SSD_EXPERT_GATE, gate, input);
                    } else {
                        const void * input = self.packed_input_data() + columns[column].token * self.quant_bytes_input;
                        if (count >= 2) {
                            const void * next = self.packed_input_data() + columns[column + 1].token * self.quant_bytes_input;
#if defined(__APPLE__) && defined(__aarch64__)
                            const auto project_pair = [&](const uint32_t * words, ggml_vec_dot_t dot, float * out,
                                                          const void * weights) {
                                if (use_metal_upper) {
                                    const size_t index = column * self.hidden + row;
                                    const uint32_t first = words[index];
                                    const uint32_t second = words[index + self.hidden];
                                    if (first != SSD_EXACT_UPPER_FALLBACK && second != SSD_EXACT_UPPER_FALLBACK) {
                                        std::memcpy(out, &first, sizeof(first));
                                        std::memcpy(out + 1, &second, sizeof(second));
                                        metal_upper_dots += 2;
                                        return;
                                    }
                                }
                                dot_pair(dot, self.latent, out, weights, input, next);
                            };
                            project_pair(self.exact_upper_result.up, self.dot_up, u, up);
                            project_pair(self.exact_upper_result.gate, self.dot_gate, g, gate);
#else
                            dot_pair(self.dot_up, self.latent, u, up, input, next);
                            dot_pair(self.dot_gate, self.latent, g, gate, input, next);
#endif
                        }
                        if (count == 1 || count == 3) {
                            const size_t offset = count == 1 ? 0 : 2;
                            const void * last = self.packed_input_data() + columns[column + offset].token * self.quant_bytes_input;
                            self.dot_up(self.latent, u + offset, 0, up, 0, last, 0, 1);
                            self.dot_gate(self.latent, g + offset, 0, gate, 0, last, 0, 1);
                        }
                    }
                    for (size_t offset = 0; offset < count; ++offset) {
                        float value;
                        if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU) {
                            // g and u as they are: the chunk is gated once complete
                            self.activation_up[(column + offset) * self.hidden + row] = u[offset];
                            value = g[offset];
                        } else if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP) {
                            const float limit = self.activation_config.swiglu_limit;
                            const float gate_value = std::min(g[offset], limit);
                            const float up_value = std::clamp(u[offset], -limit, limit);
                            value = gate_value / (1.0f + std::exp(-gate_value)) * up_value;
                        } else if (self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16) {
                            const float limit = self.activation_config.swiglu_limit;
                            const float gate_value = std::min(g[offset], limit), up_value = std::clamp(u[offset], -limit, limit);
                            // The existing quantize_hidden callback rounds this value to the down operand's BF16.
                            value = gate_value / (1.0f + std::exp(-1.702f * gate_value)) * (1.0f + up_value);
                        } else {
                            const float beta = self.activation_config.situ_beta;
                            const float linear_beta = self.activation_config.situ_linear_beta;
                            const float a = (beta * std::tanh(g[offset] * (1.0f / beta))) *
                                    (1.0f / (1.0f + std::exp(-g[offset])));
                            if (linear_beta > 0.0f) {
                                u[offset] = linear_beta * std::tanh(u[offset] * (1.0f / linear_beta));
                            }
                            value = a * u[offset];
                        }
                        self.activation[(column + offset) * self.hidden + row] = value;
                    }
                } else {
                    float values[4];
                    const auto * input = self.quant_hidden.data() + column * self.quant_bytes_hidden;
#if defined(__APPLE__) && defined(__aarch64__)
                    if (can_certify && count == 2) {
                        using namespace ssd::cpu_prefill_bf16;
                        const auto * weights = self.down_data + row*self.row_bytes_down;
                        const auto * second = input+self.quant_bytes_hidden;
                        down_interval intervals[2];
                        ++interval_pairs;
                        const bool covered = certified_down_pair(reinterpret_cast<const ggml_bf16_t *>(weights),
                            reinterpret_cast<const ggml_bf16_t *>(input),
                            reinterpret_cast<const ggml_bf16_t *>(second),intervals);
                        bool ordered_done = false;
                        for (size_t offset = 0; offset < 2; ++offset) {
                            for (int route : columns[column+offset].slots) {
                                ggml_bf16_t result;
                                if (covered && commit_down_interval(intervals[offset],self.weights[route],result)) {
                                    ++certified_slots;
                                } else {
                                    if (!ordered_done) {
                                        dot_pair(self.dot_down,self.hidden,values,weights,input,second);
                                        ++fallback_pairs;
                                        ordered_done = true;
                                    }
                                    result = scaled_down_bf16(values[offset],self.weights[route]);
                                }
                                self.routed_output_bf16[self.bf16_slot_offset(route)+size_t(row)] = result;
                            }
                        }
                        continue;
                    }
#endif
                    if (count == 4) {
                        const size_t stride = self.quant_bytes_hidden;
                        const void * operands[] = {input, input + stride, input + 2 * stride, input + 3 * stride};
                        dot_quad(self.dot_down, self.hidden, values, SSD_EXPERT_DOWN,
                                self.down_data + row * self.row_bytes_down, operands);
                    } else if (count >= 2) {
                        dot_pair(self.dot_down, self.hidden, values,
                                self.down_data + row * self.row_bytes_down,
                                input, input + self.quant_bytes_hidden);
                    }
                    if (count == 1 || count == 3) {
                        const size_t offset = count == 1 ? 0 : 2;
                        self.dot_down(self.hidden, values + offset, 0, self.down_data + row * self.row_bytes_down, 0,
                                input + offset * self.quant_bytes_hidden, 0, 1);
                    }
                    for (size_t offset = 0; offset < count; ++offset) {
                        const auto & current = columns[column + offset];
                        if (self.activation_config.post_exp_norm) {
                            self.post_exp_output[(column + offset) * self.latent + row] = values[offset];
                        } else {
                            for (int route : current.slots) {
                                // Store each slot's separate multiplication before
                                // the final ordered additions. Never fuse scale/sum.
                                volatile float scaled = values[offset] * self.weights[route];
                                const size_t index = static_cast<size_t>(route) * self.latent + row;
                                if (self.use_private_bf16_slots) {
                                    self.routed_output_bf16[self.bf16_slot_offset(route)+size_t(row)] = ggml_fp32_to_bf16(scaled);
                                } else {
                                    self.routed_output[index] =
                                        self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16 ?
                                            ggml_bf16_to_fp32(ggml_fp32_to_bf16(scaled)) : float(scaled);
                                }
                            }
                        }
                    }
                }
            }
        };
        if (self.active_mxfp4_gemm == 2 && self.column_block > 0) {
            const size_t block = static_cast<size_t>(self.column_block);
            for (size_t first = 0; first < columns.size(); first += block) {
                const size_t last = std::min(columns.size(), first + block);
                for (int row = begin; row < end; ++row) {
                    compute_row_columns(row, first, last);
                }
            }
        } else {
            for (int row = begin; row < end; ++row) {
                compute_row_columns(row, 0, columns.size());
            }
        }
        if (!self.down_phase && self.activation_config.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU) {
            // ggml_swiglu_split's kernel on this chunk of every column (row_chunk)
            for (size_t column = 0; column < columns.size(); ++column) {
                float * gate = self.activation.data() + column * self.hidden + begin;
                ggml_vec_swiglu_f32(end - begin, gate, gate, self.activation_up.data() + column * self.hidden + begin);
            }
        }
        };
        for (;;) {
            const int begin = self.dynamic_next.fetch_add(row_chunk, std::memory_order_relaxed);
            if (begin >= rows) { break; }
            compute_range(begin, std::min(rows, begin + row_chunk));
        }
        if (paired_dots) {
            self.exact_bf16_pairs.fetch_add(paired_dots, std::memory_order_relaxed);
        }
        if (quad_dots) {
            self.exact_bf16_quads.fetch_add(quad_dots, std::memory_order_relaxed);
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (interval_pairs) {
            self.down_interval_pairs.fetch_add(interval_pairs,std::memory_order_relaxed);
            self.down_fallback_pairs.fetch_add(fallback_pairs,std::memory_order_relaxed);
            self.down_certified_slots.fetch_add(certified_slots,std::memory_order_relaxed);
        }
        if (metal_upper_dots) {
            self.exact_upper_dots.fetch_add(metal_upper_dots, std::memory_order_relaxed);
        }
#endif
    }

    const char * canonical(int role, const void * data) {
        const auto * source = static_cast<const char *>(data);
        if (!ssd::store::output_inner(output_inner_roles, role)) { return source; }
        auto & destination = canonical_weights[role];
        const int columns = role == SSD_EXPERT_DOWN ? hidden : latent, rows = role == SSD_EXPERT_DOWN ? latent : hidden;
        constexpr int tile = 32;
        for (int base_j = 0; base_j < rows; base_j += tile) {
            for (int base_i = 0; base_i < columns; base_i += tile) {
                for (int j = base_j; j < std::min(rows, base_j + tile); ++j) {
                    for (int i = base_i; i < std::min(columns, base_i + tile); ++i) {
                        // Source spans can start at an unaligned byte offset. Cache entries remain immutable.
                        std::memcpy(&destination[size_t(j) * columns + i],
                            source + (size_t(i) * rows + j) * sizeof(ggml_bf16_t), sizeof(ggml_bf16_t));
                    }
                }
            }
        }
        return reinterpret_cast<const char *>(destination.data());
    }

#if defined(__APPLE__) && defined(__aarch64__)
    bool exact_upper_admitted(size_t expert) const noexcept {
        if (expert >= groups.size() || expected_gpu[expert]) { return false; }
        const auto columns = groups[expert].columns.size();
        return columns >= SSD_EXACT_UPPER_MIN_COLUMNS && columns <= SSD_EXACT_UPPER_MAX_COLUMNS &&
                ssd::cpu_prefill_bf16::ieee_nearest_mode();
    }

    pending_upper_projection submit_upper(void * context, size_t expert, const void * up, const void * gate,
            bool ahead = false, size_t previous = 0) {
        const auto & columns = groups[expert].columns;
        const auto kernel = exact_upper_kernels[ssd_exact_upper_bucket(unsigned(columns.size()))];
        auto * input = static_cast<uint8_t *>(exact_upper_api->input(context));
        if (input) {
            for (size_t column = 0; column < columns.size(); ++column) {
                const size_t offset = columns[column].token * quant_bytes_input;
                std::memcpy(input + column * quant_bytes_input, packed_input_data() + offset, quant_bytes_input);
            }
            const uint64_t begin = ahead ? ssd::clock_closure::host_now_ns() : 0;
            // Metal owns a private copy of both raw roles when submit returns.
            if (exact_upper_api->submit(context, up, gate, unsigned(columns.size()), kernel)) {
                return {context, expert, columns.size(), previous, kernel, begin};
            }
        }
        ++exact_upper_failures;
        return {};
    }

    bool drain_unconsumed_upper() noexcept {
        if (!pending_upper.context) { return false; }
        ssd_exact_upper_result discard{};
        const auto projection = std::exchange(pending_upper, {});
        (void) exact_upper_api->collect(projection.context, &discard);
        return true;
    }
#endif

    static void consume(void * userdata, size_t expert, const void * up, const void * gate, const void * down,
                        bool checked_gpu_tail) {
        auto & self = *static_cast<ssd_cpu_prefill *>(userdata);
        if (self.use_sparse_bf16_slots && (expert>=self.groups.size() || self.expected_gpu[expert])) {
            throw std::runtime_error("native CPU producer differs from certified sparse slot ownership");
        }
        self.active_group = &self.groups[expert];
        self.consumed[expert] = 1;
        auto start = prefill_clock::now();
#if defined(__APPLE__) && defined(__aarch64__)
        self.exact_upper_result = {};
        const auto & columns = self.active_group->columns;
        const bool admitted = checked_gpu_tail && self.exact_upper_admitted(expert);
        if (self.pending_upper.context && (!admitted || self.pending_upper.request != expert)) {
            throw std::runtime_error("pipelined projection did not reach the original next CPU expert");
        }
        if (admitted) {
            ++self.exact_upper_widths[columns.size()];
        }
        if (!self.pending_upper.context && self.use_exact_upper && admitted) {
            self.pending_upper = self.submit_upper(self.exact_upper_context, expert, up, gate);
        }
        const auto projection = self.pending_upper;
        if (self.use_exact_bf16_quads) {
            const size_t elements = size_t(self.latent) * self.hidden;
            self.bf16_weights_bounded[SSD_EXPERT_UP] = ssd::cpu_prefill_bf16::within_bf16_guard(up, elements);
            self.bf16_weights_bounded[SSD_EXPERT_GATE] = ssd::cpu_prefill_bf16::within_bf16_guard(gate, elements);
            self.bf16_weights_bounded[SSD_EXPERT_DOWN] = ssd::cpu_prefill_bf16::within_bf16_guard(down, elements);
        } else if (self.use_certified_down) {
            const size_t elements = size_t(self.latent)*self.hidden;
            self.bf16_weights_bounded[SSD_EXPERT_DOWN] = ssd::cpu_prefill_bf16::within_bf16_guard(down,elements);
        }
#else
        (void) checked_gpu_tail;
#endif
        self.up_data = self.canonical(SSD_EXPERT_UP, up);
        self.gate_data = self.canonical(SSD_EXPERT_GATE, gate);
        self.down_data = self.canonical(SSD_EXPERT_DOWN, down);
#if defined(__APPLE__) && defined(__aarch64__)
        if (projection.context) {
            const bool collected = self.exact_upper_api->collect(projection.context, &self.exact_upper_result);
            self.pending_upper = {};
            if (collected) {
                const auto & result = self.exact_upper_result;
                if (self.exact_upper_commands < self.exact_upper_intervals.size()) {
                    self.exact_upper_intervals[self.exact_upper_commands] = {
                        result.gpu_begin_ns, result.gpu_end_ns, expert, projection.columns, projection.kernel,
                        projection.previous, projection.ahead_submit_ns,
                    };
                }
                ++self.exact_upper_commands;
                self.exact_upper_gpu_ns += result.gpu_end_ns - result.gpu_begin_ns;
            } else {
                ++self.exact_upper_failures;
            }
        }
        if (checked_gpu_tail && self.exact_upper_ahead_requested && self.exact_upper_ahead_context) {
            const auto next = ssd_cpu_sink_peek_next_cpu_expert(self.sink, expert);
            if (next.up && self.exact_upper_admitted(next.request)) {
                // Current CPU workers still need the collected result rows.
                // Only the other workspace may receive the next command.
                void * spare = projection.context == self.exact_upper_context ?
                        self.exact_upper_ahead_context : self.exact_upper_context;
                self.pending_upper = self.submit_upper(spare, next.request, next.up, next.gate, true, expert);
            }
        }
#endif
        self.down_phase = false;
        self.dynamic_next.store(0, std::memory_order_relaxed);
        ssd_cpu_sink_parallel(self.sink, self.compute_rows, &self);
        const double up_gate_us = elapsed_us(start);
        self.current.stream.up_gate_us += up_gate_us;
        start = prefill_clock::now();
        for (size_t column = 0; column < self.active_group->columns.size(); ++column) {
            self.quantize_hidden(self.activation.data() + column * self.hidden,
                    self.quant_hidden.data() + column * self.quant_bytes_hidden, self.hidden);
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (self.use_exact_bf16_quads || self.use_certified_down) {
            self.bf16_hidden_bounded = ssd::cpu_prefill_bf16::within_bf16_guard(self.quant_hidden.data(),
                self.active_group->columns.size() * self.hidden);
        }
#endif
        const double hidden_quantize_us = elapsed_us(start);
        self.current.stream.hidden_quantize_us += hidden_quantize_us;
        start = prefill_clock::now();
        self.down_phase = true;
        self.dynamic_next.store(0, std::memory_order_relaxed);
        ssd_cpu_sink_parallel(self.sink, self.compute_rows, &self);
        if (self.activation_config.post_exp_norm) {
            for (size_t column = 0; column < self.active_group->columns.size(); ++column) {
                float * values = self.post_exp_output.data() + column * self.latent;
                ssd_cpu_sink_normalize_expert(values, self.latent, self.activation_config.post_exp_norm,
                    self.activation_config.post_exp_norm_eps);
                const auto & current = self.active_group->columns[column];
                for (int route : current.slots) {
                    float * destination = self.routed_output.data() + size_t(route) * self.latent;
                    for (int row = 0; row < self.latent; ++row) {
                        volatile float scaled = values[row] * self.weights[route];
                        destination[row] = scaled;
                    }
                }
            }
        }
        const double down_us = elapsed_us(start);
        self.current.stream.down_reduce_us += down_us;
#if defined(__APPLE__) && defined(__aarch64__)
        if (self.observe_exact_upper && checked_gpu_tail) {
            ++self.cpu_tail.groups;
            self.cpu_tail.up_gate_us += up_gate_us;
            self.cpu_tail.hidden_quantize_us += hidden_quantize_us;
            self.cpu_tail.down_us += down_us;
        }
#endif
    }

    // Each token's CPU routes in slot order. The sum starts at the first one's
    // product, as the graph's does (an addition to +0 would turn a -0 product
    // into +0), unless GPU-served routes of the token already added theirs into
    // output. A participant claims a whole token and sums it alone, so no
    // element's order depends on the split.
    static void reduce_tokens(void * userdata, int, int) {
        auto & self = *static_cast<ssd_cpu_prefill *>(userdata);
        const int latent = self.latent, nslots = self.nslots, ntokens = self.ntokens;
        const int32_t * group = self.route_request_index.data();
        const uint8_t * consumed = self.consumed.data();
        const float * routed = self.routed_output.data();
        const ggml_bf16_t * routed_bf16 = self.routed_output_bf16.data();
        float expanded[private_bf16_latent];
        for (;;) {
            const int token = self.dynamic_next.fetch_add(1, std::memory_order_relaxed);
            if (token >= ntokens) { break; }
            float * destination = self.output + static_cast<size_t>(token) * latent;
            const int first = token * nslots, last = first + nslots;
            bool started = false;
            for (int route = first; route < last; ++route) { started |= group[route] >= 0 && !consumed[group[route]]; }
            for (int route = first; route < last; ++route) {
                if (group[route] < 0 || !consumed[group[route]]) { continue; }
                const size_t offset = static_cast<size_t>(route) * latent;
                const float * value;
                if (self.use_private_bf16_slots) {
                    ggml_bf16_to_fp32_row(routed_bf16+self.bf16_slot_offset(route),expanded,private_bf16_latent);
                    value = expanded;
                } else {
                    value = routed + offset;
                }
                if (started) {
                    for (int row = 0; row < latent; ++row) { destination[row] += value[row]; }
                } else {
                    std::copy(value, value + latent, destination);
                    started = true;
                }
            }
        }
    }
};

extern "C" struct ssd_cpu_prefill * ssd_cpu_prefill_create(
        struct ssd_cpu_sink * sink, char * error, size_t error_size) {
    prefill_error(error, error_size, "");
    try {
        return new ssd_cpu_prefill(sink);
    } catch (const std::exception & e) {
        prefill_error(error, error_size, e.what());
        return nullptr;
    }
}

extern "C" void ssd_cpu_prefill_destroy(struct ssd_cpu_prefill * prefill) { delete prefill; }

extern "C" bool ssd_cpu_prefill_reserve(struct ssd_cpu_prefill * prefill, int ntokens, int nslots, bool swiglu,
        bool post_exp_norm, uint64_t * held_bytes, char * error, size_t error_size) {
    prefill_error(error, error_size, "");
    if (held_bytes) { *held_bytes = 0; }
    if (!prefill) { prefill_error(error, error_size, "null CPU prefill"); return false; }
    if (ntokens < 1 || nslots < 0 || nslots > 16) {
        prefill_error(error, error_size, "CPU prefill reserve requires a positive token count and 0..16 slots");
        return false;
    }
    std::lock_guard<std::mutex> serial(prefill->mutex);
    try {
        prefill->reserve(ntokens, nslots, swiglu, post_exp_norm);
        if (held_bytes) {
            *held_bytes = (prefill->activation.capacity() + prefill->activation_up.capacity() +
                prefill->post_exp_output.capacity() + prefill->routed_output.capacity()) * sizeof(float) +
                prefill->quant_hidden.capacity() + prefill->quant_input.capacity();
            for (const auto & role : prefill->canonical_weights) {
                *held_bytes += role.capacity() * sizeof(ggml_bf16_t);
            }
        }
        return true;
    } catch (const std::exception & e) {
        prefill_error(error, error_size, e.what());
        return false;
    }
}

extern "C" bool ssd_cpu_prefill_run_activation(
        struct ssd_cpu_prefill * prefill, int32_t layer, const float * input, const int32_t * ids, const float * weights, int nslots, int ntokens,
        const struct ssd_cpu_sink_activation * activation, float * output,
        struct ssd_cpu_prefill_stats * stats, char * error, size_t error_size) {
    prefill_error(error, error_size, "");
    if (stats) { *stats = {}; }
    if (!prefill) { prefill_error(error, error_size, "null CPU prefill"); return false; }
    std::lock_guard<std::mutex> serial(prefill->mutex);
    const auto start = prefill_clock::now();
    prefill->current = {};
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64_t profiling_entry = ssd::clock_closure::host_now_ns();
#endif
    try {
        // Disable decode cache use and check optional retention headroom before
        // allocating workspace, including direct calls outside graph hooks.
        if (!ssd_cpu_sink_cache_begin(prefill->sink, 0, 0, false, error, error_size)) { return false; }
        if (!input || !output || nslots < 0 || nslots > 16 || (nslots && (!ids || !weights)) ||
                ntokens < 1 || (nslots && ntokens > std::numeric_limits<int>::max() / nslots) ||
                !prefill_activation_valid(activation)) {
            throw std::runtime_error("CPU prefill requires a positive token count, 0..16 slots and a valid activation");
        }
        // The elastic tier must make room for the actual GPU accumulator before
        // the SSD ring is started. A worker allocation failure cannot strand
        // streamed GPU reads holding ring credits.
        prefill->activation_config = *activation;
        prefill->prepare(layer, ids, weights, nslots, ntokens);
#if defined(__APPLE__) && defined(__aarch64__)
        const uint64_t prepared = ssd::clock_closure::host_now_ns();
#endif
#if defined(__APPLE__)
        auto * fixed=ssd_cpu_sink_fixed_original_tensors(prefill->sink,layer);
        if (fixed) {
            if (fixed->fixed_ingress || ntokens!=355380 || nslots!=6 || prefill->latent!=256)
                throw std::runtime_error("fixed work native ingress geometry/reuse failure");
            using ssd::clock_closure::fixed_work::sha256;
            auto raw=[](const void * p,size_t b) { sha256 h;h.write(p,b);return h.finish(); };
            fixed->fixed_input_sha=raw(input,size_t(ntokens)*prefill->latent*sizeof(float));
            fixed->fixed_route_ids_sha=raw(ids,size_t(ntokens)*nslots*sizeof(int32_t));
            fixed->fixed_route_weights_sha=raw(weights,size_t(ntokens)*nslots*sizeof(float));
            fixed->fixed_ingress=true;
        }
#endif
#if defined(__APPLE__) && defined(__aarch64__)
        const uint64_t ingress_verified = ssd::clock_closure::host_now_ns();
#endif
        if (!ssd_cpu_sink_reserve_routed_accumulator(prefill->sink, ntokens, prefill->max_graph_rows,
                prefill->top1_graph_rows, prefill->top2_graph_rows, error, error_size)) {
            return false;
        }
        // A lazily-created sink may have missed the context's post-reserve hook;
        // repeated layer calls are harmless. Disarm after the accumulator is ready.
        if (!ssd_cpu_sink_vram_phase_complete(prefill->sink, false, error, error_size)) { return false; }
        if (prefill->active_mxfp4_gemm == 2 && prefill->group_trace) {
            std::string group_list;
            group_list.reserve(prefill->groups.size() * 8);
            for (const auto & group : prefill->groups) {
                if (!group_list.empty()) { group_list += ','; }
                group_list += std::to_string(group.expert) + ':' + std::to_string(group.columns.size());
            }
            std::fprintf(stderr, "[ssd_cpu_prefill_groups] layer=%d ntokens=%d groups=%s\n",
                    layer, ntokens, group_list.c_str());
        }
        // Default-off policy audit for cold-prefill admission.  Route
        // multiplicity alone is not evidence that a prompt-hot expert will be
        // useful to the following decode, so expose the exact candidates for
        // an offline prompt->decode overlap analysis without changing cache
        // heat, residency, execution order or payload lifetime.
        if (prefill->group_trace) {
                std::fprintf(stderr, "[ssd_cpu_prefill_admission_audit] layer=%d ntokens=%d candidates=",
                    layer, ntokens);
                bool first = true;
                for (const auto & group : prefill->groups) {
                    if (group.columns.size() < 16) { continue; }
                    std::fprintf(stderr, "%s%d:%zu", first ? "" : ",", group.expert, group.columns.size());
                    first = false;
                }
                std::fprintf(stderr, "\n");
        }
        prefill->activation_config = *activation;
        prefill->output = output;
        prefill->ntokens = ntokens;
        prefill->nslots = nslots;
        std::fill(output, output + static_cast<size_t>(ntokens) * prefill->latent, 0.0f);
#if defined(__APPLE__) && defined(__aarch64__)
        const uint64_t packing_started = ssd::clock_closure::host_now_ns();
#endif
        auto phase_start = prefill_clock::now();
        for (int token = 0; token < ntokens; ++token) {
            const float * column = input + static_cast<size_t>(token) * prefill->latent;
            for (int row = 0; row < prefill->latent; ++row) {
                if (!std::isfinite(column[row])) { throw std::runtime_error("nonfinite CPU prefill input"); }
            }
            prefill->quantize_input(column,
                    prefill->packed_input_data() + token * prefill->quant_bytes_input, prefill->latent);
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (prefill->use_exact_bf16_quads) {
            prefill->bf16_input_bounded = ssd::cpu_prefill_bf16::within_bf16_guard(prefill->packed_input_data(),
                size_t(ntokens) * prefill->latent);
        }
        if (const char * mode = prefill->replay_setting("INFERSSD_TEST_MTL0_REAL_WARM_PREPACKED_INPUT_V1");
                mode && std::strcmp(mode, "1") == 0) {
            const auto * kernels = ssd_cpu_sink_kernels(prefill->sink, layer);
            const size_t row_bytes = size_t(prefill->latent) * sizeof(ggml_bf16_t);
            if (!fixed || !fixed->fixed_ingress || fixed->fixed_prefill_bf16.data ||
                    !prefill->use_sparse_bf16_slots || !kernels || kernels->input_type != GGML_TYPE_BF16 ||
                    prefill->quant_bytes_input != row_bytes ||
                    prefill->quant_input.size() - prefill->quant_input_offset < size_t(ntokens) * row_bytes) {
                throw std::runtime_error("shared BF16 pack requires the actual immutable warm input");
            }
            fixed->fixed_prefill_bf16 = {input, prefill->packed_input_data(), size_t(ntokens), row_bytes,
                                         prefill->quant_input_mapping};
        }
#endif
#if defined(__APPLE__) && defined(__aarch64__)
        const uint64_t packing_finished = ssd::clock_closure::host_now_ns();
#endif
        const double input_us = elapsed_us(phase_start);
        ssd_cpu_sink_stats stream = {};
        const int32_t empty_id = 0; // keep the empty-union call's pointer valid
        ssd_cpu_sink_prefill_batch batch = {};
        batch.f32_input = input;
        batch.f32_stride = size_t(prefill->latent) * sizeof(float);
        batch.route_request_index = prefill->route_request_index.data();
        batch.weights = weights;
        batch.nslots = nslots;
        batch.ntokens = ntokens;
        batch.activation = *activation;
        batch.output = output;
#if defined(__APPLE__) && defined(__aarch64__)
        batch.observe_checked_gpu_tail = prefill->observe_exact_upper;
#endif
        const bool ok = ssd_cpu_sink_stream_hybrid(prefill->sink, layer,
                prefill->expert_ids.empty() ? &empty_id : prefill->expert_ids.data(),
                static_cast<int>(prefill->expert_ids.size()), &batch, ssd_cpu_prefill::consume, prefill,
                &stream, error, error_size);
#if defined(__APPLE__) && defined(__aarch64__)
        const uint64_t provider_returned = ssd::clock_closure::host_now_ns();
        if (prefill->drain_unconsumed_upper() && ok) {
            throw std::runtime_error("a pipelined projection escaped its original CPU expert");
        }
        if (fixed) {
            fixed->fixed_prefill_bf16 = {};
        }
#endif
        prefill->current.gpu_experts = batch.gpu_experts;
        prefill->current.gpu_routes = batch.gpu_routes;
        prefill->current.gpu_transient_experts = batch.gpu_transient_experts;
        prefill->current.gpu_transient_routes = batch.gpu_transient_routes;
        prefill->current.gpu_transient_upload_bytes = batch.gpu_transient_upload_bytes;
        prefill->current.gpu_transient_upload_us = batch.gpu_transient_upload_us;
        prefill->current.gpu_ssd_transient_candidates = batch.gpu_ssd_transient_candidates;
        prefill->current.gpu_ssd_transient_experts = batch.gpu_ssd_transient_experts;
        prefill->current.gpu_ssd_transient_routes = batch.gpu_ssd_transient_routes;
        prefill->current.gpu_ssd_transient_upload_bytes = batch.gpu_ssd_transient_upload_bytes;
        prefill->current.gpu_ssd_transient_upload_us = batch.gpu_ssd_transient_upload_us;
        prefill->current.gpu_worker_us = batch.gpu_worker_us;
        prefill->current.ram_experts = batch.ram_experts;
        prefill->current.ram_routes = batch.ram_routes;
        prefill->current.ram_bytes = batch.ram_bytes;
        prefill->current.ssd_experts = batch.ssd_experts;
        prefill->current.ssd_routes = batch.ssd_routes;
        prefill->current.ssd_bytes = batch.ssd_bytes;
        stream.up_gate_us = prefill->current.stream.up_gate_us;
        stream.hidden_quantize_us = prefill->current.stream.hidden_quantize_us;
        stream.down_reduce_us = prefill->current.stream.down_reduce_us;
        stream.input_quantize_us = input_us;
        stream.compute_us += input_us;
        prefill->current.stream = stream;
        if (ok) {
            if (prefill->use_sparse_bf16_slots) {
                for (size_t group=0; group<prefill->groups.size(); ++group) {
                    if (bool(prefill->consumed[group])==prefill->expected_gpu[group]) {
                        throw std::runtime_error("native CPU/GPU completions differ from certified sparse slot ownership");
                    }
                }
            }
            // The slot-order sums, on every participant of the call, after the
            // stream returned with the GPU tier's routes in output.
            phase_start = prefill_clock::now();
            prefill->dynamic_next.store(0, std::memory_order_relaxed);
            ssd_cpu_sink_parallel_last(prefill->sink, ssd_cpu_prefill::reduce_tokens, prefill);
#if defined(__APPLE__)
            if (fixed) {
                if (fixed->fixed_output) throw std::runtime_error("fixed work native output already recorded");
                ssd::clock_closure::fixed_work::sha256 h;
                h.write(output,size_t(ntokens)*prefill->latent*sizeof(float));
                fixed->fixed_output_sha=h.finish(); fixed->fixed_output=true;
            }
#endif
            const double reduce_us = elapsed_us(phase_start);
            prefill->current.stream.down_reduce_us += reduce_us;
            prefill->current.stream.compute_us += reduce_us;
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (fixed && ok) {
            const uint64_t reduced = ssd::clock_closure::host_now_ns();
            std::fprintf(stderr, "MAGI2_CPU_PREFILL_HANDOFF layer=%d entry=%llu prepared=%llu ingress_verified=%llu "
                         "packing_started=%llu packing_finished=%llu provider_returned=%llu reduced=%llu\n",
                         layer, (unsigned long long) profiling_entry, (unsigned long long) prepared,
                         (unsigned long long) ingress_verified, (unsigned long long) packing_started,
                         (unsigned long long) packing_finished, (unsigned long long) provider_returned,
                         (unsigned long long) reduced);
            if (prefill->report_certified_down) {
                std::fprintf(stderr,"MAGI2_CPU_CERTIFIED_DOWN layer=%d mode=%d pairs=%llu ordered_pairs=%llu certified_slots=%llu\n",
                    layer,int(prefill->use_certified_down),
                    (unsigned long long)prefill->down_interval_pairs.load(std::memory_order_relaxed),
                    (unsigned long long)prefill->down_fallback_pairs.load(std::memory_order_relaxed),
                    (unsigned long long)prefill->down_certified_slots.load(std::memory_order_relaxed));
            }
            if (prefill->observe_exact_upper) {
                const auto & tail = prefill->cpu_tail;
                std::fprintf(stderr, "MAGI2_CPU_TAIL_STAGES %d %zu %.3f %.3f %.3f\n",
                    layer, tail.groups, tail.up_gate_us, tail.hidden_quantize_us, tail.down_us);
                std::fprintf(stderr,"MAGI2_CPU_EXACT_UPPER layer=%d mode=%d commands=%llu failures=%llu gpu_ns=%llu dots=%llu\n",
                    layer,int(prefill->use_exact_upper), (unsigned long long)prefill->exact_upper_commands,
                    (unsigned long long)prefill->exact_upper_failures, (unsigned long long)prefill->exact_upper_gpu_ns,
                    (unsigned long long)prefill->exact_upper_dots.load(std::memory_order_relaxed));
                const auto count = std::min<size_t>(prefill->exact_upper_commands, prefill->exact_upper_intervals.size());
                for (size_t i = 0; i < count; ++i) {
                    const auto & command = prefill->exact_upper_intervals[i];
                    std::fprintf(stderr, "MAGI2_UPPER_CMD %d %zu %zu %u %llu %llu\n",
                        layer, command.expert, command.columns, unsigned(command.kernel),
                        (unsigned long long)command.begin, (unsigned long long)command.end);
                    if (command.ahead_submit_ns) {
                        std::fprintf(stderr, "MAGI2_UPPER_AHEAD %d %zu %zu %llu\n", layer,
                            command.expert, command.previous, (unsigned long long)command.ahead_submit_ns);
                    }
                }
                std::fprintf(stderr, "MAGI2_UPPER_WIDTHS %d", layer);
                for (size_t width = SSD_EXACT_UPPER_MIN_COLUMNS; width < prefill->exact_upper_widths.size(); ++width) {
                    const unsigned groups = prefill->exact_upper_widths[width];
                    if (groups) {
                        std::fprintf(stderr, " %zu:%u", width, groups);
                    }
                }
                std::fputc('\n', stderr);
            }
            std::fprintf(stderr, "MAGI2_CPU_BF16_EXACT_PAIR layer=%d mode=%d paired_dots=%llu\n",
                         layer, int(prefill->use_exact_bf16_pairs),
                         static_cast<unsigned long long>(prefill->exact_bf16_pairs.load(std::memory_order_relaxed)));
            std::fprintf(stderr, "MAGI2_CPU_BF16_EXACT_QUAD layer=%d mode=%d quad_dots=%llu\n",
                         layer, int(prefill->use_exact_bf16_quads),
                         static_cast<unsigned long long>(prefill->exact_bf16_quads.load(std::memory_order_relaxed)));
        }
#endif
        prefill->current.stream.total_us = elapsed_us(start);
        if (stats) { *stats = prefill->current; }
        return ok;
    } catch (const std::exception & e) {
#if defined(__APPLE__) && defined(__aarch64__)
        prefill->drain_unconsumed_upper();
#endif
        ssd_cpu_sink_cache_reset(prefill->sink);
        prefill->current.stream.total_us = elapsed_us(start);
        if (stats) { *stats = prefill->current; }
        prefill_error(error, error_size, e.what());
        return false;
    }
}

extern "C" bool ssd_cpu_prefill_run(
        struct ssd_cpu_prefill * prefill, int32_t layer, const float * input, const int32_t * ids, const float * weights, int nslots, int ntokens,
        float situ_beta, float situ_linear_beta, float * output,
        struct ssd_cpu_prefill_stats * stats, char * error, size_t error_size) {
    const ssd_cpu_sink_activation activation = {
        SSD_CPU_SINK_ACTIVATION_SITU, situ_beta, situ_linear_beta, 0.0f, nullptr, 0.0f,
    };
    return ssd_cpu_prefill_run_activation(prefill, layer, input, ids, weights, nslots, ntokens,
            &activation, output, stats, error, error_size);
}
