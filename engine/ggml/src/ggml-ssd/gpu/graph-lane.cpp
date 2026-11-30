// SPDX-License-Identifier: Apache-2.0
// Grouped prefill over a ggml backend, for a GPU that shares host memory: see graph-lane.h.
#include "../telemetry/fixed-work-v1.h"
#include "../telemetry/warm_control_data.h"
#include "../telemetry/same-run-window.h"
#include "graph-lane.h"
#include "shared-memory.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-impl.h"
#include "host/arbiter.h"
#include "io/ring-types.h"
#include "platform/memory.h"
#include "telemetry/telemetry.h"
#include "settings/settings.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ssd { namespace gpu {
namespace {

using lane_clock = std::chrono::steady_clock;
double elapsed_us(lane_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(lane_clock::now() - start).count();
}
void report(char * error, size_t size, const char * message) {
    if (error && size) { std::snprintf(error, size, "%s", message); }
}

// The most experts one graph takes. No more of a pass's streamed experts land at once than the sink's read ring holds;
// a larger graph would only take more working memory for copies of weights the device cannot read in place.
constexpr size_t batch_experts = size_t(ssd::io::expert_ring_depth);
// A bound on one expert's tensors in a graph: 3 weights, its rows, 3 products and up to 9 activation ops (SiTU from
// plain operations), 16 in all.
constexpr size_t tensors_per_expert = 24;
// Vulkan refuses host memory whose pointer or size is off the device's minImportedHostPointerAlignment, which ggml does
// not report (4 KiB on the GPUs we have seen); Metal maps the pages around any pointer. The lane's own working memory
// takes a bound above that.
constexpr size_t work_alignment = size_t(1) << 16;

// A range of host memory the device reads in place.
struct imported_range {
    const char * base;
    size_t bytes;
    ggml_backend_buffer_t buffer;
};

struct lane_expert {
    int32_t request;
    const void * role[3];
    int (*stage)(void *, int32_t, int);
    void * stage_context;
    std::vector<int32_t> rows;  // its tokens, ascending; a token's duplicate routes are merged
    std::vector<float> weights;
    std::vector<std::pair<size_t, float>> extra_weights; // some activations round each weighted route separately
};

// The chain's line from whole graphs: a graph of c experts and r rows takes c * fixed + r * route. Least squares over
// the pass, both terms kept at or above zero; a pass's per-expert sums for the cost table are then built from the line.
struct batch_fit {
    double cc = 0, cr = 0, rr = 0, ct = 0, rt = 0;
    void add(double count, double rows, double us) {
        cc += count * count; cr += count * rows; rr += rows * rows; ct += count * us; rt += rows * us;
    }
    void line(double & fixed, double & route) const {
        const double det = cc * rr - cr * cr;
        fixed = det > 0 ? (ct * rr - rt * cr) / det : -1.0;
        route = det > 0 ? (rt * cc - ct * cr) / det : -1.0;
        if (fixed < 0) { fixed = 0; route = rr > 0 ? rt / rr : 0; }
        else if (route < 0) { route = 0; fixed = cc > 0 ? ct / cc : 0; }
    }
};

#if defined(__APPLE__) && defined(__aarch64__)
bool fifo_finite_route(const float * to, const float * from, int n, float weight) {
    if (!(weight >= -1.0f && weight <= 1.0f)) return false;
    uint32_t invalid = 0;
    for (int c = 0; c < n; ++c) {
        uint32_t input, previous;
        std::memcpy(&input, from + c, sizeof(input));
        std::memcpy(&previous, to + c, sizeof(previous));
        // Finite inputs below the BF16 overflow midpoint stay finite when
        // multiplied by a weight whose magnitude is at most one.
        invalid |= ((input & 0x7fffffffu) >= 0x7f7f8000u)
                 | ((previous & 0x7fffffffu) >= 0x7f800000u);
    }
    return invalid == 0;
}
#endif

struct lane {
    ggml_backend_dev_t device = nullptr;
    ggml_backend_t backend = nullptr;
    ssd::host::context_client * host = nullptr;
    telemetry::writer * events = nullptr;
    graph_times_fn graph_times = nullptr;
    using clock_begin_fn=bool (*)(ggml_backend_t,struct ggml_ssd_main_receipt*);
    using clock_end_fn=void (*)(ggml_backend_t,struct ggml_ssd_main_receipt*);
    clock_begin_fn clock_begin=nullptr;
    clock_end_fn clock_end=nullptr;
    std::shared_ptr<clock_closure::same_run_holder> clock_owner;
    clock_closure::commands_window * clock_probe=nullptr;

    transformed_weight_alignment_fn transformed_weight_alignment = nullptr;
    int32_t prepared_layer = -1;
    struct measurements {
        size_t graphs = 0, timed = 0, schedule_timed = 0, queue_timed = 0, cold = 0;
        double submit = 0, wait = 0, active = 0, schedule = 0, queue = 0;
        uint64_t reordered_weight_bytes = 0;
        size_t raw_bf16_experts = 0;
    } measured;
    size_t tensor_alignment = 1;
    std::mutex imports_mutex;
    std::vector<imported_range> imports;
    // The rows of a pass and copies of the weights the device cannot read where they are.
    void * work = nullptr;
    size_t work_bytes = 0;
    ggml_backend_buffer_t work_buffer = nullptr;
    char * work_base = nullptr;
    using growable_buffer_type_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    using set_committed_fn = bool (*)(ggml_backend_buffer_t,size_t);
    using get_committed_fn = size_t (*)(ggml_backend_buffer_t);
    set_committed_fn work_set_committed = nullptr;
    get_committed_fn work_get_committed = nullptr;
    int latent = 0, hidden = 0;
    ggml_type up_type = GGML_TYPE_COUNT, gate_type = GGML_TYPE_COUNT, down_type = GGML_TYPE_COUNT;  // the prepared layer's
    bool format_known = false, usable = false;
    // Every format of the declared layout, with the device's answer, and each layer's (layer_format, by layer ID). A
    // pass's working memory holds copies of the largest expert of those it runs, whichever layer comes next.
    struct known_format {
        ggml_type up, gate, down;
        bool usable, oai_bf16 = false;
        uint32_t output_inner_roles = 0;
        std::set<std::pair<int, size_t>> warmed = {};
    };
    std::vector<known_format> formats;
    std::vector<int> layer_format;
    int selected_format = -1;
    bool has_oai_bf16 = false;
    size_t largest_expert = 0;
    bool pass_ready = false;  // this pass's working memory is there (reserve_pass): else every expert stays on the CPU
    int pass_tokens = 0;      // the tokens it was reserved for
    int pass_graph_rows = 0;  // not all tokens share a single graph
    bool scratch_trial=false, wave_active=false;
    bool fifo_simd = false;
    bool early_raw_ack = false;
    bool overlap_fifo = false, use_cpu_bf16 = false, use_raw_bf16 = false;
    bool use_native_bf16_input = false;
    bool use_indexed_bf16_input = false;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> indexed_input{
        nullptr,ggml_backend_buffer_free};
    size_t prepacked_input_rows = 0;
    clock_closure::reads_window::prefill_bf16_view packed_input;
    size_t fifo_overlapped_graphs = 0, scratch_folded_next = 0;
    size_t early_raw_acks = 0;
    uint64_t fifo_simd_fast_routes = 0, fifo_simd_fallback_routes = 0;
    int requested_owners=int(batch_experts), active_owners=int(batch_experts);
    size_t scratch_before=0,scratch_retired=0,scratch_growth=0,scratch_needed=0;
    size_t scratch_used_max=0,scratch_terminal=0,scratch_consumed=0,scratch_next=0,scratch_max_owners=0;
    uint64_t scratch_route_hash=14695981039346656037ull;
    std::vector<size_t> scratch_batches;
    size_t scratch_expert_limit=0,scratch_reserve_id=0;
    double scratch_fingerprint_us=0,scratch_witness_us=0;
    void hash_route_word(uint64_t x) {
        for (int i=0;i<8;++i) { scratch_route_hash^=uint8_t(x>>(i*8)); scratch_route_hash*=1099511628211ull; }
    }
    void hash_route_float(float x) {
        uint32_t raw; std::memcpy(&raw,&x,sizeof(raw)); hash_route_word(raw);
    }
    clock_closure::reads_window * fixed_issue_scope=nullptr;
    const clock_closure::warm_control::layer_descriptor * warm_scope=nullptr;
    // One pass, from launch to finish.
    std::thread worker;
    std::vector<lane_expert> experts;
    const char * input = nullptr;
    size_t input_stride = 0;
    ssd_vram_activation activation = {};
    std::vector<float> post_norm;  // latent weights of a per-expert post norm, or empty
    float post_norm_eps = 0.0f;
    int ntokens = 0;
    std::vector<float> accumulator;
    std::vector<uint8_t> touched;
    std::string failure;
    ssd_vram_prefill_stats stats = {};
    batch_fit fit;
    double last_fixed_us = 0, last_route_us = 0;
    uint64_t total_experts = 0, total_routes = 0, copied_bytes = 0;
    uint64_t copied_bytes_at_launch = 0;

    ~lane() {
        drain();
        std::fprintf(stderr, "[graph_lane] experts=%llu routes=%llu copied_bytes=%llu\n", (unsigned long long) total_experts,
            (unsigned long long) total_routes, (unsigned long long) copied_bytes);
        release_work();
        for (const auto & range : imports) { ggml_backend_buffer_free(range.buffer); }
        if (backend) { ggml_backend_free(backend); }
    }
    void drain() {
        if (worker.joinable()) { worker.join(); }
        indexed_input.reset();
    }
    void release_work() {
        if (scratch_trial && wave_active) { GGML_ABORT("cannot release graph lane work with an active scratch lease"); }
        if (work_buffer) { ggml_backend_buffer_free(work_buffer); work_buffer = nullptr; }
        if (work) { ssd::platform::aligned_free(work); work = nullptr; }
        work_bytes = 0; work_base = nullptr;
        work_set_committed = nullptr; work_get_committed = nullptr;
        pass_ready = false;
    }
    void release_pass() {
        release_work();
        std::vector<float>().swap(accumulator);
        std::vector<uint8_t>().swap(touched);
        if (scratch_trial) { std::vector<size_t>().swap(scratch_batches); }
    }
    size_t backend_work_bytes() const {
        return work_get_committed ? work_get_committed(work_buffer) : ggml_backend_buffer_get_size(work_buffer);
    }
    size_t expert_bytes(ggml_type up, ggml_type gate, ggml_type down) const {
        return (ggml_row_size(up, latent) + ggml_row_size(gate, latent)) * hidden + ggml_row_size(down, hidden) * latent;
    }
    size_t row_bytes() const {
        // OAI-BF16 adds two explicit casts after the fused activation. The BF16 result takes half a float row.
        return (size_t(2) * latent + size_t(has_oai_bf16 ? 5 : 4) * hidden) * sizeof(float);
    }
    size_t work_needed(int rows, int owners=int(batch_experts)) const {
        if (rows<0 || owners<1 || owners>int(batch_experts)) { throw std::runtime_error("invalid native scratch geometry"); }
        const size_t pad=tensors_per_expert*std::max<size_t>(tensor_alignment,64);
        if (largest_expert>SIZE_MAX-pad || largest_expert+pad>SIZE_MAX/size_t(owners)) {
            throw std::runtime_error("graph lane owner size overflow");
        }
        const size_t per_owner=largest_expert+pad;
        const size_t fixed=size_t(owners)*per_owner;
        const size_t row=row_bytes();
        if (fixed>SIZE_MAX-(work_alignment-1) || !row ||
            size_t(rows)>(SIZE_MAX-fixed-(work_alignment-1))/row) {
            throw std::runtime_error("graph lane working size overflow");
        }
        const size_t bytes=size_t(rows)*row+fixed;
        return (bytes + work_alignment - 1) & ~(work_alignment - 1);
    }
    // Before a pass's reads, the one point where the host budget can make room: no layer holds a lease. Sized for every
    // format the device runs (the layer about to be prepared may be any of them). The lane is optional, so a refusal
    // leaves this pass to the CPU and fails nothing.
    void reserve_pass(int tokens, int max_graph_rows) {
        if (scratch_trial) { throw std::runtime_error("scratch trial requires grouped row bounds"); }
        std::string ignored;
        (void)reserve_width(tokens,max_graph_rows,int(batch_experts),false,ignored);
    }
    // False in strict mode means specifically the existing shared host ticket
    // denied growth. Only an explicit auto trial can try a narrower width.
    bool reserve_width(int tokens,int max_graph_rows,int owners,bool strict,std::string& budget_error) {
        drain();
        pass_ready = false;
        if (strict && (wave_active || !host || !graph_times || !events)) {
            throw std::runtime_error("scratch trial lost completion/admission ownership");
        }
        if (!format_known || !largest_expert || tokens <= 0 || max_graph_rows <= 0 || max_graph_rows > tokens) {
            if (strict) { throw std::runtime_error("invalid strict scratch pre-read geometry"); }
            return false;
        }
        ssd::host::allocation_ticket ticket;
        try {
            const size_t needed = work_needed(max_graph_rows,owners);
            const char * trial = clock_owner ? clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_EXPERT_ARENA_GROW_V1") : nullptr;
            const bool grow_in_place = trial && std::strcmp(trial,"1") == 0;
            if (grow_in_place && (!strict || owners!=2 || requested_owners!=2 ||
                    !clock_owner || !clock_owner->warm_control || !clock_owner->fixed_work ||
                    tokens!=355380 || latent!=256 || hidden!=1280 || max_graph_rows>59230 ||
                    std::strcmp(ggml_backend_dev_name(device),"MTL0") != 0)) {
                throw std::runtime_error("invalid exact growable expert arena scope: strict="+
                    std::to_string(strict)+" owners="+std::to_string(owners)+
                    " requested="+std::to_string(requested_owners)+" recorder="+std::to_string(bool(clock_owner))+
                    " warm="+std::to_string(clock_owner && clock_owner->warm_control)+
                    " fixed="+std::to_string(clock_owner && clock_owner->fixed_work)+
                    " tokens="+std::to_string(tokens)+" rows="+std::to_string(max_graph_rows)+
                    " latent="+std::to_string(latent)+" hidden="+std::to_string(hidden));
            }
            // Reservation happens before the layer selects its device format.
            // launch() still checks the real layer and recorded warm plan.
            const bool replace_work = work_bytes < needed || (strict && owners!=active_owners && work_bytes>needed);
            scratch_before=work_bytes; scratch_retired=replace_work && !grow_in_place?work_bytes:0; scratch_needed=needed;
            if (replace_work && !grow_in_place) {
                release_work();
                if (strict && (work_bytes || work || work_buffer || work_base)) {
                    throw std::runtime_error("retired graph lane arena still owned");
                }
            }
            const size_t values = size_t(tokens) * size_t(latent);
            // The growable Metal buffer rewraps the same pages. Charge only the new suffix in that mode.
            // Ordinary replacement and any independently growing output vectors are charged in full.
            const size_t backing_growth = replace_work ? needed - (grow_in_place ? scratch_before : 0) : 0;
            const uint64_t growth = uint64_t(backing_growth) +
                (values > accumulator.capacity() ? uint64_t(values) * sizeof(float) : 0) +
                (size_t(tokens) > touched.capacity() ? uint64_t(tokens) : 0) +
                (strict && scratch_expert_limit>scratch_batches.capacity() ?
                    uint64_t(scratch_expert_limit)*sizeof(size_t) : 0);
            scratch_growth=growth;
            if (host && growth) {
                auto grant = host->take(growth, 0, ssd::host::requester::outside, false,
                    ssd::host::allocation_class::tracked);
                if (!grant) {
                    if (strict) { budget_error=grant.error; return false; }
                    throw std::runtime_error(grant.error);
                }
                ticket = std::move(grant.value);
            }
            if (replace_work && grow_in_place) {
                if (!work_buffer) {
                    auto * reg = ggml_backend_dev_backend_reg(device);
                    const auto type = reinterpret_cast<growable_buffer_type_fn>(
                        ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_buffer_type_growable"));
                    work_set_committed = reinterpret_cast<set_committed_fn>(
                        ggml_backend_reg_get_proc_address(reg,"ggml_backend_buffer_set_committed"));
                    work_get_committed = reinterpret_cast<get_committed_fn>(
                        ggml_backend_reg_get_proc_address(reg,"ggml_backend_buffer_get_committed"));
                    auto * buft = type ? type(device) : nullptr;
                    if (!buft || !work_set_committed || !work_get_committed) {
                        throw std::runtime_error("Metal growable buffer support unavailable");
                    }
                    work_buffer = ggml_backend_buft_alloc_buffer(buft,work_needed(59230,2));
                    if (!work_buffer || work_get_committed(work_buffer)!=0) {
                        throw std::runtime_error("growable expert arena did not reserve an empty mapping");
                    }
                    work_base = static_cast<char *>(ggml_backend_buffer_get_base(work_buffer));
                    if (!work_base) { throw std::runtime_error("growable expert arena has no base"); }
                }
                if (work_get_committed(work_buffer)!=scratch_before ||
                        !work_set_committed(work_buffer,needed) ||
                        work_get_committed(work_buffer)!=needed ||
                        ggml_backend_buffer_get_base(work_buffer)!=work_base) {
                    throw std::runtime_error("growable expert arena did not retain its backing address");
                }
                (void) ssd::platform::arena_populate(work_base+scratch_before,backing_growth);
                work_bytes = needed;
            } else if (replace_work) {
                work = ssd::platform::aligned_alloc_bytes(work_alignment, needed);
                if (!work) { throw std::runtime_error("the GPU lane cannot allocate its working memory"); }
                // arena_populate also succeeds by touching pages individually (its false return is not an error).
                (void) ssd::platform::arena_populate(work, needed);
                work_buffer = ggml_backend_dev_buffer_from_host_ptr(device, work, needed, needed);
                if (!work_buffer) { throw std::runtime_error("the GPU cannot read the lane's working memory in place"); }
                work_base = static_cast<char *>(ggml_backend_buffer_get_base(work_buffer));
                if (!work_base) { throw std::runtime_error("the GPU lane's work buffer has no base"); }
                work_bytes = needed;
            }
            // reserve alone does not first-touch new pages. Value-initialize all of the new capacity now, not after
            // the read ring starts, and keep the ticket pending until the import and both allocations succeed.
            accumulator.reserve(values);
            accumulator.resize(values);
            touched.reserve(size_t(tokens));
            touched.resize(size_t(tokens));
            if (strict) {
                if (!scratch_expert_limit) { throw std::runtime_error("scratch trial missing expert limit"); }
                scratch_batches.reserve(scratch_expert_limit);
                scratch_batches.resize(scratch_expert_limit);
                scratch_batches.clear();
            }
            ticket.commit();
            pass_ready = true;
            pass_tokens = tokens;
            pass_graph_rows = max_graph_rows;
            active_owners=owners;
            if (strict && (!work_buffer || backend_work_bytes()<needed ||
                work_bytes<needed || (replace_work && work_bytes!=needed))) {
                throw std::runtime_error("strict scratch allocated arena mismatch");
            }
            return true;
        } catch (const std::exception & e) {
            // Free any partially materialized work while its ticket is still held, including an imported handle,
            // then cancel the admission. The sink sees transient_available()==false before starting its reads.
            release_pass();
            ticket.cancel();
            if (strict) { throw; }
            std::fprintf(stderr, "[graph_lane] this pass stays on the CPU: %s\n", e.what());
            return false;
        }
    }
    void reserve_scratch(int tokens,int top1,int top2,int top_ring) {
        if (!scratch_trial || top1<=0 || top1>top2 || top2>top_ring || top_ring>tokens ||
            int64_t(top2)>int64_t(top1)*2 || int64_t(top_ring)>int64_t(top1)*int64_t(batch_experts)) {
            throw std::runtime_error("invalid exact grouped scratch bounds");
        }
        const size_t initial=work_bytes;
        size_t retired=0;
        std::string reason;
        for (int owners:{int(batch_experts),2,1}) {
            if (requested_owners && owners!=requested_owners) { continue; }
            const int rows=owners==1?top1:owners==2?top2:top_ring;
            const bool admitted=reserve_width(tokens,rows,owners,true,reason);
            retired+=scratch_retired;
            if (!admitted) {
                if (requested_owners) { break; }
                continue;
            }
            ++scratch_reserve_id;
            const auto receipt=events->event("ssd.gpu.graph_lane.scratch_reserve",
                "{\"reserve_id\":"+std::to_string(scratch_reserve_id)+",\"tokens\":"+std::to_string(tokens)+",\"top1\":"+std::to_string(top1)+
                ",\"top2\":"+std::to_string(top2)+",\"top_ring\":"+std::to_string(top_ring)+
                ",\"requested_width\":"+std::to_string(requested_owners)+",\"width\":"+std::to_string(owners)+
                ",\"row_bound\":"+std::to_string(rows)+",\"previous_work\":"+std::to_string(initial)+
                ",\"retired_work\":"+std::to_string(retired)+",\"requested_work\":"+std::to_string(scratch_needed)+
                ",\"allocated_work\":"+std::to_string(work_bytes)+",\"backend_buffer_bytes\":"+
                std::to_string(backend_work_bytes())+",\"host_ticket_growth\":"+std::to_string(scratch_growth)+
                (work_get_committed?",\"same_virtual_backing_growth\":true":"")+
                ",\"accumulator_bytes\":"+std::to_string(accumulator.capacity()*sizeof(float)+touched.capacity())+"}");
            if (!receipt) { pass_ready=false; throw std::runtime_error(receipt.error); }
            return;
        }
        pass_ready=false;
        throw std::runtime_error("strict pre-read scratch admission refused: "+reason);
    }
    char * host_of(const ggml_tensor * tensor) const {
        if (work_get_committed) { return static_cast<char *>(tensor->data); }
        return static_cast<char *>(work) + (static_cast<const char *>(tensor->data) - work_base);
    }
    // The declared layout: its formats, each with the device's answer, and which layer has which.
    void declare(const ssd_expert_layout & layout) {
        if (format_known) { throw std::runtime_error("the GPU lane's expert layout is declared twice"); }
        latent = layout.latent; hidden = layout.hidden;
        scratch_expert_limit=size_t(layout.experts);
        for (int k = 0; k < layout.n_formats; ++k) {
            const auto & f = layout.formats[k];
            learn(ggml_type(f.role[SSD_EXPERT_UP].type), ggml_type(f.role[SSD_EXPERT_GATE].type),
                ggml_type(f.role[SSD_EXPERT_DOWN].type), f.output_inner_roles);
        }
        for (int i = 0; i < layout.n_layers; ++i) {
            const int32_t id = layout.layers[i].id;
            if (id < 0 || id >= SSD_VRAM_MAX_LAYERS) { throw std::runtime_error("invalid GPU lane expert layer"); }
            if (size_t(id) >= layer_format.size()) { layer_format.resize(size_t(id) + 1, -1); }
            layer_format[size_t(id)] = layout.layers[i].format;
        }
        format_known = true;
    }
    // The prepared layer's format: whether the device runs it.
    void select(int32_t layer) {
        const int k = layer >= 0 && size_t(layer) < layer_format.size() ? layer_format[size_t(layer)] : -1;
        if (k < 0) { throw std::runtime_error("the GPU lane has no expert format for layer " + std::to_string(layer)); }
        prepared_layer = layer;
        selected_format = k;
        const known_format & now = formats[size_t(k)];
        up_type = now.up; gate_type = now.gate; down_type = now.down; usable = now.usable;
        if (scratch_trial && !usable) { throw std::runtime_error("strict scratch format unavailable; no fallback"); }
    }
    // Whether the device can run a format at all, from its own answer about the chain's operations: the layout's
    // formats in their order.
    void learn(ggml_type up_type_, ggml_type gate_type_, ggml_type down_type_, uint32_t output_inner_roles) {
        known_format known = { up_type_, gate_type_, down_type_, false };
        known.output_inner_roles = output_inner_roles;
        const auto whole = [&](ggml_type type, int columns) {
            return int(type) >= 0 && int(type) < int(GGML_TYPE_COUNT) && ggml_blck_size(type) > 0 && columns % ggml_blck_size(type) == 0;
        };
        ggml_init_params params{ggml_tensor_overhead() * tensors_per_expert, nullptr, true};
        ggml_context * ctx = whole(up_type_, latent) && whole(gate_type_, latent) && whole(down_type_, hidden) ?
            ggml_init(params) : nullptr;
        if (ctx) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 2);
            const auto weight = [&](ggml_type type, int columns, int rows, int role) {
                if (!store::output_inner(output_inner_roles, role)) { return ggml_new_tensor_2d(ctx, type, columns, rows); }
                ggml_tensor * raw = ggml_new_tensor_2d(ctx, type, rows, columns);
                return ggml_cont(ctx, ggml_transpose(ctx, raw));
            };
            ggml_tensor * up = weight(up_type_, latent, hidden, SSD_EXPERT_UP);
            ggml_tensor * gate = weight(gate_type_, latent, hidden, SSD_EXPERT_GATE);
            ggml_tensor * down = weight(down_type_, hidden, latent, SSD_EXPERT_DOWN);
            ggml_tensor * u = ggml_mul_mat(ctx, up, x);
            ggml_tensor * g = ggml_mul_mat(ctx, gate, x);
            ggml_tensor * d = ggml_mul_mat(ctx, down, u);
            // The products and what every activation can be made of (activate).
            ggml_tensor * plain[] = { u, g, d, ggml_mul(ctx, u, u), ggml_silu(ctx, u), ggml_clamp(ctx, u, -1.0f, 1.0f),
                ggml_scale(ctx, u, 2.0f), ggml_tanh(ctx, u), ggml_sigmoid(ctx, u) };
            known.usable = true;
            for (ggml_tensor * op : plain) { known.usable = known.usable && ggml_backend_dev_supports_op(device, op); }
            for (ggml_tensor * op : { up, gate, down }) {
                if (op->op == GGML_OP_CONT) { known.usable &= ggml_backend_dev_supports_op(device, op); }
            }
            if (known.usable && known.up == GGML_TYPE_BF16 && known.gate == GGML_TYPE_BF16 && known.down == GGML_TYPE_BF16) {
                ggml_tensor * fused = ggml_swiglu_oai(ctx, g, u, 1.702f, 7.0f);
                ggml_tensor * rounded = ggml_cast(ctx, fused, GGML_TYPE_BF16);
                ggml_tensor * restored = ggml_cast(ctx, rounded, GGML_TYPE_F32);
                known.oai_bf16 = ggml_backend_dev_supports_op(device, fused) &&
                    ggml_backend_dev_supports_op(device, rounded) && ggml_backend_dev_supports_op(device, restored) &&
                    ggml_backend_dev_supports_op(device, ggml_mul_mat(ctx, down, restored));
                has_oai_bf16 |= known.oai_bf16;
            }
            ggml_free(ctx);
        }
        formats.push_back(known);
        if (known.usable) {
            size_t bytes = expert_bytes(up_type_, gate_type_, down_type_);
            // Imported raw data still needs a graph-owned reordered matrix. Also allow copied raw data when the ring
            // offset is not device-aligned; the canonical case retains its existing single-copy upper bound.
            if (store::output_inner(output_inner_roles, SSD_EXPERT_UP)) { bytes += ggml_row_size(up_type_, latent) * hidden; }
            if (store::output_inner(output_inner_roles, SSD_EXPERT_GATE)) { bytes += ggml_row_size(gate_type_, latent) * hidden; }
            if (store::output_inner(output_inner_roles, SSD_EXPERT_DOWN)) { bytes += ggml_row_size(down_type_, hidden) * latent; }
            largest_expert = std::max(largest_expert, bytes);
        }
    }
    // The fused operation where the device has it, else the same math from plain operations.
    ggml_tensor * activate(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up) const {
        switch (activation.kind) {
            case SSD_VRAM_ACTIVATION_SWIGLU: {
                ggml_tensor * fused = ggml_swiglu_split(ctx, gate, up);
                return ggml_backend_dev_supports_op(device, fused) ? fused : ggml_mul(ctx, ggml_silu(ctx, gate), up);
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_CLAMP: {
                const float limit = activation.swiglu_limit;
                ggml_tensor * fused = ggml_swiglu_clamp(ctx, gate, up, limit);
                if (ggml_backend_dev_supports_op(device, fused)) { return fused; }
                ggml_tensor * bounded = ggml_clamp(ctx, gate, -std::numeric_limits<float>::max(), limit);
                return ggml_mul(ctx, ggml_silu(ctx, bounded), ggml_clamp(ctx, up, -limit, limit));
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16: {
                ggml_tensor * activated = ggml_swiglu_oai(ctx, gate, up, 1.702f, activation.swiglu_limit);
                return ggml_cast(ctx, ggml_cast(ctx, activated, GGML_TYPE_BF16), GGML_TYPE_F32);
            }
            case SSD_VRAM_ACTIVATION_SITU: {
                const float beta = activation.situ_beta, linear = activation.situ_linear_beta;
                // row_bytes() allows four hidden rows: up, gate, its bounded copy and its sigmoid.
                ggml_tensor * bounded = ggml_scale(ctx, gate, 1.0f / beta);
                bounded = ggml_tanh_inplace(ctx, bounded);
                bounded = ggml_scale_inplace(ctx, bounded, beta);
                bounded = ggml_mul_inplace(ctx, bounded, ggml_sigmoid(ctx, gate));
                if (linear > 0.0f) {
                    up = ggml_scale_inplace(ctx, up, 1.0f / linear);
                    up = ggml_tanh_inplace(ctx, up);
                    up = ggml_scale_inplace(ctx, up, linear);
                }
                return ggml_mul_inplace(ctx, bounded, up);
            }
            default:
                throw std::runtime_error("the GPU lane has no such activation");
        }
    }
    // The range the device can read these bytes in, at an offset it allows (a copy of it); false: they need a copy.
    // The ranges are sorted by base and do not overlap: the read ring's buffers and the RAM cache's slots.
    bool readable(const void * data, size_t bytes, size_t required_alignment, imported_range & out) {
        const char * pointer = static_cast<const char *>(data);
        std::lock_guard<std::mutex> lock(imports_mutex);
        auto after = std::upper_bound(imports.begin(), imports.end(), pointer,
            [](const char * p, const imported_range & r) { return p < r.base; });
        if (after == imports.begin()) { return false; }
        const imported_range & range = *(after - 1);
        const uintptr_t offset = reinterpret_cast<uintptr_t>(pointer) - reinterpret_cast<uintptr_t>(range.base);
        if (offset > range.bytes || bytes > range.bytes - offset || offset % required_alignment) {
            return false;
        }
        out = range;
        return true;
    }
    // A weight matrix where it is, when the device can read it there; else a copy in working memory.
    void place_weights(ggml_tensor * tensor, const void * data, bool transformed, ggml_tallocr & scratch,
            bool require_import = false) {
        const size_t bytes = ggml_nbytes(tensor);
        imported_range range = {};
        const size_t alternative = transformed && transformed_weight_alignment ?
            transformed_weight_alignment(backend, tensor->type) : 0;
        const size_t required_alignment = alternative ? std::min(tensor_alignment, alternative) : tensor_alignment;
        if (readable(data, bytes, required_alignment, range)) {
            const size_t offset = size_t(static_cast<const char *>(data) - range.base);
            if (ggml_backend_tensor_alloc(range.buffer, tensor,
                    static_cast<char *>(ggml_backend_buffer_get_base(range.buffer)) + offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane cannot place a weight matrix in host memory");
            }
            return;
        }
        if (require_import) {
            throw std::runtime_error("overlapped FIFO requires the checked imported original role");
        }
        if (ggml_tallocr_alloc(&scratch, tensor) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("the GPU lane's working memory is too small");
        }
        if (work_get_committed && scratch.offset>work_bytes) {
            throw std::runtime_error("copied expert weights exceed committed arena");
        }
        std::memcpy(host_of(tensor), data, bytes);
        copied_bytes += bytes;
    }
    struct output_wave {
        size_t first = 0, count = 0;
        std::array<char *, batch_experts> outputs{};
        uint64_t pack_begin = 0, pack_end = 0;
    };

    void fold_wave(output_wave & wave) {
        const size_t first = wave.first, count = wave.count;
        if (scratch_trial && (!count || scratch_consumed >= scratch_terminal || first != scratch_folded_next)) {
            GGML_ABORT("host FIFO reads an unchecked or out of order wave");
        }
        const bool oai_bf16 = activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
        const auto fifo_begin=clock_probe?clock_closure::host_now_ns():0;
        const auto add_start = lane_clock::now();
        for (size_t i = 0; i < count; ++i) {
            const lane_expert & expert = experts[first + i];
            float * from = reinterpret_cast<float *>(wave.outputs[i]);
            size_t extra = 0;
            for (size_t row = 0; row < expert.rows.size(); ++row, from += latent) {
                if (!post_norm.empty()) {
                    double sum = 0;
                    for (int c = 0; c < latent; ++c) { from[c] *= post_norm[size_t(c)]; sum += double(from[c]) * from[c]; }
                    const float scale = 1.0f / std::sqrt(float(sum / latent) + post_norm_eps);
                    for (int c = 0; c < latent; ++c) { from[c] *= scale; }
                }
                const size_t token = size_t(expert.rows[row]);
                float * to = accumulator.data() + token * size_t(latent);
                const float weight = expert.weights[row];
                touched[token] = 1;
                if (oai_bf16) {
                    const auto add_route = [&](float route_weight) {
#if defined(__APPLE__) && defined(__aarch64__)
                        if (fifo_simd) {
                            if (fifo_finite_route(to, from, latent, route_weight)) {
                                for (int c = 0; c < latent; ++c) {
                                    to[c] += ggml_compute_bf16_to_fp32(ggml_compute_fp32_to_bf16(from[c] * route_weight));
                                }
                                ++fifo_simd_fast_routes;
                                return;
                            }
                            ++fifo_simd_fallback_routes;
                        }
#endif
                        for (int c = 0; c < latent; ++c) {
                            to[c] += ggml_bf16_to_fp32(ggml_fp32_to_bf16(from[c] * route_weight));
                        }
                    };
                    add_route(weight);
                    while (extra < expert.extra_weights.size() && expert.extra_weights[extra].first == row) {
                        add_route(expert.extra_weights[extra++].second);
                    }
                } else {
                    for (int c = 0; c < latent; ++c) { to[c] += from[c] * weight; }
                }
            }
        }
        if(clock_probe) clock_probe->phases(wave.pack_begin,wave.pack_end,fifo_begin,clock_closure::host_now_ns());
        if (scratch_trial) {
            ++scratch_consumed;
            scratch_folded_next = first + count;
        }
        stats.engine_overhead_us += elapsed_us(add_start);
        wave.count = 0;
    }

    static ggml_status allocate_below(ggml_tallocr & arena, ggml_tensor * tensor, size_t end) {
        const size_t bytes = GGML_PAD(ggml_backend_buffer_get_alloc_size(arena.buffer, tensor), arena.alignment);
        if (arena.offset > end || bytes > end - arena.offset) {
            throw std::runtime_error("Metal tensor crosses a protected FIFO arena boundary");
        }
        return ggml_tallocr_alloc(&arena, tensor);
    }

    void run_batch(size_t first, size_t count, unsigned * first_ack_mask = nullptr,
            output_wave * pending_wave = nullptr) {
        if (scratch_trial && (wave_active || !count || count>size_t(active_owners) || first!=scratch_next)) {
            throw std::runtime_error("strict scratch FIFO/lease width violation");
        }
        const auto start = lane_clock::now();
        const size_t nodes = count * tensors_per_expert + size_t(use_indexed_bf16_input);
        ggml_init_params params{ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true};
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { throw std::runtime_error("the GPU lane cannot build a graph"); }
        struct context_free { ggml_context * c; ~context_free() { ggml_free(c); } } owner{ctx};
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, nodes, false);
        ggml_tallocr scratch = ggml_tallocr_new(work_buffer);
        ggml_tallocr result_arena = scratch;
        size_t intermediate_end = work_bytes, result_end = 0;
        if (pending_wave) {
            if (!first_ack_mask || !warm_scope || !scratch_trial || !work_get_committed ||
                    count > 2 || latent != 256 || hidden != 1280 || pass_graph_rows > 59230 ||
                    activation.kind != SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16 ||
                    uintptr_t(work_base) % scratch.alignment != 0) {
                throw std::runtime_error("FIFO output banks require the bounded stable original Metal arena");
            }
            const size_t bank_bytes = GGML_PAD(size_t(pass_graph_rows) * size_t(latent) * sizeof(float) +
                2 * scratch.alignment, work_alignment);
            const size_t extent = work_needed(pass_graph_rows, active_owners);
            if (extent > work_bytes || bank_bytes > extent / 2 || work_alignment % scratch.alignment) {
                throw std::runtime_error("FIFO result banks exceed committed original arena");
            }
            intermediate_end = extent - 2 * bank_bytes;
            result_arena.offset = intermediate_end + (scratch_terminal % 2) * bank_bytes;
            result_end = result_arena.offset + bank_bytes;
        }
        std::vector<ggml_tensor *> inputs(count), outputs(count);
        ggml_tensor * token_rows = nullptr;
        if (use_indexed_bf16_input) {
            token_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, latent, ntokens);
            if (!indexed_input || ggml_backend_tensor_alloc(indexed_input.get(), token_rows,
                    const_cast<void *>(packed_input.data)) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane lost its immutable BF16 token map");
            }
        }
        uint64_t rows = 0;
        const uint32_t storage = formats[size_t(selected_format)].output_inner_roles;
        for (size_t i = 0; i < count; ++i) {
            const lane_expert & expert = experts[first + i];
            rows += expert.rows.size();
            const auto weight = [&](ggml_type type, int columns, int rows, int role) {
                const bool output_inner = store::output_inner(storage, role);
                ggml_tensor * raw = ggml_new_tensor_2d(ctx, type, output_inner ? rows : columns, output_inner ? columns : rows);
                place_weights(raw, expert.role[role], output_inner, scratch, pending_wave != nullptr);
                if (use_raw_bf16) {
                    return ggml_transpose(ctx,raw);
                }
                if (events && output_inner) { measured.reordered_weight_bytes += ggml_nbytes(raw); }
                return output_inner ? ggml_cont(ctx, ggml_transpose(ctx, raw)) : raw;
            };
            const auto product = [&](ggml_tensor * a, ggml_tensor * b, ggml_tensor * indices = nullptr) {
                if (!use_raw_bf16) {
                    auto * mm = ggml_mul_mat(ctx,a,b);
                    if (b->type == GGML_TYPE_BF16) {
                        ggml_set_name(mm,"ssd.packed_bf16_expert_mul_mat");
                        if (!ggml_backend_dev_supports_op(device,mm)) {
                            throw std::runtime_error("Metal rejected the native BF16 expert input geometry");
                        }
                    }
                    return mm;
                }
                // The Metal-only graph consumes an output-inner weight view.
                // Generic ggml_mul_mat expects a canonical input tensor.
                auto * mm = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,a->ne[1],indices ? indices->ne[0] : b->ne[1]);
                mm->op = GGML_OP_MUL_MAT;
                mm->src[0] = a;
                mm->src[1] = b;
                mm->src[2] = indices;
                ggml_set_name(mm,indices ? "ssd.indexed_raw_bf16_expert_mul_mat" : "ssd.raw_bf16_expert_mul_mat");
                if (!ggml_backend_dev_supports_op(device,mm)) {
                    throw std::runtime_error("Metal rejected the native raw BF16 expert matrix geometry");
                }
                return mm;
            };
            ggml_tensor * up = weight(up_type, latent, hidden, SSD_EXPERT_UP);
            ggml_tensor * gate = weight(gate_type, latent, hidden, SSD_EXPERT_GATE);
            ggml_tensor * down = weight(down_type, hidden, latent, SSD_EXPERT_DOWN);
            inputs[i] = use_indexed_bf16_input ?
                ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(expert.rows.size())) :
                ggml_new_tensor_2d(ctx, use_native_bf16_input ? GGML_TYPE_BF16 : GGML_TYPE_F32,
                    latent, int64_t(expert.rows.size()));
            ggml_tensor * u = token_rows ? product(up, token_rows, inputs[i]) : product(up, inputs[i]);
            ggml_tensor * g = token_rows ? product(gate, token_rows, inputs[i]) : product(gate, inputs[i]);
            outputs[i] = product(down, activate(ctx, g, u));
            measured.raw_bf16_experts += use_raw_bf16;
            ggml_build_forward_expand(graph, outputs[i]);
            const ggml_status placed = pending_wave ? allocate_below(scratch, inputs[i], intermediate_end) :
                ggml_tallocr_alloc(&scratch, inputs[i]);
            if (placed != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane's working memory is too small");
            }
        }
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            // In-place activation nodes share the storage of their input.
            const bool banked_result = pending_wave && std::find(outputs.begin(), outputs.end(), node) != outputs.end();
            ggml_status placed;
            if (banked_result) {
                placed = allocate_below(result_arena, node, result_end);
            } else if (node->view_src) {
                placed = ggml_backend_view_init(node);
            } else {
                placed = pending_wave ? allocate_below(scratch, node, intermediate_end) : ggml_tallocr_alloc(&scratch, node);
            }
            if (placed != GGML_STATUS_SUCCESS) { throw std::runtime_error("the GPU lane's working memory is too small"); }
        }
        if (scratch_trial) {
            if (rows>size_t(pass_graph_rows) || scratch.offset>work_bytes) {
                throw std::runtime_error("strict scratch exceeds admitted wave extent");
            }
            scratch_used_max=std::max(scratch_used_max,std::max(scratch.offset, result_arena.offset));
            scratch_max_owners=std::max(scratch_max_owners,count);
            if (scratch_batches.size()>=scratch_expert_limit || scratch_batches.size()>=scratch_batches.capacity()) {
                throw std::runtime_error("strict scratch wave receipt capacity exceeded");
            }
            scratch_batches.push_back(count);
        }
        const auto pack_begin=clock_probe?clock_closure::host_now_ns():0;
        const size_t row_size = size_t(latent) * (use_native_bf16_input ? sizeof(ggml_bf16_t) : sizeof(float));
        const bool oai_bf16 = activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
        for (size_t i = 0; i < count; ++i) {
            char * to = host_of(inputs[i]);
            const auto & tokens = experts[first + i].rows;
            if (use_indexed_bf16_input) {
                std::memcpy(to,tokens.data(),tokens.size()*sizeof(int32_t));
                prepacked_input_rows += tokens.size();
                continue;
            }
            for (int32_t token : tokens) {
                const char * from = input + size_t(token) * input_stride;
                if (use_native_bf16_input) {
                    const char * bf16 = static_cast<const char *>(packed_input.data) + size_t(token)*packed_input.row_bytes;
                    std::memcpy(to,bf16,row_size);
                    ++prepacked_input_rows;
                } else if (oai_bf16) {
                    const auto * v = reinterpret_cast<const float *>(from);
                    auto * w = reinterpret_cast<float *>(to);
                    if (use_cpu_bf16) {
                        const auto * bf16 = reinterpret_cast<const ggml_bf16_t *>(
                            static_cast<const char *>(packed_input.data) + size_t(token) * packed_input.row_bytes);
                        for (int c = 0; c < latent; ++c) {
                            w[c] = ggml_compute_bf16_to_fp32(bf16[c]);
                        }
                        ++prepacked_input_rows;
                    } else {
                        for (int c = 0; c < latent; ++c) {
                            w[c] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v[c]));
                        }
                    }
                } else { std::memcpy(to, from, row_size); }
                to += row_size;
            }
        }
        const auto pack_end=clock_probe?clock_closure::host_now_ns():0;
        const double fill_us = elapsed_us(start);
        const auto compute_start = lane_clock::now();
        ggml_status status;
        double submit_us = 0, wait_us = 0;
        double terminal_active=-1,terminal_schedule=-1,terminal_queue=-1;
        bool terminal_proved=false;
        uint64_t checked_before_submit=0, checked_normal_completion=0;
        bool armed_scope=false;
        const bool fold_while_submitted = pending_wave && pending_wave->count != 0;
        if (clock_probe && !clock_probe->bad) {
            clock_probe->one={};
            armed_scope=clock_begin(backend,&clock_probe->one);
            if (!armed_scope) { clock_probe->bad=true; }
            else { checked_before_submit=clock_closure::host_now_ns(); }
        }
        if (events || scratch_trial) {
            if (scratch_trial) { wave_active=true; }
            status = ggml_backend_graph_compute_async(backend, graph);
            const auto wait_start = lane_clock::now();
            if (fold_while_submitted) {
                fold_wave(*pending_wave);
                ++fifo_overlapped_graphs;
            }
            ggml_backend_synchronize(backend);
            if (armed_scope) { checked_normal_completion=clock_closure::host_now_ns(); }
            submit_us = std::chrono::duration<double, std::micro>(wait_start - compute_start).count();
            wait_us = elapsed_us(wait_start);
        } else {
            status = ggml_backend_graph_compute(backend, graph);
        }
        if (armed_scope) { clock_end(backend,&clock_probe->one); }
        if (scratch_trial) {
            const auto proof_start=lane_clock::now();
            // Synchronize is void on Metal. Actual completed command-buffer
            // witness is required before host read, scratch reuse OR ring credit.
            terminal_proved=status==GGML_STATUS_SUCCESS && graph_times &&
                graph_times(backend,&terminal_active,&terminal_schedule,&terminal_queue) &&
                std::isfinite(terminal_active) && terminal_active>0;
            scratch_witness_us+=elapsed_us(proof_start);
            if (!terminal_proved) {
                GGML_ABORT("strict scratch lost terminal GPU witness; refusing arena and ring reuse");
            }
            ++scratch_terminal;
        }
        if (armed_scope) {
            if (status==GGML_STATUS_SUCCESS && (!scratch_trial || terminal_proved)) {
                // Fixed logical owner is this native lane; not a claim of a distinct
                // hardware queue. Same scope below is checked against native graphs.
                clock_probe->push(checked_before_submit,checked_normal_completion);
            } else { clock_probe->bad=true; }
        }
        if (status != GGML_STATUS_SUCCESS) { throw std::runtime_error("the GPU lane's graph failed"); }
        const double compute_us = elapsed_us(compute_start);
        if (events) {
            ++measured.graphs;
            measured.submit += submit_us;
            measured.wait += wait_us;
            double active = terminal_active, schedule = terminal_schedule, queue = terminal_queue;
            if (scratch_trial ? terminal_proved : (graph_times && graph_times(backend, &active, &schedule, &queue))) {
                ++measured.timed;
                measured.active += active;
                if (schedule >= 0) { ++measured.schedule_timed; measured.schedule += schedule; }
                if (queue >= 0) { ++measured.queue_timed; measured.queue += queue; }
            }
        }
        if (first_ack_mask) {
            if (!warm_scope || !scratch_trial || !terminal_proved || !armed_scope ||
                    clock_probe->bad || count > 2) {
                throw std::runtime_error("raw ring ACK lacked a checked native Metal terminal");
            }
            // The terminal command has stopped reading the raw weight slots.
            // The FIFO reads only the disjoint lane-owned down outputs.
            for (size_t i = 0; i < count; ++i) {
                const ggml_tensor * result = outputs[i];
                if (result->buffer != work_buffer || result->view_src || result->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(result)) {
                    throw std::runtime_error("FIFO output does not own independent work storage");
                }
                const size_t bytes = ggml_nbytes(result);
                const auto address = reinterpret_cast<uintptr_t>(host_of(result));
                const auto base = reinterpret_cast<uintptr_t>(work_base);
                if (address < base || address - base > work_bytes || bytes > work_bytes - (address - base)) {
                    throw std::runtime_error("FIFO output escaped checked lane-owned bytes");
                }
            }
            for (size_t i = 0; i < count; ++i) {
                const auto & expert = experts[first + i];
                if (!expert.stage(expert.stage_context, expert.request, 1)) {
                    throw std::runtime_error("checked Metal raw ACK was refused");
                }
                *first_ack_mask |= 1u << i;
                ++early_raw_acks;
            }
        }
        if (scratch_trial) {
            if (!wave_active || scratch_terminal != scratch_consumed + 1) {
                GGML_ABORT("strict scratch missing checked terminal before publishing an output wave");
            }
            scratch_next = first + count;
            wave_active = false;
        }
        output_wave result{first, count, {}, pack_begin, pack_end};
        for (size_t i = 0; i < count; ++i) {
            result.outputs[i] = host_of(outputs[i]);
        }
        if (pending_wave) {
            *pending_wave = result;
        } else {
            fold_wave(result);
        }
        // Pipeline compilation belongs to request time, not the steady per-route fit. The cached format's
        // dimensions, activation and exact row count each omit their first successful graph only.
        auto & known = formats[size_t(selected_format)];
        size_t new_shapes = 0;
        for (size_t i = 0; i < count; ++i) {
            // The graph succeeded; failed reads/graphs never mark a shape warm. Counts are bounded by the ubatch.
            new_shapes += known.warmed.emplace(activation.kind, experts[first + i].rows.size()).second;
        }
        if (events && new_shapes) { ++measured.cold; }
        if (!new_shapes && !fold_while_submitted) {
            fit.add(double(count), double(rows), compute_us);
            for (size_t i = 0; i < count; ++i) {
                const double r = double(experts[first + i].rows.size());
                stats.host_fit_experts += 1; stats.host_fit_routes += r; stats.host_fit_routes_sq += r * r;
            }
        } else if (new_shapes) {
            std::fprintf(stderr, "[graph_lane] event=calibration_cold up=%s gate=%s down=%s latent=%d hidden=%d "
                "activation=%d new_shapes=%zu experts=%zu routes=%llu compute_us=%.3f\n", ggml_type_name(up_type),
                ggml_type_name(gate_type), ggml_type_name(down_type), latent, hidden, activation.kind, new_shapes, count,
                (unsigned long long) rows, compute_us);
        }
        stats.engine_overhead_us += fill_us;
        stats.ssd_transient_experts += count;
        stats.ssd_transient_routes += rows;
        total_experts += count;
        total_routes += rows;
    }
    void validate_warm_group_geometry() const {
        const auto &t=*warm_scope;
        if (!t.gpu_count || size_t(t.gpu_count)!=experts.size() || !t.wave_count ||
                size_t(t.wave_count)>experts.size() || !t.widths || !t.gpu_requests || !t.gpu_rows)
            throw std::runtime_error("warm control incomplete actual GPU allocation/partition");
        for (size_t i=0;i<experts.size();++i) {
            const auto &e=experts[i];
            if (e.request!=int32_t(t.gpu_requests[i]) || e.rows.size()!=size_t(t.gpu_rows[i]) || e.rows.empty())
                throw std::runtime_error("warm control selected GPU request or actual distinct rows differs");
        }
        const size_t limit=size_t(std::min(ntokens,pass_graph_rows));
        const auto &issue=fixed_issue_scope->fixed_issue_ordinal;
        size_t first=0;
        for (size_t w=0;w<size_t(t.wave_count);++w) {
            const size_t width=t.widths[w];
            if (!width || width>2 || first>=experts.size() || width>experts.size()-first ||
                    experts[first].rows.size()>limit)
                throw std::runtime_error("warm control actual GPU width or row extent differs");
            if (width==2) {
                const auto &a=experts[first],&b=experts[first+1];
                if (!clock_closure::fixed_work::fixed_prefix_group(fixed_issue_scope->fixed_ring,
                        issue[size_t(a.request)],issue[size_t(b.request)],a.rows.size(),b.rows.size(),limit))
                    throw std::runtime_error("warm control second request is outside safe native ring/row group");
            }
            first+=width;
        }
        if (first!=experts.size()) throw std::runtime_error("warm control GPU groups do not consume actual experts");
    }
    void run_warm_groups() {
        // The actual producer map and exact immutable recorded group shapes
        // were verified before worker start. Only the ordinary native CQE
        // wait and normal checked graph/FIFO/ACK path follow, one graph/wave.
        size_t first=0;
        output_wave pending_wave;
        for (size_t w=0;w<size_t(warm_scope->wave_count);++w) {
            const size_t width=warm_scope->widths[w];
            if (pending_wave.count) {
                bool all_ready = failure.empty();
                for (size_t m = 0; all_ready && m < width; ++m) {
                    const auto & expert = experts[first + m];
                    all_ready = expert.stage(expert.stage_context, expert.request, 2);
                }
                if (!all_ready) { fold_wave(pending_wave); }
            }
            bool ready[2]={};
            bool group_ready=true;
            for (size_t m=0;m<width;++m) {
                const auto &e=experts[first+m];
                const auto begin=lane_clock::now();
                ready[m]=e.stage(e.stage_context,e.request,0);
                stats.read_wait_us+=elapsed_us(begin);
                group_ready=group_ready&&ready[m];
            }
            if (!group_ready && failure.empty()) failure="warm control native group source did not complete";
            unsigned early_ack_mask = 0;
            if (failure.empty()) {
                try {
                    run_batch(first, width, early_raw_ack ? &early_ack_mask : nullptr,
                              overlap_fifo ? &pending_wave : nullptr);
                }
                catch (const std::exception &e) { failure=e.what(); }
            }
            // On a failed graph never retry or repartition: continue only
            // normal receipt/drain for legitimately acquired native slots.
            for (size_t m=0;m<width;++m) if (ready[m] && !(early_ack_mask & (1u << m))) {
                const auto &e=experts[first+m];
                if (!e.stage(e.stage_context,e.request,1) && failure.empty())
                    failure="warm control native group raw ACK refused";
            }
            first+=width;
        }
        if (pending_wave.count) { fold_wave(pending_wave); }
    }
    void run_pass() {
        const auto start = lane_clock::now();
        size_t next = 0;
        const size_t row_limit = size_t(std::min(ntokens, pass_graph_rows));
        if (warm_scope) run_warm_groups();
        else while (next < experts.size()) {
            lane_expert & head = experts[next];
            const auto wait_start = lane_clock::now();
            const bool ready = !head.stage || head.stage(head.stage_context, head.request, 0);
            stats.read_wait_us += elapsed_us(wait_start);
            if (!ready) {
                if (failure.empty()) { failure = "a read of the GPU lane failed"; }
                ++next;
                continue;
            }
            size_t count = 1, rows = head.rows.size();
            while (next + count < experts.size() && count < size_t(active_owners)) {
                const lane_expert & more = experts[next + count];
                if (rows + more.rows.size() > row_limit) { break; }
                if (fixed_issue_scope) {
                    const auto & q=fixed_issue_scope->fixed_issue_ordinal;
                    if (!clock_closure::fixed_work::fixed_prefix_group(fixed_issue_scope->fixed_ring,
                            q[size_t(head.request)],q[size_t(more.request)],rows,more.rows.size(),row_limit)) break;
                    if (!more.stage || !more.stage(more.stage_context,more.request,0)) {
                        if (failure.empty()) failure="fixed work second native source did not complete";
                        break;
                    }
                } else if (more.stage && !more.stage(more.stage_context, more.request, 2)) { break; }
                rows += more.rows.size();
                ++count;
            }
            if (failure.empty()) {
                try {
                    run_batch(next, count);
                } catch (const std::exception & e) {
                    failure = e.what();
                }
            }
            // After a failure the reads still run to their end: the ring's credits go back, and the CPU's lane finishes.
            for (size_t i = 0; i < count; ++i) {
                const lane_expert & done = experts[next + i];
                if (done.stage) { done.stage(done.stage_context, done.request, 1); }
            }
            next += count;
        }
        double fixed = 0, route = 0;
        fit.line(fixed, route);
        if (stats.host_fit_experts > 0) {
            last_fixed_us = fixed; last_route_us = route;
            stats.host_fit_us = fixed * stats.host_fit_experts + route * stats.host_fit_routes;
            stats.host_fit_route_us = fixed * stats.host_fit_routes + route * stats.host_fit_routes_sq;
        }
        stats.total_worker_us = elapsed_us(start);
    }
    int launch(const void * rows, size_t stride, const int32_t * route_request, const float * weights, int nslots, int tokens,
            const ssd_vram_prefill_transient * transient, int transient_count, const ssd_vram_prefill_launch * options,
            char * error, size_t error_size) {
        try {
            drain();
            input = static_cast<const char *>(rows);
            input_stride = stride; ntokens = tokens; activation = options->activation;
            const bool oai_bf16 = activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
            if (oai_bf16 && (selected_format < 0 || !formats[size_t(selected_format)].oai_bf16 ||
                    options->post_norm || !(activation.swiglu_limit > 0.0f) || !std::isfinite(activation.swiglu_limit))) {
                throw std::runtime_error("the GPU lane cannot run this OAI SwiGLU BF16 chain");
            }
            if (options->post_norm) { post_norm.assign(options->post_norm, options->post_norm + latent); post_norm_eps = options->post_norm_eps; }
            else { post_norm.clear(); }
            failure.clear(); stats = {}; fit = {}; measured = {};
            fifo_simd_fast_routes = fifo_simd_fallback_routes = 0;
            early_raw_acks = 0;
            fifo_overlapped_graphs = scratch_folded_next = 0;
            prepacked_input_rows = 0;
            packed_input = {};
            const int scope=clock_closure::routed_scope_slot(prepared_layer);
            clock_probe=clock_owner && clock_owner->data && scope>=0 ?
                &clock_owner->data->device[size_t(scope)] : nullptr;
            fixed_issue_scope=clock_owner && clock_owner->fixed_work && clock_owner->data && scope>=0 ?
                &clock_owner->data->io[size_t(scope)] : nullptr;
            if (fixed_issue_scope && (!scratch_trial || active_owners!=2 || fixed_issue_scope->fixed_ring!=8 ||
                    !fixed_issue_scope->fixed_ingress || transient_count<=0))
                throw std::runtime_error("fixed work exact native issue scope missing");
            warm_scope=nullptr;
            if (clock_owner && clock_owner->warm_control) {
                if (!fixed_issue_scope || !clock_probe || !scratch_trial || requested_owners!=2 ||
                        tokens!=355380 || nslots!=6 || !oai_bf16 || transient_count<=0)
                    throw std::runtime_error("warm control requires actual original fixed native GPU scope");
                warm_scope=&clock_closure::warm_control::recorded(prepared_layer);
                if (size_t(transient_count)!=size_t(warm_scope->gpu_count))
                    throw std::runtime_error("warm control selected GPU count differs");
            }
            if (use_raw_bf16 && (!warm_scope || !overlap_fifo || !early_raw_ack ||
                    latent != 256 || hidden != 1280 || up_type != GGML_TYPE_BF16 ||
                    gate_type != GGML_TYPE_BF16 || down_type != GGML_TYPE_BF16 ||
                    formats[size_t(selected_format)].output_inner_roles != 7u)) {
                throw std::runtime_error("raw BF16 requires the original imported Metal expert waves");
            }
            if (use_cpu_bf16) {
                if (!warm_scope || !fixed_issue_scope || !oai_bf16) {
                    throw std::runtime_error("GPU expert lane cannot borrow this packed input");
                }
                const auto & packed = fixed_issue_scope->fixed_prefill_bf16;
                if (packed.source != rows || !packed.data || packed.rows != size_t(tokens) ||
                        packed.row_bytes != size_t(latent) * sizeof(ggml_bf16_t)) {
                    throw std::runtime_error("GPU expert lane has no checked immutable CPU BF16 input");
                }
                packed_input = packed;
            }
            if (use_indexed_bf16_input) {
                const size_t page = ssd::platform::page_size();
                const size_t payload = packed_input.rows * packed_input.row_bytes;
                using import_fn = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, size_t);
                const auto reg = ggml_backend_dev_backend_reg(device);
                const auto map_input = reg ? reinterpret_cast<import_fn>(
                    ggml_backend_reg_get_proc_address(reg,"ggml_backend_ssd_dev_buffer_from_host_ptr")) : nullptr;
                if (!page || !packed_input.data || !payload || uintptr_t(packed_input.data) % page ||
                        packed_input.mapping_bytes < payload || packed_input.mapping_bytes - payload >= page ||
                        packed_input.mapping_bytes % page || !map_input) {
                    throw std::runtime_error("indexed expert input requires its complete admitted BF16 mapping");
                }
                indexed_input.reset(map_input(device,const_cast<void *>(packed_input.data),
                    packed_input.mapping_bytes,packed_input.mapping_bytes));
                if (!indexed_input || ggml_backend_buffer_get_base(indexed_input.get()) != packed_input.data) {
                    throw std::runtime_error("Metal could not import the immutable BF16 activation bank");
                }
            }
            copied_bytes_at_launch = copied_bytes;
            if (!pass_ready || tokens <= 0 || tokens > pass_tokens || work_bytes < work_needed(pass_graph_rows,active_owners)) {
                throw std::runtime_error("the GPU lane was given a pass it did not reserve");
            }
            experts.clear();
            experts.reserve(size_t(transient_count));
            std::vector<int32_t> expert_of_request;
            for (int i = 0; i < transient_count; ++i) {
                const auto & t = transient[i];
                if (warm_scope && (t.request_index<0 || size_t(t.request_index)>=fixed_issue_scope->count))
                    throw std::runtime_error("warm control invalid native transient request");
                experts.push_back({ t.request_index, { t.role[0], t.role[1], t.role[2] }, t.stage, t.stage_context, {}, {}, {} });
                if (size_t(t.request_index) >= expert_of_request.size()) { expert_of_request.resize(size_t(t.request_index) + 1, -1); }
                expert_of_request[size_t(t.request_index)] = i;
            }
            for (int token = 0; token < tokens; ++token) {
                for (int slot = 0; slot < nslots; ++slot) {
                    const size_t route = size_t(token) * size_t(nslots) + size_t(slot);
                    const int32_t request = route_request[route];
                    if (request < 0 || size_t(request) >= expert_of_request.size() || expert_of_request[size_t(request)] < 0) { continue; }
                    auto & expert = experts[size_t(expert_of_request[size_t(request)])];
                    if (!expert.rows.empty() && expert.rows.back() == token) {
                        if (oai_bf16) { expert.extra_weights.emplace_back(expert.rows.size() - 1, weights[route]); }
                        else { expert.weights.back() += weights[route]; }
                        continue;
                    }
                    expert.rows.push_back(token);
                    expert.weights.push_back(weights[route]);
                }
            }
            if (fixed_issue_scope) {
                uint32_t prior=0;
                for (const auto & e:experts) {
                    const auto & w=*fixed_issue_scope;
                    if (!e.stage || !e.stage_context || e.request<0 || size_t(e.request)>=w.count ||
                            w.fixed_issue_ordinal[size_t(e.request)]<=prior || e.rows.empty()) {
                        throw std::runtime_error("fixed work GPU order disagrees with actual direct issue plan");
                    }
                    prior=w.fixed_issue_ordinal[size_t(e.request)];
                }
            }
            if (std::any_of(experts.begin(), experts.end(), [&](const lane_expert & e) { return e.rows.size() > size_t(pass_graph_rows); })) {
                throw std::runtime_error("a GPU expert exceeds its announced graph row bound");
            }
            if (warm_scope) validate_warm_group_geometry();
            if (scratch_trial) {
                if (wave_active) { throw std::runtime_error("strict scratch prior wave not closed"); }
                scratch_used_max=scratch_terminal=scratch_consumed=scratch_next=scratch_max_owners=0;
                const auto hash_started=lane_clock::now();
                scratch_route_hash=14695981039346656037ull; scratch_batches.clear(); scratch_witness_us=0;
                hash_route_word(size_t(tokens)); hash_route_word(size_t(experts.size()));
                for (const auto & e:experts) {
                    hash_route_word(uint32_t(e.request)); hash_route_word(e.rows.size());
                    for (size_t j=0;j<e.rows.size();++j) {
                        hash_route_word(uint32_t(e.rows[j])); hash_route_float(e.weights[j]);
                    }
                    hash_route_word(e.extra_weights.size());
                    for (const auto & extra:e.extra_weights) {
                        hash_route_word(extra.first); hash_route_float(extra.second);
                    }
                }
                scratch_fingerprint_us=elapsed_us(hash_started);
            }
            // reserve_pass materialized these buffers before any read; clear only the active prefix here.
            std::fill_n(accumulator.begin(), size_t(tokens) * size_t(latent), 0.0f);
            std::fill_n(touched.begin(), size_t(tokens), uint8_t(0));
            worker = std::thread([this] { run_pass(); });
            return 0;
        } catch (const std::exception & e) {
            indexed_input.reset();
            report(error, error_size, e.what());
            return 1;
        }
    }
    void publish_measurements() const noexcept {
        if (!events || !measured.graphs) { return; }
        try {
            if (clock_probe && failure.empty()) {
                (void) clock_probe->seal(measured.graphs);
            }

            const auto complete = [&](size_t samples, double us) -> std::string {
                return samples == measured.graphs ? std::to_string(us) : "null";
            };
            // Device time and host waits overlap; these fields are not a decomposition of worker wall time.
            (void) events->event("ssd.gpu.graph_lane",
                "{\"layer\":" + std::to_string(prepared_layer) +
                ",\"graphs\":" + std::to_string(measured.graphs) +
                ",\"timed_graphs\":" + std::to_string(measured.timed) +
                ",\"cold_graphs\":" + std::to_string(measured.cold) +
                ",\"experts\":" + std::to_string(stats.ssd_transient_experts) +
                ",\"routes\":" + std::to_string(stats.ssd_transient_routes) +
                ",\"output_inner_roles\":" + std::to_string(formats[size_t(selected_format)].output_inner_roles) +
                ",\"host_weight_copy_bytes\":" + std::to_string(copied_bytes - copied_bytes_at_launch) +
                ",\"gpu_weight_reorder_bytes\":" + std::to_string(measured.reordered_weight_bytes) +
                ",\"raw_bf16_experts\":" + std::to_string(measured.raw_bf16_experts) +
                ",\"graph_workspace_bytes\":" + std::to_string(work_bytes) +
                ",\"graph_rows_bound\":" + std::to_string(pass_graph_rows) +
                ",\"host_output_reserved_bytes\":" + std::to_string(accumulator.capacity() * sizeof(float) + touched.capacity()) +
                ",\"host_submit_us\":" + std::to_string(measured.submit) +
                ",\"host_wait_us\":" + std::to_string(measured.wait) +
                ",\"ssd_ready_wait_us\":" + std::to_string(stats.read_wait_us) +
                ",\"host_fill_add_us\":" + std::to_string(stats.engine_overhead_us) +
                ",\"gpu_command_active_us\":" + complete(measured.timed, measured.active) +
                ",\"driver_schedule_sum_us\":" + complete(measured.schedule_timed, measured.schedule) +
                ",\"post_schedule_queue_sum_us\":" + complete(measured.queue_timed, measured.queue) +
                ",\"complete\":" + (failure.empty() ? "true" : "false") + "}");
        } catch (const std::exception &) {
            // Observations must not change inference or the credit return path.
        }
    }
    int finish(float * output, size_t stride, ssd_vram_prefill_stats * out, char * error, size_t error_size) {
        drain();
        packed_input = {};
        const auto start = lane_clock::now();
        if (warm_scope && failure.empty() &&
                (scratch_batches.size()!=size_t(warm_scope->wave_count) ||
                 !std::equal(scratch_batches.begin(),scratch_batches.end(),warm_scope->widths)))
            failure="warm control actual submitted GPU widths disagree with observed tape";
        if (scratch_trial && failure.empty()) {
            if (wave_active || scratch_terminal!=scratch_consumed || scratch_terminal!=scratch_batches.size() ||
                scratch_terminal!=measured.graphs || scratch_next!=experts.size() ||
                scratch_folded_next!=experts.size() ||
                scratch_max_owners>size_t(active_owners)) {
                failure="strict scratch incomplete terminal/FIFO receipt";
            } else try {
                std::string batch_list="[";
                for (size_t j=0;j<scratch_batches.size();++j) {
                    if (j) { batch_list+=","; }
                    batch_list+=std::to_string(scratch_batches[j]);
                }
                batch_list+="]";
                const auto receipt=events->event("ssd.gpu.graph_lane.scratch_finish",
                    "{\"reserve_id\":"+std::to_string(scratch_reserve_id)+",\"layer\":"+std::to_string(prepared_layer)+",\"width\":"+std::to_string(active_owners)+
                    ",\"terminal_graphs\":"+std::to_string(scratch_terminal)+",\"host_consumed_graphs\":"+std::to_string(scratch_consumed)+
                    ",\"actual_scratch_used\":"+std::to_string(scratch_used_max)+",\"actual_max_owners\":"+std::to_string(scratch_max_owners)+
                    ",\"ordered_route_fingerprint\":\""+std::to_string(scratch_route_hash)+"\",\"fingerprint_us\":"+
                    std::to_string(scratch_fingerprint_us)+",\"witness_us\":"+std::to_string(scratch_witness_us)+",\"batch_counts\":"+batch_list+"}");
                if (!receipt) { failure=receipt.error; }
                if (failure.empty() && warm_scope) {
                    const auto fifo = events->event("ssd.gpu.graph_lane.fifo_simd",
                        "{\"layer\":" + std::to_string(prepared_layer) +
                        ",\"mode\":" + std::to_string(int(fifo_simd)) +
                        ",\"fast_routes\":" + std::to_string(fifo_simd_fast_routes) +
                        ",\"fallback_routes\":" + std::to_string(fifo_simd_fallback_routes) + "}");
                    if (!fifo) { failure = fifo.error; }
                }
                if (failure.empty() && warm_scope) {
                    const auto ack = events->event("ssd.gpu.graph_lane.early_raw_ack",
                        "{\"layer\":" + std::to_string(prepared_layer) +
                        ",\"mode\":" + std::to_string(int(early_raw_ack)) +
                        ",\"acks\":" + std::to_string(early_raw_acks) + "}");
                    if (!ack) { failure = ack.error; }
                }
                if (failure.empty() && warm_scope) {
                    const auto overlap = events->event("ssd.gpu.graph_lane.fifo_overlap",
                        "{\"layer\":" + std::to_string(prepared_layer) +
                        ",\"mode\":" + std::to_string(int(overlap_fifo)) +
                        ",\"overlapped_submissions\":" + std::to_string(fifo_overlapped_graphs) + "}");
                    if (!overlap) { failure = overlap.error; }
                }
                if (failure.empty() && warm_scope) {
                    const auto pack = events->event("ssd.gpu.graph_lane.borrowed_bf16_pack",
                        "{\"layer\":" + std::to_string(prepared_layer) +
                        ",\"mode\":" + std::to_string(int(use_cpu_bf16)) +
                        ",\"rows\":" + std::to_string(prepacked_input_rows) +
                        ",\"native_bf16_input_bytes\":" + std::to_string(use_native_bf16_input && !use_indexed_bf16_input ?
                            prepacked_input_rows*size_t(latent)*sizeof(ggml_bf16_t) : 0) +
                        ",\"indexed_bf16_input_mode\":" + std::to_string(int(use_indexed_bf16_input)) +
                        ",\"indexed_input_bytes\":" + std::to_string(use_indexed_bf16_input ?
                            prepacked_input_rows*sizeof(int32_t) : 0) + "}");
                    if (!pack) { failure = pack.error; }
                }
            } catch (const std::exception & e) { failure=e.what(); }
        }
        if (failure.empty()) {
#if defined(__APPLE__)
            if (fixed_issue_scope) {
                if (fixed_issue_scope->fixed_gpu_subtotal) {
                    report(error,error_size,"fixed work GPU subtotal already recorded"); return 1;
                }
                try {
                    clock_closure::fixed_work::sha256 h;
                    h.write(accumulator.data(),size_t(ntokens)*latent*sizeof(float));
                    fixed_issue_scope->fixed_gpu_subtotal_sha=h.finish();
                    fixed_issue_scope->fixed_gpu_subtotal=true;
                } catch(const std::exception & e) { report(error,error_size,e.what());return 1; }
            }
#endif
            for (int token = 0; token < ntokens; ++token) {
                if (!touched[size_t(token)]) { continue; }
                float * to = output + size_t(token) * stride;
                const float * from = accumulator.data() + size_t(token) * size_t(latent);
                for (int c = 0; c < latent; ++c) { to[c] += from[c]; }
            }
        }
        stats.output_add_us += elapsed_us(start);
        if (out) { *out = stats; }
        publish_measurements();
        experts.clear();
        if (!failure.empty()) { report(error, error_size, failure.c_str()); return 1; }
        return 0;
    }
};

lane * self(void * context) { return static_cast<lane *>(context); }

// The device of each ordinal the provider handed out.
std::mutex devices_mutex;
std::vector<ggml_backend_dev_t> devices;

// A device the lane can serve: integrated, or one that says it takes host memory. -1 for any other.
int device_ordinal(ggml_backend_t backend) {
    const ggml_backend_dev_t device = ggml_backend_get_device(backend);
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(device, &props);
    if (props.type != GGML_BACKEND_DEVICE_TYPE_IGPU && !props.caps.buffer_from_host_ptr) { return -1; }
    std::lock_guard<std::mutex> lock(devices_mutex);
    const auto found = std::find(devices.begin(), devices.end(), device);
    if (found != devices.end()) { return int(found - devices.begin()); }
    devices.push_back(device);
    return int(devices.size()) - 1;
}

void * create_lane(const settings::snapshot * config, const runtime_services * services, char * error, size_t error_size) noexcept {
    try {
        ggml_backend_dev_t device;
        {
            std::lock_guard<std::mutex> lock(devices_mutex);
            if (!services || services->gpu_device < 0 || size_t(services->gpu_device) >= devices.size()) {
                throw std::runtime_error("the GPU lane has no such device");
            }
            device = devices[size_t(services->gpu_device)];
        }
        auto created = std::make_unique<lane>();
        created->device = device;
        created->host = services->host;
        created->events = services->events;
        if (services->debug && services->debug->same_run) {
            if (!created->events) throw std::runtime_error("clock fixture requires separately held receipt writer");
            created->clock_owner=services->debug->same_run;
        }

        if (config) {
            const auto * v=config->find("prefill.graph_lane_scratch_owners");
            const auto * w=config->integer("prefill.graph_lane_scratch_owners");
            if (!v || !w || (*w!=0 && *w!=1 && *w!=2 && *w!=8)) {
                throw std::runtime_error("invalid native graph lane scratch width");
            }
            created->scratch_trial=v->origin!="default";
            created->requested_owners=int(*w);
            if (created->scratch_trial && (!created->host || !created->events ||
                ggml_backend_dev_type(device)!=GGML_BACKEND_DEVICE_TYPE_GPU ||
                std::strcmp(ggml_backend_dev_name(device),"MTL0"))) {
                throw std::runtime_error("strict scratch trial currently requires MTL0 and shared admission/receipt");
            }
        }
#if defined(__APPLE__) && defined(__aarch64__)
        if (const char * mode = created->clock_owner ? created->clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_FIFO_SIMD_V1") : nullptr) {
            if (std::strcmp(mode, "0") && std::strcmp(mode, "1")) {
                throw std::runtime_error("invalid private warm FIFO SIMD mode");
            }
            created->fifo_simd = mode[0] == '1';
            if (created->fifo_simd && (!created->scratch_trial || created->requested_owners != 2 ||
                    !created->clock_owner || !created->clock_owner->fixed_work || !created->clock_owner->warm_control ||
                    std::strcmp(ggml_backend_dev_name(device), "MTL0"))) {
                throw std::runtime_error("FIFO SIMD requires the fixed original warm Metal trial");
            }
        }
        if (const char * mode = created->clock_owner ? created->clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_EARLY_RAW_ACK_V1") : nullptr) {
            if (std::strcmp(mode, "0") && std::strcmp(mode, "1")) {
                throw std::runtime_error("invalid private warm raw ring ACK mode");
            }
            created->early_raw_ack = mode[0] == '1';
            if (created->early_raw_ack && (!created->scratch_trial || created->requested_owners != 2 ||
                    !created->clock_owner || !created->clock_owner->fixed_work || !created->clock_owner->warm_control ||
                    std::strcmp(ggml_backend_dev_name(device), "MTL0"))) {
                throw std::runtime_error("early raw ACK requires the fixed original warm Metal trial");
            }
        }
        if (const char * mode = created->clock_owner ? created->clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_FIFO_OVERLAP_V1") : nullptr) {
            if (std::strcmp(mode, "0") && std::strcmp(mode, "1")) {
                throw std::runtime_error("invalid private warm FIFO overlap mode");
            }
            created->overlap_fifo = mode[0] == '1';
            if (created->overlap_fifo && !created->early_raw_ack) {
                throw std::runtime_error("FIFO overlap requires verified early raw ACK enabled");
            }
        }
        if (const char * mode = created->clock_owner ? created->clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_PREPACKED_INPUT_V1") : nullptr) {
            if (std::strcmp(mode, "0") && std::strcmp(mode, "1")) {
                throw std::runtime_error("invalid private warm BF16 input mode");
            }
            created->use_cpu_bf16 = mode[0] == '1';
            if (created->use_cpu_bf16 && (!created->scratch_trial || created->requested_owners != 2 ||
                    !created->clock_owner || !created->clock_owner->fixed_work || !created->clock_owner->warm_control ||
                    std::strcmp(ggml_backend_dev_name(device), "MTL0"))) {
                throw std::runtime_error("borrowed BF16 input requires the fixed original warm Metal trial");
            }
        }
        if (const char * mode = created->clock_owner ? created->clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_RAW_BF16_V1") : nullptr) {
            if (std::strcmp(mode,"0") && std::strcmp(mode,"1")) {
                throw std::runtime_error("invalid original Metal raw BF16 mode");
            }
            created->use_raw_bf16 = mode[0] == '1';
            if (created->use_raw_bf16 && (!created->overlap_fifo ||
                    std::strcmp(ggml_backend_dev_name(device),"MTL0"))) {
                throw std::runtime_error("raw BF16 requires original fixed Metal FIFO overlap");
            }
        }
        if (const char * mode = created->clock_owner ? created->clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_NATIVE_BF16_INPUT_V1") : nullptr) {
            if (std::strcmp(mode,"0") && std::strcmp(mode,"1")) {
                throw std::runtime_error("invalid original Metal native BF16 input mode");
            }
            created->use_native_bf16_input = mode[0] == '1';
            if (created->use_native_bf16_input && !created->use_cpu_bf16) {
                throw std::runtime_error("native Metal BF16 inputs require the verified borrowed CPU pack");
            }
        }
        if (const char * mode = created->clock_owner ? created->clock_owner->setting("INFERSSD_TEST_MTL0_REAL_WARM_INDEXED_INPUT_V1") : nullptr) {
            if (std::strcmp(mode,"0") && std::strcmp(mode,"1")) {
                throw std::runtime_error("invalid original Metal indexed BF16 input mode");
            }
            created->use_indexed_bf16_input = mode[0] == '1';
            if (created->use_indexed_bf16_input &&
                    (!created->use_native_bf16_input || !created->use_raw_bf16)) {
                throw std::runtime_error("indexed Metal input requires both original BF16 paths");
            }
        }
#endif
        // Its own backend: the lane's worker runs while the context's graph waits for the sink.
        created->backend = ggml_backend_dev_init(device, nullptr);
        if (!created->backend) { throw std::runtime_error("the GPU lane cannot open its device"); }
        created->tensor_alignment = ggml_backend_get_alignment(created->backend);
        const auto reg = ggml_backend_dev_backend_reg(device);
        if (reg) {
            if (created->events || created->scratch_trial) {
                created->graph_times = reinterpret_cast<graph_times_fn>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_graph_times"));
            }
            created->transformed_weight_alignment = reinterpret_cast<transformed_weight_alignment_fn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_transformed_weight_alignment"));
        }
        if (created->clock_owner && reg) {
            created->clock_begin=reinterpret_cast<lane::clock_begin_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_ssd_main_intervals_begin_v2"));
            created->clock_end=reinterpret_cast<lane::clock_end_fn>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_ssd_main_intervals_end_v2"));
        }
        if(created->clock_owner && (!created->clock_begin || !created->clock_end))
            throw std::runtime_error("missing existing private Metal clock scope for routed original fixture");
        if (created->scratch_trial && !created->graph_times) {
            throw std::runtime_error("strict scratch native terminal witness unavailable");
        }
        return created.release();
    } catch (const std::exception & e) {
        report(error, error_size, e.what());
        return nullptr;
    }
}

// ---- The tier's tables: no residency, so the sink keeps decode off them (sink_vram::prefill_only).
void * tier_create(uint64_t, char * error, size_t error_size) { report(error, error_size, "the GPU lane starts from settings"); return nullptr; }
void tier_destroy(void * context) { delete self(context); }
int tier_begin(void *, uint64_t, uint64_t, int, char *, size_t) { return 0; }
int tier_declare(void * context, const ssd_expert_layout * layout, char * error, size_t error_size) {
    try { self(context)->declare(ssd::store::checked_layout(layout)); return 0; }
    catch (const std::exception & e) { report(error, error_size, e.what()); return 1; }
}
int tier_admit(void *, const ssd_vram_request *, const void *, const void *, const void *, int, char *, size_t) { return 0; }
int tier_finish(void *, float *, size_t, char *, size_t) { return 0; }
int tier_cancel(void * context, char *, size_t) { self(context)->drain(); self(context)->experts.clear(); return 0; }
const ssd_vram_tier_api tier_table = { 3, sizeof(ssd_vram_tier_api), tier_create, tier_destroy, tier_declare, tier_begin, tier_admit, tier_finish, tier_cancel };

int prefill_prepare(void * context, const ssd_vram_request * requests, int count, int * slots, char * error, size_t error_size) {
    std::fill(slots, slots + count, -1);
    if (!count) { return 0; }
    try { self(context)->select(requests[0].layer); return 0; }
    catch (const std::exception & e) { report(error, error_size, e.what()); return 1; }
}
// The prepared layer's format runs here and its experts fit the pass's working memory; else the layer stays on the CPU.
int prefill_transient_available(void * context) {
    const auto & l = *self(context);
    return l.usable && l.pass_ready && l.work_bytes >= l.work_needed(l.pass_graph_rows,l.active_owners);
}
int prefill_launch(void * context, const void * input, size_t stride, const int32_t * route_request, const float * weights, int nslots, int ntokens,
        const ssd_vram_prefill_transient * transient, int count, const ssd_vram_prefill_launch * options, char * error, size_t error_size) {
    return self(context)->launch(input, stride, route_request, weights, nslots, ntokens, transient, count, options, error, error_size);
}
int prefill_finish(void * context, float * output, size_t stride, ssd_vram_prefill_stats * stats, char * error, size_t error_size) {
    return self(context)->finish(output, stride, stats, error, error_size);
}
int prefill_cold_active(void *) { return 0; }
int prefill_admit_cold(void *, const ssd_vram_request *, const void *, const void *, const void *, int * admitted, char * error, size_t error_size) {
    if (admitted) { *admitted = 0; }
    report(error, error_size, "retired");
    return 1;
}
void prefill_lane_info(void * context, ssd_vram_prefill_lane * out) {
    const auto & l = *self(context);
    *out = {};
    out->engine = l.usable ? SSD_VRAM_PREFILL_ENGINE_BATCHED : SSD_VRAM_PREFILL_ENGINE_NONE;
    out->in_place = 1;
    out->post_norm = 1;
    if (l.selected_format >= 0 && l.formats[size_t(l.selected_format)].oai_bf16) {
        out->activation_caps = 1u << SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
    }
}
// No slot table: nothing to seed.
int prefill_seed_routes(void *, const int32_t *, int, char *, size_t) { return 0; }
int prefill_seed_host(void *, int32_t, const void *, const void *, const void *, char *, size_t) { return 0; }
int prefill_seed_wait(void *, int32_t, char *, size_t) { return 0; }
const ssd_vram_prefill_api prefill_table = { SSD_VRAM_PREFILL_API_VERSION, sizeof(ssd_vram_prefill_api), prefill_prepare, prefill_transient_available, prefill_launch,
    prefill_finish, tier_cancel, prefill_cold_active, prefill_admit_cold, prefill_lane_info,
    prefill_seed_routes, prefill_seed_host, prefill_seed_wait };

int elastic_phase_complete(void * context, int decode, char *, size_t) {
    if (decode) { self(context)->drain(); self(context)->release_pass(); }
    return 0;
}
int elastic_reserve_accumulate(void * context, int tokens, int max_graph_rows, char * error, size_t error_size) {
    try { self(context)->reserve_pass(tokens,max_graph_rows); return 0; }
    catch (const std::exception & e) { report(error,error_size,e.what()); return 1; }
}
int elastic_reserve_lane_scratch(void * context,int tokens,int top1,int top2,int top_ring,char * error,size_t error_size) {
    try { self(context)->reserve_scratch(tokens,top1,top2,top_ring); return 0; }
    catch (const std::exception & e) { report(error,error_size,e.what()); return 1; }
}
// The formats are the declared layout's: nothing to take at load.
int elastic_reserve(void *, char *, size_t) { return 0; }
// The graph lane keeps no expert of its own: nothing to preload.
int elastic_preload_slots(void *, int * slots, char *, size_t) { *slots = 0; return 0; }
int elastic_preload(void *, const ssd_vram_request *, const void *, const void *, const void *, int * copied, char *, size_t) {
    *copied = 0;
    return 0;
}
// The lane's working memory is optional (a pass it cannot have runs on the CPU, reserve_pass): nothing a pass cannot
// run without, so nothing to hold with the prompt's graph.
int elastic_reserve_pass(void *, int, char *, size_t) { return 0; }
const ssd_vram_elastic_api elastic_table = { SSD_VRAM_ELASTIC_API_VERSION, sizeof(ssd_vram_elastic_api), elastic_phase_complete, elastic_reserve_accumulate,
    elastic_reserve, elastic_preload_slots, elastic_preload, elastic_reserve_pass, elastic_reserve_lane_scratch };

int host_available(void *) { return 0; }
int host_launch(void *, const ssd_vram_host_job *, int, int * accepted, char *, size_t) { *accepted = 0; return 0; }
void host_costs(void *, double * resident_us, double * host_us) { *resident_us = *host_us = 0; }
// Host memory the lane reads in place (the read ring, a RAM cache slot) for as long as it is registered: the backend's
// import for such memory where it has one (ggml_backend_ssd_dev_buffer_from_host_ptr: Metal maps it without a residency
// set), else buffer_from_host_ptr.
int host_register(void * context, const void * pointer, size_t bytes, char * error, size_t error_size) {
    auto & l = *self(context);
    using import_fn = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, size_t);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(l.device);
    auto import = reg ? reinterpret_cast<import_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_buffer_from_host_ptr")) : nullptr;
    void * memory = const_cast<void *>(pointer);
    ggml_backend_buffer_t buffer = import ? import(l.device, memory, bytes, bytes)
                                          : ggml_backend_dev_buffer_from_host_ptr(l.device, memory, bytes, bytes);
    if (!buffer) { report(error, error_size, "the device cannot read this memory in place"); return 1; }
    const char * base = static_cast<const char *>(pointer);
    std::lock_guard<std::mutex> lock(l.imports_mutex);
    auto at = std::upper_bound(l.imports.begin(), l.imports.end(), base,
        [](const char * p, const imported_range & r) { return p < r.base; });
    l.imports.insert(at, { base, bytes, buffer });
    return 0;
}
int host_unregister(void * context, const void * pointer, char *, size_t) {
    auto & l = *self(context);
    l.drain();
    const char * base = static_cast<const char *>(pointer);
    std::lock_guard<std::mutex> lock(l.imports_mutex);
    auto at = std::lower_bound(l.imports.begin(), l.imports.end(), base,
        [](const imported_range & r, const char * p) { return r.base < p; });
    if (at != l.imports.end() && at->base == base) {
        ggml_backend_buffer_free(at->buffer);
        l.imports.erase(at);
    }
    return 0;
}
void host_costs2(void * context, ssd_vram_host_costs * costs) {
    *costs = {};
    costs->in_place = 1;
    costs->in_place_only = 1;
    // A one-expert graph: what the fit found, or until then no gain from the GPU over a CPU's expert.
    const auto & l = *self(context);
    costs->host_expert_us = l.last_fixed_us + l.last_route_us > 0 ? l.last_fixed_us + l.last_route_us : 1e6;
}
const ssd_vram_host_api host_table = { 3, sizeof(ssd_vram_host_api), host_available, host_launch, host_costs, host_register, host_unregister, host_costs2 };

const settings_api settings_table = { 2, sizeof(settings_api), sizeof(runtime_services), create_lane };

// Whether the device's memory is the host's DRAM, which the host ledger then prices its buffers out of
// (shared-memory.h). The lane is no GPU tier either way: it holds no expert across layers.
bool device_is_unified(int ordinal) {
    ggml_backend_dev_t device;
    {
        std::lock_guard<std::mutex> lock(devices_mutex);
        if (ordinal < 0 || size_t(ordinal) >= devices.size()) { return false; }
        device = devices[size_t(ordinal)];
    }
    return shares_host_memory(device);
}
bool attach_services(ggml_backend_t, const runtime_services *, char *, size_t) noexcept { return true; }
void * no_stream(ggml_backend_t) { return nullptr; }

} // namespace

const provider_v1 * graph_lane_provider() {
    static const provider_v1 provider = {
        2, sizeof(provider_v1),
        &tier_table, nullptr, nullptr, &prefill_table, &elastic_table, nullptr,
        &host_table, nullptr, &settings_table, nullptr, nullptr,
        device_is_unified, device_ordinal, attach_services, no_stream,
    };
    return &provider;
}

}} // namespace ssd::gpu
