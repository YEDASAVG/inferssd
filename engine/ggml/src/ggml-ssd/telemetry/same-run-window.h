// Private scope only; allocate this complete bounded arena through existing host
// admission. All lane writes are disjoint, read after ordinary native drains.
#pragma once
#include "clock-probe-apple.h"
#include <array>
#include <map>
#include <memory>
#include <string>
#include <utility>
namespace ssd::clock_closure {
constexpr int block_count=40, preadapter_layer=-1, postsolver_layer=block_count;
constexpr int routed_first=2, routed_last=37;
constexpr size_t routed_scope_count=routed_last-routed_first+1;
constexpr size_t main_scope_count=block_count+2;
constexpr size_t recorder_cap_bytes=64u<<20;
// One optional fixed ordinary-telemetry spool, held apart from raw receipts.
constexpr size_t ordinary_telemetry_cap_bytes=4u<<20;
constexpr size_t expert_limit=3072, graph_limit=3072, command_limit=8192;
constexpr int routed_scope_slot(int layer) noexcept {
    return layer>=routed_first && layer<=routed_last ? layer-routed_first : -1;
}
constexpr int main_scope_slot(int layer) noexcept {
    return layer>=preadapter_layer && layer<=postsolver_layer ? layer-preadapter_layer : -1;
}
constexpr size_t issue_limit=3*expert_limit;
// macOS pool backend is a single ring consumer. A pending wait returns
// only with a new completion available, so <= three per expert. With
// zero in-flight reads, a credit wait that returns successfully makes
// the next ordinal writable before any other path can reserve that slot.
// Therefore <= one credit wait per expert before actual issue. Errors
// make the native trial ineligible; they are never folded into this cap.
constexpr size_t io_wait_limit=issue_limit+expert_limit;

struct reads_window {
    struct role {
        uint64_t submit_begin=0, submit_return=0, cqe=0, offset=0, asked=0, verified=0;
        uint32_t slot=0, issue_order=0;
    };
    struct released { uint64_t begin=0,end=0; bool set=false; };
    std::array<std::array<role,3>,expert_limit> reads{};
    std::array<released,expert_limit> cpu{},gpu{},cpu_math{},cpu_ready{},gpu_ready{};
    struct io_wait { uint64_t begin=0,end=0; uint32_t slot=0,kind=0; };
    std::array<io_wait,io_wait_limit> io_waits{};
    std::array<size_t,2> wait_kinds{};
    uint32_t io_wait_fault=0, role_fault=0;
    bool roles_closed=false;
    size_t io_wait_count=0;
    std::array<int32_t,expert_limit> source_ids{};
    size_t count=0, issue_order=0, checked=0, cpu_count=0,gpu_count=0;
    bool bad_io=false,bad_cpu=false,bad_gpu=false,closed=false;
    uint64_t custom_enter=0, work_list_ready=0, custom_leave=0;
    size_t cpu_math_count=0;
    // Published before I/O worker and GPU launch; they only read it thereafter.
    std::array<uint16_t,expert_limit> fixed_issue_ordinal{};
    uint32_t fixed_ring=0;
    // Only written by the grouped caller or GPU owner, then read after drain.
    std::array<uint8_t,32> fixed_table_sha{}, fixed_input_sha{}, fixed_route_ids_sha{},
        fixed_route_weights_sha{}, fixed_gpu_subtotal_sha{}, fixed_output_sha{};
    bool fixed_ingress=false, fixed_output=false, fixed_gpu_subtotal=false;
    // A private Apple warm trial can borrow the CPU's immutable BF16 input
    // while the grouped call owns its input workspace. Never exported.
    struct prefill_bf16_view {
        const float * source = nullptr;
        const void * data = nullptr;
        size_t rows = 0, row_bytes = 0, mapping_bytes = 0;
    } fixed_prefill_bf16;

    bool want(size_t r) const {return r<count && r<expert_limit;}
    void queued(size_t req,unsigned role_ix,unsigned slot,uint64_t offset,uint64_t bytes) noexcept {
        if(!want(req)||role_ix>=3||!bytes||reads[req][role_ix].issue_order||issue_order>=expert_limit*3){
            bad_io=true; return;
        }
        auto &r=reads[req][role_ix];
        r.offset=offset;r.asked=bytes;r.slot=slot;r.issue_order=uint32_t(++issue_order);
    }
    void submitted(size_t req,uint64_t a,uint64_t b) noexcept {
        if(!want(req)||!a||b<a){bad_io=true;return;}
        for(auto &r:reads[req]){
            if(!r.issue_order||r.submit_begin){bad_io=true;continue;}
            r.submit_begin=a;r.submit_return=b;
        }
    }
    void cqe(size_t req,unsigned i,uint64_t t,uint64_t n) noexcept {
        if(!want(req)||i>=3||!n){bad_io=true;return;}
        auto &x=reads[req][i];
        if(!x.submit_begin||x.cqe||t<x.submit_return||n>x.asked){bad_io=true;return;}
        x.cqe=t;x.verified=n;++checked;
    }
    void ack(size_t req,bool is_gpu,uint64_t a,uint64_t b) noexcept {
        auto &bad=is_gpu?bad_gpu:bad_cpu;
        auto &which=is_gpu?gpu:cpu;
        auto &n=is_gpu?gpu_count:cpu_count;
        if(!want(req)||!a||b<a||which[req].set){bad=true;return;}
        which[req]={a,b,true};++n;
    }
    void waited(bool is_gpu,size_t r,uint64_t a,uint64_t b) noexcept {
        auto &bad=is_gpu?bad_gpu:bad_cpu;
        auto &bank=is_gpu?gpu_ready:cpu_ready;
        if(!want(r)||!a||b<a||bank[r].set){bad=true;return;}
        bank[r]={a,b,true};
    }
    void waiting_io(uint32_t kind,uint32_t slot,uint64_t a,uint64_t b) noexcept {
        if(!kind||kind>2||!a||b<a){io_wait_fault|=1;return;}
        if(io_wait_count==io_waits.size() || (kind==1 && wait_kinds[0]==issue_limit) ||
                (kind==2 && wait_kinds[1]==expert_limit)){io_wait_fault|=2;return;}
        ++wait_kinds[kind-1];
        io_waits[io_wait_count++]={a,b,slot,kind};
    }
    void cpu_work(size_t r,uint64_t begin,uint64_t end) noexcept {
        if (!want(r)||!begin||end<begin||cpu_math[r].set) {bad_cpu=true;return;}
        cpu_math[r]={begin,end,true};++cpu_math_count;
    }
    bool seal(size_t actual_direct_experts,size_t actual_drain) noexcept {
        if (closed || roles_closed) { role_fault|=1; return false; }
        if (bad_io || bad_cpu || bad_gpu) { role_fault|=2; return false; }
        if (!count || count>expert_limit || !actual_direct_experts ||
                !custom_enter || work_list_ready<custom_enter || custom_leave<work_list_ready) {
            role_fault|=4;return false;
        }
        if (issue_order!=3*actual_direct_experts || actual_drain!=issue_order || checked!=issue_order ||
                !gpu_count || !cpu_count || gpu_count+cpu_count!=actual_direct_experts) {
            role_fault|=8;return false;
        }
        for (size_t i=0;i<count;++i) {
            const auto & x=reads[i];
            const bool direct=x[0].issue_order||x[1].issue_order||x[2].issue_order;
            if (!direct) {
                if (cpu[i].set || gpu[i].set) {role_fault|=16;return false;}
                continue;
            }
            if (cpu[i].set==gpu[i].set || source_ids[i]<0 || source_ids[i]>=int32_t(expert_limit)) {
                role_fault|=16;return false;
            }
            if (cpu[i].set && (!cpu_math[i].set || cpu_math[i].begin!=cpu[i].begin ||
                              cpu_math[i].end>cpu[i].end)) {role_fault|=32;return false;}
            const auto & ack=cpu[i].set?cpu[i]:gpu[i];
            for (const auto & r:x) if (!r.verified || r.cqe>ack.begin) {role_fault|=64;return false;}
        }
        roles_closed=true;
        if (wait_kinds[0]>actual_drain || wait_kinds[1]>actual_direct_experts) {io_wait_fault|=4;}
        closed=io_wait_fault==0;
        return closed;
    }
};

struct commands_window {
    struct command {uint64_t begin,end,host_commit,host_done; uint32_t graph,kind;};
    struct host {uint64_t pack_begin,pack_end,fifo_begin,fifo_end;};
    ggml_ssd_main_receipt one{};
    std::array<command,command_limit> commands{};
    std::array<host,graph_limit> hosts{};
    size_t used=0, graphs=0, host_count=0;
    bool bad=false,closed=false;
    uint32_t detail_fault=0;
    void push(uint64_t issue,uint64_t finish) noexcept {
        if(bad||closed||graphs>=graph_limit||!ggml_ssd_main_all_complete(&one)||
            one.count>command_limit-used){bad=true;detail_fault|=1;return;}
        const uint32_t id=uint32_t(++graphs);
        for(unsigned k=0;k<one.count;++k){
            const auto &r=one.intervals[k];span o{};
            if(!qualify({issue,finish,r.begin,r.end},1000,&o)){bad=true;detail_fault|=2;return;}
            commands[used++]={o.begin,o.end,issue,finish,id,r.kind};
        }
    }
    void phases(uint64_t a,uint64_t b,uint64_t c,uint64_t d) noexcept {
        if(bad||closed||host_count==graph_limit||!a||b<a||c<b||d<c){bad=true;detail_fault|=4;return;}
        hosts[host_count++]={a,b,c,d};
    }
    bool seal(size_t expected) noexcept {
        if(closed||bad||!used||graphs!=expected||host_count!=expected){detail_fault|=8;return false;}
        if(!expected || commands[used-1].graph!=expected)return false;
        return closed=true;
    }
};

// An admitted pointer is stable for an entire original request. This holder
// must never grow or wrap while a producer still owns a scope.
struct main_window {
    std::array<uint64_t,10> host{};
    struct device_row { uint64_t begin,end; unsigned kind,phase; };
    using native_extent=decltype(ggml_ssd_main_receipt::intervals);
    std::array<device_row,sizeof(native_extent)/sizeof(std::declval<native_extent&>()[0])> commands{};
    size_t used=0;
    bool complete=false, attempted=false;
    void move(const ggml_ssd_main_receipt & received,bool accepted) noexcept {
        if (attempted) { complete=false; return; }
        attempted=true;
        if (!accepted || !ggml_ssd_main_all_complete(&received) ||
                !host[0] || received.count>commands.size()) return;
        for (size_t i=1;i<host.size();++i) if (host[i]<host[i-1]) return;
        for (unsigned i=0;i<received.count;++i) {
            const auto & c=received.intervals[i];
            span p{};
            if (!qualify({host[5],host[7],c.begin,c.end},1000,&p)) return;
            commands[used++]={p.begin,p.end,c.kind,c.phase};
        }
        complete=used>0;
    }
};
// Producer slots stay at fixed addresses. A single first denoise step only:
// pre-adapter(-1), all transformer blocks(0..39), post-adapter+solver(40).
struct same_run_data {
    std::array<main_window,main_scope_count> main{};
    std::array<reads_window,routed_scope_count> io{};
    std::array<commands_window,routed_scope_count> device{};
    // In the full rolling model seam: before owner claim, publication,
    // graph checked, owner retired. Intentionally no intermediate raw dump.
    std::array<std::array<uint64_t,4>,block_count> resident{};
    uint64_t start_ns=0, stop_ns=0;
    // Captures successful real runtime.phase_complete(false), then both
    // regular output tensor gets. No new fences behind these markers.
    std::array<uint64_t,4> terminal{};
    unsigned step=0;
    bool native_drain_verified=false, final_written=false;
    bool rolling_residency=false;
};

// Evidence comes from the adapter's existing checked graph ownership path,
// actual native grouped-read stats, normal phase completion and regular tensor
// gets. Never use deadlines, estimates, or missing receipts as substitutes.
struct full40_drain_evidence {
    uint64_t calls=0, direct_reads=0, direct_bytes=0;
    uint64_t errors=0, fallbacks=0;
    bool request_phase=false, graph_refs_gone=false;
    bool no_speculative_hints=false, outputs_read=false;
};

inline bool seal_after_native_drain(same_run_data & h, const full40_drain_evidence & e) noexcept {
    if (h.native_drain_verified || h.final_written || h.step || !h.start_ns ||
            h.stop_ns<=h.start_ns || e.calls!=routed_scope_count || !e.direct_reads || !e.direct_bytes ||
            e.errors || e.fallbacks || !e.request_phase || !e.graph_refs_gone ||
            !e.no_speculative_hints || !e.outputs_read) return false;
    uint64_t preceding=h.start_ns;
    for(size_t i=0;i<h.main.size();++i) {
        const auto & graph=h.main[i];
        if (!graph.complete || !graph.attempted || !graph.used || graph.host[0]<preceding ||
                graph.host.back()>h.stop_ns) return false;
        preceding=graph.host.back();
    }
    uint64_t roles=0, bytes=0;
    for(size_t i=0;i<h.io.size();++i) {
        const auto & io=h.io[i];
        const auto & device=h.device[i];
        const auto & graph=h.main[size_t(main_scope_slot(routed_first+int(i)))];
        if (!io.closed || !io.roles_closed || io.role_fault || io.io_wait_fault ||
                !device.closed || device.detail_fault || io.custom_enter<graph.host[5] ||
                io.custom_leave>graph.host[7] || io.count>expert_limit || !io.checked ||
                io.checked>issue_limit || io.checked>UINT64_MAX-roles) return false;
        roles+=io.checked;
        for(size_t j=0;j<io.count;++j) {
            for(const auto & role:io.reads[j]) {
                if (role.verified>UINT64_MAX-bytes) return false;
                bytes+=role.verified;
            }
        }
    }
    if (roles!=e.direct_reads || bytes!=e.direct_bytes || h.terminal[0]<preceding ||
            h.terminal[1]<h.terminal[0] || h.terminal[2]<h.terminal[1] ||
            h.terminal[3]<h.terminal[2] || h.terminal[3]!=h.stop_ns) return false;
    if (h.rolling_residency) for(size_t i=0;i<h.resident.size();++i) {
        const auto & stage=h.resident[i];
        const auto & graph=h.main[i+1];
        if (stage[0]<h.main[i].host.back() || stage[1]<stage[0] || stage[1]>graph.host[0] ||
                stage[2]<graph.host.back() || stage[3]<stage[2] ||
                stage[3]>h.main[i+2].host[0] ||
                (i && stage[0]<h.resident[i-1][3])) return false;
    }
    return h.native_drain_verified=true;
}
constexpr size_t recorder_bytes=sizeof(same_run_data);
constexpr size_t admitted_recording_bytes=recorder_bytes+ordinary_telemetry_cap_bytes;
static_assert(main_scope_count==42 && routed_scope_count==36);
static_assert(admitted_recording_bytes<=recorder_cap_bytes);
struct same_run_holder {
    std::unique_ptr<same_run_data> data;
    std::map<std::string, std::string, std::less<>> settings;
    bool fixed_work = false;
    bool warm_control = false;
    bool routed_resident_test_planar = false;

    const char * setting(const char * name) const noexcept {
        const auto entry = settings.find(name);
        return entry == settings.end() ? nullptr : entry->second.c_str();
    }
};
} // namespace ssd::clock_closure
