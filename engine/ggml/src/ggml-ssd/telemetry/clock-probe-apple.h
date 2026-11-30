// Held, test-only: opt-in per runtime, no environment and no extra fence.
#pragma once
#include "../gpu/main-intervals.h"
#include "native-clock-spans.h"
#include <array>
#if defined(__APPLE__)
#include <mach/mach_time.h>
#endif
namespace ssd::clock_closure {
inline uint64_t host_now_ns() noexcept {
#if defined(__APPLE__)
    static const auto timebase=[] {
        mach_timebase_info_data_t ratio{};
        if (mach_timebase_info(&ratio)!=KERN_SUCCESS) ratio.denom=0;
        return ratio;
    }();
    if (!timebase.denom) return 0;
    const auto x=__uint128_t(mach_absolute_time())*timebase.numer/timebase.denom;
    return x<=UINT64_MAX?static_cast<uint64_t>(x):0;
#else
    return 0;
#endif
}
// One producer, immutable after worker drain. Intentionally limited to the
// tiny diagnostic; a larger whole-step recorder needs lossless chunk drain.
struct metal_probe {
    struct completed {
        span device;
        uint64_t host_commit,host_checked_complete;
        unsigned command_kind;
    };
    ggml_ssd_main_receipt scratch{};
    std::array<completed,8> receipts{};
    std::array<std::array<uint64_t,4>,8> host_phases{};
    size_t count=0, graphs=0, host_count=0;
    bool bad=false;
    void reset() noexcept { scratch={}; count=graphs=host_count=0; bad=false; }
    void phases(uint64_t pack,uint64_t packed,uint64_t merge,uint64_t merged) noexcept {
        if(bad || host_count==host_phases.size() || !(pack && pack<=packed && packed<=merge && merge<=merged)){
            bad=true;return;
        }
        host_phases[host_count++]={pack,packed,merge,merged};
    }
    void collect(uint32_t layer, uint64_t c, uint64_t f, uint32_t q) noexcept {
        ++graphs;
        if(bad || !ggml_ssd_main_all_complete(&scratch) ||
           !q || !scratch.count || scratch.count>receipts.size()-count) { bad=true; return; }
        for (unsigned k=0;k<scratch.count;++k) {
            const auto &r=scratch.intervals[k];
            completed item{{0,0,count+1,layer,q,kind::gpu_cmd},c,f,r.kind};
            if (!qualify({c,f,r.begin,r.end},1000,&item.device)) { bad=true; return; }
            receipts[count++]=item;
        }
    }
};

// Exact tiny prototype only: IO thread owns role records, CPU caller/GPU
// worker write separate ACK banks. Readers consume only after both drain.
struct two_expert_reads {
    struct role {
        uint64_t submit_begin=0, submit_return=0, cqe_checked=0, offset=0, asked=0, completed=0;
        uint32_t ring_slot=0;
        size_t sequence=0;
    };
    struct completion {uint64_t begin=0,end=0; bool set=false;};
    std::array<std::array<role,3>,2> record{};
    std::array<completion,2> cpu_ack{}, gpu_ack{};
    size_t issue_sequence=0;
    bool bad_io=false, bad_cpu=false, bad_gpu=false;
    void queued(size_t req, unsigned r, size_t slot, uint64_t off, uint64_t nbytes) noexcept {
        if (req>=2 || r>=3 || slot>UINT32_MAX || !nbytes || record[req][r].sequence || issue_sequence>=6) {
            bad_io=true;return;
        }
        auto &x=record[req][r];x.offset=off;x.asked=nbytes;x.ring_slot=uint32_t(slot);x.sequence=++issue_sequence;
    }
    void submitted(size_t req, uint64_t a, uint64_t b) noexcept {
        if (req>=2 || !a || b<a) {bad_io=true;return;}
        for(auto &x:record[req]){
            if (!x.sequence || x.submit_begin) {bad_io=true;continue;}
            x.submit_begin=a;x.submit_return=b;
        }
    }
    void cqe(size_t req, unsigned r, uint64_t nbytes, uint64_t t) noexcept {
        if (req>=2 || r>=3 || !nbytes) {bad_io=true;return;}
        auto &x=record[req][r];
        if (!x.submit_begin || x.cqe_checked || t<x.submit_return || nbytes>x.asked) {bad_io=true;return;}
        x.cqe_checked=t;x.completed=nbytes;
    }
    void ack(size_t req,bool gpu,uint64_t start,uint64_t end) noexcept {
        auto &bad=gpu?bad_gpu:bad_cpu;
        auto &bank=gpu?gpu_ack:cpu_ack;
        if(req>=2 || !start || end<start || bank[req].set) {bad=true;return;}
        bank[req]={start,end,true};
    }
    bool sealed() const noexcept {
        if(bad_cpu || bad_gpu || bad_io || issue_sequence!=6) return false;
        for(size_t i=0;i<2;++i){
            if(cpu_ack[i].set==gpu_ack[i].set) return false;
            const auto &a=cpu_ack[i].set?cpu_ack[i]:gpu_ack[i];
            for(const auto &x:record[i]) if(!x.completed || x.cqe_checked>a.begin) return false;
        }
        return cpu_ack[0].set!=cpu_ack[1].set;
    }
};
} // namespace ssd::clock_closure
