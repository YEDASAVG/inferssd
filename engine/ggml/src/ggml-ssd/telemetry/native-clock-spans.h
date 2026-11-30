// Private one-writer-per-native-owner diagnostic structure. No backend call or fence.
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
namespace ssd::clock_closure {
enum class kind : uint8_t { plan, stage, ssd_issue, ssd_cqe, ssd_credit, cpu_pack, gpu_cmd, cpu_compute, fifo_reduce, ack };
struct span {
    uint64_t begin, end, event_id;
    uint32_t layer, queue_key;
    kind type;
};
template<size_t N> struct lane {
    std::array<span,N> data{};
    size_t used=0;
    bool bad=false, sealed=false;
    // Caller owns one lane and appends only at pre-existing checked completion.
    // Consumer reads only after join/seal; no mutex, spin-wait, or silent wrap.
    bool add(span x) noexcept {
        if (bad || sealed || used==N || !x.begin || x.end<=x.begin ||
                !x.event_id || x.layer>39 || !x.queue_key ||
                (used && x.event_id<=data[used-1].event_id)) {
            bad=true;return false;
        }
        data[used++]=x;
        return true;
    }
    bool finish(size_t expected) noexcept {
        if (sealed || used!=expected) {bad=true;}
        sealed=true;
        return !bad;
    }
};
struct command_hull {
    uint64_t host_before_commit;
    uint64_t host_after_existing_completion;
    double metal_start_seconds;
    double metal_end_seconds;
};
inline bool to_host_ns(double seconds, uint64_t *out) noexcept {
    if (!out || !std::isfinite(seconds) || !(seconds>0) || seconds>9.0e9) return false;
    const auto v=std::llround(seconds*1e9);
    if (v<=0) return false;
    *out=static_cast<uint64_t>(v);
    return true;
}
// Even though Apple calls GPUStart/EndTime host seconds, do not accept a
// different clock origin or unresolved status. Validate per actual command
// against same process/same device Mach-host commit/completion witnesses.
inline bool qualify(const command_hull &h, uint64_t tolerance_ns, span *out) noexcept {
    if (!out || !h.host_before_commit || h.host_after_existing_completion<=h.host_before_commit ||
         tolerance_ns>1000 || h.host_after_existing_completion>std::numeric_limits<uint64_t>::max()-tolerance_ns) return false;
    uint64_t a=0,b=0;
    if (!to_host_ns(h.metal_start_seconds,&a) || !to_host_ns(h.metal_end_seconds,&b) ||
        a>=b || a>h.host_after_existing_completion || b>h.host_after_existing_completion+tolerance_ns ||
        (a<h.host_before_commit && h.host_before_commit-a>tolerance_ns)) return false;
    out->begin=a;out->end=b;return true;
}
} // namespace ssd::clock_closure
