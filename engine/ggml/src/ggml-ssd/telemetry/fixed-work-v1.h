// Private exact diagnostic, never production timing attribution.
#pragma once
#include "../place/layer-plan.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cmath>
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif
namespace ssd::clock_closure::fixed_work {
inline bool fixed_prefix_group(size_t ring, uint32_t first_ordinal, uint32_t candidate_ordinal,
        size_t work_rows,size_t next_rows,size_t max_rows) noexcept {
    return ring>=2 && first_ordinal && candidate_ordinal>first_ordinal &&
        uint64_t(candidate_ordinal)-first_ordinal<ring && work_rows && next_rows &&
        work_rows<=max_rows && next_rows<=max_rows-work_rows;
}
inline bool original_in_place_scope(bool streaming, int tokens, int nslots, double route_bytes,
        size_t ring, size_t requests, uint64_t hits, uint64_t resident,
        bool prefill_can_place, bool inplace, bool inplace_only) noexcept {
    // Native graph-lane v10 sets all transport fields to zero. Its input rows
    // are ordinary host inspection, not a per-route H2D transport receipt.
    return streaming && tokens==355380 && nslots==6 && route_bytes==0 &&
        ring==8 && requests && !hits && !resident && prefill_can_place && inplace && inplace_only;
}
struct sha256 {
#if defined(__APPLE__)
    CC_SHA256_CTX ctx{};
    sha256() { if (!CC_SHA256_Init(&ctx)) throw std::runtime_error("fixed-work digest initialization"); }
    void write(const void *p,size_t bytes) {
        if (bytes && !p) throw std::runtime_error("fixed work digest missing bytes");
        auto b=static_cast<const char *>(p);
        while(bytes) {
            const auto z=CC_LONG(std::min(bytes,size_t(1u<<30)));
            if (!CC_SHA256_Update(&ctx,b,z)) throw std::runtime_error("fixed-work digest update failed");
            b+=z; bytes-=z;
        }
    }
    template<typename T> void scalar(T x) { write(&x,sizeof(x)); }
    std::array<uint8_t,32> finish() {
        std::array<uint8_t,32> r{};
        if (!CC_SHA256_Final(r.data(),&ctx)) throw std::runtime_error("fixed-work digest finish failed");
        return r;
    }
#else
    sha256() = delete;
#endif
};
inline std::string hex(const std::array<uint8_t,32> &d) {
    std::string out; out.reserve(64);
    auto chars="0123456789abcdef";
    for (auto a:d) {out+=chars[a>>4];out+=chars[a&15];}
    return out;
}
#if defined(__APPLE__)
inline auto initial_placement_hash(const ssd_place_table & t) {
    sha256 h;
    auto rate=[&](double p) {
        if (!std::isfinite(p)) throw std::runtime_error("nonfinite native fixed-work first cold placement table");
        h.scalar(p);
    };
    const auto line=[&](const ssd_place_line &p) {rate(p.call_us);rate(p.expert_us);rate(p.route_us);};
    for(double r:{t.cpu_one_us,t.cpu_fixed_us,t.cpu_route_us,t.cpu_early,t.cpu_moved,
        t.overhead_fixed_us,t.token_us,t.route_us,t.locked_us_per_mb,t.pageable_us_per_mb,t.link_busy_us,
        t.drive_fixed_us,t.drive_us_per_mb}) rate(r);
    line(t.vector.device);line(t.vector.moved);line(t.batched.device);line(t.batched.moved);
    h.scalar(uint32_t(t.vector_tokens));h.scalar(uint8_t(t.in_place));h.scalar(uint8_t(t.in_place_only));
    return h.finish();
}
#endif
}
