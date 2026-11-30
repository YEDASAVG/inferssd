// Consumes only a verified native table field block, not a route or replay scheduler.
// No IO, GPU call, allocation, or externally controllable fixture entry.
#pragma once
#include "ggml-ssd/telemetry/placement-capture-v1.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warm_native_placement {
using ssd::clock_closure::native_place_capture::table_image;
using ssd::clock_closure::native_place_capture::image;
constexpr size_t bytes=205;
inline uint64_t little(const uint8_t *p,size_t n) noexcept {
    uint64_t r=0;
    for(size_t k=0;k<n;++k) r|=uint64_t(p[k])<<(8*k);
    return r;
}
inline bool decode_registered_in_place_table(const uint8_t *p,size_t count,ssd_place_table & result) noexcept {
    if (!p || count!=bytes) return false;
    const uint64_t vector=little(p+200,4);
    if (!vector || vector>INT32_MAX || p[204]!=3) return false;
    ssd_place_table t;
    const std::array<double *,25> field={
        &t.cpu_one_us,&t.cpu_fixed_us,&t.cpu_route_us,&t.cpu_early,&t.cpu_moved,
        &t.vector.device.call_us,&t.vector.device.expert_us,&t.vector.device.route_us,
        &t.vector.moved.call_us,&t.vector.moved.expert_us,&t.vector.moved.route_us,
        &t.batched.device.call_us,&t.batched.device.expert_us,&t.batched.device.route_us,
        &t.batched.moved.call_us,&t.batched.moved.expert_us,&t.batched.moved.route_us,
        &t.overhead_fixed_us,&t.token_us,&t.route_us,&t.locked_us_per_mb,&t.pageable_us_per_mb,
        &t.link_busy_us,&t.drive_fixed_us,&t.drive_us_per_mb};
    std::array<uint64_t,25> raw{};
    for(size_t i=0;i<field.size();++i) {
        raw[i]=little(p+8*i,8);
        std::memcpy(field[i],&raw[i],sizeof(raw[i]));
        if (!std::isfinite(*field[i]) || *field[i]<0.0) return false;
    }
    if (t.cpu_early>1.0 || t.cpu_moved<1.0 || vector>=355380 || t.route_us!=0.0) return false;
    t.vector_tokens=int(vector); t.in_place=true;t.in_place_only=true;
    const auto compare=image(t);
    if (compare.ieee64!=raw || compare.vector_tokens!=int(vector) || compare.flags!=3) return false;
    result=t;return true;
}
} // namespace warm_native_placement
