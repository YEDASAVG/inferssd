// SPDX-License-Identifier: Apache-2.0
// Bounded, passive placement observation for one original strict W2 request.
#pragma once
#include "../place/layer-plan.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ssd::clock_closure::native_place_capture {
constexpr size_t max_experts=3072, max_routed=36;
constexpr const char * variable="INFERSSD_TEST_WAVE2_FULL40_PLACE_CAPTURE";
constexpr int original_tokens=355380, original_slots=6;
constexpr size_t original_ring=8;
static_assert(sizeof(double)==sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
inline uint64_t bits(const double & x) noexcept {
    uint64_t b=0;
    std::memcpy(&b,&x,sizeof b);
    return b;
}
struct table_image {
    std::array<uint64_t,25> ieee64{};
    int32_t vector_tokens=0;
    uint8_t flags=0; // bit0 in_place, bit1 in_place_only
};
inline table_image image(const ssd_place_table & t) noexcept {
    return {{bits(t.cpu_one_us),bits(t.cpu_fixed_us),bits(t.cpu_route_us),bits(t.cpu_early),bits(t.cpu_moved),
        bits(t.vector.device.call_us),bits(t.vector.device.expert_us),bits(t.vector.device.route_us),
        bits(t.vector.moved.call_us),bits(t.vector.moved.expert_us),bits(t.vector.moved.route_us),
        bits(t.batched.device.call_us),bits(t.batched.device.expert_us),bits(t.batched.device.route_us),
        bits(t.batched.moved.call_us),bits(t.batched.moved.expert_us),bits(t.batched.moved.route_us),
        bits(t.overhead_fixed_us),bits(t.token_us),bits(t.route_us),bits(t.locked_us_per_mb),
        bits(t.pageable_us_per_mb),bits(t.link_busy_us),bits(t.drive_fixed_us),bits(t.drive_us_per_mb)},
        t.vector_tokens,uint8_t(unsigned(t.in_place)|(unsigned(t.in_place_only)<<1))};
}
enum expert_flags : uint8_t {
    source_resident=1, source_ram=2, source_leased=4, item_resident=8, item_read=16,
    item_locked=32, item_movable=64, item_needs_slot=128
};
struct item_image {
    uint64_t bytes=0, mb=0, mb_early=0; // latter two raw exact binary64
    uint32_t routes=0;                  // policy and item route count agree
    uint16_t id=0;
    uint8_t flags=0, selection=0;      // flags above, selected source 0 none, 1 RAM, 2 SSD
};
static_assert(sizeof(item_image)==32);
struct layer {
    std::array<table_image,3> tables{};
    std::array<item_image,max_experts> items{};
    std::array<uint16_t,max_experts> selected{}, issue_plan{};
    uint64_t route_transport_bytes=0;
    uint32_t ntokens=0,nslots=0,staging_limit=0,ring=0,candidates=0;
    size_t count=0, selected_count=0, issue_count=0, table_calls=0;
    bool faulted=false;
    template<class Input,class Selection>
    void observe(const Input & in,const Selection & choice,uint64_t candidate_count,int slots,double transport) noexcept {
        const size_t n=in.experts.size();
        if (faulted || table_calls || count || !n || n>max_experts || in.routes.size()!=n || in.items.size()!=n ||
                choice.chosen.size()>n || candidate_count!=n || in.ntokens!=original_tokens || slots!=original_slots ||
                in.ring_slots!=original_ring || in.ssd_staging_limit!=n || bits(transport)!=0 ||
                !in.table.in_place || !in.table.in_place_only) { faulted=true;return; }
        tables[table_calls++]=image(in.table);
        ntokens=uint32_t(in.ntokens);nslots=uint32_t(slots);staging_limit=uint32_t(in.ssd_staging_limit);
        ring=uint32_t(in.ring_slots);candidates=uint32_t(candidate_count);route_transport_bytes=bits(transport);
        count=n;
        for(size_t j=0;j<count;++j) {
            const auto & p=in.experts[j];
            const auto & v=in.items[j];
            // Strict original path: one complete direct triple per source.
            // place_items never fills pending_mb; verify actual +0 bit, not
            // numeric equality, and preserve exact remaining FP inputs.
            if (p.id<0 || p.id>=int(max_experts) || p.resident || p.ram || p.leased ||
                    in.routes[j]!=v.routes || v.routes<=0 || v.routes>in.ntokens ||
                    v.resident || !v.read || !v.movable || v.needs_slot ||
                    bits(v.pending_mb)!=0 || !p.bytes) { faulted=true;return; }
            const uint8_t f=uint8_t((p.resident?source_resident:0u)|(p.ram?source_ram:0u)|
                (p.leased?source_leased:0u)|(v.resident?item_resident:0u)|(v.read?item_read:0u)|
                (v.locked?item_locked:0u)|(v.movable?item_movable:0u)|(v.needs_slot?item_needs_slot:0u));
            items[j]={p.bytes,bits(v.mb),bits(v.mb_early),uint32_t(v.routes),uint16_t(p.id),f,0};
        }
        for (const auto & x:choice.chosen) {
            if (x.index>=count || x.source!=1 || items[x.index].selection) { faulted=true;return; }
            selected[selected_count++]=uint16_t(x.index);
            items[x.index].selection=2; // chosen from actual SSD, native source enum 1
        }
    }
    template<class Order> void issue(const Order & order) noexcept {
        if (faulted || table_calls!=1 || issue_count || order.size()!=count) { faulted=true;return; }
        for (const auto & i:order) {
            if (i>=count) { faulted=true;return; }
            issue_plan[issue_count++]=uint16_t(i);
        }
    }
    void feedback(const ssd_place_table & t) noexcept {
        if (faulted || table_calls<1 || table_calls>=tables.size() || issue_count!=count) { faulted=true;return; }
        tables[table_calls++]=image(t);
    }
    template<class ReadReceipt> bool valid(const ReadReceipt & io) const noexcept {
        if (faulted || !count || count!=io.count || issue_count!=count || table_calls!=tables.size() ||
                !io.closed || !io.roles_closed || io.checked!=3*count || selected_count!=io.gpu_count) return false;
        uint64_t prior_release=0;
        for (size_t j=0;j<selected_count;++j) {
            const size_t i=selected[j];
            if (i>=count || !io.gpu[i].set || !io.gpu[i].begin || io.gpu[i].begin<prior_release ||
                    io.gpu[i].end<io.gpu[i].begin) return false;
            prior_release=io.gpu[i].end;
        }
        uint32_t prior=0;
        for(size_t j=0;j<count;++j) {
            const size_t i=issue_plan[j];
            if (i>=count || int(items[i].id)!=io.source_ids[i] || io.gpu[i].set!=(items[i].selection==2) ||
                    io.cpu[i].set==io.gpu[i].set) return false;
            const auto & q=io.reads[i];
            // Logical request order independently matches physical role-0
            // issuance and live modulo slot, even for a role-major submit.
            if (q[0].issue_order<=prior || q[1].issue_order<=q[0].issue_order ||
                    q[2].issue_order<=q[1].issue_order) return false;
            prior=q[0].issue_order;
            uint64_t n=0;
            for (const auto & r:q) {
                if (r.slot!=j%ring || !r.verified || r.asked>UINT64_MAX-n) return false;
                n+=r.asked;
            }
            if (n!=items[i].bytes) return false;
        }
        return true;
    }
};
struct request { std::array<layer,max_routed> layers{}; };
} // namespace ssd::clock_closure::native_place_capture
