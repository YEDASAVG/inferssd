// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-ssd/gpu/main-intervals.h"
#include <array>
#include <cstddef>
#include <cstring>

// Anchor-based DAG ownership, not graph-node order timing. No graph mutations,
// backend calls, allocations or input reads. A generated scheduler alias not
// in the original graph belongs to UNKNOWN. All required anchors must be
// unique and have the stated dependency relation; otherwise fail closed.
namespace llama_magi2 {
template <size_t MaxNodes = 4096>
struct main_phase_map {
    static constexpr size_t missing = MaxNodes;
    static_assert(MaxNodes < 65535, "bounded uint16 index");
    static constexpr size_t index_slots = 2*MaxNodes+1;
    std::array<const void *, MaxNodes> nodes{};
    std::array<unsigned char, MaxNodes> owner{};
    std::array<uint16_t, index_slots> index{}; // slot stores original index+1
    size_t count = 0;
    size_t classified = 0;
    bool valid = false;
    unsigned paint_stage = 0, failure_kind = 0, seen_hits = 0, demanded_hits = 0;
    size_t bad_parent = 0, bad_child = 0;

    size_t hash(const void * p) const noexcept {
        const uintptr_t u=reinterpret_cast<uintptr_t>(p);
        return size_t((u>>4)^(u>>16))%index_slots;
    }
    size_t find(const void * p) const noexcept {
        if (!p) { return missing; }
        size_t slot=hash(p);
        for (size_t i=0;i<index_slots;++i,slot=(slot+1)%index_slots) {
            if (!index[slot]) { return missing; }
            const size_t at=index[slot]-1;
            if (nodes[at]==p) { return at; }
        }
        return missing;
    }
    bool insert(const void * p) noexcept {
        if (!p || find(p)!=missing || count>=MaxNodes) { return false; }
        size_t slot=hash(p);
        for (size_t i=0;i<index_slots;++i,slot=(slot+1)%index_slots) {
            if (!index[slot]) {
                nodes[count]=p; index[slot]=uint16_t(++count); return true;
            }
        }
        return false;
    }
    unsigned lookup(const void * p) const noexcept {
        const size_t i = valid ? find(p) : missing;
        if (i == missing) { return GGML_SSD_PHASE_UNKNOWN; }
        const unsigned v = owner[i];
        // Zero or several actual dependency regions is unassigned.
        return v && !(v & (v - 1)) ? v : GGML_SSD_PHASE_UNKNOWN;
    }
    static unsigned lookup_void(const void * self, const void * p) noexcept {
        return static_cast<const main_phase_map *>(self)->lookup(p);
    }

    // Roots in the constructed original graph, boundary stops excluded. Hit
    // bits correspond to stops[0..nstop). Any non-topological edge between
    // original graph nodes invalidates attribution. External leaves are
    // deliberately not assigned. No propagation across boundaries or aliases.
    template<class Graph>
    bool paint(const Graph & graph, size_t root, const size_t * stops, size_t nstop,
               unsigned role, unsigned required_hits) noexcept {
        ++paint_stage; seen_hits=0; demanded_hits=required_hits;
        if (root == missing || root >= count || nstop > 8) { failure_kind=1; return false; }
        std::array<unsigned char, MaxNodes> reached{};
        reached[root] = 1;
        unsigned hits = 0;
        for (size_t p = count; p-- > 0;) {
            if (!reached[p]) { continue; }
            bool stopped = false;
            for (size_t j = 0; j < nstop; ++j) {
                if (p == stops[j]) { hits |= 1u << j; stopped = true; }
            }
            if (stopped) { continue; }
            owner[p] |= static_cast<unsigned char>(role);
            for (size_t j = 0; j < graph.max_sources(); ++j) {
                const void * src = graph.source(nodes[p], j);
                const size_t q = find(src);
                if (q == missing) { continue; }
                // ggml_cast creates GGML_OP_CPY with src[1]==result.
                // This is destination metadata, not a data dependency.
                if (q==p && graph.is_self_copy_edge(nodes[p],j)) { continue; }
                if (q >= p) { failure_kind=2; bad_parent=p;bad_child=q;return false; }
                reached[q] = 1;
            }
        }
        seen_hits=hits; if ((hits & required_hits)!=required_hits) { failure_kind=3;return false; } return true;
    }

    template<class Graph>
    bool build(const Graph & graph) noexcept {
        valid = false; classified = 0; count = 0; paint_stage=0;failure_kind=0;seen_hits=demanded_hits=0; owner.fill(0); index.fill(0);
        const size_t n = graph.size();
        if (!n || n > MaxNodes) { return false; }
        for (size_t i = 0; i < n; ++i) {
            const auto * p = graph.node(i);
            if (!insert(p)) { return false; }
        }
        // The legacy model anchors are exact, not generated '(view)'/'(copy)' names.
        constexpr const char * names[] = {
            "magi2.phase.mhc_attention_input", "magi2.phase.qkv",
            "magi2.phase.flash.0", "magi2.phase.flash.1",
            "magi2.phase.attention_output", "magi2.phase.mhc_attention_residual",
            "magi2.phase.mhc_mlp_input", "magi2.phase.mlp_output",
            "magi2.phase.mhc_mlp_residual"};
        size_t a[9];
        for (size_t k=0;k<9;++k) {
            a[k]=missing;
            for (size_t i=0;i<count;++i) {
                const char * s=graph.name(nodes[i]);
                if (s && std::strcmp(s,names[k])==0) {
                    if (a[k]!=missing) { return false; }
                    a[k]=i;
                }
            }
            if (a[k]==missing) { return false; }
        }
        if (!graph.is_flash(nodes[a[2]]) || !graph.is_flash(nodes[a[3]])) { return false; }
        size_t flash_count=0;
        for (size_t i=0;i<count;++i) { if (graph.is_flash(nodes[i])) { ++flash_count; } }
        if (flash_count!=2) { return false; }

        // Anchor bounds: attention QKV path vs Flash path vs gated projection
        // tail, and mHC and FFN. The tail includes gate/epilogue and output
        // projection; never call this a pure output-projection kernel.
        const size_t qkv_stop[]={a[0]};
        const size_t flash_stop[]={a[1],a[0]};
        const size_t tail_stop[]={a[2],a[3],a[1],a[0]};
        const size_t attn_mhc_stop[]={a[4],a[0]};
        const size_t mlp_mhc_stop[]={a[5]};
        const size_t ffn_stop[]={a[6]};
        const size_t residual_stop[]={a[7],a[6],a[5]};
        if (!paint(graph,a[0],nullptr,0,GGML_SSD_PHASE_MHC,0) ||
            !paint(graph,a[1],qkv_stop,1,GGML_SSD_PHASE_QKV,1) ||
            !paint(graph,a[2],flash_stop,2,GGML_SSD_PHASE_FLASH_PATH,1) ||
            !paint(graph,a[3],flash_stop,2,GGML_SSD_PHASE_FLASH_PATH,1) ||
            !paint(graph,a[4],tail_stop,4,GGML_SSD_PHASE_PROJECTION_TAIL,3) ||
            !paint(graph,a[5],attn_mhc_stop,2,GGML_SSD_PHASE_MHC,1) ||
            !paint(graph,a[6],mlp_mhc_stop,1,GGML_SSD_PHASE_MHC,1) ||
            !paint(graph,a[7],ffn_stop,1,GGML_SSD_PHASE_FFN,1) ||
            !paint(graph,a[8],residual_stop,3,GGML_SSD_PHASE_MHC,1)) { return false; }
        valid = true;
        for (size_t i=0;i<count;++i) { if (lookup(nodes[i])!=GGML_SSD_PHASE_UNKNOWN) { ++classified; } }
        return true;
    }
};

} // namespace llama_magi2
