// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "magi2-routed-ffn.h"
#include <cstring>
#include <stdexcept>

namespace llama_magi2 {
constexpr int64_t resident_full40_w = 3072, resident_full40_h = 1280;
constexpr std::array<int64_t,4> resident_full40_n{29615,28672,500,443};
// Actual retained stock full40 MTL0 per-routed-layer reservations, not estimates.
constexpr uint64_t resident_full40_target_cap = 6247709440ull;
constexpr uint64_t resident_full40_cpu_cap = 744876480ull;
constexpr uint64_t resident_full40_weight_cap = 213382688ull;

struct resident_planar_native_row {
    uint64_t target_bytes=0,cpu_bytes=0,weight_bytes=0;
    unsigned checked_branches=0,matmuls=0,glus=0,cont=0,planes=0,aliases=0;
};

inline void resident_planar_require(bool result, const char *message) {
    if (!result) throw std::runtime_error(message);
}

inline resident_planar_native_row verify_resident_planar_bound(
        const routed_resident_full40_witness & witness, const routed_ffn_weights & weights,
        ggml_cgraph * graph, ggml_backend_sched_t sched, ggml_backend_t target,
        ggml_backend_buffer_type_t buft) {
    auto req=[](bool ok) {resident_planar_require(ok,"wrong original routed resident branch/placement/physical alias");};
    const auto shape=[](const ggml_tensor *t,ggml_type typ,int64_t a,int64_t b,int64_t c=1) {
        return t && t->type==typ && t->ne[0]==a && t->ne[1]==b && t->ne[2]==c && t->ne[3]==1;
    };
    const auto target_storage=[&](const ggml_tensor *n) {
        req(n && n->data && n->buffer && ggml_backend_buffer_get_type(n->buffer)==buft);
    };
    struct subgraph {const ggml_tensor *marker[6]{};size_t count=0;};
    std::array<subgraph,4> graph_ids{};
    auto executable=[&](size_t g,const ggml_tensor *n) {
        req(n && ggml_backend_sched_get_tensor_backend(sched,const_cast<ggml_tensor *>(n))==target &&
                   ggml_backend_supports_op(target,n));
        target_storage(n);
        auto & a=graph_ids[g];req(a.count<std::size(a.marker));
        a.marker[a.count++]=n;
    };
    auto cut=[&](const ggml_tensor *out,int64_t width,int64_t rows,ggml_op op) {
        req(shape(out,GGML_TYPE_BF16,width,rows) && out->op==GGML_OP_CPY);
        req(shape(out->src[0],GGML_TYPE_F32,width,rows) && out->src[0]->op==op);
        return out->src[0];
    };
    resident_planar_native_row result{};
    for(size_t g=0;g<witness.branches.size();++g) {
        const auto &b=witness.branches[g];
        const auto rows=resident_full40_n[g], h=resident_full40_h, w=resident_full40_w;
        const auto * up=cut(b.up_bf16,2*h,rows,GGML_OP_MUL_MAT);
        const auto * glu=cut(b.glu_bf16,h,rows,GGML_OP_GLU);
        const auto * down=cut(b.down_bf16,w,rows,GGML_OP_MUL_MAT);
        req(up->src[0]==b.up_weight && down->src[0]==b.down_weight &&
            up->src[1] && down->src[1] && down->src[1]->op==GGML_OP_CPY && down->src[1]->src[0]==b.glu_bf16 &&
            shape(b.up_weight,GGML_TYPE_BF16,w,2*h) && shape(b.down_weight,GGML_TYPE_BF16,h,w) &&
            ggml_get_glu_op(glu)==GGML_GLU_OP_SWIGLU_OAI);
        if(g==0) {
            req(b.up_weight==weights.shared_up_gate && b.down_weight==weights.shared_down);
        } else {
            req(b.up_weight->view_src==weights.modality_up_gate && b.down_weight->view_src==weights.modality_down &&
                b.up_weight->view_offs==(g-1)*size_t(2*h)*weights.modality_up_gate->nb[1] &&
                b.down_weight->view_offs==(g-1)*size_t(w)*weights.modality_down->nb[1]);
        }
        const auto *a=glu->src[0], *u=glu->src[1];
        req(shape(a,GGML_TYPE_F32,h,rows) && shape(u,GGML_TYPE_F32,h,rows));
        executable(g,up);executable(g,glu);executable(g,down);
        result.checked_branches++;result.matmuls+=2;result.glus++;
        if(witness.planar) {
            const auto *p=a->view_src;
            req(p && p==u->view_src && shape(p,GGML_TYPE_F32,h,2,rows) && p->op==GGML_OP_CPY &&
                !std::strcmp(p->name,resident_planar_cpy) && !std::strcmp(glu->name,resident_planar_glu) &&
                p->src[0] && p->src[0]->op==GGML_OP_PERMUTE && p->src[0]->view_src==b.up_bf16 &&
                ggml_is_contiguous(p) && !p->view_src && a->view_offs==0 && u->view_offs==size_t(h)*sizeof(float) &&
                a->nb[0]==sizeof(float) && u->nb[0]==sizeof(float) &&
                a->nb[1]==size_t(2*h)*sizeof(float) && u->nb[1]==a->nb[1] &&
                a->buffer==p->buffer && u->buffer==p->buffer &&
                a->data==p->data && p->data &&
                u->data==static_cast<const char *>(p->data)+size_t(h)*sizeof(float));
            executable(g,p);result.planes++;result.aliases++;
        } else {
            req(a->op==GGML_OP_RESHAPE && u->op==GGML_OP_RESHAPE && a->src[0] && u->src[0] &&
                a->src[0]!=u->src[0] && a->src[0]->op==GGML_OP_CONT && u->src[0]->op==GGML_OP_CONT);
            executable(g,a->src[0]);executable(g,u->src[0]);result.cont+=2;
        }
    }
    // Only the selected four exact chains, not unrelated attention CONT.
    unsigned actual_cpy_tags=0,actual_glu_tags=0;
    std::array<std::array<int,6>,4> actual{};
    for(int i=0;i<ggml_graph_n_nodes(graph);++i) {
        const auto *n=ggml_graph_node(graph,i);
        actual_cpy_tags+=!std::strcmp(n->name,resident_planar_cpy);
        actual_glu_tags+=!std::strcmp(n->name,resident_planar_glu);
        for(size_t g=0;g<graph_ids.size();++g)
            for(size_t j=0;j<graph_ids[g].count;++j)
                actual[g][j]+=n==graph_ids[g].marker[j];
    }
    req(actual_cpy_tags==result.planes && actual_glu_tags==result.planes);
    for(size_t g=0;g<graph_ids.size();++g)
        for(size_t j=0;j<graph_ids[g].count;++j)
            req(actual[g][j]==1);
    return result;
}
} // namespace llama_magi2
