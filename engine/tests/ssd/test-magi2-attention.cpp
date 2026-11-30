#include "../../src/models/magi2-attention.h"
#include "../../src/models/magi2-dense.h"
#include "../../src/models/magi2-mhc.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace {

ggml_backend_t selected_backend = nullptr;

bool compute_native(ggml_context * ctx, ggml_cgraph * graph, std::initializer_list<ggml_tensor *> outputs) {
    if (!selected_backend) {
        return ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS;
    }
    const auto device = ggml_backend_get_device(selected_backend);
    const int count = ggml_graph_n_nodes(graph);
    for (int i = 0; i < count; ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (!ggml_backend_dev_supports_op(device, node)) {
            std::fprintf(stderr, "%s lacks required op %s at native graph node %d (no fallback)\n",
                    ggml_backend_dev_name(device), ggml_op_desc(node), i);
            return false;
        }
    }

    // The fixture's initial buffers come from a standard CPU GGML context.
    // Register its memory as host before stock graph_copy transfers the graph.
    auto * host = ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
    if (!host) {
        return false;
    }
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = host;
    }
    auto copy = ggml_backend_graph_copy(selected_backend, graph);
    bool ok = copy.graph != nullptr;
    for (int i = 0; ok && i < count; ++i) {
        auto * original = ggml_graph_node(graph, i);
        auto * cloned = ggml_graph_node(copy.graph, i);
        if (original->op == GGML_OP_CPY && original->src[1] == original && cloned->src[1] != cloned) {
            std::fprintf(stderr, "graph clone lost cast destination at node %d\n", i);
            ok = false;
        }
    }
    if (ok) {
        ok = ggml_backend_graph_compute(selected_backend, copy.graph) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        for (auto * out : outputs) {
            bool found = false;
            for (int i = 0; i < count; ++i) {
                if (out == ggml_graph_node(graph, i)) {
                    ggml_backend_tensor_get(ggml_graph_node(copy.graph, i), out->data, 0, ggml_nbytes(out));
                    found = true;
                    break;
                }
            }
            ok = ok && found;
        }
    }
    if (copy.graph) {
        ggml_backend_graph_copy_free(copy);
    }
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = nullptr;
    }
    ggml_backend_buffer_free(host);
    return ok;
}
constexpr int D = 128, H = 24, N = 7, F = (D/8)*3;
constexpr std::array<int64_t, 3> bounds{0, 3, N};
using rows = std::vector<float>;

float bf(float x) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x));
}

size_t idx(int i, int h, int r) {
    return static_cast<size_t>(i + D*(h + H*r));
}

float rotate(const float * v, int r, int i, const rows & s, const rows & c) {
    if (i >= 2*F) {
        return v[i];
    }
    const int j = i%F;
    return v[i]*c[r*F+j] + (i < F ? -v[i+F] : v[i-F])*s[r*F+j];
}

bool check() {
    auto * ctx = ggml_init({32u << 20, nullptr, false});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, N);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, N);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, N);
    auto * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, N);
    auto * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    auto * sin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, N);
    auto * cos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, N);
    std::array<float, N*9> xyz{};
    for (int r = 0; r < N; ++r) {
        const std::array<float, 9> pos{float(r)*0.5f-0.25f, float(r % 3), 0.0f,
                4.0f, 3.0f, 1.0f, 4.0f, 5.0f, 1.0f};
        for (size_t a = 0; a < pos.size(); ++a) {
            xyz[r*9+a] = pos[a];
        }
    }
    auto * s = ggml_get_data_f32(sin);
    auto * c = ggml_get_data_f32(cos);
    if (!llama_magi2_prepare_rotary(D, N, xyz.data(), s, c)) {
        return false;
    }
    rows rs(F*N), rc(F*N), rq(H*N*D), rk(H*N*D), rv(H*N*D);
    for (int r = 0; r < N; ++r) {
        const double phase[] = {double(r)*0.5-0.25, double(r%3)*2.0-2.0, 0.0};
        for (int j = 0; j < F; ++j) {
            const double a = phase[j/(D/8)] * std::pow(10000.0, -double(j%(D/8))/(D/8));
            rs[r*F+j] = std::sin(a);
            rc[r*F+j] = std::cos(a);
            if (std::abs(s[r*F+j]-rs[r*F+j]) > 2e-6f || std::abs(c[r*F+j]-rc[r*F+j]) > 2e-6f) {
                return false;
            }
        }
    }
    auto * qf = ggml_get_data_f32(q);
    auto * kf = ggml_get_data_f32(k);
    auto * vf = ggml_get_data_f32(v);
    auto * gf = ggml_get_data_f32(gate);
    auto * sf = ggml_get_data_f32(sinks);
    for (int h = 0; h < H; ++h) {
        sf[h] = (h%3 == 0) ? 2.0f : -1.25f;
        for (int r = 0; r < N; ++r) {
            gf[h+H*r] = float((r + 2*h)%11 - 5)*0.25f;
            for (int j = 0; j < D; ++j) {
                const size_t ix = idx(j, h, r);
                qf[ix] = float((j + 7*h + 11*r)%37 - 18)/19.0f;
                kf[ix] = float((5*j + 3*h + 7*r)%43 - 21)/23.0f;
                vf[ix] = (r < bounds[1] ? -2.0f : 2.0f) + float((j + 3*h + r)%19)/16.0f;
                rv[ix] = bf(vf[ix]);
            }
            for (int j = 0; j < D; ++j) {
                const size_t ix = idx(j, h, r);
                rq[ix] = bf(rotate(qf + idx(0,h,r), r, j, rs, rc));
                rk[ix] = bf(rotate(kf + idx(0,h,r), r, j, rs, rc));
            }
        }
    }
    const std::array<int64_t, 3> invalid{0, 0, N};
    if (llama_magi2_build_attention(ctx, q, k, v, gate, sinks, sin, cos, invalid.data(), 2)) {
        return false;
    }
    auto * out = llama_magi2_build_attention(ctx, q, k, v, gate, sinks, sin, cos, bounds.data(), 2);
    if (!out || out->type != GGML_TYPE_BF16 || out->ne[0] != D*H || out->ne[1] != N) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (!compute_native(ctx, graph, {out})) {
        return false;
    }
    const auto * result = static_cast<const ggml_bf16_t *>(out->data);
    float max_abs = 0.0f;
    for (int r = 0; r < N; ++r) {
        const int sample = r < bounds[1] ? 0 : 1;
        for (int h = 0; h < H; ++h) {
            double norm = std::exp(double(sf[h]));
            std::array<double, N> exp_logits{};
            for (int a = bounds[sample]; a < bounds[sample+1]; ++a) {
                double sum = 0;
                for (int j = 0; j < D; ++j) {
                    sum += double(rq[idx(j,h,r)])*rk[idx(j,h,a)];
                }
                exp_logits[a] = std::exp(sum/std::sqrt(double(D)));
                norm += exp_logits[a];
            }
            const float g = bf(1.0f/(1.0f + std::exp(-gf[h+H*r])));
            for (int j = 0; j < D; ++j) {
                double sum = 0.0;
                for (int a = bounds[sample]; a < bounds[sample+1]; ++a) {
                    sum += exp_logits[a]*rv[idx(j,h,a)];
                }
                const float ref = bf(bf(float(sum/norm))*g);
                const float got = ggml_bf16_to_fp32(result[idx(j,h,r)]);
                const float err = std::abs(got-ref);
                if (!std::isfinite(got) || err > 0.02f) {
                    std::fprintf(stderr, "attention mismatch at (%d,%d,%d) got %g expected %g\n", j, h, r, got, ref);
                    return false;
                }
                if (err > max_abs) {
                    max_abs = err;
                }
            }
        }
    }
    std::printf("magi2 native attention: 24x128 two packed samples, max_abs %.8g\n", max_abs);
    ggml_free(ctx);
    return true;
}

bool check_dense() {
    constexpr int d=128, rows=5, f=d/2, m=3, rope=(d/8)*3;
    const std::array<int32_t, rows> modality{2, 0, 1, 0, 3};
    std::array<int32_t, rows> g2o{}, o2g{};
    llama_magi2_row_order order;
    if (!llama_magi2_prepare_row_order(rows, modality.data(), g2o.data(), o2g.data(), order.counts) ||
            order.counts != std::array<int64_t,3>{2,1,2} || g2o != std::array<int32_t,rows>{1,3,2,0,4}) {
        return false;
    }

    auto * ctx = ggml_init({16u << 20, nullptr, false});
    auto tensor = [&](ggml_type type, int a, int b) { return ggml_new_tensor_2d(ctx, type, a,b); };
    auto data = [](ggml_tensor * t) { return ggml_get_data_f32(t); };
    auto set_bf = [](ggml_tensor * t, int i, float x) {
        static_cast<ggml_bf16_t *>(t->data)[i] = ggml_fp32_to_bf16(x);
    };
    auto zero_bf = [&](ggml_tensor * t) {
        for (int64_t i=0; i<ggml_nelements(t); ++i) {
            set_bf(t, i, 0.0f);
        }
    };
    auto * x = tensor(GGML_TYPE_F32, d, rows);
    order.grouped_to_original = tensor(GGML_TYPE_I32, rows, 1);
    order.original_to_grouped = tensor(GGML_TYPE_I32, rows, 1);
    for (int r=0; r<rows; ++r) {
        static_cast<int32_t *>(order.grouped_to_original->data)[r] = g2o[r];
        static_cast<int32_t *>(order.original_to_grouped->data)[r] = o2g[r];
        for (int j=0; j<d; ++j) {
            data(x)[r*d+j] = float((j*5 + g2o[r]*3)%13 - 6)*0.25f;
        }
    }
    llama_magi2_attention_weights a;
    a.modalities = m;
    a.pre_norm = tensor(GGML_TYPE_F32, m*d,1);
    a.q_norm = tensor(GGML_TYPE_F32,m*d,1);
    a.k_norm = tensor(GGML_TYPE_F32,m*d,1);
    a.qkv = tensor(GGML_TYPE_BF16,d,3*d*m);
    a.gate = tensor(GGML_TYPE_BF16,d,m);
    a.out = tensor(GGML_TYPE_BF16,d,m*d);
    a.sinks = tensor(GGML_TYPE_F32,1,1);
    data(a.sinks)[0]=1.0f;

    llama_magi2_dense_weights w;
    w.modalities = m;
    w.pre_norm = a.pre_norm;
    w.up_gate = tensor(GGML_TYPE_BF16,d,2*f*m);
    w.down = tensor(GGML_TYPE_BF16,f,m*d);

    for (auto * t : {a.qkv,a.gate,a.out,w.up_gate,w.down}) {
        zero_bf(t);
    }
    for (int g=0; g<m; ++g) {
        const float s = (g+1)*0.25f;
        set_bf(a.gate, g*d, s);
        for (int j=0; j<d; ++j) {
            data(a.pre_norm)[g*d+j]=s*float(j%3);
            data(a.q_norm)[g*d+j]=s;
            data(a.k_norm)[g*d+j]=-s*0.5f;
            set_bf(a.qkv, (g*3*d+j)*d+j, s);
            set_bf(a.qkv, (g*3*d+d+j)*d+j, s+0.25f);
            set_bf(a.qkv, (g*3*d+2*d+j)*d+j, s+0.5f);
            set_bf(a.out, (g*d+j)*d+j, s);
            set_bf(w.down, (g*d+j)*f+j/2, s);
        }
        for (int j=0; j<f; ++j) {
            set_bf(w.up_gate, (g*2*f+2*j)*d+2*j, (g+1)*4.0f);
            set_bf(w.up_gate, (g*2*f+2*j+1)*d+2*j+1, -(g+1)*2.0f);
        }
    }
    const int64_t split[]={0,3,rows};
    auto * sin=tensor(GGML_TYPE_F32, rope,rows);
    auto * cos=tensor(GGML_TYPE_F32, rope,rows);
    for (int j=0; j<rows*rope; ++j) {
        data(sin)[j]=0; data(cos)[j]=1;
    }

    auto * attn = llama_magi2_build_attention_layer(ctx,x,a,order,d,1,1,sin,cos,split,2);
    auto * ffn = llama_magi2_build_dense_ffn(ctx,x,w,order.counts);
    if (!attn || !ffn || attn->type != GGML_TYPE_BF16 || ffn->type != GGML_TYPE_BF16) {
        return false;
    }
    auto * graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,attn);
    ggml_build_forward_expand(graph,ffn);
    if (!compute_native(ctx, graph, {attn, ffn})) {
        return false;
    }

    using sample = std::array<float,d>;
    std::array<sample,rows> q{},k{},v{},pre{};
    auto normalize=[&](const sample & y, const float * diag, bool b) {
        double sq=0;
        for (float z : y) sq+=double(z)*z;
        const float rms=1.0f/std::sqrt(float(sq/d+1e-6));
        sample out{};
        for (int j=0; j<d; ++j) {
            const float p=y[j]*rms*(1.0f+diag[j]);
            out[j]=b?bf(p):p;
        }
        return out;
    };
    auto group = [&](int r) { return modality[r] == 3 ? 2 : modality[r]; };
    for (int r=0;r<rows;++r) {
        const int g=group(r);
        const float s=(g+1)*0.25f;
        sample p{},q0{},k0{};
        for (int j=0;j<d;++j) p[j]=data(x)[o2g[r]*d+j];
        pre[r]=normalize(p,data(a.pre_norm)+g*d,true);
        for (int j=0;j<d;++j) {
            q0[j]=bf(s*pre[r][j]);
            k0[j]=bf((s+0.25f)*pre[r][j]);
            v[r][j]=bf((s+0.5f)*pre[r][j]);
        }
        q[r]=normalize(q0,data(a.q_norm)+g*d,true);
        k[r]=normalize(k0,data(a.k_norm)+g*d,true);
    }
    float e_attn=0,e_ffn=0;
    const auto * oa=static_cast<const ggml_bf16_t *>(attn->data);
    const auto * of=static_cast<const ggml_bf16_t *>(ffn->data);
    for (int r=0;r<rows;++r) {
        const int g=group(r), seg=r<3?0:1;
        const float s=(g+1)*0.25f;
        const float gate=bf(1.0f/(1.0f+std::exp(-bf(s*pre[r][0]))));
        double den=std::exp(1.0);
        std::array<double,rows> p{};
        for (int i=split[seg];i<split[seg+1];++i) {
            double score=0;
            for (int j=0;j<d;++j) score+=double(q[r][j])*k[i][j];
            p[i]=std::exp(score/std::sqrt(double(d)));
            den+=p[i];
        }
        for (int j=0;j<d;++j) {
            double sum=0;
            for (int i=split[seg];i<split[seg+1];++i) sum+=p[i]*v[i][j];
            const float reference=bf(bf(bf(float(sum/den))*gate)*s);
            const float u=std::min(bf((g+1)*4.0f*pre[r][2*(j/2)]),7.0f);
            const float u2=std::clamp(bf(-(g+1)*2.0f*pre[r][2*(j/2)+1]),-7.0f,7.0f);
            const float dense=bf(bf(u/(1.0f+std::exp(-1.702f*u))*(u2+1.0f))*s);
            const float av=ggml_bf16_to_fp32(oa[o2g[r]*d+j]);
            const float fv=ggml_bf16_to_fp32(of[o2g[r]*d+j]);
            if (!std::isfinite(av) || !std::isfinite(fv) || std::abs(av-reference)>0.01f ||
                    std::abs(fv-dense)>0.03f) {
                std::fprintf(stderr,"magi2 dense mismatch row=%d col=%d attn=%g/%g ffn=%g/%g\n",
                    r,j,av,reference,fv,dense);
                return false;
            }
            e_attn=std::max(e_attn,std::abs(av-reference));
            e_ffn=std::max(e_ffn,std::abs(fv-dense));
        }
    }
    std::printf("magi2 grouped projections + dense BF16: attn max_abs %.8g, ffn max_abs %.8g\n",e_attn,e_ffn);
    ggml_free(ctx);
    return true;
}

bool check_mhc(bool fused_pre) {
    constexpr int hidden=8, streams=4, width=hidden*streams, coeff=2*streams+streams*streams, n=5, modalities=3;
    const std::array<int64_t,3> counts{2,0,3};
    auto * ctx = ggml_init({16u << 20, nullptr, false});
    auto tensor = [&](ggml_type type, int a, int b) { return ggml_new_tensor_2d(ctx, type,a,b); };
    auto get = [](ggml_tensor * t,int i) { return ggml_get_data_f32(t)[i]; };
    auto set = [](ggml_tensor * t,int i,float f) { ggml_get_data_f32(t)[i]=f; };
    auto get_bf = [](ggml_tensor * t,int i) { return ggml_bf16_to_fp32(static_cast<ggml_bf16_t *>(t->data)[i]); };
    auto set_bf = [](ggml_tensor * t,int i,float f) { static_cast<ggml_bf16_t *>(t->data)[i]=ggml_fp32_to_bf16(f); };

    auto * residual = tensor(GGML_TYPE_BF16,width,n);
    auto * block = tensor(GGML_TYPE_BF16,hidden,n);
    for (int r=0;r<n;++r) {
        for (int j=0;j<width;++j) set_bf(residual,r*width+j,float((r*13+j*5)%31 - 15)/11.0f);
        for (int j=0;j<hidden;++j) set_bf(block,r*hidden+j,float((r*7+j*13)%15-7)/7.0f);
    }
    llama_magi2_mhc_weights w;
    w.modalities=modalities;
    w.norm=tensor(GGML_TYPE_F32,width*modalities,1);
    w.phi=tensor(GGML_TYPE_F32,coeff,width);
    w.alpha_pre=tensor(GGML_TYPE_F32,1,1);
    w.alpha_post=tensor(GGML_TYPE_F32,1,1);
    w.alpha_res=tensor(GGML_TYPE_F32,1,1);
    w.bias_pre=tensor(GGML_TYPE_F32,streams,1);
    w.bias_post=tensor(GGML_TYPE_F32,streams,1);
    w.bias_res=tensor(GGML_TYPE_F32,streams,streams);
    for (int j=0;j<width*modalities;++j) set(w.norm,j,float((j*17)%23-11)*0.025f);
    for (int j=0;j<width*coeff;++j) set(w.phi,j,float((j*11)%53 -26)*0.015f);
    set(w.alpha_pre,0,1.3f); set(w.alpha_post,0,0.75f); set(w.alpha_res,0,0.5f);
    for (int i=0;i<streams;++i) {
        set(w.bias_pre,i,(i-1)*0.24f);
        set(w.bias_post,i,(2-i)*0.35f);
    }
    for (int i=0;i<streams;++i) for (int j=0;j<streams;++j) {
        set(w.bias_res,i*streams+j,(i == j ? 2.0f : 0.0f) + ((i*13+j*7)%17-8)*0.13f);
    }
    if (llama_magi2_mhc_prepare(ctx,residual,w,counts,3).input != nullptr) return false;
    auto stage=llama_magi2_mhc_prepare(ctx,residual,w,counts,streams,fused_pre);
    auto * finished=llama_magi2_mhc_finish(ctx,residual,block,stage);
    if (!stage.input || !finished || finished->ne[0] != width || finished->ne[1] != n) return false;
    auto * graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,stage.input);
    ggml_build_forward_expand(graph,finished);
    if (!compute_native(ctx, graph, {stage.input, stage.post, stage.mix, finished})) return false;

    float error=0;
    auto compare=[&](float got, float ref) {
        if (!std::isfinite(got) || std::abs(got-ref)>0.02f) {
            std::fprintf(stderr,"magi2 MHC mismatch: got %g reference %g\n",got,ref);
            return false;
        }
        error=std::max(error,std::abs(got-ref)); return true;
    };
    for (int r=0;r<n;++r) {
        std::array<float,coeff> feat{};
        const int modal=r<counts[0]?0:2;
        float sq=0;
        for (int j=0;j<width;++j) { const float z=get_bf(residual,r*width+j); sq+=z*z; }
        const float rms=1.0f/std::sqrt(sq/width + 1e-6f);
        const float scale=1.0f/std::sqrt(float(width));
        for (int c=0;c<coeff;++c) {
            float sum=0;
            for (int j=0;j<width;++j) {
                const float normed=get_bf(residual,r*width+j)*rms*(1.0f+get(w.norm,modal*width+j));
                sum+=normed*get(w.phi,j*coeff+c);
            }
            feat[c]=sum;
        }
        std::array<float,streams> pre{},post{};
        std::array<float,streams*streams> mat{};
        for (int i=0;i<streams;++i) {
            pre[i]=bf(1.0f/(1.0f+std::exp(-(get(w.alpha_pre,0)*scale*feat[i]+get(w.bias_pre,i)))));
            post[i]=bf(2.0f/(1.0f+std::exp(-(get(w.alpha_post,0)*scale*feat[streams+i]+get(w.bias_post,i)))));
            if (!compare(get_bf(stage.post,r*streams+i),post[i])) return false;
            for (int j=0;j<streams;++j) {
                const int p=i*streams+j;
                mat[p]=get(w.alpha_res,0)*scale*feat[2*streams+p]+get(w.bias_res,p);
            }
        }
        const float high=*std::max_element(mat.begin(),mat.end());
        for (float &z:mat) z=std::exp(z-high);
        for (int itr=0;itr<20;++itr) {
            for (int j=0;j<streams;++j) {
                float sum=1e-12f; for(int i=0;i<streams;++i) sum+=mat[i*streams+j];
                for(int i=0;i<streams;++i) mat[i*streams+j]/=sum;
            }
            for (int i=0;i<streams;++i) {
                float sum=1e-12f; for(int j=0;j<streams;++j) sum+=mat[i*streams+j];
                for(int j=0;j<streams;++j) mat[i*streams+j]/=sum;
            }
        }
        for (int i=0;i<streams*streams;++i) {
            mat[i]=bf(mat[i]);
            if (!compare(get_bf(stage.mix,r*streams*streams+i),mat[i])) return false;
        }
        for (int j=0;j<hidden;++j) {
            float sum=0;
            for (int i=0;i<streams;++i) sum+=pre[i]*get_bf(residual,r*width+i*hidden+j);
            if (!compare(get_bf(stage.input,r*hidden+j),bf(sum))) return false;
            for (int i=0;i<streams;++i) {
                float x=0;
                for (int k=0;k<streams;++k) x+=mat[i*streams+k]*get_bf(residual,r*width+k*hidden+j);
                const float actual=get_bf(finished,r*width+i*hidden+j);
                if (!compare(actual,bf(x+post[i]*get_bf(block,r*hidden+j)))) return false;
            }
        }
    }
    std::printf("magi2 native four-stream MHC affine + 20-step Sinkhorn + residual fused_pre=%d max_abs %.8g\n",
        fused_pre ? 1 : 0, error);
    ggml_free(ctx);
    return true;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--backend") == 0) {
        ggml_backend_load_all();
        selected_backend = ggml_backend_init_by_name(argv[2], nullptr);
        if (!selected_backend) {
            std::fprintf(stderr, "requested native backend %s was not found (no fallback)\n", argv[2]);
            return 1;
        }
        std::printf("checking native backend %s (no fallback)\n", ggml_backend_name(selected_backend));
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: test-magi2-attention [--backend EXACT_DEVICE_NAME]\n");
        return 1;
    }
    const bool ok = check() && check_dense() && check_mhc(false) && check_mhc(true);
    if (selected_backend) {
        ggml_backend_free(selected_backend);
    }
    return ok ? 0 : 1;
}
