// SPDX-License-Identifier: Apache-2.0
#include "../../src/models/magi2-audio-output.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "test-magi2-audio-output: %s\n", message);
        std::exit(1);
    }
}

template<size_t N>
void upload(ggml_tensor * tensor, const std::array<float, N> & values) {
    require(ggml_nbytes(tensor) == N*sizeof(float), "fixture input size");
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

template<size_t N>
void check(ggml_tensor * out, int64_t length, int64_t channels,
           const std::array<float, N> & expected, const char * stage) {
    require(out && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out), "output type/layout");
    require(out->ne[0] == length && out->ne[1] == channels && ggml_is_matrix(out), "output shape");
    require(ggml_nbytes(out) == N*sizeof(float), "output size");
    std::array<float, N> result{};
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    for (size_t i = 0; i < N; ++i) {
        if (!std::isfinite(result[i]) || std::abs(result[i] - expected[i]) > 1e-5f) {
            std::fprintf(stderr, "%s mismatch at %zu: %.9g expected %.9g\n", stage, i, result[i], expected[i]);
            std::exit(1);
        }
    }
}

void run(ggml_backend_t backend) {
    // One tiny native backend graph, no runtime runner, model loading or GPU
    // fallback; the same model graph helpers are compiled into the llama library.
    auto * ctx = ggml_init({1024u*1024u, nullptr, true});
    require(ctx != nullptr, "ggml_init");
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    auto * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 3, 2);
    // Match the reversed on-disk [Cin,1,1] weight_g layout as well.
    auto * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 2);
    auto * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    auto * residual_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5, 2);
    auto * residual_w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 7, 2, 1);

    // Reject shapes that would assert in the underlying ggml operations.
    require(!llama_magi2_build_audio_upsample(ctx, x, a, b, v, g, bias, 4), "wrong kernel/stride accepted");
    require(!llama_magi2_build_audio_upsample(ctx, x, a, b, v, g, a, 2), "wrong bias shape accepted");
    require(!llama_magi2_build_audio_conv(ctx, residual_x, residual_w, 2), "unsupported dilation accepted");
    auto * y = llama_magi2_build_audio_upsample(ctx, x, a, b, v, g, bias, 2);
    auto * residual = llama_magi2_build_audio_conv(ctx, residual_x, residual_w, 3, 2);
    require(y && residual, "valid audio graph refused");

    for (auto * tensor : std::array<ggml_tensor *, 8>{x, a, b, v, g, bias, residual_x, residual_w}) {
        ggml_set_input(tensor);
    }
    ggml_set_output(y);
    ggml_set_output(residual);
    auto * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, y);
    ggml_build_forward_expand(graph, residual);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, node)) {
            std::fprintf(stderr, "%s lacks required op %s\n", ggml_backend_name(backend), ggml_op_desc(node));
            std::exit(1);
        }
    }
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(alloc && ggml_gallocr_alloc_graph(alloc, graph), "native graph allocation");

    constexpr float pi = 3.14159265358979323846f;
    upload(x, std::array<float, 6>{-1,0,1, -2,1,2});
    upload(a, std::array<float, 2>{std::log(pi/2), std::log(pi/4)});
    upload(b, std::array<float, 2>{std::log(2.0f), std::log(0.5f)});
    upload(v, std::array<float, 24>{
        1,2,0,0,  0,0,1,0,  0,-1,1,-1,
        0,0,2,0,  0,1,0,-1, 1,0,1,1});
    upload(g, std::array<float, 2>{6,1.5f}); // L2 norms are [3,3].
    upload(bias, std::array<float, 3>{.25f,-.5f,1});
    upload(residual_x, std::array<float, 10>{1,2,3,4,5, -1,-2,-3,-4,-5});
    upload(residual_w, std::array<float, 14>{0,0,1,2,-1,0,0, 0,0,2,-1,1,0,0});

    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native graph compute");
    // Independent scalar convolution/activation oracle, not CPU backend output.
    check(y, 6, 3, std::array<float, 18>{
        -1.75f,.25f,.25f,5.25f,6.25f,4.25f,
        -.5f,-1.5f,.5f,-.5f,.5f,2.5f,
        2,1,2,4,-1,6}, "upsample/crop");
    check(residual, 5, 1, std::array<float, 5>{-5,-4,9,11,13}, "dilated conv");
    std::printf("magi2 audio graph %s: SnakeBeta, weight_norm, padded transpose, F32 d=3 conv OK\n",
                ggml_backend_name(backend));

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}
// Independent scalar oracle for each actual decoder stride and the special
// single-input-frame boundary. This catches phase interleave, channel
// orientation and the asymmetric contributions after symmetric cropping.
void check_stride(ggml_backend_t backend, int stride, int length) {
    constexpr int cin = 2, cout = 3;
    const int k = 2*stride;
    auto * ctx = ggml_init({1024u*1024u, nullptr, true});
    require(ctx != nullptr, "stride graph metadata");
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, length, cin);
    auto * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cin);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cin);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, cout, cin);
    auto * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cin);
    auto * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cout);
    for (auto * tensor : {x,a,b,v,g,bias}) { ggml_set_input(tensor); }
    auto * y = llama_magi2_build_audio_upsample(ctx, x,a,b,v,g,bias,stride);
    require(y && ggml_is_contiguous(y) && y->ne[0] == length*stride && y->ne[1] == cout,
            "stride output shape");
    ggml_set_output(y);
    auto * graph = ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,y);
    for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
        auto * node = ggml_graph_node(graph,n);
        if (!ggml_backend_supports_op(backend,node)) {
            std::fprintf(stderr,"%s lacks %s\n",ggml_backend_name(backend),ggml_op_desc(node));
            std::exit(1);
        }
    }
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(alloc && ggml_gallocr_alloc_graph(alloc,graph), "stride graph allocation");

    std::vector<float> xx(size_t(length)*cin), vv(size_t(k)*cout*cin);
    for (size_t i = 0; i < xx.size(); ++i) { xx[i] = float(int(i%13)-6)*0.17f; }
    for (size_t i = 0; i < vv.size(); ++i) { vv[i] = float(int(i%17)-8)*0.09f; }
    const std::array<float,cin> aa{-0.4f,0.3f}, bb{0.25f,-0.7f}, gg{1.2f,0.6f};
    const std::array<float,cout> biases{-0.18f,0.25f,0.1f};
    ggml_backend_tensor_set(x,xx.data(),0,xx.size()*sizeof(float));
    ggml_backend_tensor_set(v,vv.data(),0,vv.size()*sizeof(float));
    upload(a,aa); upload(b,bb); upload(g,gg); upload(bias,biases);
    require(ggml_backend_graph_compute(backend,graph) == GGML_STATUS_SUCCESS,"stride graph compute");

    std::array<double,cin> div{};
    for (int ic = 0; ic < cin; ++ic) {
        for (int j = 0; j < k*cout; ++j) {
            const double w = vv[size_t(ic*k*cout+j)]; div[ic] += w*w;
        }
        div[ic] = gg[ic]/std::sqrt(div[ic]);
    }
    std::vector<float> actual(size_t(length)*stride*cout);
    ggml_backend_tensor_get(y,actual.data(),0,actual.size()*sizeof(float));
    for (int oc = 0; oc < cout; ++oc) for (int n = 0; n < length*stride; ++n) {
        double expected = biases[oc];
        for (int j = 0; j < length; ++j) {
            const int phase = n+stride/2-j*stride;
            if (phase < 0 || phase >= k) { continue; }
            for (int ic = 0; ic < cin; ++ic) {
                const double sample = xx[size_t(ic*length+j)];
                const double sine = std::sin(std::exp(double(aa[ic]))*sample);
                const double snake = sample+sine*sine/(std::exp(double(bb[ic]))+1e-9);
                expected += snake*vv[size_t((ic*cout+oc)*k+phase)]*div[ic];
            }
        }
        const auto got = actual[size_t(oc*length*stride+n)];
        if (!std::isfinite(got) || std::abs(got-expected) > 2e-5*(1+std::abs(expected))) {
            std::fprintf(stderr,"stride %d length %d ch %d n %d: %.9g expected %.9g\n",
                         stride,length,oc,n,got,expected);
            std::exit(1);
        }
    }
    std::printf("magi2 audio %s stride=%d length=%d phase oracle OK\n",
                ggml_backend_name(backend),stride,length);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

void check_conv_tile(ggml_backend_t backend) {
    // Test an interior padding boundary at dilation 9 where a tile is
    // smaller than its receptive field, as well as global zero boundaries.
    constexpr int l=64, c=2, o=2, k=7, dilation=9;
    auto * ctx = ggml_init({1024u*1024u,nullptr,true});
    require(ctx != nullptr,"tiled conv metadata");
    auto * x = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,l,c);
    auto * w = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,c,o);
    ggml_set_input(x); ggml_set_input(w);
    auto * y = llama_magi2_build_audio_conv(ctx,x,w,dilation,7);
    require(y && ggml_is_contiguous(y) && y->ne[0]==l && y->ne[1]==o,"tiled conv shape");
    ggml_set_output(y);
    auto * graph = ggml_new_graph_custom(ctx,256,false);
    ggml_build_forward_expand(graph,y);
    for (int n=0;n<ggml_graph_n_nodes(graph);++n) {
        auto * node = ggml_graph_node(graph,n);
        if (!ggml_backend_supports_op(backend,node)) {
            std::fprintf(stderr,"%s lacks %s\n",ggml_backend_name(backend),ggml_op_desc(node));
            std::exit(1);
        }
    }
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(alloc && ggml_gallocr_alloc_graph(alloc,graph),"tiled conv allocation");
    std::array<float,l*c> xx{};
    std::array<float,k*c*o> ww{};
    std::array<float,l*o> expected{};
    for (size_t i=0;i<xx.size();++i) { xx[i]=float(int(i%19)-9)*0.1f; }
    for (size_t i=0;i<ww.size();++i) { ww[i]=float(int(i%13)-6)*0.2f; }
    upload(x,xx); upload(w,ww);
    for (int oc=0;oc<o;++oc) for (int t=0;t<l;++t) {
        double sum=0;
        for (int ic=0;ic<c;++ic) for (int j=0;j<k;++j) {
            const int src=t+(j-k/2)*dilation;
            if (src>=0 && src<l) { sum += xx[size_t(ic*l+src)]*ww[size_t((oc*c+ic)*k+j)]; }
        }
        expected[size_t(oc*l+t)]=float(sum);
    }
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"tiled conv compute");
    check(y,l,o,expected,"dilated tiled convolution");
    ggml_gallocr_free(alloc); ggml_free(ctx);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && !(argc == 3 && std::strcmp(argv[1], "--device") == 0)) {
        std::fprintf(stderr, "usage: %s [--device <exact GGML device name>]\n", argv[0]);
        return 1;
    }
    // Do not initialize/enumerate Metal for the one-thread CPU default.
    ggml_backend_t backend = nullptr;
    if (argc == 1 || std::strcmp(argv[2],"CPU") == 0) {
        backend = ggml_backend_cpu_init();
    } else {
        ggml_backend_load_all();
        backend = ggml_backend_init_by_name(argv[2],nullptr);
    }
    require(backend != nullptr, "requested native backend not available");
    if (ggml_backend_is_cpu(backend)) { ggml_backend_cpu_set_n_threads(backend,1); }
    run(backend);
    for (int stride : {2,4,8}) {
        check_stride(backend,stride,1);
        check_stride(backend,stride,5);
    }
    check_conv_tile(backend);
    ggml_backend_free(backend);
    return 0;
}
