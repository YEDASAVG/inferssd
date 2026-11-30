// SPDX-License-Identifier: Apache-2.0
#include "../../src/models/magi2-turbo-windows.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using llama_magi2::turbo_window;
using llama_magi2::turbo_window_plan;

void require(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "test-magi2-turbo-windows: %s\n", what); std::exit(1); }
}

void check_window(int64_t latent_frames, int64_t index, bool first,
        int64_t begin, int64_t count, int64_t valid, int64_t decoded,
        int64_t output_begin, int64_t keep, int64_t dest) {
    turbo_window_plan plan;
    turbo_window win;
    require(llama_magi2::plan_turbo_windows(latent_frames, plan) &&
            llama_magi2::get_turbo_window(plan, index, win), "window lookup");
    require(win.first == first && win.latent_begin == begin &&
            win.latent_count == count && win.latent_valid == valid &&
            win.decoded_count == decoded && win.output_begin == output_begin &&
            win.output_count == keep && win.dest_frame == dest, "official 7/7 descriptor");
}

void test_plans() {
    check_window(1, 0, true,   0,7,1,25,0,1,0);
    check_window(7, 0, true,   0,7,7,25,0,25,0);
    check_window(8, 0, true,   0,8,8,29,0,25,0);
    check_window(8, 1, false,  6,8,2,32,4,4,25);
    check_window(14,0, true,   0,8,8,29,0,25,0);
    check_window(14,1, false,  6,8,8,32,4,28,25);
    check_window(32,0, true,   0,8,8,29,0,25,0);
    check_window(32,1, false,  6,9,9,36,4,28,25);
    check_window(32,2, false, 13,9,9,36,4,28,53);
    check_window(32,3, false, 20,9,9,36,4,28,81);
    check_window(32,4, false, 27,8,5,32,4,16,109);

    turbo_window_plan plan;
    turbo_window win;
    require(!llama_magi2::plan_turbo_windows(0, plan), "zero latents accepted");
    require(!llama_magi2::plan_turbo_windows(std::numeric_limits<int64_t>::max(), plan),
            "overflowing plan accepted");
    for (int64_t t = 1; t <= 128; ++t) {
        require(llama_magi2::plan_turbo_windows(t, plan), "plan failed");
        require(plan.padded_frames == 7*((t+6)/7) && plan.output_frames == 4*t-3,
                "padded or output size");
        require(!llama_magi2::get_turbo_window(plan, -1, win) &&
                !llama_magi2::get_turbo_window(plan, plan.window_count, win),
                "out-of-range window accepted");
        size_t written = 0;
        const size_t final_bytes = size_t(plan.output_frames)*6;
        for (int64_t i = 0; i < plan.window_count; ++i) {
            require(llama_magi2::get_turbo_window(plan, i, win), "valid window refused");
            size_t offset = 0, bytes = 0;
            require(llama_magi2::turbo_window_rgb8_span(win,2,1,final_bytes,offset,bytes) &&
                    offset == written && bytes == size_t(win.output_count)*6,
                    "noncontiguous RGB window output");
            written += bytes;
        }
        require(written == final_bytes, "final output frame count");
    }
}

void check_close(float a, float b, const char * stage, size_t i) {
    if (!std::isfinite(a) || std::abs(a-b) > 2e-6f*(1.0f+std::abs(b))) {
        std::fprintf(stderr, "%s mismatch at %zu %.9g != %.9g\n", stage, i, a,b);
        std::exit(1);
    }
}

void test_graph(ggml_backend_t backend) {
    constexpr int64_t W = 2, H = 1, T = 8, C = 48;
    turbo_window_plan plan;
    turbo_window win;
    require(llama_magi2::plan_turbo_windows(T, plan) && llama_magi2::get_turbo_window(plan,1,win),
            "last window plan");

    std::vector<float> input(W*H*T*C);
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t t = 0; t < T; ++t) for (int64_t x = 0; x < W; ++x) {
            input[(c*T+t)*W+x] = float(c-24)*0.02f + float(t)*0.25f + float(x)*0.125f;
        }
    }
    // Independent fixed values for the first and last channel of the last
    // real latent, which must also be repeated for six padded latent frames.
    input[(0*T+T-1)*W] = 2.0f;
    input[((C-1)*T+T-1)*W] = -1.0f;

    std::vector<float> want(W*H*win.latent_count*C);
    require(llama_magi2::prepare_turbo_window_latents(win,input.data(),input.size(),W,H,T,
                want.data(),want.size()), "host denormalization");
    const size_t plane = size_t(W*H);
    const size_t channel_elements = size_t(win.latent_count)*plane;
    check_close(want[plane], 2.0f/(1.0f/0.4765f)-0.2289f, "host channel0", 0);
    check_close(want[(C-1)*channel_elements+plane], -1.0f/(1.0f/0.7744f)-0.0667f, "host channel47", 0);
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t t = win.latent_valid; t < win.latent_count; ++t) {
            for (size_t i = 0; i < plane; ++i) {
                require(want[size_t(c)*channel_elements+size_t(t)*plane+i] ==
                        want[size_t(c)*channel_elements+size_t(win.latent_valid-1)*plane+i],
                        "last normalized latent not repeated");
            }
        }
    }
    require(!llama_magi2::prepare_turbo_window_latents(win,input.data(),input.size(),W,H,T,
                want.data(),want.size()-1), "wrong host destination extent accepted");

    auto * ctx = ggml_init({2u << 20, nullptr, true});
    require(ctx != nullptr, "ggml metadata");
    auto * packed = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,C,W*H*T);
    require(!llama_magi2::turbo_packed_video_to_decoder_layout(ctx,packed,W,H,T+1),
            "invalid packed row count accepted");
    auto * x = llama_magi2::turbo_packed_video_to_decoder_layout(ctx,packed,W,H,T);
    require(x && x->ne[0] == W && x->ne[1] == H && x->ne[2] == T && x->ne[3] == C &&
            ggml_is_contiguous(x), "packed video bridge shape");
    auto * mean = ggml_new_tensor_1d(ctx,GGML_TYPE_F32,C);
    auto * inverse_std = ggml_new_tensor_1d(ctx,GGML_TYPE_F32,C);
    auto * decoded = ggml_new_tensor_4d(ctx,GGML_TYPE_F32,W,H,win.decoded_count,3);
    for (auto * leaf : {packed,mean,inverse_std,decoded}) { ggml_set_input(leaf); }

    auto * prepared = llama_magi2::build_turbo_window_latents(ctx,x,mean,inverse_std,win);
    auto * cropped = llama_magi2::crop_turbo_window_output(ctx,decoded,win);
    require(prepared && prepared->ne[0] == W && prepared->ne[1] == H &&
            prepared->ne[2] == win.latent_count && prepared->ne[3] == C &&
            ggml_is_contiguous(prepared), "window graph shape");
    require(cropped && cropped->ne[0] == W && cropped->ne[1] == H &&
            cropped->ne[2] == win.output_count && cropped->ne[3] == 3 &&
            ggml_is_contiguous(cropped), "cropped graph shape");
    ggml_set_output(x);
    ggml_set_output(prepared);
    ggml_set_output(cropped);
    auto * graph = ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,x);
    ggml_build_forward_expand(graph,prepared);
    ggml_build_forward_expand(graph,cropped);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph,i);
        if (!ggml_backend_supports_op(backend,node)) {
            std::fprintf(stderr, "%s lacks %s\n", ggml_backend_name(backend),ggml_op_desc(node));
            std::exit(1);
        }
    }
    auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(alloc && ggml_gallocr_alloc_graph(alloc,graph), "window graph allocation");
    std::vector<float> packed_input(input.size());
    for (int64_t row = 0; row < W*H*T; ++row) {
        for (int64_t c = 0; c < C; ++c) {
            packed_input[size_t(row*C+c)] = input[size_t(c*W*H*T+row)];
        }
    }
    ggml_backend_tensor_set(packed,packed_input.data(),0,packed_input.size()*sizeof(float));
    ggml_backend_tensor_set(mean,llama_magi2::turbo_latent_mean().data(),0,C*sizeof(float));
    ggml_backend_tensor_set(inverse_std,llama_magi2::turbo_latent_inverse_std().data(),0,C*sizeof(float));
    std::vector<float> raw(size_t(W*H*win.decoded_count*3));
    for (size_t i = 0; i < raw.size(); ++i) { raw[i] = float(i); }
    ggml_backend_tensor_set(decoded,raw.data(),0,raw.size()*sizeof(float));
    require(ggml_backend_graph_compute(backend,graph) == GGML_STATUS_SUCCESS, "window graph compute");
    std::vector<float> got(want.size()), crop(size_t(W*H*win.output_count*3));
    std::vector<float> bridge(input.size());
    ggml_backend_tensor_get(x,bridge.data(),0,bridge.size()*sizeof(float));
    require(bridge == input, "packed denoise row to decoder channel layout");
    ggml_backend_tensor_get(prepared,got.data(),0,got.size()*sizeof(float));
    ggml_backend_tensor_get(cropped,crop.data(),0,crop.size()*sizeof(float));
    for (size_t i = 0; i < got.size(); ++i) { check_close(got[i],want[i],"native denormalization",i); }
    for (int64_t c = 0; c < 3; ++c) {
        for (int64_t t = 0; t < win.output_count; ++t) {
            for (size_t i = 0; i < plane; ++i) {
                const size_t dst = size_t(c*win.output_count+t)*plane+i;
                const size_t src = size_t(c*win.decoded_count+t+win.output_begin)*plane+i;
                require(crop[dst] == raw[src], "native output crop");
            }
        }
    }
    std::printf("magi2 turbo windows %s: packed video bridge, host/graph denormalize, replicate, crop and stitch descriptors OK\n",
            ggml_backend_name(backend));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && !(argc == 3 && std::strcmp(argv[1],"--device") == 0)) {
        std::fprintf(stderr,"usage: %s [--device <exact GGML device name>]\n",argv[0]);
        return 1;
    }
    test_plans();
    ggml_backend_t backend = nullptr;
    if (argc == 1 || std::strcmp(argv[2], "CPU") == 0) {
        backend = ggml_backend_cpu_init();
    } else {
        ggml_backend_load_all();
        backend = ggml_backend_init_by_name(argv[2], nullptr);
    }
    require(backend != nullptr, "requested native backend unavailable");
    if (ggml_backend_is_cpu(backend)) { ggml_backend_cpu_set_n_threads(backend, 1); }
    test_graph(backend);
    ggml_backend_free(backend);
    return 0;
}
