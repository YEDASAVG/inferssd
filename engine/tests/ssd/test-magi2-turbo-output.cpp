// SPDX-License-Identifier: Apache-2.0
#include "../../src/models/magi2-turbo-output.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-ssd/store/index.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int OC = 12, K = 3;
const char * weight_name = "decoder.conv_out.conv.weight";
const char * bias_name = "decoder.conv_out.conv.bias";

void require(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "test-magi2-turbo-output: %s\n", what); std::exit(1); }
}

// All fixtures use ggml [W,H,T,C] (width innermost).
size_t index(int w, int h, int t, int c, int W, int H, int T) {
    return size_t(w + W*(h + H*(t + T*c)));
}

void upload(ggml_tensor * t, const std::vector<float> & data) {
    require(ggml_nbytes(t) == data.size()*sizeof(float), "input extent");
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

std::vector<float> download(ggml_tensor * t, int W, int H, int T, int C) {
    require(t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            t->ne[0] == W && t->ne[1] == H && t->ne[2] == T && t->ne[3] == C, "output shape");
    std::vector<float> data(size_t(W)*H*T*C);
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    return data;
}

void close(float actual, float expected, const char * label, size_t i) {
    if (!std::isfinite(actual) || std::abs(actual-expected) > 2e-5f*(1.0f+std::abs(expected))) {
        std::fprintf(stderr, "%s mismatch at %zu: %.9g expected %.9g\n", label, i, actual, expected);
        std::exit(1);
    }
}

void run_case(ggml_backend_t backend, int W, int H, int T, int IC,
        const std::vector<float> & input, const std::vector<float> & weights,
        const std::vector<float> & bias, bool real, int64_t tile = 4) {
    auto * ctx = ggml_init({2u << 20, nullptr, true});
    require(ctx != nullptr, "metadata context");
    auto * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, T, IC);
    auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, K, K, IC*OC);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, OC);
    for (auto * leaf : {x, w, b}) { ggml_set_input(leaf); }

    auto * conv = llama_magi2::build_turbo_conv3d(ctx, x, w, b, tile);
    require(conv != nullptr, "conv3d construction");
    require(!llama_magi2::build_turbo_unpatchify(ctx, x), "invalid patch channels accepted");
    auto * frame = llama_magi2::build_turbo_unpatchify(ctx, conv);
    require(frame != nullptr, "unpatchify construction");
    ggml_set_output(conv); ggml_set_output(frame);
    auto * graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, conv);
    ggml_build_forward_expand(graph, frame);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, node)) {
            std::fprintf(stderr, "%s lacks %s\n", ggml_backend_name(backend), ggml_op_desc(node));
            std::exit(1);
        }
    }
    auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(alloc && ggml_gallocr_alloc_graph(alloc, graph), "graph allocation");
    upload(x, input); upload(w, weights); upload(b, bias);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native graph compute");

    const auto got = download(conv, W, H, T, OC);
    const auto pixels = download(frame, 2*W, 2*H, T, 3);
    // Independent scalar convolution and patch oracle, no external model.
    for (int o = 0; o < OC; ++o) {
        for (int t = 0; t < T; ++t) for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            double ref = bias[o];
            for (int c = 0; c < IC; ++c) for (int z = 0; z < K; ++z)
                for (int j = 0; j < K; ++j) for (int i = 0; i < K; ++i) {
                    const int yy = y+j-1, xx = x+i-1;
                    if (yy < 0 || yy >= H || xx < 0 || xx >= W) { continue; }
                    const int tt = std::clamp(t+z-1, 0, T-1);
                    const size_t wi = size_t(i + K*(j + K*(z + K*(c + IC*o))));
                    ref += double(weights[wi])*input[index(xx, yy, tt, c, W, H, T)];
                }
            const size_t ci = index(x,y,t,o,W,H,T);
            close(got[ci], float(ref), "conv3d", ci);
            const auto pi = index(2*x+(o%4)/2, 2*y+o%2, t, o/4, 2*W, 2*H, T);
            close(pixels[pi], got[ci], "unpatchify", pi);
        }
    }

    std::vector<uint8_t> rgb(pixels.size());
    require(llama_magi2::turbo_rgb8(pixels.data(), pixels.size(), 2*W, 2*H, T, rgb.data(), rgb.size()), "RGB8 conversion");
    if (real) {
        // Pinned official EMA decoder last convolution, synthetic upstream activation.
        constexpr std::array<uint8_t, 24> expected{
            123,136,127, 130,129,126, 126,131,129, 130,124,134,
            121,137,125, 133,129,126, 125,133,131, 131,121,137};
        require(rgb.size() == expected.size() && std::equal(rgb.begin(), rgb.end(), expected.begin()),
                "true EMA checkpoint RGB oracle mismatch");
    }
    std::printf("magi2 turbo %s: %s F32 conv3d+unpatchify %dx%dx%d, RGB8 OK\n",
                ggml_backend_name(backend), real ? "real-EMA-final" : "synthetic", W, H, T);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

void synthetic(ggml_backend_t backend, int T) {
    constexpr int W = 2, H = 3, IC = 2;
    std::vector<float> input(size_t(W)*H*T*IC), weights(K*K*K*IC*OC), bias(OC);
    for (size_t i = 0; i < input.size(); ++i) { input[i] = float(int(i%19)-9)/16.0f; }
    for (size_t i = 0; i < weights.size(); ++i) { weights[i] = float(int(i%17)-8)/64.0f; }
    for (size_t i = 0; i < bias.size(); ++i) { bias[i] = float(int(i%5)-2)/32.0f; }
    run_case(backend, W, H, T, IC, input, weights, bias, false, T == 3 ? 1 : 4);
}

void checkpoint(ggml_backend_t backend, const std::string & manifest, bool full) {
    constexpr int IC = 64;
    auto specs = llama_magi2::turbo_decoder_parameter_specs();
    size_t total_bytes = 0;
    for (const auto & spec : specs) {
        size_t bytes = sizeof(float);
        for (auto d : spec.shape) { bytes *= d; }
        total_bytes += bytes;
    }
    require(specs.size() == 80 && total_bytes == 428491568, "EMA decoder schema");
    if (!full) {
        specs.erase(std::remove_if(specs.begin(), specs.end(), [](const auto & spec) {
            return spec.name != weight_name && spec.name != bias_name;
        }), specs.end());
    }
    const auto source = ssd::store::source_index::open_safetensors(manifest, {}, specs);
    if (!source) { std::fprintf(stderr, "%s\n", source.error.c_str()); std::exit(1); }
    std::vector<float> weights(IC*OC*K*K*K), bias(OC);
    // Use the shared verified resident read seam; no private checkpoint reader.
    const auto read = [&](const char * name, std::vector<float> & data) {
        const size_t bytes = data.size()*sizeof(float);
        require(source.value->read_resident(name, bytes, 0, data.data(), bytes), "verified resident read");
    };
    read(weight_name, weights); read(bias_name, bias);
    std::vector<float> x(2*IC, 0.0f);
    x[0] = 0.25f; x[1] = -0.5f;
    x[126] = 0.75f; x[127] = 1.0f;
    run_case(backend, 1, 1, 2, IC, x, weights, bias, true);
}
} // namespace

int main(int argc, char ** argv) {
    std::string device, manifest;
    bool full = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i+1 < argc && device.empty()) { device = argv[++i]; }
        else if (std::strcmp(argv[i], "--manifest") == 0 && i+1 < argc && manifest.empty()) { manifest = argv[++i]; }
        else if (std::strcmp(argv[i], "--full-manifest") == 0 && i+1 < argc && manifest.empty()) { manifest = argv[++i]; full = true; }
        else { std::fprintf(stderr, "usage: %s [--device <name>] [--manifest <path> | --full-manifest <path>]\n", argv[0]); return 1; }
    }
    ggml_backend_t backend = nullptr;
    if (device.empty() || device == "CPU") {
        backend = ggml_backend_cpu_init();
    } else {
        ggml_backend_load_all();
        backend = ggml_backend_init_by_name(device.c_str(), nullptr);
    }
    require(backend != nullptr, "requested backend unavailable");
    if (ggml_backend_is_cpu(backend)) { ggml_backend_cpu_set_n_threads(backend, 1); }
    synthetic(backend, 1);
    synthetic(backend, 3);
    if (!manifest.empty()) { checkpoint(backend, manifest, full); }
    ggml_backend_free(backend);
    return 0;
}
