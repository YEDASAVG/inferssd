// SPDX-License-Identifier: Apache-2.0
#include "magi2-audio-decoder.h"
#include "magi2-audio-output.h"
#include "ggml.h"

#include <array>

namespace llama_magi2 {
namespace {
constexpr const char * root = "pretransform.model.decoder.layers.";

bool valid(const ggml_tensor * x) {
    return x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
            ggml_is_matrix(x) && x->ne[0] > 0 && x->ne[1] > 0;
}

ggml_tensor * snake(ggml_context * ctx, ggml_tensor * x,
        const audio_parameter_lookup & lookup, const std::string & prefix) {
    if (!valid(x)) { return nullptr; }
    return llama_magi2_build_audio_snake(ctx,x,lookup(prefix+".alpha"),lookup(prefix+".beta"));
}

ggml_tensor * conv(ggml_context * ctx, ggml_tensor * x,
        const audio_parameter_lookup & lookup, const std::string & prefix,
        int64_t cout, int64_t kernel, int dilation, bool bias, int64_t tile) {
    if (!valid(x)) { return nullptr; }
    auto * v=lookup(prefix+".weight_v");
    auto * g=lookup(prefix+".weight_g");
    auto * b=bias ? lookup(prefix+".bias") : nullptr;
    if (!v || v->ne[0] != kernel || v->ne[1] != x->ne[1] || v->ne[2] != cout ||
            v->ne[3] != 1 || (bias && !b)) { return nullptr; }
    return llama_magi2_build_audio_conv_bias(ctx,x,v,g,b,dilation,tile);
}

ggml_tensor * residual(ggml_context * ctx, ggml_tensor * x,
        const audio_parameter_lookup & lookup, const std::string & p, int dilation, int64_t tile) {
    if (!valid(x)) { return nullptr; }
    auto * y=snake(ctx,x,lookup,p+".0");
    y=conv(ctx,y,lookup,p+".1",x->ne[1],7,dilation,true,tile);
    y=snake(ctx,y,lookup,p+".2");
    y=conv(ctx,y,lookup,p+".3",x->ne[1],1,1,true,tile);
    return y && ggml_are_same_shape(x,y) ? ggml_add(ctx,y,x) : nullptr;
}

ggml_tensor * up(ggml_context * ctx, ggml_tensor * x, int block,
        const audio_parameter_lookup & lookup, int64_t tile) {
    constexpr std::array<int,6> c{2048,1024,512,256,128,128};
    constexpr std::array<int,5> stride{8,8,4,4,2};
    if (!valid(x) || x->ne[1]!=c[size_t(block)]) { return nullptr; }
    const auto p=std::string(root)+std::to_string(block+1)+".layers.";
    auto * v=lookup(p+"1.weight_v");
    auto * g=lookup(p+"1.weight_g");
    auto * b=lookup(p+"1.bias");
    if (!v || v->ne[0]!=2*stride[size_t(block)] || v->ne[1]!=c[size_t(block+1)] ||
            v->ne[2]!=c[size_t(block)] || v->ne[3]!=1) { return nullptr; }
    x=llama_magi2_build_audio_upsample(ctx,x,lookup(p+"0.alpha"),lookup(p+"0.beta"),
            v,g,b,stride[size_t(block)]);
    constexpr std::array<int,3> dilations{1,3,9};
    for (int i=0;i<3;++i) {
        x=residual(ctx,x,lookup,p+std::to_string(i+2)+".layers",dilations[size_t(i)],tile);
        if (!x) { return nullptr; }
    }
    return x;
}
} // namespace

ggml_tensor * build_magi2_audio_stage(ggml_context * ctx, ggml_tensor * x,
        magi2_audio_stage stage, const audio_parameter_lookup & lookup, int64_t tile) {
    if (!ctx || !valid(x) || !lookup || tile<=0) { return nullptr; }
    switch (stage) {
        case magi2_audio_stage::input:
            return x->ne[1]==64 ? conv(ctx,x,lookup,std::string(root)+"0",2048,7,1,true,tile) : nullptr;
        case magi2_audio_stage::up0: return up(ctx,x,0,lookup,tile);
        case magi2_audio_stage::up1: return up(ctx,x,1,lookup,tile);
        case magi2_audio_stage::up2: return up(ctx,x,2,lookup,tile);
        case magi2_audio_stage::up3: return up(ctx,x,3,lookup,tile);
        case magi2_audio_stage::up4: return up(ctx,x,4,lookup,tile);
        case magi2_audio_stage::output:
            if (x->ne[1]!=128) { return nullptr; }
            x=snake(ctx,x,lookup,std::string(root)+"6");
            // Official final_tanh=false, no bias, no bottleneck transform.
            return conv(ctx,x,lookup,std::string(root)+"7",2,7,1,false,tile);
        default: return nullptr;
    }
}

} // namespace llama_magi2
