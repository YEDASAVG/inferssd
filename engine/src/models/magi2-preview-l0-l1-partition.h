// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "magi2-preview-model.h"
#include <array>
#include <limits>
#include <set>
#include <stdexcept>

namespace llama_magi2 {
// Scoped exact original Preview validation; this never opens or reads a file,
// modifies a checkpoint declaration, or describes a second model.
struct preview_l0_l1_partition {
    using spec = ssd::store::safetensor_resident_tensor;
    std::array<std::vector<spec>,40> layers;
    std::vector<spec> remainder, fixed;
    std::array<uint64_t,40> layer_bytes{};
    uint64_t remainder_bytes = 0, fixed_bytes = 0;
};

inline uint64_t probe_spec_bytes(const preview_l0_l1_partition::spec & t) {
    uint64_t bytes = t.dtype == "F32" ? 4 : (t.dtype == "BF16" ? 2 : 0);
    if (!bytes || t.shape.empty()) { throw std::runtime_error("unsupported original resident extent"); }
    for (auto x : t.shape) {
        if (!x || bytes > std::numeric_limits<uint64_t>::max()/x) { throw std::runtime_error("resident extent overflow"); }
        bytes *= x;
    }
    return bytes;
}
inline preview_l0_l1_partition partition_preview_l0_l1(
        const llama_magi2_preview_schema & declared) {
    preview_l0_l1_partition out;
    std::set<std::string> names;
    std::array<std::string,40> prefix{};
    for (int l=0;l<40;++l) prefix[size_t(l)]="block.layers."+std::to_string(l)+".";
    const auto add = [](uint64_t & base,uint64_t n) {
        if (base > UINT64_MAX - n) { throw std::runtime_error("resident sum overflow"); }
        base += n;
    };
    for (const auto & t : declared.resident) {
        if (!names.insert(t.name).second) { throw std::runtime_error("duplicate original resident identity"); }
        const uint64_t n = probe_spec_bytes(t);
        int group = -1;
        for (int l=0;l<40;++l) {
            if (t.name.compare(0,prefix[size_t(l)].size(),prefix[size_t(l)])==0) { group=l; break; }
        }
        if (group >= 0) {
            out.layers[size_t(group)].push_back(t); add(out.layer_bytes[size_t(group)],n);
        } else {
            out.remainder.push_back(t); add(out.remainder_bytes,n);
            if (t.name.compare(0,12,"pre_adapter.")==0 || t.name.compare(0,13,"post_adapter.")==0) {
                out.fixed.push_back(t); add(out.fixed_bytes,n);
            }
        }
    }
    if (declared.resident.size()!=1227 || declared.resident_bytes!=10674696448ull ||
            out.fixed.size()!=11 || out.fixed_bytes!=262914112ull ||
            out.remainder.size()!=11 || out.remainder_bytes!=out.fixed_bytes) {
        throw std::runtime_error("full exact original resident geometry changed");
    }
    for (int l=0;l<40;++l) {
        const bool dense=l<2 || l>=38;
        if (out.layers[size_t(l)].size()!=size_t(dense?25:31) ||
            out.layer_bytes[size_t(l)]!=(dense?682503480ull:213382456ull)) {
            throw std::runtime_error("full exact original layer resident geometry changed");
        }
    }
    return out;
}
} // namespace llama_magi2
