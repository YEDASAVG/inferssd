// SPDX-License-Identifier: Apache-2.0
// Normalize expert tensor headers into the same immutable bounded source index as GGUF and external aliases.
#include "parser.h"
#include "../settings/json.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

namespace c0 {
namespace {
using ssd::json::node;
constexpr uint64_t max_header_bytes = 100000000;
constexpr uint64_t max_manifest_bytes = 10000000;
uint64_t element_bytes(const std::string & dtype) {
    if (dtype == "F32") { return 4; }
    if (dtype == "BF16" || dtype == "F16") { return 2; }
    if (dtype == "U8" || dtype == "F8_E4M3") { return 1; }
    throw std::runtime_error("unsupported Safetensors type " + dtype);
}

const node & field(const node & object, const std::string & name, char type) {
    if (object.type != 'o') { throw std::runtime_error("Safetensors expected an object for " + name); }
    const auto it = object.object.find(name);
    if (it == object.object.end() || it->second.type != type) {
        throw std::runtime_error("Safetensors missing or invalid field " + name);
    }
    return it->second;
}

uint64_t number(const node & n) {
    uint64_t value = 0;
    const auto * last = n.text.data() + n.text.size();
    const auto parsed = std::from_chars(n.text.data(), last, value);
    if (n.type != 'd' || parsed.ec != std::errc{} || parsed.ptr != last) {
        throw std::runtime_error("Safetensors expected an unsigned integer");
    }
    return value;
}

node read_json(FILE * file, uint64_t bytes, const char * label) {
    std::string text(size_t(bytes), '\0');
    if (bytes == 0 || std::fread(text.data(), 1, text.size(), file) != text.size() ||
            text.front() != '{') {
        throw std::runtime_error(std::string("cannot read Safetensors ") + label);
    }
    auto data = ssd::json::parse(text);
    if (!data || data.value.type != 'o') {
        throw std::runtime_error(std::string("invalid Safetensors ") + label + ": " + data.error);
    }
    return std::move(data.value);
}

struct safetensor_header {
    node metadata;
    uint64_t data_start;
};

safetensor_header read_header(FILE * file, uint64_t file_bytes, const std::string & path) {
    unsigned char prefix[8] = {};
    if (file_bytes < sizeof(prefix) || std::fseek(file, 0, SEEK_SET) != 0 ||
            std::fread(prefix, 1, sizeof(prefix), file) != sizeof(prefix)) {
        throw std::runtime_error("missing Safetensors header: " + path);
    }
    uint64_t header_bytes = 0;
    for (size_t i = 0; i < sizeof(prefix); ++i) { header_bytes |= uint64_t(prefix[i]) << (8 * i); }
    if (header_bytes > max_header_bytes || header_bytes > file_bytes - sizeof(prefix)) {
        throw std::runtime_error("oversize or truncated Safetensors header: " + path);
    }
    return {read_json(file, header_bytes, "header"), sizeof(prefix) + header_bytes};
}

bool same_shape(const node & metadata, const std::string & key, const std::vector<uint32_t> & expected) {
    const auto & shape = field(field(metadata, key, 'o'), "shape", 'a').array;
    if (shape.size() != expected.size()) { return false; }
    for (size_t i = 0; i < shape.size(); ++i) {
        if (number(shape[i]) != expected[i]) { return false; }
    }
    return true;
}
} // namespace

std::vector<description::safetensor_shard> safetensor_shards(const std::string & manifest,
        const std::vector<ssd::store::safetensor_expert_tensor> & tensors,
        const std::vector<ssd::store::safetensor_resident_tensor> & resident, bool allow_nvfp4, bool & nvfp4) {
    if (manifest.empty() || (tensors.empty() && resident.empty())) {
        throw std::runtime_error("Safetensors manifest or tensor list is empty");
    }
    std::unique_ptr<FILE, decltype(&std::fclose)> file(ssd::platform::open_stream(manifest.c_str()), std::fclose);
    uint64_t size = 0;
    if (!file || !ssd::platform::file_size(ssd::platform::stream_fd(file.get()), size) || size > max_manifest_bytes) {
        throw std::runtime_error("invalid Safetensors manifest file");
    }
    const auto metadata = read_json(file.get(), size, "manifest");
    const auto & map = field(metadata, "weight_map", 'o');
    nvfp4 = allow_nvfp4 && std::any_of(tensors.begin(), tensors.end(), [&](const auto & t) {
        return map.object.count(t.name + ".weight") != 0;
    });
    std::map<std::string, description::safetensor_shard> by_file;
    std::map<std::string, safetensor_header> headers;
    std::set<std::string> seen;
    const auto root = std::filesystem::u8path(manifest).parent_path();
    const auto path_for = [&](const std::string & key) {
        const auto & leaf = field(map, key, 's').text;
        const auto path = std::filesystem::u8path(leaf);
        if (leaf.empty() || leaf.find_first_of("/\\\\:") != std::string::npos || leaf.find('\0') != std::string::npos ||
                path.extension() != ".safetensors" || path.filename() != path) {
            throw std::runtime_error("invalid Safetensors shard filename for " + key);
        }
        return (root / path).u8string();
    };
    const auto header_for = [&](const std::string & path) -> const node & {
        auto it = headers.find(path);
        if (it == headers.end()) {
            std::unique_ptr<FILE, decltype(&std::fclose)> opened(ssd::platform::open_stream(path.c_str()), std::fclose);
            uint64_t bytes = 0;
            if (!opened || !ssd::platform::file_size(ssd::platform::stream_fd(opened.get()), bytes)) {
                throw std::runtime_error("cannot read Safetensors resident replacement header");
            }
            it = headers.emplace(path, read_header(opened.get(), bytes, path)).first;
        }
        return it->second.metadata;
    };
    const auto append = [&](const ssd::store::safetensor_resident_tensor & tensor, uint32_t slices) {
        if (tensor.name.empty() || tensor.name.size() >= sizeof(expert_pack_entry::tensor) ||
                tensor.name.find('\0') != std::string::npos || !seen.insert(tensor.name).second ||
                !slices || tensor.shape.empty() || tensor.shape.size() > 4 ||
                (slices != 1 && tensor.shape[0] != slices)) {
            throw std::runtime_error("invalid Safetensors tensor declaration");
        }
        // Validate the product before allocating entries or computing file offsets.
        uint64_t bytes = element_bytes(tensor.dtype);
        for (uint32_t dim : tensor.shape) {
            if (!dim || dim > std::numeric_limits<uint64_t>::max() / bytes) {
                throw std::runtime_error("invalid Safetensors tensor dimensions");
            }
            bytes *= dim;
        }
        std::string name = tensor.name, path = path_for(name);
        const auto & preferred = tensor.preferred_if_same_shape;
        if (!preferred.empty() && preferred != name && map.object.count(preferred)) {
            if (!same_shape(header_for(path), name, tensor.shape)) {
                throw std::runtime_error("Safetensors required resident tensor shape mismatch: " + name);
            }
            const auto candidate = path_for(preferred);
            if (same_shape(header_for(candidate), preferred, tensor.shape)) {
                name = preferred;
                path = candidate;
            }
        }
        auto & shard = by_file[path];
        shard.path = path;
        shard.tensors.push_back({tensor, slices, name});
    };
    for (const auto & tensor : tensors) {
        if (!tensor.experts || tensor.experts > 65536 || !tensor.first || tensor.first > 16384 ||
                !tensor.second || tensor.second > 16384) {
            throw std::runtime_error("invalid Safetensors expert declaration");
        }
        if (!nvfp4) {
            append({tensor.name, {tensor.experts, tensor.first, tensor.second}, "BF16"}, tensor.experts);
            continue;
        }
        const std::string weight = tensor.name + ".weight";
        const std::string blocks = tensor.name + ".weight_scale";
        const std::string scale = tensor.name + ".weight_scale_2";
        const std::string marker = tensor.name + ".comfy_quant";
        const std::string path = path_for(weight);
        if (map.object.count(tensor.name) || tensor.first % 64 || tensor.second % 128 ||
                path_for(blocks) != path || path_for(scale) != path || path_for(marker) != path) {
            throw std::runtime_error("invalid NVFP4 expert layout: " + tensor.name);
        }
        append({weight, {tensor.experts, tensor.second, tensor.first / 2}, "U8"}, tensor.experts);
        append({blocks, {tensor.experts, tensor.second, tensor.first / 16}, "F8_E4M3"}, tensor.experts);
        append({scale, {tensor.experts}, "F32"}, tensor.experts);
        by_file.at(path).nvfp4_markers.emplace_back(marker, tensor.experts);
    }
    for (const auto & tensor : resident) { append(tensor, 1); }
    std::vector<description::safetensor_shard> shards;
    for (auto & entry : by_file) { shards.push_back(std::move(entry.second)); }
    return shards;
}

bool append_safetensor_shard(parser_state & state, const description::safetensor_shard & shard,
        std::vector<expert_pack_entry> & entries, bool direct_required) {
    const int32_t source_idx = int32_t(state.sources.size());
    if (!open_data_source(state, shard.path.c_str(), "Safetensors", false, direct_required)) { return false; }
    const auto & source = state.sources.back();
    const auto header = read_header(source.file, source.file_size, shard.path);
    const auto & metadata = header.metadata;
    const uint64_t data_start = header.data_start;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto & marker : shard.nvfp4_markers) {
        const auto & tensor = field(metadata, marker.first, 'o');
        const auto & shape = field(tensor, "shape", 'a').array;
        const auto & offsets = field(tensor, "data_offsets", 'a').array;
        if (field(tensor, "dtype", 's').text != "U8" || shape.size() != 1 || offsets.size() != 2) {
            throw std::runtime_error("invalid NVFP4 marker tensor: " + marker.first);
        }
        const uint64_t first = number(offsets[0]), end = number(offsets[1]);
        char json[512];
        if (end <= first || end - first != number(shape[0]) || end - first > sizeof(json) ||
                end > source.file_size - data_start || !ssd::platform::pread_exact(
                    ssd::platform::stream_fd(source.file), json, size_t(end - first), data_start + first)) {
            throw std::runtime_error("invalid NVFP4 marker extent: " + marker.first);
        }
        const auto settings = ssd::json::parse(std::string(json, size_t(end - first)));
        if (!settings || field(settings.value, "format", 's').text != "nvfp4" ||
                number(field(settings.value, "num_experts", 'd')) != marker.second) {
            throw std::runtime_error("invalid NVFP4 marker format: " + marker.first);
        }
        ranges.emplace_back(first, end);
    }
    for (const auto & span : shard.tensors) {
        const auto & spec = span.tensor;
        const auto & tensor = field(metadata, span.checkpoint_name, 'o');
        const auto & shape = field(tensor, "shape", 'a').array;
        const auto & offsets = field(tensor, "data_offsets", 'a').array;
        if (field(tensor, "dtype", 's').text != spec.dtype || shape.size() != spec.shape.size() || offsets.size() != 2) {
            throw std::runtime_error("Safetensors tensor shape or type mismatch: " + spec.name);
        }
        const uint64_t first = number(offsets[0]), end = number(offsets[1]);
        uint64_t bytes = element_bytes(spec.dtype);
        for (size_t i = 0; i < shape.size(); ++i) {
            if (number(shape[i]) != spec.shape[i]) {
                throw std::runtime_error("Safetensors tensor dimension mismatch: " + spec.name);
            }
            bytes *= spec.shape[i];  // declaration's product was already validated
        }
        const uint64_t part_bytes = bytes / span.slices;
        if (end < first || end - first != bytes || end > source.file_size - data_start) {
            throw std::runtime_error("Safetensors tensor extent mismatch: " + spec.name);
        }
        ranges.emplace_back(first, end);
        for (uint32_t expert = 0; expert < span.slices; ++expert) {
            expert_pack_entry entry = {};
            std::memcpy(entry.tensor, spec.name.data(), spec.name.size());
            entry.expert_idx = int32_t(expert);
            entry.source_idx = source_idx;
            entry.offset = data_start + first + uint64_t(expert) * part_bytes;
            entry.nbytes = part_bytes;
            entry.alias_source = true;
            entries.push_back(entry);
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) { throw std::runtime_error("overlapping Safetensors expert extents"); }
    }
    return true;
}
} // namespace c0
