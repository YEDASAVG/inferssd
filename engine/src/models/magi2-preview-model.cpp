// SPDX-License-Identifier: Apache-2.0
#include "magi2-preview-model.h"

#if defined(LLAMA_SSD_STORE)
#include "ssd/options.h"
#include "ssd/resident-tensors.h"
#include "ssd/resident-window-native.h"
#include "magi2-preview-l0-l1-partition.h"
#include "magi2-transformer.h"
#include "ggml-cpu/ssd/api.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace {
constexpr uint32_t width = llama_magi2::preview_hidden;
constexpr int layer_count = llama_magi2::preview_layers, routed_first = 2, routed_end = layer_count - 2;

llama_magi2_preview_schema make_schema() {
    llama_magi2_preview_schema result;
    const auto add = [&](std::string name, const char * dtype, std::initializer_list<uint32_t> shape) {
        uint64_t bytes = std::string(dtype) == "F32" ? 4 : 2;
        for (auto n : shape) { bytes *= n; }
        result.resident_bytes += bytes;
        result.resident.push_back({std::move(name), shape, dtype});
    };
    for (int layer = 0; layer < layer_count; ++layer) {
        // Use the block builder's exact source declarations; the resident
        // loader must never maintain a second schema for these operators.
        auto block = llama_magi2::preview_block_parameter_specs(layer);
        for (auto & spec : block) {
            uint64_t bytes = spec.dtype == "F32" ? 4 : 2;
            for (auto n : spec.shape) { bytes *= n; }
            result.resident_bytes += bytes;
            result.resident.push_back(std::move(spec));
        }
        auto experts = llama_magi2::preview_block_expert_specs(layer);
        if (experts.empty()) { continue; }
        // Runtime ABI is UP, GATE, DOWN, independent of checkpoint order.
        const auto stem = "block.layers." + std::to_string(layer) + ".mlp.moe_mlp.";
        for (const char * role : {"W_up", "W_gate", "W_down"}) {
            const auto it = std::find_if(experts.begin(), experts.end(),
                [&](const auto & spec) { return spec.name == stem + role; });
            if (it == experts.end()) { throw std::runtime_error("MAGI-2 missing block expert declaration"); }
            result.experts.push_back(std::move(*it));
        }
    }
    for (const auto & modality : {std::pair<const char *, uint32_t>{"video", 48},
            {"audio", 64}, {"text", 5120}}) {
        const auto p = "pre_adapter." + std::string(modality.first) + "_embedder";
        add(p + ".weight", "F32", {4 * width, modality.second});
        add(p + ".bias", "F32", {4 * width});
    }
    add("pre_adapter.rope.bands", "F32", {16});
    for (const auto & modality : {std::pair<const char *, uint32_t>{"video", 48}, {"audio", 64}}) {
        add("post_adapter.final_linear_" + std::string(modality.first) + ".weight", "F32", {modality.second, 4 * width});
        add("post_adapter.final_norm_" + std::string(modality.first) + ".weight", "F32", {4 * width});
    }
    return result;
}

ggml_context * metadata_context(size_t n) {
    auto * ctx = ggml_init({ggml_tensor_overhead() * (n + 1), nullptr, true});
    if (!ctx) { throw std::runtime_error("MAGI-2 tensor metadata allocation failed"); }
    return ctx;
}


} // namespace

const llama_magi2_preview_schema & llama_magi2_preview_tensor_schema() {
    static const auto schema = make_schema();
    return schema;
}

llama_magi2_preview_model::llama_magi2_preview_model()
    : expert_ctx_(nullptr, ggml_free), resident_ctx_(nullptr, ggml_free),
      resident_buffer_(nullptr, ggml_backend_buffer_free) {}
llama_magi2_preview_model::~llama_magi2_preview_model() = default;

std::unique_ptr<llama_magi2_preview_model> llama_magi2_preview_model::open(const std::string & manifest) {
    const auto & schema = llama_magi2_preview_tensor_schema();
    auto opened = ssd::store::source_index::open_safetensors(manifest, schema.experts, schema.resident,
            /*allow_nvfp4=*/true);
    if (!opened) { throw std::runtime_error("MAGI-2 Preview model source: " + opened.error); }

    auto model = std::unique_ptr<llama_magi2_preview_model>(new llama_magi2_preview_model());
    model->manifest_ = manifest;
    model->source_ = std::move(opened.value);
    model->expert_ctx_.reset(metadata_context(schema.experts.size()));
    for (int layer = routed_first; layer < routed_end; ++layer) {
        ssd::store::expert_layout::routed_layer record{layer, {}, (1u << SSD_EXPERT_ROLES) - 1u};
        for (int role = 0; role < SSD_EXPERT_ROLES; ++role) {
            const auto & spec = schema.experts[size_t(layer - routed_first) * SSD_EXPERT_ROLES + size_t(role)];
            if (spec.name.size() >= GGML_MAX_NAME) { throw std::runtime_error("MAGI-2 expert tensor name too long"); }
            // Logical ggml geometry, not raw Safetensors orientation. All roles
            // declare output-inner original storage in the shared expert layout.
            auto * tensor = ggml_new_tensor_3d(model->expert_ctx_.get(), GGML_TYPE_BF16,
                    spec.first, spec.second, spec.experts);
            record.role[role] = ggml_set_name(tensor, spec.name.c_str());
        }
        model->routed_.push_back(record);
    }
    return model;
}

std::unique_ptr<llama_ssd_context> llama_magi2_preview_model::make_runtime(const llama_ssd_options & options) const {
    return std::make_unique<llama_ssd_context>(options, source_, manifest_);
}

void llama_magi2_preview_model::bind_experts(llama_ssd_context & runtime, llama_ssd_executor_group & group,
        uint64_t epoch) const {
    if (runtime.source_owner.get() != source_.get() || !group.executors.empty() ||
            !runtime.additional_devices.empty()) {
        throw std::runtime_error("MAGI-2 Preview needs one context-owned expert group and source");
    }
    group.add(epoch, routed_, runtime.settings, runtime.services, runtime.sources);
}

void llama_magi2_preview_model::materialize(llama_ssd_context & runtime, ggml_backend_t cpu,
        ggml_backend_buffer_type_t resident_type) {
    materialize_specs(runtime, cpu, resident_type, llama_magi2_preview_tensor_schema().resident);
}

void llama_magi2_preview_model::materialize_l0_l1_probe_fixed(llama_ssd_context & runtime,
        ggml_backend_t cpu, ggml_backend_t target, llama_ssd_resident_read_receipt & receipt) {
    using namespace ssd::resident;
    if (!target || !cpu || target==cpu || runtime.source_owner.get()!=source_.get() || resident_buffer_) {
        throw std::runtime_error("L0/L1 probe requires one fresh native source/backend");
    }
    const auto buft=ggml_backend_get_default_buffer_type(target);
    if (!registry_store_certificate(target,buft,blocking_store::metal_shared_store) &&
        !registry_store_certificate(target,buft,blocking_store::cuda_blocking_store)) {
        throw std::runtime_error("L0/L1 probe requires exact same-build blocking store certificate");
    }
    const auto parts=llama_magi2::partition_preview_l0_l1(llama_magi2_preview_tensor_schema());
    // Original complete source was opened once, includes L0, L1 and experts.
    // Only the existing materialization subset changes, never checkpoint reads.
    materialize_specs(runtime,cpu,buft,parts.fixed,&receipt);
    if (receipt.read_bytes!=parts.fixed_bytes || receipt.tensors!=11 ||
        receipt.read_calls!=70 || !receipt.buffer_bytes || receipt.buffer_bytes>receipt.admitted_bytes) {
        throw std::runtime_error("fixed resident receipt mismatch");
    }
    probe_l0_l1_target_=target;
}

void llama_magi2_preview_model::materialize_specs(llama_ssd_context & runtime, ggml_backend_t cpu,
        ggml_backend_buffer_type_t resident_type,
        const std::vector<ssd::store::safetensor_resident_tensor> & specs,
        llama_ssd_resident_read_receipt * receipt) {
    if (resident_buffer_ || runtime.source_owner.get() != source_.get() || !cpu || !resident_type) {
        throw std::runtime_error("MAGI-2 materialization needs its model's native SSD context and one resident buffer type");
    }
    const auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    const auto get = reinterpret_cast<ssd::cpu::get_api_v2>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_ssd_api_v2"));
    const auto * api = get ? get() : nullptr;
    if (!ssd::cpu::valid(api)) { throw std::runtime_error("MAGI-2 needs the shared CPU SSD admission API"); }

    const bool host = ggml_backend_buft_is_host(resident_type);
    auto * dev = ggml_backend_buft_get_device(resident_type);
    const auto & services = runtime.services_for(dev);
    if (!host && (!dev || !services.gpu)) {
        throw std::runtime_error("attach the resident GPU to the native SSD context before MAGI-2 materialization");
    }
    auto loaded = llama_ssd_materialize_resident_set(*source_, specs, resident_type,
            [&](uint64_t host_bytes, uint64_t device_bytes) {
                return api->take_room(nullptr, &runtime.settings, &services, host_bytes, device_bytes, UINT64_MAX);
            },
            [&] { if (services.host) { (void) services.host->note_known_memory_change(); } },nullptr,receipt);
    resident_ctx_ = std::move(loaded.ctx);
    resident_buffer_ = std::move(loaded.buffer);
}

ggml_tensor * llama_magi2_preview_model::resident(const char * name) const noexcept {
    return resident_ctx_ && name ? ggml_get_tensor(resident_ctx_.get(), name) : nullptr;
}
#endif // LLAMA_SSD_STORE
