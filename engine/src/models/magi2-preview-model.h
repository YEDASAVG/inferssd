// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-ssd/store/index.h"
#include "ggml-ssd/store/expert-layout.h"
#include "ggml-backend.h"

#include <memory>
#include <string>
#include <vector>

struct llama_ssd_context;
struct llama_ssd_options;
struct llama_ssd_executor_group;
struct llama_ssd_resident_read_receipt;

// The original Preview transformer, not the Qwen encoder or AV decoders.
// Header declarations are raw Safetensors row-major shapes. Expert metadata
// tensors below instead describe the shared runtime's logical input-inner shape.
struct llama_magi2_preview_schema {
    std::vector<ssd::store::safetensor_expert_tensor> experts;
    std::vector<ssd::store::safetensor_resident_tensor> resident;
    uint64_t resident_bytes = 0;
};

const llama_magi2_preview_schema & llama_magi2_preview_tensor_schema();

// Model-load phase for the native engine. This is intentionally not an alternate
// inference/session executor: graph construction and request dispatch must use
// llama_context and its existing SSD scheduler, runtime and host admission.
// The caller owns the backends and destroys all contexts/graphs before weights.
class llama_magi2_preview_model {
public:
    // Validates the pinned Preview geometry in the real manifest/shards and
    // creates metadata-only expert tensors. No expert or resident payload read.
    static std::unique_ptr<llama_magi2_preview_model> open(const std::string & manifest);
    ~llama_magi2_preview_model();

    llama_magi2_preview_model(const llama_magi2_preview_model &) = delete;
    llama_magi2_preview_model & operator=(const llama_magi2_preview_model &) = delete;

    // Use at the existing llama_context SSD-owner construction boundary, not
    // alongside another runtime. It owns a reference to the same validated
    // source index, even if context initialization fails midway.
    std::unique_ptr<llama_ssd_context> make_runtime(const llama_ssd_options & options) const;
    // Call once at the existing native context's expert-group construction
    // boundary, after backend attachment. All 36 layers share one executor
    // and its cache/read-ring lifetime across every denoising graph/step.
    void bind_experts(llama_ssd_context & runtime, llama_ssd_executor_group & group, uint64_t epoch) const;
    const std::vector<ssd::store::expert_layout::routed_layer> & routed_layers() const noexcept { return routed_; }
    ssd::store::source_view source() const noexcept { return source_->view(); }

    // Allocate and first-touch real resident weights under the existing context
    // host ledger. Call after attaching the context's target backend, before
    // graph allocation or requests. No payload is loaded for the expert roles.
    // The caller selects an existing ggml buffer type; there is no new policy.
    void materialize(llama_ssd_context & runtime, ggml_backend_t cpu,
            ggml_backend_buffer_type_t resident_type);
    bool materialized() const noexcept { return bool(resident_buffer_) && !probe_l0_l1_target_; }
    // Explicit experimental entry. Normal session open still calls materialize
    // and stock denoiser refuses a fixed-adapter-only model.
    void materialize_l0_l1_probe_fixed(llama_ssd_context & runtime, ggml_backend_t cpu,
            ggml_backend_t target, llama_ssd_resident_read_receipt & receipt);
    const ssd::store::source_index * l0_l1_probe_source() const noexcept {
        return probe_l0_l1_target_ && resident_buffer_ ? source_.get() : nullptr;
    }
    ggml_backend_t l0_l1_probe_target() const noexcept { return probe_l0_l1_target_; }
    ggml_tensor * resident(const char * name) const noexcept;
    size_t resident_buffer_bytes() const noexcept { return resident_buffer_ ? ggml_backend_buffer_get_size(resident_buffer_.get()) : 0; }

private:
    llama_magi2_preview_model();
    void materialize_specs(llama_ssd_context & runtime, ggml_backend_t cpu,
            ggml_backend_buffer_type_t resident_type,
            const std::vector<ssd::store::safetensor_resident_tensor> & specs,
            llama_ssd_resident_read_receipt * receipt = nullptr);
    ggml_backend_t probe_l0_l1_target_ = nullptr;
    std::string manifest_;
    std::shared_ptr<ssd::store::source_index> source_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> expert_ctx_;
    std::vector<ssd::store::expert_layout::routed_layer> routed_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> resident_ctx_;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> resident_buffer_;
};
