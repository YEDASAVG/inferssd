// Build the actual MoE frontend graphs using tiny metadata. No model is loaded,
// no model-expert graph is executed. The CPU backend also executes the
// small head-local ID normalization graph against a reference.
#include "llama-graph.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../../src/ssd/cpu-runtime.h"
#include "../../src/ssd/head-router.h"
#include "../../src/models/magi2-transformer.h"
#include "../../src/models/magi2-attention.h"
#include "ggml-ssd/store/index.h"
#include "ggml-ssd/platform/memory.h"
#include "ggml-ssd/gpu/provider.h"

#include <cstdio>
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

static std::set<const ggml_tensor *> graph_dependencies(ggml_cgraph * graph) {
    std::vector<const ggml_tensor *> pending;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) { pending.push_back(ggml_graph_node(graph, i)); }
    std::set<const ggml_tensor *> visited;
    while (!pending.empty()) {
        const ggml_tensor * tensor = pending.back(); pending.pop_back();
        if (!tensor || !visited.insert(tensor).second) { continue; }
        for (const auto * source : tensor->src) { if (source) { pending.push_back(source); } }
        if (tensor->view_src) { pending.push_back(tensor->view_src); }
    }
    return visited;
}

// gate_type: the gate's type where it is not weight_type
static void graph_case(ggml_backend_t cpu, int ntokens, bool prefill, bool decode, const char * label,
        ggml_type weight_type = GGML_TYPE_MXFP4, llm_arch arch = LLM_ARCH_DEEPSEEK41, ggml_type gate_type = GGML_TYPE_COUNT) {
    constexpr int latent = 256, hidden = 512, experts = 20, slots = 8;
    // Metadata-only runtimes: no pool, ring or cache is initialized. Their layout of routed layer 0 places each expert
    // in a file no case reads.
    const auto configured = ssd::settings::parse("", "");
    require(bool(configured), "metadata fixture settings rejected");
    const ssd::runtime_services services;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({ ggml_tensor_overhead() * 3, nullptr, true }), ggml_free);
    require(bool(meta), "metadata context failed");
    ggml_tensor * meta_roles[3] = {
        ggml_new_tensor_3d(meta.get(), weight_type, latent, hidden, experts),
        ggml_new_tensor_3d(meta.get(), gate_type == GGML_TYPE_COUNT ? weight_type : gate_type, latent, hidden, experts),
        ggml_new_tensor_3d(meta.get(), weight_type, hidden, latent, experts) };
    ggml_set_name(meta_roles[0], "blk.0.ffn_up_exps.weight");
    ggml_set_name(meta_roles[1], "blk.0.ffn_gate_exps.weight");
    ggml_set_name(meta_roles[2], "blk.0.ffn_down_exps.weight");
    ssd::store::source_view unread;
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept { *fd = 0; *offset = uint64_t(expert) * bytes; *logical = bytes; return true; };
    const std::vector<ssd::store::expert_layout::routed_layer> routed = { { 0, { meta_roles[0], meta_roles[1], meta_roles[2] } } };
    llama_ssd_executor_group runtime;
    runtime.add(1, routed, configured.value, services, unread);
    llama_ssd_executor_group other_runtime;
    other_runtime.add(2, routed, configured.value, services, unread);
    llm_graph_result result(2048);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_buffer_type_t buffer_types[] = { ggml_backend_cpu_buffer_type() };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(
        ggml_backend_sched_new(backends, buffer_types, 1, 2048, false, false), ggml_backend_sched_free);
    require(bool(scheduler), "CPU scheduler allocation failed");
    llama_adapter_loras loras;
    llm_graph_params params = {};
    params.arch = arch;
    params.hparams.n_embd = latent;
    params.hparams.n_layer = 1;
    params.hparams.n_expert = experts;
    params.hparams.n_expert_used = slots;
    params.hparams.n_head_arr.fill(1);
    params.hparams.n_head_kv_arr.fill(1);
    params.hparams.n_embd_head_k_full = latent;
    params.hparams.n_embd_head_v_full = latent;
    params.hparams.swiglu_clamp_exp.fill(7.0f);
    params.cparams.n_ctx = params.cparams.n_ctx_seq = 128;
    params.cparams.n_batch = params.cparams.n_ubatch = 64;
    params.cparams.n_seq_max = 1;
    params.cparams.causal_attn = true;
    params.ubatch.b_equal_seqs = 1;
    params.ubatch.n_tokens = params.ubatch.n_seq_tokens = ntokens;
    params.ubatch.n_seqs = params.ubatch.n_seqs_unq = 1;
    params.ubatch.data = std::make_shared<llama_ubatch::data_t>();
    params.ubatch.data->seq_id_unq.push_back(0);
    params.ubatch.seq_id_unq = params.ubatch.data->seq_id_unq.data();
    params.gtype = LLM_GRAPH_TYPE_DEFAULT;
    params.sched = scheduler.get();
    params.backend_cpu = cpu;
    params.loras = &loras;
    params.n_outputs = 1;
    params.cpu_sink_prefill = prefill;
    params.cpu_sink_decode = decode;
    params.cpu_sink_runtime = &runtime;
    params.res = &result;

    require(params.allow_reuse(params), "identical graph parameters must reuse");
    auto changed = params;
    changed.cpu_sink_prefill = !changed.cpu_sink_prefill;
    require(!params.allow_reuse(changed), "prefill phase change must reject graph reuse");
    changed = params;
    changed.cpu_sink_decode = !changed.cpu_sink_decode;
    require(!params.allow_reuse(changed), "decode phase change must reject graph reuse");
    changed = params;
    changed.cpu_sink_runtime = &other_runtime;
    require(!params.allow_reuse(changed), "context runtime change must reject graph reuse");
    changed = params;
    ++changed.ubatch.n_tokens;
    require(!params.allow_reuse(changed), "token count change must reject graph reuse");

    llm_graph_context context(params);
    ggml_context * ctx = result.get_ctx();
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, ntokens);
    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, experts, ntokens);
    ggml_tensor * up = ggml_new_tensor_3d(ctx, weight_type, latent, hidden, experts);
    ggml_tensor * gate = ggml_new_tensor_3d(ctx, gate_type == GGML_TYPE_COUNT ? weight_type : gate_type, latent, hidden,
        experts);
    ggml_tensor * down = ggml_new_tensor_3d(ctx, weight_type, hidden, latent, experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    // The Qwen routers read the stream as it is, with no norm of their own: the next layer's router predicts from it.
    const bool qwen = arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_QWEN35MOE;
    const bool predicted = qwen && decode;
    if (predicted) {
        ggml_tensor * next_router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, experts);
        context.cpu_sink_prefetch_hint = context.build_moe_prefetch_hint(input, nullptr, next_router, nullptr,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, experts, 0);
        require(context.cpu_sink_prefetch_hint, "a router without a norm must still predict the next experts");
    }
    ggml_tensor * output = context.build_moe_ffn(input, nullptr, up, gate, down, nullptr,
        experts, slots, LLM_FFN_SILU, true, 1.0f, qwen ? LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX :
        LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, 0, logits);
    ggml_build_forward_expand(result.get_gf(), output);
    require(output->type == GGML_TYPE_F32 && output->ne[0] == latent && output->ne[1] == ntokens &&
            output->ne[2] == 1 && output->ne[3] == 1, "MoE output shape mismatch");
    if (ntokens == 0) {
        require(ggml_nelements(output) == 0 && result.cpu_sink_nodes.empty(),
                "empty output pruning must not construct an expert executor");
        const auto dependencies = graph_dependencies(result.get_gf());
        require(!dependencies.count(up) && !dependencies.count(gate) && !dependencies.count(down),
                "empty FFN retained expert payload dependencies");
        std::printf("case=%s tokens=0 cpu_custom=0 status=PASS\n", label);
        return;
    }
    // a decode ubatch of several rows (a draft to verify) runs through the sink's decode, as one run of its rows
    const bool use_sink = prefill || decode;
    const auto dependencies = graph_dependencies(result.get_gf());
    if (use_sink) {
        require(output->op == GGML_OP_CUSTOM && result.cpu_sink_nodes.size() == 1, "missing CPU custom node");
        const auto & descriptor = *result.cpu_sink_nodes[0];
        require(descriptor.runtime == &runtime.primary() && descriptor.prefill == prefill,
                "custom node lost its context runtime or execution phase");
        require(qwen ? descriptor.activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU :
                descriptor.activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP && descriptor.activation.swiglu_limit == 7.0f,
                "custom node carries another activation than the model's");
        require(descriptor.layer == 0, "custom node names another layer than its routed layer");
        // a prompt pass's CPU workspace is reserved for this many routes a token (reserve_pass)
        require(descriptor.slots == slots, "custom node carries another route count than its expert IDs");
        require(ggml_backend_sched_get_tensor_backend(scheduler.get(), output) == cpu, "custom node not assigned to CPU");
        require(bool(output->src[4]) == predicted, "the custom node must carry the prediction it was given");
        if (predicted) {
            require(output->src[4]->type == GGML_TYPE_I32 && output->src[4]->ne[0] == slots &&
                    output->src[4]->ne[1] == ntokens, "the prediction must rank as many experts as the router selects, a row each");
        }
        require(output->src[0] && output->src[1] && output->src[2] && !output->src[3], "custom node source count mismatch");
        for (int source = 0; source < 3; ++source) {
            require(ggml_is_contiguous(output->src[source]), "custom node input must be contiguous");
        }
        require(output->src[0]->type == GGML_TYPE_F32 && output->src[0]->ne[0] == latent &&
                ggml_nelements(output->src[0]) == latent * ntokens, "latent input shape mismatch");
        require(output->src[1]->type == GGML_TYPE_I32 && output->src[1]->ne[0] == slots &&
                output->src[1]->ne[1] == ntokens, "token-major expert IDs shape mismatch");
        require(output->src[2]->type == GGML_TYPE_F32 && output->src[2]->ne[0] == 1 &&
                output->src[2]->ne[1] == slots && output->src[2]->ne[2] == ntokens, "token-major weights shape mismatch");
        require(!dependencies.count(up) && !dependencies.count(gate) && !dependencies.count(down),
                "expert payload leaked into CPU sink graph dependencies");
    } else {
        require(result.cpu_sink_nodes.empty() && output->op != GGML_OP_CUSTOM, "a disabled sink built a CPU sink node");
        require(dependencies.count(up) && dependencies.count(gate) && dependencies.count(down),
                "legacy expert graph dependencies are missing");
    }
    require(!runtime.primary().sink && !runtime.primary().prefill.context && !other_runtime.primary().sink,
            "graph construction unexpectedly initialized an executor");
    const std::vector<ssd::store::expert_layout::routed_layer> remaining = {
        { 1, { meta_roles[0], meta_roles[1], meta_roles[2] } },
        { 2, { meta_roles[0], meta_roles[1], meta_roles[2] } },
    };
    runtime.add(1, remaining, configured.value, services, unread);
    require(runtime.by_layer[0] != runtime.by_layer[1] && runtime.by_layer[1] == runtime.by_layer[2],
            "a routed layer must borrow the executor that owns it");
    require(!runtime.can_prefetch_after(0) && runtime.can_prefetch_after(1),
            "read-ahead must stay on the owning device");

    std::printf("case=%s tokens=%d cpu_custom=%d nodes=%d status=PASS\n",
        label, ntokens, use_sink ? 1 : 0, ggml_graph_n_nodes(result.get_gf()));
}

static void multihead_graph_case(ggml_backend_t cpu) {
    constexpr int32_t width = 256, expansion = 1280, heads = 12, per_head = 256, rows = 5, slots = 6;
    llm_graph_result result(2048);
    auto * ctx = result.get_ctx();
    auto * local = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, slots, heads, rows);
    ggml_tensor * flat = llama_ssd_flatten_head_expert_ids(ctx, local, per_head);
    require(flat->ne[0] == slots && flat->ne[1] == heads * rows && flat->type == GGML_TYPE_I32,
        "flattened head-expert routes shape");
    ggml_build_forward_expand(result.get_gf(), flat);
    std::vector<int32_t> ids(size_t(slots) * heads * rows), flattened(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) { ids[i] = int32_t((23 * i) % (per_head + 2)) - 1; }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx, cpu), ggml_backend_buffer_free);
    require(bool(buffer), "no route normalization buffer");
    ggml_backend_tensor_set(local, ids.data(), 0, ids.size() * sizeof(int32_t));
    require(ggml_backend_graph_compute(cpu, result.get_gf()) == GGML_STATUS_SUCCESS, "head-expert normalization failed");
    ggml_backend_tensor_get(flat, flattened.data(), 0, flattened.size() * sizeof(int32_t));
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t head = int32_t(i / slots) % heads;
        const int32_t expected = ids[i] < 0 || ids[i] >= per_head ? -1 : head * per_head + ids[i];
        require(flattened[i] == expected, "a head-local ID reached another head or the wrong row");
    }

    llm_graph_result expert_graph(2048);
    ctx = expert_graph.get_ctx();
    ggml_tensor * roles[] = {
        ggml_set_name(ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, width, expansion, heads * per_head), "up"),
        ggml_set_name(ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, width, expansion, heads * per_head), "gate"),
        ggml_set_name(ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, expansion, width, heads * per_head), "down"),
    };
    const auto config = ssd::settings::parse("", "");
    require(bool(config), "multihead graph settings");
    const ssd::runtime_services services;
    ssd::store::source_view metadata;
    metadata.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept { *fd = 0; *offset = uint64_t(expert) * bytes; *logical = bytes; return true; };
    llama_ssd_cpu_sink_runtime runtime(1, {{0, { roles[0], roles[1], roles[2] }, 7}}, config.value, services, metadata);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_buffer_type_t types[] = { ggml_backend_cpu_buffer_type() };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(
        ggml_backend_sched_new(backends, types, 1, 2048, false, false), ggml_backend_sched_free);
    require(bool(scheduler), "multihead graph scheduler");
    const auto activation = ssd_cpu_sink_activation{SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16, 0, 0, 7, nullptr, 0};
    auto * output = llama_ssd_multihead_expert_graph_node(ctx, scheduler.get(), cpu, expert_graph.cpu_sink_nodes,
        runtime, 0, activation, per_head, ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, width, heads, rows),
        ggml_new_tensor_3d(ctx, GGML_TYPE_I32, slots, heads, rows), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, slots, heads, rows));
    ggml_build_forward_expand(expert_graph.get_gf(), output);
    const auto nodes = graph_dependencies(expert_graph.get_gf());
    require(output->ne[0] == width && output->ne[1] == heads && output->ne[2] == rows &&
        !nodes.count(roles[0]) && !nodes.count(roles[1]) && !nodes.count(roles[2]) &&
        expert_graph.cpu_sink_nodes.size() == 1 && expert_graph.cpu_sink_nodes.front()->prefill &&
        expert_graph.cpu_sink_nodes.front()->runtime == &runtime, "multihead graph did not use one shared prefill node");
    require(output->view_src && output->view_src->op == GGML_OP_CUSTOM &&
        output->view_src->ne[1] == heads * rows && output->view_src->src[1]->ne[1] == heads * rows &&
        ggml_backend_sched_get_tensor_backend(scheduler.get(), output->view_src) == cpu,
        "multihead graph changed row shape or did not assign the shared node");
    std::printf("SSD_MULTIHEAD_ROUTE_GRAPH_PASS heads=%d experts_per_head=%d slots=%d rows=%d\n", heads, per_head, slots, rows);
}

static void head_router_case(ggml_backend_t cpu) {
    constexpr int width = 4, heads = 3, rows = 5, experts = 7, slots = 3;
    constexpr float scale = 4.9f;
    llm_graph_result result(2048);
    auto * ctx = result.get_ctx();
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads, rows);
    auto * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, experts, heads);
    auto * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, experts, heads);
    const auto routed = llama_ssd::build_head_routes(ctx, x, gate, bias, slots, llama_ssd::router_score::sigmoid, true, scale);
    require(routed.ids->ne[0] == slots && routed.ids->ne[1] == heads && routed.ids->ne[2] == rows &&
            ggml_are_same_shape(routed.ids, routed.weights), "head router returned the wrong route geometry");
    ggml_build_forward_expand(result.get_gf(), routed.ids);
    ggml_build_forward_expand(result.get_gf(), routed.weights);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx, cpu), ggml_backend_buffer_free);
    require(bool(buffer), "head router graph buffers");
    float inputs[width * heads * rows], matrices[width * experts * heads], biases[experts * heads];
    for (int i = 0; i < width * heads * rows; ++i) { inputs[i] = std::sin(float(i) * 1.09f) * .31f; }
    for (int i = 0; i < width * experts * heads; ++i) { matrices[i] = std::cos(float(i) * 2.21f) * .43f; }
    for (int i = 0; i < experts * heads; ++i) { biases[i] = (float(i % experts) - 3) * .02f * (i % 2 ? -1 : 1); }
    ggml_backend_tensor_set(x, inputs, 0, sizeof(inputs));
    ggml_backend_tensor_set(gate, matrices, 0, sizeof(matrices));
    ggml_backend_tensor_set(bias, biases, 0, sizeof(biases));
    require(ggml_backend_graph_compute(cpu, result.get_gf()) == GGML_STATUS_SUCCESS, "native head router graph failed");
    int32_t ids[slots * heads * rows];
    float weights[slots * heads * rows];
    ggml_backend_tensor_get(routed.ids, ids, 0, sizeof(ids));
    ggml_backend_tensor_get(routed.weights, weights, 0, sizeof(weights));
    for (int row = 0; row < rows; ++row) {
        for (int head = 0; head < heads; ++head) {
            float p[experts], q[experts];
            int picked[experts];
            for (int e = 0; e < experts; ++e) {
                double logit = 0;
                for (int d = 0; d < width; ++d) {
                    logit += double(inputs[(row * heads + head) * width + d]) *
                        matrices[(head * experts + e) * width + d];
                }
                p[e] = float(1.0 / (1.0 + std::exp(-logit)));
                q[e] = p[e] + biases[head * experts + e];
                picked[e] = e;
            }
            std::sort(picked, picked + experts, [&](int a, int b) { return q[a] > q[b]; });
            float sum = 0;
            for (int j = 0; j < slots; ++j) { sum += p[picked[j]]; }
            for (int j = 0; j < slots; ++j) {
                const int i = (row * heads + head) * slots + j;
                require(ids[i] >= 0 && ids[i] < experts &&
                    std::find(picked, picked + slots, ids[i]) != picked + slots &&
                    std::abs(weights[i] - scale * p[ids[i]] / sum) < 1e-6f,
                    "native router did not select by biased score and weight by unbiased score");
            }
        }
    }
    std::puts("SSD_HEAD_ROUTER_GRAPH_PASS bias_selects_only=1 normalized_weights=1");
}

// Exercise actual resident router tensors and expert payloads from the same original checkpoint. GGML schedules
// head-local routing, feeds its real output to the same CPU sink node as text, and dispatches SSD expert groups via
// the existing Metal provider. The fixture substitutes only the upstream transformer activation for one layer.
enum class magi2_checkpoint_fixture { router, routed_ffn, layer };

static void checkpoint_head_router_case(ggml_backend_t cpu, const std::string & manifest, const std::string & trace_path,
        magi2_checkpoint_fixture fixture) {
    const bool full_layer = fixture == magi2_checkpoint_fixture::layer;
    const bool full_ffn = fixture == magi2_checkpoint_fixture::routed_ffn;
    constexpr int width = 256, expansion = 1280, heads = 12, experts = 256, rows = 5, slots = 6, layer = 10;
    constexpr float scale = 4.9f;
    const std::string layer_prefix = "block.layers.10.mlp", prefix = layer_prefix + ".moe_mlp";
    const std::string gate_name = prefix + ".gate", bias_name = prefix + ".router.expert_bias";
    constexpr int hidden_width = width * heads, ffn_width = 1280;
    std::vector<ssd::store::safetensor_resident_tensor> resident = {
        {gate_name, {heads * experts, width}, "F32"},
        {bias_name, {heads * experts}, "F32", bias_name + "_ema"},
    };
    if (full_ffn) {
        resident.push_back({layer_prefix + ".pre_norm.weight", {3 * hidden_width}, "F32"});
        resident.push_back({layer_prefix + ".split_linear.weight", {hidden_width, hidden_width}, "BF16"});
        resident.push_back({layer_prefix + ".merge_linear.weight", {hidden_width, hidden_width}, "BF16"});
        resident.push_back({layer_prefix + ".shared_expert_fc1.weight", {2 * ffn_width, hidden_width}, "BF16"});
        resident.push_back({layer_prefix + ".shared_expert_fc2.weight", {hidden_width, ffn_width}, "BF16"});
        resident.push_back({layer_prefix + ".modality_specific_shared_expert_fc1.weight", {3 * 2 * ffn_width, hidden_width}, "BF16"});
        resident.push_back({layer_prefix + ".modality_specific_shared_expert_fc2.weight", {3 * hidden_width, ffn_width}, "BF16"});
    }
    auto expert_specs = llama_magi2::preview_block_expert_specs(layer);
    if (full_layer) {
        resident = llama_magi2::preview_block_parameter_specs(layer);
    }
    const auto source = ssd::store::source_index::open_safetensors(manifest, expert_specs, resident);
    if (!source) { throw std::runtime_error(source.error); }
    const auto view = source.value->view();
    const auto load_resident = [&](const std::string & name, size_t expected_bytes) {
        int fd = -1; uint64_t offset = 0; size_t bytes = 0;
        require(view.resolve(view.userdata, name.c_str(), 0, expected_bytes, 1, &fd, &offset, &bytes) && bytes == expected_bytes,
            "resident tensor was not found in the verified source index");
        const auto read = ssd_expert_read_of(offset, bytes);
        std::unique_ptr<void, decltype(&ssd::platform::aligned_free)> direct(
            ssd::platform::aligned_alloc_bytes(SSD_EXPERT_READ_UNIT, size_t(read.bytes)), ssd::platform::aligned_free);
        require(direct && ssd::platform::pread_exact(fd, direct.get(), size_t(read.bytes), read.offset), "resident tensor direct read failed");
        std::vector<uint8_t> values(bytes);
        std::memcpy(values.data(), static_cast<const char *>(direct.get()) + read.data_offset, bytes);
        return values;
    };
    std::vector<std::vector<uint8_t>> resident_data;
    for (const auto & spec : resident) {
        size_t bytes = spec.dtype == "F32" ? 4 : 2;
        for (uint32_t dim : spec.shape) { bytes *= dim; }
        resident_data.push_back(load_resident(spec.name, bytes));
    }
    const int in_width = full_layer ? hidden_width * llama_magi2::preview_streams : hidden_width;
    constexpr int64_t phases = 3 * (llama_magi2::preview_head_dim / 8);
    const std::array<int32_t, rows> modality{0, 1, 2, 0, 1};
    std::array<int32_t, rows> g2o{}, o2g{};
    std::array<int64_t, 3> counts{};
    constexpr int64_t sample_offsets[] = {0, 3, rows};
    std::array<float, phases * rows> sin{}, cos{};
    if (full_layer) {
        require(llama_magi2_prepare_row_order(rows, modality.data(), g2o.data(), o2g.data(), counts), "block fixture row order");
        // Two packed samples carrying nonidentical rotary phases on real layer weights.
        constexpr float r[rows][9] = {{0,0,0,2,2,2,2,2,2}, {1,0,0,2,1,1,2,1,1}, {-1,0,0,1,1,1,1,1,1},
            {1,1,0,2,2,2,2,2,2}, {0,0,0,2,1,1,2,1,1}};
        require(llama_magi2_prepare_rotary(llama_magi2::preview_head_dim, rows, &r[0][0], sin.data(), cos.data()),
            "block fixture rotary inputs");
    }
    std::vector<ggml_bf16_t> inputs(size_t(in_width) * rows);
    for (size_t i = 0; i < inputs.size(); ++i) { inputs[i] = ggml_fp32_to_bf16(std::sin(float(i + 1) * .037f) * .7f); }
    auto telemetry = ssd::telemetry::writer::open(trace_path);
    if (!telemetry) { throw std::runtime_error(telemetry.error); }
    struct graph_out {
        std::vector<float> values, weights;
        std::vector<int32_t> ids;
    };
    const auto run = [&](ggml_backend_t gpu, const ssd::gpu::provider_v1 * provider, int ordinal) {
        const auto config = ssd::settings::parse("", "",
            {{"vram.budget", provider ? "auto" : "0"}, {"prefetch.depth", "0"},
             {"place.costs", "cpu_route_us=10000,cpu_fixed_us=1000,gpu_host_route_us=0.25,gpu_host_fixed_us=20,"
                             "gpu_token_us=0.1,drive_gbps=3"}}, "darwin");
        if (!config) { throw std::runtime_error(config.error); }
        auto arbiter = std::make_shared<ssd::host::process_arbiter>();
        auto client = arbiter->make_client();
        if (!client) { throw std::runtime_error(client.error); }
        const ssd::runtime_services services{telemetry.value.get(), nullptr, client.value.get(), provider, ordinal, &view};
        llm_graph_result result(4096);
        auto * ctx = result.get_ctx();
        ssd::store::expert_layout::routed_layer record{layer, {}, 7};
        for (int r = 0; r < 3; ++r) {
            const char * suffix[] = {".W_up", ".W_gate", ".W_down"};
            record.role[r] = ggml_set_name(ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, r == 2 ? expansion : width,
                r == 2 ? width : expansion, heads * experts), (prefix + suffix[r]).c_str());
        }
        llama_ssd_cpu_sink_runtime runtime(1, {record}, config.value, services, view);
        runtime.cache_budget = 64ull << 20;
        ggml_backend_t backends[] = {gpu ? gpu : cpu, cpu};
        ggml_backend_buffer_type_t types[] = {ggml_backend_get_default_buffer_type(backends[0]), ggml_backend_cpu_buffer_type()};
        std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(
            ggml_backend_sched_new(backends, types, gpu ? 2 : 1, 4096, false, false), ggml_backend_sched_free);
        require(bool(scheduler), "checkpoint graph scheduler");
        auto * x = (full_ffn || full_layer) ? ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, in_width, rows) :
            ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, width, heads, rows);
        ggml_set_input(x);
        std::vector<ggml_tensor *> params;
        for (size_t i = 0; i < resident.size(); ++i) {
            const auto & spec = resident[i];
            const ggml_type type = spec.dtype == "F32" ? GGML_TYPE_F32 : GGML_TYPE_BF16;
            auto * t = !full_layer && i == 0 ? ggml_new_tensor_3d(ctx, type, width, experts, heads) :
                !full_layer && i == 1 ? ggml_new_tensor_2d(ctx, type, experts, heads) :
                spec.shape.size() == 1 ? ggml_new_tensor_1d(ctx, type, spec.shape[0]) :
                    ggml_new_tensor_2d(ctx, type, spec.shape[1], spec.shape[0]);
            ggml_set_input(t);
            params.push_back(t);
        }
        auto * gate = full_layer ? nullptr : params[0];
        auto * bias = full_layer ? nullptr : params[1];
        llama_ssd::head_routes routes{};
        ggml_tensor * output = nullptr;
        ggml_tensor * graph_sin = nullptr, * graph_cos = nullptr;
        llama_magi2_row_order order{};
        if (full_layer) {
            order = {counts, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows), ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows)};
            graph_sin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, phases, rows);
            graph_cos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, phases, rows);
            for (auto * t : {order.grouped_to_original, order.original_to_grouped, graph_sin, graph_cos}) {
                ggml_set_input(t);
            }
            const auto w = llama_magi2::bind_preview_block(layer, [&](const std::string & key) -> ggml_tensor * {
                for (size_t i = 0; i < resident.size(); ++i) {
                    if (resident[i].name == key) { return params[i]; }
                }
                return nullptr;
            });
            output = llama_magi2::build_preview_block(ctx, scheduler.get(), cpu, result.cpu_sink_nodes, runtime, x,
                w, order, graph_sin, graph_cos, sample_offsets, 2, &routes);
            output = ggml_cast(ctx, output, GGML_TYPE_F32);
        } else if (full_ffn) {
            const llama_magi2::routed_ffn_weights weights = {params[2], params[3], params[4], params[5], params[6],
                params[7], params[8], gate, bias};
            output = llama_magi2::build_routed_ffn(ctx, scheduler.get(), cpu, result.cpu_sink_nodes, runtime, layer,
                x, {2, 2, 1}, weights, &routes);
            output = ggml_cast(ctx, output, GGML_TYPE_F32);
        } else {
            routes = llama_ssd::build_head_routes(ctx, x, gate, bias, slots, llama_ssd::router_score::sigmoid, true, scale);
            const auto activation = ssd_cpu_sink_activation{SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16, 0, 0, 7, nullptr, 0};
            output = llama_ssd_multihead_expert_graph_node(ctx, scheduler.get(), cpu, result.cpu_sink_nodes,
                runtime, layer, activation, experts, x, routes.ids, routes.weights);
        }
        ggml_set_output(output); ggml_set_output(routes.ids); ggml_set_output(routes.weights);
        ggml_build_forward_expand(result.get_gf(), output);
        runtime.prepare_graph(ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu)));
        require(ggml_backend_sched_alloc_graph(scheduler.get(), result.get_gf()), "checkpoint graph allocation");
        ggml_backend_tensor_set(x, inputs.data(), 0, inputs.size() * sizeof(ggml_bf16_t));
        for (size_t i = 0; i < params.size(); ++i) {
            ggml_backend_tensor_set(params[i], resident_data[i].data(), 0, resident_data[i].size());
        }
        if (full_layer) {
            ggml_backend_tensor_set(order.grouped_to_original, g2o.data(), 0, sizeof(g2o));
            ggml_backend_tensor_set(order.original_to_grouped, o2g.data(), 0, sizeof(o2g));
            ggml_backend_tensor_set(graph_sin, sin.data(), 0, sizeof(sin));
            ggml_backend_tensor_set(graph_cos, cos.data(), 0, sizeof(cos));
        }
        require(ggml_backend_sched_graph_compute(scheduler.get(), result.get_gf()) == GGML_STATUS_SUCCESS,
            "checkpoint head router graph execution");
        require(runtime.calls == 1 && runtime.read_requests > 0 && !runtime.read_errors && !runtime.fallback_count,
            "checkpoint graph did not drive the shared native sink and direct reader");
        std::printf("SSD_CHECKPOINT_HEAD_GRAPH backend=%s requests=%llu runtime_bytes=%llu\n", gpu ? ggml_backend_name(gpu) : "CPU",
            (unsigned long long)runtime.read_requests, (unsigned long long)runtime.read_bytes);
        graph_out got{std::vector<float>(inputs.size()), std::vector<float>(slots * heads * rows), std::vector<int32_t>(slots * heads * rows)};
        ggml_backend_tensor_get(output, got.values.data(), 0, got.values.size() * sizeof(float));
        ggml_backend_tensor_get(routes.ids, got.ids.data(), 0, got.ids.size() * sizeof(int32_t));
        ggml_backend_tensor_get(routes.weights, got.weights.data(), 0, got.weights.size() * sizeof(float));
        return got;
    };

    ggml_backend_cpu_set_n_threads(cpu, 6);
    const auto cpu_out = run(nullptr, nullptr, 0);
    ggml_backend_load_all();
    const auto reg = ggml_backend_reg_by_name("MTL");
    require(reg && ggml_backend_reg_dev_count(reg), "native checkpoint router needs Metal");
    const auto get = reinterpret_cast<ssd::gpu::get_provider_v1>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_provider_v1"));
    require(get && get(), "native Metal SSD provider is missing");
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> metal(
        ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr), ggml_backend_free);
    require(bool(metal), "Metal backend initialization");
    const int ordinal = get()->device_ordinal(metal.get());
    require(ordinal >= 0, "Metal provider refused the Mac");
    const auto metal_out = run(metal.get(), get(), ordinal);
    require(bool(telemetry.value->flush()), "checkpoint graph telemetry flush");
    {
        std::ifstream trace(trace_path);
        bool metal_executed = false;
        std::string line;
        while (std::getline(trace, line)) {
            if (line.find("\"ev\":\"ssd.gpu.graph_lane\"") != std::string::npos &&
                    line.find("\"gpu_command_active_us\":null") == std::string::npos) { metal_executed = true; }
        }
        require(metal_executed, "Metal experts were not observed executing through the native graph");
    }
    float max_route_delta = 0;
    for (size_t r = 0; r < cpu_out.ids.size(); r += slots) {
        for (int k = 0; k < slots; ++k) {
            const int32_t id = cpu_out.ids[r + k];
            const auto first = metal_out.ids.begin() + r, last = first + slots;
            const auto found = std::find(first, last, id);
            require(id >= 0 && id < experts && found != last, "actual router selects different expert sets");
            max_route_delta = std::max(max_route_delta, std::abs(cpu_out.weights[r + k] - metal_out.weights[found - metal_out.ids.begin()]));
        }
    }
    double diff = 0, signal = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const double delta = double(cpu_out.values[i]) - metal_out.values[i];
        diff += delta * delta;
        signal += double(cpu_out.values[i]) * cpu_out.values[i];
    }
    const double relative = std::sqrt(diff / signal);
    require(max_route_delta < 1e-5f && relative < 3e-3, "actual checkpoint router or expert graph parity");
    std::printf("SSD_CHECKPOINT_HEAD_GRAPH_PASS layer=%d rows=%d heads=%d slots=%d relative_l2=%.7g route_max_abs=%.7g "
                "router_bias=prefer_ema routed_ffn=%d transformer_block=%d\n", layer, rows, heads, slots,
                relative, max_route_delta, full_ffn ? 1 : 0, full_layer ? 1 : 0);
}

int main(int argc, char ** argv) {
    try {
        ggml_time_init();
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
        require(bool(cpu), "CPU backend initialization failed");
        if (argc == 4) {
            const std::string mode = argv[1];
            if (mode == "--checkpoint-head-graph" || mode == "--checkpoint-routed-ffn" || mode == "--checkpoint-transformer-block") {
                const auto fixture = mode == "--checkpoint-transformer-block" ? magi2_checkpoint_fixture::layer :
                    mode == "--checkpoint-routed-ffn" ? magi2_checkpoint_fixture::routed_ffn : magi2_checkpoint_fixture::router;
                checkpoint_head_router_case(cpu.get(), argv[2], argv[3], fixture);
                return 0;
            }
        }
        graph_case(cpu.get(), 0, true, false, "prefill_empty_output");
        graph_case(cpu.get(), 25, true, false, "prefill_ub25");
        graph_case(cpu.get(), 64, true, false, "prefill_ub64");
        graph_case(cpu.get(), 1, true, false, "prefill_single_token_tail");
        graph_case(cpu.get(), 1, false, true, "decode_one");
        graph_case(cpu.get(), 2, false, false, "disabled_two");
        graph_case(cpu.get(), 2, false, true, "decode_two_rows");
        graph_case(cpu.get(), 64, true, false, "qwen4exp_prefill_ub64", GGML_TYPE_Q8_0, LLM_ARCH_QWEN4EXP);
        graph_case(cpu.get(), 1, false, true, "qwen4exp_decode_one", GGML_TYPE_Q8_0, LLM_ARCH_QWEN4EXP);
        graph_case(cpu.get(), 2, false, true, "qwen4exp_decode_two_rows", GGML_TYPE_Q8_0, LLM_ARCH_QWEN4EXP);
        graph_case(cpu.get(), 64, true, false, "qwen35moe_prefill_ub64", GGML_TYPE_Q8_0, LLM_ARCH_QWEN35MOE);
        graph_case(cpu.get(), 1, false, true, "qwen35moe_decode_one", GGML_TYPE_Q8_0, LLM_ARCH_QWEN35MOE);
        // up and gate of different types, as Qwen3.8-Flash-Next UD-IQ1_S's layer 18 (an IQ2_XXS up beside an IQ2_S
        // gate): the graph hands them to the sink like any other, whose executors check the types
        graph_case(cpu.get(), 64, true, false, "qwen4exp_mixed_up_gate_prefill_ub64", GGML_TYPE_IQ2_XXS, LLM_ARCH_QWEN4EXP,
            GGML_TYPE_IQ2_S);
        graph_case(cpu.get(), 1, false, true, "qwen4exp_mixed_up_gate_decode_one", GGML_TYPE_IQ2_XXS, LLM_ARCH_QWEN4EXP,
            GGML_TYPE_IQ2_S);
        multihead_graph_case(cpu.get());
        head_router_case(cpu.get());
        std::printf("CPU_PREFILL_GRAPH_OK execution=not_run kda_validation=not_run\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "CPU_PREFILL_GRAPH_FAILED: %s\n", e.what());
        return 1;
    }
}
