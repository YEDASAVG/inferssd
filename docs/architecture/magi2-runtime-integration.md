# MAGI-2 through the shared InferSSD runtime

MAGI-2 is an additional workload for the same runtime as the existing text
models. The local adapter runs the original Preview denoiser through 40 native
blocks on Metal. This is not release support, an official prompt-parity result,
or a complete media pipeline.

## First production seam

The existing llm_graph_context::build_moe_ffn path in engine/src/llama-graph.cpp
calls describe_experts and validate_experts and builds a llama_ssd_cpu_sink_node.
Its native callback (engine/src/ssd/cpu-runtime.h) calls
runtime.prefill.run_activation for grouped work. Extend this path and
ssd_expert_layout, not a second grouped executor.

The model adapter expresses each (packed token, head) as one row with the
existing row interface. MAGI has 12 routed heads of width 256, 256 experts per head, and
intermediate width 1280. Translate a local expert to head * 256 + expert
before calling the shared sink and reshape its results in the model graph.
Measure model tokens and routed rows separately. This cannot run unchanged:
the grouped stream in the released cpu-sink.cpp rejects more than 1,024 active
IDs. The first local change uses the already validated layout's expert count
there. A native Mac test passed with 1,025 active Q8_0 experts across 257
synthetic rows. The ordinary llama model loader and fallback
graph still have LLAMA_MAX_EXPERTS 1,024 guards. Audit those and charge dynamic
scratch before raising any model intake limit. Do not simply raise the global text
model limit or represent heads as fake layers with changed cache semantics.
At the reference shape the generic routed_output workspace (route rows times
slots times latent F32) is about 2.18 GB before other work buffers; profile
native resource admission instead of assuming this allocation is affordable.

Keep the following native path:
- store::source_index / source_view validate and resolve shared immutable spans.
  The adapter declares named BF16 tensors and raw dimensions. The optional
  native Safetensors manifest source verifies original shard headers, shape,
  bytes and stable file identity, then publishes the same direct source view.
  It resolved all 36 routed Preview layers × 3,072 experts × 3 roles, over 54
  original shards. Do not duplicate the payload or depend on an external TSV.
- The CPU sink owns request dispatch and uses io::read_ring, Darwin's pool ring,
  host::expert_cache and the context's process_arbiter. Use one unified-memory
  budget and retain buffer leases through device completion.
- The numeric placement and prefetch functions in place/runtime-policy.h and
  layer-plan.h are shared with existing model families. Keep hint semantics
  explicit. Do not push next-layer target IDs into the predictor unless they
  really are known at that time.
- The native Metal provider is registered by ggml-metal under the existing
  provider name and supplies graph_lane_provider. Use its grouped prefill lane,
  not an assumed CUDA-style resident Metal tier.
- Before the ring starts, grouped CPU prefill passes the sum of the largest
  eight deduplicated expert row groups (clipped to the native per-graph limit).
  The graph lane reserves work for that bound and separately leases the full
  output accumulator. Other lanes may still size by total input rows.

## Normal launch and model intake

The native model fact query in engine/src/ssd/model-facts.cpp and the
framework typed launch in framework/src/inferssd/launch/typed.py currently
describe GGUF model intake. A native Safetensors expert index alone does not
add the whole MAGI model intake. Add architecture facts and model graphs at the
supported engine entry, supplying the existing runtime context and typed
settings. Keep classifier-free conditional/unconditional branches as a packed
single workload with the right attention boundaries; do not reinterpret them
as two simultaneous server requests (the current SSD context admits one).
Do not implement a second Python runner or sidecar cache as a shortcut.

## Missing contracts

The common expert format now declares raw storage orientation separately from
logical dimensions. MAGI's raw
Safetensors matrices have output as the inner axis of storage; ggml_mul_mat
needs input inner. A native shared Metal graph-lane fixture now verifies both
layouts produce bit-identical output after a contiguous transpose, priced
in the same workspace lease. The default layout is unchanged. The CPU grouped
sink normalizes that storage in one ledger-charged reusable workspace; CPU
decode and the CUDA tier refuse it explicitly. A registered, read-only BF16
transform input can use a narrower backend-reported offset alignment than a
GEMM operand or general graph allocation (see
[Metal buffer offsets](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbuffer(_:offset:index:))).
No checkpoint files are rewritten. The native Preview adapter declares this
format on every expert tensor; GPU kernels/providers that cannot implement
that contract must explicitly reject the placement.

The Metal graph lane now exercises the existing ggml_swiglu_oai operation plus
BF16 rounding of input, gated hidden, and each weighted route at the
256→1280→256 expert shape. The CPU grouped and graph-lane accumulators are
F32, and the grouped capability check prevents unsupported GPU placements.
The existing SWIGLU_CLAMP operation is not equivalent. A native test
has verified the original BF16 shards for one MAGI layer, with fixed
fixture routes from all 12 heads (not the real router). The adapter now binds the original EMA router bias and verifies the complete
native block (including both MHC mixes and shared modality FFNs) with the
official layer 10 weights on CPU and Metal. Whole-denoiser comparisons still
require the official reference inputs, not synthetic model-state activations.

The in-repo opt-in check
`test-ssd-cpu-prefill --checkpoint-expert-manifest <model.safetensors.index.json> --checkpoint-expert-full-preview-layout --checkpoint-expert-prefix block.layers.10.mlp.moe_mlp --checkpoint-expert-layer 10`
validates the full routed catalog and executes a fixed-route sample of that
one expert layer on both native CPU and Metal. This is not a router, a text
encoder, one denoising step or an end-to-end media request.

## Native denoiser request

`llama_magi2_preview_model` opens one verified source index for all resident and
expert tensors, attaches to the existing SSD owner, and binds every routed layer
to the same native executor. The reference adapter requires 10,674,696,448 resident
weight bytes excluding allocator padding. Residency, temporary graph allocation,
expert working sets and capacity refusal use the shared InferSSD budget. There is
no model-specific reader, ring, device queue or cache policy.

`run_preview_denoiser` accepts explicit, separate F32 video, audio and text-conditioning
spans. It reuses request metadata and rotates two BF16 residual buffers on the
same device/scheduler across all 40 blocks. Positive and negative CFG reside in
one packed request with independent no-mask attention segments and stable
modality grouping. The native tiled pre-adapter does not materialize a padded
5120-wide multimodal input. The graph reads its exact rotary bands from the
checkpoint. Its result is the pair of F32 latents, not playable media; both
modalities keep their own UniPC state in the shared graph.

The opt-in native test `test-magi2-preview-model --denoise-smoke <manifest> MTL0 <trace.jsonl> 16 16`
runs original model weights, synthetic conditioning and a reduced spatial grid
for one solver step. It fails closed on unavailable devices or CPU placement
of model matrix/attention ops; a shared expert makespan decision may still
intentionally run small groups on CPU. A 448×256 scout exercises the 272p
geometry but is still not a prompt-parity or media-quality test. Exact comparison
uses the same captured conditional/unconditional embeddings and initial latent
tensors: the native seeded noise function is deterministic but does not claim
to replicate Torch/CUDA RNG. Checkpoint provenance and output shape alone do
not establish sample quality.

## Cross-platform replay fixture

The installed native declarations in `llama-magi2.h` expose a synchronous,
conditioned denoiser session backed by the same libllama used by text models.
Open with the exact GGML device name, pass contiguous F32 inputs and
caller-owned output arrays, then close. Optional progress can cancel only at a
completed layer boundary and never publishes partial outputs. Reusing the
session preserves the model and the one existing SSD context and policy state.
It does not imply a text-to-media API.

`test-magi2-preview-model --denoise-replay <checkpoint-index.json> <device> <new-trace.jsonl> <fixture.json> <new-output-directory>`
uses the native C API. It accepts the exact 448×256 10-second Preview test fixed to
the bell prompt, original model revision, seed 42, and no prompt enhancement
or refiner. The replay is denoiser-only even after reference-matched latent
comparison. Use the same verified input fixture on both platforms.

The fixture is UTF-8 JSON with `format` = `inferssd-magi2-preview-replay-v1`,
`model_revision`, `model_index_sha256`, `prompt`, `negative_prompt_sha256`
(of exact UTF-8 text without a trailing newline), `seed`, `width`, `height`,
`steps`, `prompt_enhancement`, `refiner`, and a `tensors` object. These
tensors are original **initial** latents and reference final text-encoder
features, not decoder output or test-generated noise:

| key | shape in file rows × channels | row_order |
| --- | --- | --- |
| `initial_video` | `[14336,48]` | `t,h,w,channel` |
| `initial_audio` | `[250,64]` | `time,channel` |
| `cond_text` | `[14,5120]` | `token,channel` |
| `uncond_text` | `[429,5120]` | `token,channel` |

Each object provides a sibling `file`, `dtype` = `f32le`, `shape`,
`row_order`, and lower-case `sha256` of exact bytes. The test checks those
attributes/hash, the checkpoint index byte digest, and the pinned defaults
before opening a model. It writes separate new F32 video/audio latent files
and a JSON output manifest with hashes, fixture identity and denoiser timing.
Integrity checks cannot authenticate a mislabeled fixture: retain how the
reference tensors were captured, with versioned text encoder/tokenizer and
scheduler settings.

## Media wiring qualification

The same native conditioned session also accepts the converted original Turbo
and Stable Audio decoder manifests. It passes F32 latents to native video and
audio graphs using the same GGML scheduler and InferSSD resource admission,
not a second model executor. The T2V result is 125 raw RGB8 frames at 12.5 fps
and 441,000 stereo F32 frames at 44.1 kHz. The audio graph's final official FFT
resampler runs on CPU; normal decoding stages must actually use the requested
backend. A media codec such as FFmpeg may encode/mux those raw results but
does not run the encoder, denoiser or either VAE.

`test-magi2-preview-model --denoise-av-smoke <index> <device> <trace> <turbo-index> <audio-index> <new-rgb> <new-pcm>`
is a reduced 16×16 one-step native wiring check with synthetic conditioning.
It requires both real decoders to return finite/nonempty results before
writing RGB or PCM and is not evidence of official quality.

The condition-only alternative `--denoise-native-conditioned-av` takes
those same positional arguments followed by `<conditioning.json> <width>
<height> <steps>`. It requires the pinned denoiser and the two F32 output
tensors from the native Qwen3.5 conditioner. Its fixture format is
`inferssd-magi2-preview-native-conditioning-v1`, the same fixed prompt (text or SHA-256),
revision and negative digest as replay, `native_encoder=true`,
`hidden_layer=62`, and the same `tensors.cond_text`/`uncond_text` layout
and SHA fields. Keep original encoder capture provenance separately.
This mode initializes native seed-42 noise, not the CUDA RNG; it does not
replace the matched-reference gate even when request shape is 448×256.
The full-shape test retains completed hashed F32 latents separately before
running either decoder so that output-device or container failures do not
require another full denoiser pass.

## Native measurements and gates

- The existing opt-in `INFERSSD_DEBUG=profile` channel records
  `ssd.magi2.graph.placement` (ordinary compute nodes and actual matrix/attention
  placement) and chronological `ssd.magi2.graph.phase` markers. For example,
  stop after actual model block 2 via the existing native smoke test at the
  full 448×256 shape. Each profile boundary synchronizes, which changes
  batching and submission cost. Use the records to distinguish large stages,
  not to replace normal request wall timing or estimate GPU arithmetic by
  subtracting synchronization. The SSD expert marker represents its CPU
  coordinator; the separate shared sink events identify its GPU work.

- The graph lane's calibration compute_us covers the synchronization boundary,
  not GPU-kernel-only time. Opt-in `ssd.gpu.graph_lane` now uses Metal command-buffer
  [GPUStartTime / GPUEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)
  after command completion and measures submission, synchronization,
  SSD readiness and host fill/add separately. Union device intervals within
  a graph for occupancy. Driver scheduling and post-schedule-to-GPU delay
  are sums over command buffers and overlap with host intervals. A command
  interval still includes non-kernel GPU work; the cold-shape count is not a
  shader-compilation timer. Incomplete device series are null, not zero.
  Count fallback host-copy bytes, GPU reorder payload bytes and leased scratch
  separately. These are not hardware memory traffic or physical SSD counters.
- Reuse existing first-touch ordering (ssd_cpu_prefill::prepare), ssd.place.layer
  selected_experts, native expert trace logical/read bytes, and the per-expert
  monotonic CPU/I/O timeline. Extend context-owned observations with available
  first GPU use and denoise-step identity, maintaining existing contracts.
  Include causal timestamps and actual useful, late and unused bytes plus
  peak leased bytes; don't emit prompt or tensor values.
- Compare native same-layer exact lookahead once routing materializes, previous
  step predictions using real consecutive denoising steps, and an explicitly
  ideal oracle upper bound under the same byte budget, lead and queue depth.
  The production sink and existing policy should issue and score these reads.
  One denoising step cannot show any reuse across steps.
- Start from existing test-model-adapter, test-source-index, test-ssd-runtime-policy,
  test-ssd-cpu-prefill-graph, test-graph-lane and test-ssd-host-arbiter. Add a
  single-head BF16 layout/activation case inside the existing Apple graph-lane
  test. Check a native existing routed Metal/GGUF family before and after;
  preserve the broader model/backend CI support matrix. Then qualify the actual
  MAGI native entry point, with matched inputs, output checks and repeated runs.
