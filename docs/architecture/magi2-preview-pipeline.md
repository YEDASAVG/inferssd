# MAGI-2 Preview denoise graph contract

Reference: [SandAI MAGI-2 Preview at f68a0f9](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61),
in particular `configs/magi2_preview.json`, `inference/pipeline/sampler.py`,
`preview_data_proxy.py`, and `inference_engine.py`. This is the default
ten-second text-to-video Preview profile, not the refiner or image condition path.

- `preview_t2v_layout` holds the two ordered condition segments in one
  denoiser request. Modality order is video (time, height, width, with width
  fastest), audio, then that segment's actual text length. The positive
  prompt is first; the negative/empty prompt is second. Keep the two
  attention ranges isolated. Native config has no special time token.
- At the official low-resolution preset of 448×256, each segment has 14,336
  video rows (32×16×28) and 250 audio rows before its own text rows. The packed
  output projection has shape `[64, packed_rows]` in GGML dimension order.
  Latents after sampling are F32 `[48, video_rows]` and `[64, audio_rows]`.
- One existing runtime graph receives both condition segments per step.
  Keep both sets of text features and their segment layouts invariant
  across steps. Run the denoiser once to produce packed F32 model outputs
  before invoking `build_preview_cfg_step` on the same graph. This function
  demultiplexes output row views and emits both fixed CFG/UniPC updates.
  Existing graph, runtime accounting, and request owner manage all
  buffers, backend dispatch, and cancellation. The builder does not run
  the denoiser. Use model row order when reshaping the result for VAE.
- The default sampler has 100 steps, training length 1000, shift 7, video
  CFG 5, and audio CFG 7. Model time uses the integer training timestep
  divided by 1000, not the shifted sigma. The history is independent per
  modality. The final predictor at sigma zero consumes only current x0,
  so terminal history and the dead correction are omitted. The first
  supported smoke may use one step, but this does not reproduce the
  configured 100-step output quality.
- Bound history by allocating caller-owned ping-pong buffers once for the
  request, using their current shapes for the first and later orders.
  Preserve the previous corrected sample and x0 until consumed; keep the
  second x0 only for the next second-order corrector. Prefer reusing
  immutable position/segment metadata. Splitting CFG would increase
  denoise graph submissions from 100 to 200; a packed request may also
  allow shared expert reads when routes overlap, but cannot eliminate the
  two branches' math. Neither gain has been measured end to end.
- `diffusion_sampling` runs through the native GGML graph scheduler with
  CPU backend. It checks recorded CPU results from the official UniPC
  code with deterministic synthetic 1-, 4-, and 100-step predictions.
  It also tests the full 272p row geometry with synthetic packed
  predictions, distinct text lengths, both modalities, rejection of
  wrong types, shapes, output offsets, and invalid timestep parameters.
  No text encoding, denoiser execution, GPU, VAE, audio decoding/mux, or
  generated media is covered by this fixture.

## Native grouped input/output projections

- The T2V pre-adapter's F32 weights project widths 48/64/5120 into four
  3,072-channel mHC streams. The first 64 projected channels are overwritten by
  the 64-dimensional time embedding at this boundary; omit these projection
  columns. Media uses the current normalized timestep; text uses time zero
  (32 ones then 32 zeros, not an all-zero feature). Convert to BF16 after
  injecting this time prefix.
- `build_preview_pre_adapter` accepts separate latent and per-prompt text
  tensors. Compute video and audio projection once, then populate both CFG
  halves in the stable grouped order video(+,-), audio(+,-), text(+,-).
  Opt into the existing scheduler's destination-backend ownership for
  write-through views. Tile projections into the pre-admitted BF16
  destination to avoid a full-width F32 scratch tile across the request.
  A 272p request would otherwise create at least ~597 MB of padded F32
  multimodal source data before text. The adapter's avoided padding and the
  single projections are structural savings, not measured latency or device
  memory figures. The full BF16 mHC stream is still needed.
- `build_preview_post_adapter` uses the corresponding grouped video/audio
  spans, F32 RMSNorm (epsilon 1e-6, weight + 1), and modality output
  projection. `build_preview_grouped_cfg_step` consumes the resulting
  narrowly shaped F32 predictions without an inverse permutation of all
  residual streams or padded mixed-modality output. The common request owner
  reserves and places all destination buffers, then appends these graph
  operations before their consumers. No additional dispatcher is introduced.
- The native `magi2_preview_adapters` fixture checks grouped copies, exact
  BF16 rounding/time-prefix overwrite, once-only media projections at
  graph level, distinct prompt text rows, F32 post-projection and final latent
  values against a scalar oracle. It does not run a transformer block or a
  hardware accelerator.

## Request inputs

The request owner supplies per-token conditional and negative/empty text
features (encoder truncation limit 7,000 each) and the F32 latents. Pass
the true per-condition text lengths, never a joint padding length.
`fill_preview_row_metadata` writes original-order modality IDs and F32
coordinate rows `(t,h,w,T,H,W,refT,refH,refW)` once per request. Video
features retain their original reference extent, audio uses its 250-frame
axis with reference length 32, and text offsets the time coordinate by the
negative sequence length. Existing row order and attention builders consume
these inputs. They remain independent of the current diffusion timestep.

`initialize_preview_noise` fills request-owned F32 spans from a per-sample
seed (the caller can use the official seed + sample index convention).
It draws channel-major video first, writes transposed into the native
channel-fastest rows, and draws audio second. The two CFG branches reuse
both latent inputs; they do not make independent RNG draws. The native RNG
is reproducible for a given build and generating environment, but it is not
PyTorch CUDA's random stream, so matched-input comparisons must provide the
same recorded initial latent bytes, not merely the same seed.
