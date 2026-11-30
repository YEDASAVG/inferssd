# Native Turbo VAE output fragment

The pinned Turbo checkpoint is Torch ZIP, not Safetensors. Convert it **offline**
without executing pickle. The converter verifies the exact `data.pkl` schema hash,
all 80 EMA decoder metadata records and contiguous storage shapes/extents; ZIP
payload CRC is checked on extraction. It additionally checks SHA256 of the two
last-layer tensors. Rank-5 weights are flattened to the existing source index's
rank-4 shape without changing bytes; other ranks are preserved. This converter is
not invoked by inference.

For a small real-weight regression, extract only the final layer (82,992 bytes):

```sh
python3 scripts/convert-magi2-turbo-ema.py /path/to/turbo_vae/checkpoint.ckpt /path/to/new-fixture-directory
cmake --build <native-build> --target test-magi2-turbo-output
ctest --test-dir <native-build> -R '^magi2_turbo_output$' --output-on-failure
<native-build>/bin/test-magi2-turbo-output --manifest /path/to/new-fixture-directory/turbo-ema-final.safetensors.index.json
<native-build>/bin/test-magi2-turbo-output --device MTL0 --manifest /path/to/new-fixture-directory/turbo-ema-final.safetensors.index.json
```

Windows uses the same executable (with .exe) and `--device CUDA0`. The explicit
device cases must fail when that device or a graph op is unsupported. The
synthetic cases test non-square spatial dims and both single/multiple time
frames. The opt-in case reads original EMA tensors through
`source_index::open_safetensors` and `read_resident`, feeds an independent sparse
activation to the last Conv3D, applies the official patch channel permutation
and checks exact RGB8 bytes as well as convolution values against scalar oracles.

The model helper implements F32 replicated-temporal Conv3D via existing shared
Conv2D graph operators, plus patch-size-2 unpatchify and output conversion. The
weights and graph workspace are caller-owned and must be admitted under the
existing native context. The graph helper also declares the exact 80-tensor schema for the
shared source index. `--all-decoder` exports the full 80-tensor EMA payload
(408.64 MiB) for later model integration; it does not run the decoder.
The opt-in `--full-manifest <decoder-index.json>` test verifies all 80 declared
headers through the shared source index but reads only the last convolution
payload to execute the same numerical fixture.

## Complete window graph and request integration

The model graph builder `magi2-turbo-decoder.h` uses all 80 EMA tensors:
initial conv, 3 mid ResNets, 4 up blocks (3,2,2,2 residual units), the three
channel-changing ResNet shortcuts, two temporal upsamplers, three spatial
upsamplers, final RMSNorm/SiLU/conv/unpatchify. The normalized decoder layout
is F32 [W,H,total_T,48]; bridge the native denoiser [48,W*H*total_T] using
`turbo_packed_video_to_decoder_layout`. The 48 official mean/inverse-std values
are supplied to the graph by the caller. `plan_turbo_windows`/
`get_turbo_window` describe the official padded 7/7 windows and output crop.
`build_turbo_video_window` composes a single cropped window in the caller's
graph, with result [16W,16H,window.output_count,3].

The native request seam is `run_turbo_native_video` in
`magi2-turbo-runtime.h`. It borrows the existing SSD runtime, scheduler and
target backend; the shared `resident-tensors.h` helper (also used by Preview
transformer intake) opens the verified resident set and holds the same
allocation ticket through staging/first touch. Each window executes seven
stage graphs using the existing `llama_ssd_prepare_compute_graph` /
`llama_ssd_reserve_prepared_compute_graph` path, two admitted ping-pong
activation banks and explicit output copies before scheduler reset. It
rejects computational nodes placed on another backend, keeps the bank
lifetime through completion, and reads back only the completed window.
Internal host staging and device/host tensors use the existing room tickets.
The caller admits its input/output spans; the model writes the cropped RGB8
at the planned output offset. No extra scheduler or cache is created. A 32-latent / 272p Preview yields 125 frames in five
windows: 25,28,28,28,16 frames.

The Conv3D lowering now reuses temporal kernel slices and tiles output time
(default four frames) before the existing Conv2D/im2col/matmul operations.
A 272p middle window at [240,136,36,128] would otherwise require a single
5,414,584,320-byte im2col; a four-frame node uses 601,620,480 bytes before
other graph buffers. This is arithmetic, not measured peak memory; the
native graph allocator must still account for actual workspace. Full graph
metadata for the 272p middle window is 10,500 nodes. The staged metadata
fixture measured a maximum of 2,606 nodes (before final persistent-copy
margin), fitting the existing 4,096-node scheduler.

Additional native tests (no weight payload needed):

```sh
cmake --build <native-build> --target test-magi2-turbo-output test-magi2-turbo-decoder test-magi2-turbo-windows
ctest --test-dir <native-build> -R '^magi2_turbo_(output|decoder|windows)$' --output-on-failure
<native-build>/bin/test-magi2-turbo-decoder --device MTL0
<native-build>/bin/test-magi2-turbo-windows --device MTL0
```

The decoder test checks a complete 80-parameter graph and the metadata
geometry from real 272p packed-latent shape (not execution at that size),
plus numerical channel RMSNorm and temporal phase/crop fixtures. The window
test checks exact output counts/offsets, denormalization, padding and crop.
Run on CUDA0 similarly. This graph uses F32 reference arithmetic, not
official BF16 boundary parity. The native context's actual admission,
full-window execution, peak memory, output encoding and end-to-end quality
are not established by these small tests.

## Measured native CPU gates

On the local Mac, only the small changed C++ translation units were compiled
and linked against the existing InferSSD GGML libraries, without rebuilding
the engine. The CPU fixtures explicitly used one GGML thread. Measured:

- `test-magi2-turbo-windows`: packed layout, host/graph latent denormalization,
  final frame replication, crop, and stitch plan passed.
- `test-magi2-turbo-decoder`: all 80 graph parameters were used; 272p packed
  middle-window topology produced [480,272,28,3] (metadata only);
  numerical channel RMSNorm/phase fixtures passed. Largest stage: 2,606 nodes.
- `test-magi2-turbo-output --full-manifest <decoder-index>`: real shared
  source index validated all 80 EMA headers, real final convolution +
  unpatchify passed the independent exact 24-byte RGB oracle.
- `test-magi2-turbo-runtime <decoder-index>`: real 80-parameter complete
  one-latent decoder chunk (1x1x1 denormalized latent, not official sliding
  padding) executed seven stages through the real CPU scheduler, host
  admission and tickets; result [16,16,1,3], finite and nonzero, sum
  -59.2605143, sum-of-squares 7.59911251. Graph-wall 209,796 us
  (includes preparation and synchronization); readback 1 us; activation
  banks 49,152 bytes; scheduler workspace peak 70,264,832 bytes.
- `test-magi2-turbo-runtime <decoder-index> --official-window`: W=H=T=1
  normalized latent repeated to seven, real decoder, crop 25 to one frame,
  16x16 RGB8. Two runs gave identical pixel sum 86,589 and FNV fingerprint
  `8af59b87a31aeab8`. Graph-wall 1,144,164 and 1,216,489 us;
  readback 17 and 9 us; activation banks 1,228,800 bytes; graph workspace
  peak 85,065,728 bytes. These are not total request peak memory or
  GPU-only timing; resident weights, host staging and other work are separate.

Run the opt-in real-weight gate through the standard native build:

```sh
cmake --build <native-build> --target test-magi2-turbo-runtime
<native-build>/bin/test-magi2-turbo-runtime /path/to/turbo-ema-decoder.safetensors.index.json --official-window
```

The test uses the actual shared host arbiter/ticket API and CPU scheduler,
but synthetic unread routed-expert metadata so no routed expert or SSD expert
compute is performed. The existing Preview materializer refactor was also
syntax-checked; a full integrated Preview regression is still required.
These results do not establish execution at official spatial resolution,
the GPU kernels, official BF16 parity, decoded video content quality or
end-to-end denoise/audio/mux.
