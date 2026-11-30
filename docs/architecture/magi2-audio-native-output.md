# Native Stable Audio decoder and PCM output

## Checkpoint intake

The original Stable Audio Open Safetensors file is 4,853,889,016 bytes.
The offline `scripts/index-magi2-audio-decoder.py` checks the pinned
96,168-byte header SHA256 and verifies the exact 182 F32 decoder tensor
names, dimensions and non-overlapping storage spans (312,490,504 bytes).
It creates a hard link and decoder-only manifest in a caller-selected
directory on the same filesystem. It does not copy the checkpoint payload
or load the encoder, diffusion or text conditioning weights. The native
request opens the existing `source_index::open_safetensors` and reads
resident tensors through the same `read_resident` / admitted staged
upload as the Turbo and Preview models.

```sh
python3 scripts/index-magi2-audio-decoder.py /path/to/model.safetensors /path/to/new-index-directory
```

## Native graph and resource ownership

`run_magi2_audio_native_raw` and `run_magi2_audio_native_pcm` consume the
already-denoised packed F32 [64,L] input using the caller's same
`llama_ssd_cpu_sink_runtime`, scheduler and target device. The
model-specific builder implements the exact Oobleck decoder stages:

    [L,64] → [L,2048] → [8L,1024] → [64L,512] → [256L,256]
            → [1024L,128] → [2048L,128] → [2048L,2]

Each of the five up blocks uses SnakeBeta, weight-normalized transpose
convolution, three residual units of dilation 1/3/9; the final layer has
no bias or tanh. Weight normalization uses the original PyTorch dim=0,
per input channel for transpose and per output channel for normal conv.

The previous unpadded native transpose-convolution op scans all input
times for each output point. This graph instead uses one GEMM and exact
phase overlap: kernel K=2s produces 2s phase values per input frame,
adjacent frames overlap by s, interleave and remove s/2 at either edge.
Regular convolution uses F32 im2col with maximum 32,768-coordinate output
time tiles, retaining the exact dilated receptive field. No independent
decoder per tile or segmentation with lost context is used.

The shared `ssd/sequential-graph.h` helper is used by **both** audio
and Turbo to allocate two persistent activation banks under the existing
room ticket, clear them before committing the ticket, and execute each
model stage under shared prepared graph admission. It rejects target
fallback, copies completed stages to the banks before scheduler reset,
and reports wall time including prepare and synchronization. No secondary
scheduler/reader/runtime/cache is created. Caller-owned input/output spans
must already be admitted, and the PCM function admits its raw + FFT scratch.

The final raw array has 2048*L samples per stereo channel. The official
periodic Fourier resample retains the low bins, merges the Nyquist pair,
applies the official post-inverse-FFT M/N scale, producing exactly 1764*L samples per
channel. The native C++ radix-2 / Bluestein DSP writes interleaved F32
[L0,R0,L1,R1,...], 44,100 Hz. It does not add clipping, normalization,
adaptive volume or a fake sample rate. FFT scratch is caller-owned.

## Measured small native CPU gate

Changed translation units linked against existing InferSSD GGML/SSD
libraries on the local Mac. No full engine build; CPU explicitly one thread.
The independent scalar graph tests passed SnakeBeta, weight norm, stride
2/4/8 phase overlap at L=1,5, and tiled dilation. FFT spectral oracles for
2048→1764 and 6144→5292 stereo samples passed with maximum errors
7.1544e-8 and 9.0506e-8 respectively.

Real Stable Audio decoder, all 182 parameters from original Safetensors,
one input latent, seven native CPU stages, official FFT resample executed:

- Raw PCM shape [2048,2]; final interleaved stereo 1764 samples/channel.
- Per-channel sum (-5.27809488,-4.70362878), sum of squares
  (2.63433691,3.3966796), channel absolute difference 30.1028294.
  Actual finite, nonzero, distinct stereo values; not a full official
  PyTorch output oracle.
- Resident bytes including alignment 312,490,528; activation banks
  1,572,864; peak native scheduler buffer 369,098,752 bytes.
- Resident load wall 135,361 us; graph wall 901,352 us (includes preparation
  and synchronization); readback 1 us; FFT 567 us. This is one tiny input,
  not GPU-only timing, and does not establish official-resolution latency.

The independent native raw-output rerun gave 2,048 samples/channel,
per-channel sums (-6.12785617,-5.46090233), sum of squares
(3.05846428,3.94354371), and channel absolute difference 34.9461722.
The existing Turbo official tiny-window regression after extracting the
common execution helper retained its exact previous RGB FNV
`8af59b87a31aeab8` and pixel sum 86,589.

Metadata only: L=250 (10-second Preview) gives [512000,2] raw, 182
parameter dependencies, maximum 838 nodes per stage, below the shared
4096-node scheduler capacity. After resampling the intended output is
441000 samples/channel at 44,100 Hz. Full-length runtime allocation and
latency are unmeasured.

```sh
cmake --build <native-build> --target test-magi2-audio-output test-magi2-audio-pcm test-magi2-audio-runtime
ctest --test-dir <native-build> -R '^magi2_audio_(output|pcm|topology)$' --output-on-failure
<native-build>/bin/test-magi2-audio-runtime /path/to/stable-audio-decoder.safetensors.index.json
<native-build>/bin/test-magi2-audio-runtime /path/to/stable-audio-decoder.safetensors.index.json --raw
```

## Remaining end-to-end gates

- Mac Metal and Windows CUDA must qualify the actual shared decoder ops,
  target placement, 10-second graph allocation and PCM. The current
  phase GEMM still forms all input times for one upsample block; at L=250
  the last stage produces 131,072,000 phase floats (~524 MB) before other
  buffers; the two activation banks require about 393 MB and the FFT
  scratch 33,554,432 bytes. These are arithmetic bounds, not measured peak. If admission refuses, tile this matmul with one neighboring
  frame for the overlap and keep exact crop/phase order. The residual
  im2col is already receptive-field-preserving tiled. Do not independently
  decode arbitrary time chunks or mix unequal context.
- WAV/MP4 serialization is not yet in this model path. Both channels and
  44.1kHz F32 interleaved PCM are produced. The outer engine stage must
  write stereo PCM (or WAV with correct little-endian frame layout and
  documented quantization/clipping), then encode/mux native RGB frames
  and AAC audio, and inspect actual two tracks, sample rate, channel count,
  frame count and duration. The native 10-second Preview should deliver
  125 video frames at 12.5 fps plus 441,000 audio samples/ch at 44.1kHz.
  No external model runner may be used for these gates.
- Actual full-length GPU/time/chunk behavior, official waveform quality
  and end-to-end denoise/video/audio/mux, or a DeepSeek regression comparison,
  have not been established by this one-latent CPU test.
