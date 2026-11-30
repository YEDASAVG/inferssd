# MAGI-2 Preview text-to-video

InferSSD can generate a ten-second video and synchronized stereo audio from
a text prompt. The native engine loads the original BF16 Preview denoiser
directly from its Safetensors shards. It also accepts MAGI-2 Preview NVFP4
checkpoints that retain BF16 resident tensors and use Model Optimizer's
packed expert layout with per-block and per-expert scales. The shared
InferSSD store reads packed expert weights and reconstructs BF16 in memory
for the same CPU and GPU expert executors.

The source is the [SandAI MAGI-2 Preview release][reference]. This command
covers the low-resolution text-to-video stage. First-frame
image conditioning, prompt enhancement and the separate 1080p refiner
are outside the command's current coverage.

## Prepare the files

1. Download the complete `preview`, `text_encoder`, `turbo_vae`, and
   `stable-audio-open-1.0` directories from the release. Keep each set of
   denoiser shards beside its original index, on the drive InferSSD will use.
2. Convert the original Qwen3.5 text encoder to BF16 GGUF with the bundled
   converter. Use the full text model. Install the converter requirements
   into a Python environment with space for the additional GGUF.

   ```sh
   python engine/convert_hf_to_gguf.py checkpoints/text_encoder \
     --outtype bf16 --outfile qwen-preview.bf16.gguf
   ```

3. Prepare the two decoder indexes. Use an output directory on the same
   filesystem as the audio weights because the audio index keeps a hard link
   to the original file.

   ```sh
   python scripts/convert-magi2-turbo-ema.py checkpoints/turbo_vae/checkpoint.ckpt \
     turbo-decoder --all-decoder
   python scripts/index-magi2-audio-decoder.py \
     checkpoints/stable-audio-open-1.0/model.safetensors audio-decoder
   ```

Use FFmpeg with H.264 (`libx264`) and AAC for MP4. FFmpeg 9 has passed
the exact decoded-sample check. FFmpeg 7.1 can expose AAC tail padding
during decode, which fails the ten-second check. Supply the executable
with `--ffmpeg` if it is absent from PATH. Optional `--ffprobe` adds a
container metadata cross-check.

## Generate a clip

Run this after installing an InferSSD build that includes this command.
Use the exact GGML device name. For example, `CUDA0` selects the first
NVIDIA CUDA device, `MTL0` selects Metal, and `CPU` runs on the CPU.
A requested GPU must provide the grouped expert operations used by this
model. GPU selection and the SSD settings apply to the native runtime.
The Qwen encoder uses CPU and mapped GGUF weights, and is released before
the denoiser starts.

```sh
inferssd magi2-preview \
  --model checkpoints/preview/model.safetensors.index.json \
  --text-encoder qwen-preview.bf16.gguf \
  --turbo turbo-decoder/turbo-ema-decoder.safetensors.index.json \
  --audio audio-decoder/stable-audio-decoder.safetensors.index.json \
  --device CUDA0 \
  --prompt "A brass bell swings and rings in a quiet workshop." \
  --telemetry preview.jsonl --output preview.mp4
```

The default profile is 448×256, 100 UniPC steps, seed 42, and the reference
negative prompt. Use `--prompt-file` for a UTF-8 text file or
`--negative-prompt` to override the default negative prompt. For an
execution smoke, use `--width 16 --height 16 --steps 1`.
The native seed is deterministic within the same execution environment.
A numeric comparison with the reference requires matching initial latents,
because the RNG streams differ. For same-placement comparisons see the
[replay fixture][replay].

For a source build, build the native tool with
`cmake --build <build-dir> --target inferssd-magi2-preview`, then invoke
`python scripts/run-magi2-preview.py --native <build-dir>/bin/inferssd-magi2-preview`
with the same arguments. On Windows append `.exe` to the native tool path.

The container is published once FFmpeg has verified 125 H.264 video frames
at 12.5 fps and 441,000 AAC-decoded samples per channel at 44.1 kHz. Both
streams are checked for a zero start and a ten-second end. The JSON report
includes the SHA-256 of the native RGB and PCM and the resulting MP4. It
supports byte comparisons at the media boundary. Throughput and placement
measurements belong to the native JSONL trace.

[reference]: https://github.com/SandAI-org/MAGI-2-preview
[replay]: architecture/magi2-runtime-integration.md#cross-platform-replay-fixture
