# MAGI-2 Preview native media-output boundary

This adapter accepts the completed native video decoder's RGB8 frames and
the completed native audio decoder's 44.1 kHz interleaved F32 stereo PCM.
It neither imports MAGI/PyTorch nor accesses checkpoints/latents or runs any
inference. FFmpeg performs media encoding and MP4 container mux only;
the native InferSSD request remains the source of every pixel and sample.

For the official **10-second** Preview request:

- RGB8 is contiguous THWC, RGB24 byte order, 125 frames at 25/2 (12.5) fps.
  Exactly `width * height * 125 * 3` bytes, with the same even dimensions
  as the native video output. For 480x272, 48,960,000 bytes.
- Audio is 441,000 samples per channel, 44,100 Hz, two channels
  interleaved little-endian F32: `L0,R0,L1,R1,...`. Exactly 3,528,000 bytes.
  Write the resampled output, not the raw Stable Audio 512,000 samples
  per channel, and do not introduce another resample.
- Both presentation intervals are [0, 10). No `-shortest`, `-t`,
  frame duplication/interpolation, padding, gain or audio-rate conversion
  hides a mismatched native buffer.

The existing native session API returns RGB and PCM caller-owned spans;
the acceptance entry should serialize these completed spans as headerless
`.rgb24` and `.f32le` files. Keep native decode timing and raw SHA-256
from the native logs separate from the media adapter report.

## Encode and verify

Call the thin adapter with an existing local FFmpeg executable providing
libx264 and AAC (same invocation on Mac and Windows; use local paths):

```sh
python3 scripts/encode-magi2-preview-media.py \
  --rgb native.rgb24 --pcm native.f32le --width 480 --height 272 \
  --output preview.mp4 --ffmpeg /path/to/ffmpeg
```

Optional `--ffprobe /path/to/ffprobe` cross-checks the container-level
stream and format metadata. If no ffprobe is installed, the mandatory
FFmpeg packet and decoded-sample verification remains sufficient.

The adapter checks exact input sizes, finite PCM, and stable input file
identity; records raw SHA256; runs software H.264/yuv420p plus AAC stereo;
then verifies the candidate before publishing it. It uses `framecrc`
with stream copy to validate every packet's presentation time and
`framemd5` with decoding to validate every video frame and audio sample.
Both tracks must start at 0 and end at 10 seconds, including AAC priming
and tail editing. No decoder trim option masks errors. It fails closed
if either track, codec, frame/sample count, stereo/rate or timestamp is
wrong. The verified candidate is published atomically without replacing
an existing destination, using a same-directory filesystem hard link.
The JSON report records file SHA256, codec metadata and separate
encode/mux/verification wall times. It deliberately does not certify
model execution or prompt provenance; correlate its raw hashes with
the native request's independently recorded outputs instead.

## Synthetic media-only acceptance

```sh
python3 scripts/test-encode-magi2-preview-media.py \
  --ffmpeg /path/to/ffmpeg --work-dir /path/to/new-fixture-directory
```

This tiny 64x48, 10-second synthetic fixture explicitly executes **no
MAGI model, denoiser or decoder**. It checks real H.264/AAC encode and
mux, exact decoded counts, stereo differences, input-length and missing
executable failures, and refusal to overwrite an existing file.
Synthetic flash and beep markers at 0, 2, 4, 6 and 8 seconds are
decoded back and checked independently for alignment.

The local FFmpeg 9.0 fixture passed: 125 H.264 frames, 441,000 AAC/PCM
samples per channel at 44,100 Hz, two tracks starting at 0 and ending
at exactly 10 seconds, with 1,024 samples of AAC packet preroll excluded
from the presentation. Decoded flash frames were [0,25,50,75,100];
audio/video marker offsets were [0,0,0,0,0] ms at 10 ms audio-bin
measurement resolution. The final synthetic MP4 was 182,350 bytes,
SHA256 `c88ce784d73ca3eab2012e7b0f5cb3d6fabc477428dd2a6ca4871650beed6f30`.
Measured encode/mux wall time was 484.565 ms, verification wall time
82.791 ms (tiny synthetic input only, not model or full-resolution
media timing). This is a codec/mux proof only, not a MAGI
end-to-end result. The local ffprobe was unavailable; mandatory
framecrc/framemd5 verification was executed. The optional ffprobe path
and Windows FFmpeg build have not been exercised in this fixture.

Actual native 10-second Preview MP4 acceptance requires the mainline
session to run both real decoders, pass their raw files to this adapter,
and retain its output/JSON. The media-only fixture cannot establish
model output quality, native GPU performance or denoising correctness.
