#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tiny deterministic synthetic media-only test (not MAGI model inference)."""

import argparse
import array
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

WIDTH = 64
HEIGHT = 48
VIDEO_FRAMES = 125
SAMPLE_RATE = 44_100
SAMPLES = 441_000
VIDEO_BYTES = WIDTH * HEIGHT * VIDEO_FRAMES * 3
PCM_BYTES = SAMPLES * 2 * 4


def generate_fixture(root):
    rgb = root / "synthetic.rgb24"
    pcm = root / "synthetic.stereo.f32le"

    # 125 frames at 25/2 fps: a bright flash every 25 frames (t=0,2,4,6,8s)
    # paired with an 80-ms audio burst.
    frame_bytes = WIDTH * HEIGHT * 3
    with rgb.open("xb") as stream:
        for frame_index in range(VIDEO_FRAMES):
            flash = frame_index % 25 == 0
            frame = bytearray(frame_bytes)
            for y in range(HEIGHT):
                for x in range(WIDTH):
                    pos = 3 * (y * WIDTH + x)
                    if flash:
                        frame[pos:pos + 3] = (245, 235, 220)
                    else:
                        frame[pos:pos + 3] = (
                            (3 * x + frame_index) % 224,
                            (4 * y + 2 * frame_index) % 224,
                            (x + y + 3 * frame_index) % 224,
                        )
            stream.write(frame)

    # Explicit little endian; two distinguishable channels. Burst positions
    # are integer sample-frame boundaries, not process wall-clock timestamps.
    audio = bytearray(PCM_BYTES)
    for i in range(SAMPLES):
        t = i / SAMPLE_RATE
        burst = i % (2 * SAMPLE_RATE) < 3528  # 0.08 s
        left = 0.025 * math.sin(2 * math.pi * 440 * t)
        right = 0.025 * math.sin(2 * math.pi * 660 * t)
        if burst:
            left += 0.22 * math.sin(2 * math.pi * 1200 * t)
            right += 0.18 * math.sin(2 * math.pi * 1500 * t)
        struct.pack_into("<ff", audio, i * 8, left, right)
    with pcm.open("xb") as stream:
        stream.write(audio)

    if rgb.stat().st_size != VIDEO_BYTES or pcm.stat().st_size != PCM_BYTES:
        raise RuntimeError("synthetic fixture has incorrect byte size")
    return rgb, pcm


def run_adapter(args, rgb, pcm, output, ffmpeg=None):
    adapter = Path(__file__).resolve().with_name("encode-magi2-preview-media.py")
    command = [
        sys.executable, str(adapter),
        "--rgb", str(rgb), "--pcm", str(pcm),
        "--width", str(WIDTH), "--height", str(HEIGHT),
        "--output", str(output),
        "--ffmpeg", str(ffmpeg if ffmpeg is not None else args.ffmpeg),
    ]
    if args.ffprobe is not None:
        command += ["--ffprobe", str(args.ffprobe)]
    return subprocess.run(command, capture_output=True, text=True, timeout=45)


def expect_failure(args, rgb, pcm, output, label, ffmpeg=None):
    result = run_adapter(args, rgb, pcm, output, ffmpeg)
    if result.returncode == 0:
        raise AssertionError(f"{label}: adapter succeeded unexpectedly")
    if output.exists():
        raise AssertionError(f"{label}: adapter left an unpublished output")
    print(f"negative fixture passed: {label}")


def decode_media(ffmpeg, output, stream_args):
    command = [
        str(ffmpeg), "-nostdin", "-v", "error", "-threads", "1",
        "-i", str(output),
    ] + stream_args + ["-threads", "1", "pipe:1"]
    result = subprocess.run(command, capture_output=True, timeout=45)
    if result.returncode:
        raise RuntimeError(
            f"media-only decode failed: {result.stderr.decode(errors='replace')}")
    return result.stdout


def verify_markers(ffmpeg, output):
    """Confirm decoded flash/burst content, separate from packet PTS checks."""
    frame_bytes = WIDTH * HEIGHT * 3
    video = decode_media(ffmpeg, output, [
        "-map", "0:v:0", "-c:v", "rawvideo", "-pix_fmt", "rgb24",
        "-f", "rawvideo",
    ])
    if len(video) != VIDEO_BYTES:
        raise AssertionError(f"decoded video extent {len(video)} != {VIDEO_BYTES}")

    flashes = [
        i for i in range(VIDEO_FRAMES)
        if sum(video[i * frame_bytes:(i + 1) * frame_bytes]) / frame_bytes > 200
    ]
    expected_flashes = list(range(0, VIDEO_FRAMES, 25))
    if len(flashes) != len(expected_flashes) or any(
        abs(actual - expected) > 1
        for actual, expected in zip(flashes, expected_flashes)
    ):
        raise AssertionError(f"decoded flash frame positions: {flashes}")

    pcm = decode_media(ffmpeg, output, [
        "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "f32le",
    ])
    # Some AAC decoders expose tail padding (<=1 AAC-LC frame), in contrast
    # to the packet timeline. Never excuse a short stream or offset start.
    if len(pcm) % 8 or not PCM_BYTES <= len(pcm) <= PCM_BYTES + 1024 * 8:
        raise AssertionError(f"unexpected decoded stereo PCM extent: {len(pcm)}")
    samples = array.array("f")
    samples.frombytes(pcm)
    if samples.itemsize != 4:
        raise RuntimeError("host float format cannot inspect f32le")
    if sys.byteorder != "little":
        samples.byteswap()
    if not all(math.isfinite(x) for x in samples):
        raise AssertionError("nonfinite decoded PCM")

    # AAC is lossy: measure energy in 10-ms bins, not exact individual
    # waveform samples. A burst onset must stay within 50ms of the source
    # marker, and audio/video markers must agree within one video frame
    # plus the 10ms measurement bin. Quiet guards catch continuous audio.
    bin_frames = SAMPLE_RATE // 100

    def rms(first):
        data = samples[2 * first:2 * (first + bin_frames)]
        return math.sqrt(sum(x * x for x in data) / len(data))

    offsets_ms = []
    for expected, observed in zip(expected_flashes, flashes):
        expected_time = expected * 2 / 25
        target = expected * 2 * SAMPLE_RATE // 25
        first = max(0, target - 5 * bin_frames)
        onset = next(
            (i for i in range(first, target + 6 * bin_frames, bin_frames)
             if rms(i) > 0.06),
            None,
        )
        if onset is None or abs(onset - target) > SAMPLE_RATE / 20:
            raise AssertionError(f"missing or delayed audio burst at {expected_time}s")
        if rms(target + 25 * bin_frames) >= 0.05:
            raise AssertionError(f"missing quiet guard after burst at {expected_time}s")
        av_offset = onset / SAMPLE_RATE - observed * 2 / 25
        if abs(av_offset) > 0.09:
            raise AssertionError(f"A/V marker offset {av_offset:.4f}s at {expected_time}s")
        offsets_ms.append(round(av_offset * 1000, 1))

    difference = sum(abs(samples[2*i] - samples[2*i+1]) for i in range(SAMPLES))
    if difference < 1 or not math.isfinite(difference):
        raise AssertionError("decoded stereo channels are not distinguishable")
    print(f"decoded synthetic flash frames={flashes}, audio/video offsets_ms="
          f"{offsets_ms}, PCM samples/ch={len(pcm)//8} (AAC tail allowed)")


def test_fixture(args, root):
    rgb, pcm = generate_fixture(root)
    output = root / "synthetic-media-only.mp4"
    print("SYNTHETIC_MEDIA_ONLY: no MAGI model, decoder, or inference executed")
    print(f"RGB bytes={VIDEO_BYTES}, frames={VIDEO_FRAMES}, "
          f"stereo PCM bytes={PCM_BYTES}, frames/channel={SAMPLES}, duration=10s")

    bad_rgb = root / "bad-size.rgb24"
    bad_pcm = root / "bad-size.f32le"
    bad_rgb.write_bytes(b"short")
    bad_pcm.write_bytes(b"short")
    expect_failure(args, bad_rgb, pcm, root / "reject-rgb.mp4", "RGB size mismatch")
    expect_failure(args, rgb, bad_pcm, root / "reject-pcm.mp4", "PCM size mismatch")
    expect_failure(
        args, rgb, pcm, root / "reject-missing-ffmpeg.mp4",
        "nonexistent ffmpeg", ffmpeg=root / "missing-ffmpeg",
    )

    existing = root / "existing.mp4"
    sentinel = b"do not overwrite\n"
    existing.write_bytes(sentinel)
    result = run_adapter(args, rgb, pcm, existing)
    if result.returncode == 0 or existing.read_bytes() != sentinel:
        raise AssertionError("existing output must be rejected and left unchanged")
    print("negative fixture passed: existing output not overwritten")

    result = run_adapter(args, rgb, pcm, output)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"media adapter exited with status {result.returncode}")
    if not output.is_file() or output.stat().st_size == 0:
        raise AssertionError("media adapter did not create the MP4")
    verify_markers(args.ffmpeg, output)
    print(f"synthetic media-only MP4 fixture passed: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", required=True, type=Path,
                        help="path to a locally available ffmpeg executable")
    parser.add_argument("--ffprobe", type=Path,
                        help="optional locally available ffprobe executable")
    parser.add_argument("--work-dir", type=Path,
                        help="new output directory to preserve fixture artifacts")
    args = parser.parse_args()
    if args.work_dir is not None:
        root = args.work_dir.resolve()
        root.mkdir(parents=True, exist_ok=False)
        test_fixture(args, root)
    else:
        with tempfile.TemporaryDirectory(prefix="magi2-synthetic-media-") as tmp:
            test_fixture(args, Path(tmp))


if __name__ == "__main__":
    main()
