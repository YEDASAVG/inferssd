#!/usr/bin/env python3
"""Media-only adapter for the native 10-second MAGI-2 Preview RGB8/PCM boundary.

No model/latent loading, inference, resampling, or frame interpolation.
FFmpeg only encodes H.264/AAC, muxes and independently verifies the streams.
"""
import argparse
from array import array
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

FPS = Fraction(25, 2)
FRAMES = 125
RATE = 44100
SAMPLES = 441000
SECONDS = Fraction(10)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def executable(value, name, required=True):
    if value is None:
        value = shutil.which(name)
    elif not Path(value).is_file():
        value = shutil.which(value)
    if value is None:
        require(not required, f"{name} not found; supply --{name} with an existing local executable")
        return None
    path = Path(value).resolve(strict=True)
    require(path.is_file(), f"{name} is not an executable file")
    return str(path)


def run(command, timeout):
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout, check=False)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"media command failed ({result.returncode}): {detail[-4000:]}")
    return result.stdout


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def inspect_input(path, expected_bytes, pcm=False):
    require(path.is_file(), f"missing raw input: {path}")
    before = identity(path)
    require(before[2] == expected_bytes,
            f"raw {'PCM' if pcm else 'RGB'} size mismatch: got {before[2]}, expected {expected_bytes}")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
            if pcm:
                floats = array("f")
                require(floats.itemsize == 4, "host cannot read 32-bit floats")
                floats.frombytes(chunk)
                if sys.byteorder != "little":
                    floats.byteswap()
                require(all(math.isfinite(x) for x in floats), "nonfinite input PCM")
    require(identity(path) == before, f"input changed while reading: {path}")
    return before, digest.hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_HEADER = re.compile(r"^#([a-z_]+)\s+(\d+):\s*(.*?)\s*$")


def parse_checksum_streams(text):
    """Parse FFmpeg framecrc / framemd5 timebases and timestamped records."""
    streams, records = {}, {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            match = _HEADER.match(line)
            if match:
                name, index, value = match.groups()
                streams.setdefault(int(index), {})[name] = value
            continue
        fields = line.split(",")
        require(len(fields) >= 6, "invalid FFmpeg checksum record")
        index, _dts, pts, duration, size = [int(x.strip()) for x in fields[:5]]
        require(duration > 0 and size > 0, "nonpositive frame or packet extent")
        records.setdefault(index, []).append((pts, duration, size))
    require(len(streams) == 2 and set(streams) == set(records),
            "MP4 must contain exactly two nonempty streams")
    by_type = {}
    for index, meta in streams.items():
        typ = meta.get("media_type")
        require(typ in ("video", "audio") and typ not in by_type,
                "MP4 must contain one video and one audio stream")
        tb = Fraction(meta["tb"])
        require(tb > 0, "invalid stream timebase")
        by_type[typ] = (meta, tb, sorted(records[index], key=lambda p: p[0]))
    require(set(by_type) == {"video", "audio"}, "missing video or audio stream")
    return by_type


def verify_video(track, width, height, decoded):
    meta, tb, frames = track
    require(meta.get("codec_id") == ("rawvideo" if decoded else "h264"), "unexpected video codec")
    require(meta.get("dimensions") == f"{width}x{height}", "video dimensions mismatch")
    require(len(frames) == FRAMES, f"video frame/packet count {len(frames)} != {FRAMES}")
    for i, (pts, duration, size) in enumerate(frames):
        require(pts*tb == i/FPS and duration*tb == 1/FPS,
                f"video timing discontinuity at frame {i}")
        if decoded:
            require(size == width*height*3//2, "unexpected decoded yuv420p frame size")
    return len(frames)


def verify_audio(track, decoded):
    meta, tb, frames = track
    require(meta.get("codec_id") == ("pcm_f32le" if decoded else "aac"), "unexpected audio codec")
    require(meta.get("sample_rate") == str(RATE) and
            meta.get("channel_layout_name", meta.get("channel_layout")) == "stereo",
            "audio must be 44.1 kHz stereo")
    cursor, preroll = Fraction(0), []
    for pts, duration, size in frames:
        start, length = pts*tb, duration*tb
        if start < 0:
            require(not decoded and start+length <= 0, "negative decoded or overlapping AAC preroll")
            preroll.append((start, length))
            continue
        require(start == cursor, f"audio timing discontinuity at {float(cursor):.9f} seconds")
        samples = length*RATE
        require(samples.denominator == 1, "nonintegral audio sample duration")
        if decoded:
            require(size == samples*2*4, "decoded audio sample extent mismatch")
        cursor += length
    require(cursor == SECONDS, f"audio presentation end {float(cursor):.9f}s, expected 10s")
    priming = 0
    if preroll:
        position = preroll[0][0]
        for start, duration in preroll:
            require(start == position, "AAC preroll discontinuity")
            position += duration
        require(position == 0, "AAC preroll does not end at presentation start")
        count = -preroll[0][0]*RATE
        require(count.denominator == 1, "nonintegral AAC preroll")
        priming = int(count)
    return len(frames), priming


def verify_ffprobe(ffprobe, path, width, height, timeout):
    data = json.loads(run([ffprobe, "-v", "error", "-show_streams", "-show_format",
                           "-of", "json", str(path)], timeout))
    streams = data.get("streams", [])
    require(len(streams) == 2, "ffprobe found extra/missing streams")
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    require(video.get("codec_name") == "h264" and audio.get("codec_name") == "aac",
            "ffprobe video/audio codec mismatch")
    require(video.get("width") == width and video.get("height") == height,
            "ffprobe video dimensions mismatch")
    require(Fraction(video.get("avg_frame_rate", "0")) == FPS, "ffprobe average FPS mismatch")
    require(int(audio.get("sample_rate", 0)) == RATE and audio.get("channels") == 2,
            "ffprobe audio geometry mismatch")
    for stream in (video, audio):
        require(Fraction(stream.get("start_time", "0")) == 0, "ffprobe nonzero presentation start")
        if "duration_ts" in stream and "time_base" in stream:
            require(int(stream["duration_ts"])*Fraction(stream["time_base"]) == SECONDS,
                    "ffprobe stream presentation duration mismatch")
        elif "duration" in stream:
            require(abs(Fraction(stream["duration"])-SECONDS) <= Fraction(1, 1000),
                    "ffprobe stream duration mismatch")
    if "nb_frames" in video and video["nb_frames"] != "N/A":
        require(int(video["nb_frames"]) == FRAMES, "ffprobe video frame count mismatch")
    require(data.get("format", {}).get("duration") is not None and
            abs(Fraction(data["format"]["duration"])-SECONDS) <= Fraction(1,1000),
            "ffprobe container duration mismatch")


def verify_media(ffmpeg, ffprobe, path, width, height, timeout):
    common = [ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin",
              "-threads", "1", "-i", str(path), "-map", "0"]
    # Copy compressed packets: preserves MP4 AAC priming and exact presentation
    # durations, including the shortened final packet.
    packets = parse_checksum_streams(run(common+["-c", "copy", "-f", "framecrc", "-"], timeout))
    packet_video = verify_video(packets["video"], width, height, decoded=False)
    packet_audio, priming = verify_audio(packets["audio"], decoded=False)
    # Decode every sample and frame; no trimming flag masks a mismatch.
    decoded = parse_checksum_streams(run(common+["-c:v", "rawvideo", "-pix_fmt", "yuv420p",
                "-threads:v", "1", "-c:a", "pcm_f32le", "-threads:a", "1",
                "-f", "framemd5", "-"], timeout))
    decoded_video = verify_video(decoded["video"], width, height, decoded=True)
    decoded_audio, _ = verify_audio(decoded["audio"], decoded=True)
    if ffprobe:
        verify_ffprobe(ffprobe, path, width, height, timeout)
    return {
        "streams": 2,
        "video": {"codec": "h264", "width": width, "height": height,
                  "fps": str(FPS), "packets": packet_video, "decoded_frames": decoded_video,
                  "start_seconds": 0, "end_seconds": 10},
        "audio": {"codec": "aac", "sample_rate_hz": RATE, "channels": 2,
                  "packets": packet_audio, "decoded_blocks": decoded_audio,
                  "decoded_samples_per_channel": SAMPLES, "aac_preroll_samples": priming,
                  "start_seconds": 0, "end_seconds": 10},
        "av_start_delta_seconds": 0, "av_end_delta_seconds": 0,
        "verification": ["ffmpeg_framecrc", "ffmpeg_framemd5"] + (["ffprobe_json"] if ffprobe else []),
    }


def encode(rgb, pcm, width, height, output, ffmpeg, ffprobe, timeout):
    require(width > 0 and height > 0 and width%2 == 0 and height%2 == 0,
            "RGB dimensions must be positive and even for H.264 yuv420p")
    require(output.suffix.lower() == ".mp4" and output.parent.is_dir(),
            "output must be an MP4 path in an existing directory")
    require(not os.path.lexists(output), f"refusing to replace existing output: {output}")
    rgb, pcm = rgb.resolve(strict=True), pcm.resolve(strict=True)
    require(rgb != pcm and not os.path.samefile(rgb, pcm), "RGB and PCM inputs must be distinct")
    rgb_bytes, pcm_bytes = width*height*3*FRAMES, SAMPLES*2*4
    require(FRAMES/FPS == Fraction(SAMPLES,RATE) == SECONDS, "native input timebases must match exactly")
    rgb_id, rgb_hash = inspect_input(rgb, rgb_bytes)
    pcm_id, pcm_hash = inspect_input(pcm, pcm_bytes, pcm=True)
    with tempfile.TemporaryDirectory(prefix=".magi2-media-", dir=output.parent) as tmp:
        encoded = Path(tmp)/"verified.mp4"
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin",
                   "-filter_threads", "1", "-filter_complex_threads", "1",
                   "-threads", "1", "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", str(rgb),
                   "-threads", "1", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
                   "-i", str(pcm), "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-threads:v", "1", "-c:a", "aac", "-b:a", "192k", "-threads:a", "1",
                   "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart",
                   "-n", str(encoded)]
        encode_start = time.perf_counter()
        run(command, timeout)
        encode_ms = (time.perf_counter()-encode_start)*1000
        require(identity(rgb) == rgb_id and identity(pcm) == pcm_id, "raw input changed during encode")
        verify_start = time.perf_counter()
        report = verify_media(ffmpeg, ffprobe, encoded, width, height, timeout)
        verify_ms = (time.perf_counter()-verify_start)*1000
        ffmpeg_version = run([ffmpeg, "-version"], timeout).splitlines()[0]
        ffprobe_version = run([ffprobe, "-version"], timeout).splitlines()[0] if ffprobe else None
        report.update({"format": "inferssd-magi2-preview-media-v1", "media_only": True,
                       "model_execution_verified": False, "duration_seconds": 10,
                       "encode_mux_wall_ms": round(encode_ms,3), "verification_wall_ms": round(verify_ms,3),
                       "ffmpeg_version": ffmpeg_version, "ffprobe_version": ffprobe_version,
                       "rgb_input_bytes": rgb_bytes, "rgb_input_sha256": rgb_hash,
                       "pcm_input_bytes": pcm_bytes, "pcm_input_sha256": pcm_hash,
                       "mp4_bytes": encoded.stat().st_size, "mp4_sha256": sha256_file(encoded)})
        # Atomically publish, even if a destination appeared during encode.
        # Same directory/filesystem; do not fall back to an overwrite.
        os.link(encoded, output)
        report["output"] = str(output.resolve())
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True, type=Path, help="125 raw RGB24 THWC frames")
    parser.add_argument("--pcm", required=True, type=Path, help="441000 stereo frames as interleaved little-endian F32")
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ffmpeg", help="existing local FFmpeg executable")
    parser.add_argument("--ffprobe", help="optional existing local ffprobe executable")
    parser.add_argument("--timeout", type=int, default=180, help="per media command timeout in seconds")
    args = parser.parse_args()
    try:
        require(args.timeout > 0, "timeout must be positive")
        ffmpeg = executable(args.ffmpeg, "ffmpeg")
        ffprobe = executable(args.ffprobe, "ffprobe", required=args.ffprobe is not None)
        result = encode(args.rgb, args.pcm, args.width, args.height, args.output,
                        ffmpeg, ffprobe, args.timeout)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.TimeoutExpired) as ex:
        print(f"magi2 media: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
