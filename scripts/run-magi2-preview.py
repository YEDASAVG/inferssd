#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run native InferSSD MAGI-2 Preview text-to-video and publish a verified MP4."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unicodedata


def normalize_prompt(text, path):
    if path is not None:
        text = path.read_bytes().decode("utf-8-sig")
    return unicodedata.normalize("NFC", text).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", default="inferssd-magi2-preview",
                        help="native InferSSD executable, default inferssd-magi2-preview on PATH")
    for flag in ("model", "text-encoder", "turbo", "audio"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--device", required=True, help="exact GGML device name, e.g. CUDA0")
    positive = parser.add_mutually_exclusive_group(required=True)
    positive.add_argument("--prompt")
    positive.add_argument("--prompt-file", type=Path)
    negative = parser.add_mutually_exclusive_group()
    negative.add_argument("--negative-prompt", help="defaults to the official negative prompt")
    negative.add_argument("--negative-prompt-file", type=Path)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--ssd-settings", type=Path)
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.width < 16 or args.height < 16 or args.width % 16 or args.height % 16:
            raise ValueError("width and height must be positive multiples of 16")
        if not 1 <= args.steps <= 100 or not 0 <= args.seed < 2**64:
            raise ValueError("steps must be 1-100 and seed an unsigned 64-bit integer")
        if args.threads is not None and args.threads < 1:
            raise ValueError("threads must be positive")
        if args.output.suffix.lower() != ".mp4" or not args.output.parent.is_dir():
            raise ValueError("output must be an MP4 path in an existing directory")
        if os.path.lexists(args.output):
            raise FileExistsError(f"output already exists: {args.output}")

        native = shutil.which(args.native)
        ffmpeg = shutil.which(args.ffmpeg)
        ffprobe = shutil.which(args.ffprobe) if args.ffprobe is not None else None
        if native is None or ffmpeg is None or (args.ffprobe is not None and ffprobe is None):
            raise ValueError("native InferSSD tool, FFmpeg, or requested ffprobe executable not found")
        prompt = normalize_prompt(args.prompt, args.prompt_file)
        if not prompt or len(prompt) > 1 << 20:
            raise ValueError("prompt must be nonempty and at most 1 MiB in UTF-8")

        with tempfile.TemporaryDirectory(prefix=".magi2-preview-", dir=args.output.parent) as temp:
            staging = Path(temp)
            raw = staging / "raw"
            raw.mkdir()
            prompt_file = staging / "prompt.txt"
            prompt_file.write_bytes(prompt)
            command = [native, "--prompt-file", str(prompt_file), "--output-dir", str(raw)]
            for flag in ("model", "text_encoder", "turbo", "audio", "device", "width", "height",
                         "steps", "seed", "threads", "ssd_settings", "telemetry"):
                value = getattr(args, flag)
                if value is not None:
                    command.extend(("--" + flag.replace("_", "-"), str(value)))
            if args.negative_prompt is not None or args.negative_prompt_file is not None:
                negative_file = staging / "negative.txt"
                negative_file.write_bytes(normalize_prompt(args.negative_prompt, args.negative_prompt_file))
                command.extend(("--negative-prompt-file", str(negative_file)))
            subprocess.run(command, stdin=subprocess.DEVNULL, check=True)

            media = Path(__file__).with_name("encode-magi2-preview-media.py")
            command = [sys.executable, str(media), "--rgb", str(raw / "video.rgb"),
                       "--pcm", str(raw / "audio.f32le"), "--width", str(args.width),
                       "--height", str(args.height), "--ffmpeg", ffmpeg, "--output", str(args.output)]
            if ffprobe is not None:
                command.extend(("--ffprobe", ffprobe))
            subprocess.run(command, stdin=subprocess.DEVNULL, check=True)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"MAGI-2 Preview: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
