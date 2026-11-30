#!/usr/bin/env python3
"""Index the audited original Stable Audio decoder without copying model bytes.

Create a same-volume hard link in an independent output directory (the
verified native Safetensors source index requires a sibling shard name),
and a manifest mapping only the 182 decoder tensors. Do not move or edit
the original checkpoint, decode any tensors, instantiate PyTorch, or
fall back to a payload copy if hard-link creation fails.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct

PREFIX = "pretransform.model.decoder."
HEADER_BYTES = 96168
HEADER_SHA256 = "d53f9b53bc64026d02a01b747d3dc82bd3d5943cdd146e6cce6c907076fe2b6a"
FILE_BYTES = 4853889016
DECODER_BYTES = 312490504
DECODER_TENSORS = 182
SHARD = "model.safetensors"
MANIFEST = "stable-audio-decoder.safetensors.index.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decoder_metadata(source):
    """Read the eight-byte header length and audited metadata, never payload."""
    with source.open("rb") as fp:
        size = os.fstat(fp.fileno()).st_size
        require(size == FILE_BYTES, "unexpected Stable Audio checkpoint size")
        prefix = fp.read(8)
        require(len(prefix) == 8 and struct.unpack("<Q", prefix)[0] == HEADER_BYTES,
                "unexpected Safetensors header length")
        raw = fp.read(HEADER_BYTES)
        require(len(raw) == HEADER_BYTES and hashlib.sha256(raw).hexdigest() == HEADER_SHA256,
                "unexpected Stable Audio checkpoint header SHA256")
        header = json.loads(raw)
    tensors = {key: spec for key, spec in header.items() if key.startswith(PREFIX)}
    require(len(tensors) == DECODER_TENSORS, "unexpected decoder inventory")
    spans = []
    total = 0
    for key, spec in tensors.items():
        shape = spec["shape"]
        require(spec["dtype"] == "F32" and len(key) < 64
                and len(shape) in (1, 3)
                and all(isinstance(d, int) and d > 0 for d in shape),
                f"invalid decoder tensor: {key}")
        first, last = spec["data_offsets"]
        require(0 <= first < last <= size - 8 - HEADER_BYTES
                and last - first == 4 * math.prod(shape),
                f"invalid decoder tensor extent: {key}")
        spans.append((first, last))
        total += last - first
    spans.sort()
    require(total == DECODER_BYTES and all(a[1] <= b[0] for a, b in zip(spans, spans[1:])),
            "decoder storage size or overlap")
    return tensors


def index_decoder(checkpoint, output_dir):
    checkpoint = checkpoint.resolve(strict=True)
    tensors = decoder_metadata(checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve(strict=True)
    require(checkpoint.parent != output_dir, "choose an independent output directory")
    shard = output_dir / SHARD
    manifest = output_dir / MANIFEST
    text = json.dumps({
        "metadata": {"total_size": DECODER_BYTES},
        "weight_map": {key: SHARD for key in tensors},
    }, indent=2) + "\n"
    if os.path.lexists(shard):
        require(not shard.is_symlink() and shard.is_file()
                and os.path.samefile(checkpoint, shard), "existing shard is not an original-file hard link")
    else:
        # No fallback to copy: separate paths refer to one identical file.
        os.link(checkpoint, shard)
    require(os.path.samefile(checkpoint, shard), "shard identity mismatch")
    decoder_metadata(shard)
    if os.path.lexists(manifest):
        require(not manifest.is_symlink() and manifest.is_file() and manifest.read_text() == text,
                "existing manifest does not match the checked decoder")
    else:
        with manifest.open("x", encoding="utf-8") as fp:
            fp.write(text)
    print(f"Verified {len(tensors)} decoder tensors, {DECODER_BYTES} payload bytes; original file hard-linked")
    print(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    index_decoder(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
