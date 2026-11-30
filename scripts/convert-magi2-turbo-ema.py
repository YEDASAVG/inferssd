#!/usr/bin/env python3
"""Offline import of the pinned MAGI-2 Preview Turbo decoder EMA.

This is a checkpoint-format conversion, never an inference reader or runner.
No torch, pickle.load, model execution or network. The exact audited metadata
revision is pinned; other revisions fail closed. Rank-5 Conv3d weights are
normalized from [OC,IC,KT,KH,KW] to [OC*IC,KT,KH,KW] without reordering bytes.
InferSSD subsequently opens the emitted manifest through its shared source index.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickletools
import struct
import zipfile

PREFIX = "checkpoint-340000"
METADATA_SHA = "1130dff7df0533a6c6818678e5920d7cd1ce9519ef6ca567506375cdb30d5e26"
METADATA_BYTES = 78541
DECODER_BYTES = 428491568
LAST = {
    "decoder.conv_out.conv.weight": (
        "494", (12, 64, 3, 3, 3),
        "20629f18e2ce57654dc52eca12f1e9d4a19127a6812b6ca8c97cf90f2ae8d098",
    ),
    "decoder.conv_out.conv.bias": (
        "495", (12,),
        "544aa91e8d4b9a5d1bf49757c6d271138592e176b3ec20356691ddfb914a8f54",
    ),
}
INTS = ("BININT", "BININT1", "BININT2")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def int_tuple(ops, i):
    marked = ops[i][0] == "MARK"
    i += int(marked)
    values = []
    while ops[i][0] in INTS:
        values.append(ops[i][1])
        i += 1
    require(ops[i][0] == ("TUPLE" if marked else f"TUPLE{len(values)}"),
            "unexpected tensor shape/stride tuple")
    return tuple(values), i + 1


def tensor_specs(zf):
    """Static decode of the audited opcode schema, not a general unpickler."""
    require(len(zf.namelist()) == len(set(zf.namelist())), "duplicate ZIP members")
    meta = f"{PREFIX}/data.pkl"
    require(zf.getinfo(meta).file_size == METADATA_BYTES, "unsupported metadata length")
    metadata = zf.read(meta)
    require(hashlib.sha256(metadata).hexdigest() == METADATA_SHA, "unsupported metadata SHA256")
    byteorder = f"{PREFIX}/byteorder"
    require(zf.getinfo(byteorder).file_size == 6 and zf.read(byteorder) == b"little",
            "non-little-endian checkpoint")
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(metadata)]
    ema = ops.index(("BINUNICODE", "ema_state_dict"))
    # The pinned pickle's memo entries describe the standard F32 tensor rebuild.
    for memo, definition in [(11, ("GLOBAL", "torch._utils _rebuild_tensor_v2")),
                             (12, ("BINUNICODE", "storage")),
                             (13, ("GLOBAL", "torch FloatStorage"))]:
        i = ops.index(("BINPUT", memo))
        require(ops[i-1] == definition, f"unexpected tensor memo {memo}")
    specs = {}
    ids = set()
    for j, (op, name) in enumerate(ops):
        if j <= ema or op != "BINUNICODE" or not name.startswith("module.decoder."):
            continue
        require(ops[j+2] == ("BINGET", 11) and ops[j+5] == ("BINGET", 12)
                and ops[j+6] == ("BINGET", 13) and ops[j+7][0] == "BINUNICODE"
                and ops[j+9] == ("BINUNICODE", "cuda:0") and ops[j+11][0] in INTS
                and ops[j+14] == ("BINPERSID", None) and ops[j+15] == ("BININT1", 0),
                f"unexpected F32 EMA record: {name}")
        storage = ops[j+7][1]
        elems = ops[j+11][1]
        shape, i = int_tuple(ops, j+16)
        require(ops[i][0] == "LONG_BINPUT", f"missing shape memo: {name}")
        stride, _ = int_tuple(ops, i+1)
        require(len(shape) in (1, 4, 5) and all(d > 0 for d in shape)
                and elems == math.prod(shape)
                and stride == tuple(math.prod(shape[d+1:]) for d in range(len(shape))),
                f"unexpected noncontiguous tensor: {name}")
        name = name.removeprefix("module.")
        require(name not in specs and storage not in ids, f"duplicate EMA tensor: {name}")
        member = f"{PREFIX}/data/{storage}"
        extent = zf.getinfo(member).file_size
        require(extent == 4*elems, f"storage extent mismatch: {name}")
        if name in LAST:
            require((storage, shape) == LAST[name][:2], f"last convolution mismatch: {name}")
        raw_shape = (shape[0]*shape[1], *shape[2:]) if len(shape) == 5 else shape
        specs[name] = (storage, raw_shape, extent)
        ids.add(storage)
    require(len(specs) == 80 and ids == {str(i) for i in range(416, 496)}
            and sum(v[2] for v in specs.values()) == DECODER_BYTES
            and all(name in specs for name in LAST), "unexpected EMA decoder inventory")
    return specs


def convert(checkpoint, output, all_decoder):
    with zipfile.ZipFile(checkpoint) as zf:
        specs = tensor_specs(zf)
        if not all_decoder:
            specs = {name: specs[name] for name in LAST}
        name = "turbo-ema-decoder" if all_decoder else "turbo-ema-final"
        shard = output / (name + ".safetensors")
        manifest = output / (name + ".safetensors.index.json")
        shard_tmp = shard.with_suffix(".safetensors.partial")
        manifest_tmp = manifest.with_suffix(".json.partial")
        output.mkdir(parents=True, exist_ok=True)
        require(not any(p.exists() for p in (shard, manifest, shard_tmp, manifest_tmp)),
                "output already exists; choose a new output directory")

        header = {}
        weight_map = {}
        offset = 0
        for key, (_, shape, size) in specs.items():
            header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset+size]}
            weight_map[key] = shard.name
            offset += size
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * (-len(encoded) % 8)
        try:
            with shard_tmp.open("xb") as target:
                target.write(struct.pack("<Q", len(encoded)))
                target.write(encoded)
                for key, (storage, _, size) in specs.items():
                    digest = hashlib.sha256()
                    written = 0
                    with zf.open(f"{PREFIX}/data/{storage}") as source:
                        while True:
                            data = source.read(1 << 20)
                            if not data:
                                break
                            target.write(data)
                            digest.update(data)
                            written += len(data)
                    require(written == size, f"truncated payload: {key}")
                    if key in LAST:
                        require(digest.hexdigest() == LAST[key][2], f"last convolution SHA mismatch: {key}")
            with manifest_tmp.open("x", encoding="utf-8") as target:
                json.dump({"metadata": {"total_size": offset}, "weight_map": weight_map}, target, indent=2)
                target.write("\n")
            shard_tmp.rename(shard)
            manifest_tmp.rename(manifest)
        finally:
            for partial in (shard_tmp, manifest_tmp):
                if partial.exists():
                    partial.unlink()
        print(f"Verified 80-tensor EMA metadata; exported {len(specs)} F32 tensors, {offset} payload bytes")
        print(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all-decoder", action="store_true",
                        help="also import the rest of the 80-tensor decoder (409 MiB); default final layer only")
    args = parser.parse_args()
    convert(args.checkpoint, args.output, args.all_decoder)


if __name__ == "__main__":
    main()
