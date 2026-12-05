#!/usr/bin/env python3
"""Build an aligned, lossless expert sidecar from local GGUF shards."""

import argparse
import hashlib
import json
import os
import re
import struct
from collections import defaultdict
from pathlib import Path

from gguf import GGUFReader


ALIGNMENT = 4096
HEADER = struct.Struct("<8sQQ")
ENTRY = struct.Struct("<64s8Q")
MAGIC = b"PRISMMO2"
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight")


def aligned(size):
    return (size + ALIGNMENT - 1) & -ALIGNMENT


def index_shards(shards, wanted):
    groups = defaultdict(list)
    identities = []
    for path in shards:
        reader = GGUFReader(path)
        with path.open("rb") as source:
            header = hashlib.sha256(source.read(reader.data_offset)).hexdigest()
        identities.append({"file": path.name, "size": path.stat().st_size, "header_sha256": header})
        for tensor in reader.tensors:
            match = EXPERT.fullmatch(tensor.name)
            if not match:
                continue
            layer = int(match[1])
            if wanted and layer not in wanted:
                continue
            shape = tuple(int(dimension) for dimension in tensor.shape)
            if len(shape) != 3 or shape[2] == 0 or tensor.n_bytes % shape[2]:
                raise ValueError(f"{tensor.name}: expected equal expert rows")
            groups[layer].append((path, tensor, shape))
    if not groups or (wanted and groups.keys() != wanted):
        raise ValueError("Selected layers were not found in the GGUF shards")
    return groups, identities


def plan_layers(groups):
    layouts = []
    next_offset = 0
    for layer, tensors in sorted(groups.items()):
        slots = {tensor.name.rsplit(".", 2)[1] for _, tensor, _ in tensors}
        if slots not in ({"ffn_gate_up_exps", "ffn_down_exps"},
                         {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) or len(slots) != len(tensors):
            raise ValueError(f"Layer {layer}: expected unique gate, up and down expert weights")
        n_experts = tensors[0][2][2]
        fields = []
        width = 0
        for path, tensor, shape in tensors:
            if shape[2] != n_experts:
                raise ValueError(f"{tensor.name}: different number of experts")
            stride = int(tensor.n_bytes) // n_experts
            fields.append({
                "tensor": tensor.name, "shard": path.name, "gguf_offset": int(tensor.data_offset),
                "type": tensor.tensor_type.name, "type_id": int(tensor.tensor_type),
                "shape": shape, "offset": width, "bytes": stride,
            })
            width += stride
        record_bytes = aligned(width)
        layouts.append({
            "layer": layer, "experts": n_experts, "offset": next_offset,
            "record_bytes": record_bytes, "tensors": fields,
        })
        next_offset += n_experts * record_bytes
    return layouts


def write_pack(destination, groups, identities, layouts):
    manifest = json.dumps({
        "version": 2, "alignment": ALIGNMENT, "shards": identities, "layers": layouts,
    }, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    entries = []
    for layout in layouts:
        for field in layout["tensors"]:
            name = field["tensor"].encode("ascii")
            if len(name) >= 64:
                raise ValueError(f"{field['tensor']}: tensor name is too long")
            entries.append(ENTRY.pack(
                name, field["bytes"], layout["offset"], layout["record_bytes"], field["offset"],
                layout["experts"], *field["shape"][:2], field["type_id"],
            ))
    start = aligned(HEADER.size + len(entries) * ENTRY.size + len(manifest))
    temporary = destination.with_name(destination.name + ".partial")
    if destination.exists():
        raise FileExistsError(destination)
    with temporary.open("xb") as target:
        try:
            target.write(HEADER.pack(MAGIC, len(entries), start))
            target.writelines(entries)
            target.write(manifest)
            target.write(bytes(start - target.tell()))
            for layout in layouts:
                layer = layout["layer"]
                width = layout["record_bytes"]
                rows = [
                    memoryview(tensor.data).cast("B")
                    for _, tensor, _ in groups[layer]
                ]
                record = bytearray(width)
                for expert in range(layout["experts"]):
                    for data, field in zip(rows, layout["tensors"], strict=True):
                        length = field["bytes"]
                        offset = field["offset"]
                        record[offset:offset + length] = data[expert*length:(expert + 1)*length]
                    target.write(record)
                print(f"Layer {layer}: {layout['experts']} experts, {width:,} bytes each", flush=True)
            target.flush()
            os.fsync(target.fileno())
        except BaseException:
            target.close()
            temporary.unlink()
            raise
    # Publish only a complete file and avoid replacing an existing sidecar.
    try:
        verify_samples(temporary, groups, layouts)
        os.link(temporary, destination)
    finally:
        temporary.unlink()


def verify_samples(path, groups, layouts):
    with path.open("rb") as source:
        magic, count, start = HEADER.unpack(source.read(HEADER.size))
        if (magic != MAGIC or count != sum(len(layout["tensors"]) for layout in layouts)
                or start % ALIGNMENT or start < HEADER.size + count * ENTRY.size):
            raise ValueError("Invalid sidecar header")
        for layout in layouts:
            for expert in sorted({0, layout["experts"] // 2, layout["experts"] - 1}):
                position = start + layout["offset"] + expert * layout["record_bytes"]
                for (_, tensor, _), field in zip(groups[layout["layer"]], layout["tensors"], strict=True):
                    count = field["bytes"]
                    source.seek(position + field["offset"])
                    expected = memoryview(tensor.data).cast("B")[expert*count:(expert + 1)*count]
                    if source.read(count) != expected:
                        raise ValueError(f"Byte mismatch: {field['tensor']} expert {expert}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    groups, identities = index_shards(args.shards, set(args.layers or ()))
    layouts = plan_layers(groups)
    write_pack(args.out, groups, identities, layouts)
    print(f"Verified packed samples in {args.out}")


if __name__ == "__main__":
    main()
