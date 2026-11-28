#!/usr/bin/env python3
"""
T17 R2 index sync: regenerate `index.json` from the current safetensors
header in `model-00001-of-00001-q4g64.safetensors`. The header is the
source of truth for what tensors the shard carries; the index's
`weight_map` and `padding_map` mirror it so the Genie loader's discovery
path is uniform with the converter-emitted format.

Run after generate.py; idempotent.
"""

import json
import struct
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent
SHARD_NAME = "model-00001-of-00001-q4g64.safetensors"
INDEX_PATH = FIXTURE_DIR / "index.json"
SHARD_PATH = FIXTURE_DIR / SHARD_NAME
PAD_PREFIX = "__genie_align_"


def read_safetensors_header(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, header_len


def main():
    header, header_len = read_safetensors_header(SHARD_PATH)
    real_tensors = {
        name: SHARD_NAME for name in header if not name.startswith(PAD_PREFIX)
    }
    pad_tensors = [
        name for name in header if name.startswith(PAD_PREFIX)
    ]
    pad_tensors.sort()

    # Index.json total_size = real bytes only, no padding.
    real_size = 0
    for name, meta in header.items():
        if name.startswith(PAD_PREFIX):
            continue
        offsets = meta["data_offsets"]
        real_size += offsets[1] - offsets[0]

    pad_total = 0
    for name in pad_tensors:
        offsets = header[name]["data_offsets"]
        pad_total += offsets[1] - offsets[0]

    # Preserve the existing metadata block where possible.
    if INDEX_PATH.exists():
        with open(INDEX_PATH) as f:
            existing = json.load(f)
        metadata = dict(existing.get("metadata", {}))
        # Ensure the block-shape matches Genie's expectation.
    else:
        metadata = {}

    metadata["total_size"] = real_size
    metadata.setdefault("quantization", {"mode": "affine", "bits": 4, "group_size": 64})
    metadata.setdefault(
        "converter", {"name": "make_fixture", "version": "0.0.0"}
    )
    metadata.setdefault("manifest_sha256", "fixture")
    metadata["alignment"] = 64
    metadata["alignment_pad_prefix"] = PAD_PREFIX
    metadata["alignment_pad_bytes"] = {SHARD_NAME: pad_total}
    metadata["alignment_pad_bytes_total"] = pad_total
    metadata.setdefault("excluded_keys", [])
    metadata["source_shards"] = metadata.get(
        "source_shards",
        {SHARD_NAME: {"source": "fixture", "source_sha256": "fixture"}},
    )

    out = {
        "metadata": metadata,
        "weight_map": real_tensors,
        "padding_map": {SHARD_NAME: pad_tensors},
    }
    with open(INDEX_PATH, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(
        f"[sync_index] wrote {len(real_tensors)} real + "
        f"{len(pad_tensors)} padding entries; real_size={real_size:,} "
        f"pad_total={pad_total:,}"
    )


if __name__ == "__main__":
    main()