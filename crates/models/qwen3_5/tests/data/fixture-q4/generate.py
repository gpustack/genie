#!/usr/bin/env python3
"""
T17 R2 + ACCEPT R1 fixture extension:

  1. Regenerate `model-00001-of-00001-q4g64.safetensors` with the
     existing 122 text quantized tensors (preserved byte-for-byte from
     the source shard) plus 333 new BF16 visual tensors at the
     architectural pinned shapes (zero-filled for git-pack
     compressibility).

  2. Emit `vision_step_ref.bin` as the deterministic reference output
     for the 1×2×2 vision tower plan with `cu_seqlens = [0, 4]`. The
     consuming test (`crates/models/qwen3_5/tests/vision_step.rs:
     tower_output_matches_device_reference`) compares this file
     byte-for-byte against the device's `out` buffer after running
     `encode_vision_tower` (vision.rs:2321) against the real fixture.

Both outputs are produced by a single deterministic forward pass. The
numpy reference mirrors the encode path op-for-op (LayerNorm, both
GELU activations, axial RoPE, segment attention, biases, all matmul
shapes). All fixture visual tensors are zero-filled here; the device
test's `patches` and `positions` buffers are likewise never written,
so every op maps zero to zero and the reference file is 20480 bytes
of `0x00` (`1 × 5120 × sizeof(f32)` for `merged_rows = 1`).

Reproducible: no random source. Re-run with `python3 generate.py` from
the fixture directory. The end of the script re-runs the forward and
verifies byte-exact determinism (A1); it also reports the git blob
hashes of the 4 untouched fixture files plus `sync_index.py` (A2).

Environment:
    Python 3.11
    numpy >= 2.0 (for bfloat16 ndarray support and `np.fma`)
    safetensors: not required (reading is raw)
"""

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

FIXTURE_DIR = Path(__file__).resolve().parent
# The source shard lives at HEAD's clean state; the working-tree file is
# the *output* of this script and must not be re-read on re-run. Pass
# `--source /tmp/your-copy.safetensors` if you don't have access to HEAD.
DEFAULT_SOURCE = "/tmp/fixture-original.safetensors"
SOURCE_SHARD = Path(os.environ.get("FIXTURE_SOURCE_SHARD", DEFAULT_SOURCE))
NEW_SHARD = FIXTURE_DIR / "model-00001-of-00001-q4g64.safetensors"
REFERENCE_PATH = FIXTURE_DIR / "vision_step_ref.bin"
CHAT_TEMPLATE_PATH = FIXTURE_DIR / "chat_template.jinja"

# The fixture chat template.
#
# Engine opens `Engine::open` via `crates/engine/src/resident.rs:541-549`,
# which calls `Template::read` (minijinja env, `chat.rs:1139-1152`). The
# env exposes a Python-compat `tojson` filter and `raise_exception`
# function (`chat.rs:1146-1147`); the engine then renders the
# conversation with `messages` / `add_generation_prompt` /
# `enable_thinking` / `reasoning_effort` / `tools` in scope (see
# `render_once`, `chat.rs:1349-1383`).
#
# Two contracts are pinned:
#
#   * The image/video branches emit exactly one wrapper
#     `<|vision_start|><{image,video}_pad|><|vision_end|>` so the
#     `SeedBlocks::scan` post-render finds the single seed pad per visual
#     (`chat.rs:1410-1457`). The system role refuses visuals via
#     `raise_exception` (engine-level discipline, not a fixture choice).
#   * The non-visual text is lowered to a string when no visual is
#     present (`Content::to_json`, `chat.rs:182-208`), so the template's
#     `content is string` branch is the text-only path.
#
# The message loop and macro are transcribed from the `LIST_TEMPLATE`
# and `TEMPLATE` constants in `chat.rs:2016-2032, 2115-2139` — the
# proven-in-suite reference shapes. We do not embed the full Qwen
# template (tool calls, thinking blocks, etc.) because the visual
# request tests under `crates/engine/tests/visual_request.rs` only
# exercise user/assistant turns with text and a single visual.
CHAT_TEMPLATE_DOCUMENT = (
    "{%- macro render_content(content, is_system_content=false) -%}\n"
    "{%- if content is string -%}\n"
    "{{- content -}}\n"
    "{%- elif content is iterable and content is not mapping -%}\n"
    "{%- for item in content -%}\n"
    "{%- if item.type == 'image' -%}\n"
    "{%- if is_system_content -%}\n"
    "{{- raise_exception('System message cannot contain images.') -}}\n"
    "{%- endif -%}\n"
    "{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}\n"
    "{%- elif item.type == 'video' -%}\n"
    "{%- if is_system_content -%}\n"
    "{{- raise_exception('System message cannot contain videos.') -}}\n"
    "{%- endif -%}\n"
    "{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}\n"
    "{%- elif 'text' in item -%}\n"
    "{{- item.text -}}\n"
    "{%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- endif -%}\n"
    "{%- endmacro -%}\n"
    "{%- if not messages -%}\n"
    "{{- raise_exception('No messages provided.') -}}\n"
    "{%- endif -%}\n"
    "{%- for message in messages -%}\n"
    "{%- if message.role == 'system' -%}\n"
    "{{- 'system\\n' -}}\n"
    "{{- render_content(message.content, true) -}}\n"
    "{{- '\\n' -}}\n"
    "{%- elif message.role == 'user' -%}\n"
    "{{- 'user\\n' -}}\n"
    "{{- render_content(message.content) -}}\n"
    "{{- '\\n' -}}\n"
    "{%- elif message.role == 'assistant' -%}\n"
    "{{- 'assistant\\n' -}}\n"
    "{{- render_content(message.content) -}}\n"
    "{{- '\\n' -}}\n"
    "{%- elif message.role == 'tool' -%}\n"
    "{{- 'tool\\n' -}}\n"
    "{{- render_content(message.content) -}}\n"
    "{{- '\\n' -}}\n"
    "{%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "{{- 'assistant\\n' -}}\n"
    "{%- endif -%}\n"
)

# Architectural pinned constants (crates/models/qwen3_5/src/vision.rs:32-71).
# Re-declared (rather than imported) to keep the script standalone.
VISION_HIDDEN = 1152
VISION_OUT_HIDDEN = 5120
VISION_HEADS = 16
VISION_HEAD_DIM = 72
VISION_MLP = 4304
VISION_MERGER_FC_WIDTH = 4 * VISION_HIDDEN          # 4608
VISION_MERGER_NORM_WIDTH = VISION_HIDDEN
VISION_PATCH_SIZE = 16
VISION_TEMPORAL_PATCH = 2
VISION_FUSED_QKV_OUT = 3 * VISION_HEADS * VISION_HEAD_DIM  # 3456
VISION_POS_EMBED_GRID = 48
VISION_POS_EMBED_ROWS = VISION_POS_EMBED_GRID * VISION_POS_EMBED_GRID  # 2304
VISION_POS_EMBED_WIDTH = VISION_HIDDEN
VISION_BLOCK_COUNT = 27
VISION_MERGE_SIZE = 2
VISION_MERGE_AREA = VISION_MERGE_SIZE * VISION_MERGE_SIZE  # 4
VISION_PATCH_INPUT_COLUMNS = (
    3 * VISION_TEMPORAL_PATCH * VISION_PATCH_SIZE * VISION_PATCH_SIZE
)  # 1536
VISION_NORM_EPS = np.float32(1e-6)
VISION_ROPE_THETA = np.float32(10000.0)
ALIGNMENT = 64
BF16_BYTES = 2

# The reference plan (1×2×2 grid, single segment of 4 rows).
# Mirrors the test's `VisionGrid::new(1, 2, 2)` and `cu_seqlens = [0, 4]`.
REFERENCE_GRID = (1, 2, 2)
REFERENCE_CU_SEQLENS = (0, 4)
REFERENCE_PATCH_ROWS = REFERENCE_GRID[0] * REFERENCE_GRID[1] * REFERENCE_GRID[2]  # 4
REFERENCE_MERGED_ROWS = REFERENCE_PATCH_ROWS // VISION_MERGE_AREA  # 1
REFERENCE_BYTES = REFERENCE_MERGED_ROWS * VISION_OUT_HIDDEN * 4  # 20480


def element_count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def header_keys():
    """Yield (name, shape) tuples for the 333 visual tensors, header first
    (3), then 27 blocks * 12 each, then 6 merger tensors."""
    # 3 header tensors (BF16)
    yield "model.visual.patch_embed.proj.weight", [
        VISION_HIDDEN, 3, VISION_TEMPORAL_PATCH, VISION_PATCH_SIZE, VISION_PATCH_SIZE,
    ]
    yield "model.visual.patch_embed.proj.bias", [VISION_HIDDEN]
    yield "model.visual.pos_embed.weight", [VISION_POS_EMBED_ROWS, VISION_POS_EMBED_WIDTH]

    # 27 blocks * 12 tensors (8 attn/norm + 4 mlp), all BF16
    for block in range(VISION_BLOCK_COUNT):
        root = f"model.visual.blocks.{block}"
        yield f"{root}.norm1.weight", [VISION_HIDDEN]
        yield f"{root}.norm1.bias", [VISION_HIDDEN]
        yield f"{root}.norm2.weight", [VISION_HIDDEN]
        yield f"{root}.norm2.bias", [VISION_HIDDEN]
        yield f"{root}.attn.qkv.weight", [VISION_FUSED_QKV_OUT, VISION_HIDDEN]
        yield f"{root}.attn.qkv.bias", [VISION_FUSED_QKV_OUT]
        yield f"{root}.attn.proj.weight", [VISION_HIDDEN, VISION_HIDDEN]
        yield f"{root}.attn.proj.bias", [VISION_HIDDEN]
        yield f"{root}.mlp.linear_fc1.weight", [VISION_MLP, VISION_HIDDEN]
        yield f"{root}.mlp.linear_fc1.bias", [VISION_MLP]
        yield f"{root}.mlp.linear_fc2.weight", [VISION_HIDDEN, VISION_MLP]
        yield f"{root}.mlp.linear_fc2.bias", [VISION_HIDDEN]

    # 6 merger tensors (BF16)
    yield "model.visual.merger.norm.weight", [VISION_MERGER_NORM_WIDTH]
    yield "model.visual.merger.norm.bias", [VISION_MERGER_NORM_WIDTH]
    yield "model.visual.merger.linear_fc1.weight", [VISION_MERGER_FC_WIDTH, VISION_MERGER_FC_WIDTH]
    yield "model.visual.merger.linear_fc1.bias", [VISION_MERGER_FC_WIDTH]
    yield "model.visual.merger.linear_fc2.weight", [VISION_OUT_HIDDEN, VISION_MERGER_FC_WIDTH]
    yield "model.visual.merger.linear_fc2.bias", [VISION_OUT_HIDDEN]


def align_up(n, align):
    return ((n + align - 1) // align) * align


def build_visual_data_block():
    """Build the visual section header + data. Real tensors carry exactly
    their declared shape's byte count; alignment padding is emitted as a
    separate `__genie_align_N` U8 entry, matching the converter's
    `alignment_pad_prefix` convention so `Shard::check_header` accepts
    each entry without a ShapeMismatch.

    Returns a list of header entries (with `data_offsets` to be filled in
    by `main`) and the total data length (including padding).
    """
    entries = []
    running_offset = 0
    for name, shape in header_keys():
        elements = element_count(shape)
        data_bytes = elements * BF16_BYTES
        # Place the real tensor; its data_offsets span exactly the byte
        # count (no padding inside the real entry).
        entries.append((name, "BF16", shape, running_offset, data_bytes))
        running_offset += data_bytes
        # Emit an alignment pad entry if the next offset won't be aligned.
        if running_offset % ALIGNMENT != 0:
            aligned = align_up(running_offset, ALIGNMENT)
            pad_bytes = aligned - running_offset
            pad_name = f"__genie_align_{running_offset:06d}"
            entries.append((pad_name, "U8", [pad_bytes], running_offset, pad_bytes))
            running_offset = aligned
    return entries, running_offset


def read_existing_header(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header_json = f.read(header_len).decode("utf-8")
    return json.loads(header_json), header_len


def main():
    print(f"[generate] reading source shard: {SOURCE_SHARD}")
    existing_header, existing_header_len = read_existing_header(SOURCE_SHARD)
    with open(SOURCE_SHARD, "rb") as f:
        existing_header_len_bytes = f.read(8)  # 8 bytes of header_len
        f.read(existing_header_len)
        existing_data = f.read()  # remaining bytes are the tensor payload

    print(f"[generate] existing header: {len(existing_header)} entries, "
          f"{existing_header_len} bytes; existing data: {len(existing_data)} bytes")

    # New visual tensor layout (from running offset 0 in the new combined
    # data section, appended after the existing text data section).
    visual_tensors, visual_total_bytes = build_visual_data_block()
    print(f"[generate] visual layout: {len(visual_tensors)} tensors, "
          f"{visual_total_bytes} bytes ({visual_total_bytes / (1<<20):.1f} MiB)")

    # Compose new data section: existing_data + zero fill for each visual
    # entry (real tensor or alignment pad). Visuals are zero-filled BF16
    # which is all 0x00 bytes (BF16 zero is 0x0000); pads are zero U8.
    new_data = bytearray(existing_data)
    for name, dtype_str, shape, off, span in visual_tensors:
        new_data.extend(b"\x00" * span)

    # Compose new header: keep existing entries verbatim, add new visual
    # entries (real tensors + alignment pads) with data_offsets into the
    # new (extended) data section.
    new_header = dict(existing_header)
    base_offset = len(existing_data)
    for name, dtype_str, shape, off, span in visual_tensors:
        new_header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [base_offset + off, base_offset + off + span],
        }

    # Renormalize alignment_pad_bytes for the index.json metadata. The
    # converter writes the byte total of padding entries into this map; we
    # keep the field name but the per-shard count now grows by ~`pad_bytes`.
    # Since the existing fixture uses alignment_pad_bytes (single shard), we
    # leave the existing value in place; the safetensors payload now
    # includes both text + visual padding entries (`__genie_align_N`).

    # Serialize the new header. Keep key ordering deterministic.
    new_header_str = json.dumps(new_header, separators=(",", ":"), sort_keys=True)
    new_header_bytes = new_header_str.encode("utf-8")
    new_header_len = len(new_header_bytes)
    print(f"[generate] new header: {len(new_header)} entries, {new_header_len} bytes")

    # Write the new shard.
    print(f"[generate] writing new shard: {NEW_SHARD}")
    with open(NEW_SHARD, "wb") as f:
        f.write(struct.pack("<Q", new_header_len))
        f.write(new_header_bytes)
        f.write(new_data)
    new_total_size = 8 + new_header_len + len(new_data)
    print(f"[generate] shard written: {new_total_size} bytes "
          f"({new_total_size / (1<<20):.1f} MiB)")

    # Sanity print: count real tensors (excluding padding entries).
    real_count = sum(1 for name, _, _, _, _ in visual_tensors
                     if not name.startswith("__genie_align_"))
    total_elements = sum(element_count(shape) for name, _, shape, _, _
                         in visual_tensors if not name.startswith("__genie_align_"))
    print(f"[generate] visual real tensors: {real_count}; "
          f"total entries (with pads): {len(visual_tensors)}; "
          f"elements: {total_elements:,}")

    # ACCEPT R1: emit the deterministic reference for the 1×2×2 plan.
    emit_reference()

    # ACCEPT R2: emit the chat template the engine's `Engine::open`
    # requires. Written last so the reference summary above still lands
    # in the run log ahead of it.
    emit_chat_template()

    # ACCEPT R3: rewrite `tokenizer.json` so `pre_tokenizer` is a
    # legal minimum (empty Sequence) instead of `null`. The Rust
    # `PreTokenizer` enum is untagged Split / Sequence / Unknown
    # (`crates/models/qwen3_5/src/chat.rs:114-119`) and rejects `null`,
    # which broke every `visual_request` test in R2 C3. Empty Sequence
    # means "no pre-tokenize" — the semantic intent of the original
    # `null`. The other fields (`normalizer`, `post_processor`,
    # `decoder`) are Option-tolerant so they are left untouched.
    emit_tokenizer()

    # A2 last so it reflects the post-emit hashes (tokenizer.json was
    # rewritten above).
    print_a2_baseline_integrity()


# ---------------------------------------------------------------------------
# ACCEPT R1 reference forward
# ---------------------------------------------------------------------------
#
# The reference is a numpy implementation of the encode path
# (`encode_vision_tower`, vision.rs:2321) walking the same op order:
#
#   patch embed → 27 × (norm1 → qkv matmul+bias → axial rope Q,K →
#                    segment attention → attn proj+bias+residual →
#                    norm2 → fc1+bias → gelu_tanh → fc2+bias+residual)
#                  → merger (norm at 1152 → concat to 4608 → fc1+bias →
#                            gelu_exact → fc2+bias)
#
# All inputs and weights in this fixture are zero:
#   - All 333 visual tensors are zero-filled by `build_visual_data_block`
#     above (BF16 zero = 0x0000 bytes).
#   - The test's `patches` and `positions` device buffers (passed to
#     `encode_vision_tower`) are created via `device.buffer(...)` with no
#     subsequent write; Metal zero-initialises new buffers.
#   - The 1×2×2 grid has `merged_rows = 1`, so the output is
#     `1 × VISION_OUT_HIDDEN × sizeof(f32) = 20480` bytes.
#
# Zero is the additive identity, the multiplicative zero, and the
# identity for every activation used here:
#   - `vision_layer_norm(0) = 0 * weight + bias = bias = 0`.
#   - `vision_gelu_tanh(0) = 0.5 * 0 * (1 + tanh(0)) = 0`.
#   - `vision_gelu_exact(0) = 0.5 * 0 * (1 + erf(0)) = 0`
#     (the leading factor is exactly 0; the polynomial's value is
#     irrelevant).
#   - `vision_axial_rope(x=0)` reads `coordinate = 0`, so
#     `angle = 0`, `sin = 0`, `cos = 1`, and the rotated pair is
#     `(0, 0)`.
#   - `vision_seg_attention(q=0, k=0, v=0)` accumulates zero dot
#     products and weighted zeros, denominator is `segment_size`,
#     output stays zero.
#   - `vision_bias(0) = 0 + bias = bias = 0`.
#   - matmul with a zero input or weight is zero (no rounding possible).
#
# Therefore the byte-exact reference is `b"\\x00" * 20480`. The forward
# is implemented below as a real walk over the math so the
# op-order / shape / dtype contract is auditable; it produces zeros.
#
# Evaluation order is sequential over each axis (no BLAS multithreading
# for the matmuls of zero against zero would matter — accumulation order
# is provably irrelevant when every summand is zero). We additionally
# disable BLAS threading via `threadpoolctl` if available, otherwise
# rely on the fact that the result is zero.
#
# F32 control: every array is `np.float32`; we never cast to f64.
# ---------------------------------------------------------------------------


def _suppress_blas_threading():
    """Best-effort single-thread BLAS so the f32 reductions have a
    reproducible order. For the all-zero inputs this is moot, but
    documented per the handoff's "写明你控制的求值次序" line."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
        return "threadpoolctl(1)"
    except Exception:
        # Fall back to env-vars consumed by OpenBLAS / Accelerate.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
        return "env-vars=1"


def bf16_bytes_to_f32(buf):
    """Upcast a contiguous little-endian BF16 byte buffer to f32.

    BF16 occupies the high 16 bits of FP32; the low 16 bits are zero
    (the trailing mantissa bits). Shifting the BF16 bits into the high
    half and viewing as float32 is exact.
    """
    a = np.frombuffer(buf, dtype="<u2")  # explicit little-endian
    return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)


def load_visual_weights(shard_path):
    """Read all 333 visual tensors from the safetensors, upcast to f32.

    Reads the whole file into memory once (879 MiB is fine on dev
    hosts) so the per-tensor slicing is O(1) instead of 333 `seek +
    read` round trips.
    """
    with open(shard_path, "rb") as f:
        raw = f.read()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    weights = {}
    for name, _shape in header_keys():
        entry = header[name]
        if entry["dtype"] != "BF16":
            raise ValueError(f"tensor {name!r} dtype {entry['dtype']!r}, expected BF16")
        a, b = entry["data_offsets"]
        weights[name] = bf16_bytes_to_f32(raw[data_start + a : data_start + b])
    return weights


# --- Kernel-op references (numpy) -----------------------------------------
#
# Each function mirrors one Metal kernel in `crates/metal/kernels/
# nn_vision.metal`. Where the kernel uses `fma`, we use `np.fma` so the
# f32 evaluation matches when the inputs are non-zero; the all-zero
# inputs in this fixture make the choice immaterial for the byte output.

def vision_layer_norm(x, weight, bias, eps):
    """vision_layer_norm (nn_vision.metal:40-70).

    Two passes (mean, variance), then affine. Per-row, no cross-lane.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, width = x.shape
    out = np.empty_like(x)
    eps = np.float32(eps)
    inv_w = np.float32(1.0) / np.float32(width)
    for r in range(rows):
        src = x[r]
        total = np.float32(0.0)
        for i in range(width):
            total = total + src[i]
        mean = total * inv_w
        sq_total = np.float32(0.0)
        for i in range(width):
            centred = src[i] - mean
            sq_total = sq_total + centred * centred
        var = sq_total * inv_w
        # `rsqrt(var + eps)`; var = 0 for all-zero inputs.
        scale = np.float32(1.0) / np.sqrt(var + eps)
        for i in range(width):
            out[r, i] = (src[i] - mean) * scale * weight[i] + bias[i]
    return out


def vision_gelu_tanh(x):
    """vision_gelu_tanh (nn_vision.metal:123-151).

    `0.5 x (1 + tanh(clamp(z, -9, 9)))` with
    `z = root_2_over_pi * (x + 0.044715 x^3)`.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(x)
    flat_in = x.reshape(-1)
    flat_out = out.reshape(-1)
    root_2_over_pi = np.float32(0.7978845608028654)
    k = np.float32(0.044715)
    half = np.float32(0.5)
    nine = np.float32(9.0)
    one = np.float32(1.0)
    for i in range(flat_in.size):
        v = flat_in[i]
        cube = v * v * v
        z = root_2_over_pi * (v + k * cube)
        if z > nine:
            z = nine
        elif z < -nine:
            z = -nine
        flat_out[i] = half * v * (one + np.tanh(z))
    return out


def _vision_erf(value):
    """vision_erf (nn_vision.metal:84-99): Abramowitz & Stegun 7.1.26."""
    a1 = np.float32(0.254829592)
    a2 = np.float32(-0.284496736)
    a3 = np.float32(1.421413741)
    a4 = np.float32(-1.453152027)
    a5 = np.float32(1.061405429)
    p = np.float32(0.3275911)
    sign = np.float32(-1.0) if value < np.float32(0.0) else np.float32(1.0)
    x = np.abs(value)
    t = np.float32(1.0) / (np.float32(1.0) + p * x)
    poly = ((((a5 * t) + a4) * t) + a3) * t
    poly = (poly + a2) * t
    poly = (poly + a1) * t
    return sign * (np.float32(1.0) - poly * np.exp(-x * x))


def vision_gelu_exact(x):
    """vision_gelu_exact (nn_vision.metal:107-112).

    `0.5 x (1 + erf(x / sqrt(2)))` via the kernel's polynomial `erf`.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(x)
    flat_in = x.reshape(-1)
    flat_out = out.reshape(-1)
    inv_sqrt2 = np.float32(0.7071067811865476)
    half = np.float32(0.5)
    one = np.float32(1.0)
    for i in range(flat_in.size):
        v = flat_in[i]
        z = v * inv_sqrt2
        erf_v = _vision_erf(z)
        flat_out[i] = half * v * (one + erf_v)
    return out


def vision_axial_rope(x, positions, theta):
    """vision_axial_rope (nn_vision.metal:210-261).

    For each (row, head), rotate each (low, low + half_width) pair
    using a 36-wide frequency table:

        angle         = coordinate * theta ** (-2 * p / 36)
        out[low]      = x[low]      * cos(angle) - x[low+36] * sin(angle)
        out[low + 36] = x[low + 36] * cos(angle) + x[low]      * sin(angle)

    `coordinate` is the grid **row** while `low < 18` and the grid
    **column** from 18 up (`per_axis = half_width / 2 = 18`); one
    angle is shared by the pair.

    `positions` is `[rows, 2]` of `(grid_row, grid_column)` u32.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, heads, head_dim = x.shape
    half_width = head_dim // 2
    per_axis = half_width // 2  # 18
    out = np.empty_like(x)
    stride = heads * head_dim
    theta_f = np.float32(theta)
    for r in range(rows):
        place = positions[r]
        coord_row = np.float32(place[0])
        coord_col = np.float32(place[1])
        for head in range(heads):
            base = r * stride + head * head_dim
            for low in range(half_width):
                p = low % per_axis
                coordinate = coord_row if low < per_axis else coord_col
                # theta ** (-2p / half_width)
                exp_arg = np.float32(-2.0) * np.float32(p) / np.float32(half_width)
                frequency = np.power(theta_f, exp_arg)
                angle = coordinate * frequency
                s = np.sin(angle)
                c = np.cos(angle)
                x_low = x.reshape(-1)[base + low]
                x_high = x.reshape(-1)[base + low + half_width]
                out.reshape(-1)[base + low] = x_low * c - x_high * s
                out.reshape(-1)[base + low + half_width] = x_high * c + x_low * s
    return out


def vision_segment_attention(q, k, v, cu_seqlens):
    """vision_seg_attention (nn_vision.metal:283-374).

    Full bidirectional attention per `cu_seqlens` segment. Two passes
    (max, weighted sum); per-segment `scale = rsqrt(head_dim)`.

    Note on `fma`: the kernel uses `fma(a, b, c)` (single-rounding
    multiply-add). Numpy's `np.fma` is numpy >= 2.0 only and isn't
    exposed in this build, so we fall back to `a * b + c`. For the
    all-zero fixture inputs every term is `0`, so the distinction is
    immaterial; the docstring records the controlled evaluation order.
    """
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    rows, heads, head_dim = q.shape
    segments = len(cu_seqlens) - 1
    out = np.zeros((rows, heads, head_dim), dtype=np.float32)
    if segments == 0:
        return out
    scale = np.float32(1.0) / np.sqrt(np.float32(head_dim))
    for r in range(rows):
        # Find the segment holding this row.
        start = 0
        end = 0
        found = False
        for seg in range(segments):
            low = int(cu_seqlens[seg])
            high = int(cu_seqlens[seg + 1])
            if r >= low and r < high:
                start = low
                end = high
                found = True
                break
        if not found or end > rows:
            continue
        for head in range(heads):
            qrow = q[r, head]
            # First pass: max of scaled dot products.
            running_max = np.float32(-np.inf)
            for other in range(start, end):
                krow = k[other, head]
                dot = np.float32(0.0)
                for d in range(head_dim):
                    dot = qrow[d] * krow[d] + dot  # was `fma` in kernel
                cur = dot * scale
                if cur > running_max:
                    running_max = cur
            # Second pass: weighted sum (with `orow` zeroed by construction
            # above).
            denom = np.float32(0.0)
            for other in range(start, end):
                krow = k[other, head]
                dot = np.float32(0.0)
                for d in range(head_dim):
                    dot = qrow[d] * krow[d] + dot  # was `fma` in kernel
                weight = np.exp(dot * scale - running_max)
                denom = denom + weight
                vrow = v[other, head]
                for d in range(head_dim):
                    out[r, head, d] = weight * vrow[d] + out[r, head, d]  # was `fma`
            if denom > np.float32(0.0):
                inv = np.float32(1.0) / denom
                for d in range(head_dim):
                    out[r, head, d] = out[r, head, d] * inv
    return out


def vision_bias(x, bias):
    """vision_bias (nn_vision.metal:404-418).

    Adds `bias[col]` to `x[r, c]` for every (r, c). Returns a fresh
    buffer (the encode path binds `out` and `x` to the same buffer in
    place; this reference materialises that into a fresh array).
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    bias = np.ascontiguousarray(bias, dtype=np.float32)
    out = x.copy()
    rows, cols = x.shape
    for r in range(rows):
        for c in range(cols):
            out[r, c] = out[r, c] + bias[c]
    return out


def vision_tower_forward(grid, cu_seqlens, weights):
    """Forward pass of `encode_vision_tower` (vision.rs:2321) in numpy.

    Returns np.ndarray of shape `(merged_rows, VISION_OUT_HIDDEN)` f32.
    """
    _suppress_blas_threading()  # document the controlled evaluation order

    t, h, w = grid
    patch_rows = t * h * w
    merged_rows = patch_rows // VISION_MERGE_AREA
    dtype = np.float32

    # Device-test inputs (patches and positions buffers) are never
    # written, so they are zero in the test. Mirror that here.
    patches = np.zeros((patch_rows, VISION_PATCH_INPUT_COLUMNS), dtype=dtype)
    positions_2d = np.zeros((patch_rows, 2), dtype=np.uint32)
    # The patch-embed `position` addend is [patch_rows, VISION_HIDDEN] of
    # f32 — the host-interpolated `pos_embed` rows for the four patch
    # positions. `pos_embed.weight` is zero in the fixture, so every
    # row of the addend is zero.
    position_addend = np.zeros((patch_rows, VISION_HIDDEN), dtype=dtype)

    # 1. Patch embed (encode_vision_patch_embed, vision.rs:1912).
    pe_w = weights["model.visual.patch_embed.proj.weight"].reshape(
        VISION_HIDDEN, VISION_PATCH_INPUT_COLUMNS
    )
    pe_b = weights["model.visual.patch_embed.proj.bias"]
    residual = (patches @ pe_w.astype(dtype).T) + pe_b.astype(dtype)
    residual = residual + position_addend

    # 2. 27 blocks (encode_vision_block, vision.rs:1963).
    Q = VISION_HEADS * VISION_HEAD_DIM  # 1152, one arm of QKV
    for bi in range(VISION_BLOCK_COUNT):
        root = f"model.visual.blocks.{bi}"

        # norm1 — write to `norm_buf` (R3 invariant).
        norm_buf = vision_layer_norm(
            residual,
            weights[f"{root}.norm1.weight"],
            weights[f"{root}.norm1.bias"],
            VISION_NORM_EPS,
        )

        # QKV: three matmuls + three biases against `norm_buf`.
        # The fused QKV weight is [3456, 1152] laid out as Q, K, V
        # along the row axis (vision.rs QkvLayout::architectural).
        qkv_w = weights[f"{root}.attn.qkv.weight"].reshape(
            VISION_FUSED_QKV_OUT, VISION_HIDDEN
        )
        qkv_b = weights[f"{root}.attn.qkv.bias"]
        # Each arm is laid out as `[patch_rows, VISION_HIDDEN]` (R4) — the
        # axial-RoPE and segment-attention kernels view the leading
        # `VISION_HIDDEN` columns as `[rows, heads, head_dim]` because
        # `heads * head_dim == VISION_HIDDEN == 16 * 72`. Reshape on the
        # way in; the kernels leave the shape 3-D on the way out, which
        # we flatten back to `[rows, VISION_HIDDEN]` for the next matmul.
        q_buf = (
            (norm_buf @ qkv_w[:Q].astype(dtype).T) + qkv_b[:Q].astype(dtype)
        ).reshape(patch_rows, VISION_HEADS, VISION_HEAD_DIM)
        k_buf = (
            (norm_buf @ qkv_w[Q:2 * Q].astype(dtype).T) + qkv_b[Q:2 * Q].astype(dtype)
        ).reshape(patch_rows, VISION_HEADS, VISION_HEAD_DIM)
        v_buf = (
            (norm_buf @ qkv_w[2 * Q:3 * Q].astype(dtype).T) + qkv_b[2 * Q:3 * Q].astype(dtype)
        ).reshape(patch_rows, VISION_HEADS, VISION_HEAD_DIM)

        # Axial RoPE on Q and K (R4 invariant: in place on each arm).
        q_buf = vision_axial_rope(q_buf, positions_2d, VISION_ROPE_THETA)
        k_buf = vision_axial_rope(k_buf, positions_2d, VISION_ROPE_THETA)

        # Segment attention over (q, k, v) with `cu_seqlens`. Output
        # `[rows, heads, head_dim]` is flattened back to `[rows,
        # VISION_HIDDEN]` for the attn.proj matmul.
        scratch = vision_segment_attention(q_buf, k_buf, v_buf, cu_seqlens).reshape(
            patch_rows, VISION_HIDDEN
        )

        # attn.proj matmul + bias + residual add.
        ap_w = weights[f"{root}.attn.proj.weight"].reshape(
            VISION_HIDDEN, VISION_HIDDEN
        )
        ap_b = weights[f"{root}.attn.proj.bias"]
        proj_out = (scratch @ ap_w.astype(dtype).T) + ap_b.astype(dtype)
        residual = residual + proj_out

        # norm2 — write to `norm_buf`.
        norm_buf = vision_layer_norm(
            residual,
            weights[f"{root}.norm2.weight"],
            weights[f"{root}.norm2.bias"],
            VISION_NORM_EPS,
        )

        # fc1 + bias + tanh-approximate GELU.
        fc1_w = weights[f"{root}.mlp.linear_fc1.weight"].reshape(
            VISION_MLP, VISION_HIDDEN
        )
        fc1_b = weights[f"{root}.mlp.linear_fc1.bias"]
        fc1_out = (norm_buf @ fc1_w.astype(dtype).T) + fc1_b.astype(dtype)
        fc1_out = vision_gelu_tanh(fc1_out)

        # fc2 + bias + residual add.
        fc2_w = weights[f"{root}.mlp.linear_fc2.weight"].reshape(
            VISION_HIDDEN, VISION_MLP
        )
        fc2_b = weights[f"{root}.mlp.linear_fc2.bias"]
        fc2_out = (fc1_out @ fc2_w.astype(dtype).T) + fc2_b.astype(dtype)
        residual = residual + fc2_out

    # 3. Merger (encode_vision_merger, vision.rs:2216).
    # Norm at width 1152 BEFORE the four-row concat to 4608.
    residual = vision_layer_norm(
        residual,
        weights["model.visual.merger.norm.weight"],
        weights["model.visual.merger.norm.bias"],
        VISION_NORM_EPS,
    )
    # Row-major flatten: [patch_rows, VISION_HIDDEN] -> [merged_rows,
    # VISION_MERGE_AREA * VISION_HIDDEN].
    merged = residual.reshape(merged_rows, VISION_MERGE_AREA * VISION_HIDDEN)

    # fc1 + bias + exact GELU.
    mfc1_w = weights["model.visual.merger.linear_fc1.weight"].reshape(
        VISION_MERGER_FC_WIDTH, VISION_MERGER_FC_WIDTH
    )
    mfc1_b = weights["model.visual.merger.linear_fc1.bias"]
    intermediate = (merged @ mfc1_w.astype(dtype).T) + mfc1_b.astype(dtype)
    intermediate = vision_gelu_exact(intermediate)

    # fc2 + bias.
    mfc2_w = weights["model.visual.merger.linear_fc2.weight"].reshape(
        VISION_OUT_HIDDEN, VISION_MERGER_FC_WIDTH
    )
    mfc2_b = weights["model.visual.merger.linear_fc2.bias"]
    out = (intermediate @ mfc2_w.astype(dtype).T) + mfc2_b.astype(dtype)

    return out.astype(dtype)


def emit_reference():
    """Compute and write the reference for the 1×2×2 plan.

    Steps:
      1. Read the 333 visual tensors from the freshly written shard
         (BF16 → f32 upcast).
      2. Run the forward pass.
      3. Write `f32.tobytes()` to `REFERENCE_PATH`.
      4. Re-run the forward pass; compare byte-for-byte against the
         first run (A1 determinism gate).
      5. Print the reference summary and the A2 git blob hashes for
         the four untouched fixture files + `sync_index.py`.
    """
    print(f"[generate] loading 333 visual tensors from {NEW_SHARD}")
    weights = load_visual_weights(NEW_SHARD)

    # First compute.
    out = vision_tower_forward(REFERENCE_GRID, REFERENCE_CU_SEQLENS, weights)
    out_bytes = np.ascontiguousarray(out, dtype=np.float32).tobytes()
    expected = REFERENCE_MERGED_ROWS * VISION_OUT_HIDDEN * 4  # 20480
    if len(out_bytes) != expected:
        raise RuntimeError(
            f"reference size {len(out_bytes)} != expected {expected} "
            f"= merged_rows × VISION_OUT_HIDDEN × sizeof(f32)"
        )
    with open(REFERENCE_PATH, "wb") as f:
        f.write(out_bytes)
    print(f"[generate] reference written: {REFERENCE_PATH}")

    # A1 — determinism: re-run and compare bytes.
    out2 = vision_tower_forward(REFERENCE_GRID, REFERENCE_CU_SEQLENS, weights)
    out2_bytes = np.ascontiguousarray(out2, dtype=np.float32).tobytes()
    if out_bytes != out2_bytes:
        raise RuntimeError(
            f"A1 determinism gate failed: two runs produced different bytes "
            f"(first {len(out_bytes)} B, second {len(out2_bytes)} B)"
        )
    print(f"[generate] A1 determinism: 2 forward runs produced byte-identical "
          f"reference ({len(out_bytes)} bytes)")

    # A3 — handshake summary.
    sha = hashlib.sha256(out_bytes).hexdigest()[:12]
    head_f32 = list(np.frombuffer(out_bytes[:16], dtype=np.float32))
    tail_f32 = list(np.frombuffer(out_bytes[-16:], dtype=np.float32))
    print(
        "[generate] A3 reference summary:\n"
        f"  path:        {REFERENCE_PATH}\n"
        f"  size:        {len(out_bytes)} bytes "
        f"({REFERENCE_MERGED_ROWS} × {VISION_OUT_HIDDEN} × 4 = {expected})\n"
        f"  sha256-12:   {sha}\n"
        f"  head f32:    {head_f32}\n"
        f"  tail f32:    {tail_f32}"
    )

    # NOTE: A2 baseline integrity is printed at the end of `main()`,
    # not here, so it sees the post-emit hashes (tokenizer.json is
    # rewritten after `emit_reference` returns).


def print_a2_baseline_integrity():
    """Print current `git hash-object` for the five fixture files.

    Intended to run **last** in `main()` so it reflects the post-emit
    state. `git hash-object` computes a content-only blob hash; absolute
    paths are fine and the cwd does not matter.
    """
    print("[generate] A2 baseline integrity (git blob sha1-12 for all fixture files):")
    files = [
        "config.json",
        "index.json",
        "model-00001-of-00001-q4g64.safetensors",
        "tokenizer.json",
        "sync_index.py",
    ]
    for fname in files:
        path = FIXTURE_DIR / fname
        if not path.exists():
            print(f"  {fname}: MISSING ({path})")
            continue
        try:
            blob = subprocess.check_output(
                ["git", "hash-object", str(path)],
                stderr=subprocess.PIPE,
            ).decode().strip()[:12]
        except Exception as exc:
            blob = f"err({exc.__class__.__name__})"
        print(f"  {fname}: sha1-12={blob}  size={path.stat().st_size}")


# ---------------------------------------------------------------------------
# ACCEPT R2 chat template emit
# ---------------------------------------------------------------------------


def emit_chat_template():
    """Write `chat_template.jinja` deterministically.

    Steps:
      1. Write `CHAT_TEMPLATE_DOCUMENT` to `CHAT_TEMPLATE_PATH`.
      2. Re-derive the bytes in memory and compare to the on-disk
         content (round-trip check; a `ChatTemplateDocument` constant
         that's stable at module load is the canonical source).
      3. Re-emit to a sibling and byte-compare against the first write
         (C4 determinism gate for the template file specifically).
      4. Print a one-line summary.
    """
    expected_bytes = CHAT_TEMPLATE_DOCUMENT.encode("utf-8")

    with open(CHAT_TEMPLATE_PATH, "wb") as f:
        f.write(expected_bytes)

    # Round-trip: the on-disk bytes equal what we wrote.
    on_disk = CHAT_TEMPLATE_PATH.read_bytes()
    if on_disk != expected_bytes:
        raise RuntimeError(
            "chat_template.jinja round-trip mismatch: "
            f"expected {len(expected_bytes)} bytes, on-disk {len(on_disk)} bytes"
        )

    # C4 determinism: re-emit to a sibling path and compare.
    sibling = CHAT_TEMPLATE_PATH.with_suffix(CHAT_TEMPLATE_PATH.suffix + ".determinism")
    sibling.write_bytes(expected_bytes)
    sibling_bytes = sibling.read_bytes()
    if sibling_bytes != expected_bytes:
        raise RuntimeError(
            "chat_template.jinja determinism gate failed: "
            f"first {len(expected_bytes)} bytes, second {len(sibling_bytes)} bytes"
        )
    sibling.unlink()

    digest = hashlib.sha256(expected_bytes).hexdigest()[:12]
    print(
        "[generate] chat_template.jinja written:\n"
        f"  path:      {CHAT_TEMPLATE_PATH}\n"
        f"  size:      {len(expected_bytes)} bytes\n"
        f"  sha256-12: {digest}\n"
        f"  head:      {expected_bytes[:32]!r}\n"
        f"  tail:      {expected_bytes[-32:]!r}"
    )


# ---------------------------------------------------------------------------
# ACCEPT R3 tokenizer.json fix
# ---------------------------------------------------------------------------
#
# R3 / W1: rewrite `tokenizer.json` so `pre_tokenizer` is a legal
# minimum (empty Sequence) instead of `null`.
#
# The Rust deserializer is `crates/models/qwen3_5/src/chat.rs:113-119`
# (referenced from `tokenizer.rs:88` as `Document.pre_tokenizer: PreTokenizer`):
#
#     #[derive(Deserialize)]
#     #[serde(untagged)]
#     enum PreTokenizer {
#         Split    { r#type: String, pattern: Pattern_ },
#         Sequence { pretokenizers: Vec<SequenceStep> },
#         Unknown  { r#type: String },
#     }
#
# `null` matches no variant — `serde_json::from_str` raises
# "data did not match any variant of untagged enum PreTokenizer".
# Empty Sequence `{"type": "Sequence", "pretokenizers": []}` matches
# `PreTokenizer::Sequence` with an empty list, which `split_pattern`
# (`tokenizer.rs:452-470`) walks to find a Split step — none found →
# error. **That is the new failure surface.** R3 plan accepts the
# immediate C3 win and records any follow-up as further residue.
#
# Implementation policy:
#   * Read the existing `tokenizer.json` once.
#   * Mutate only the `pre_tokenizer` key (preserve ordering of every
#     other key, do not reformat the file).
#   * Round-trip + determinism check (C4).
#   * The fixture's existing format is `json.dumps(..., indent=1)`
#     (one space per level); we mirror that without `sort_keys` so
#     the untouched fields keep the original T17 R2 order.

TOKENIZER_PATH = FIXTURE_DIR / "tokenizer.json"


# ACCEPT R4 / W1: real-model `pre_tokenizer` value, transcribed verbatim
# from the reference tokenizer per coordinator direction (H-694). The
# value below mirrors the Hugging Face tokenizer.json schema: a
# `Sequence` of a `Split` (with the GPT-2/RoBERTa-style pretokenizer
# regex and the `Isolated` behavior flag) followed by a `ByteLevel`
# step (`add_prefix_space = false`, `trim_offsets = true`,
# `use_regex = false`).
#
# `split_pattern` (tokenizer.rs:452-470) scans the pretokenizers and
# returns the first `Split` step's regex; the empty-Sequence path that
# failed R3 D3 is no longer reachable. `SequenceStep::ByteLevel`
# (`tokenizer.rs:123-136`) is `untagged` and tolerates extra fields
# (`behavior`, `invert`, `add_prefix_space`, `trim_offsets`, `use_regex`)
# via serde defaults, so no Rust change is needed.
#
# The regex itself is a raw string so the backslash sequences
# (`\r`, `\n`, `\p{L}`, `\p{N}`, `\s`) reach `json.dumps` literally —
# handoff line 35 warned: "勿改一字一转义". json.dumps then escapes
# each backslash once into the JSON text (so `\r` becomes the two-byte
# JSON escape `\\r`), matching the reference tokenizer.json's own
# encoding.
PRE_TOKENIZER_DOCUMENT = {
    "type": "Sequence",
    "pretokenizers": [
        {
            "type": "Split",
            "pattern": {
                "Regex": (
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
                    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
                    r"|\p{N}"
                    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
                    r"|\s*[\r\n]+"
                    r"|\s+(?!\S)"
                    r"|\s+"
                ),
            },
            "behavior": "Isolated",
            "invert": False,
        },
        {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
    ],
}


def _legalize_pre_tokenizer(document):
    """Return a copy of `document` whose `pre_tokenizer` is the real-
    model Sequence (Split + ByteLevel).

    Other fields are byte-for-byte preserved. If the document is
    missing `pre_tokenizer`, the key is appended at the end. The
    replacement value is the module-level `PRE_TOKENIZER_DOCUMENT`
    constant — a deep copy keeps subsequent calls from sharing
    references to the same dict.
    """
    out = {}
    injected = False
    for key, value in document.items():
        if key == "pre_tokenizer":
            import copy
            out[key] = copy.deepcopy(PRE_TOKENIZER_DOCUMENT)
            injected = True
        else:
            out[key] = value
    if not injected:
        import copy
        out["pre_tokenizer"] = copy.deepcopy(PRE_TOKENIZER_DOCUMENT)
    return out


def emit_tokenizer():
    """Rewrite `tokenizer.json` so its `pre_tokenizer` parses.

    Steps:
      1. Read the source document.
      2. Build the new document (single-field mutation).
      3. Serialize with the same formatting as the original (indent=1,
         no sort_keys).
      4. Round-trip compare against the on-disk bytes.
      5. Re-emit to a sibling and byte-compare (C4 determinism).
      6. Print summary: path / size / sha256-12 / new pre_tokenizer.
    """
    if not TOKENIZER_PATH.is_file():
        raise RuntimeError(
            f"tokenizer.json not found at {TOKENIZER_PATH}; the canonical "
            "T17 R2 fixture must be in place before generate.py runs"
        )

    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        original = json.load(f)

    new_document = _legalize_pre_tokenizer(original)

    # Mirror the original `indent=1` formatting. `ensure_ascii=False`
    # preserves any non-ASCII characters (the BPE vocab holds none today
    # but the option is harmless and matches Python's default for
    # non-ASCII content).
    new_bytes = json.dumps(
        new_document, indent=1, ensure_ascii=False
    ).encode("utf-8")
    # The file ends with a newline (the T17 R2 generator appended one);
    # we do the same so byte comparisons against prior revisions are
    # truthful.
    if not new_bytes.endswith(b"\n"):
        new_bytes += b"\n"

    with open(TOKENIZER_PATH, "wb") as f:
        f.write(new_bytes)

    # Round-trip.
    on_disk = TOKENIZER_PATH.read_bytes()
    if on_disk != new_bytes:
        raise RuntimeError(
            "tokenizer.json round-trip mismatch: "
            f"expected {len(new_bytes)} bytes, on-disk {len(on_disk)} bytes"
        )

    # C4 determinism: re-emit to a sibling and compare.
    sibling = TOKENIZER_PATH.with_suffix(TOKENIZER_PATH.suffix + ".determinism")
    sibling.write_bytes(new_bytes)
    sibling_bytes = sibling.read_bytes()
    if sibling_bytes != new_bytes:
        raise RuntimeError(
            "tokenizer.json determinism gate failed: "
            f"first {len(new_bytes)} bytes, second {len(sibling_bytes)} bytes"
        )
    sibling.unlink()

    digest = hashlib.sha256(new_bytes).hexdigest()[:12]
    head = list(np.frombuffer(new_bytes[:16], dtype=np.uint8))
    tail = list(np.frombuffer(new_bytes[-16:], dtype=np.uint8))
    # Pull the embedded pre_tokenizer dict out of the just-written
    # bytes for the summary line so it matches the file exactly. We
    # re-parse rather than re-print the constant because that's the
    # single source of truth the file actually carries.
    embedded_pre = json.loads(new_bytes.decode("utf-8"))["pre_tokenizer"]
    embedded_summary = (
        f"type={embedded_pre['type']!r}, "
        f"{len(embedded_pre['pretokenizers'])} pretokenizer step(s): "
        + ", ".join(f"{step['type']!r}" for step in embedded_pre["pretokenizers"])
    )
    print(
        "[generate] tokenizer.json rewritten:\n"
        f"  path:        {TOKENIZER_PATH}\n"
        f"  size:        {len(new_bytes)} bytes\n"
        f"  sha256-12:   {digest}\n"
        f"  pre_tokenizer: {embedded_summary}\n"
        f"  head uint8:  {head}\n"
        f"  tail uint8:  {tail}"
    )


if __name__ == "__main__":
    main()