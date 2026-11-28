"""T1 · Quantization backend spike.

Measures one real projection on the installed MLX build and reports
whether CPU quantization is available and whether its packed bytes match
the default device's. It answers one of three outcomes and never chooses a
route on its own.

Scope, from the owning spec T1:

- Selection. Among the two-dimensional quantized-class text projections
  in the committed key list, take the one with the smallest source byte
  count. The real shape and byte count come from the source header, and
  the spike stops rather than proceeding if the smallest candidate
  exceeds 67,108,864 bytes.
- Reads. The key fixture, the source index, the shard headers, and
  exactly one tensor payload. No other tensor is read, and no converted
  artifact is written.
- Runs. Two quantizations under one contract: once on the default
  device, once after the default device is switched to the CPU. For each
  run it records whether the call returned, the wall time, the host peak
  resident size, the peak device allocation, and the device the
  default-device accessor reported. The host figure is a whole-process
  high-water mark. The device counters are process-global and are sampled
  at the end of the quantization phase, so the dequantize phase that
  follows is outside the sample and the figures are not an attribution of
  allocation to the CPU path.
- Comparison. Evaluation is forced, then every byte of the packed
  weights, the scales and the biases is compared. Shape, digest and
  numeric closeness are not the comparison.
- Accuracy. The CPU result is dequantized and compared to the source
  within one group quantization step, with that step named as the
  tolerance and the source named as the reference.

The spike writes one plain-text result file. It creates no converted
artifact and no other scratch output, and it reports what it created.

Usage:

    PYTHONPATH=tools MODEL_DIR=<read-only BF16 directory> \\
    QUANT_SPIKE_RESULT=<output path> <python> \\
    tools/convert/spikes/quant_backend.py
"""

from __future__ import annotations

import json
import os
import resource
import struct
import sys
import time
from pathlib import Path

from convert.convert.classify import classify_key
from convert.convert.manifest import load as load_manifest

# The bound is the owning spec's, not a local guess.
BYTE_BOUND = 67_108_864

# Only the text tower is a text projection. The vision tower is preserved
# by manifest rule and the prediction tower is excluded before any
# pattern runs, so neither can reach this filter.
TEXT_PREFIX = "model.language_model."

SAFETENSORS_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

AVAILABLE_IDENTICAL = "CPU available and byte-identical"
AVAILABLE_DIFFERING = "CPU available and differing"
UNAVAILABLE = "CPU unavailable"

# What the device counters do and do not measure. The accessor is the
# Metal allocator counter, the figures are sampled at the end of the
# quantization phase, and the dequantization that follows is outside
# the sample.
COUNTER_SCOPE = (
    "process-global Metal allocator counter, not isolated to this run "
    "or to one device and not a counter of every CPU or device "
    "allocator; sampled after the quantization phase, so the "
    "dequantize phase is excluded and the figure is not an allocation "
    "attribution"
)

KEYS_FIXTURE = (
    Path(__file__).resolve().parent.parent / "fixtures" / "keys-1199.json"
)


class SpikeError(Exception):
    """The spike cannot proceed and must stop rather than guess."""


def host_peak_rss() -> int:
    """Return the process peak resident set size in bytes.

    `ru_maxrss` is a high-water mark for the whole process and never
    falls, so a later run cannot report less than an earlier one. It is
    reported as measured rather than presented as a per-run isolation.
    """
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def read_shard_header(path: Path) -> tuple[dict, int]:
    """Return one shard's safetensors header and its byte length.

    Only the header is read: an 8-byte little-endian length and then that
    many bytes. No tensor payload is touched.
    """
    with path.open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise SpikeError(f"{path.name}: header length is truncated")
        (header_length,) = struct.unpack("<Q", raw_length)
        blob = handle.read(header_length)
    if len(blob) != header_length:
        raise SpikeError(f"{path.name}: header body is truncated")
    return json.loads(blob.decode("utf-8")), header_length


def select_tensor(model_dir: Path) -> dict:
    """Select the smallest two-dimensional quantized text projection.

    Each candidate's real shape, dtype and byte count are read from the
    source header, and the header's own byte count is checked against the
    shape and dtype before that candidate may compete.
    """
    manifest = load_manifest()
    keys = json.loads(KEYS_FIXTURE.read_text(encoding="utf-8"))

    candidates = []
    for key in keys:
        if classify_key(key, manifest) != "quantized":
            continue
        if not key.startswith(TEXT_PREFIX):
            continue
        matches = manifest.quantized_patterns(key)
        if len(matches) != 1:
            raise SpikeError(f"{key} matched {len(matches)} quantized patterns")
        candidates.append((key, matches[0].class_name))

    if not candidates:
        raise SpikeError("no quantized-class text projection is in the key list")

    index = json.loads(
        (model_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    weight_map = index["weight_map"]

    headers = {}
    for shard in sorted({weight_map[key] for key, _ in candidates}):
        headers[shard], _ = read_shard_header(model_dir / shard)

    rows = []
    for key, class_name in candidates:
        entry = headers[weight_map[key]].get(key)
        if entry is None:
            raise SpikeError(f"{key} is absent from the shard header")
        shape = tuple(entry["shape"])
        dtype = entry["dtype"]
        start, end = entry["data_offsets"]
        nbytes = end - start

        elements = 1
        for dim in shape:
            elements *= dim
        item = SAFETENSORS_DTYPE_SIZES.get(dtype)
        if item is None:
            raise SpikeError(f"{key}: unhandled source dtype '{dtype}'")
        if elements * item != nbytes:
            raise SpikeError(
                f"{key}: header byte count {nbytes} disagrees with shape "
                f"{shape} and dtype {dtype}"
            )
        if len(shape) != 2:
            continue
        rows.append((nbytes, key, class_name, shape, dtype, weight_map[key]))

    if not rows:
        raise SpikeError("no two-dimensional quantized text projection exists")

    rows.sort()
    nbytes, key, class_name, shape, dtype, shard = rows[0]

    # Several projections can share the minimum byte count. The sort key
    # is the whole row, so a tie is broken by the next element, which is
    # the key string, and the smallest key name wins. Only the count and
    # the rule are reported; the tied names are not stored, because the
    # result must not carry a name list that grows with the candidate
    # pool.
    ties = sum(1 for row in rows if row[0] == nbytes)

    return {
        "key": key,
        "class": class_name,
        "shape": shape,
        "dtype": dtype,
        "source_bytes": nbytes,
        "shard": shard,
        "two_dimensional_candidates": len(rows),
        "quantized_text_keys": len(candidates),
        "committed_keys": len(keys),
        "runner_up": rows[1],
        "minimum_byte_ties": ties,
        "tie_rule": (
            "rows sort by (bytes, key, class, shape, dtype, shard); a byte "
            "tie is broken by the key string and the smallest name wins"
        ),
    }


def read_one_tensor(model_dir: Path, selection: dict) -> "object":
    """Read exactly the selected tensor's payload and nothing else.

    Only the byte range this tensor's header entry declares is read.
    The value is bfloat16 bits held as uint16; the quantized call wants a
    bfloat16 array and the caller widens them through the same path.
    """
    import numpy as np

    if selection["dtype"] != "BF16":
        raise SpikeError(
            f"{selection['key']}: this spike reads bfloat16 source, "
            f"not '{selection['dtype']}'"
        )

    shard_path = model_dir / selection["shard"]
    header, header_length = read_shard_header(shard_path)
    entry = header.get(selection["key"])
    if entry is None:
        raise SpikeError(f"{selection['key']} is absent from {shard_path.name}")
    start, end = entry["data_offsets"]

    data_origin = 8 + header_length
    # A bytearray gives a writable buffer, so no second copy of the
    # payload is made to hand the array to the quantizer.
    buffer = bytearray(end - start)
    with shard_path.open("rb") as handle:
        handle.seek(data_origin + start)
        read = handle.readinto(buffer)

    if read != len(buffer):
        raise SpikeError(
            f"{selection['key']}: payload read was short, {read} of "
            f"{len(buffer)} bytes"
        )
    if len(buffer) != selection["source_bytes"]:
        raise SpikeError(
            f"{selection['key']}: read {len(buffer)} bytes against a selected "
            f"size of {selection['source_bytes']}"
        )

    return np.frombuffer(buffer, dtype=np.uint16).reshape(selection["shape"])


def raw_bytes(array) -> bytes:
    """Return every byte of an array's buffer.

    The array is viewed as bytes, so a dtype numpy cannot hold, such as
    bfloat16, still compares byte for byte instead of through a widened
    copy that would hide a difference in the low bits.
    """
    import mlx.core as mx
    import numpy as np

    return np.array(array.view(mx.uint8), copy=True).tobytes()


def run_once(mx, source_u16, shape, group_size, bits, mode, label):
    """Quantize once under the current default device and record the run.

    Returns the packed buffers as bytes together with the run's
    measurements. A quantization that raises is a recorded outcome, not
    an exception that ends the spike.
    """
    record = {
        "label": label,
        "returned": False,
        "error": None,
        "wall_seconds": None,
        "device_peak_bytes": None,
        "device_active_bytes": None,
        "host_peak_rss_bytes": None,
        "counter_scope": COUNTER_SCOPE,
    }

    # Reset sets the peak to the memory active at that instant. Live
    # buffers from earlier in the process stay in that baseline, so the
    # figure does not isolate this run. The counter is the Metal
    # allocator counter: it is process-global, not scoped to a run and
    # not scoped to one device, and it is not a counter of every CPU or
    # device allocator. Equal active and peak values are consistent both
    # with a run that allocated nothing and with a run whose allocation
    # was already counted, so the equality attributes nothing.
    mx.reset_peak_memory()
    started = time.perf_counter()
    try:
        source = mx.array(source_u16).view(mx.bfloat16).reshape(shape)
        packed, scales, biases = mx.quantize(
            source, group_size=group_size, bits=bits, mode=mode
        )
        # Evaluation is forced before any byte is read, so no comparison
        # observes an unevaluated graph.
        mx.eval(packed, scales, biases)
        record["returned"] = True
    except Exception as exc:  # noqa: BLE001 - the failure is the result
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["wall_seconds"] = time.perf_counter() - started
        record["default_device_reported"] = str(mx.default_device())
        record["device_peak_bytes"] = int(mx.get_peak_memory())
        record["device_active_bytes"] = int(mx.get_active_memory())
        record["host_peak_rss_bytes"] = host_peak_rss()
        return record, None

    record["wall_seconds"] = time.perf_counter() - started
    record["default_device_reported"] = str(mx.default_device())
    record["device_peak_bytes"] = int(mx.get_peak_memory())
    record["device_active_bytes"] = int(mx.get_active_memory())
    record["host_peak_rss_bytes"] = host_peak_rss()

    payload = {}
    for name, array in (("packed", packed), ("scales", scales), ("biases", biases)):
        payload[name] = {
            "bytes": raw_bytes(array),
            "shape": tuple(array.shape),
            "dtype": str(array.dtype),
            "itemsize": int(array.dtype.size),
        }
    return record, payload


def compare_bytes(left: bytes, right: bytes) -> tuple[bool, str]:
    """Compare every byte, not a digest and not a shape."""
    if len(left) != len(right):
        return False, f"length {len(left)} against {len(right)}"
    if left == right:
        return True, f"all {len(left)} bytes equal"
    first = next(i for i, (a, b) in enumerate(zip(left, right)) if a != b)
    return False, (
        f"first difference at byte {first} of {len(left)}: "
        f"0x{left[first]:02x} against 0x{right[first]:02x}"
    )


def bf16_bits_to_float32(raw_u16: "object") -> "object":
    """Widen bfloat16 bits to float32 without leaving numpy."""
    import numpy as np

    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def bf16_bits_to_mx(mx, raw_u16: "object", shape) -> "object":
    """Rebuild a bfloat16 array from its raw bits at the recorded shape.

    The bits arrive as uint16 already laid out at the bfloat16 shape.
    A view halves the trailing axis, so the flat buffer is viewed and the
    original shape is restored afterwards.
    """
    import numpy as np

    flat = np.asarray(raw_u16, dtype=np.uint16).reshape(-1)
    return mx.array(flat).view(mx.bfloat16).reshape(shape)


def dequantize_check(mx, cpu_payload, source_u16, group_size, bits, mode):
    """Dequantize the CPU result and compare it to the source.

    The comparison runs on the bytes this run produced, not on arrays the
    run still held. The tolerance is one group quantization step and it is
    applied per group against that group's own absolute scale. The
    reference is the source tensor.

    Scales and biases saved as BF16 are widened to float32 before calling
    mx.dequantize. This establishes float32 compute dtype inside the
    dequantizer and pairs with output dtype mx.float32, avoiding the
    intermediate BF16 rounding of the composite fallback path.
    """
    import numpy as np

    scales_shape = cpu_payload["scales"]["shape"]
    scales_bits = np.frombuffer(
        cpu_payload["scales"]["bytes"], dtype=np.uint16
    ).reshape(scales_shape)
    scales_f32 = bf16_bits_to_float32(scales_bits)

    biases_shape = cpu_payload["biases"]["shape"]
    biases_bits = np.frombuffer(
        cpu_payload["biases"]["bytes"], dtype=np.uint16
    ).reshape(biases_shape)
    biases_f32 = bf16_bits_to_float32(biases_bits)

    packed = mx.array(
        np.frombuffer(cpu_payload["packed"]["bytes"], dtype=np.uint32).reshape(
            cpu_payload["packed"]["shape"]
        )
    )
    scales = mx.array(scales_f32, dtype=mx.float32)
    biases = mx.array(biases_f32, dtype=mx.float32)

    # Compute dtype is float32 (governed by the float32 scales and biases)
    # and output dtype is explicit mx.float32.
    restored = mx.dequantize(
        packed,
        scales,
        biases,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=mx.float32,
    )
    mx.eval(restored)
    restored_host = np.array(restored, copy=True)

    source_host = bf16_bits_to_float32(source_u16)
    if restored_host.shape != source_host.shape:
        raise SpikeError(
            f"dequantized shape {restored_host.shape} against source "
            f"{source_host.shape}"
        )

    difference = np.abs(restored_host - source_host)
    steps = np.abs(bf16_bits_to_float32(scales_bits))

    # Each group is judged against its own step. A global maximum would
    # let a wide group excuse a narrow one, which is not the tolerance
    # the contract names.
    rows = restored_host.shape[0]
    if difference.shape[1] % group_size != 0:
        raise SpikeError(
            f"column count {difference.shape[1]} is not a whole number of "
            f"groups of {group_size}"
        )
    groups_per_row = difference.shape[1] // group_size
    if steps.shape != (rows, groups_per_row):
        raise SpikeError(
            f"scale shape {steps.shape} does not match the {rows} rows and "
            f"{groups_per_row} groups the source implies"
        )

    per_group_error = difference.reshape(rows, groups_per_row, group_size).max(axis=2)
    over = per_group_error > steps
    over_count = int(over.sum())

    # A group whose values are all equal has a zero step and must
    # reconstruct exactly, so it is reported separately rather than
    # divided by zero.
    nonzero = steps > 0
    ratio = float(
        (per_group_error[nonzero] / steps[nonzero]).max()
    ) if bool(nonzero.any()) else 0.0
    zero_step_groups = int((~nonzero).sum())
    zero_step_violations = int((over & ~nonzero).sum())

    return {
        "reference": "the source tensor, read from the read-only shard",
        "tolerance_basis": "each group's own absolute scale, one step per group",
        "groups": int(steps.size),
        "max_abs_error": float(difference.max()),
        "rms_error": float(np.sqrt(np.mean(np.square(difference)))),
        "max_error_over_one_step": ratio,
        "max_step": float(steps.max()),
        "min_step": float(steps.min()),
        "zero_step_groups": zero_step_groups,
        "zero_step_violations": zero_step_violations,
        "groups_over_tolerance": over_count,
        "within_tolerance": bool(over_count == 0),
    }


def render(selection, manifest, runs, comparison, accuracy, outcome, created):
    """Render the plain-text result."""
    lines = []
    add = lines.append

    add("T1 quantization backend spike")
    add("=" * 72)
    add("")
    add("source")
    add("------")
    add(f"  committed keys        : {selection['committed_keys']}")
    add(f"  quantization contract : mode={manifest.mode} bits={manifest.bits} "
        f"group_size={manifest.group_size}")
    add("  contract source       : tools/convert/manifest.toml, the only source")
    add("")
    add("selection")
    add("---------")
    add("  rule                  : smallest source byte count among the")
    add("                          two-dimensional quantized text projections")
    add(f"  selected key          : {selection['key']}")
    add(f"  class                 : {selection['class']}")
    add(f"  shape                 : {selection['shape']}")
    add(f"  source dtype          : {selection['dtype']}")
    add(f"  source bytes          : {selection['source_bytes']}")
    add(f"  bound                 : {BYTE_BOUND}, satisfied")
    add(f"  shard                 : {selection['shard']}")
    add(f"  candidate pool        : {selection['two_dimensional_candidates']} "
        f"two-dimensional, of {selection['quantized_text_keys']} quantized text keys")
    runner_up = selection["runner_up"]
    if runner_up is not None:
        add(f"  next smallest         : {runner_up[1]} at {runner_up[0]} bytes")
    add(f"  minimum-byte ties     : {selection['minimum_byte_ties']}")
    add(f"  tie rule              : {selection['tie_rule']}")
    add("  reads                 : index metadata and shard headers, then this")
    add("                          one tensor payload; no other tensor is read")
    add("")
    add("runs")
    add("----")
    add("  counter scope         : the Metal allocator counter; process-global, so")
    add("                          not isolated to a run or a device, and")
    add("                          sampled before the dequantize phase, which")
    add("                          is excluded")
    for record in runs:
        add(f"  {record['label']}:")
        add(f"    returned            : {record['returned']}")
        add(f"    default device      : {record['default_device_reported']}")
        add(f"    wall seconds        : {record['wall_seconds']:.6f}")
        add(f"    device peak bytes   : {record['device_peak_bytes']}")
        add(f"    device active bytes : {record['device_active_bytes']}")
        add(f"    host peak rss bytes : {record['host_peak_rss_bytes']}")
        add(f"    counter scope       : {record['counter_scope']}")
        if record["error"] is not None:
            add(f"    error               : {record['error']}")
    add("")
    add("packed comparison, every byte, evaluation forced first")
    add("------------------------------------------------------")
    if comparison is None:
        add("  the CPU run did not return, so there are no packed bytes to compare")
    else:
        for name in ("packed", "scales", "biases"):
            item = comparison[name]
            add(f"  {name:<7} bytes={item['bytes']:<10} identical={item['identical']}")
            add(f"          {item['detail']}")
    add("")
    add("dequantize accuracy")
    add("-------------------")
    if accuracy is None:
        add("  not measured, because the CPU run did not return")
    else:
        add(f"  reference            : {accuracy['reference']}")
        add(f"  tolerance            : {accuracy['tolerance_basis']}")
        add(f"  groups               : {accuracy['groups']}")
        add(f"  step range           : {accuracy['min_step']} to {accuracy['max_step']}")
        add(f"  zero step groups     : {accuracy['zero_step_groups']}, "
            f"of which {accuracy['zero_step_violations']} failed")
        add(f"  max abs error        : {accuracy['max_abs_error']}")
        add(f"  rms error            : {accuracy['rms_error']}")
        add(f"  worst group error    : {accuracy['max_error_over_one_step']} times")
        add(f"                         its own step")
        add(f"  groups over step     : {accuracy['groups_over_tolerance']}")
        add(f"  within tolerance     : {accuracy['within_tolerance']}")
    add("")
    add("outcome")
    add("-------")
    add(f"  {outcome}")
    if outcome != AVAILABLE_IDENTICAL:
        add("  this outcome stops the task and reports. It is not a pass, and")
        add("  the spike does not choose a CPU or GPU route.")
    if accuracy is not None and not accuracy["within_tolerance"]:
        add("  the accuracy check failed. Byte-identical packed buffers are")
        add("  not an accuracy pass, so this spike fails rather than reports")
        add("  a result.")
    add("")
    add("cleanup")
    add("-------")
    add("  converted artifacts   : none written, by acceptance")
    add("  other scratch output  : none created")
    add(f"  created               : {created} (this result file, kept as evidence)")
    add("  deleted               : nothing; the run created no scratch to delete")
    add("")

    return "\n".join(lines)


def main() -> int:
    model_dir_env = os.environ.get("MODEL_DIR")
    result_env = os.environ.get("QUANT_SPIKE_RESULT")
    if not model_dir_env:
        raise SpikeError("MODEL_DIR is unset; it must be the read-only BF16 directory")
    if not result_env:
        raise SpikeError(
            "QUANT_SPIKE_RESULT is unset; it must be the plain-text result path"
        )

    model_dir = Path(model_dir_env)
    if not model_dir.is_dir():
        raise SpikeError(f"MODEL_DIR is not a directory: {model_dir}")

    manifest = load_manifest()
    group_size = manifest.group_size
    bits = manifest.bits
    mode = manifest.mode

    selection = select_tensor(model_dir)
    if selection["source_bytes"] > BYTE_BOUND:
        raise SpikeError(
            f"the smallest candidate {selection['key']} holds "
            f"{selection['source_bytes']} bytes, above the bound {BYTE_BOUND}"
        )
    if selection["shape"][-1] % group_size != 0:
        raise SpikeError(
            f"{selection['key']}: last dimension {selection['shape'][-1]} is not "
            f"divisible by group size {group_size}"
        )

    source_u16 = read_one_tensor(model_dir, selection)

    import mlx.core as mx

    default_at_start = str(mx.default_device())

    # Run one leaves the default device as the environment set it.
    default_record, default_payload = run_once(
        mx, source_u16, selection["shape"], group_size, bits, mode, "default device"
    )

    # Run two changes the default device to the CPU.
    mx.set_default_device(mx.cpu)
    cpu_record, cpu_payload = run_once(
        mx, source_u16, selection["shape"], group_size, bits, mode, "cpu"
    )

    comparison = None
    accuracy = None
    if cpu_payload is None or default_payload is None:
        outcome = UNAVAILABLE if cpu_payload is None else AVAILABLE_DIFFERING
    else:
        comparison = {}
        for name in ("packed", "scales", "biases"):
            same, detail = compare_bytes(
                default_payload[name]["bytes"], cpu_payload[name]["bytes"]
            )
            comparison[name] = {
                "bytes": len(cpu_payload[name]["bytes"]),
                "identical": same,
                "detail": detail,
            }
        identical = all(item["identical"] for item in comparison.values())
        outcome = AVAILABLE_IDENTICAL if identical else AVAILABLE_DIFFERING

    if outcome == AVAILABLE_IDENTICAL or comparison is not None:
        accuracy = dequantize_check(
            mx, cpu_payload, source_u16, group_size, bits, mode
        )

    result_path = Path(result_env)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        render(
            selection,
            manifest,
            (default_record, cpu_record),
            comparison,
            accuracy,
            outcome,
            result_path,
        ),
        encoding="utf-8",
    )

    print(f"outcome: {outcome}")
    print(f"default device at start: {default_at_start}")
    print(f"result file: {result_path}")

    # The evidence above is on disk before this returns, so a failing
    # accuracy check still leaves the record the coordinator needs.
    if accuracy is not None and not accuracy["within_tolerance"]:
        print(
            f"quant_backend: accuracy failed: "
            f"{accuracy['groups_over_tolerance']} of {accuracy['groups']} "
            f"groups exceeded their own one-step tolerance",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SpikeError as error:
        print(f"quant_backend: {error}", file=sys.stderr)
        sys.exit(1)
