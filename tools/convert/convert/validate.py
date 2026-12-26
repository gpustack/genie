"""The output validator: CF-6 layout, CF-7 index, mixed-precision, and speculator invariants.

The validator reads a converted output directory and enforces, for every
output shard, the layout rules the writer planned against, and for the
index, the integrity and quantization rules the loader depends on. Every
failure names its file and its key. The validator reports every finding
it finds, not only the first, so one run can confirm more than one repair.

Expected failures are reported as a list of `Finding` values; the module
never raises for a bad artifact.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .layout import ALIGNMENT, PAD_PREFIX, WEIGHT_ALIGNMENT
from .models import (
    JOINT_HEAD_CONFIG_NAME,
    JOINT_HEAD_WEIGHTS_NAME,
    PREPROCESSOR_CONFIG_NAME,
    PROCESSOR_CONFIG_NAME,
    ConfigError,
    expected_joint_head_tensor_shapes,
    is_clef_checkpoint,
    resolve_model_adapter,
    text_config_of,
)
from .models.qwen4 import is_qwen4_compat_override_alias
from .quantize import PACKED_DTYPE, SCALES_DTYPE, SUPPORTED_BITS, SUPPORTED_GROUP_SIZE
from .reader import iter_payload_chunks, read_header
from .reconcile import (
    BIASES_SUFFIX,
    PACKED_SUFFIX,
    SCALES_SUFFIX,
    UNDERSCORE_BIASES_SUFFIX,
    UNDERSCORE_PACKED_SUFFIX,
    UNDERSCORE_SCALES_SUFFIX,
)
from .speculator import DRAFTER_SUBDIR, SPECULATOR_SUBDIR

ALIGNMENT_ENTRY_NAME = "alignment_pad_bytes"
INDEX_NAME = "index.json"
SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"
CONFIG_NAME = "config.json"


@dataclass(frozen=True)
class Finding:
    """One validator refusal, named by file and key."""

    file: str
    key: str
    detail: str

    def __str__(self) -> str:
        return f"{self.file}: '{self.key}': {self.detail}"


def validate_output(out_dir: Path | str) -> tuple[Finding, ...]:
    """Validate one converted output directory and return its findings."""
    out = Path(out_dir)
    index_path = out / INDEX_NAME
    if not index_path.is_file():
        return (Finding(INDEX_NAME, "", "the output holds no index"),)
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return (Finding(INDEX_NAME, "", f"the index is unreadable: {exc}"),)

    metadata = index.get("metadata")
    weight_map = index.get("weight_map")
    padding_map = index.get("padding_map")
    if not isinstance(metadata, dict):
        return (Finding(INDEX_NAME, "metadata", "the index has no metadata object"),)
    if not isinstance(weight_map, dict) or not isinstance(padding_map, dict):
        return (
            Finding(
                INDEX_NAME,
                "weight_map",
                "the index has no weight_map and padding_map objects",
            ),
        )

    findings: list[Finding] = []
    real_by_file: dict[str, dict[str, tuple[str, int, tuple[int, ...]]]] = {}
    padding_by_file: dict[str, dict[str, int]] = {}
    real_bytes_by_file: dict[str, int] = {}

    shard_mapping = metadata.get("source_shards")
    if not isinstance(shard_mapping, dict) or not shard_mapping:
        findings.append(
            Finding(INDEX_NAME, "source_shards", "the index declares no source shards")
        )

    outputs = sorted({name for name in weight_map.values()})
    for output_name in sorted(set(outputs) | set(padding_map)):
        path = out / output_name
        if not path.is_file():
            findings.append(
                Finding(output_name, "", "the index names a file that is absent")
            )
            continue
        file_findings, reals, paddings, real_bytes = _validate_shard(path)
        findings.extend(file_findings)
        real_by_file[output_name] = reals
        padding_by_file[output_name] = paddings
        real_bytes_by_file[output_name] = real_bytes

    findings.extend(_check_maps(weight_map, padding_map, real_by_file, padding_by_file))

    total = metadata.get("total_size")
    measured_total = sum(real_bytes_by_file.values())
    if total != measured_total:
        findings.append(
            Finding(
                INDEX_NAME,
                "total_size",
                f"the index declares {total}, but the files hold {measured_total}",
            )
        )

    findings.extend(_check_padding_figures(metadata, padding_by_file))
    findings.extend(_check_safetensors_index(out, weight_map, measured_total))
    findings.extend(_check_quantization(out, metadata, real_by_file))
    findings.extend(_check_adapter_output(out, real_by_file))
    findings.extend(_check_runtime_files(out))
    findings.extend(_check_joint_head(out, weight_map))
    findings.extend(_check_speculator(out))
    findings.extend(_check_speculator(out, subdir=DRAFTER_SUBDIR))

    return tuple(findings)


def _validate_shard(
    path: Path,
) -> tuple[
    list[Finding],
    dict[str, tuple[str, int, tuple[int, ...]]],
    dict[str, int],
    int,
]:
    """Validate one output shard's own bytes against the pure MLX 64B-header-padded rules."""
    findings: list[Finding] = []
    try:
        header = read_header(path)
    except Exception as exc:  # noqa: BLE001 - any read failure is a finding
        return (
            [Finding(path.name, "", f"the header is unreadable: {exc}")],
            {},
            {},
            0,
        )

    file_size = path.stat().st_size
    if header.data_start % ALIGNMENT != 0:
        findings.append(
            Finding(
                path.name,
                "",
                f"the data start {header.data_start} is not a multiple of "
                f"{ALIGNMENT}",
            )
        )

    reals: dict[str, tuple[str, int, tuple[int, ...]]] = {}
    paddings: dict[str, int] = {}
    real_bytes = 0

    expected_start = 0
    ordered = sorted(header.entries, key=lambda entry: entry.relative_start)
    for entry in ordered:
        if entry.relative_start != expected_start:
            findings.append(
                Finding(
                    path.name,
                    entry.name,
                    f"starts at {entry.relative_start}, but the preceding "
                    f"entry ended at {expected_start}",
                )
            )
        expected_start = max(expected_start, entry.relative_end)

        if entry.name.startswith(PAD_PREFIX):
            findings.append(
                Finding(
                    path.name,
                    entry.name,
                    f"forbidden virtual padding key carrying '{PAD_PREFIX}' "
                    "breaks strict MLX weight loaders",
                )
            )
            paddings[entry.name] = entry.nbytes
        else:
            absolute_start = header.data_start + entry.relative_start
            is_gpu_weight = len(entry.shape) >= 2 and (
                entry.dtype == PACKED_DTYPE
                or entry.nbytes % WEIGHT_ALIGNMENT == 0
            )
            if is_gpu_weight and absolute_start % WEIGHT_ALIGNMENT != 0:
                findings.append(
                    Finding(
                        path.name,
                        entry.name,
                        f"weight tensor starts at absolute offset {absolute_start}, "
                        f"which is not a multiple of {WEIGHT_ALIGNMENT}",
                    )
                )
            reals[entry.name] = (entry.dtype, entry.nbytes, entry.shape)
            real_bytes += entry.nbytes

    region_end = header.data_start + header.region_bytes
    if file_size != region_end:
        findings.append(
            Finding(
                path.name,
                "",
                f"the file holds {file_size} bytes, but its last entry ends "
                f"at {region_end}",
            )
        )
    return findings, reals, paddings, real_bytes


def _check_safetensors_index(
    out: Path, expected_weight_map: dict, measured_total: int
) -> list[Finding]:
    """Validate standard HF/MLX `model.safetensors.index.json`."""
    st_index_path = out / SAFETENSORS_INDEX_NAME
    if not st_index_path.is_file():
        return [
            Finding(
                SAFETENSORS_INDEX_NAME,
                "",
                "output directory is missing standard model.safetensors.index.json",
            )
        ]
    try:
        doc = json.loads(st_index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [
            Finding(
                SAFETENSORS_INDEX_NAME,
                "",
                f"model.safetensors.index.json is unreadable: {exc}",
            )
        ]
    if not isinstance(doc, dict):
        return [
            Finding(
                SAFETENSORS_INDEX_NAME,
                "",
                "model.safetensors.index.json is not a JSON object",
            )
        ]

    findings: list[Finding] = []
    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        findings.append(
            Finding(
                SAFETENSORS_INDEX_NAME,
                "metadata",
                "model.safetensors.index.json has no metadata object",
            )
        )
    elif meta.get("total_size") != measured_total:
        findings.append(
            Finding(
                SAFETENSORS_INDEX_NAME,
                "metadata.total_size",
                f"declares {meta.get('total_size')}, but shards hold {measured_total}",
            )
        )

    wmap = doc.get("weight_map")
    if not isinstance(wmap, dict) or not wmap:
        findings.append(
            Finding(
                SAFETENSORS_INDEX_NAME,
                "weight_map",
                "model.safetensors.index.json has no non-empty weight_map",
            )
        )
    else:
        for key in sorted(wmap):
            if key.startswith(PAD_PREFIX):
                findings.append(
                    Finding(
                        SAFETENSORS_INDEX_NAME,
                        key,
                        f"forbidden virtual padding key '{key}' in model.safetensors.index.json",
                    )
                )
        if wmap != expected_weight_map:
            findings.append(
                Finding(
                    SAFETENSORS_INDEX_NAME,
                    "weight_map",
                    "model.safetensors.index.json weight_map disagrees with index.json",
                )
            )
    return findings


def _check_maps(
    weight_map: dict,
    padding_map: dict,
    real_by_file: dict,
    padding_by_file: dict,
) -> list[Finding]:
    findings: list[Finding] = []
    file_reals = {name: set(reals) for name, reals in real_by_file.items()}

    for key, output in sorted(weight_map.items()):
        if output not in file_reals:
            continue
        if key not in file_reals[output]:
            findings.append(
                Finding(
                    output,
                    key,
                    "the weight_map names it, but the file does not hold it",
                )
            )
        if key in padding_map:
            findings.append(
                Finding(output, key, "it is both a weight_map and a padding_map key")
            )

    for output, reals in sorted(file_reals.items()):
        mapped = {key for key, file_name in weight_map.items() if file_name == output}
        for key in sorted(reals - mapped):
            findings.append(
                Finding(
                    output,
                    key,
                    "the file holds it, but the weight_map does not name it",
                )
            )

    for output, keys in sorted(padding_map.items()):
        if output not in padding_by_file:
            continue
        for key in keys:
            if key in weight_map:
                findings.append(
                    Finding(output, key, "it is both a weight_map and a padding_map key")
                )
            if key not in padding_by_file[output]:
                findings.append(
                    Finding(
                        output,
                        key,
                        "the padding_map names it, but the file does not hold it",
                    )
                )

    for output, paddings in sorted(padding_by_file.items()):
        mapped = set(padding_map.get(output, ()))
        for key in sorted(paddings):
            if key not in mapped:
                findings.append(
                    Finding(
                        output,
                        key,
                        "the file holds it as padding, but the padding_map "
                        "does not name it",
                    )
                )
    return findings


def _check_padding_figures(metadata: dict, padding_by_file: dict) -> list[Finding]:
    findings: list[Finding] = []
    recorded = metadata.get(ALIGNMENT_ENTRY_NAME)
    if not isinstance(recorded, dict):
        findings.append(
            Finding(
                INDEX_NAME,
                ALIGNMENT_ENTRY_NAME,
                "the index records no per-file padding figures",
            )
        )
        return findings
    for output, measured in sorted(padding_by_file.items()):
        declared = recorded.get(output)
        total = sum(measured.values())
        if declared != total:
            findings.append(
                Finding(
                    output,
                    ALIGNMENT_ENTRY_NAME,
                    f"the index declares {declared} padding bytes, the file "
                    f"holds {total}",
                )
            )
    recorded_total = metadata.get("alignment_pad_bytes_total")
    measured_total = sum(sum(p.values()) for p in padding_by_file.values())
    if recorded_total != measured_total:
        findings.append(
            Finding(
                INDEX_NAME,
                "alignment_pad_bytes_total",
                f"the index declares {recorded_total}, the files hold "
                f"{measured_total}",
            )
        )
    return findings


def _check_quantization(
    out: Path,
    metadata: dict,
    real_by_file: dict[str, dict[str, tuple[str, int, tuple[int, ...]]]],
) -> list[Finding]:
    """Validate mixed-precision tensor shapes and MLX `config.json` agreement."""
    findings: list[Finding] = []
    quant = metadata.get("quantization")
    if not isinstance(quant, dict):
        findings.append(
            Finding(INDEX_NAME, "quantization", "the index has no quantization object")
        )
        return findings

    mode = quant.get("mode")
    default_bits = quant.get("bits")
    default_group = quant.get("group_size")
    if mode not in ("affine", "mxfp4"):
        findings.append(
            Finding(
                INDEX_NAME,
                "quantization.mode",
                f"unsupported quantization mode {mode!r}; expected 'affine' or 'mxfp4'",
            )
        )
    if mode == "mxfp4":
        if isinstance(default_bits, bool) or default_bits != 4:
            findings.append(
                Finding(
                    INDEX_NAME,
                    "quantization.bits",
                    f"unsupported mxfp4 bit width {default_bits!r}; expected 4",
                )
            )
        if isinstance(default_group, bool) or default_group != 32:
            findings.append(
                Finding(
                    INDEX_NAME,
                    "quantization.group_size",
                    f"unsupported mxfp4 group_size {default_group!r}; expected 32",
                )
            )
    else:
        if isinstance(default_bits, bool) or default_bits not in SUPPORTED_BITS:
            findings.append(
                Finding(
                    INDEX_NAME,
                    "quantization.bits",
                    f"unsupported bit width {default_bits!r}; expected one of {SUPPORTED_BITS}",
                )
            )
        if isinstance(default_group, bool) or default_group != SUPPORTED_GROUP_SIZE:
            findings.append(
                Finding(
                    INDEX_NAME,
                    "quantization.group_size",
                    f"unsupported group_size {default_group!r}; expected {SUPPORTED_GROUP_SIZE}",
                )
            )

    raw_overrides = quant.get("overrides", {})
    overrides: dict[str, dict[str, int | str] | bool] = {}
    if not isinstance(raw_overrides, dict):
        findings.append(
            Finding(
                INDEX_NAME,
                "quantization.overrides",
                "quantization.overrides must be an object when present",
            )
        )
    else:
        for module_base, spec in sorted(raw_overrides.items()):
            if spec is False:
                overrides[module_base] = False
                continue
            if not isinstance(spec, dict):
                findings.append(
                    Finding(
                        INDEX_NAME,
                        f"quantization.overrides.{module_base}",
                        f"override must be false or an object, got {spec!r}",
                    )
                )
                continue
            ov_mode = spec.get("mode", mode)
            ov_bits = spec.get("bits")
            ov_group = spec.get("group_size", 32 if ov_mode == "mxfp4" else default_group)
            if ov_mode == "mxfp4":
                if isinstance(ov_bits, bool) or ov_bits != 4:
                    findings.append(
                        Finding(
                            INDEX_NAME,
                            f"quantization.overrides.{module_base}",
                            f"unsupported mxfp4 override bits {ov_bits!r}; expected 4",
                        )
                    )
                    continue
                if isinstance(ov_group, bool) or ov_group != 32:
                    findings.append(
                        Finding(
                            INDEX_NAME,
                            f"quantization.overrides.{module_base}",
                            f"unsupported mxfp4 override group_size {ov_group!r}; expected 32",
                        )
                    )
                    continue
                overrides[module_base] = {"mode": "mxfp4", "bits": 4, "group_size": 32}
                continue
            if ov_mode != "affine":
                findings.append(
                    Finding(
                        INDEX_NAME,
                        f"quantization.overrides.{module_base}",
                        f"unsupported override mode {ov_mode!r}; expected 'affine' or 'mxfp4'",
                    )
                )
                continue
            if isinstance(ov_bits, bool) or ov_bits not in SUPPORTED_BITS:
                findings.append(
                    Finding(
                        INDEX_NAME,
                        f"quantization.overrides.{module_base}",
                        f"unsupported override bits {ov_bits!r}",
                    )
                )
                continue
            if isinstance(ov_group, bool) or ov_group != SUPPORTED_GROUP_SIZE:
                findings.append(
                    Finding(
                        INDEX_NAME,
                        f"quantization.overrides.{module_base}",
                        f"unsupported override group_size {ov_group!r}",
                    )
                )
                continue
            ov_entry: dict[str, int | str] = {"bits": ov_bits, "group_size": ov_group}
            if "mode" in spec:
                ov_entry["mode"] = "affine"
            overrides[module_base] = ov_entry

    # Flatten all real tensors across shards for shape checks.
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]] = {}
    for shard_name, reals in real_by_file.items():
        for name, (dtype, nbytes, shape) in reals.items():
            all_tensors[name] = (shard_name, dtype, nbytes, shape)
            if dtype in ("F8_E4M3", "F8_E4M3FN"):
                findings.append(
                    Finding(
                        shard_name,
                        name,
                        f"raw FP8 dtype '{dtype}' leaked into converted output",
                    )
                )
            if ".mlp.experts." in name and name.endswith(
                (".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")
            ):
                findings.append(
                    Finding(
                        shard_name,
                        name,
                        "unstacked per-expert weight leaked into converted output; expected 3D switch_mlp tensor",
                    )
                )

    # Identify quantized modules by their `.scales`/`.biases` or `_scales`/`_biases` companions.
    quant_modules: dict[str, tuple[str, str, str]] = {}
    for name in all_tensors:
        if name.endswith(SCALES_SUFFIX):
            base = name[: -len(SCALES_SUFFIX)]
            quant_modules[base] = (
                f"{base}{PACKED_SUFFIX}",
                f"{base}{SCALES_SUFFIX}",
                f"{base}{BIASES_SUFFIX}",
            )
        elif name.endswith(BIASES_SUFFIX):
            base = name[: -len(BIASES_SUFFIX)]
            quant_modules[base] = (
                f"{base}{PACKED_SUFFIX}",
                f"{base}{SCALES_SUFFIX}",
                f"{base}{BIASES_SUFFIX}",
            )
        elif name.endswith(UNDERSCORE_SCALES_SUFFIX):
            base = name[: -len(UNDERSCORE_SCALES_SUFFIX)]
            quant_modules[base] = (
                f"{base}{UNDERSCORE_PACKED_SUFFIX}",
                f"{base}{UNDERSCORE_SCALES_SUFFIX}",
                f"{base}{UNDERSCORE_BIASES_SUFFIX}",
            )
        elif name.endswith(UNDERSCORE_BIASES_SUFFIX) and not name.endswith(".router_biases"):
            base = name[: -len(UNDERSCORE_BIASES_SUFFIX)]
            quant_modules[base] = (
                f"{base}{UNDERSCORE_PACKED_SUFFIX}",
                f"{base}{UNDERSCORE_SCALES_SUFFIX}",
                f"{base}{UNDERSCORE_BIASES_SUFFIX}",
            )

    default_valid = (
        (mode == "affine" and default_bits in SUPPORTED_BITS and default_group == SUPPORTED_GROUP_SIZE)
        or (mode == "mxfp4" and default_bits == 4 and default_group == 32)
    )
    shard_headers_cache: dict[str, object] = {}
    if default_valid:
        for base in sorted(quant_modules):
            w_key, s_key, b_key = quant_modules[base]
            w_info = all_tensors.get(w_key)
            s_info = all_tensors.get(s_key)
            b_info = all_tensors.get(b_key)
            ov = overrides.get(base)
            if ov is False:
                culprit = s_info or b_info or w_info
                culprit_file = culprit[0] if culprit is not None else INDEX_NAME
                findings.append(
                    Finding(
                        culprit_file,
                        w_key,
                        "override marks module unquantized (false) but .scales/.biases exist",
                    )
                )
                continue
            eff_mode = ov.get("mode", mode) if isinstance(ov, dict) else mode
            if eff_mode == "mxfp4":
                if b_info is not None:
                    findings.append(
                        Finding(
                            b_info[0],
                            b_key,
                            "mxfp4 quantized module must not carry a .biases tensor",
                        )
                    )
                if w_info is None or s_info is None:
                    findings.append(
                        Finding(
                            INDEX_NAME,
                            base,
                            "mxfp4 quantized module is missing .weight or .scales",
                        )
                    )
                    continue
                w_file, w_dtype, _, w_shape = w_info
                s_file, s_dtype, _, s_shape = s_info
                if w_dtype not in (PACKED_DTYPE, "U8"):
                    findings.append(
                        Finding(
                            w_file,
                            w_key,
                            f"mxfp4 weight has dtype '{w_dtype}', expected 'U32' or 'U8'",
                        )
                    )
                    continue
                if s_dtype != "U8":
                    findings.append(
                        Finding(
                            s_file,
                            s_key,
                            f"mxfp4 scales has dtype '{s_dtype}', expected 'U8'",
                        )
                    )
                    continue
                if len(w_shape) not in (2, 3) or len(s_shape) != len(w_shape) or w_shape[:-1] != s_shape[:-1]:
                    findings.append(
                        Finding(
                            s_file,
                            s_key,
                            f"mxfp4 scales shape {list(s_shape)} does not match weight shape {list(w_shape)}",
                        )
                    )
                    continue
                in_features = w_shape[-1] * (8 if w_dtype == PACKED_DTYPE else 2)
                if in_features % 32 != 0 or s_shape[-1] != in_features // 32:
                    findings.append(
                        Finding(
                            s_file,
                            s_key,
                            f"mxfp4 scales shape {list(s_shape)} does not match "
                            f"expected trailing dim {in_features // 32} for weight shape {list(w_shape)}",
                        )
                    )
                    continue
                s_path = out / s_file
                if s_path.is_file():
                    if s_file not in shard_headers_cache:
                        try:
                            shard_headers_cache[s_file] = read_header(s_path)
                        except Exception:  # noqa: BLE001
                            shard_headers_cache[s_file] = None
                    s_hdr = shard_headers_cache[s_file]
                    if s_hdr is not None:
                        s_entry = s_hdr.entry(s_key)
                        for chunk in iter_payload_chunks(
                            s_path, s_hdr, s_entry, chunk_bytes=4 * 1024 * 1024
                        ):
                            if 0xFF in chunk:
                                findings.append(
                                    Finding(
                                        s_file,
                                        s_key,
                                        "mxfp4 UE8M0 scales contain forbidden NaN byte 0xFF",
                                    )
                                )
                                break
                continue

            if w_info is None or s_info is None or b_info is None:
                findings.append(
                    Finding(
                        INDEX_NAME,
                        base,
                        "quantized module is missing one of .weight/.scales/.biases",
                    )
                )
                continue
            eff_bits = ov["bits"] if isinstance(ov, dict) else default_bits
            eff_group = ov["group_size"] if isinstance(ov, dict) else default_group

            w_file, w_dtype, _, w_shape = w_info
            s_file, s_dtype, _, s_shape = s_info
            b_file, b_dtype, _, b_shape = b_info

            if w_dtype != PACKED_DTYPE:
                findings.append(
                    Finding(
                        w_file,
                        w_key,
                        f"packed weight has dtype '{w_dtype}', expected '{PACKED_DTYPE}'",
                    )
                )
            if s_dtype != SCALES_DTYPE:
                findings.append(
                    Finding(
                        s_file,
                        s_key,
                        f"scales has dtype '{s_dtype}', expected '{SCALES_DTYPE}'",
                    )
                )
            if b_dtype != SCALES_DTYPE:
                findings.append(
                    Finding(
                        b_file,
                        b_key,
                        f"biases has dtype '{b_dtype}', expected '{SCALES_DTYPE}'",
                    )
                )
            if len(s_shape) not in (2, 3) or s_shape != b_shape:
                findings.append(
                    Finding(
                        s_file,
                        s_key,
                        f"scales shape {list(s_shape)} does not match 2D/3D biases shape {list(b_shape)}",
                    )
                )
                continue
            leading = s_shape[:-1]
            n_groups = s_shape[-1]
            in_features = n_groups * eff_group
            expected_packed_cols = (in_features * eff_bits) // 32
            expected_w_shape = (*leading, expected_packed_cols)
            if w_shape != expected_w_shape:
                findings.append(
                    Finding(
                        w_file,
                        w_key,
                        f"packed weight shape {list(w_shape)} does not match "
                        f"{list(expected_w_shape)} for "
                        f"{eff_bits}-bit group {eff_group}",
                    )
                )

        # Verify `false` overrides correspond to unquantized BF16 tensors.
        for base, spec in sorted(overrides.items()):
            if spec is not False:
                continue
            w_key = f"{base}{PACKED_SUFFIX}"
            w_info = all_tensors.get(w_key)
            if w_info is None:
                alt_key = f"{base}{UNDERSCORE_PACKED_SUFFIX}"
                if alt_key in all_tensors:
                    w_key = alt_key
                    w_info = all_tensors[alt_key]
            if w_info is None:
                findings.append(
                    Finding(
                        INDEX_NAME,
                        w_key,
                        "unquantized override names a weight tensor absent from shards",
                    )
                )
            elif w_info[1] != SCALES_DTYPE:
                findings.append(
                    Finding(
                        w_info[0],
                        w_key,
                        f"unquantized override has dtype '{w_info[1]}', expected '{SCALES_DTYPE}'",
                    )
                )

    # Cross-check `<out>/config.json` `"quantization"` block when present.
    config_path = out / CONFIG_NAME
    if config_path.is_file():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(
                Finding(CONFIG_NAME, "", f"config.json is unreadable: {exc}")
            )
        else:
            if isinstance(cfg, dict):
                stale_methods = {
                    "modelopt",
                    "fp8",
                    "finegrained_fp8",
                    "compressed-tensors",
                    "mxfp4",
                    "mxfp8",
                }
                stale_algos = {"nvfp4", "fp8", "mxfp4", "mxfp8"}
                q_containers: list[tuple[str, dict]] = []
                if isinstance(cfg.get("quantization_config"), dict):
                    q_containers.append(
                        ("quantization_config", cfg["quantization_config"])
                    )
                text_sub = cfg.get("text_config")
                if isinstance(text_sub, dict) and isinstance(
                    text_sub.get("quantization_config"), dict
                ):
                    q_containers.append(
                        (
                            "text_config.quantization_config",
                            text_sub["quantization_config"],
                        )
                    )
                for q_key, q_cfg in q_containers:
                    q_method = str(q_cfg.get("quant_method", "")).strip().lower()
                    q_algo = str(q_cfg.get("quant_algo", "")).strip().lower()
                    q_mode = str(q_cfg.get("mode", "")).strip().lower()
                    if q_method == "modelopt" or q_algo == "nvfp4":
                        findings.append(
                            Finding(
                                CONFIG_NAME,
                                q_key,
                                "stale source modelopt/NVFP4 quantization_config was not removed",
                            )
                        )
                    elif (
                        q_method in stale_methods
                        or q_algo in stale_algos
                        or q_mode in stale_algos
                    ):
                        label = q_method or q_algo or q_mode
                        findings.append(
                            Finding(
                                CONFIG_NAME,
                                q_key,
                                f"stale source {label} quantization_config was not removed",
                            )
                        )
            cfg_quant = cfg.get("quantization") if isinstance(cfg, dict) else None
            if isinstance(cfg_quant, dict):
                if (
                    cfg_quant.get("mode", "affine") != mode
                    or cfg_quant.get("bits") != default_bits
                    or cfg_quant.get("group_size") != default_group
                ):
                    findings.append(
                        Finding(
                            CONFIG_NAME,
                            "quantization",
                            "config.json quantization defaults disagree with index.json",
                        )
                    )
                cfg_overrides = {
                    k: v
                    for k, v in cfg_quant.items()
                    if k not in ("mode", "bits", "group_size")
                }
                # Negative control: reject any module marked `false` in config.json
                # (`quantization` or `quantization_config`) that still has
                # `.scales`/`.biases` tensors or a non-BF16 weight dtype.
                false_cfg_sources: list[tuple[str, dict]] = [("quantization", cfg_overrides)]
                if isinstance(cfg, dict) and isinstance(cfg.get("quantization_config"), dict):
                    false_cfg_sources.append(
                        (
                            "quantization_config",
                            {
                                k: v
                                for k, v in cfg["quantization_config"].items()
                                if k not in ("mode", "bits", "group_size")
                            },
                        )
                    )
                for cfg_section, section_overrides in false_cfg_sources:
                    for base, spec in sorted(section_overrides.items()):
                        if spec is not False:
                            continue
                        if base in quant_modules and overrides.get(base) is not False:
                            w_key, s_key, b_key = quant_modules[base]
                            culprit = (
                                all_tensors.get(s_key)
                                or all_tensors.get(b_key)
                                or all_tensors.get(w_key)
                            )
                            culprit_file = (
                                culprit[0] if culprit is not None else CONFIG_NAME
                            )
                            findings.append(
                                Finding(
                                    culprit_file,
                                    w_key,
                                    f"config.json {cfg_section} marks module unquantized (false) "
                                    "but .scales/.biases exist",
                                )
                            )
                            continue
                        w_key = f"{base}{PACKED_SUFFIX}"
                        w_info = all_tensors.get(w_key)
                        if w_info is None:
                            alt_key = f"{base}{UNDERSCORE_PACKED_SUFFIX}"
                            if alt_key in all_tensors:
                                w_key = alt_key
                                w_info = all_tensors[alt_key]
                        if (
                            w_info is not None
                            and w_info[1] != SCALES_DTYPE
                            and overrides.get(base) is not False
                        ):
                            findings.append(
                                Finding(
                                    w_info[0],
                                    w_key,
                                    f"config.json {cfg_section} unquantized override (false) has dtype "
                                    f"'{w_info[1]}', expected '{SCALES_DTYPE}'",
                                )
                            )
                adapter = None
                if isinstance(cfg, dict):
                    try:
                        adapter = resolve_model_adapter(cfg)
                    except ConfigError:
                        adapter = None
                if adapter is not None:
                    expected_cfg_overrides = adapter.expand_config_overrides(overrides)
                    if cfg_overrides != expected_cfg_overrides:
                        findings.append(
                            Finding(
                                CONFIG_NAME,
                                "quantization",
                                adapter.override_mismatch_message,
                            )
                        )
                    for shard_name, name, detail in adapter.check_emitted_tensors(
                        all_tensors
                    ):
                        findings.append(Finding(shard_name, name, detail))
                else:
                    filtered_cfg = {
                        k: v
                        for k, v in cfg_overrides.items()
                        if not is_qwen4_compat_override_alias(k, v, overrides)
                    }
                    if filtered_cfg != overrides:
                        findings.append(
                            Finding(
                                CONFIG_NAME,
                                "quantization",
                                "config.json per-module overrides disagree with index.json",
                            )
                        )
    return findings


def _check_speculator(out: Path, *, subdir: str = SPECULATOR_SUBDIR) -> list[Finding]:
    """Validate optional `<out>/speculator/` or `<out>/dflash2/` directory when present."""
    spec_dir = out / subdir
    if not spec_dir.exists():
        return []
    findings: list[Finding] = []
    if not spec_dir.is_dir():
        return [Finding(subdir, "", f"{subdir} path is not a directory")]

    cfg_path = spec_dir / CONFIG_NAME
    if not cfg_path.is_file():
        findings.append(
            Finding(subdir, CONFIG_NAME, "speculator is missing config.json")
        )
    else:
        try:
            doc = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                findings.append(
                    Finding(
                        subdir,
                        CONFIG_NAME,
                        "speculator config.json is not a JSON object",
                    )
                )
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(
                Finding(
                    subdir,
                    CONFIG_NAME,
                    f"speculator config.json is unreadable: {exc}",
                )
            )

    safetensors = sorted(
        p
        for p in spec_dir.iterdir()
        if p.is_file() and p.name.endswith(".safetensors")
    )
    if not safetensors:
        findings.append(
            Finding(
                subdir,
                "",
                "speculator directory holds no .safetensors file",
            )
        )
    else:
        for st_path in safetensors:
            try:
                header = read_header(st_path)
            except Exception as exc:  # noqa: BLE001
                findings.append(
                    Finding(
                        str(Path(subdir) / st_path.name),
                        "",
                        f"speculator shard header is unreadable: {exc}",
                    )
                )
                continue
            file_size = st_path.stat().st_size
            region_end = header.data_start + header.region_bytes
            if file_size != region_end:
                findings.append(
                    Finding(
                        str(Path(subdir) / st_path.name),
                        "",
                        f"speculator shard holds {file_size} bytes, but its "
                        f"last entry ends at {region_end}",
                    )
                )
    return findings


def _check_adapter_output(
    out: Path,
    real_by_file: dict[str, dict[str, tuple[str, int, tuple[int, ...]]]],
) -> list[Finding]:
    """Run architecture-specific output validation hooks when declared by the adapter."""
    config_path = out / CONFIG_NAME
    if not config_path.is_file():
        return []
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(cfg, dict):
        return []
    try:
        adapter = resolve_model_adapter(cfg)
    except ConfigError:
        return []
    if adapter.validate_output is None:
        return []

    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]] = {}
    for shard_name, reals in real_by_file.items():
        for name, (dtype, nbytes, shape) in reals.items():
            all_tensors[name] = (shard_name, dtype, nbytes, shape)
    return [
        Finding(file, key, detail)
        for file, key, detail in adapter.validate_output(out, cfg, all_tensors)
    ]


def _check_runtime_files(out: Path) -> list[Finding]:
    """Validate required runtime files for Qwen3.5, Qwen4, and Cohere ASR v2 checkpoints."""
    config_path = out / CONFIG_NAME
    if not config_path.is_file():
        return []
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(cfg, dict):
        return []
    try:
        adapter = resolve_model_adapter(cfg)
    except ConfigError:
        return []
    if adapter.name not in ("qwen3_5", "qwen4", "cohere_asr_v2", "muse_glimmer", "mistral_large5"):
        return []

    findings: list[Finding] = []
    required_files, _ = adapter.resolve_runtime_files(cfg, out)
    for fname in required_files:
        if fname in (JOINT_HEAD_CONFIG_NAME, JOINT_HEAD_WEIGHTS_NAME):
            continue
        if not (out / fname).is_file():
            findings.append(
                Finding(fname, "", f"missing required runtime file '{fname}'")
            )

    is_vlm = isinstance(cfg.get("vision_config"), dict)
    if (
        adapter.name == "qwen4"
        and is_vlm
        and not is_clef_checkpoint(out)
        and not (out / PROCESSOR_CONFIG_NAME).is_file()
        and not (out / PREPROCESSOR_CONFIG_NAME).is_file()
    ):
        findings.append(
            Finding(
                PROCESSOR_CONFIG_NAME,
                "",
                "missing processor_config.json or preprocessor_config.json "
                "for VLM checkpoint",
            )
        )

    proc_path = out / PROCESSOR_CONFIG_NAME
    if proc_path.is_file():
        try:
            proc_doc = json.loads(proc_path.read_text(encoding="utf-8"))
            if not isinstance(proc_doc, dict):
                findings.append(
                    Finding(
                        PROCESSOR_CONFIG_NAME,
                        "",
                        "processor_config.json is not a JSON object",
                    )
                )
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(
                Finding(
                    PROCESSOR_CONFIG_NAME,
                    "",
                    f"processor_config.json is unreadable: {exc}",
                )
            )
    return findings


def _read_expected_text_hidden_size(out: Path) -> int | None:
    model_cfg_path = out / CONFIG_NAME
    if not model_cfg_path.is_file():
        return None
    try:
        model_cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(model_cfg, dict):
        return None
    raw_hidden = text_config_of(model_cfg).get("hidden_size")
    if isinstance(raw_hidden, int) and not isinstance(raw_hidden, bool) and raw_hidden > 0:
        return raw_hidden
    return None


def _parse_joint_head_config(
    out: Path, cfg_path: Path
) -> tuple[list[Finding], dict[str, int] | None]:
    """Parse and validate `joint_head_config.json` against `config.json`."""
    try:
        jh_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [
            Finding(
                JOINT_HEAD_CONFIG_NAME,
                "",
                f"joint_head_config.json is unreadable: {exc}",
            )
        ], None
    if not isinstance(jh_cfg, dict):
        return [
            Finding(
                JOINT_HEAD_CONFIG_NAME,
                "",
                "joint_head_config.json is not a JSON object",
            )
        ], None

    findings: list[Finding] = []
    dims: dict[str, int] = {}
    required_keys = (
        "hidden_size",
        "width",
        "routing_layers",
        "layers",
        "heads",
        "feedforward",
    )
    for key in required_keys:
        val = jh_cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            findings.append(
                Finding(
                    JOINT_HEAD_CONFIG_NAME,
                    key,
                    f"expected positive integer for '{key}', got {val!r}",
                )
            )
        else:
            dims[key] = val

    if len(dims) != len(required_keys):
        return findings, None

    if dims["width"] % dims["heads"] != 0:
        findings.append(
            Finding(
                JOINT_HEAD_CONFIG_NAME,
                "heads",
                f"width ({dims['width']}) must be divisible by heads ({dims['heads']})",
            )
        )
    expected_text_hidden = _read_expected_text_hidden_size(out)
    if expected_text_hidden is not None and dims["hidden_size"] != expected_text_hidden:
        findings.append(
            Finding(
                JOINT_HEAD_CONFIG_NAME,
                "hidden_size",
                f"joint_head_config.json hidden_size ({dims['hidden_size']}) "
                f"disagrees with text_config.hidden_size ({expected_text_hidden})",
            )
        )
    return findings, dims


def _validate_joint_head_safetensors(
    weights_path: Path, parsed_dims: dict[str, int] | None
) -> tuple[list[Finding], set[str]]:
    """Verify `joint_head.safetensors` framing, contiguity, BF16 dtypes, and expected shapes."""
    try:
        header = read_header(weights_path)
    except Exception as exc:  # noqa: BLE001 - any read failure is a finding
        return [
            Finding(
                JOINT_HEAD_WEIGHTS_NAME,
                "",
                f"joint_head.safetensors header is unreadable: {exc}",
            )
        ], set()

    findings: list[Finding] = []
    file_size = weights_path.stat().st_size
    region_end = header.data_start + header.region_bytes
    if file_size != region_end:
        findings.append(
            Finding(
                JOINT_HEAD_WEIGHTS_NAME,
                "",
                f"the file holds {file_size} bytes, but its last entry ends at {region_end}",
            )
        )

    expected_start = 0
    for entry in sorted(header.entries, key=lambda e: e.relative_start):
        if entry.relative_start != expected_start:
            findings.append(
                Finding(
                    JOINT_HEAD_WEIGHTS_NAME,
                    entry.name,
                    f"starts at {entry.relative_start}, but the preceding entry ended at {expected_start}",
                )
            )
        expected_start = max(expected_start, entry.relative_end)

    actual_entries = {entry.name: entry for entry in header.entries}
    jh_tensor_names = set(actual_entries)
    for name, entry in sorted(actual_entries.items()):
        if entry.dtype != SCALES_DTYPE:
            findings.append(
                Finding(
                    JOINT_HEAD_WEIGHTS_NAME,
                    name,
                    f"has dtype '{entry.dtype}', expected '{SCALES_DTYPE}'",
                )
            )
            continue
        expected_bytes = math.prod(entry.shape) * 2
        if entry.nbytes != expected_bytes:
            findings.append(
                Finding(
                    JOINT_HEAD_WEIGHTS_NAME,
                    name,
                    f"holds {entry.nbytes} bytes, expected {expected_bytes} for BF16 shape {list(entry.shape)}",
                )
            )

    if parsed_dims is not None:
        expected_shapes = expected_joint_head_tensor_shapes(
            hidden_size=parsed_dims["hidden_size"],
            width=parsed_dims["width"],
            routing_layers=parsed_dims["routing_layers"],
            layers=parsed_dims["layers"],
            feedforward=parsed_dims["feedforward"],
        )
        for missing_name in sorted(set(expected_shapes) - jh_tensor_names):
            findings.append(
                Finding(
                    JOINT_HEAD_WEIGHTS_NAME,
                    missing_name,
                    "missing expected joint_head tensor",
                )
            )
        for extra_name in sorted(jh_tensor_names - set(expected_shapes)):
            findings.append(
                Finding(
                    JOINT_HEAD_WEIGHTS_NAME,
                    extra_name,
                    "unexpected tensor in joint_head.safetensors",
                )
            )
        for name, exp_shape in sorted(expected_shapes.items()):
            entry = actual_entries.get(name)
            if entry is not None and entry.shape != exp_shape:
                findings.append(
                    Finding(
                        JOINT_HEAD_WEIGHTS_NAME,
                        name,
                        f"has shape {list(entry.shape)}, expected {list(exp_shape)}",
                    )
                )

    return findings, jh_tensor_names


def _check_joint_head_weight_map_leak(
    out: Path, weight_map: dict | None, jh_tensor_names: set[str]
) -> list[Finding]:
    """Ensure `joint_head.safetensors` tensors never leak into index `weight_map`s."""
    wmap_sources: list[tuple[str, dict]] = []
    if isinstance(weight_map, dict):
        wmap_sources.append((INDEX_NAME, weight_map))
    st_idx_path = out / SAFETENSORS_INDEX_NAME
    if st_idx_path.is_file():
        try:
            st_doc = json.loads(st_idx_path.read_text(encoding="utf-8"))
            if isinstance(st_doc, dict) and isinstance(st_doc.get("weight_map"), dict):
                wmap_sources.append((SAFETENSORS_INDEX_NAME, st_doc["weight_map"]))
        except (OSError, json.JSONDecodeError):
            pass

    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for file_label, wmap in wmap_sources:
        for key, shard_name in sorted(wmap.items()):
            if (shard_name == JOINT_HEAD_WEIGHTS_NAME or key in jh_tensor_names) and (
                file_label,
                key,
            ) not in seen:
                seen.add((file_label, key))
                findings.append(
                    Finding(
                        file_label,
                        key,
                        "joint_head.safetensors tensor leaked into weight_map",
                    )
                )
    return findings


def _check_joint_head(
    out: Path, weight_map: dict | None = None
) -> list[Finding]:
    """Validate optional Clef `joint_head_config.json` and verbatim BF16 `joint_head.safetensors`."""
    cfg_path = out / JOINT_HEAD_CONFIG_NAME
    weights_path = out / JOINT_HEAD_WEIGHTS_NAME
    if not cfg_path.exists() and not weights_path.exists():
        return []

    findings: list[Finding] = []
    if not cfg_path.is_file():
        findings.append(
            Finding(
                JOINT_HEAD_CONFIG_NAME,
                "",
                "missing joint_head_config.json alongside joint_head.safetensors",
            )
        )
    if not weights_path.is_file():
        findings.append(
            Finding(
                JOINT_HEAD_WEIGHTS_NAME,
                "",
                "missing joint_head.safetensors alongside joint_head_config.json",
            )
        )

    parsed_dims: dict[str, int] | None = None
    if cfg_path.is_file():
        cfg_findings, parsed_dims = _parse_joint_head_config(out, cfg_path)
        findings.extend(cfg_findings)

    jh_tensor_names: set[str] = set()
    if weights_path.is_file():
        st_findings, jh_tensor_names = _validate_joint_head_safetensors(
            weights_path, parsed_dims
        )
        findings.extend(st_findings)

    findings.extend(
        _check_joint_head_weight_map_leak(out, weight_map, jh_tensor_names)
    )
    return findings
