"""The conversion drive: one source directory (or HF repo) to one output directory.

The drive composes the pieces in fixed order. It resolves the source
(local directory or lazy `huggingface_hub.snapshot_download`), gates the
architecture through the profile configuration gate, classifies the real
source keys through the manifest, resolves mixed-precision presets/rules,
optionally runs offline AWQ calibration, converts each included source
shard into its own output shard by streaming one bounded block at a time,
reconciles the measured byte totals, emits the index, copies runtime files
(injecting the MLX `quantization` block into `<out>/config.json`),
optionally bundles a DFlash2 speculator into `<out>/speculator/`, and
emits `profile.json`.

Expected failures are `DriveError` and the errors of the modules it
calls; malformed input raises nothing else.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .awq import AwqPlan, apply_awq_scale_to_bf16_payload, collect_awq_scales_mlx
from .calibration import load_calibration_data
from .classify import (
    EXCLUDED,
    EXCLUDED_PREFIX,
    QUANTIZED,
    Classification,
    UnknownKeyError,
    classify_key,
    classify_keys,
)
from .hadamard import (
    DEFAULT_BLOCK_SIZE as HADAMARD_DEFAULT_BLOCK_SIZE,
    HadamardPlan,
    build_hadamard_plan,
    neutral_norm_payload,
    rotate_columns_bf16_payload,
    rotate_rows_bf16_payload,
    rotate_vector_payload,
)
from .index import (
    PRECISION_SUFFIX,
    ConverterIdentity,
    EmittedTensor,
    ShardRecord,
    build_index,
    build_safetensors_index,
    output_name,
    precision_suffix,
)
from .layout import ShardLayout, TensorSpec, check_layout, plan_layout
from .manifest import (
    MANIFEST_PATH,
    PRESERVE_SENSITIVE_TIERS,
    Manifest,
    ManifestError,
    build_preserve_sensitive_rules,
    load as load_manifest,
    manifest_for_text_only,
    manifest_with_mtp,
    module_base_name,
    resolve_precision_plan,
    validate_against_keys,
)
from .models import Mxfp4PassthroughSpec, resolve_model_adapter, text_config_of
from .models.minicpm5 import StackedExpertSpec
from .models.mistral_large5 import (
    MXFP4_BITS,
    MXFP4_GROUP_SIZE,
    MXFP4_MODE,
    apply_fp8_qscale_rounding_bf16,
    permute_interleaved_to_neox_rows,
)
from .models.qwen3_5 import RUNTIME_FILES
from .models.qwen4 import (
    VirtualTensorSpec,
    fold_one_payload,
    iter_virtual_row_blocks,
)
from .nvfp4 import (
    FP8_SCALE_DTYPES,
    NVFP4_BLOCK_SIZE,
    Nvfp4Error,
    compute_outer_scales,
    decode_float_metadata,
    dequantize_nvfp4_to_bf16,
    resolve_nvfp4_companion_keys,
)
from .profile import build_profile, load_config
from .quantize import (
    BF16_ITEM_BYTES,
    packed_row_bytes,
    quantize_block,
    quantize_block_f32,
    quantized_specs,
)
from .reader import (
    HeaderEntry,
    SourceHeader,
    iter_payload_chunks,
    read_header,
    read_payload,
    read_payload_range,
)
from .reconcile import quantized_module_keys, reconcile
from .source_formats import (
    ENCODED_SOURCE_FORMATS,
    SourceTensorSpec,
    canonical_weight_key,
    decode_f16_to_bf16,
    decode_f32_to_bf16,
    decode_source_rows_to_bf16,
    decode_source_rows_to_f32,
    discover_companion_keys,
    resolve_source_formats,
)
from .speculator import (
    bundle_drafter as bundle_drafter_dir,
    bundle_speculator,
    resolve_speculator_source,
    validate_speculator_dir,
)
from .upload import (
    UploadError,
    default_commit_message,
    ensure_model_card,
    extract_source_license,
    redact_token,
    resolve_hf_token,
    upload_model_dir,
    validate_collection_slug,
    validate_repo_id,
)

SOURCE_INDEX_NAME = "model.safetensors.index.json"
CONSOLIDATED_INDEX_NAME = "consolidated.safetensors.index.json"
SINGLE_SHARD_NAME = "model.safetensors"
CONSOLIDATED_SHARD_NAME = "consolidated.safetensors"
INDEX_NAME = "index.json"
PROFILE_NAME = "profile.json"
CONVERTER_NAME = "genie-convert"
CONVERTER_VERSION = "0.2.0"

SUPPORTED_METHODS = ("rtn", "awq")

READ_CHUNK = 4 * 1024 * 1024
QUANTIZE_BLOCK_BYTES = 32 * 1024 * 1024
COPY_BLOCK_BYTES = 4 * 1024 * 1024


class DriveError(Exception):
    """The conversion cannot proceed from this source."""


@dataclass(frozen=True)
class Nvfp4SourceSpec:
    """Resolved NVFP4 companion scale tensor and outer scales for one weight."""

    weight_key: str
    scale_shard_path: Path
    scale_header: SourceHeader
    scale_entry: HeaderEntry
    outer_scales: tuple[float, ...]


@dataclass(frozen=True)
class ShardPlanEntry:
    """One emitted tensor and how its bytes are produced."""

    spec: TensorSpec
    source_key: str
    role: str  # "verbatim" | "promote_bf16" | "packed" | "scales" | "biases"
    bits: int | None = None


@dataclass(frozen=True)
class ShardResult:
    """What one converted shard produced."""

    source: str
    destination: Path
    real_bytes: int
    padding_bytes: int
    file_size: int
    emitted: tuple[EmittedTensor, ...]
    pad_keys: tuple[str, ...]
    source_sha256: str
    source_keys: tuple[str, ...]
    output_suffix: str = PRECISION_SUFFIX


def _looks_like_hf_repo(spec: str) -> bool:
    path = Path(spec)
    if path.is_absolute() or spec.startswith(".") or spec.startswith("~"):
        return False
    parts = path.parts
    return len(parts) == 2 and all(bool(p) for p in parts)


def resolve_source_dir(
    source_dir: Path | str, *, token: str | None = None
) -> Path:
    """Resolve a local source directory or lazy Hugging Face repo ID."""
    candidate = Path(source_dir).expanduser()
    if candidate.is_dir():
        return candidate

    if isinstance(source_dir, str) and _looks_like_hf_repo(source_dir.strip()):
        repo_id = source_dir.strip()
        try:
            hf_hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise DriveError(
                f"downloading remote source '{repo_id}' requires "
                f"'huggingface_hub' ({exc}). Install with: pip install huggingface-hub"
            ) from None
        try:
            if token is not None:
                downloaded = hf_hub.snapshot_download(repo_id=repo_id, token=token)
            else:
                downloaded = hf_hub.snapshot_download(repo_id=repo_id)
        except Exception as exc:  # noqa: BLE001
            detail = redact_token(str(exc), token)
            raise DriveError(
                f"failed to download source repository '{repo_id}': {detail}"
            ) from None
        return Path(downloaded)

    raise DriveError(f"source directory is missing: {source_dir}")


def hash_file(path: Path) -> str:
    """Hash one file's exact bytes in one sequential pass."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(READ_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_source_digests(source_dir: Path, hashes: dict[str, str]) -> dict:
    """Cross-check measured shard hashes against the source SHA256SUMS."""
    sums = source_dir / "SHA256SUMS"
    if not sums.is_file():
        return {"checked": False}
    expected: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        expected[name.strip()] = digest.strip()
    for name, measured in sorted(hashes.items()):
        declared = expected.get(name)
        if declared is None:
            raise DriveError(f"{name} is not recorded in SHA256SUMS")
        if declared != measured:
            raise DriveError(
                f"{name} hashes to {measured}, but SHA256SUMS declares {declared}"
            )
    return {"checked": True, "files": len(hashes)}


def resolve_nvfp4_sources(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    quantized_keys: Sequence[str],
) -> dict[str, Nvfp4SourceSpec]:
    """Resolve NVFP4 companion scale and outer-scale metadata for any `U8` quantized weight."""
    resolved: dict[str, Nvfp4SourceSpec] = {}
    all_keys = set(weight_map)

    for key in quantized_keys:
        shard_name = weight_map[key]
        entry = headers[shard_name].entry(key)
        if entry.dtype != "U8":
            continue
        if len(entry.shape) not in (2, 3):
            raise Nvfp4Error(
                f"NVFP4 weight '{key}' must be 2D or 3D, got shape {list(entry.shape)}"
            )
        companions = resolve_nvfp4_companion_keys(key, all_keys)

        scale_shard = weight_map[companions.scale_key]
        scale_header = headers[scale_shard]
        scale_entry = scale_header.entry(companions.scale_key)
        if scale_entry.dtype not in FP8_SCALE_DTYPES:
            raise Nvfp4Error(
                f"NVFP4 scale tensor '{companions.scale_key}' has dtype "
                f"'{scale_entry.dtype}', expected one of {FP8_SCALE_DTYPES}"
            )

        in_features = entry.shape[-1] * 2
        if in_features % NVFP4_BLOCK_SIZE != 0:
            raise Nvfp4Error(
                f"NVFP4 weight '{key}' unpacked input dimension {in_features} "
                f"is not divisible by {NVFP4_BLOCK_SIZE}"
            )
        expected_scale_shape = (*entry.shape[:-1], in_features // NVFP4_BLOCK_SIZE)
        if scale_entry.shape != expected_scale_shape:
            raise Nvfp4Error(
                f"NVFP4 scale tensor '{companions.scale_key}' has shape "
                f"{list(scale_entry.shape)}, expected {list(expected_scale_shape)}"
            )

        num_slices = entry.shape[0] if len(entry.shape) == 3 else 1

        def _read_meta(meta_key: str) -> tuple[float, ...]:
            m_shard = weight_map[meta_key]
            m_header = headers[m_shard]
            m_entry = m_header.entry(meta_key)
            raw = read_payload(source_dir / m_shard, m_header, m_entry)
            return decode_float_metadata(raw, m_entry.dtype, meta_key)

        if companions.scale_2_key is not None:
            s2_vals = _read_meta(companions.scale_2_key)
            outer_scales = compute_outer_scales(
                num_slices=num_slices, weight_scale_2=s2_vals
            )
        else:
            assert companions.amax_key is not None
            amax_vals = _read_meta(companions.amax_key)
            denom_vals = (
                _read_meta(companions.denom_key)
                if companions.denom_key is not None
                else None
            )
            outer_scales = compute_outer_scales(
                num_slices=num_slices,
                amax=amax_vals,
                outer_scale_denominator=denom_vals,
            )

        resolved[key] = Nvfp4SourceSpec(
            weight_key=key,
            scale_shard_path=source_dir / scale_shard,
            scale_header=scale_header,
            scale_entry=scale_entry,
            outer_scales=outer_scales,
        )
    return resolved


def plan_shard(
    header: SourceHeader,
    shard_keys: tuple[str, ...],
    classification: Classification,
    manifest: Manifest,
    *,
    bits_by_key: dict[str, int] | None = None,
    group_size: int | None = None,
    nvfp4_sources: dict[str, Nvfp4SourceSpec] | None = None,
    source_specs: dict[str, SourceTensorSpec] | None = None,
    bf16_promoted_keys: set[str] | frozenset[str] | None = None,
    stacked_experts: dict[str, StackedExpertSpec] | None = None,
    virtual_tensors: dict[str, VirtualTensorSpec] | None = None,
    mxfp4_passthrough: dict[str, Mxfp4PassthroughSpec] | None = None,
) -> tuple[tuple[ShardPlanEntry, ...], tuple[EmittedTensor, ...]]:
    """Derive the ordered emit plan and the emitted-tensor records."""
    quantized = set(classification.quantized)
    preserved = set(classification.preserved)
    excluded = set(classification.excluded)
    resolved_group_size = (
        manifest.group_size if group_size is None else group_size
    )

    header_keys = {entry.name for entry in header.entries}
    owned = set(shard_keys)
    stacked_keys = set(stacked_experts) if stacked_experts is not None else set()
    virtual_keys = set(virtual_tensors) if virtual_tensors is not None else set()
    mxfp4_keys = set(mxfp4_passthrough) if mxfp4_passthrough is not None else set()
    missing = sorted(owned - header_keys - stacked_keys - virtual_keys - mxfp4_keys)
    if missing:
        raise DriveError(
            f"key '{missing[0]}' is owned by this shard but absent from its header"
        )
    if stacked_experts is None and virtual_tensors is None and mxfp4_passthrough is None:
        extra = sorted(header_keys - owned)
        if extra:
            raise DriveError(
                f"header key '{extra[0]}' is not in the source index weight_map"
            )

    plan: list[ShardPlanEntry] = []
    emitted: list[EmittedTensor] = []
    for key in sorted(shard_keys):
        if mxfp4_passthrough is not None and key in mxfp4_passthrough:
            if key in excluded:
                continue
            mp = mxfp4_passthrough[key]
            w_spec = TensorSpec(
                name=mp.weight_key,
                dtype="U32",
                shape=mp.shape_u32,
                nbytes=mp.weight_nbytes,
            )
            s_spec = TensorSpec(
                name=mp.scales_key,
                dtype="U8",
                shape=mp.scales_shape,
                nbytes=mp.scales_nbytes,
            )
            plan.append(ShardPlanEntry(w_spec, key, "mxfp4_weight", bits=MXFP4_BITS))
            emitted.append(
                EmittedTensor(name=w_spec.name, nbytes=w_spec.nbytes, source_key=key)
            )
            plan.append(ShardPlanEntry(s_spec, key, "mxfp4_scales"))
            emitted.append(
                EmittedTensor(name=s_spec.name, nbytes=s_spec.nbytes, source_key=key)
            )
            continue
        if virtual_tensors is not None and key in virtual_tensors:
            vt = virtual_tensors[key]
            entry_dtype = vt.dtype
            entry_shape = vt.shape
            entry_nbytes = vt.nbytes
        elif stacked_experts is not None and key in stacked_experts:
            st = stacked_experts[key]
            entry_dtype = st.dtype
            entry_shape = st.shape
            entry_nbytes = st.nbytes
        else:
            entry = header.entry(key)
            entry_dtype = entry.dtype
            entry_shape = entry.shape
            entry_nbytes = entry.nbytes
        if key in excluded:
            continue
        if key in quantized:
            key_bits = (
                bits_by_key[key]
                if bits_by_key is not None and key in bits_by_key
                else manifest.bits
            )
            src_spec = source_specs.get(key) if source_specs is not None else None
            src_fmt = src_spec.format if src_spec is not None else None
            if src_fmt is None and (
                (stacked_experts is not None and key in stacked_experts)
                or (virtual_tensors is not None and key in virtual_tensors)
            ):
                if entry_dtype == "F32":
                    src_fmt = "f32"
                elif entry_dtype == "F16":
                    src_fmt = "f16"
                else:
                    src_fmt = "bf16"
            is_nvfp4 = (
                nvfp4_sources is not None and key in nvfp4_sources
            ) or src_fmt == "nvfp4"
            specs = quantized_specs(
                key,
                entry_dtype,
                entry_shape,
                group_size=resolved_group_size,
                bits=key_bits,
                is_nvfp4=is_nvfp4,
                source_format=src_fmt,
            )
            weight_key, scales_key, biases_key = quantized_module_keys(key)
            for spec in specs:
                if spec.name == weight_key:
                    role = "packed"
                elif spec.name == scales_key:
                    role = "scales"
                elif spec.name == biases_key:
                    role = "biases"
                else:
                    raise DriveError(
                        f"quantized module '{key}' produced the unexpected "
                        f"emitted name '{spec.name}'"
                    )
                plan.append(
                    ShardPlanEntry(
                        spec,
                        key,
                        role,
                        bits=key_bits if role == "packed" else None,
                    )
                )
                emitted.append(
                    EmittedTensor(name=spec.name, nbytes=spec.nbytes, source_key=key)
                )
        elif key in preserved:
            src_spec = source_specs.get(key) if source_specs is not None else None
            needs_promote = (
                src_spec is not None and src_spec.format in ENCODED_SOURCE_FORMATS
            ) or (
                bf16_promoted_keys is not None
                and key in bf16_promoted_keys
                and (
                    (src_spec is not None and src_spec.format != "bf16")
                    or (stacked_experts is not None and key in stacked_experts and entry_dtype != "BF16")
                    or (virtual_tensors is not None and key in virtual_tensors and entry_dtype != "BF16")
                )
            )
            if needs_promote:
                out_name = canonical_weight_key(key)
                out_shape = src_spec.unpacked_shape if src_spec is not None else entry_shape
                total_elems = 1
                for dim in out_shape:
                    total_elems *= dim
                out_nbytes = total_elems * BF16_ITEM_BYTES
                spec = TensorSpec(
                    name=out_name,
                    dtype="BF16",
                    shape=out_shape,
                    nbytes=out_nbytes,
                )
                plan.append(ShardPlanEntry(spec, key, "promote_bf16"))
                emitted.append(
                    EmittedTensor(name=out_name, nbytes=out_nbytes, source_key=key)
                )
            else:
                spec = TensorSpec(
                    name=key, dtype=entry_dtype, shape=entry_shape, nbytes=entry_nbytes
                )
                plan.append(ShardPlanEntry(spec, key, "verbatim"))
                emitted.append(
                    EmittedTensor(name=key, nbytes=entry_nbytes, source_key=key)
                )
        else:
            raise DriveError(f"key '{key}' belongs to no class")
    return tuple(plan), tuple(emitted)


def _block_rows(in_features: int, block_bytes: int) -> int:
    row_bytes = in_features * BF16_ITEM_BYTES
    return max(1, block_bytes // row_bytes)


def _place(out, offset: int, payload: bytes) -> int:
    out.seek(offset)
    out.write(payload)
    return len(payload)


def _region_block(
    payload: bytes, rows: int, row_bytes: int, key: str, name: str
) -> bytes:
    expected = rows * row_bytes
    if len(payload) != expected:
        raise DriveError(
            f"'{key}' produced {len(payload)} bytes for {rows} rows, but its "
            f"planned region '{name}' holds {expected}"
        )
    return payload


def _copy_payload(
    source_path: Path,
    header: SourceHeader,
    source_entry,
    out,
    offset: int,
    chunk_bytes: int,
    region_name: str,
) -> int:
    copied = 0
    for chunk in iter_payload_chunks(
        source_path, header, source_entry, chunk_bytes=chunk_bytes
    ):
        copied += _place(out, offset + copied, chunk)
    if copied != source_entry.nbytes:
        raise DriveError(
            f"'{source_entry.name}' copied {copied} bytes into region "
            f"'{region_name}', which the layout holds {source_entry.nbytes}"
        )
    return copied


def _write_rotated_verbatim_2d(
    source_path: Path,
    header: SourceHeader,
    source_entry,
    out,
    offset: int,
    *,
    hadamard_plan: HadamardPlan,
    op: str,
    block_bytes: int,
    quantize_backend: str = "auto",
) -> int:
    """Stream-rotate a 2D preserved BF16 tensor under an active HadamardPlan."""
    if source_entry.dtype != "BF16" or len(source_entry.shape) != 2:
        raise DriveError(
            f"'{source_entry.name}' cannot be 2D Hadamard-rotated with dtype "
            f"'{source_entry.dtype}' and shape {list(source_entry.shape)}"
        )
    out_features, in_features = source_entry.shape
    row_bytes = in_features * BF16_ITEM_BYTES
    step = _block_rows(in_features, block_bytes)
    if op == "row_rotate":
        b = hadamard_plan.block_size
        step = max(b, (step // b) * b)

    pre_scales = (
        hadamard_plan.norm_gammas.get(source_entry.name)
        if op == "col_rotate"
        else None
    )
    written = 0
    for start in range(0, out_features, step):
        rows = min(step, out_features - start)
        block = read_payload_range(
            source_path, header, source_entry, start * row_bytes, rows * row_bytes
        )
        if op == "col_rotate":
            transformed = rotate_columns_bf16_payload(
                block,
                (rows, in_features),
                block_size=hadamard_plan.block_size,
                signs=hadamard_plan.signs,
                pre_scales=pre_scales,
                backend=quantize_backend,
            )
        else:
            transformed = rotate_rows_bf16_payload(
                block,
                (rows, in_features),
                block_size=hadamard_plan.block_size,
                signs=hadamard_plan.signs,
                row_offset=start,
                backend=quantize_backend,
            )
        written += _place(out, offset + start * row_bytes, transformed)
    if written != source_entry.nbytes:
        raise DriveError(
            f"'{source_entry.name}' wrote {written} rotated bytes against "
            f"planned size {source_entry.nbytes}"
        )
    return written


def _write_nvfp4_quantized_module(
    source_path: Path,
    header: SourceHeader,
    source_entry,
    nvfp4_source: Nvfp4SourceSpec,
    layout: ShardLayout,
    packed_entry,
    scales_entry,
    biases_entry,
    out,
    *,
    group_size: int,
    bits: int,
    block_bytes: int,
    quantize_backend: str = "auto",
) -> int:
    """Dequantize a 2D or 3D NVFP4 source tensor and affine-quantize it in bounded blocks."""
    if len(source_entry.shape) == 2:
        num_slices = 1
        out_features, in_packed = source_entry.shape
    elif len(source_entry.shape) == 3:
        num_slices, out_features, in_packed = source_entry.shape
    else:
        raise DriveError(
            f"'{source_entry.name}': NVFP4 tensor must be 2D or 3D, "
            f"got shape {list(source_entry.shape)}"
        )

    in_features = in_packed * 2
    scale_cols = in_features // NVFP4_BLOCK_SIZE
    p_row_bytes = packed_row_bytes(in_features, bits)
    aux_row_bytes = (in_features // group_size) * BF16_ITEM_BYTES
    step = _block_rows(in_features, block_bytes)

    packed_start = layout.absolute_start(packed_entry)
    scales_start = layout.absolute_start(scales_entry)
    biases_start = layout.absolute_start(biases_entry)

    nvfp4_backend = "stdlib" if quantize_backend == "stdlib" else "auto"

    fed = 0
    for s_idx in range(num_slices):
        slice_row_offset = s_idx * out_features
        outer_scale = nvfp4_source.outer_scales[s_idx]
        for start in range(0, out_features, step):
            rows = min(step, out_features - start)
            global_row = slice_row_offset + start
            raw_packed = read_payload_range(
                source_path,
                header,
                source_entry,
                global_row * in_packed,
                rows * in_packed,
            )
            raw_scales = read_payload_range(
                nvfp4_source.scale_shard_path,
                nvfp4_source.scale_header,
                nvfp4_source.scale_entry,
                global_row * scale_cols,
                rows * scale_cols,
            )
            bf16_block = dequantize_nvfp4_to_bf16(
                raw_packed,
                raw_scales,
                (rows, in_packed),
                outer_scale=outer_scale,
                backend=nvfp4_backend,
            )
            del raw_packed, raw_scales
            if quantize_backend == "auto":
                packed, scales, biases = quantize_block(
                    bf16_block, (rows, in_features), group_size=group_size, bits=bits
                )
            else:
                packed, scales, biases = quantize_block(
                    bf16_block,
                    (rows, in_features),
                    group_size=group_size,
                    bits=bits,
                    backend=quantize_backend,
                )
            del bf16_block
            fed += _place(
                out,
                packed_start + global_row * p_row_bytes,
                _region_block(
                    packed, rows, p_row_bytes, source_entry.name, packed_entry.name
                ),
            )
            fed += _place(
                out,
                scales_start + global_row * aux_row_bytes,
                _region_block(
                    scales, rows, aux_row_bytes, source_entry.name, scales_entry.name
                ),
            )
            fed += _place(
                out,
                biases_start + global_row * aux_row_bytes,
                _region_block(
                    biases, rows, aux_row_bytes, source_entry.name, biases_entry.name
                ),
            )

    if fed != packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes:
        raise DriveError(
            f"'{source_entry.name}' filled {fed} bytes into three regions "
            f"holding {packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes}"
        )
    return fed


def _write_promoted_bf16_tensor(
    source_path: Path,
    header: SourceHeader,
    source_entry,
    source_spec: SourceTensorSpec,
    out,
    offset: int,
    expected_nbytes: int,
    *,
    block_bytes: int,
    hadamard_plan: HadamardPlan | None = None,
    quantize_backend: str = "auto",
) -> int:
    """Decode any FP8/NVFP4/MXFP4/MXFP8/F16/F32 weight to real `BF16` in bounded blocks."""
    if len(source_spec.unpacked_shape) == 3:
        num_slices, out_features, in_features = source_spec.unpacked_shape
    elif len(source_spec.unpacked_shape) == 2:
        num_slices = 1
        out_features, in_features = source_spec.unpacked_shape
    else:
        raise DriveError(
            f"'{source_entry.name}': cannot promote shape "
            f"{list(source_spec.unpacked_shape)} to BF16"
        )

    row_bytes = in_features * BF16_ITEM_BYTES
    step = _block_rows(in_features, block_bytes)
    hadamard_op = (
        hadamard_plan.transforms.get(source_entry.name)
        if hadamard_plan is not None
        else None
    )
    if hadamard_op == "row_rotate":
        b = hadamard_plan.block_size
        step = max(b, (step // b) * b)
    decode_backend = "stdlib" if quantize_backend == "stdlib" else "auto"

    written = 0
    for s_idx in range(num_slices):
        slice_row_offset = s_idx * out_features
        for start in range(0, out_features, step):
            rows = min(step, out_features - start)
            global_row = slice_row_offset + start
            bf16_block = decode_source_rows_to_bf16(
                source_path,
                header,
                source_entry,
                source_spec,
                s_idx,
                start,
                rows,
                backend=decode_backend,
            )
            if hadamard_op == "col_rotate":
                bf16_block = rotate_columns_bf16_payload(
                    bf16_block,
                    (rows, in_features),
                    block_size=hadamard_plan.block_size,
                    signs=hadamard_plan.signs,
                    pre_scales=hadamard_plan.norm_gammas.get(source_entry.name),
                    backend=quantize_backend,
                )
            elif hadamard_op == "row_rotate":
                bf16_block = rotate_rows_bf16_payload(
                    bf16_block,
                    (rows, in_features),
                    block_size=hadamard_plan.block_size,
                    signs=hadamard_plan.signs,
                    row_offset=start,
                    backend=quantize_backend,
                )
            written += _place(out, offset + global_row * row_bytes, bf16_block)
            del bf16_block

    if written != expected_nbytes:
        raise DriveError(
            f"'{source_entry.name}' wrote {written} BF16 bytes against "
            f"planned size {expected_nbytes}"
        )
    return written


def _write_decoded_quantized_module(
    source_path: Path,
    header: SourceHeader,
    source_entry,
    source_spec: SourceTensorSpec,
    layout: ShardLayout,
    packed_entry,
    scales_entry,
    biases_entry,
    out,
    *,
    group_size: int,
    bits: int,
    block_bytes: int,
    pre_scales: Sequence[float] | None = None,
    hadamard_plan: HadamardPlan | None = None,
    quantize_backend: str = "auto",
) -> int:
    """Decode any F16/F32/FP8/NVFP4/MXFP4/MXFP8 source tensor and affine-quantize in bounded blocks."""
    if len(source_spec.unpacked_shape) == 3:
        num_slices, out_features, in_features = source_spec.unpacked_shape
    elif len(source_spec.unpacked_shape) == 2:
        num_slices = 1
        out_features, in_features = source_spec.unpacked_shape
    else:
        raise DriveError(
            f"'{source_entry.name}': source tensor must be 2D or 3D, "
            f"got shape {list(source_spec.unpacked_shape)}"
        )

    p_row_bytes = packed_row_bytes(in_features, bits)
    aux_row_bytes = (in_features // group_size) * BF16_ITEM_BYTES
    step = _block_rows(in_features, block_bytes)

    hadamard_op = (
        hadamard_plan.transforms.get(source_entry.name)
        if hadamard_plan is not None
        else None
    )
    if hadamard_op == "row_rotate":
        b = hadamard_plan.block_size
        step = max(b, (step // b) * b)

    packed_start = layout.absolute_start(packed_entry)
    scales_start = layout.absolute_start(scales_entry)
    biases_start = layout.absolute_start(biases_entry)
    decode_backend = "stdlib" if quantize_backend == "stdlib" else "auto"

    fed = 0
    for s_idx in range(num_slices):
        slice_row_offset = s_idx * out_features
        for start in range(0, out_features, step):
            rows = min(step, out_features - start)
            global_row = slice_row_offset + start
            f32_block = decode_source_rows_to_f32(
                source_path,
                header,
                source_entry,
                source_spec,
                s_idx,
                start,
                rows,
                backend=decode_backend,
            )
            if hadamard_op in ("col_rotate", "row_rotate"):
                bf16_block = decode_f32_to_bf16(f32_block, backend=decode_backend)
                del f32_block
                if hadamard_op == "col_rotate":
                    bf16_block = rotate_columns_bf16_payload(
                        bf16_block,
                        (rows, in_features),
                        block_size=hadamard_plan.block_size,
                        signs=hadamard_plan.signs,
                        pre_scales=hadamard_plan.norm_gammas.get(source_entry.name),
                        backend=quantize_backend,
                    )
                else:
                    bf16_block = rotate_rows_bf16_payload(
                        bf16_block,
                        (rows, in_features),
                        block_size=hadamard_plan.block_size,
                        signs=hadamard_plan.signs,
                        row_offset=start,
                        backend=quantize_backend,
                    )
                packed, scales, biases = quantize_block(
                    bf16_block,
                    (rows, in_features),
                    group_size=group_size,
                    bits=bits,
                    pre_scales=pre_scales,
                    backend=quantize_backend,
                )
                del bf16_block
            else:
                packed, scales, biases = quantize_block_f32(
                    f32_block,
                    (rows, in_features),
                    group_size=group_size,
                    bits=bits,
                    pre_scales=pre_scales,
                    backend=quantize_backend,
                )
                del f32_block

            fed += _place(
                out,
                packed_start + global_row * p_row_bytes,
                _region_block(
                    packed, rows, p_row_bytes, source_entry.name, packed_entry.name
                ),
            )
            fed += _place(
                out,
                scales_start + global_row * aux_row_bytes,
                _region_block(
                    scales, rows, aux_row_bytes, source_entry.name, scales_entry.name
                ),
            )
            fed += _place(
                out,
                biases_start + global_row * aux_row_bytes,
                _region_block(
                    biases, rows, aux_row_bytes, source_entry.name, biases_entry.name
                ),
            )

    if fed != packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes:
        raise DriveError(
            f"'{source_entry.name}' filled {fed} bytes into three regions "
            f"holding {packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes}"
        )
    return fed


def _write_quantized_module(
    source_path: Path,
    header: SourceHeader,
    source_entry,
    layout: ShardLayout,
    packed_entry,
    scales_entry,
    biases_entry,
    out,
    *,
    group_size: int,
    bits: int,
    block_bytes: int,
    pre_scales: Sequence[float] | None = None,
    hadamard_plan: HadamardPlan | None = None,
    nvfp4_source: Nvfp4SourceSpec | None = None,
    source_spec: SourceTensorSpec | None = None,
    quantize_backend: str = "auto",
) -> int:
    """Quantize one module into its three planned regions, a block at a time."""
    if source_spec is not None and source_spec.format != "bf16":
        return _write_decoded_quantized_module(
            source_path,
            header,
            source_entry,
            source_spec,
            layout,
            packed_entry,
            scales_entry,
            biases_entry,
            out,
            group_size=group_size,
            bits=bits,
            block_bytes=block_bytes,
            pre_scales=pre_scales,
            hadamard_plan=hadamard_plan,
            quantize_backend=quantize_backend,
        )
    if nvfp4_source is not None:
        return _write_nvfp4_quantized_module(
            source_path,
            header,
            source_entry,
            nvfp4_source,
            layout,
            packed_entry,
            scales_entry,
            biases_entry,
            out,
            group_size=group_size,
            bits=bits,
            block_bytes=block_bytes,
            quantize_backend=quantize_backend,
        )

    if len(source_entry.shape) == 3:
        num_slices, out_dim, in_features = source_entry.shape
        out_features = num_slices * out_dim
    else:
        out_features, in_features = source_entry.shape
    row_bytes = in_features * BF16_ITEM_BYTES
    p_row_bytes = packed_row_bytes(in_features, bits)
    aux_row_bytes = (in_features // group_size) * BF16_ITEM_BYTES
    step = _block_rows(in_features, block_bytes)

    hadamard_op = (
        hadamard_plan.transforms.get(source_entry.name)
        if hadamard_plan is not None
        else None
    )
    if hadamard_op == "row_rotate":
        b = hadamard_plan.block_size
        step = max(b, (step // b) * b)

    packed_start = layout.absolute_start(packed_entry)
    scales_start = layout.absolute_start(scales_entry)
    biases_start = layout.absolute_start(biases_entry)

    fed = 0
    for start in range(0, out_features, step):
        rows = min(step, out_features - start)
        block = read_payload_range(
            source_path, header, source_entry, start * row_bytes, rows * row_bytes
        )
        if hadamard_op == "col_rotate":
            block = rotate_columns_bf16_payload(
                block,
                (rows, in_features),
                block_size=hadamard_plan.block_size,
                signs=hadamard_plan.signs,
                pre_scales=hadamard_plan.norm_gammas.get(source_entry.name),
                backend=quantize_backend,
            )
        elif hadamard_op == "row_rotate":
            block = rotate_rows_bf16_payload(
                block,
                (rows, in_features),
                block_size=hadamard_plan.block_size,
                signs=hadamard_plan.signs,
                row_offset=start,
                backend=quantize_backend,
            )
        # Keep the 4-argument call signature intact when no AWQ pre_scales or
        # explicit backend override is active, preserving mock compatibility.
        if pre_scales is None and quantize_backend == "auto":
            packed, scales, biases = quantize_block(
                block, (rows, in_features), group_size=group_size, bits=bits
            )
        else:
            packed, scales, biases = quantize_block(
                block,
                (rows, in_features),
                group_size=group_size,
                bits=bits,
                pre_scales=pre_scales,
                backend=quantize_backend,
            )
        del block
        fed += _place(
            out,
            packed_start + start * p_row_bytes,
            _region_block(
                packed, rows, p_row_bytes, source_entry.name, packed_entry.name
            ),
        )
        fed += _place(
            out,
            scales_start + start * aux_row_bytes,
            _region_block(
                scales, rows, aux_row_bytes, source_entry.name, scales_entry.name
            ),
        )
        fed += _place(
            out,
            biases_start + start * aux_row_bytes,
            _region_block(
                biases, rows, aux_row_bytes, source_entry.name, biases_entry.name
            ),
        )

    if fed != packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes:
        raise DriveError(
            f"'{source_entry.name}' filled {fed} bytes into three regions "
            f"holding {packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes}"
        )
    return fed


def _write_stacked_quantized_module(
    stacked: StackedExpertSpec,
    layout: ShardLayout,
    packed_entry,
    scales_entry,
    biases_entry,
    out,
    *,
    group_size: int,
    bits: int,
    quantize_backend: str = "auto",
) -> int:
    """Stream-stack unstacked 2D experts one at a time directly into 3D quantized regions."""
    _, out_features, in_features = stacked.shape
    p_row_bytes = packed_row_bytes(in_features, bits)
    aux_row_bytes = (in_features // group_size) * BF16_ITEM_BYTES

    packed_start = layout.absolute_start(packed_entry)
    scales_start = layout.absolute_start(scales_entry)
    biases_start = layout.absolute_start(biases_entry)

    fed = 0
    for eid, (exp_path, exp_header, exp_entry) in enumerate(stacked.sources):
        global_row = eid * out_features
        raw = read_payload(exp_path, exp_header, exp_entry)
        if stacked.dtype == "F32":
            packed, scales, biases = quantize_block_f32(
                raw,
                (out_features, in_features),
                group_size=group_size,
                bits=bits,
                backend=quantize_backend,
            )
        else:
            if quantize_backend == "auto":
                packed, scales, biases = quantize_block(
                    raw, (out_features, in_features), group_size=group_size, bits=bits
                )
            else:
                packed, scales, biases = quantize_block(
                    raw,
                    (out_features, in_features),
                    group_size=group_size,
                    bits=bits,
                    backend=quantize_backend,
                )
        del raw
        fed += _place(
            out,
            packed_start + global_row * p_row_bytes,
            _region_block(
                packed, out_features, p_row_bytes, stacked.stacked_key, packed_entry.name
            ),
        )
        fed += _place(
            out,
            scales_start + global_row * aux_row_bytes,
            _region_block(
                scales, out_features, aux_row_bytes, stacked.stacked_key, scales_entry.name
            ),
        )
        fed += _place(
            out,
            biases_start + global_row * aux_row_bytes,
            _region_block(
                biases, out_features, aux_row_bytes, stacked.stacked_key, biases_entry.name
            ),
        )

    expected = packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes
    if fed != expected:
        raise DriveError(
            f"'{stacked.stacked_key}' filled {fed} bytes into three regions "
            f"holding {expected}"
        )
    return fed


def _write_stacked_verbatim_module(
    stacked: StackedExpertSpec,
    out,
    offset: int,
    expected_nbytes: int,
    *,
    promote_bf16: bool,
    quantize_backend: str = "auto",
) -> int:
    """Stream-stack unstacked 2D experts one at a time into a 3D dense tensor."""
    written = 0
    decode_backend = "stdlib" if quantize_backend == "stdlib" else "auto"
    for exp_path, exp_header, exp_entry in stacked.sources:
        raw = read_payload(exp_path, exp_header, exp_entry)
        if promote_bf16 and stacked.dtype == "F32":
            raw = decode_f32_to_bf16(raw, backend=decode_backend)
        written += _place(out, offset + written, raw)
        del raw
    if written != expected_nbytes:
        raise DriveError(
            f"'{stacked.stacked_key}' wrote {written} bytes against planned size {expected_nbytes}"
        )
    return written


def _apply_virtual_qscale_if_present(
    vspec: VirtualTensorSpec,
    global_row: int,
    rows: int,
    block: bytes,
    in_features: int,
) -> bytes:
    """Apply per-segment `qscale_weight` FP8 rounding to `block` where present."""
    if vspec.dtype != "BF16":
        return block
    if vspec.qscale_segments:
        qsegs = vspec.qscale_segments
    elif vspec.qscale_segment is not None:
        qsegs = (vspec.qscale_segment,)
    else:
        return block
    if not any(q is not None for q in qsegs):
        return block

    row_bytes = in_features * BF16_ITEM_BYTES
    out = bytearray(block)
    block_offset = 0
    remaining = rows
    cursor = global_row
    seg_base = 0
    for seg, qseg in zip(vspec.segments, qsegs):
        seg_end = seg_base + seg.row_count
        if cursor < seg_end and remaining > 0:
            local_start = max(0, cursor - seg_base)
            take = min(remaining, seg.row_count - local_start)
            if qseg is not None:
                qscale_bytes = read_payload_range(
                    qseg.shard_path,
                    qseg.header,
                    qseg.entry,
                    qseg.byte_offset + local_start * qseg.row_bytes,
                    take * qseg.row_bytes,
                )
                slice_start = block_offset * row_bytes
                slice_end = (block_offset + take) * row_bytes
                out[slice_start:slice_end] = apply_fp8_qscale_rounding_bf16(
                    out[slice_start:slice_end], qscale_bytes, (take, in_features)
                )
            block_offset += take
            cursor += take
            remaining -= take
        seg_base = seg_end
    return bytes(out)


def _write_mxfp4_passthrough_module(
    spec: Mxfp4PassthroughSpec,
    layout: ShardLayout,
    weight_entry,
    scales_entry,
    out,
    *,
    copy_bytes: int,
) -> int:
    """Stream native OCP MXFP4 nibbles and UE8M0 scales losslessly without dequantization."""
    w_offset = layout.absolute_start(weight_entry)
    s_offset = layout.absolute_start(scales_entry)

    w_written = 0
    for seg in spec.weight_segments:
        for chunk in iter_payload_chunks(
            seg.shard_path, seg.header, seg.entry, chunk_bytes=copy_bytes
        ):
            w_written += _place(out, w_offset + w_written, chunk)
    if w_written != weight_entry.nbytes:
        raise DriveError(
            f"'{spec.weight_key}' wrote {w_written} MXFP4 nibble bytes against "
            f"planned size {weight_entry.nbytes}"
        )

    s_written = 0
    for seg in spec.scale_segments:
        for chunk in iter_payload_chunks(
            seg.shard_path, seg.header, seg.entry, chunk_bytes=copy_bytes
        ):
            if 0xFF in chunk:
                raise DriveError(
                    f"'{spec.scales_key}' contains forbidden MXFP4 UE8M0 NaN byte 0xFF"
                )
            s_written += _place(out, s_offset + s_written, chunk)
    if s_written != scales_entry.nbytes:
        raise DriveError(
            f"'{spec.scales_key}' wrote {s_written} MXFP4 scale bytes against "
            f"planned size {scales_entry.nbytes}"
        )
    return w_written + s_written


def _write_virtual_quantized_module(
    vspec: VirtualTensorSpec,
    layout: ShardLayout,
    packed_entry,
    scales_entry,
    biases_entry,
    out,
    *,
    group_size: int,
    bits: int,
    block_bytes: int,
    quantize_backend: str = "auto",
    pre_scales: Sequence[float] | None = None,
) -> int:
    """Stream-quantize a virtual multi-segment tensor (PLE head, split MoE, merged HC)."""
    if len(vspec.shape) not in (2, 3):
        raise DriveError(
            f"'{vspec.name}': virtual quantized tensor must be 2D or 3D, "
            f"got shape {list(vspec.shape)}"
        )
    in_features = vspec.shape[-1]
    p_row_bytes = packed_row_bytes(in_features, bits)
    aux_row_bytes = (in_features // group_size) * BF16_ITEM_BYTES
    step = _block_rows(in_features, block_bytes)

    packed_start = layout.absolute_start(packed_entry)
    scales_start = layout.absolute_start(scales_entry)
    biases_start = layout.absolute_start(biases_entry)

    fed = 0
    for global_row, rows, block in iter_virtual_row_blocks(vspec, step_rows=step):
        block = _apply_virtual_qscale_if_present(
            vspec, global_row, rows, block, in_features
        )
        if vspec.dtype == "F32":
            packed, scales, biases = quantize_block_f32(
                block,
                (rows, in_features),
                group_size=group_size,
                bits=bits,
                pre_scales=pre_scales,
                backend=quantize_backend,
            )
        elif vspec.dtype == "F16":
            import struct as _struct

            vals = _struct.unpack(f"<{rows * in_features}e", block)
            f32_block = _struct.pack(f"<{rows * in_features}f", *vals)
            packed, scales, biases = quantize_block_f32(
                f32_block,
                (rows, in_features),
                group_size=group_size,
                bits=bits,
                pre_scales=pre_scales,
                backend=quantize_backend,
            )
        else:
            if quantize_backend == "auto" and pre_scales is None:
                packed, scales, biases = quantize_block(
                    block, (rows, in_features), group_size=group_size, bits=bits
                )
            else:
                packed, scales, biases = quantize_block(
                    block,
                    (rows, in_features),
                    group_size=group_size,
                    bits=bits,
                    pre_scales=pre_scales,
                    backend=quantize_backend,
                )
        del block
        fed += _place(
            out,
            packed_start + global_row * p_row_bytes,
            _region_block(packed, rows, p_row_bytes, vspec.name, packed_entry.name),
        )
        fed += _place(
            out,
            scales_start + global_row * aux_row_bytes,
            _region_block(scales, rows, aux_row_bytes, vspec.name, scales_entry.name),
        )
        fed += _place(
            out,
            biases_start + global_row * aux_row_bytes,
            _region_block(biases, rows, aux_row_bytes, vspec.name, biases_entry.name),
        )

    expected = packed_entry.nbytes + scales_entry.nbytes + biases_entry.nbytes
    if fed != expected:
        raise DriveError(
            f"'{vspec.name}' filled {fed} bytes into three regions holding {expected}"
        )
    return fed


def _write_virtual_verbatim_module(
    vspec: VirtualTensorSpec,
    out,
    offset: int,
    expected_nbytes: int,
    *,
    promote_bf16: bool,
    block_bytes: int,
    copy_bytes: int,
    quantize_backend: str = "auto",
    awq_scales: Sequence[float] | None = None,
    awq_norm_offset: float = 0.0,
) -> int:
    """Stream-write a preserved virtual tensor (with optional +1.0 norm fold, AWQ fold, or BF16 cast)."""
    decode_backend = "stdlib" if quantize_backend == "stdlib" else "auto"
    if vspec.fold_norm_plus_one or awq_scales is not None:
        raw = bytearray()
        for seg in vspec.segments:
            raw.extend(
                read_payload_range(
                    seg.shard_path,
                    seg.header,
                    seg.entry,
                    seg.byte_offset,
                    seg.row_count * seg.row_bytes,
                )
            )
        payload = fold_one_payload(raw, vspec.dtype) if vspec.fold_norm_plus_one else bytes(raw)
        if promote_bf16 and vspec.dtype in ("F32", "F16"):
            if vspec.dtype == "F16":
                payload = decode_f16_to_bf16(payload, backend=decode_backend)
            else:
                payload = decode_f32_to_bf16(payload, backend=decode_backend)
        if awq_scales is not None:
            if not (vspec.dtype == "BF16" or (promote_bf16 and vspec.dtype == "F32")):
                raise DriveError(
                    f"'{vspec.name}': AWQ norm fold requires a BF16 payload, "
                    f"got dtype {vspec.dtype} (promote_bf16={promote_bf16})"
                )
            # When `+1.0` was already folded above, the norm is now one-centered (`offset = 0.0`).
            eff_offset = 0.0 if vspec.fold_norm_plus_one else awq_norm_offset
            payload = apply_awq_scale_to_bf16_payload(
                payload,
                awq_scales,
                inverse=True,
                norm_offset=eff_offset,
            )
        written = _place(out, offset, payload)
        if written != expected_nbytes:
            raise DriveError(
                f"'{vspec.name}' wrote {written} folded norm bytes against planned size {expected_nbytes}"
            )
        return written

    if vspec.permute_rope_heads is not None:
        if len(vspec.shape) != 2:
            raise DriveError(
                f"'{vspec.name}': RoPE row permutation requires a 2D tensor, "
                f"got shape {list(vspec.shape)}"
            )
        raw = bytearray()
        for seg in vspec.segments:
            raw.extend(
                read_payload_range(
                    seg.shard_path,
                    seg.header,
                    seg.entry,
                    seg.byte_offset,
                    seg.row_count * seg.row_bytes,
                )
            )
        item_bytes = 4 if vspec.dtype == "F32" else 2
        payload = permute_interleaved_to_neox_rows(
            raw,
            (vspec.shape[0], vspec.shape[1]),
            num_heads=vspec.permute_rope_heads,
            item_bytes=item_bytes,
        )
        if promote_bf16 and vspec.dtype in ("F32", "F16"):
            if vspec.dtype == "F16":
                payload = decode_f16_to_bf16(payload, backend=decode_backend)
            else:
                payload = decode_f32_to_bf16(payload, backend=decode_backend)
        written = _place(out, offset, payload)
        if written != expected_nbytes:
            raise DriveError(
                f"'{vspec.name}' wrote {written} RoPE-permuted bytes against planned size {expected_nbytes}"
            )
        return written

    has_qscale = vspec.qscale_segment is not None or any(
        q is not None for q in vspec.qscale_segments
    )
    if (
        not has_qscale
        and len(vspec.segments) == 1
        and vspec.segments[0].byte_offset == 0
        and vspec.nbytes == vspec.segments[0].entry.nbytes
        and not (promote_bf16 and vspec.dtype != "BF16")
    ):
        seg = vspec.segments[0]
        return _copy_payload(
            seg.shard_path,
            seg.header,
            seg.entry,
            out,
            offset,
            copy_bytes,
            vspec.name,
        )

    in_features = vspec.shape[-1] if len(vspec.shape) >= 2 else 1
    step = _block_rows(max(1, in_features), block_bytes)
    written = 0
    for global_row, rows, block in iter_virtual_row_blocks(vspec, step_rows=step):
        if has_qscale:
            block = _apply_virtual_qscale_if_present(
                vspec, global_row, rows, block, in_features
            )
        if promote_bf16 and vspec.dtype == "F32":
            block = decode_f32_to_bf16(block, backend=decode_backend)
        elif promote_bf16 and vspec.dtype == "F16":
            import struct as _struct

            vals = _struct.unpack(f"<{len(block) // 2}e", block)
            f32_raw = _struct.pack(f"<{len(vals)}f", *vals)
            block = decode_f32_to_bf16(f32_raw, backend=decode_backend)
        written += _place(out, offset + written, block)
        del block
    if written != expected_nbytes:
        raise DriveError(
            f"'{vspec.name}' wrote {written} bytes against planned size {expected_nbytes}"
        )
    return written


def convert_shard(
    source_path: Path,
    header: SourceHeader,
    destination: Path,
    plan: tuple[ShardPlanEntry, ...],
    *,
    group_size: int,
    bits: int,
    progress=None,
    block_bytes: int = QUANTIZE_BLOCK_BYTES,
    copy_bytes: int = COPY_BLOCK_BYTES,
    awq_plan: AwqPlan | None = None,
    hadamard_plan: HadamardPlan | None = None,
    nvfp4_sources: dict[str, Nvfp4SourceSpec] | None = None,
    source_specs: dict[str, SourceTensorSpec] | None = None,
    quantize_backend: str = "auto",
    stacked_experts: dict[str, StackedExpertSpec] | None = None,
    virtual_tensors: dict[str, VirtualTensorSpec] | None = None,
    mxfp4_passthrough: dict[str, Mxfp4PassthroughSpec] | None = None,
) -> tuple[int, int, int, tuple[str, ...]]:
    """Write one output shard, streaming one bounded block at a time."""
    layout = plan_layout(tuple(item.spec for item in plan))
    check_layout(layout)

    padding_keys = tuple(entry.name for entry in layout.padding_entries)
    by_name = {item.spec.name: item for item in plan}
    region = {entry.name: entry for entry in layout.entries}
    by_source: dict[str, dict[str, ShardPlanEntry]] = {}
    for item in plan:
        by_source.setdefault(item.source_key, {})[item.role] = item
    quantized_done: set[str] = set()
    written = 0
    padded = 0

    with destination.open("wb") as out:
        out.write(len(layout.header_bytes).to_bytes(8, "little"))
        out.write(layout.header_bytes)
        written += 8 + len(layout.header_bytes)

        for position, item in enumerate(layout.entries):
            if item.is_padding:
                written += _place(out, layout.absolute_start(item), bytes(item.nbytes))
                padded += item.nbytes
            else:
                plan_entry = by_name[item.name]
                if (
                    mxfp4_passthrough is not None
                    and plan_entry.source_key in mxfp4_passthrough
                ):
                    mp = mxfp4_passthrough[plan_entry.source_key]
                    if plan_entry.role == "mxfp4_weight":
                        pair = by_source[plan_entry.source_key]
                        scales_plan = pair.get("mxfp4_scales")
                        if scales_plan is None:
                            raise DriveError(
                                f"'{plan_entry.source_key}' was planned without its MXFP4 scales"
                            )
                        written += _write_mxfp4_passthrough_module(
                            mp,
                            layout,
                            region[item.name],
                            region[scales_plan.spec.name],
                            out,
                            copy_bytes=copy_bytes,
                        )
                        quantized_done.add(plan_entry.source_key)
                    elif plan_entry.role == "mxfp4_scales":
                        if plan_entry.source_key not in quantized_done:
                            raise DriveError(
                                f"'{item.name}' appears before its MXFP4 weight for "
                                f"'{plan_entry.source_key}'"
                            )
                    else:
                        raise DriveError(f"unknown MXFP4 plan role '{plan_entry.role}'")
                    if progress is not None:
                        progress(position + 1, len(layout.entries), written)
                    continue

                if (
                    virtual_tensors is not None
                    and plan_entry.source_key in virtual_tensors
                ):
                    vspec = virtual_tensors[plan_entry.source_key]
                    if plan_entry.role in ("verbatim", "promote_bf16"):
                        written += _write_virtual_verbatim_module(
                            vspec,
                            out,
                            layout.absolute_start(item),
                            item.nbytes,
                            promote_bf16=(plan_entry.role == "promote_bf16"),
                            block_bytes=block_bytes,
                            copy_bytes=copy_bytes,
                            quantize_backend=quantize_backend,
                            awq_scales=(
                                awq_plan.norm_scales.get(plan_entry.source_key)
                                if awq_plan is not None
                                else None
                            ),
                            awq_norm_offset=(
                                awq_plan.norm_offset if awq_plan is not None else 0.0
                            ),
                        )
                    elif plan_entry.role == "packed":
                        trio = by_source[plan_entry.source_key]
                        scales_plan = trio.get("scales")
                        biases_plan = trio.get("biases")
                        if scales_plan is None or biases_plan is None:
                            raise DriveError(
                                f"'{plan_entry.source_key}' was planned without "
                                "its scales and biases"
                            )
                        module_bits = (
                            plan_entry.bits if plan_entry.bits is not None else bits
                        )
                        written += _write_virtual_quantized_module(
                            vspec,
                            layout,
                            region[item.name],
                            region[scales_plan.spec.name],
                            region[biases_plan.spec.name],
                            out,
                            group_size=group_size,
                            bits=module_bits,
                            block_bytes=block_bytes,
                            quantize_backend=quantize_backend,
                            pre_scales=(
                                awq_plan.weight_scales.get(plan_entry.source_key)
                                if awq_plan is not None
                                else None
                            ),
                        )
                        quantized_done.add(plan_entry.source_key)
                    elif plan_entry.role in ("scales", "biases"):
                        if plan_entry.source_key not in quantized_done:
                            raise DriveError(
                                f"'{item.name}' appears before its packed weight "
                                f"for '{plan_entry.source_key}'"
                            )
                    else:
                        raise DriveError(f"unknown plan role '{plan_entry.role}'")
                    if progress is not None:
                        progress(position + 1, len(layout.entries), written)
                    continue

                if (
                    stacked_experts is not None
                    and plan_entry.source_key in stacked_experts
                ):
                    stacked = stacked_experts[plan_entry.source_key]
                    if plan_entry.role in ("verbatim", "promote_bf16"):
                        written += _write_stacked_verbatim_module(
                            stacked,
                            out,
                            layout.absolute_start(item),
                            item.nbytes,
                            promote_bf16=(plan_entry.role == "promote_bf16"),
                            quantize_backend=quantize_backend,
                        )
                    elif plan_entry.role == "packed":
                        trio = by_source[plan_entry.source_key]
                        scales_plan = trio.get("scales")
                        biases_plan = trio.get("biases")
                        if scales_plan is None or biases_plan is None:
                            raise DriveError(
                                f"'{plan_entry.source_key}' was planned without "
                                "its scales and biases"
                            )
                        module_bits = (
                            plan_entry.bits if plan_entry.bits is not None else bits
                        )
                        written += _write_stacked_quantized_module(
                            stacked,
                            layout,
                            region[item.name],
                            region[scales_plan.spec.name],
                            region[biases_plan.spec.name],
                            out,
                            group_size=group_size,
                            bits=module_bits,
                            quantize_backend=quantize_backend,
                        )
                        quantized_done.add(plan_entry.source_key)
                    elif plan_entry.role in ("scales", "biases"):
                        if plan_entry.source_key not in quantized_done:
                            raise DriveError(
                                f"'{item.name}' appears before its packed weight "
                                f"for '{plan_entry.source_key}'"
                            )
                    else:
                        raise DriveError(f"unknown plan role '{plan_entry.role}'")
                    if progress is not None:
                        progress(position + 1, len(layout.entries), written)
                    continue

                source_entry = header.entry(plan_entry.source_key)
                if plan_entry.role == "verbatim":
                    if (
                        hadamard_plan is not None
                        and plan_entry.source_key in hadamard_plan.transforms
                    ):
                        op = hadamard_plan.transforms[plan_entry.source_key]
                        if op == "neutralize_norm":
                            neutral = neutral_norm_payload(
                                source_entry.shape[0],
                                dtype=source_entry.dtype,
                                norm_offset=hadamard_plan.norm_offset,
                            )
                            written += _place(out, layout.absolute_start(item), neutral)
                        elif op == "vec_rotate":
                            raw = read_payload(source_path, header, source_entry)
                            rotated = rotate_vector_payload(
                                raw,
                                dtype=source_entry.dtype,
                                block_size=hadamard_plan.block_size,
                                signs=hadamard_plan.signs,
                                backend=quantize_backend,
                            )
                            written += _place(out, layout.absolute_start(item), rotated)
                        elif op in ("col_rotate", "row_rotate"):
                            written += _write_rotated_verbatim_2d(
                                source_path,
                                header,
                                source_entry,
                                out,
                                layout.absolute_start(item),
                                hadamard_plan=hadamard_plan,
                                op=op,
                                block_bytes=block_bytes,
                                quantize_backend=quantize_backend,
                            )
                        else:
                            raise DriveError(f"unknown Hadamard transform op '{op}'")
                    elif (
                        awq_plan is not None
                        and plan_entry.source_key in awq_plan.norm_scales
                    ):
                        raw = read_payload(source_path, header, source_entry)
                        folded = apply_awq_scale_to_bf16_payload(
                            raw,
                            awq_plan.norm_scales[plan_entry.source_key],
                            inverse=True,
                            norm_offset=awq_plan.norm_offset,
                        )
                        written += _place(out, layout.absolute_start(item), folded)
                    else:
                        written += _copy_payload(
                            source_path,
                            header,
                            source_entry,
                            out,
                            layout.absolute_start(item),
                            copy_bytes,
                            item.name,
                        )
                elif plan_entry.role == "promote_bf16":
                    src_spec = (
                        source_specs.get(plan_entry.source_key)
                        if source_specs is not None
                        else None
                    )
                    if src_spec is None:
                        raise DriveError(
                            f"'{plan_entry.source_key}' was planned for BF16 promotion "
                            "without a resolved source format spec"
                        )
                    written += _write_promoted_bf16_tensor(
                        source_path,
                        header,
                        source_entry,
                        src_spec,
                        out,
                        layout.absolute_start(item),
                        item.nbytes,
                        block_bytes=block_bytes,
                        hadamard_plan=hadamard_plan,
                        quantize_backend=quantize_backend,
                    )
                elif plan_entry.role == "packed":
                    trio = by_source[plan_entry.source_key]
                    scales_plan = trio.get("scales")
                    biases_plan = trio.get("biases")
                    if scales_plan is None or biases_plan is None:
                        raise DriveError(
                            f"'{plan_entry.source_key}' was planned without "
                            "its scales and biases"
                        )
                    module_bits = (
                        plan_entry.bits if plan_entry.bits is not None else bits
                    )
                    pre_scales = (
                        awq_plan.weight_scales.get(plan_entry.source_key)
                        if awq_plan is not None
                        else None
                    )
                    nvfp4_src = (
                        nvfp4_sources.get(plan_entry.source_key)
                        if nvfp4_sources is not None
                        else None
                    )
                    src_spec = (
                        source_specs.get(plan_entry.source_key)
                        if source_specs is not None
                        else None
                    )
                    written += _write_quantized_module(
                        source_path,
                        header,
                        source_entry,
                        layout,
                        region[item.name],
                        region[scales_plan.spec.name],
                        region[biases_plan.spec.name],
                        out,
                        group_size=group_size,
                        bits=module_bits,
                        block_bytes=block_bytes,
                        pre_scales=pre_scales,
                        hadamard_plan=hadamard_plan,
                        nvfp4_source=nvfp4_src,
                        source_spec=src_spec,
                        quantize_backend=quantize_backend,
                    )
                    quantized_done.add(plan_entry.source_key)
                elif plan_entry.source_key not in quantized_done:
                    raise DriveError(
                        f"'{item.name}' has no quantized source bytes; its "
                        "module was not quantized earlier in the layout"
                    )

            if progress is not None and position % 64 == 0:
                progress(position, len(layout.entries), written)

    if written != layout.file_size:
        raise DriveError(
            f"{destination.name}: wrote {written} bytes against a planned "
            f"file size of {layout.file_size}"
        )
    measured = destination.stat().st_size
    if measured != layout.file_size:
        raise DriveError(
            f"{destination.name}: measures {measured} bytes against a planned "
            f"file size of {layout.file_size}"
        )
    return written, layout.real_bytes, padded, padding_keys


_TOKENIZER_COMPAT_FILES = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "vocab.txt",
        "special_tokens_map.json",
        "added_tokens.json",
    }
)


def _resolve_runtime_source(source: Path, name: str, *, use_tokenizer_compat: bool) -> Path:
    """Resolve `name` from `tokenizer-compat/` when the checkpoint stages HF tokenizer files there."""
    if use_tokenizer_compat and name in _TOKENIZER_COMPAT_FILES:
        compat = source / "tokenizer-compat" / name
        if compat.is_file():
            return compat
    return source / name


def copy_runtime_files(
    source: Path,
    out: Path,
    *,
    required: Sequence[str] = RUNTIME_FILES,
    optional: Sequence[str] = (),
) -> tuple[str, ...]:
    """Copy required and present optional runtime files and name what was copied."""
    use_tokenizer_compat = (
        (source / "tokenizer-compat").is_dir()
        and not (source / "tokenizer.json").is_file()
    )
    copied: list[str] = []
    for name in required:
        src = _resolve_runtime_source(
            source, name, use_tokenizer_compat=use_tokenizer_compat
        )
        if not src.is_file():
            raise DriveError(f"runtime file '{name}' is missing from the source")
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied.append(name)
    for name in optional:
        src = _resolve_runtime_source(
            source, name, use_tokenizer_compat=use_tokenizer_compat
        )
        if src.is_file():
            dst = out / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied.append(name)
    return tuple(copied)


def build_mlx_quantization_config(
    *,
    mode: str,
    bits: int,
    group_size: int,
    overrides: dict[str, dict[str, int] | bool] | None = None,
) -> dict:
    """Build the standard MLX `config.json` `"quantization"` block."""
    block: dict = {
        "mode": mode,
        "bits": bits,
        "group_size": group_size,
    }
    if overrides:
        for module_base, spec in sorted(overrides.items()):
            block[module_base] = spec
    return block


def write_mlx_config_quantization(
    config_path: Path,
    *,
    mode: str,
    bits: int,
    group_size: int,
    overrides: dict[str, dict[str, int] | bool] | None = None,
) -> dict:
    """Inject `"quantization"` in `<out>/config.json` and remove stale source `quantization_config`."""
    try:
        doc = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DriveError(f"cannot read output config.json: {exc}") from None
    quant_block = build_mlx_quantization_config(
        mode=mode, bits=bits, group_size=group_size, overrides=overrides
    )
    doc["quantization"] = quant_block
    doc.pop("quantization_config", None)
    if isinstance(doc.get("text_config"), dict):
        doc["text_config"].pop("quantization_config", None)
        doc["text_config"].pop("quantization", None)
    config_path.write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return quant_block


def _discover_num_hidden_layers(config: dict) -> int:
    """Resolve total hidden layer count from flat or nested encoder/decoder configs."""
    text_cfg = text_config_of(config)
    raw = text_cfg.get("num_hidden_layers")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    total = 0
    found = False
    for section_key in ("encoder_config", "decoder_config"):
        section = config.get(section_key)
        if isinstance(section, dict):
            sec_layers = section.get("num_hidden_layers")
            if isinstance(sec_layers, int) and not isinstance(sec_layers, bool):
                total += sec_layers
                found = True
    if found:
        return total
    raise DriveError(
        "config.json declares neither num_hidden_layers nor nested "
        "encoder_config/decoder_config num_hidden_layers"
    )


def _load_source_weight_map(source: Path) -> tuple[dict[str, str], dict[str, SourceHeader]]:
    """Read `model.safetensors.index.json`, `consolidated.safetensors.index.json`, or a single shard.

    When an index is absent and a single shard (`model.safetensors` or
    `consolidated.safetensors`) is present, sibling auxiliary files such as
    `fp8_scales.safetensors` are intentionally ignored.
    """
    for index_name in (SOURCE_INDEX_NAME, CONSOLIDATED_INDEX_NAME):
        index_path = source / index_name
        if index_path.is_file():
            try:
                source_index = json.loads(index_path.read_text(encoding="utf-8"))
            except OSError as exc:
                raise DriveError(f"cannot read {index_name}: {exc}") from None
            except json.JSONDecodeError as exc:
                raise DriveError(f"{index_name} is not valid JSON: {exc}") from None
            weight_map = source_index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise DriveError(f"{index_name} has no weight_map")

            by_shard: dict[str, list[str]] = {}
            for key, shard in weight_map.items():
                by_shard.setdefault(shard, []).append(key)
            headers: dict[str, SourceHeader] = {}
            for shard_name in sorted(by_shard):
                path = source / shard_name
                if not path.is_file():
                    raise DriveError(f"source shard {shard_name} is missing")
                headers[shard_name] = read_header(path)
            return weight_map, headers

    for single_name in (SINGLE_SHARD_NAME, CONSOLIDATED_SHARD_NAME):
        single = source / single_name
        if single.is_file():
            header = read_header(single)
            if not header.entries:
                raise DriveError(f"{single_name} holds no tensors")
            weight_map = {entry.name: single_name for entry in header.entries}
            return weight_map, {single_name: header}

    raise DriveError(
        f"no checkpoint index or shard ({SOURCE_INDEX_NAME}, {CONSOLIDATED_INDEX_NAME}, "
        f"{SINGLE_SHARD_NAME}, {CONSOLIDATED_SHARD_NAME}) found in {source}"
    )


def convert_model(
    source_dir: Path | str,
    out_dir: Path | str,
    manifest_path: Path | str | None = None,
    progress=None,
    *,
    preset: str | None = None,
    bits: int | None = None,
    group_size: int | None = None,
    preserve_sensitive: str | None = None,
    rules: Sequence[str] = (),
    method: str = "rtn",
    calibration_data: str = "tulu3",
    calibration_samples: int = 256,
    calibration_seq_len: int = 1024,
    calibration_cache_dir: Path | str | None = None,
    speculator: Path | str | None = None,
    bundle_drafter: Path | str | None = None,
    source_repo: str | None = None,
    speculator_source_repo: str | None = None,
    keep_mtp: bool | None = None,
    upload_repo: str | None = None,
    hf_token: str | None = None,
    upload_private: bool = False,
    upload_commit_message: str | None = None,
    upload_collection: str | None = None,
    hadamard: bool = False,
    hadamard_block_size: int = HADAMARD_DEFAULT_BLOCK_SIZE,
    awq_plan: AwqPlan | None = None,
    quantize_backend: str = "auto",
) -> dict:
    """Convert one source model directory (or HF repo) and write the full output."""
    if method not in SUPPORTED_METHODS:
        raise DriveError(
            f"unsupported quantization method '{method}'; expected one of "
            f"{', '.join(SUPPORTED_METHODS)}"
        )
    if (
        preserve_sensitive is not None
        and preserve_sensitive not in PRESERVE_SENSITIVE_TIERS
    ):
        raise DriveError(
            f"unsupported --preserve-sensitive tier '{preserve_sensitive}'; "
            f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
        )

    if hadamard and (speculator is not None or bundle_drafter is not None):
        raise DriveError(
            "--hadamard cannot be combined with --speculator or --bundle-drafter "
            "because rotating the target residual stream changes hidden states "
            "expected by an unrotated DFlash2 drafter"
        )
    if hadamard and (method != "rtn" or awq_plan is not None):
        raise DriveError(
            "--hadamard is currently supported only with --method rtn; AWQ "
            "calibration collects activation scales in the unrotated basis"
        )

    # Validate `--upload-repo` and `--upload-collection` up front so obvious
    # flag mistakes fail fast before reading/downloading a model or creating `--out`.
    validated_upload_repo = (
        validate_repo_id(upload_repo) if upload_repo is not None else None
    )
    validated_source_repo = (
        validate_repo_id(source_repo) if source_repo is not None else None
    )
    validated_speculator_source_repo = (
        validate_repo_id(speculator_source_repo)
        if speculator_source_repo is not None
        else None
    )
    if (
        validated_speculator_source_repo is not None
        and speculator is None
        and bundle_drafter is None
    ):
        raise DriveError(
            "--speculator-source-repo requires --speculator or --bundle-drafter"
        )
    if upload_collection is not None and validated_upload_repo is None:
        raise UploadError(
            "--upload-collection requires --upload-repo to be specified"
        )
    validated_upload_collection = (
        validate_collection_slug(upload_collection)
        if upload_collection is not None
        else None
    )

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise DriveError(f"output directory is not empty: {out}")

    resolved_token = resolve_hf_token(hf_token)
    source = resolve_source_dir(source_dir, token=resolved_token)
    source_label = (
        validated_source_repo
        if validated_source_repo is not None
        else (
            source_dir.strip()
            if isinstance(source_dir, str) and _looks_like_hf_repo(source_dir.strip())
            else source.name
        )
    )
    config = load_config(source / "config.json")
    adapter = resolve_model_adapter(config)
    if (
        validated_source_repo is None
        and not (
            isinstance(source_dir, str) and _looks_like_hf_repo(source_dir.strip())
        )
        and adapter.default_source_repo is not None
    ):
        print(
            "warning: local source directory has no --source-repo; attributing model card "
            f"provenance to {adapter.default_source_repo}. Pass --source-repo "
            "<owner>/<repo> for fine-tuned or derived checkpoints.",
            file=sys.stderr,
        )
        source_label = adapter.default_source_repo
    text_cfg = text_config_of(config)
    num_hidden_layers = _discover_num_hidden_layers(config)

    if hadamard and not adapter.supports_hadamard:
        raise DriveError(
            f"--hadamard is not supported for {adapter.model_type} checkpoints"
        )
    if method == "awq" and awq_plan is None and not adapter.supports_awq:
        raise DriveError(
            f"--method awq is not yet supported for {adapter.model_type} checkpoints; "
            "use --method rtn"
        )
    if preserve_sensitive is not None:
        try:
            build_preserve_sensitive_rules(
                preserve_sensitive, model_type=adapter.model_type, config=config
            )
        except (ManifestError, ValueError) as exc:
            raise DriveError(str(exc)) from None

    resolved_manifest_path = (
        adapter.manifest_path if manifest_path is None else manifest_path
    )
    manifest = load_manifest(resolved_manifest_path)

    # Pre-validate speculator / drafter before doing any heavy conversion work.
    resolved_speculator: tuple[Path, str] | None = None
    if speculator is not None:
        resolved_speculator = resolve_speculator_source(
            speculator, token=resolved_token
        )
        validate_speculator_dir(resolved_speculator[0])

    resolved_drafter: tuple[Path, str] | None = None
    if bundle_drafter is not None:
        resolved_drafter = resolve_speculator_source(
            bundle_drafter, token=resolved_token
        )
        validate_speculator_dir(resolved_drafter[0])

    weight_map, headers = _load_source_weight_map(source)
    discovered = adapter.discover_sources(
        source, weight_map, headers, config, error_cls=DriveError
    )
    stacked_specs = discovered.stacked_experts
    unstacked_raw_keys = discovered.unstacked_raw_keys
    virtual_specs = discovered.virtual_tensors
    mxfp4_specs = discovered.mxfp4_passthrough

    raw_keys = tuple(weight_map)
    if virtual_specs or mxfp4_specs:
        keys = tuple(sorted(set(virtual_specs) | set(mxfp4_specs)))
    elif stacked_specs:
        keys = tuple(k for k in raw_keys if k not in unstacked_raw_keys) + tuple(
            sorted(stacked_specs)
        )
    else:
        keys = raw_keys

    effective_manifest = (
        manifest_for_text_only(manifest)
        if adapter.uses_text_only_manifest(config)
        else manifest
    )
    companion_keys = (
        frozenset()
        if (virtual_specs or mxfp4_specs)
        else discover_companion_keys(weight_map, headers, config)
    )
    non_companion_keys = tuple(k for k in keys if k not in companion_keys)
    mtp_keys = tuple(
        k
        for k in non_companion_keys
        if k.startswith(EXCLUDED_PREFIX) or k.startswith("language_model.mtp.")
    )
    declared_mtp_layers = int(
        text_cfg.get("mtp_num_hidden_layers")
        or text_cfg.get("num_nextn_predict_layers")
        or 0
    )
    if not mtp_keys:
        if keep_mtp is True:
            raise DriveError(
                "--keep-mtp was requested, but the source checkpoint contains no mtp.* tensors"
            )
        effective_keep_mtp = False
        mtp_reason = "absent"
    elif keep_mtp is False:
        effective_keep_mtp = False
        mtp_reason = "disabled (--no-mtp)"
    elif keep_mtp is not True and (speculator is not None or bundle_drafter is not None):
        effective_keep_mtp = False
        mtp_reason = "dropped (drafter bundled)"
    elif not adapter.supports_mtp:
        if keep_mtp is True:
            raise DriveError(
                f"--keep-mtp is not supported for {adapter.model_type} checkpoints: "
                f"{adapter.mtp_unsupported_reason}"
            )
        effective_keep_mtp = False
        mtp_reason = adapter.mtp_unsupported_reason
    elif hadamard:
        if keep_mtp is True:
            raise DriveError(
                "--keep-mtp cannot be combined with --hadamard because rotating "
                "the residual basis invalidates native mtp.* weights"
            )
        effective_keep_mtp = False
        mtp_reason = "dropped (--hadamard rotates residual basis)"
    elif keep_mtp is True:
        effective_keep_mtp = True
        mtp_reason = (
            "explicit (--keep-mtp alongside drafter)"
            if (speculator is not None or bundle_drafter is not None)
            else "explicit (--keep-mtp)"
        )
    elif declared_mtp_layers > 0:
        effective_keep_mtp = True
        mtp_reason = "auto (no drafter bundled)"
    else:
        effective_keep_mtp = False
        mtp_reason = "dropped (mtp_num_hidden_layers not declared)"

    if effective_keep_mtp and adapter.name == "qwen3_5":
        effective_manifest = manifest_with_mtp(effective_manifest)

    canonical_for_validate = tuple(
        canonical_weight_key(k)
        if k not in stacked_specs
        and k not in virtual_specs
        and k not in mxfp4_specs
        and k.endswith((".blocks", "_blocks"))
        and headers[weight_map[k]].entry(k).dtype == "U8"
        else k
        for k in non_companion_keys
    )
    validate_against_keys(
        effective_manifest, canonical_for_validate, allow_mtp=effective_keep_mtp
    )

    excl_list: list[str] = []
    quant_list: list[str] = []
    pres_list: list[str] = []
    for key in keys:
        if key in companion_keys:
            excl_list.append(key)
            continue
        if not effective_keep_mtp and key.startswith("language_model.mtp."):
            excl_list.append(key)
            continue
        try:
            bucket = classify_key(key, effective_manifest, keep_mtp=effective_keep_mtp)
        except UnknownKeyError:
            if key in stacked_specs or key in virtual_specs or key in mxfp4_specs:
                raise
            entry = headers[weight_map[key]].entry(key)
            canon = canonical_weight_key(key)
            if canon != key and entry.dtype == "U8":
                bucket = classify_key(
                    canon, effective_manifest, keep_mtp=effective_keep_mtp
                )
            else:
                raise
        if bucket == EXCLUDED:
            excl_list.append(key)
        elif bucket == QUANTIZED:
            quant_list.append(key)
        else:
            pres_list.append(key)
    base_classification = Classification(
        excluded=tuple(excl_list),
        quantized=tuple(quant_list),
        preserved=tuple(pres_list),
    )

    precision_plan = resolve_precision_plan(
        base_classification,
        effective_manifest,
        preset=preset,
        bits=bits,
        group_size=group_size,
        preserve_sensitive=preserve_sensitive,
        rules=rules,
        num_hidden_layers=num_hidden_layers,
        allow_mtp=effective_keep_mtp,
        config=config,
    )
    classification = precision_plan.classification
    excluded = set(classification.excluded)

    # Record lossless native MXFP4 overrides (`mode="mxfp4", bits=4, group_size=32`).
    effective_overrides = dict(precision_plan.overrides)
    active_mxfp4_modules: set[str] = set()
    for key in classification.quantized:
        if key in mxfp4_specs:
            effective_overrides[module_base_name(key)] = {
                "mode": MXFP4_MODE,
                "bits": MXFP4_BITS,
                "group_size": MXFP4_GROUP_SIZE,
            }
            active_mxfp4_modules.add(key)

    non_stacked_quant = tuple(
        k
        for k in classification.quantized
        if k not in stacked_specs and k not in virtual_specs and k not in mxfp4_specs
    )
    non_stacked_pres = tuple(
        k
        for k in classification.preserved
        if k not in stacked_specs and k not in virtual_specs and k not in mxfp4_specs
    )
    source_specs = (
        {}
        if (virtual_specs or mxfp4_specs)
        else resolve_source_formats(
            source,
            weight_map,
            headers,
            non_stacked_quant,
            non_stacked_pres,
            config=config,
        )
    )
    bf16_promoted_keys: set[str] = set()
    promoted_preserved: dict[str, tuple[str, int]] = {}
    for key in classification.preserved:
        if key in virtual_specs:
            vt = virtual_specs[key]
            if (
                precision_plan.overrides.get(module_base_name(key)) is False
                and vt.dtype != "BF16"
            ):
                bf16_promoted_keys.add(key)
                total_elems = 1
                for dim in vt.shape:
                    total_elems *= dim
                promoted_preserved[key] = (key, total_elems * BF16_ITEM_BYTES)
            continue
        if key in stacked_specs:
            st = stacked_specs[key]
            if (
                precision_plan.overrides.get(module_base_name(key)) is False
                and st.dtype != "BF16"
            ):
                bf16_promoted_keys.add(key)
                total_elems = st.shape[0] * st.shape[1] * st.shape[2]
                promoted_preserved[key] = (key, total_elems * BF16_ITEM_BYTES)
            continue
        src_spec = source_specs.get(key)
        if src_spec is None:
            continue
        is_encoded = src_spec.format in ENCODED_SOURCE_FORMATS
        is_explicit_bf16_override = (
            precision_plan.overrides.get(module_base_name(key)) is False
            and src_spec.format != "bf16"
        )
        if is_encoded or is_explicit_bf16_override:
            bf16_promoted_keys.add(key)
            total_elems = 1
            for dim in src_spec.unpacked_shape:
                total_elems *= dim
            promoted_preserved[key] = (
                canonical_weight_key(key),
                total_elems * BF16_ITEM_BYTES,
            )

    by_shard: dict[str, list[str]] = {}
    source_bytes: dict[str, int] = {}
    if virtual_specs or mxfp4_specs:
        for shard_name, header in headers.items():
            for entry in header.entries:
                if entry.name not in weight_map:
                    raise DriveError(
                        f"{shard_name}: header key '{entry.name}' is not in the "
                        "source index weight_map"
                    )
        for vkey, vspec in sorted(virtual_specs.items()):
            by_shard.setdefault(vspec.host_shard, []).append(vkey)
            source_bytes[vkey] = vspec.nbytes
        for mkey, mp in sorted(mxfp4_specs.items()):
            by_shard.setdefault(mp.host_shard, []).append(mkey)
            source_bytes[mkey] = mp.weight_nbytes + mp.scales_nbytes
    else:
        for key, shard in weight_map.items():
            if key in unstacked_raw_keys:
                continue
            by_shard.setdefault(shard, []).append(key)
        for stacked_key, spec in sorted(stacked_specs.items()):
            by_shard.setdefault(spec.host_shard, []).append(stacked_key)

        for shard_name, header in headers.items():
            for entry in header.entries:
                if entry.name not in weight_map:
                    raise DriveError(
                        f"{shard_name}: header key '{entry.name}' is not in the "
                        "source index weight_map"
                    )
                if entry.name not in unstacked_raw_keys:
                    source_bytes[entry.name] = entry.nbytes
        for stacked_key, spec in stacked_specs.items():
            source_bytes[stacked_key] = spec.nbytes
    absent = sorted(set(keys) - set(source_bytes))
    if absent:
        raise DriveError(f"key '{absent[0]}' is absent from every shard header")

    hashes = {name: hash_file(source / name) for name in sorted(headers)}
    digest_check = check_source_digests(source, hashes)

    included = [
        name
        for name in sorted(headers)
        if any(key not in excluded for key in by_shard.get(name, ()))
    ]
    if not included:
        raise DriveError("every source shard holds only excluded keys")

    calibration_summary: dict | None = None
    active_awq = awq_plan
    if method == "awq" and active_awq is None:
        cal_dataset = load_calibration_data(
            calibration_data,
            samples=calibration_samples,
            cache_dir=calibration_cache_dir,
        )
        calibration_summary = {
            "source": cal_dataset.source,
            "preset": cal_dataset.preset,
            "samples": len(cal_dataset.samples),
            "from_cache": cal_dataset.from_cache,
            "sha256": cal_dataset.sha256,
        }
        active_awq = collect_awq_scales_mlx(
            source,
            config,
            cal_dataset.samples,
            seq_len=calibration_seq_len,
            bits_by_key=precision_plan.bits_by_key,
            all_keys=keys,
            group_size=precision_plan.group_size,
        )

    active_hadamard: HadamardPlan | None = None
    if hadamard:
        active_hadamard = build_hadamard_plan(
            source,
            config,
            weight_map,
            headers,
            keys,
            block_size=hadamard_block_size,
        )

    out.mkdir(parents=True, exist_ok=True)
    shard_suffix = precision_suffix(
        precision_plan.base_bits,
        precision_plan.group_size,
        mixed=bool(effective_overrides),
    )

    results: list[ShardResult] = []
    for shard_name in included:
        header = headers[shard_name]
        plan, emitted = plan_shard(
            header,
            tuple(by_shard[shard_name]),
            classification,
            effective_manifest,
            bits_by_key=precision_plan.bits_by_key,
            group_size=precision_plan.group_size,
            source_specs=source_specs,
            bf16_promoted_keys=bf16_promoted_keys,
            stacked_experts=stacked_specs or None,
            virtual_tensors=virtual_specs or None,
            mxfp4_passthrough=mxfp4_specs or None,
        )
        destination = out / output_name(shard_name, suffix=shard_suffix)
        if progress is not None:
            progress("start", shard_name, 0, len(plan), 0)
        written, real, padded, padding_keys = convert_shard(
            source / shard_name,
            header,
            destination,
            plan,
            group_size=precision_plan.group_size,
            bits=precision_plan.base_bits,
            progress=(
                lambda done, total, size, name=shard_name: progress(
                    "tensors", name, done, total, size
                )
            )
            if progress is not None
            else None,
            awq_plan=active_awq,
            hadamard_plan=active_hadamard,
            source_specs=source_specs,
            quantize_backend=quantize_backend,
            stacked_experts=stacked_specs or None,
            virtual_tensors=virtual_specs or None,
            mxfp4_passthrough=mxfp4_specs or None,
        )
        results.append(
            ShardResult(
                source=shard_name,
                destination=destination,
                real_bytes=real,
                padding_bytes=padded,
                file_size=written,
                emitted=emitted,
                pad_keys=padding_keys,
                source_sha256=hashes[shard_name],
                source_keys=tuple(sorted(by_shard[shard_name])),
                output_suffix=shard_suffix,
            )
        )
        if progress is not None:
            progress("done", shard_name, len(plan), len(plan), written)

    emitted_bytes = {
        tensor.name: tensor.nbytes for result in results for tensor in result.emitted
    }
    account = reconcile(
        source_bytes,
        emitted_bytes,
        classification=classification,
        promoted_preserved=promoted_preserved or None,
        mxfp4_modules=active_mxfp4_modules or None,
    )
    if not account.closes:
        raise DriveError(
            f"the byte reconciliation leaves a residual of {account.residual}"
        )

    speculator_meta: dict | None = None
    if resolved_speculator is not None:
        speculator_meta = bundle_speculator(resolved_speculator[0], out)
        # Preserve original HF repo ID label if explicitly provided or speculator was a repo ID.
        speculator_meta["source"] = (
            validated_speculator_source_repo
            if validated_speculator_source_repo is not None
            else resolved_speculator[1]
        )

    drafter_meta: dict | None = None
    if resolved_drafter is not None:
        drafter_meta = bundle_drafter_dir(resolved_drafter[0], out)
        drafter_meta["source"] = (
            validated_speculator_source_repo
            if validated_speculator_source_repo is not None
            and resolved_speculator is None
            else resolved_drafter[1]
        )

    records = tuple(
        ShardRecord(
            source=result.source,
            source_sha256=result.source_sha256,
            source_keys=result.source_keys,
            emitted=result.emitted,
            pad_keys=result.pad_keys,
            pad_bytes=result.padding_bytes,
            output_suffix=result.output_suffix,
        )
        for result in results
    )
    index_document = build_index(
        records,
        classification=classification,
        manifest=manifest,
        converter=ConverterIdentity(name=CONVERTER_NAME, version=CONVERTER_VERSION),
        bits=precision_plan.base_bits,
        group_size=precision_plan.group_size,
        overrides=effective_overrides,
        drafter=drafter_meta,
        preserve_sensitive=preserve_sensitive,
    )
    (out / INDEX_NAME).write_text(
        json.dumps(index_document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    safetensors_index_document = build_safetensors_index(index_document)
    (out / SOURCE_INDEX_NAME).write_text(
        json.dumps(safetensors_index_document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    required_files, optional_files = adapter.resolve_runtime_files(config, source)
    copied = copy_runtime_files(
        source,
        out,
        required=required_files,
        optional=optional_files,
    )
    copied = adapter.postprocess_runtime_files(source, out, copied)
    config_overrides = adapter.expand_config_overrides(effective_overrides)
    write_mlx_config_quantization(
        out / "config.json",
        mode=manifest.mode,
        bits=precision_plan.base_bits,
        group_size=precision_plan.group_size,
        overrides=config_overrides,
    )

    mtp_meta: dict | None = (
        {
            "retained": effective_keep_mtp,
            "layers": (declared_mtp_layers or 1) if effective_keep_mtp else 0,
            "tensor_count": len(mtp_keys),
            "reason": mtp_reason,
        }
        if mtp_keys
        else None
    )

    profile = build_profile(
        config,
        index_document,
        classification=classification,
        runtime_files=copied,
        speculator=speculator_meta,
        drafter=drafter_meta,
        mtp=mtp_meta,
        preserve_sensitive=preserve_sensitive,
        method=method,
        source_repo=source_label,
    )
    (out / PROFILE_NAME).write_text(
        json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_license, source_license_link = extract_source_license(source)
    if source_license is None and adapter.default_license is not None:
        source_license = adapter.default_license
    spec_license: str | None = None
    spec_license_link: str | None = None
    if resolved_speculator is not None:
        spec_license, spec_license_link = extract_source_license(
            resolved_speculator[0]
        )
    elif resolved_drafter is not None:
        spec_license, spec_license_link = extract_source_license(
            resolved_drafter[0]
        )
    is_vlm = isinstance(config.get("vision_config"), dict)
    ensure_model_card(
        out,
        source_label=source_label,
        quantization=index_document["metadata"]["quantization"],
        method=method,
        preset=preset,
        preserve_sensitive=preserve_sensitive,
        speculator=speculator_meta or drafter_meta,
        repo_id=validated_upload_repo,
        source_license=source_license,
        source_license_link=source_license_link,
        speculator_license=spec_license,
        speculator_license_link=spec_license_link,
        model_type=config.get("model_type"),
        is_vlm=is_vlm,
        total_size=account.emitted_total,
        shard_count=len(results),
    )

    upload_meta: dict | None = None
    if validated_upload_repo is not None:
        commit_msg = (
            upload_commit_message
            if upload_commit_message
            else default_commit_message(
                preset=preset,
                bits=precision_plan.base_bits,
                group_size=precision_plan.group_size,
                method=method,
                is_mixed=precision_plan.is_mixed,
            )
        )
        upload_meta = upload_model_dir(
            out,
            validated_upload_repo,
            token=resolved_token,
            private=upload_private,
            commit_message=commit_msg,
            collection_slug=validated_upload_collection,
        )

    summary: dict = {
        "shards": [
            {
                "source": result.source,
                "output": result.destination.name,
                "real_bytes": result.real_bytes,
                "padding_bytes": result.padding_bytes,
                "file_size": result.file_size,
            }
            for result in results
        ],
        "method": method,
        "quantization": index_document["metadata"]["quantization"],
        "total_size": account.emitted_total,
        "quantized_modules": account.quantized_modules,
        "preserved_tensors": account.preserved_tensors,
        "excluded_tensors": len(classification.excluded),
        "reduction": account.reduction,
        "runtime_files": list(copied),
        "digest_check": digest_check,
    }
    if calibration_summary is not None:
        summary["calibration"] = calibration_summary
    if active_awq is not None and active_awq.summary is not None:
        summary["awq"] = active_awq.summary
    if active_hadamard is not None:
        summary["hadamard"] = active_hadamard.summary
    if speculator_meta is not None:
        summary["speculator"] = speculator_meta
    if drafter_meta is not None:
        summary["drafter"] = drafter_meta
    if mtp_meta is not None:
        summary["mtp"] = mtp_meta
    if preserve_sensitive is not None:
        summary["preserve_sensitive"] = preserve_sensitive
    if upload_meta is not None:
        summary["upload"] = upload_meta
    return summary
