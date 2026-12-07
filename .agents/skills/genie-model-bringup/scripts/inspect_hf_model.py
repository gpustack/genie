#!/usr/bin/env python3
"""Metadata-only inspector for Hugging Face or local MLX/safetensors checkpoints.

Fetches only config JSONs and bounded safetensors header byte ranges from
Hugging Face (no weight payloads are downloaded); local directories are
inspected in place.

Usage:
    python3 .agents/skills/genie-model-bringup/scripts/inspect_hf_model.py <hf-owner/repo | local_dir>
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
import struct
import sys
import urllib.error
import urllib.request
from typing import Any

USER_AGENT = "genie-model-bringup-inspector/1.0"
DEFAULT_MAX_JSON_BYTES = 8 * 1024 * 1024
KEY_CONFIG_FIELDS = (
    "model_type",
    "architectures",
    "hidden_size",
    "intermediate_size",
    "moe_intermediate_size",
    "routed_expert_hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "swa_num_attention_heads",
    "head_dim",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "q_lora_rank",
    "kv_lora_rank",
    "sliding_window",
    "max_position_embeddings",
    "vocab_size",
    "n_routed_experts",
    "num_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "n_shared_experts",
    "use_mla",
    "use_dsa",
    "gated_mla",
    "learnable_sink",
    "enable_ihc",
    "hc_mult",
    "engram_layer_ids",
    "speculative_config",
    "dfly_num_hidden_layers",
    "dfly_target_kv_layers",
    "dfly_mask_token_id",
)


def _http_get(
    url: str,
    headers: dict[str, str] | None = None,
    max_bytes: int | None = DEFAULT_MAX_JSON_BYTES,
    require_partial: bool = False,
) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN")
    if token:
        req_headers["Authorization"] = f"Bearer {token}"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=25) as resp:
        if require_partial and resp.status != 206:
            # Bound the read even if a proxy/CDN ignores Range and returns 200.
            if max_bytes is None:
                raise RuntimeError(
                    f"expected HTTP 206 Partial Content for range request, got {resp.status}"
                )
        if max_bytes is not None:
            return resp.read(max_bytes)
        return resp.read()


def _safe_size(path: pathlib.Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _summarize_config(cfg: dict[str, Any], prefix: str = "") -> None:
    for key in KEY_CONFIG_FIELDS:
        if key in cfg:
            print(f"  {prefix}{key}: {cfg[key]}")
    for sub in ("text_config", "vision_config"):
        if isinstance(cfg.get(sub), dict):
            print(f"  --- {sub} ---")
            _summarize_config(cfg[sub], prefix=f"{sub}.")
    q = cfg.get("quantization") or cfg.get("quantization_config")
    if isinstance(q, dict):
        defaults = {k: v for k, v in q.items() if not isinstance(v, dict)}
        overrides = collections.Counter(
            (v.get("bits"), v.get("group_size"), v.get("mode"))
            for v in q.values()
            if isinstance(v, dict)
        )
        print(f"  {prefix}quantization_defaults: {defaults}")
        if overrides:
            print(f"  {prefix}quantization_overrides: {dict(overrides)}")


def _read_safetensors_header_bytes(
    reader, total_limit: int = 2 * 1024 * 1024
) -> tuple[dict[str, Any], int]:
    head = reader(0, 65536)
    if len(head) < 8:
        raise RuntimeError(f"short read: got {len(head)} bytes, need at least 8")
    hlen = struct.unpack("<Q", head[:8])[0]
    if hlen > total_limit:
        raise RuntimeError(f"safetensors header too large: {hlen} bytes (limit {total_limit})")
    needed = hlen + 8
    if needed > len(head):
        head = reader(0, needed)
    if len(head) < needed:
        raise RuntimeError(f"short read: got {len(head)} bytes, needed {needed}")
    return json.loads(head[8:needed].decode("utf-8")), needed


def _decode_float_sample(dtype: str, raw: bytes) -> list[float]:
    if dtype == "BF16":
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}H", raw[: n * 2])
        return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in vals]
    if dtype == "F16":
        n = len(raw) // 2
        return list(struct.unpack(f"<{n}e", raw[: n * 2]))
    if dtype == "F32":
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw[: n * 4]))
    return []


def _norm_family_pattern(key: str) -> str:
    return ".".join("<L>" if p.isdigit() else p for p in key.split("."))


def _sample_norm_stats(
    hdr: dict[str, Any],
    data_base: int,
    reader,
    seen_patterns: dict[str, tuple[str, int, float, float, float]],
    max_patterns: int = 12,
    max_sample_bytes: int = 8192,
) -> None:
    for k in sorted(hdr.keys()):
        if len(seen_patterns) >= max_patterns:
            break
        if k == "__metadata__" or "norm" not in k.lower() or not k.endswith(".weight"):
            continue
        pat = _norm_family_pattern(k)
        if pat in seen_patterns:
            continue
        meta = hdr[k]
        dtype = meta.get("dtype", "")
        if dtype not in ("BF16", "F16", "F32"):
            continue
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            continue
        start, end = int(offsets[0]), int(offsets[1])
        nbytes = min(max(0, end - start), max_sample_bytes)
        if nbytes < 2:
            continue
        try:
            raw = reader(data_base + start, nbytes)
            vals = _decode_float_sample(dtype, raw)
        except Exception:
            continue
        if vals:
            mean = sum(vals) / len(vals)
            seen_patterns[pat] = (dtype, len(vals), mean, min(vals), max(vals))


def _print_norm_summary(norm_stats: dict[str, tuple[str, int, float, float, float]]) -> None:
    if not norm_stats:
        return
    print("\n=== Norm Weight Distribution Sample (zero-centered ~0.0 vs one-centered ~1.0) ===")
    for pat, (dt, n, mean, mn, mx) in sorted(norm_stats.items()):
        hint = "zero-centered?" if abs(mean) < 0.35 and mn < -0.05 else "one-centered?"
        print(
            f"  {pat:60s} [{dt:4s} n={n:4d}] mean={mean:+.4f} min={mn:+.3f} max={mx:+.3f} ({hint})"
        )


def _print_header_sample(
    label: str, hdr: dict[str, Any], data_base: int, limit: int = 45
) -> None:
    keys = [k for k in sorted(hdr.keys()) if k != "__metadata__"]
    mod16 = data_base % 16
    align_note = "16B-aligned" if mod16 == 0 else f"UNALIGNED data_base%16={mod16} (needs aligned mem-load fallback)"
    print(f"\n=== {label} ({len(keys)} tensors, data_base={data_base}, {align_note}) ===")
    shown = 0
    for k in keys:
        if ".layers." in k and not any(t in k for t in (".layers.0.", ".layers.1.", ".layers.2.")):
            continue
        if ".experts." in k and ".experts.0." not in k:
            continue
        meta = hdr[k]
        print(f"  {k:72s} {meta['dtype']:6s} {meta['shape']}")
        shown += 1
        if shown >= limit:
            print(f"  ... ({len(keys) - shown} more tensors omitted)")
            break


def inspect_local(root: pathlib.Path) -> int:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    total_gib = sum(_safe_size(p) for p in files) / (1024**3)
    print(f"Local dir: {root} | files={len(files)} | total={total_gib:.2f} GiB")
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        print("\n=== config.json ===")
        try:
            _summarize_config(json.loads(cfg_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  [warn] failed to parse config.json: {exc}")
    for sub in ("speculator/config.json", "dfly/config.json", "engram-store.json"):
        p = root / sub
        if p.is_file():
            print(f"\n=== {sub} ===")
            try:
                print(p.read_text(encoding="utf-8")[:1500])
            except OSError as exc:
                print(f"  [warn] failed to read {sub}: {exc}")
    st_files = [p for p in files if p.suffix == ".safetensors" and "engrams" not in p.parts]
    unaligned_shards: list[tuple[str, int]] = []
    norm_stats: dict[str, tuple[str, int, float, float, float]] = {}
    for idx, st in enumerate(st_files):
        def _read(off: int, ln: int, path: pathlib.Path = st) -> bytes:
            with path.open("rb") as f:
                f.seek(off)
                return f.read(ln)

        try:
            hdr, data_base = _read_safetensors_header_bytes(_read)
            if data_base % 16 != 0:
                unaligned_shards.append((str(st.relative_to(root)), data_base % 16))
            _sample_norm_stats(hdr, data_base, _read, norm_stats)
            if idx < 2:
                _print_header_sample(str(st.relative_to(root)), hdr, data_base)
        except Exception as exc:
            print(f"  [warn] skipped {st.relative_to(root)}: {exc}")
    if st_files:
        print(
            f"\n=== Safetensors Shard Alignment Summary ({len(unaligned_shards)}/{len(st_files)} unaligned) ==="
        )
        for name, rem in unaligned_shards:
            print(f"  [warn] {name}: data_base % 16 == {rem}")
    _print_norm_summary(norm_stats)
    return 0


def inspect_hf(repo: str) -> int:
    try:
        info = json.loads(_http_get(f"https://huggingface.co/api/models/{repo}?blobs=true"))
    except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, OSError) as exc:
        print(f"error: failed to fetch HF metadata for {repo!r}: {exc}", file=sys.stderr)
        return 1
    siblings = info.get("siblings", [])
    total_gib = sum(s.get("size") or 0 for s in siblings) / (1024**3)
    print(f"HF repo: {repo} | files={len(siblings)} | total={total_gib:.2f} GiB")

    by_prefix: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for s in siblings:
        fn = s.get("rfilename", "")
        sz = int(s.get("size") or 0)
        group = fn.split("/", 1)[0] if "/" in fn else "root"
        by_prefix[group].append((fn, sz))
    for group, items in sorted(by_prefix.items()):
        g_gib = sum(sz for _, sz in items) / (1024**3)
        print(f"  group={group:16s} files={len(items):3d} size={g_gib:7.2f} GiB")

    base = f"https://huggingface.co/{repo}/resolve/main"
    names = {s.get("rfilename", "") for s in siblings}
    if "config.json" in names:
        print("\n=== config.json ===")
        try:
            _summarize_config(json.loads(_http_get(f"{base}/config.json")))
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, OSError) as exc:
            print(f"  [warn] failed to fetch config.json: {exc}")
    for extra in ("speculator/config.json", "dfly/config.json", "engram-store.json"):
        if extra in names:
            print(f"\n=== {extra} ===")
            try:
                print(_http_get(f"{base}/{extra}").decode("utf-8", errors="replace")[:1500])
            except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
                print(f"  [warn] failed to fetch {extra}: {exc}")

    sample_shards = [
        fn
        for fn in sorted(names)
        if fn.endswith(".safetensors") and not fn.startswith("engrams/")
    ]
    picked = []
    for fn in sample_shards:
        if fn.startswith(("dfly/", "speculator/")) and len(picked) < 3:
            picked.append(fn)
    for fn in sample_shards:
        if not fn.startswith(("dfly/", "speculator/")) and len(picked) < 3:
            picked.append(fn)
    norm_stats: dict[str, tuple[str, int, float, float, float]] = {}
    for fn in picked:
        def _read(off: int, ln: int, name: str = fn) -> bytes:
            end = off + ln - 1
            return _http_get(
                f"{base}/{name}",
                headers={"Range": f"bytes={off}-{end}"},
                max_bytes=ln,
                require_partial=True,
            )

        try:
            hdr, data_base = _read_safetensors_header_bytes(_read)
            _sample_norm_stats(hdr, data_base, _read, norm_stats)
            _print_header_sample(fn, hdr, data_base)
        except Exception as exc:
            print(f"  [warn] skipped {fn}: {exc}")
    _print_norm_summary(norm_stats)
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if len(sys.argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    target = sys.argv[1]
    path = pathlib.Path(target).expanduser()
    if path.is_dir():
        return inspect_local(path)
    return inspect_hf(target)


if __name__ == "__main__":
    raise SystemExit(main())
