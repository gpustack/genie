#!/usr/bin/env python3
"""Zero-download inspector for Hugging Face or local MLX/safetensors checkpoints.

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
import urllib.request
from typing import Any

USER_AGENT = "genie-model-bringup-inspector/1.0"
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


def _http_get(url: str, headers: dict[str, str] | None = None) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN")
    if token:
        req_headers["Authorization"] = f"Bearer {token}"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read()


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


def _read_safetensors_header_bytes(reader, total_limit: int = 2 * 1024 * 1024) -> dict[str, Any]:
    head = reader(0, 65536)
    hlen = struct.unpack("<Q", head[:8])[0]
    if hlen > total_limit:
        raise RuntimeError(f"safetensors header too large: {hlen} bytes")
    if hlen + 8 > len(head):
        head = reader(0, hlen + 8)
    return json.loads(head[8 : 8 + hlen].decode("utf-8"))


def _print_header_sample(label: str, hdr: dict[str, Any], limit: int = 45) -> None:
    keys = [k for k in sorted(hdr.keys()) if k != "__metadata__"]
    print(f"\n=== {label} ({len(keys)} tensors) ===")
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
    total_gib = sum(p.stat().st_size for p in files) / (1024**3)
    print(f"Local dir: {root} | files={len(files)} | total={total_gib:.2f} GiB")
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        print("\n=== config.json ===")
        _summarize_config(json.loads(cfg_path.read_text(encoding="utf-8")))
    for sub in ("speculator/config.json", "dfly/config.json", "engram-store.json"):
        p = root / sub
        if p.is_file():
            print(f"\n=== {sub} ===")
            print(p.read_text(encoding="utf-8")[:1500])
    st_files = [p for p in files if p.suffix == ".safetensors" and "engrams" not in p.parts]
    for st in st_files[:2]:
        def _read(off: int, ln: int, path: pathlib.Path = st) -> bytes:
            with path.open("rb") as f:
                f.seek(off)
                return f.read(ln)
        _print_header_sample(str(st.relative_to(root)), _read_safetensors_header_bytes(_read))
    return 0


def inspect_hf(repo: str) -> int:
    info = json.loads(_http_get(f"https://huggingface.co/api/models/{repo}?blobs=true"))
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
        _summarize_config(json.loads(_http_get(f"{base}/config.json")))
    for extra in ("speculator/config.json", "dfly/config.json", "engram-store.json"):
        if extra in names:
            print(f"\n=== {extra} ===")
            print(_http_get(f"{base}/{extra}").decode("utf-8", errors="replace")[:1500])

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
    for fn in picked:
        def _range(off: int, ln: int, rfn: str = fn) -> bytes:
            return _http_get(f"{base}/{rfn}", {"Range": f"bytes={off}-{off + ln - 1}"})
        try:
            _print_header_sample(fn, _read_safetensors_header_bytes(_range))
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] failed to read header of {fn}: {exc}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 1
    target = argv[1]
    local = pathlib.Path(target).expanduser()
    if local.is_dir():
        return inspect_local(local)
    return inspect_hf(target)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
