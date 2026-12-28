"""Idempotent model and DFlash2 drafter downloading into BENCH_HOME/models/."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from .config import (
    BenchConfig,
    ENGINE_REPOS,
    ModelSpec,
    VISION_EVAL_SUITES,
    VISION_SUITES,
    suites_require_vision,
)


MARKER_NAME = ".bench-model-ready.json"


def _write_marker(directory: Path, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = dict(payload, prepared_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (directory / MARKER_NAME).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _hf_cli(dry_run: bool = False) -> list[str] | None:
    if shutil.which("hf"):
        return ["hf", "download"]
    if shutil.which("huggingface-cli"):
        return ["huggingface-cli", "download"]
    if dry_run:
        return ["hf", "download"]
    return None


def _hf_hub_cache_root() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _hf_snapshot_candidates(repo_id: str) -> list[Path]:
    """Return local HF Hub snapshot directories for `repo_id` (main ref first)."""

    repo_dir = _hf_hub_cache_root() / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return []

    candidates: list[Path] = []
    seen: set[Path] = set()
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        if rev:
            snap = snapshots_dir / rev
            if snap.is_dir():
                candidates.append(snap)
                seen.add(snap)

    for snap in sorted((p for p in snapshots_dir.iterdir() if p.is_dir()), reverse=True):
        if snap not in seen:
            candidates.append(snap)
            seen.add(snap)
    return candidates


def _link_hf_snapshot(dest: Path, target: Path, *, dry_run: bool = False) -> Path:
    """Expose a reused HF Hub snapshot at `dest` via a symlink so `$BENCH_HOME/models/...` paths stay valid."""

    if not dry_run and not dest.exists() and not dest.is_symlink():
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(target)
        except OSError:
            pass
    return target


def _run(cmd: list[str], env: dict[str, str] | None = None, dry_run: bool = False) -> None:
    print(f"[models] $ {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, env=env)


def is_gguf_ready(directory: Path, filename: str) -> bool:
    if not filename:
        return False
    target = directory / filename
    return target.is_file() and target.stat().st_size > 0


_GGUF_SPLIT_RE = re.compile(r"^(?P<prefix>.+)-(?P<no>\d+)-of-(?P<total>\d+)\.gguf$", re.IGNORECASE)
_PLE_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])(?:engram|ple)(?:[^a-z0-9]|$)")


def _is_auxiliary_gguf(path: Path, ple_file: str = "") -> bool:
    name_low = path.name.lower()
    if "mmproj" in name_low:
        return True
    if ple_file and path.name == Path(ple_file).name:
        return True
    if not ple_file and _PLE_TOKEN_RE.search(name_low) and not _GGUF_SPLIT_RE.match(path.name):
        return True
    return False


def list_gguf_shards(
    directory: Path,
    pattern: str = "*.gguf",
    *,
    ple_file: str = "",
) -> list[Path]:
    """Return non-empty GGUF backbone files under `directory` matching `pattern`."""

    if not directory.is_dir():
        return []
    matches = sorted(
        p
        for p in directory.glob(pattern)
        if p.is_file() and p.stat().st_size > 0 and not _is_auxiliary_gguf(p, ple_file)
    )
    return matches


def find_gguf_shard1(
    directory: Path,
    pattern: str = "*.gguf",
    *,
    ple_file: str = "",
) -> Path | None:
    """Resolve shard 1 (`-00001-of-`) of a complete multi-shard or single-file GGUF set."""

    matches = list_gguf_shards(directory, pattern, ple_file=ple_file)
    if not matches:
        return None

    by_name = {p: _GGUF_SPLIT_RE.match(p.name) for p in matches}
    for candidate in matches:
        m = by_name[candidate]
        if m is None:
            continue
        shard_no = int(m.group("no"))
        total_str = m.group("total")
        total = int(total_str)
        if shard_no != 1 or total < 1:
            continue
        width = len(m.group("no"))
        prefix = m.group("prefix")
        parent = candidate.parent
        all_present = True
        for idx in range(1, total + 1):
            shard_path = parent / f"{prefix}-{idx:0{width}d}-of-{total_str}.gguf"
            if not (shard_path.is_file() and shard_path.stat().st_size > 0):
                all_present = False
                break
        if all_present:
            return candidate

    if len(matches) == 1 and by_name[matches[0]] is None:
        return matches[0]
    return None


def find_ple_sibling(
    model_path: Path,
    model: ModelSpec | None = None,
    *,
    dry_run: bool = False,
) -> Path | None:
    """Locate an auxiliary/root PLE/Engram GGUF beside or one directory above `model_path`."""

    is_file_like = model_path.is_file() or model_path.suffix.lower() == ".gguf"
    candidate_dirs = (
        [model_path.parent, model_path.parent.parent]
        if is_file_like
        else [model_path, model_path.parent]
    )

    ple_name = model.ple_file if model is not None else ""
    if ple_name:
        for d in candidate_dirs:
            cand = d / ple_name
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        if dry_run:
            include = model.gguf_include if model is not None else ""
            if "/" in include:
                subdir = include.split("/", 1)[0]
                if is_file_like and model_path.parent.name == subdir:
                    return model_path.parent.parent / ple_name
                if not is_file_like and model_path.name == subdir:
                    return model_path.parent / ple_name
            base_dir = model_path.parent if is_file_like else model_path
            return base_dir / ple_name
        return None

    for d in candidate_dirs:
        if not d.is_dir():
            continue
        candidates = sorted(
            p
            for p in d.glob("*.gguf")
            if p.is_file()
            and p.stat().st_size > 0
            and "mmproj" not in p.name.lower()
            and ("engram" in p.name.lower() or "ple" in p.name.lower())
            and _GGUF_SPLIT_RE.match(p.name) is None
        )
        if len(candidates) == 1:
            return candidates[0]
    return None


def _mmproj_precision_rank(path: Path) -> tuple[int, int, str]:
    """Filename-based heuristic ranking mmproj candidates (`BF16 > F16 > Q8_0`).

    Note: this inspects only filenames and byte sizes; Genie's Rust
    `discover_compatible_mmproj` verifies actual GGUF header metadata and
    tensor dtypes (`BF16` / `Q8_0`) at load time.
    """

    name_low = path.name.lower()
    if "bf16" in name_low:
        prec_rank = 0
    elif "f16" in name_low or "fp16" in name_low:
        prec_rank = 1
    elif "q8_0" in name_low:
        prec_rank = 2
    else:
        prec_rank = 3
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return (prec_rank, -size, name_low)


def find_mmproj_sibling(
    model_path: Path,
    model: ModelSpec | None = None,
    *,
    dry_run: bool = False,
) -> Path | None:
    """Locate a GGUF multimodal projector (`mmproj*.gguf`) beside or one dir above `model_path`."""

    is_file_like = model_path.is_file() or model_path.suffix.lower() == ".gguf"
    candidate_dirs = (
        [model_path.parent, model_path.parent.parent]
        if is_file_like
        else [model_path, model_path.parent]
    )

    mmproj_name = model.mmproj_file if model is not None else ""
    mmproj_name_low = mmproj_name.lower()
    all_candidates: list[tuple[int, Path]] = []
    seen: set[Path] = set()
    for dir_idx, d in enumerate(candidate_dirs):
        if not d.is_dir():
            continue
        for p in d.glob("*.gguf"):
            if not (p.is_file() and p.stat().st_size > 0 and "mmproj" in p.name.lower()):
                continue
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            all_candidates.append((dir_idx, p))
    if all_candidates:
        return min(
            all_candidates,
            key=lambda item: (
                0 if mmproj_name_low and item[1].name.lower() == mmproj_name_low else 1,
                *_mmproj_precision_rank(item[1]),
                item[0],
            ),
        )[1]

    if dry_run and mmproj_name:
        include = model.gguf_include if model is not None else ""
        if "/" in include:
            subdir = include.split("/", 1)[0]
            if is_file_like and model_path.parent.name == subdir:
                return model_path.parent.parent / mmproj_name
            if not is_file_like and model_path.name == subdir:
                return model_path.parent / mmproj_name
        base_dir = model_path.parent if is_file_like else model_path
        return base_dir / mmproj_name
    return None


def _link_hf_mmproj_files(dest: Path, snap: Path, *, dry_run: bool = False) -> list[Path]:
    """Symlink any cached `*mmproj*.gguf` files from HF Hub snapshot `snap` into `dest`."""

    if not snap.is_dir():
        return []
    linked: list[Path] = []
    for cand in sorted(snap.glob("*.gguf")):
        if cand.is_file() and cand.stat().st_size > 0 and "mmproj" in cand.name.lower():
            linked.append(_link_hf_snapshot(dest / cand.name, cand, dry_run=dry_run))
    return linked


def _dry_run_gguf_target(dest: Path, model: ModelSpec) -> Path:
    if model.gguf_file:
        return dest / model.gguf_file
    shard_total = 2 if model.has_split_ple_shard else 5
    shard_name = f"{model.key}-00001-of-{shard_total:05d}.gguf"
    include = model.gguf_include or "*.gguf"
    if "/" in include:
        subdir = include.split("/", 1)[0]
        return dest / subdir / shard_name
    return dest / shard_name


def is_mlx_ready(directory: Path) -> bool:
    return (
        (directory / "config.json").is_file()
        and (directory / "tokenizer.json").is_file()
        and any(directory.glob("*.safetensors"))
    )


def is_genie_ready(directory: Path) -> bool:
    return (
        (directory / "index.json").is_file()
        and (directory / "config.json").is_file()
        and (directory / "tokenizer.json").is_file()
        and any(directory.glob("*.safetensors"))
    )


def is_uzu_ready(directory: Path) -> bool:
    if (directory / MARKER_NAME).is_file():
        return True
    return directory.is_dir() and any(directory.iterdir())


def is_dflash2_dir_ready(directory: Path) -> bool:
    return (
        directory.is_dir()
        and (directory / "config.json").is_file()
        and any(directory.glob("*.safetensors"))
    )


def is_dflash2_gguf_ready(directory: Path, filename: str) -> bool:
    return is_gguf_ready(directory, filename)


def ensure_gguf(config: BenchConfig, model: ModelSpec) -> Path | None:
    if not model.gguf_repo or (not model.gguf_file and not model.gguf_include):
        print(f"[models] no upstream GGUF configured for {model.key}; GGUF engine arm will be skipped")
        return None
    dest = config.paths.model_format_dir("gguf", model.key)
    need_mmproj = suites_require_vision(config.suites) and bool(model.mmproj_file)

    def _ple_ready(directory: Path) -> bool:
        return not model.ple_file or is_gguf_ready(directory, model.ple_file)

    if model.gguf_include:
        cached_shard1 = find_gguf_shard1(dest, model.gguf_include, ple_file=model.ple_file)
        if cached_shard1 is not None and _ple_ready(dest):
            print(f"[models] reuse cached multi-shard GGUF: {cached_shard1}")
            if need_mmproj and find_mmproj_sibling(dest, model) is None:
                ensure_mmproj(config, model)
            return cached_shard1

        for snap in _hf_snapshot_candidates(model.gguf_repo):
            snap_shard1 = find_gguf_shard1(snap, model.gguf_include, ple_file=model.ple_file)
            if snap_shard1 is not None and _ple_ready(snap):
                shards = list_gguf_shards(snap, model.gguf_include, ple_file=model.ple_file)
                linked_shard1 = snap_shard1
                for shard in shards:
                    rel = shard.relative_to(snap)
                    res = _link_hf_snapshot(dest / rel, shard, dry_run=config.dry_run)
                    if shard == snap_shard1:
                        linked_shard1 = res
                if model.ple_file:
                    _link_hf_snapshot(
                        dest / model.ple_file,
                        snap / model.ple_file,
                        dry_run=config.dry_run,
                    )
                _link_hf_mmproj_files(dest, snap, dry_run=config.dry_run)
                snap_has_mmproj = find_mmproj_sibling(snap_shard1, model) is not None
                if need_mmproj and not snap_has_mmproj and find_mmproj_sibling(dest, model) is None:
                    ensure_mmproj(config, model)
                if not config.dry_run:
                    linked_ready = find_gguf_shard1(dest, model.gguf_include, ple_file=model.ple_file)
                    if linked_ready is None or not _ple_ready(dest):
                        print(
                            f"[models] warning: could not materialize all HF cache links under {dest}; "
                            f"using snapshot path directly: {snap_shard1}"
                        )
                    elif need_mmproj and not snap_has_mmproj and find_mmproj_sibling(linked_ready, model) is not None:
                        print(f"[models] reuse cached multi-shard GGUF from HF Hub cache: {linked_ready}")
                        return linked_ready
                print(f"[models] reuse cached multi-shard GGUF from HF Hub cache: {linked_shard1}")
                return linked_shard1

        cli = _hf_cli(dry_run=config.dry_run)
        if cli is None:
            raise RuntimeError(
                "Neither `hf` nor `huggingface-cli` was found on PATH. "
                "Install huggingface_hub (`uv tool install huggingface_hub`) or pass "
                "--model-dir genie=/path/to/shard-1.gguf / --model-dir llama.cpp=/path/to/shard-1.gguf."
            )
        if not config.dry_run:
            dest.mkdir(parents=True, exist_ok=True)
        cmd = [*cli, model.gguf_repo, "--include", model.gguf_include]
        if model.ple_file:
            cmd.extend(["--include", model.ple_file])
        if need_mmproj:
            cmd.extend(["--include", model.mmproj_file])
        cmd.extend(["--local-dir", str(dest)])
        _run(cmd, dry_run=config.dry_run)
        if config.dry_run:
            return _dry_run_gguf_target(dest, model)
        resolved_shard1 = find_gguf_shard1(dest, model.gguf_include, ple_file=model.ple_file)
        if resolved_shard1 is None or not _ple_ready(dest) or (need_mmproj and find_mmproj_sibling(dest, model) is None):
            mmproj_detail = f", mmproj={model.mmproj_file!r}" if need_mmproj else ""
            raise RuntimeError(
                f"multi-shard GGUF download completed but required files matching "
                f"{model.gguf_include!r} (ple={model.ple_file!r}{mmproj_detail}) are missing in {dest}"
            )
        _write_marker(
            dest,
            {
                "format": "gguf",
                "repo": model.gguf_repo,
                "include": model.gguf_include,
                "file": str(resolved_shard1.relative_to(dest)),
                "ple_file": model.ple_file,
                "mmproj_file": model.mmproj_file if need_mmproj else "",
            },
        )
        return resolved_shard1

    target = dest / model.gguf_file
    if is_gguf_ready(dest, model.gguf_file) and _ple_ready(dest):
        print(f"[models] reuse cached GGUF: {target}")
        if need_mmproj and find_mmproj_sibling(dest, model) is None:
            ensure_mmproj(config, model)
        return target

    for snap in _hf_snapshot_candidates(model.gguf_repo):
        if is_gguf_ready(snap, model.gguf_file) and _ple_ready(snap):
            linked = _link_hf_snapshot(target, snap / model.gguf_file, dry_run=config.dry_run)
            if model.ple_file:
                _link_hf_snapshot(dest / model.ple_file, snap / model.ple_file, dry_run=config.dry_run)
            _link_hf_mmproj_files(dest, snap, dry_run=config.dry_run)
            snap_has_mmproj = find_mmproj_sibling(snap, model) is not None
            if need_mmproj and not snap_has_mmproj and find_mmproj_sibling(dest, model) is None:
                ensure_mmproj(config, model)
            if not config.dry_run and need_mmproj and not snap_has_mmproj and find_mmproj_sibling(dest, model) is not None and is_gguf_ready(dest, model.gguf_file):
                print(f"[models] reuse cached GGUF from HF Hub cache: {target}")
                return target
            print(f"[models] reuse cached GGUF from HF Hub cache: {linked}")
            return linked

    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        raise RuntimeError(
            "Neither `hf` nor `huggingface-cli` was found on PATH. "
            "Install huggingface_hub (`uv tool install huggingface_hub`) or pass "
            "--model-dir llama.cpp=/path/to/model.gguf / --model-dir dllm.cpp=/path/to/model.gguf."
        )
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    files_to_fetch = [model.gguf_file]
    if model.ple_file:
        files_to_fetch.append(model.ple_file)
    if need_mmproj:
        files_to_fetch.append(model.mmproj_file)
    _run(
        [*cli, model.gguf_repo, *files_to_fetch, "--local-dir", str(dest)],
        dry_run=config.dry_run,
    )
    if not config.dry_run:
        if not is_gguf_ready(dest, model.gguf_file) or not _ple_ready(dest) or (need_mmproj and find_mmproj_sibling(dest, model) is None):
            raise RuntimeError(f"GGUF download completed but {target} (or auxiliary files) is missing or empty")
        _write_marker(
            dest,
            {
                "format": "gguf",
                "repo": model.gguf_repo,
                "file": model.gguf_file,
                "ple_file": model.ple_file,
                "mmproj_file": model.mmproj_file if need_mmproj else "",
            },
        )
    return target


def ensure_mmproj(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Download or link from HF Hub cache the model's optional GGUF `mmproj` sibling."""

    if not model.mmproj_file or not model.gguf_repo:
        return None
    dest = config.paths.model_format_dir("gguf", model.key)
    existing = find_mmproj_sibling(dest, model)
    if existing is not None:
        print(f"[models] reuse cached mmproj GGUF: {existing}")
        return existing

    for snap in _hf_snapshot_candidates(model.gguf_repo):
        snap_mmproj = find_mmproj_sibling(snap, model)
        if snap_mmproj is not None:
            _link_hf_snapshot(dest / snap_mmproj.name, snap_mmproj, dry_run=config.dry_run)
            linked = dest / snap_mmproj.name
            if config.dry_run or linked.is_file() or linked.is_symlink():
                print(f"[models] reuse cached mmproj GGUF from HF Hub cache: {linked}")
                return linked
            print(f"[models] reuse cached mmproj GGUF from HF Hub cache: {snap_mmproj}")
            return snap_mmproj

    target = dest / model.mmproj_file
    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        print(
            f"[models] skipping optional mmproj download for {model.key}: "
            "neither `hf` nor `huggingface-cli` was found on PATH"
        )
        return None
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    _run(
        [*cli, model.gguf_repo, model.mmproj_file, "--local-dir", str(dest)],
        dry_run=config.dry_run,
    )
    if not config.dry_run and not is_gguf_ready(dest, model.mmproj_file):
        raise RuntimeError(f"mmproj download completed but {target} is missing or empty")
    return target


def _cached_mlx_dir(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Return an existing ready MLX directory (`mlx`, `mlx-q4-dynamic`, or `q4-dynamic`)."""

    if config.mlx_variant:
        for fmt_name in (f"mlx-{config.mlx_variant}", config.mlx_variant):
            candidate = config.paths.model_format_dir(fmt_name, model.key)
            if is_mlx_ready(candidate):
                return candidate
        return None

    for fmt_name in ("mlx", "mlx-q4-dynamic", "q4-dynamic", "mlx-4bit-dynamic", "4bit-dynamic"):
        candidate = config.paths.model_format_dir(fmt_name, model.key)
        if is_mlx_ready(candidate):
            return candidate
    return None


def _cached_genie_fp8_draft_dir(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Return an existing ready FP8 DFlash2 directory (`dflash2-fp8` or `dflash2-genie-fp8`)."""

    for candidate in (
        config.paths.models_dir / model.key / "dflash2-fp8",
        config.paths.draft_dir("genie-fp8", model.key),
    ):
        if is_dflash2_dir_ready(candidate):
            return candidate
    return None


def ensure_mlx(config: BenchConfig, model: ModelSpec) -> Path:
    cached = _cached_mlx_dir(config, model)
    if cached is not None:
        print(f"[models] reuse cached MLX model: {cached}")
        return cached

    fmt_dir = f"mlx-{config.mlx_variant}" if config.mlx_variant else "mlx"
    dest = config.paths.model_format_dir(fmt_dir, model.key)
    repo = model.resolve_mlx_repo(config.mlx_variant) if config.mlx_variant else model.mlx_repo
    if not repo:
        if config.dry_run:
            return dest
        raise RuntimeError(
            f"No upstream mlx_repo configured for {model.key}; "
            f"pass --model-dir genie=/path/to/{model.key}."
        )
    for snap in _hf_snapshot_candidates(repo):
        if is_mlx_ready(snap):
            linked = _link_hf_snapshot(dest, snap, dry_run=config.dry_run)
            print(f"[models] reuse cached MLX model from HF Hub cache: {linked}")
            return linked
    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        raise RuntimeError(
            "Neither `hf` nor `huggingface-cli` was found on PATH. "
            "Install huggingface_hub or pass --model-dir mlx-lm=/path/to/mlx-model."
        )
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    _run([*cli, repo, "--local-dir", str(dest)], dry_run=config.dry_run)
    if not config.dry_run:
        if not is_mlx_ready(dest):
            raise RuntimeError(f"MLX download completed but required files are missing in {dest}")
        _write_marker(dest, {"format": fmt_dir, "repo": repo})
    return dest


def ensure_genie(config: BenchConfig, model: ModelSpec) -> Path:
    if config.mlx_variant:
        return ensure_mlx(config, model)

    dest = config.paths.model_format_dir("genie", model.key)
    if is_genie_ready(dest):
        print(f"[models] reuse cached Genie Q4G64 model: {dest}")
        return dest

    cached_mlx = _cached_mlx_dir(config, model)
    if cached_mlx is not None:
        print(f"[models] genie using shared MLX 4-bit model: {cached_mlx}")
        return cached_mlx

    alt_genie = config.paths.model_format_dir("genie-q4-dynamic", model.key)
    if is_genie_ready(alt_genie):
        print(f"[models] reuse cached Genie Q4G64 model: {alt_genie}")
        return alt_genie

    if not model.mlx_repo and model.gguf_repo:
        gguf_path = ensure_gguf(config, model)
        if gguf_path is not None:
            print(f"[models] genie using GGUF checkpoint: {gguf_path}")
            return gguf_path

    # Genie loads mlx-community 4-bit (group 64) checkpoints directly, so reuse
    # or download the shared MLX directory instead of converting HF BF16 weights.
    mlx_dir = ensure_mlx(config, model)
    print(f"[models] genie using shared MLX 4-bit model: {mlx_dir}")
    return mlx_dir


def ensure_kapitsa_mlx(config: BenchConfig, model: ModelSpec) -> Path:
    """Download or reuse a Kapitsa-specific MLX checkpoint (`model.kapitsa_repo`)."""

    dest = config.paths.model_format_dir("kapitsa", model.key)
    if is_mlx_ready(dest):
        print(f"[models] reuse cached Kapitsa MLX model: {dest}")
        return dest
    repo = model.kapitsa_repo or model.mlx_repo
    if not repo:
        if config.dry_run:
            return dest
        raise RuntimeError(
            f"No upstream kapitsa_repo or mlx_repo configured for {model.key}; "
            f"pass --model-dir kapitsa=/path/to/{model.key}."
        )
    for snap in _hf_snapshot_candidates(repo):
        if is_mlx_ready(snap):
            linked = _link_hf_snapshot(dest, snap, dry_run=config.dry_run)
            print(f"[models] reuse cached Kapitsa MLX model from HF Hub cache: {linked}")
            return linked
    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        raise RuntimeError(
            "Neither `hf` nor `huggingface-cli` was found on PATH. "
            "Install huggingface_hub or pass --model-dir kapitsa=/path/to/mlx-model."
        )
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    _run([*cli, repo, "--local-dir", str(dest)], dry_run=config.dry_run)
    if not config.dry_run:
        if not is_mlx_ready(dest):
            raise RuntimeError(f"Kapitsa MLX download completed but required files are missing in {dest}")
        _write_marker(dest, {"format": "kapitsa", "repo": repo})
    return dest


def ensure_uzu(config: BenchConfig, model: ModelSpec, uzu_bin: Path | None = None) -> Path | None:
    dest = config.paths.model_format_dir("uzu", model.key)
    if is_uzu_ready(dest):
        print(f"[models] reuse cached uzu model: {dest}")
        return dest

    if not model.uzu_model_id:
        print(f"[models] no upstream uzu model configured for {model.key}; uzu arm will be skipped")
        return None

    for snap in _hf_snapshot_candidates(model.uzu_model_id):
        if is_uzu_ready(snap):
            linked = _link_hf_snapshot(dest, snap, dry_run=config.dry_run)
            print(f"[models] reuse cached uzu model from HF Hub cache: {linked}")
            return linked

    cli = _hf_cli(dry_run=config.dry_run)
    if cli is not None:
        if not config.dry_run:
            dest.mkdir(parents=True, exist_ok=True)
        _run([*cli, model.uzu_model_id, "--local-dir", str(dest)], dry_run=config.dry_run)
        if not config.dry_run:
            _write_marker(dest, {"format": "uzu", "model_id": model.uzu_model_id})
        return dest

    if uzu_bin and (uzu_bin.is_file() or config.dry_run):
        if not config.dry_run:
            dest.mkdir(parents=True, exist_ok=True)
        _run([str(uzu_bin), "download", model.uzu_model_id, "--output", str(dest)], dry_run=config.dry_run)
        if not config.dry_run:
            _write_marker(dest, {"format": "uzu", "model_id": model.uzu_model_id})
        return dest

    raise RuntimeError(
        f"uzu model cache {dest} is empty and neither `hf` nor a download-capable uzu binary is available. "
        "Install huggingface_hub or pass --model-dir uzu=/path/to/uzu-model."
    )


def is_strata_ready(dest: Path, filename: str) -> bool:
    if not filename:
        return False
    target = dest / filename
    return target.is_file() and target.stat().st_size > 0


def _ensure_strata_tokenizer_files(
    config: BenchConfig,
    model: ModelSpec,
    dest: Path,
    *,
    allow_download: bool = False,
) -> None:
    """Ensure companion `tokenizer.json` and `chat_template.jinja` sit beside a `.strata` pack.

    Strata's `server.py` auto-builds `tokenizer/vocab.json` from companion HF files when a
    `.strata` pack omits an embedded `tokenizer_json` blob (e.g. `Inkling-2-Mini-SQ-20.strata`).
    """

    if config.dry_run or (dest / "tokenizer" / "vocab.json").is_file():
        return
    required = ("tokenizer.json", "chat_template.jinja")
    if all((dest / name).is_file() for name in required):
        return

    dest.mkdir(parents=True, exist_ok=True)
    search_dirs: list[Path] = []
    for fmt in ("mlx", "mlx-q4-dynamic"):
        cand = config.paths.model_format_dir(fmt, model.key)
        if cand.is_dir():
            search_dirs.append(cand)
    for override in config.model_overrides.values():
        p = Path(override).expanduser()
        if p.is_dir():
            search_dirs.append(p)
    if model.mlx_repo:
        search_dirs.extend(_hf_snapshot_candidates(model.mlx_repo))

    for name in required:
        dst = dest / name
        if dst.is_file():
            continue
        for src_dir in search_dirs:
            src = src_dir / name
            if src.is_file():
                shutil.copy2(src, dst)
                break

    missing = [name for name in required if not (dest / name).is_file()]
    if allow_download and missing and model.mlx_repo:
        cli = _hf_cli(dry_run=config.dry_run)
        if cli is not None:
            _run(
                [*cli, model.mlx_repo, *missing, "--local-dir", str(dest)],
                dry_run=config.dry_run,
            )


def ensure_strata(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Download or reuse the model's proprietary `.strata` pack under `$BENCH_HOME/models/<model>/strata/`."""

    if not model.strata_repo or not model.strata_file:
        print(f"[models] no upstream strata pack configured for {model.key}; strata arm will be skipped")
        return None
    dest = config.paths.model_format_dir("strata", model.key)
    target = dest / model.strata_file
    if is_strata_ready(dest, model.strata_file):
        print(f"[models] reuse cached strata pack: {target}")
        _ensure_strata_tokenizer_files(config, model, dest, allow_download=False)
        return target

    for snap in _hf_snapshot_candidates(model.strata_repo):
        if is_strata_ready(snap, model.strata_file):
            _link_hf_snapshot(dest, snap, dry_run=config.dry_run)
            snap_file = snap / model.strata_file
            print(f"[models] reuse cached strata pack from HF Hub cache: {snap_file}")
            _ensure_strata_tokenizer_files(config, model, dest, allow_download=False)
            return snap_file

    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        raise RuntimeError(
            "Neither `hf` nor `huggingface-cli` was found on PATH. "
            "Install huggingface_hub or pass --model-dir strata=/path/to/model.strata."
        )
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    _run(
        [*cli, model.strata_repo, model.strata_file, "--local-dir", str(dest)],
        dry_run=config.dry_run,
    )
    if not config.dry_run:
        if not is_strata_ready(dest, model.strata_file):
            raise RuntimeError(f"strata download completed but {target} is missing or empty")
        _write_marker(dest, {"format": "strata", "repo": model.strata_repo, "file": model.strata_file})
        _ensure_strata_tokenizer_files(config, model, dest, allow_download=True)
    return target


def ensure_strata_vision(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Download the model's optional `.strata` vision pack when vision suites run."""

    if not model.strata_repo or not model.strata_vision_file:
        return None
    dest = config.paths.model_format_dir("strata", model.key)
    target = dest / model.strata_vision_file
    if is_strata_ready(dest, model.strata_vision_file):
        print(f"[models] reuse cached strata vision pack: {target}")
        return target

    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        print(
            f"[models] skipping optional strata vision download for {model.key}: "
            "neither `hf` nor `huggingface-cli` was found on PATH"
        )
        return None
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    _run(
        [*cli, model.strata_repo, model.strata_vision_file, "--local-dir", str(dest)],
        dry_run=config.dry_run,
    )
    if not config.dry_run and not is_strata_ready(dest, model.strata_vision_file):
        raise RuntimeError(f"strata vision download completed but {target} is missing or empty")
    return target


def ensure_dflash2_genie(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Ensure Genie's FP8+BF16 DFlash2 drafter directory is available locally."""

    if not model.dflash2_genie_repo:
        return None

    base_dest = config.paths.draft_dir("genie-fp8", model.key)
    subdir = model.dflash2_genie_subdir.strip("/")
    sub_dest = base_dest / subdir if subdir else base_dest

    if is_dflash2_dir_ready(base_dest):
        print(f"[models] reuse cached Genie DFlash2 drafter: {base_dest}")
        return base_dest
    if subdir and is_dflash2_dir_ready(sub_dest):
        print(f"[models] reuse cached Genie DFlash2 drafter: {sub_dest}")
        return sub_dest

    for snap in _hf_snapshot_candidates(model.dflash2_genie_repo):
        candidate = snap / subdir if subdir else snap
        if is_dflash2_dir_ready(candidate):
            linked = _link_hf_snapshot(base_dest, candidate, dry_run=config.dry_run)
            print(f"[models] reuse cached Genie DFlash2 drafter from HF Hub cache: {linked}")
            return linked

    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        raise RuntimeError(
            "Neither `hf` nor `huggingface-cli` was found on PATH. "
            "Install huggingface_hub or pass --draft-dir genie=/path/to/dflash2-fp8."
        )
    if not config.dry_run:
        base_dest.mkdir(parents=True, exist_ok=True)
    cmd = [*cli, model.dflash2_genie_repo]
    if subdir:
        cmd.extend(["--include", f"{subdir}/*"])
    cmd.extend(["--local-dir", str(base_dest)])
    _run(cmd, dry_run=config.dry_run)

    target_dir = sub_dest if subdir else base_dest
    if not config.dry_run:
        if is_dflash2_dir_ready(target_dir):
            resolved = target_dir
        elif is_dflash2_dir_ready(base_dest):
            resolved = base_dest
        else:
            raise RuntimeError(
                f"Genie DFlash2 download completed but config.json/*.safetensors missing in {target_dir}"
            )
        _write_marker(
            resolved,
            {
                "format": "dflash2-genie-fp8",
                "repo": model.dflash2_genie_repo,
                "subdir": subdir,
            },
        )
        return resolved
    return target_dir


def ensure_dflash2_gguf(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Ensure llama.cpp's GGUF DFlash2 drafter file is available locally."""

    if not model.dflash2_gguf_repo or not model.dflash2_gguf_file:
        return None

    dest = config.paths.draft_dir("gguf", model.key)
    target = dest / model.dflash2_gguf_file
    if is_dflash2_gguf_ready(dest, model.dflash2_gguf_file):
        print(f"[models] reuse cached DFlash2 GGUF drafter: {target}")
        return target

    for snap in _hf_snapshot_candidates(model.dflash2_gguf_repo):
        if is_dflash2_gguf_ready(snap, model.dflash2_gguf_file):
            cached_file = snap / model.dflash2_gguf_file
            print(f"[models] reuse cached DFlash2 GGUF drafter from HF Hub cache: {cached_file}")
            return cached_file

    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        raise RuntimeError(
            "Neither `hf` nor `huggingface-cli` was found on PATH. "
            "Install huggingface_hub or pass --draft-dir llama.cpp=/path/to/dflash2.gguf."
        )
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    _run(
        [*cli, model.dflash2_gguf_repo, model.dflash2_gguf_file, "--local-dir", str(dest)],
        dry_run=config.dry_run,
    )
    if not config.dry_run:
        if not is_dflash2_gguf_ready(dest, model.dflash2_gguf_file):
            raise RuntimeError(f"DFlash2 GGUF download completed but {target} is missing or empty")
        _write_marker(
            dest,
            {
                "format": "dflash2-gguf",
                "repo": model.dflash2_gguf_repo,
                "file": model.dflash2_gguf_file,
            },
        )
    return target


def ensure_dflash2_bf16(config: BenchConfig, model: ModelSpec) -> Path | None:
    """Ensure Splash's BF16 safetensors DFlash2 drafter directory is available locally."""

    if not model.dflash2_bf16_repo:
        return None

    dest = config.paths.draft_dir("bf16", model.key)
    if is_dflash2_dir_ready(dest):
        print(f"[models] reuse cached DFlash2 BF16 drafter: {dest}")
        return dest

    for snap in _hf_snapshot_candidates(model.dflash2_bf16_repo):
        if is_dflash2_dir_ready(snap):
            linked = _link_hf_snapshot(dest, snap, dry_run=config.dry_run)
            print(f"[models] reuse cached DFlash2 BF16 drafter from HF Hub cache: {linked}")
            return linked

    cli = _hf_cli(dry_run=config.dry_run)
    if cli is None:
        raise RuntimeError(
            "Neither `hf` nor `huggingface-cli` was found on PATH. "
            "Install huggingface_hub or pass --draft-dir splash=/path/to/dflash2-bf16."
        )
    if not config.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    _run([*cli, model.dflash2_bf16_repo, "--local-dir", str(dest)], dry_run=config.dry_run)
    if not config.dry_run:
        if not is_dflash2_dir_ready(dest):
            raise RuntimeError(f"DFlash2 BF16 download completed but required files are missing in {dest}")
        _write_marker(dest, {"format": "dflash2-bf16", "repo": model.dflash2_bf16_repo})
    return dest


def prepare_models(
    config: BenchConfig,
    built_bins: dict[str, Path] | None = None,
    model: ModelSpec | None = None,
) -> dict[str, Path | None]:
    """Ensure every selected engine has its target model cached under BENCH_HOME/models/."""

    active_model = model or config.model
    resolved: dict[str, Path | None] = {}
    memo_by_fmt: dict[str, Path | None] = {}
    built_bins = built_bins or {}

    vision_requested = suites_require_vision(config.suites)
    vision_only = bool(config.suites) and all(
        s in VISION_SUITES or s in VISION_EVAL_SUITES for s in config.suites
    )

    for engine in config.engines:
        if engine in config.model_overrides:
            raw_override = config.model_overrides[engine].expanduser()
            # Preserve symlinked GGUF filenames (e.g. Hugging Face Hub
            # `snapshots/<sha>/IQ1_M/*-00001-of-00002.gguf -> ../../../blobs/<sha>`)
            # by resolving only the parent directory so `.gguf` extension and
            # split-shard sibling discovery stay intact for both genie & llama.cpp.
            if raw_override.is_symlink() and raw_override.is_file():
                override = raw_override.parent.resolve() / raw_override.name
            else:
                override = raw_override.resolve()
            if not config.dry_run and not override.exists():
                raise RuntimeError(f"--model-dir override for {engine} does not exist: {override}")
            print(f"[models] using explicit {engine} model path: {override}")
            resolved[engine] = override
            continue

        unsupported = active_model.unsupported_engine_reason(engine)
        if unsupported is not None:
            print(f"[models] skipping {engine} model preparation for {active_model.key}: {unsupported}")
            resolved[engine] = None
            continue

        fmt = ENGINE_REPOS[engine].model_format
        # Splash supports vision natively on MLX checkpoints (its GGUF loader does
        # not accept llama.cpp --mmproj siblings) and can also run symmetric
        # same-weight MLX arms when --splash-model-format mlx is requested.
        if engine == "splash" and (vision_only or config.splash_model_format == "mlx"):
            path = memo_by_fmt.get("mlx") or ensure_mlx(config, active_model)
            memo_by_fmt["mlx"] = path
            reason = "MLX model format" if config.splash_model_format == "mlx" else "vision"
            print(f"[models] splash using shared MLX directory for {reason}: {path}")
            resolved[engine] = path
            continue

        if engine == "kapitsa" and active_model.kapitsa_repo:
            path = ensure_kapitsa_mlx(config, active_model)
            resolved[engine] = path
            continue

        if fmt in memo_by_fmt:
            resolved[engine] = memo_by_fmt[fmt]
            continue

        if fmt == "gguf":
            path: Path | None = ensure_gguf(config, active_model)
        elif fmt == "mlx":
            path = ensure_mlx(config, active_model)
        elif fmt == "genie":
            if "mlx" in memo_by_fmt and not is_genie_ready(
                config.paths.model_format_dir("genie", active_model.key)
            ):
                path = memo_by_fmt["mlx"]
            elif (
                not active_model.mlx_repo
                and not config.mlx_variant
                and active_model.gguf_repo
                and "gguf" in memo_by_fmt
                and not is_genie_ready(config.paths.model_format_dir("genie", active_model.key))
            ):
                path = memo_by_fmt["gguf"]
            else:
                path = ensure_genie(config, active_model)
                if path is not None and (
                    (config.dry_run and path == config.paths.model_format_dir("mlx", active_model.key))
                    or (is_mlx_ready(path) and not is_genie_ready(path))
                ):
                    memo_by_fmt["mlx"] = path
                elif path is not None and not active_model.mlx_repo and path.suffix.lower() == ".gguf":
                    memo_by_fmt["gguf"] = path
        elif fmt == "uzu":
            path = ensure_uzu(config, active_model, built_bins.get("uzu"))
        elif fmt == "strata":
            path = ensure_strata(config, active_model)
            if vision_requested and path is not None:
                ensure_strata_vision(config, active_model)
        else:
            raise ValueError(f"unsupported model format: {fmt}")

        memo_by_fmt[fmt] = path
        resolved[engine] = path
    return resolved


def prepare_drafts(
    config: BenchConfig,
    model: ModelSpec | None = None,
    model_paths: dict[str, Path | None] | None = None,
) -> dict[str, Path | None]:
    """Ensure DFlash2 / DFly2 drafters needed by selected engines and `speculative_mode` are cached."""

    active_model = model or config.model
    if active_model.is_decision_model or active_model.is_asr_model or active_model.is_self_speculative:
        return {engine: None for engine in config.engines}
    resolved: dict[str, Path | None] = {}
    memo_by_fmt: dict[str, Path | None] = {}

    for engine in config.engines:
        if model_paths is not None and model_paths.get(engine) is None:
            resolved[engine] = None
            continue
        if engine not in config.model_overrides and active_model.unsupported_engine_reason(engine) is not None:
            resolved[engine] = None
            continue

        repo_meta = ENGINE_REPOS[engine]
        mode = repo_meta.dflash2_mode
        if engine == "omlx" and config.omlx_spec_method == "mtp":
            resolved[engine] = None
            continue
        if (
            engine == "genie"
            and config.genie_spec_method == "mtp"
            and engine not in config.draft_overrides
        ):
            resolved[engine] = None
            continue
        if (
            engine == "inferrax"
            and active_model.inferrax_uses_mtp
            and engine not in config.draft_overrides
        ):
            resolved[engine] = None
            continue
        needs_draft = mode == "always-on" or (
            mode == "toggleable" and config.speculative_mode in ("on", "both")
        )
        if not needs_draft:
            resolved[engine] = None
            continue

        if engine in config.draft_overrides:
            override = config.draft_overrides[engine].expanduser().resolve()
            if not config.dry_run and not override.exists():
                raise RuntimeError(f"--draft-dir override for {engine} does not exist: {override}")
            print(f"[models] using explicit {engine} DFlash2 drafter path: {override}")
            resolved[engine] = override
            continue

        unsupported_dflash2 = active_model.unsupported_dflash2_reason(engine)
        if unsupported_dflash2 is not None:
            print(
                f"[models] skipping {engine} DFlash2 drafter for {active_model.key}: "
                f"{unsupported_dflash2}"
            )
            resolved[engine] = None
            continue

        if engine == "genie":
            cached_fp8 = _cached_genie_fp8_draft_dir(config, active_model)
            if cached_fp8 is not None:
                print(f"[models] reuse cached Genie DFlash2 FP8 drafter: {cached_fp8}")
                resolved[engine] = cached_fp8
                continue
            if model_paths is not None:
                mpath = model_paths.get(engine)
                if mpath is not None:
                    subdirs: list[str] = []
                    if active_model.bundled_speculator_subdir:
                        subdirs.append(active_model.bundled_speculator_subdir)
                    if "dflash2" not in subdirs:
                        subdirs.append("dflash2")
                    found_bundled: Path | None = None
                    for subdir in subdirs:
                        cand = mpath / subdir
                        if is_dflash2_dir_ready(cand):
                            found_bundled = cand
                            break
                    if found_bundled is None and config.dry_run and active_model.bundled_speculator_subdir:
                        found_bundled = mpath / active_model.bundled_speculator_subdir
                    if found_bundled is not None:
                        print(f"[models] reuse bundled {active_model.speculator_label} drafter: {found_bundled}")
                        resolved[engine] = found_bundled
                        continue

        draft_fmt = repo_meta.draft_format
        if draft_fmt in memo_by_fmt:
            resolved[engine] = memo_by_fmt[draft_fmt]
            continue

        if draft_fmt == "genie-fp8":
            draft_path = ensure_dflash2_genie(config, active_model)
        elif draft_fmt == "gguf":
            draft_path = ensure_dflash2_gguf(config, active_model)
        elif draft_fmt == "bf16":
            draft_path = ensure_dflash2_bf16(config, active_model)
        else:
            draft_path = None

        memo_by_fmt[draft_fmt] = draft_path
        resolved[engine] = draft_path

    return resolved


def _remove_entry_symlink_safe(entry: Path, *, dry_run: bool = False) -> str:
    """Remove `entry` safely: unlink symlinks without ever touching their target."""

    if entry.is_symlink():
        target = os.readlink(entry)
        action = "unlink_symlink"
        print(f"[models] {'[dry-run] ' if dry_run else ''}unlink symlink: {entry} -> {target}")
        if not dry_run:
            entry.unlink()
        return action

    if entry.is_dir():
        action = "remove_dir"
        print(f"[models] {'[dry-run] ' if dry_run else ''}remove directory: {entry}")
        if not dry_run:
            shutil.rmtree(entry)
        return action

    action = "remove_file"
    print(f"[models] {'[dry-run] ' if dry_run else ''}remove file: {entry}")
    if not dry_run:
        entry.unlink(missing_ok=True)
    return action


def clean_models(
    config: BenchConfig,
    *,
    model_keys: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, str]]:
    """Clean cached model entries under `BENCH_HOME/models/`.

    Symlinks (either at the model-key directory level or per-format children)
    are ONLY unlinked; their underlying targets (e.g. under
    `~/Documents/huggingface.co/...`) are never modified or deleted.
    """

    models_root = config.paths.models_dir
    if not models_root.exists() and not models_root.is_symlink():
        return []

    records: list[dict[str, str]] = []
    if models_root.is_symlink():
        action = _remove_entry_symlink_safe(models_root, dry_run=config.dry_run)
        records.append({"path": str(models_root), "action": action})
        return records

    if model_keys is not None:
        targets = [models_root / key for key in model_keys]
    else:
        targets = sorted(models_root.iterdir())

    for model_dir in targets:
        if not model_dir.exists() and not model_dir.is_symlink():
            continue
        if model_dir.is_symlink():
            action = _remove_entry_symlink_safe(model_dir, dry_run=config.dry_run)
            records.append({"path": str(model_dir), "action": action})
            continue
        if model_dir.is_dir():
            for child in sorted(model_dir.iterdir()):
                action = _remove_entry_symlink_safe(child, dry_run=config.dry_run)
                records.append({"path": str(child), "action": action})
            if not config.dry_run:
                try:
                    model_dir.rmdir()
                except OSError:
                    pass
        else:
            action = _remove_entry_symlink_safe(model_dir, dry_run=config.dry_run)
            records.append({"path": str(model_dir), "action": action})

    return records
