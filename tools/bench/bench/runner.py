"""Unified OpenAI-compatible HTTP benchmark runner with exclusive GPU locking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
import fcntl
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Callable, Iterator
import uuid

from .agentx import (
    build_agentx_command,
    resolve_agentx_command,
    resolve_agentx_tokenizer,
    run_agentx_suite,
)
from .asr_eval import (
    run_asr_perf_suite,
    run_asr_samples_suite,
    run_asr_silence_suite,
    run_fleurs_suite,
    run_open_asr_suite,
    warmup_asr,
)
from .config import (
    ASR_EVAL_SUITES,
    ASR_SUITES,
    BenchConfig,
    DECISION_EVAL_SUITES,
    DECISION_SUITES,
    ENGINE_REPOS,
    EVAL_SUITES,
    MODEL_CATALOG,
    ModelSpec,
    VISION_EVAL_SUITES,
    VISION_SUITES,
    suites_require_vision,
)
from .engines import BuiltEngine
from .eval_suite import run_eval_suite
from .models import find_gguf_shard1, find_mmproj_sibling, find_ple_sibling
from .perplexity import run_genie_eval_ppl
from .systemone_eval import (
    run_safeagents_judge_suite,
    run_systemone_perf_suite,
    run_typed_decisions_suite,
    run_workflow_evals_suite,
    warmup_systemone,
)
from .vision import (
    DEFAULT_VISION_FOLLOWUP_PROMPT,
    DEFAULT_VISION_PROMPT,
    detect_vision_capability,
    is_vision_unsupported_error,
    make_synthetic_png,
    make_vision_messages,
    make_vision_multiturn_messages,
    png_to_data_url,
)


class VisionUnsupportedError(RuntimeError):
    """Raised when an OpenAI server rejects multimodal image_url inputs."""


@dataclass
class RequestSample:
    """Single streaming HTTP request observation."""

    suite: str
    rep: int
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    eof_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    finish_reason: str
    text_prefix: str


@dataclass(frozen=True)
class BenchArm:
    """One planned benchmark execution arm for a `(model, engine, variant)` combination."""

    engine: str
    variant: str  # "baseline" | "dflash2" | "dflash2 (always-on)" | "bundled-speculator"
    display_name: str
    dflash2: bool
    model_path: Path | None
    draft_path: Path | None = None
    skip_reason: str | None = None


@contextmanager
def exclusive_lock(lock_path: Path) -> Iterator[None]:
    """Serialize GPU benchmark runs on the host."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_prompt(approx_tokens: int, salt: str = "a") -> str:
    """Deterministic coding-style prompt sized to roughly `approx_tokens` tokens."""

    unit = (
        f"fn schedule_worker_{salt}(queue_depth: usize, active_slots: usize) -> usize {{ "
        "let budget = queue_depth.saturating_sub(active_slots); "
        "if budget > 0 { budget.min(64) } else { 1 } }\n"
    )
    # ~32 tokens per unit; deterministic across engines.
    repeats = max(1, approx_tokens // 32)
    header = "Analyze the scheduling logic below and respond concisely with the key invariant:\n\n"
    return header + (unit * repeats)


MULTITURN_SIMILARITIES = (0, 20, 50, 80)


def make_multiturn_prompts(
    share_ratio: float,
    *,
    approx_tokens: int = 3900,
    salt: str = "mt",
    branch_salt: str | None = None,
) -> tuple[str, str]:
    """Build deterministic Turn-1 and Turn-2 prompts sharing `share_ratio` of Turn-1's prefix."""

    if not 0.0 <= share_ratio <= 1.0:
        raise ValueError(f"share_ratio must be in [0.0, 1.0], got {share_ratio!r}")

    # Each base_unit is ~55 Qwen3.8 tokens; round down to a multiple of 10 units
    # so 0/20/50/80% map to exact unit counts at ~approx_tokens.
    total_units = max(10, (approx_tokens // 54 // 10) * 10)
    shared_units = round(total_units * share_ratio)
    divergent_units = total_units - shared_units

    base_unit = (
        f"fn schedule_worker_{salt}_base(queue_depth: usize, active_slots: usize) -> usize {{ "
        "let budget = queue_depth.saturating_sub(active_slots); "
        "if budget > 0 { budget.min(64) } else { 1 } }\n"
    )
    div_tag = branch_salt or f"{salt}_diff"
    div_unit = (
        f"fn schedule_worker_{div_tag}(queue_depth: usize, active_slots: usize) -> usize {{ "
        "let budget = queue_depth.saturating_sub(active_slots); "
        "if budget > 0 { budget.min(64) } else { 1 } }\n"
    )

    header = "Analyze the scheduling logic below and respond concisely with the key invariant:\n\n"
    alt_header = "Review the scheduling logic below and summarize its key invariant concisely:\n\n"

    turn1 = header + (base_unit * total_units)
    if shared_units == 0:
        turn2 = alt_header + (div_unit * total_units)
    else:
        turn2 = header + (base_unit * shared_units) + (div_unit * divergent_units)
    return turn1, turn2


def partition_suites_for_model(
    model: ModelSpec,
    suites: tuple[str, ...],
) -> tuple[tuple[str, ...], list[str]]:
    """Return `(compatible_suites, incompatible_suites)` for `model`."""

    if model.is_decision_model:
        allowed = tuple(s for s in suites if s in DECISION_SUITES)
        rejected = [s for s in suites if s not in DECISION_SUITES]
        return allowed, rejected
    if model.is_asr_model:
        allowed = tuple(s for s in suites if s in ASR_SUITES)
        rejected = [s for s in suites if s not in ASR_SUITES]
        return allowed, rejected
    allowed = tuple(s for s in suites if s not in DECISION_SUITES and s not in ASR_SUITES)
    rejected = [s for s in suites if s in DECISION_SUITES or s in ASR_SUITES]
    return allowed, rejected


def plan_arms(
    config: BenchConfig,
    model: ModelSpec,
    model_paths: dict[str, Path | None],
    draft_paths: dict[str, Path | None],
) -> list[BenchArm]:
    """Plan deterministic baseline and/or DFlash2 arms for `model` under `config.speculative_mode`."""

    arms: list[BenchArm] = []
    spec_mode = config.speculative_mode
    vision_required = bool(config.suites) and all(
        s in VISION_SUITES or s in VISION_EVAL_SUITES for s in config.suites
    )
    allowed_suites, rejected_suites = partition_suites_for_model(model, config.suites)

    for engine in config.engines:
        mpath = model_paths.get(engine)
        dpath = draft_paths.get(engine)
        cap = ENGINE_REPOS[engine].dflash2_mode

        if mpath is None:
            arms.append(
                BenchArm(
                    engine=engine,
                    variant="baseline",
                    display_name=engine,
                    dflash2=False,
                    model_path=None,
                    draft_path=None,
                    skip_reason=(
                        model.unsupported_engine_reason(engine)
                        or f"no {engine} model configured for {model.key}"
                    ),
                )
            )
            continue

        if model.is_decision_model:
            if not allowed_suites:
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="baseline",
                        display_name=engine,
                        dflash2=False,
                        model_path=mpath,
                        draft_path=None,
                        skip_reason=(
                            f"decision model {model.key!r} refuses generative-only suite(s) "
                            f"{tuple(rejected_suites)}; supported: {DECISION_SUITES}"
                        ),
                    )
                )
                continue
            if spec_mode == "on":
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="dflash2",
                        display_name=f"{engine}+dflash2",
                        dflash2=False,
                        model_path=mpath,
                        draft_path=None,
                        skip_reason=f"decision model {model.key!r} does not support speculative decoding",
                    )
                )
                continue
            arms.append(
                BenchArm(
                    engine=engine,
                    variant="baseline",
                    display_name=engine,
                    dflash2=False,
                    model_path=mpath,
                    draft_path=None,
                )
            )
            continue

        if model.is_asr_model:
            if not allowed_suites:
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="baseline",
                        display_name=engine,
                        dflash2=False,
                        model_path=mpath,
                        draft_path=None,
                        skip_reason=(
                            f"ASR model {model.key!r} refuses generative-only suite(s) "
                            f"{tuple(rejected_suites)}; supported: {ASR_SUITES}"
                        ),
                    )
                )
                continue
            if spec_mode == "on":
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="dflash2",
                        display_name=f"{engine}+dflash2",
                        dflash2=False,
                        model_path=mpath,
                        draft_path=None,
                        skip_reason=f"ASR model {model.key!r} does not support speculative decoding",
                    )
                )
                continue
            arms.append(
                BenchArm(
                    engine=engine,
                    variant="baseline",
                    display_name=engine,
                    dflash2=False,
                    model_path=mpath,
                    draft_path=None,
                )
            )
            continue

        if vision_required:
            supported, vision_skip = detect_vision_capability(
                engine, mpath, dry_run=config.dry_run
            )
            if engine in ("genie", "llama.cpp") and _is_gguf_model_path(mpath, model):
                has_mmproj = find_mmproj_sibling(mpath, model, dry_run=config.dry_run) is not None
                if has_mmproj:
                    supported = True
                    vision_skip = None
                else:
                    supported = False
                    vision_skip = (
                        vision_skip
                        or f"{engine} requires an mmproj GGUF beside {mpath.name} (none cached)"
                    )
            if not supported:
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="baseline",
                        display_name=engine,
                        dflash2=False,
                        model_path=mpath,
                        draft_path=None,
                        skip_reason=vision_skip or f"{engine} does not support vision inputs",
                    )
                )
                continue

        if cap == "toggleable":
            kapitsa_uses_mtp = engine == "kapitsa" and model.kapitsa_uses_mtp
            genie_uses_mtp = engine == "genie" and config.genie_spec_method == "mtp" and dpath is None
            inferrax_uses_mtp = engine == "inferrax" and model.inferrax_uses_mtp and dpath is None
            if engine == "omlx" and config.omlx_spec_method == "mtp":
                spec_label = "mtp"
                spec_pretty = "Lightning MTP"
            elif kapitsa_uses_mtp or genie_uses_mtp or inferrax_uses_mtp:
                spec_label = "mtp"
                spec_pretty = "MTP"
            else:
                spec_label = model.speculator_label or "dflash2"
                spec_pretty = "DFly2" if spec_label == "dfly2" else "DFlash2"
            if dpath is None and not genie_uses_mtp and not inferrax_uses_mtp:
                subdirs: list[str] = []
                if model.bundled_speculator_subdir:
                    subdirs.append(model.bundled_speculator_subdir)
                if "dflash2" not in subdirs:
                    subdirs.append("dflash2")
                for subdir in subdirs:
                    bundled = mpath / subdir
                    if (
                        bundled.is_dir()
                        and (bundled / "config.json").is_file()
                        and any(bundled.glob("*.safetensors"))
                    ):
                        dpath = bundled
                        break
                if dpath is None and config.dry_run and model.bundled_speculator_subdir:
                    dpath = mpath / model.bundled_speculator_subdir
            if spec_mode in ("off", "both"):
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="baseline",
                        display_name=engine,
                        dflash2=False,
                        model_path=mpath,
                        draft_path=None,
                    )
                )
            if spec_mode in ("on", "both"):
                if (
                    dpath is not None
                    or model.is_self_speculative
                    or engine == "strata"
                    or (engine == "omlx" and config.omlx_spec_method == "mtp")
                    or kapitsa_uses_mtp
                    or genie_uses_mtp
                    or inferrax_uses_mtp
                ):
                    arms.append(
                        BenchArm(
                            engine=engine,
                            variant=spec_label,
                            display_name=f"{engine}+{spec_label}",
                            dflash2=True,
                            model_path=mpath,
                            draft_path=None
                            if (
                                model.is_self_speculative
                                or (engine == "omlx" and config.omlx_spec_method == "mtp")
                                or kapitsa_uses_mtp
                                or genie_uses_mtp
                                or inferrax_uses_mtp
                            )
                            else dpath,
                        )
                    )
                else:
                    arms.append(
                        BenchArm(
                            engine=engine,
                            variant=spec_label,
                            display_name=f"{engine}+{spec_label}",
                            dflash2=True,
                            model_path=mpath,
                            draft_path=None,
                            skip_reason=(
                                model.unsupported_dflash2_reason(engine)
                                or f"no {spec_pretty} drafter configured for {model.key}"
                            ),
                        )
                    )
            continue

        if cap == "always-on":
            if dpath is not None:
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="dflash2 (always-on)",
                        display_name=f"{engine}+dflash2",
                        dflash2=True,
                        model_path=mpath,
                        draft_path=dpath,
                    )
                )
            else:
                arms.append(
                    BenchArm(
                        engine=engine,
                        variant="dflash2 (always-on)",
                        display_name=f"{engine}+dflash2",
                        dflash2=True,
                        model_path=mpath,
                        draft_path=None,
                        skip_reason=(
                            f"no DFlash2 BF16 drafter configured for {model.key} "
                            "(Splash always requires DFlash2)"
                        ),
                    )
                )
            continue

        if cap == "bundled":
            has_bundled = spec_mode == "on" or (mpath / "speculator").is_dir()
            arms.append(
                BenchArm(
                    engine=engine,
                    variant="bundled-speculator" if has_bundled else "baseline",
                    display_name=f"{engine} (bundled df2)" if has_bundled else engine,
                    dflash2=False,
                    model_path=mpath,
                    draft_path=None,
                )
            )
            continue

        # cap == "unsupported" (e.g. mlx-lm)
        if spec_mode == "on":
            arms.append(
                BenchArm(
                    engine=engine,
                    variant="dflash2",
                    display_name=engine,
                    dflash2=False,
                    model_path=mpath,
                    draft_path=None,
                    skip_reason=(
                        "mlx-lm does not support DFlash2 or hybrid Qwen3.5/3.8 speculation "
                        "(ArraysCache is non-trimmable)"
                    ),
                )
            )
        else:
            arms.append(
                BenchArm(
                    engine=engine,
                    variant="baseline",
                    display_name=engine,
                    dflash2=False,
                    model_path=mpath,
                    draft_path=None,
                )
            )

    return arms


def _effective_max_concurrency(config: BenchConfig) -> int:
    """Resolve target concurrency across concurrent, agentx, and eval suites."""

    candidates: list[int] = [1]
    if "concurrent" in config.suites or "vision_concurrent" in config.suites:
        candidates.extend(int(c) for c in config.concurrencies)
    if "agentx" in config.suites:
        candidates.append(int(config.agentx_concurrency))
    if any(s in EVAL_SUITES or s in DECISION_EVAL_SUITES or s in ASR_EVAL_SUITES for s in config.suites):
        candidates.append(int(config.eval_concurrency))
    if "systemone" in config.suites or "asr-perf" in config.suites:
        candidates.append(8)
    if len(candidates) == 1 and config.concurrencies:
        candidates.extend(int(c) for c in config.concurrencies)
    return max(candidates)


def strata_serve_config(
    engine: BuiltEngine,
    model_path: Path,
    port: int,
    config: BenchConfig,
    *,
    model: ModelSpec | None = None,
    dflash2: bool = False,
) -> tuple[dict, dict[str, str]]:
    """Build Strata `terminal/serve/server.py` JSON config dict and env overrides."""

    active_model = model or config.model
    native_file = model_path
    if model_path.is_dir():
        if active_model.strata_file and (model_path / active_model.strata_file).is_file():
            native_file = model_path / active_model.strata_file
        else:
            candidates = sorted(
                p for p in model_path.glob("*.strata") if "vision" not in p.name.lower()
            )
            if candidates:
                native_file = candidates[0]
            elif active_model.strata_file:
                native_file = model_path / active_model.strata_file

    max_conc = max(1, min(_effective_max_concurrency(config), 64))
    args = [
        "--serve",
        "--native",
        str(native_file),
        "--max-context",
        str(config.context_length),
        "--parallel",
        str(max_conc),
        "--draft",
        "on" if dflash2 else "off",
    ]
    vision_file: Path | None = None
    if active_model.strata_vision_file:
        cand = native_file.parent / active_model.strata_vision_file
        if cand.is_file():
            vision_file = cand
    if vision_file is not None:
        args.extend(["--vision", str(vision_file)])

    cfg_dict = {
        "exe": str(engine.executable),
        "args": args,
        "tokenizer": str(native_file.parent / "tokenizer"),
        "model_name": active_model.key,
        "host": "127.0.0.1",
        "port": int(port),
    }

    env_overrides: dict[str, str] = {}
    if config.strata_preset == "m5-exact":
        env_overrides = {
            "STRATA_INK_M5MAX": "1",
            "STRATA_INK_M5MAX_EXACT": "1",
        }
    elif config.strata_preset == "m5-fast":
        env_overrides = {"STRATA_INK_M5MAX": "1"}
    return cfg_dict, env_overrides


def omlx_model_settings(
    config: BenchConfig,
    *,
    model: ModelSpec | None = None,
    draft_path: Path | None = None,
    dflash2: bool = False,
) -> dict:
    """Build isolated oMLX `model_settings.json` (v3) payload for one benchmark arm."""

    active_model = model or config.model
    entry: dict[str, object] = {
        "max_context_window": int(config.context_length),
        "dflash_enabled": False,
        "mtp_enabled": False,
        "vlm_mtp_enabled": False,
        "qwen35_ane_prefill_enabled": bool(config.omlx_ane_prefill),
        "turboquant_kv_enabled": False,
    }
    if config.omlx_a8_prefill:
        entry["a8_prefill_enabled"] = True

    kv_fmt = config.omlx_kv_format
    if kv_fmt == "affine8":
        entry["turboquant_kv_enabled"] = True
        entry["turboquant_kv_scheme"] = "affine8"
        entry["turboquant_kv_bits"] = 8
    elif kv_fmt == "affine4":
        entry["turboquant_kv_enabled"] = True
        entry["turboquant_kv_scheme"] = "affine4"
        entry["turboquant_kv_bits"] = 4
    elif kv_fmt == "turboquant":
        entry["turboquant_kv_enabled"] = True
        entry["turboquant_kv_scheme"] = "turboquant"
        entry["turboquant_kv_bits"] = 4

    if dflash2:
        if config.omlx_spec_method == "mtp":
            entry["mtp_enabled"] = True
        else:
            if draft_path is None:
                raise ValueError("omlx dflash2 mode requires draft_path")
            entry["dflash_enabled"] = True
            entry["dflash_draft_model"] = str(draft_path)
            entry["dflash_block_size"] = 8

    return {"version": 3, "models": {active_model.key: entry}}


def resolve_decoding_policy(
    engine_name: str,
    model: ModelSpec | None,
    config: BenchConfig,
    *,
    dflash2: bool = False,
) -> dict[str, object] | None:
    """Resolve explicit decoding policy metadata for self-speculative diffusion models."""

    if model is None or not model.is_self_speculative:
        return None

    if not dflash2:
        width = 1 if engine_name == "genie" else 0
        penalties = config.clover_penalties or "off"
        label = f"AR (width={width}, exact, e=8, penalties={penalties})"
        return {
            "mode": "ar",
            "width": width,
            "acceptance": "exact",
            "verify_experts": 8,
            "penalties": penalties,
            "label": label,
        }

    width = 16
    if engine_name == "dllm.cpp":
        if config.clover_acceptance is not None and config.clover_acceptance != "entropy":
            print(
                f"  warning: dllm.cpp fixes Clover acceptance to 'entropy'; "
                f"ignoring --clover-acceptance={config.clover_acceptance} for dllm.cpp",
                file=sys.stderr,
            )
        if config.clover_verify_experts is not None and config.clover_verify_experts != 6:
            print(
                f"  warning: dllm.cpp fixes Clover verifier experts to 6; "
                f"ignoring --clover-verify-experts={config.clover_verify_experts} for dllm.cpp",
                file=sys.stderr,
            )
        acceptance = "entropy"
        verify_experts = 6
        penalties = config.clover_penalties or "on"
        label = f"self-spec ({acceptance}, e={verify_experts}, penalties={penalties}, c=1, T=0)"
        return {
            "mode": "self-spec",
            "width": width,
            "acceptance": acceptance,
            "verify_experts": verify_experts,
            "penalties": penalties,
            "concurrency_limit": 1,
            "temperature": 0.0,
            "label": label,
        }

    acceptance = config.clover_acceptance or "entropy"
    verify_experts = config.clover_verify_experts if config.clover_verify_experts is not None else 8
    penalties = config.clover_penalties or "on"
    label = f"self-spec ({acceptance}, e={verify_experts}, penalties={penalties})"
    return {
        "mode": "self-spec",
        "width": width,
        "acceptance": acceptance,
        "verify_experts": verify_experts,
        "penalties": penalties,
        "label": label,
    }


def _is_gguf_model_path(model_path: Path, model: ModelSpec) -> bool:
    """Return True when `model_path` targets a GGUF file/directory rather than an MLX/Strata bundle."""

    if model_path.suffix.lower() == ".gguf":
        return True
    if model_path.is_dir():
        if (model_path / "config.json").is_file():
            return False
        return any(model_path.glob("*.gguf")) or (not model.mlx_repo and bool(model.gguf_repo))
    return False


def server_command(
    engine: BuiltEngine,
    model_path: Path,
    port: int,
    config: BenchConfig,
    prefix_cache: bool = False,
    model: ModelSpec | None = None,
    draft_path: Path | None = None,
    dflash2: bool = False,
    strata_config_path: Path | None = None,
    prefix_cache_cold_dir: Path | None = None,
    omlx_base_dir: Path | None = None,
    omlx_models_dir: Path | None = None,
    omlx_ssd_dir: Path | None = None,
    splash_cache_dir: Path | None = None,
    dspark_cache_dir: Path | None = None,
    kapitsa_home_dir: Path | None = None,
    genie_registry_path: Path | None = None,
    genie_control_socket_path: Path | None = None,
) -> tuple[list[str], str, dict[str, str]]:
    """Build the OpenAI HTTP server launch command, served model ID, and env overrides."""

    active_model = model or config.model
    name = engine.name
    exe = str(engine.executable)

    if (
        model_path.is_dir()
        and not active_model.mlx_repo
        and active_model.gguf_repo
        and not (model_path / "config.json").is_file()
    ):
        include_pat = active_model.gguf_include or "*.gguf"
        if "/" in include_pat:
            subdir, file_glob = include_pat.split("/", 1)
            if model_path.name == subdir:
                include_pat = file_glob
        resolved_shard = find_gguf_shard1(
            model_path,
            include_pat,
            ple_file=active_model.ple_file,
        )
        if resolved_shard is None and include_pat != "*.gguf":
            resolved_shard = find_gguf_shard1(
                model_path, "*.gguf", ple_file=active_model.ple_file
            )
            if resolved_shard is not None:
                print(
                    f"[runner] warning: no GGUF matched {include_pat!r} under "
                    f"{model_path}; falling back to {resolved_shard.name}"
                )
        if resolved_shard is not None:
            model_path = resolved_shard

    vision_requested = suites_require_vision(config.suites)
    ple_path = (
        find_ple_sibling(model_path, active_model, dry_run=config.dry_run)
        if name in ("genie", "llama.cpp")
        else None
    )
    if (
        name in ("genie", "llama.cpp")
        and _is_gguf_model_path(model_path, active_model)
        and (vision_requested or not active_model.gate_vision_by_suite)
    ):
        mmproj_path = find_mmproj_sibling(
            model_path,
            active_model,
            dry_run=config.dry_run and vision_requested,
        )
    else:
        mmproj_path = None

    if name == "genie":
        cmd = [
            exe,
            "serve",
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--context",
            str(config.context_length),
        ]
        if ple_path is not None:
            cmd.extend(["--ple", str(ple_path)])
        if mmproj_path is not None:
            cmd.extend(["--mmproj", str(mmproj_path)])
        elif active_model.gate_vision_by_suite and not vision_requested:
            cmd.append("--no-vision")
        if dflash2:
            if draft_path is not None:
                cmd.extend(["--speculative", str(draft_path)])
            elif not active_model.is_self_speculative and config.genie_spec_method != "mtp":
                raise ValueError("genie dflash2 mode requires draft_path")
        else:
            cmd.append("--no-speculative")
        if config.align_concurrency:
            max_conc = max(1, min(_effective_max_concurrency(config), 8))
            cmd.extend(["--concurrency", str(max_conc)])
        if config.max_images is not None:
            cmd.extend(["--max-images", str(config.max_images)])
        if config.genie_activation_format is not None:
            cmd.extend(["--activation-format", config.genie_activation_format])
        if config.genie_kv_format is not None:
            cmd.extend(["--kv-format", config.genie_kv_format])
        if config.genie_cached_state_format is not None:
            cmd.extend(["--cached-state-format", config.genie_cached_state_format])
        if config.genie_no_ane_accelerate:
            cmd.append("--no-ane-accelerate")
        if config.genie_no_expert_streaming:
            cmd.append("--no-expert-streaming")
        if config.genie_mask_eos_on_ignore_eos:
            cmd.append("--mask-eos-on-ignore-eos")
        if prefix_cache:
            if config.genie_prefix_cache_cold:
                cold_dir = prefix_cache_cold_dir or (
                    config.paths.home / "prefix-cache-cold" / active_model.key
                )
                cmd.extend([
                    "--prefix-cache-cold-dir",
                    str(cold_dir),
                    "--prefix-cache-disk-quota",
                    config.genie_prefix_cache_disk_quota,
                    "--prefix-cache-page-size",
                    "32",
                    "--prefix-cache-salt",
                    "genie-bench",
                ])
            else:
                # Use Genie's shipped 32-token page size and UMA-adaptive hot/peak/session
                # budgets in RAM only (--no-prefix-cache-cold prevents cross-run SSD reuse
                # from polluting cold 0% turns in repeated benchmark runs).
                cmd.extend([
                    "--no-prefix-cache-cold",
                    "--prefix-cache-page-size",
                    "32",
                    "--prefix-cache-salt",
                    "genie-bench",
                ])
        else:
            cmd.append("--no-prefix-cache")
        env_overrides: dict[str, str] = (
            {"GENIE_SPEC_FORCE": "1"} if (dflash2 and draft_path is not None and config.force_drafter) else {}
        )
        if genie_registry_path is not None:
            env_overrides["GENIE_REGISTRY"] = str(genie_registry_path)
        if genie_control_socket_path is not None:
            env_overrides["GENIE_CONTROL_SOCKET"] = str(genie_control_socket_path)
        if active_model.is_self_speculative:
            if config.clover_acceptance is not None:
                env_overrides["GENIE_CLOVER_ACCEPTANCE"] = config.clover_acceptance
            if config.clover_verify_experts is not None:
                env_overrides["GENIE_CLOVER_VERIFY_EXPERTS"] = str(config.clover_verify_experts)
            if config.clover_penalties is not None:
                env_overrides["GENIE_CLOVER_PENALTIES"] = config.clover_penalties
        return cmd, model_path.name, env_overrides

    if name == "dllm.cpp":
        if not config.dry_run and not model_path.is_file():
            raise FileNotFoundError(
                f"dllm.cpp requires an existing GGUF file, but {model_path} was not found. "
                "Pass --model-dir dllm.cpp=/path/to/model.gguf or download the GGUF."
            )
        # llama-server --spec-type self requires one active slot (-np 1) and greedy temperature=0.
        max_conc = 1 if dflash2 else (_effective_max_concurrency(config) if config.align_concurrency else 1)
        llama_ctx = (
            config.context_length
            if dflash2
            else (config.context_length * max_conc if config.align_concurrency else config.context_length)
        )
        cmd = [
            exe,
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(llama_ctx),
            "-ngl",
            "99",
            "-fa",
            "auto",
            "-np",
            str(max_conc),
        ]
        if dflash2:
            cmd.extend(["--spec-type", "self"])
            if config.clover_penalties == "off":
                cmd.extend(["--spec-self-think-end-bias", "0", "--spec-self-length-bias", "0"])
        if not prefix_cache:
            cmd.extend(["-cram", "0", "-sps", "0", "--no-context-shift"])
        return cmd, model_path.name, {}

    if name == "llama.cpp":
        max_conc = _effective_max_concurrency(config) if config.align_concurrency else 1
        llama_ctx = config.context_length * max_conc if config.align_concurrency else config.context_length
        cmd = [
            exe,
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(llama_ctx),
            "-ngl",
            "999",
            "-fa",
            "auto",
        ]
        if config.align_concurrency:
            cmd.extend(["-np", str(max_conc)])
        if mmproj_path is not None:
            cmd.extend(["--mmproj", str(mmproj_path)])
        if active_model.has_split_ple_shard:
            if ple_path is not None:
                cmd.extend(["--ple", str(ple_path)])
            cmd.extend(["-lm", "mmap", "--lazy-mode", "on", "--jinja"])
        elif ple_path is not None:
            cmd.extend(["--ple", str(ple_path), "--lazy-mode", "auto"])
        if dflash2:
            if draft_path is None:
                raise ValueError("llama.cpp dflash2 mode requires draft_path")
            cmd.extend([
                "-md",
                str(draft_path),
                "--spec-type",
                "draft-dflash2",
                "--spec-draft-n-max",
                "7",
                "-ngld",
                "999",
            ])
        if not prefix_cache:
            cmd.extend(["-cram", "0", "-sps", "0", "--no-context-shift"])
        return cmd, model_path.name, {}

    if name == "mlx-lm":
        cmd = [
            exe,
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if config.align_concurrency:
            max_conc = _effective_max_concurrency(config)
            cmd.extend(["--decode-concurrency", str(max_conc), "--prompt-concurrency", str(max_conc)])
        if not prefix_cache:
            cmd.extend(["--prompt-cache-size", "0"])
        return cmd, str(model_path), {}

    if name == "mlx-vlm":
        cmd = [
            exe,
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if config.align_concurrency:
            max_conc = _effective_max_concurrency(config)
            cmd.extend(["--max-num-seqs", str(max_conc)])
        env_overrides: dict[str, str] = {}
        if not prefix_cache:
            env_overrides["APC_ENABLED"] = "0"
        return cmd, str(model_path), env_overrides

    if name == "mlx-dspark":
        cmd = [
            exe,
            "serve",
            "--mode",
            "dflash" if dflash2 else "baseline",
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--context-window",
            str(config.context_length),
        ]
        if dflash2:
            if draft_path is None:
                raise ValueError("mlx-dspark dflash2 mode requires draft_path")
            cmd.extend(["--drafter", str(draft_path), "--max-draft", "7"])
        if config.align_concurrency and _effective_max_concurrency(config) > 1:
            cmd.extend(["--max-batch", str(_effective_max_concurrency(config))])
        if config.mlx_dspark_kv_bits is not None:
            cmd.extend(["--kv-bits", str(config.mlx_dspark_kv_bits)])
        if not prefix_cache:
            cmd.append("--no-prefix-cache")
        elif dspark_cache_dir is not None:
            cmd.extend(["--prefix-cache-dir", str(dspark_cache_dir)])
        return cmd, model_path.name, {}

    if name == "uzu":
        # uzu v0.7+ accepts either a Mirai registry identifier (e.g.
        # `alibaba:qwen3.8:27b:mirai:mirai-m:4`) or a local directory.
        model_arg = str(model_path)
        cmd = [
            exe,
            "server",
            "--model",
            model_arg,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if not prefix_cache:
            cmd.append("--no-prefix-cache")
        return cmd, model_path.name, {}

    if name == "splash":
        served_id = f"local/{active_model.key}"
        cmd = [
            exe,
            "serve",
            "--model",
            served_id,
            "--model-dir",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-context",
            str(config.context_length),
        ]
        if draft_path is not None:
            cmd.extend(["--draft-model", str(draft_path)])
        if config.splash_aligned:
            cmd.extend(["--kv-format", "bf16"])
            if active_model.has_gdn_cached_state:
                cmd.extend(["--state-format", "fp32", "--cached-states", "exact"])
            cmd.extend(["--activations", "bf16", "--verify-rows", "all"])
        if not prefix_cache:
            cmd.extend(["--max-cache-disk", "0"])
        elif splash_cache_dir is not None:
            cmd.extend([
                "--persistent-cache",
                "--cache-dir",
                str(splash_cache_dir),
                "--max-cache-disk",
                config.splash_ssd_cache_quota,
            ])
        if config.align_concurrency:
            max_conc = max(1, min(_effective_max_concurrency(config), 8))
            cmd.extend(["--max-concurrent-requests", str(max_conc)])
        if config.splash_disable_ane and not active_model.is_sparse_moe:
            cmd.append("--disable-ane")
        return cmd, served_id, {}

    if name == "strata":
        max_conc = max(1, min(_effective_max_concurrency(config), 64))
        _, env_overrides = strata_serve_config(
            engine,
            model_path,
            port,
            config,
            model=active_model,
            dflash2=dflash2,
        )
        venv_py = engine.source_dir / ".venv" / "bin" / "python"
        py_bin = str(venv_py) if venv_py.is_file() else sys.executable
        server_py = engine.source_dir / "terminal" / "serve" / "server.py"
        cfg_file = strata_config_path or (
            engine.source_dir / f"strata-serve-{config.strata_preset}.json"
        )
        cmd = [
            py_bin,
            str(server_py),
            "--engine",
            "strata",
            "--config",
            str(cfg_file),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--parallel",
            str(max_conc),
        ]
        return cmd, active_model.key, env_overrides

    if name == "omlx":
        base_dir = omlx_base_dir or (config.paths.home / "omlx-base" / active_model.key)
        models_dir = omlx_models_dir or (config.paths.home / "omlx-models" / active_model.key)
        ssd_dir = omlx_ssd_dir or (base_dir / "ssd-cache")
        cmd = [
            exe,
            "serve",
            "--headless",
            "--no-hf-cache",
            "--model-dir",
            str(models_dir),
            "--base-path",
            str(base_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if config.align_concurrency:
            max_conc = max(1, min(_effective_max_concurrency(config), 32))
            cmd.extend(["--max-concurrent-requests", str(max_conc)])
        if prefix_cache:
            cmd.extend([
                "--paged-ssd-cache-dir",
                str(ssd_dir),
                "--paged-ssd-cache-max-size",
                config.omlx_ssd_cache_quota,
                "--hot-cache-max-size",
                config.omlx_hot_cache_size,
            ])
            if config.omlx_ssd_cache or "agentx" in config.suites:
                cmd.append("--hot-cache-write-through")
        else:
            cmd.append("--no-cache")
        return cmd, active_model.key, {"OMLX_BASE_PATH": str(base_dir)}

    if name == "kapitsa":
        home_dir = kapitsa_home_dir or (config.paths.home / "kapitsa-home" / active_model.key)
        cmd = [
            exe,
            "serve",
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--private",
            "--local",
            "--idle-unload",
            "0",
            "--model-id",
            active_model.key,
            "--context",
            str(config.context_length),
        ]
        if config.align_concurrency:
            max_conc = max(1, min(_effective_max_concurrency(config), 16))
            cmd.extend(["--slots", str(max_conc)])
        if dflash2 and draft_path is not None:
            cmd.extend(["--dflash", str(draft_path)])
        elif dflash2:
            # Models with built-in MTP heads (e.g. Qwen4) reject external block drafters;
            # pass `--dflash none` without `--spec 0` so Kapitsa uses its built-in MTP head.
            cmd.extend(["--dflash", "none"])
        else:
            cmd.extend(["--dflash", "none", "--spec", "0"])
        if config.kapitsa_profile is not None:
            cmd.extend(["--profile", config.kapitsa_profile])
        if prefix_cache and "agentx" in config.suites:
            cmd.extend(["--disk-cache", config.kapitsa_disk_cache])
        else:
            cmd.extend(["--disk-cache", "0"])
        env_overrides: dict[str, str] = {
            "KAPITSA_HOME": str(home_dir),
            "KAPITSA_NO_PROMPT": "1",
        }
        if config.kapitsa_kv_int8:
            env_overrides["NI_KV_I8"] = "1"
        return cmd, active_model.key, env_overrides

    if name == "inferrax":
        cmd = [
            exe,
            "serve",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--model-name",
            active_model.key,
            "--max-model-len",
            str(config.context_length),
            "--plain",
        ]
        if config.align_concurrency:
            max_conc = max(1, min(_effective_max_concurrency(config), 64))
            cmd.extend(["--cc", str(max_conc)])
        if config.inferrax_quant is not None:
            cmd.extend(["--quant", config.inferrax_quant])
        if config.inferrax_expert_cache_mib is not None:
            cmd.extend(["--expert-cache-mib", str(config.inferrax_expert_cache_mib)])
        if config.inferrax_kv_cache is not None:
            cmd.extend(["--kv-cache", config.inferrax_kv_cache])
        if not prefix_cache:
            cmd.extend(["--prefix-cache-entries", "0"])
        if dflash2:
            if draft_path is not None:
                cmd.extend(["--draft", str(draft_path)])
                if config.inferrax_lookahead is not None:
                    cmd.extend(["--lookahead", str(config.inferrax_lookahead)])
            else:
                lookahead = config.inferrax_lookahead if config.inferrax_lookahead is not None else 3
                cmd.extend(["--lookahead", str(lookahead)])
        else:
            lookahead = config.inferrax_lookahead if config.inferrax_lookahead is not None else 0
            cmd.extend(["--lookahead", str(lookahead)])
        return cmd, active_model.key, {}

    raise ValueError(f"unsupported engine: {name}")


def _compact_server_flags(cmd: list[str]) -> str:
    """Return non-path server flags from `cmd` for concise alignment tables."""

    path_flags = {
        "--model",
        "--model-dir",
        "--draft-model",
        "--draft",
        "--speculative",
        "--mmproj",
        "--ple",
        "--gguf-shard",
        "--drafter",
        "-m",
        "-md",
        "--host",
        "--port",
        "--prefix-cache-cold-dir",
        "--base-path",
        "--paged-ssd-cache-dir",
        "--cache-dir",
        "--prefix-cache-dir",
    }
    out: list[str] = []
    idx = 1
    while idx < len(cmd):
        tok = cmd[idx]
        if tok in ("serve", "server"):
            idx += 1
            continue
        if tok in path_flags:
            idx += 2
            continue
        if tok.startswith("-"):
            if idx + 1 < len(cmd) and not cmd[idx + 1].startswith("-"):
                out.append(f"{tok} {cmd[idx + 1]}")
                idx += 2
            else:
                out.append(tok)
                idx += 1
            continue
        idx += 1
    return " ".join(out) if out else "(factory defaults)"


def describe_arm_alignment(
    engine_name: str,
    model_key: str,
    cmd: list[str],
    config: BenchConfig,
    prefix_cache: bool,
    *,
    dflash2: bool = False,
) -> dict[str, str]:
    """Summarize resolved precision, acceleration, cache, and concurrency alignment."""

    model_spec = MODEL_CATALOG.get(model_key)
    is_sparse_moe = model_spec.is_sparse_moe if model_spec is not None else False
    has_gdn_state = model_spec.has_gdn_cached_state if model_spec is not None else (not is_sparse_moe)
    kapitsa_default_prof = model_spec.kapitsa_default_profile if model_spec is not None else "precise"
    max_conc = _effective_max_concurrency(config)
    prefix_str = "on" if prefix_cache else "off"
    policy = resolve_decoding_policy(engine_name, model_spec, config, dflash2=dflash2)

    if engine_name == "genie":
        is_decision = bool(model_spec and model_spec.is_decision_model)
        is_asr = bool(model_spec and model_spec.is_asr_model)
        kv = config.genie_kv_format or "bf16"
        act = (
            config.genie_activation_format
            if config.genie_activation_format is not None
            else ("auto (planner)" if is_decision else "bf16")
        )
        cached_state = "n/a" if not has_gdn_state else (config.genie_cached_state_format or "exact")
        state_desc = "n/a" if not has_gdn_state else f"fp32 live / {cached_state} cached"
        ane = (
            "off (--no-ane-accelerate)"
            if config.genie_no_ane_accelerate
            else ("off (sparse-MoE)" if is_sparse_moe else "auto (Apple9+ Roofline)")
        )
        conc = str(max(1, min(max_conc, 8))) if config.align_concurrency else "default (8)"
        if (
            is_decision
            and kv == "bf16"
            and config.genie_activation_format is None
            and cached_state in ("exact", "n/a")
        ):
            basis = "factory (bf16 KV / auto planner act" + (
                " / GPU-only)" if config.genie_no_ane_accelerate else ")"
            )
        elif kv == "bf16" and act == "bf16" and cached_state in ("exact", "n/a"):
            basis = "factory (bf16 KV / bf16 act" + (
                " / GPU-only)" if config.genie_no_ane_accelerate else ")"
            )
        elif kv == "int8" and act == "int8" and cached_state in ("int8", "n/a"):
            basis = (
                "splash config (int8 KV / int8 W4A8 act)"
                if not has_gdn_state
                else "splash config (int8 KV / int8 W4A8 act / int8 cached state)"
            )
        else:
            parts = [f"{kv} KV", f"{act} act"]
            if has_gdn_state:
                parts.append(f"{cached_state} cached state")
            if config.genie_no_ane_accelerate:
                parts.append("GPU-only")
            basis = f"custom ({' / '.join(parts)})"
        out = {
            "config_basis": basis,
            "kv_format": kv,
            "state_format": state_desc,
            "activation_format": act,
            "verify_rows": (
                "n/a (decision)" if is_decision else ("n/a (asr)" if is_asr else "adaptive")
            ),
            "ane": ane,
            "prefix_cache": (
                f"on (RAM + SSD {config.genie_prefix_cache_disk_quota})"
                if (prefix_cache and config.genie_prefix_cache_cold)
                else prefix_str
            ),
            "concurrency": conc,
            "flags": _compact_server_flags(cmd),
        }
        if policy is not None:
            out["decoding_policy"] = str(policy["label"])
            out["config_basis"] = f"{basis} [{policy['label']}]"
        return out

    if engine_name == "dllm.cpp":
        is_self = "--spec-type" in cmd and "self" in cmd
        conc_desc = (
            "1 (c=1, T=0 required for --spec-type self)"
            if is_self
            else (str(max_conc) if config.align_concurrency else "default (1)")
        )
        policy_label = str(policy["label"]) if policy is not None else ("self-spec (entropy, e=6)" if is_self else "AR")
        basis = f"factory (f16 KV / Metal GPU / {policy_label})"
        return {
            "config_basis": basis,
            "kv_format": "f16",
            "state_format": "fp32 live (native)" if has_gdn_state else "n/a",
            "activation_format": "default",
            "verify_rows": policy_label,
            "ane": "off (Metal GPU)",
            "prefix_cache": prefix_str if prefix_cache else "off (-cram 0 -sps 0)",
            "concurrency": conc_desc,
            "decoding_policy": policy_label,
            "flags": _compact_server_flags(cmd),
        }

    if engine_name == "splash":
        kv = "bf16" if config.splash_aligned else "int8"
        act = "bf16" if config.splash_aligned else "auto (W4A8 on M5+)"
        verify = "all" if config.splash_aligned else "auto"
        state_desc = (
            "n/a"
            if (is_sparse_moe or not has_gdn_state)
            else ("fp32 live / exact cached" if config.splash_aligned else "fp32 live / int8 cached")
        )
        ane = (
            "off (sparse-MoE)"
            if is_sparse_moe
            else ("off (--disable-ane)" if config.splash_disable_ane else "auto")
        )
        conc = str(max(1, min(max_conc, 8))) if config.align_concurrency else "default (4)"
        if config.splash_aligned and (config.splash_disable_ane or is_sparse_moe):
            basis = (
                "genie config (bf16 KV / bf16 act / verify-rows all / GPU-only)"
                if not has_gdn_state
                else "genie config (bf16 KV / fp32 state / exact cached / bf16 act / verify-rows all / GPU-only)"
            )
        elif config.splash_aligned:
            basis = "aligned precision + ANE (bf16 KV / bf16 act / verify-rows all / ANE auto)"
        elif config.splash_disable_ane and not is_sparse_moe:
            basis = "factory + GPU-only (int8 KV / auto W4A8 / int8 cached / auto rows / GPU-only)"
        else:
            basis = (
                "factory (int8 KV / auto W4A8 / auto rows)"
                if not has_gdn_state
                else "factory (int8 KV / auto W4A8 / int8 cached / auto rows / ANE auto)"
            )
        return {
            "config_basis": basis,
            "kv_format": kv,
            "state_format": state_desc,
            "activation_format": act,
            "verify_rows": verify,
            "ane": ane,
            "prefix_cache": prefix_str if prefix_cache else "disk off (--max-cache-disk 0)",
            "concurrency": conc,
            "flags": _compact_server_flags(cmd),
        }

    if engine_name == "strata":
        preset = config.strata_preset
        if preset == "m5-fast":
            kv = "fp8"
            act = "int8 + Q8/SF4 (lossy)"
            basis = "M5 FAST (.strata INT8 + FP8 KV + Q8/SF4, lossy)"
        elif preset == "m5-exact":
            kv = "fp16"
            act = "bf16"
            basis = "M5 EXACT (.strata exact preset, fp16 KV)"
        else:
            kv = "fp16"
            act = "bf16"
            basis = "factory (.strata SQv2-20, fp16 KV)"
        return {
            "config_basis": basis,
            "kv_format": kv,
            "state_format": "n/a",
            "activation_format": act,
            "verify_rows": "bundled" if preset == "m5-fast" else "off",
            "ane": "off (pure GPU)",
            "prefix_cache": "no cross-req radix",
            "concurrency": str(max(1, min(max_conc, 64))),
            "flags": _compact_server_flags(cmd),
        }

    if engine_name == "omlx":
        kv = config.omlx_kv_format or "bf16"
        act = "int8 (a8 prefill)" if config.omlx_a8_prefill else "bf16"
        ane = "on (qwen35 ANE)" if config.omlx_ane_prefill else "off (factory)"
        conc = str(max(1, min(max_conc, 32))) if config.align_concurrency else "default (8)"
        state_desc = "n/a" if is_sparse_moe else "fp32/bf16 (mlx-lm)"
        if prefix_cache:
            wt = " + write-through" if (config.omlx_ssd_cache or "agentx" in config.suites) else ""
            pc_desc = f"on (hot {config.omlx_hot_cache_size} + SSD {config.omlx_ssd_cache_quota}{wt})"
        else:
            pc_desc = "off (--no-cache)"
        if kv == "bf16" and not config.omlx_a8_prefill and not config.omlx_ane_prefill:
            basis = f"factory ({kv} KV / bf16 act / spec={config.omlx_spec_method})"
        else:
            basis = f"custom ({kv} KV / {act} / spec={config.omlx_spec_method})"
        return {
            "config_basis": basis,
            "kv_format": kv,
            "state_format": state_desc,
            "activation_format": act,
            "verify_rows": config.omlx_spec_method,
            "ane": ane,
            "prefix_cache": pc_desc,
            "concurrency": conc,
            "flags": _compact_server_flags(cmd),
        }

    if engine_name == "kapitsa":
        prof = config.kapitsa_profile or kapitsa_default_prof
        kv = "int8 (NI_KV_I8=1)" if config.kapitsa_kv_int8 else "fp16"
        conc = str(max(1, min(max_conc, 16))) if config.align_concurrency else "default (4)"
        pc_desc = (
            f"on (slot RAM + SSD {config.kapitsa_disk_cache})"
            if (prefix_cache and "agentx" in config.suites)
            else ("on (slot RAM)" if prefix_cache else "off (disk 0)")
        )
        if config.kapitsa_profile is None and not config.kapitsa_kv_int8:
            basis = f"factory ({prof} / {kv} KV)"
        else:
            basis = f"custom ({prof} / {kv} KV)"
        flags = _compact_server_flags(cmd)
        if config.kapitsa_kv_int8:
            flags = f"NI_KV_I8=1 {flags}"
        return {
            "config_basis": basis,
            "kv_format": kv,
            "state_format": "fp32 live / exact cached" if not is_sparse_moe else "n/a",
            "activation_format": "fast (Metal 4)" if prof == "fast" else "bf16",
            "verify_rows": "KFlash tree",
            "ane": "auto (dense M1/M2/M4)" if not is_sparse_moe else "off (sparse-MoE)",
            "prefix_cache": pc_desc,
            "concurrency": conc,
            "flags": flags,
        }

    if engine_name == "inferrax":
        kv = config.inferrax_kv_cache or "fp16"
        quant = config.inferrax_quant or "native"
        conc = str(max(1, min(max_conc, 64))) if config.align_concurrency else "default (8)"
        pc_desc = "on (4 slots)" if prefix_cache else "off (--prefix-cache-entries 0)"
        exp_desc = (
            f"SLRU {config.inferrax_expert_cache_mib} MiB"
            if config.inferrax_expert_cache_mib is not None
            else "SLRU auto"
        )
        if config.inferrax_quant is None and config.inferrax_kv_cache is None and config.inferrax_expert_cache_mib is None:
            basis = f"factory ({kv} KV / {quant} weights / {exp_desc})"
        else:
            basis = f"custom ({kv} KV / {quant} weights / {exp_desc})"
        return {
            "config_basis": basis,
            "kv_format": kv,
            "state_format": "fp32 live" if has_gdn_state else "n/a",
            "activation_format": "auto",
            "verify_rows": "mtp"
            if (model_spec and model_spec.inferrax_uses_mtp and not any(a == "--draft" for a in cmd))
            else "dflash2",
            "ane": "off (Metal GPU)",
            "prefix_cache": pc_desc,
            "concurrency": conc,
            "flags": _compact_server_flags(cmd),
        }

    repo = ENGINE_REPOS.get(engine_name)
    kv_default = repo.kv_cache_default if repo else "unknown"
    conc_default = repo.default_concurrency if repo else "unknown"
    conc = str(max_conc) if (config.align_concurrency and engine_name in ("llama.cpp", "mlx-lm", "mlx-vlm", "mlx-dspark")) else conc_default
    return {
        "config_basis": f"factory ({kv_default})",
        "kv_format": kv_default,
        "state_format": "default",
        "activation_format": "default",
        "verify_rows": "default",
        "ane": "off",
        "prefix_cache": prefix_str,
        "concurrency": conc,
        "flags": _compact_server_flags(cmd),
    }


def wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: float) -> str | None:
    """Poll GET /v1/models until HTTP 200 and return the advertised model id if present."""

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"engine server exited early with status {proc.returncode}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            if resp.status == 200:
                advertised: str | None = None
                try:
                    data = json.loads(body.decode("utf-8"))
                    items = data.get("data") or []
                    if items and isinstance(items[0], dict) and "id" in items[0]:
                        advertised = str(items[0]["id"])
                except (ValueError, KeyError, TypeError):
                    pass
                # Servers with async background startup preload (e.g. mlx-vlm)
                # expose /health with preload_in_progress / model_ready before
                # /v1/chat/completions stops returning 503.
                try:
                    hconn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                    hconn.request("GET", "/health")
                    hresp = hconn.getresponse()
                    hbody = hresp.read()
                    hconn.close()
                    if hresp.status == 503:
                        time.sleep(0.25)
                        continue
                    if hresp.status == 200:
                        hdata = json.loads(hbody.decode("utf-8"))
                        if isinstance(hdata, dict) and (
                            hdata.get("preload_in_progress") is True
                            or hdata.get("model_ready") is False
                        ):
                            time.sleep(0.25)
                            continue
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                return advertised
        except OSError:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"server on 127.0.0.1:{port} did not become ready within {timeout_s:.0f}s")


_RUSAGE_INFO_V4 = 4


class _RUsageInfoV4(ctypes.Structure):
    """Exact 1:1 mirror of Darwin `<sys/resource.h>` `struct rusage_info_v4` (296 bytes)."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


def _verify_rusage_info_v4_layout() -> None:
    """Enforce Darwin `<sys/resource.h>` `rusage_info_v4` ABI layout even under `python -O`."""

    size = ctypes.sizeof(_RUsageInfoV4)
    if size != 296:
        raise RuntimeError(f"unexpected rusage_info_v4 size: {size} (expected 296)")
    expected_offsets = (
        ("ri_wired_size", 56),
        ("ri_resident_size", 64),
        ("ri_phys_footprint", 72),
        ("ri_lifetime_max_phys_footprint", 240),
        ("ri_interval_max_phys_footprint", 280),
    )
    for field_name, expected in expected_offsets:
        actual = getattr(_RUsageInfoV4, field_name).offset
        if actual != expected:
            raise RuntimeError(
                f"unexpected rusage_info_v4 offset for {field_name}: {actual} (expected {expected})"
            )


if sys.platform == "darwin":
    _verify_rusage_info_v4_layout()


@dataclass(frozen=True)
class ProcessFootprint:
    """Snapshot of one process's physical memory footprint from XNU `RUSAGE_INFO_V4`."""

    phys_footprint_bytes: int
    max_lifetime_phys_footprint_bytes: int
    max_interval_phys_footprint_bytes: int
    resident_bytes: int
    wired_bytes: int


def _load_darwin_libsystem() -> tuple[ctypes.CDLL | None, object | None, object | None]:
    if sys.platform != "darwin":
        return None, None, None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    except OSError:
        return None, None, None

    proc_pid_rusage_fn = getattr(lib, "proc_pid_rusage", None)
    if proc_pid_rusage_fn is not None:
        proc_pid_rusage_fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        proc_pid_rusage_fn.restype = ctypes.c_int

    # Undocumented Darwin SPI exported by `libsystem_kernel.tbd` (not in public
    # `<libproc.h>`). Probe dynamically and fall back to polling if absent.
    reset_interval_fn = getattr(lib, "proc_reset_footprint_interval", None)
    if reset_interval_fn is not None:
        reset_interval_fn.argtypes = [ctypes.c_int]
        reset_interval_fn.restype = ctypes.c_int

    return lib, proc_pid_rusage_fn, reset_interval_fn


_DARWIN_LIBSYSTEM, _PROC_PID_RUSAGE, _PROC_RESET_FOOTPRINT_INTERVAL = _load_darwin_libsystem()


def darwin_interval_reset_available() -> bool:
    """Return True if Darwin's `proc_reset_footprint_interval` SPI symbol is present."""

    return _PROC_RESET_FOOTPRINT_INTERVAL is not None


def sample_pid_footprint(pid: int) -> ProcessFootprint | None:
    """Query `proc_pid_rusage(pid, RUSAGE_INFO_V4)` for a same-UID process on macOS."""

    if pid <= 0 or _PROC_PID_RUSAGE is None:
        return None
    info = _RUsageInfoV4()
    rc = _PROC_PID_RUSAGE(int(pid), _RUSAGE_INFO_V4, ctypes.byref(info))
    if rc != 0:
        return None
    return ProcessFootprint(
        phys_footprint_bytes=int(info.ri_phys_footprint),
        max_lifetime_phys_footprint_bytes=int(info.ri_lifetime_max_phys_footprint),
        max_interval_phys_footprint_bytes=int(info.ri_interval_max_phys_footprint),
        resident_bytes=int(info.ri_resident_size),
        wired_bytes=int(info.ri_wired_size),
    )


def reset_pid_footprint_interval(pid: int) -> bool:
    """Reset XNU `ri_interval_max_phys_footprint` for `pid` via Darwin SPI (False if unsupported/failed)."""

    if pid <= 0 or _PROC_RESET_FOOTPRINT_INTERVAL is None:
        return False
    return int(_PROC_RESET_FOOTPRINT_INTERVAL(int(pid))) == 0


def _sample_tree_rss_and_pids(pid: int) -> tuple[list[int], int]:
    """Return `(tree_pids, total_rss_kib)` for `pid` plus all live descendants."""

    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,rss="], text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError, TypeError):
        return ([], 0)

    rss_by_pid: dict[int, int] = {}
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            proc_pid = int(parts[0])
            parent_pid = int(parts[1])
            rss_kib = int(parts[2])
        except ValueError:
            continue
        rss_by_pid[proc_pid] = rss_kib
        children.setdefault(parent_pid, []).append(proc_pid)

    if pid not in rss_by_pid:
        return ([], 0)

    tree_pids: list[int] = []
    total_kib = 0
    stack = [pid]
    visited: set[int] = set()
    while stack:
        curr = stack.pop()
        if curr in visited:
            continue
        visited.add(curr)
        tree_pids.append(curr)
        total_kib += rss_by_pid.get(curr, 0)
        stack.extend(children.get(curr, ()))
    return (tree_pids, total_kib)


def sample_rss_kib(pid: int) -> int:
    """Return total RSS in KiB for `pid` plus all descendant processes (0 if exited)."""

    _, total_kib = _sample_tree_rss_and_pids(pid)
    return total_kib


_DEFAULT_SAMPLE_RSS_KIB = sample_rss_kib


class MemoryTracker:
    """Process-tree RSS and XNU `RUSAGE_INFO_V4` `phys_footprint` tracker.

    Tracks both `ps` RSS (which captures clean file-backed `mmap` weight pages
    excluded from XNU `phys_footprint`) and `RUSAGE_INFO_V4` `phys_footprint`
    (which captures wired Metal/IOGPU UMA buffers omitted from `ps` RSS).

    Multi-worker interval watermark note: XNU tracks
    `ri_interval_max_phys_footprint` per process rather than across a process
    group. For single-process servers (`genie`, `llama.cpp`, `mlx-lm`), the
    interval peak is exact. For multi-worker process trees, summing per-PID
    interval maxima across live and exited descendants is a **conservative upper
    bound** on simultaneous peak footprint because workers may peak at slightly
    different instants.
    """

    def __init__(
        self,
        root_pid: int,
        *,
        query_footprint_fn: Callable[[int], ProcessFootprint | None] | None = None,
        reset_interval_fn: Callable[[int], bool] | None = None,
        discover_tree_fn: Callable[[int], tuple[list[int], int]] | None = None,
        interval_reset_available: bool | None = None,
    ) -> None:
        self.root_pid = int(root_pid)
        self._query_footprint = query_footprint_fn or sample_pid_footprint
        if reset_interval_fn is not None:
            self._reset_interval: Callable[[int], bool] | None = reset_interval_fn
            self.interval_reset_supported = (
                True if interval_reset_available is None else bool(interval_reset_available)
            )
        else:
            if interval_reset_available is False or not darwin_interval_reset_available():
                self._reset_interval = None
                self.interval_reset_supported = False
            else:
                self._reset_interval = reset_pid_footprint_interval
                self.interval_reset_supported = True
        self._discover_tree = discover_tree_fn

        self.peak_rss_kib: int = 0
        self.load_peak_phys_footprint_bytes: int | None = None
        self._ever_sampled_footprint: bool = False
        self._overall_steady_peak_bytes: int = 0
        self._suite_polled_peak_bytes: int = 0
        self._suite_pid_interval_max: dict[int, int] = {}
        self._load_pid_lifetime_max: dict[int, int] = {}

    def _discover(self) -> tuple[list[int], int]:
        if self._discover_tree is not None:
            return self._discover_tree(self.root_pid)
        if sample_rss_kib is not _DEFAULT_SAMPLE_RSS_KIB:
            # Preserve unit tests that monkey-patch `bench.runner.sample_rss_kib`
            # (and often also patch `subprocess.Popen`) without shelling out to `ps`.
            rss_kib = sample_rss_kib(self.root_pid)
            return ([self.root_pid] if self.root_pid > 0 else [], rss_kib)
        return _sample_tree_rss_and_pids(self.root_pid)

    def poll(self) -> int:
        """Sample live tree RSS (KiB) and `RUSAGE_INFO_V4` footprint watermarks."""

        pids, rss_kib = self._discover()
        self.peak_rss_kib = max(self.peak_rss_kib, rss_kib)

        live_footprint_sum = 0
        sampled_any = False
        for pid in pids:
            fp = self._query_footprint(pid)
            if fp is None:
                continue
            sampled_any = True
            self._ever_sampled_footprint = True
            live_footprint_sum += fp.phys_footprint_bytes
            prev_interval = self._suite_pid_interval_max.get(pid, 0)
            self._suite_pid_interval_max[pid] = max(
                prev_interval, fp.max_interval_phys_footprint_bytes, fp.phys_footprint_bytes
            )
            prev_life = self._load_pid_lifetime_max.get(pid, 0)
            self._load_pid_lifetime_max[pid] = max(
                prev_life, fp.max_lifetime_phys_footprint_bytes, fp.phys_footprint_bytes
            )

        if sampled_any:
            self._suite_polled_peak_bytes = max(
                self._suite_polled_peak_bytes, live_footprint_sum
            )
        return rss_kib

    def sample_rss_kib(self) -> int:
        """Callback-compatible wrapper for `sample_rss_fn` that also updates footprint."""

        return self.poll()

    def _reset_live_intervals(self, pids: list[int]) -> None:
        if not self.interval_reset_supported or self._reset_interval is None:
            return
        if not pids:
            return
        any_succeeded = False
        any_failed = False
        for pid in pids:
            if self._reset_interval(pid):
                any_succeeded = True
            else:
                any_failed = True
        if any_failed and not any_succeeded:
            # SPI failed across all live processes; degrade cleanly to polling peak.
            self.interval_reset_supported = False

    def capture_load_peak_and_reset(self) -> float | None:
        """Capture `load_peak_phys_footprint_bytes` from `ri_lifetime_max_phys_footprint`
        right after server readiness, then reset per-PID interval watermarks."""

        pids, rss_kib = self._discover()
        self.peak_rss_kib = max(self.peak_rss_kib, rss_kib)

        sampled_any = False
        for pid in pids:
            fp = self._query_footprint(pid)
            if fp is None:
                continue
            sampled_any = True
            self._ever_sampled_footprint = True
            prev_life = self._load_pid_lifetime_max.get(pid, 0)
            self._load_pid_lifetime_max[pid] = max(
                prev_life, fp.max_lifetime_phys_footprint_bytes, fp.phys_footprint_bytes
            )

        if sampled_any or self._load_pid_lifetime_max:
            self.load_peak_phys_footprint_bytes = sum(self._load_pid_lifetime_max.values())

        self._reset_live_intervals(pids)
        self._suite_polled_peak_bytes = 0
        self._suite_pid_interval_max.clear()
        return self.load_peak_phys_footprint_gib()

    def current_suite_peak_phys_footprint_bytes(self) -> int | None:
        """Return peak physical footprint (bytes) observed during the current sub-suite."""

        self.poll()
        if not self._ever_sampled_footprint:
            return None
        if self.interval_reset_supported and self._suite_pid_interval_max:
            # Conservative upper bound across multi-worker trees; exact for single-PID servers.
            interval_sum = sum(self._suite_pid_interval_max.values())
            return max(self._suite_polled_peak_bytes, interval_sum)
        return self._suite_polled_peak_bytes

    def current_suite_peak_phys_footprint_gib(self) -> float | None:
        peak = self.current_suite_peak_phys_footprint_bytes()
        if peak is None:
            return None
        return round(peak / (1024 ** 3), 2)

    def begin_sub_suite(self) -> None:
        """Fold the previous sub-suite's peak into overall steady peak and reset interval."""

        prev_peak = self.current_suite_peak_phys_footprint_bytes()
        if prev_peak is not None:
            self._overall_steady_peak_bytes = max(self._overall_steady_peak_bytes, prev_peak)
        pids, _ = self._discover()
        self._reset_live_intervals(pids)
        self._suite_polled_peak_bytes = 0
        self._suite_pid_interval_max.clear()

    def load_peak_phys_footprint_gib(self) -> float | None:
        if self.load_peak_phys_footprint_bytes is None:
            return None
        return round(self.load_peak_phys_footprint_bytes / (1024 ** 3), 2)

    def overall_peak_phys_footprint_gib(self) -> float | None:
        """Return `max(load_peak, steady_peak)` across the entire server run in GiB."""

        current = self.current_suite_peak_phys_footprint_bytes()
        if not self._ever_sampled_footprint:
            return None
        peak_bytes = max(
            self._overall_steady_peak_bytes,
            current or 0,
            self.load_peak_phys_footprint_bytes or 0,
        )
        return round(peak_bytes / (1024 ** 3), 2)


def send_chat_stream(
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float,
    suite: str,
    rep: int,
    *,
    include_usage: bool = False,
    cache_salt: str | None = None,
    messages: list[dict] | None = None,
) -> RequestSample:
    """Send one streaming POST /v1/chat/completions and time TTFT and EOF."""

    body_obj: dict = {
        "model": model_id,
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if include_usage:
        body_obj["stream_options"] = {"include_usage": True}
    if cache_salt:
        body_obj["cache_salt"] = cache_salt
    payload = json.dumps(body_obj).encode("utf-8")

    resp = None
    conn = None
    t_start = 0
    for attempt in range(4):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
        t_start = time.monotonic_ns()
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
            break
        except (BrokenPipeError, ConnectionResetError, ConnectionRefusedError, http.client.RemoteDisconnected):
            conn.close()
            if attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))
    assert conn is not None and resp is not None
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        if messages is not None and is_vision_unsupported_error(resp.status, err):
            raise VisionUnsupportedError(
                f"HTTP {resp.status} vision unsupported from /v1/chat/completions: {err[:300]}"
            )
        raise RuntimeError(f"HTTP {resp.status} from /v1/chat/completions: {err[:300]}")

    t_first: int | None = None
    chunks: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = ""

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            event = json.loads(data_str)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("error"):
            err_obj = event["error"]
            err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
            conn.close()
            if messages is not None and is_vision_unsupported_error(400, str(err_msg)):
                raise VisionUnsupportedError(f"SSE vision unsupported: {str(err_msg)[:300]}")
            raise RuntimeError(f"SSE error from /v1/chat/completions: {str(err_msg)[:300]}")
        usage = event.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
            completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
        choices = event.get("choices") or []
        if choices and isinstance(choices[0], dict):
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            piece = (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
                or ""
            )
            if piece:
                if t_first is None:
                    t_first = time.monotonic_ns()
                chunks.append(str(piece))

    t_eof = time.monotonic_ns()
    conn.close()

    if t_first is None:
        t_first = t_eof
    ttft_ms = (t_first - t_start) / 1e6
    eof_ms = (t_eof - t_start) / 1e6
    if completion_tokens == 0:
        completion_tokens = len(chunks)
    if prompt_tokens == 0:
        prompt_tokens = max(1, len(prompt) // 4)

    prefill_tok_s = (prompt_tokens / (ttft_ms / 1000.0)) if ttft_ms > 0 else 0.0
    decode_s = max(0.0, (eof_ms - ttft_ms) / 1000.0)
    decode_tok_s = ((completion_tokens - 1) / decode_s) if completion_tokens > 1 and decode_s > 0 else 0.0

    return RequestSample(
        suite=suite,
        rep=rep,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=round(ttft_ms, 3),
        eof_ms=round(eof_ms, 3),
        prefill_tok_s=round(prefill_tok_s, 2),
        decode_tok_s=round(decode_tok_s, 2),
        finish_reason=finish_reason or "unknown",
        text_prefix="".join(chunks)[:120],
    )


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _safe_log_slug(text: str) -> str:
    cleaned = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_", "."):
            cleaned.append(ch)
        elif ch == "+":
            cleaned.append("-plus-")
        elif ch in (" ", "/"):
            cleaned.append("-")
    return "".join(cleaned).strip("-") or "arm"


def benchmark_engine(
    engine: BuiltEngine,
    model_path: Path | None,
    config: BenchConfig,
    log_dir: Path,
    model: ModelSpec | None = None,
    arm: BenchArm | None = None,
) -> dict:
    """Launch one engine server arm, execute requested suites, and return structured metrics."""

    active_model = model or config.model
    active_arm = arm or BenchArm(
        engine=engine.name,
        variant="baseline",
        display_name=engine.name,
        dflash2=False,
        model_path=model_path,
        draft_path=None,
    )

    repo_meta = ENGINE_REPOS.get(engine.name)
    row_base = {
        "model": active_model.key,
        "model_display_name": active_model.display_name,
        "engine": engine.name,
        "variant": active_arm.variant,
        "display_name": active_arm.display_name,
        "dflash2": active_arm.dflash2,
        "git_sha": engine.git_sha,
        "version": engine.version_text,
        "kv_cache": repo_meta.kv_cache_default if repo_meta else "unknown",
        "default_concurrency": repo_meta.default_concurrency if repo_meta else "unknown",
        "align_concurrency": config.align_concurrency,
        "model_path": str(model_path) if model_path is not None else None,
        "draft_path": str(active_arm.draft_path) if active_arm.draft_path is not None else None,
    }

    if active_arm.skip_reason:
        print(f"[bench] skipping ({active_model.key}) {active_arm.display_name}: {active_arm.skip_reason}")
        return {
            **row_base,
            "status": "skipped",
            "skip_reason": active_arm.skip_reason,
            "metrics": {},
            "samples": [],
        }

    if model_path is None:
        reason = f"no model path resolved for {engine.name} ({active_model.key})"
        print(f"[bench] skipping ({active_model.key}) {active_arm.display_name}: {reason}")
        return {
            **row_base,
            "status": "skipped",
            "skip_reason": reason,
            "metrics": {},
            "samples": [],
        }

    allowed_suites, rejected_suites = partition_suites_for_model(active_model, config.suites)
    if not active_model.is_decision_model and not active_model.is_asr_model and rejected_suites:
        if any(s in DECISION_SUITES for s in rejected_suites):
            raise ValueError(
                f"decision suite(s) {rejected_suites} are not supported on non-decision model {active_model.key!r}"
            )
        raise ValueError(
            f"ASR suite(s) {rejected_suites} are not supported on non-ASR model {active_model.key!r}"
        )
    if active_model.is_decision_model and rejected_suites:
        print(
            f"[bench] skipping generative-only suite(s) {rejected_suites} for decision model {active_model.key!r}"
        )
        if not allowed_suites:
            return {
                **row_base,
                "status": "skipped",
                "skip_reason": (
                    f"decision model {active_model.key!r} does not support generative-only suite(s): "
                    f"{', '.join(rejected_suites)}"
                ),
                "metrics": {},
                "samples": [],
            }
    if active_model.is_asr_model and rejected_suites:
        print(
            f"[bench] skipping generative-only suite(s) {rejected_suites} for ASR model {active_model.key!r}"
        )
        if not allowed_suites:
            return {
                **row_base,
                "status": "skipped",
                "skip_reason": (
                    f"ASR model {active_model.key!r} does not support generative-only suite(s): "
                    f"{', '.join(rejected_suites)}"
                ),
                "metrics": {},
                "samples": [],
            }

    if config.prefix_cache_mode == "on":
        need_prefix_cache = True
    elif config.prefix_cache_mode == "off":
        need_prefix_cache = False
    else:
        need_prefix_cache = any(
            s in allowed_suites for s in ("cached", "multiturn", "vision", "agentx", "systemone")
        )
    vision_only = bool(config.suites) and all(s in VISION_SUITES for s in config.suites)
    if config.dry_run:
        cmd, default_model_id, env_overrides = server_command(
            engine,
            model_path,
            8000,
            config,
            prefix_cache=need_prefix_cache,
            model=active_model,
            draft_path=active_arm.draft_path,
            dflash2=active_arm.dflash2,
        )
        alignment = describe_arm_alignment(
            engine.name, active_model.key, cmd, config, need_prefix_cache, dflash2=active_arm.dflash2
        )
        policy = resolve_decoding_policy(
            engine.name, active_model, config, dflash2=active_arm.dflash2
        )
        env_prefix = " ".join(f"{k}={v}" for k, v in env_overrides.items())
        rendered = f"{env_prefix} {' '.join(cmd)}".strip()
        print(f"[bench] [dry-run] ({active_model.key}) {active_arm.display_name} $ {rendered}")
        if "agentx" in config.suites:
            agentx_base = [str(config.agentx_bin)] if config.agentx_bin else ["agentx"]
            try:
                agentx_base = resolve_agentx_command(config.agentx_bin)
            except RuntimeError:
                pass
            agentx_cmd = build_agentx_command(
                agentx_base,
                base_url="http://127.0.0.1:8000",
                served_model=default_model_id,
                tokenizer=resolve_agentx_tokenizer(model_path, active_model),
                artifact_dir=log_dir / f"agentx-{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}",
                dataset=config.agentx_dataset,
                duration_s=config.agentx_duration_s,
                concurrency=config.agentx_concurrency,
                max_context_length=config.context_length,
            )
            print(
                f"[bench] [dry-run] [agentx] ({active_model.key}) "
                f"{active_arm.display_name} $ {' '.join(agentx_cmd)}"
            )
        out_dry = {
            **row_base,
            "config_basis": alignment["config_basis"],
            "alignment": alignment,
            "server_cmd": cmd,
            "status": "dry-run",
            "skip_reason": None,
            "metrics": {},
            "samples": [],
        }
        if policy is not None:
            out_dry["decoding_policy"] = policy
        return out_dry

    log_dir.mkdir(parents=True, exist_ok=True)
    port = free_loopback_port()
    strata_cfg_path: Path | None = None
    if engine.name == "strata":
        strata_cfg_path = (
            log_dir
            / f"{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}-strata.json"
        )
        cfg_dict, _ = strata_serve_config(
            engine,
            model_path,
            port,
            config,
            model=active_model,
            dflash2=active_arm.dflash2,
        )
        strata_cfg_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    cold_cache_dir: Path | None = None
    if engine.name == "genie" and need_prefix_cache and config.genie_prefix_cache_cold:
        cold_cache_dir = (
            log_dir
            / f"prefix-cache-cold-{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}"
        )
    splash_cache_dir: Path | None = None
    if engine.name == "splash" and need_prefix_cache and "agentx" in config.suites:
        splash_cache_dir = (
            log_dir
            / f"splash-cache-{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}"
        )
    dspark_cache_dir: Path | None = None
    if engine.name == "mlx-dspark" and need_prefix_cache and "agentx" in config.suites:
        dspark_cache_dir = (
            log_dir
            / f"dspark-cache-{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}"
        )
    omlx_base_dir: Path | None = None
    omlx_models_dir: Path | None = None
    omlx_ssd_dir: Path | None = None
    kapitsa_home_dir: Path | None = None
    genie_registry_path: Path | None = None
    genie_control_socket_path: Path | None = None
    genie_sock_tmp_dir: Path | None = None
    if engine.name == "genie":
        arm_slug = f"{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}"
        if "GENIE_REGISTRY" not in os.environ:
            genie_registry_path = log_dir / f"genie-registry-{arm_slug}.json"
        if "GENIE_CONTROL_SOCKET" not in os.environ:
            sock_candidate = log_dir / f"genie-control-{arm_slug}.sock"
            # macOS sockaddr_un.sun_path limit is 104 bytes including trailing NUL.
            if len(str(sock_candidate).encode("utf-8")) < 100:
                genie_control_socket_path = sock_candidate
            else:
                genie_sock_tmp_dir = Path(tempfile.mkdtemp(prefix="genie-bench-"))
                genie_control_socket_path = genie_sock_tmp_dir / "c.sock"
    if engine.name == "kapitsa":
        arm_slug = f"{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}"
        kapitsa_home_dir = log_dir / f"kapitsa-home-{arm_slug}"
        kapitsa_home_dir.mkdir(parents=True, exist_ok=True)
    if engine.name == "omlx":
        arm_slug = f"{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}"
        omlx_base_dir = log_dir / f"omlx-base-{arm_slug}"
        omlx_models_dir = log_dir / f"omlx-models-{arm_slug}"
        omlx_ssd_dir = log_dir / f"omlx-ssd-{arm_slug}"
        omlx_base_dir.mkdir(parents=True, exist_ok=True)
        omlx_models_dir.mkdir(parents=True, exist_ok=True)
        link_path = omlx_models_dir / active_model.key
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(model_path.resolve())
        ms_payload = omlx_model_settings(
            config,
            model=active_model,
            draft_path=active_arm.draft_path,
            dflash2=active_arm.dflash2,
        )
        (omlx_base_dir / "model_settings.json").write_text(
            json.dumps(ms_payload, indent=2) + "\n", encoding="utf-8"
        )
    cmd, default_model_id, env_overrides = server_command(
        engine,
        model_path,
        port,
        config,
        prefix_cache=need_prefix_cache,
        model=active_model,
        draft_path=active_arm.draft_path,
        dflash2=active_arm.dflash2,
        strata_config_path=strata_cfg_path,
        prefix_cache_cold_dir=cold_cache_dir,
        omlx_base_dir=omlx_base_dir,
        omlx_models_dir=omlx_models_dir,
        omlx_ssd_dir=omlx_ssd_dir,
        splash_cache_dir=splash_cache_dir,
        dspark_cache_dir=dspark_cache_dir,
        kapitsa_home_dir=kapitsa_home_dir,
        genie_registry_path=genie_registry_path,
        genie_control_socket_path=genie_control_socket_path,
    )
    alignment = describe_arm_alignment(
        engine.name, active_model.key, cmd, config, need_prefix_cache, dflash2=active_arm.dflash2
    )
    policy = resolve_decoding_policy(
        engine.name, active_model, config, dflash2=active_arm.dflash2
    )
    if not engine.executable.is_file() and engine.name == "dllm.cpp":
        raise FileNotFoundError(
            f"dllm.cpp server binary not found at {engine.executable}; "
            "build llama-server from DiffuSpace/dllm.cpp or pass --engine-bin dllm.cpp=/path/to/llama-server / DLLM_CPP_BIN."
        )
    log_name = f"{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}-server.log"
    log_path = log_dir / log_name
    proc_env = {**os.environ, **env_overrides} if env_overrides else None

    samples: list[RequestSample] = []
    metrics: dict[str, float | int | str | bool] = {}
    eval_items: dict[str, list[dict]] = {}
    peak_rss_kib = 0

    with log_path.open("w", encoding="utf-8") as log_file:
        print(f"[bench] starting ({active_model.key}) {active_arm.display_name} on 127.0.0.1:{port}")
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=proc_env)
        try:
            advertised = wait_server_ready(port, proc, config.ready_timeout_s)
            model_id = advertised or default_model_id

            memory_tracker = MemoryTracker(proc.pid)
            memory_tracker.capture_load_peak_and_reset()
            peak_rss_kib = max(peak_rss_kib, memory_tracker.peak_rss_kib)

            include_usage = engine.name in ("mlx-lm", "mlx-vlm", "mlx-dspark", "splash", "omlx", "kapitsa", "inferrax")
            use_cache_salt = (engine.name == "splash") and (not need_prefix_cache)

            def _next_salt() -> str | None:
                return f"bench-{uuid.uuid4().hex}" if use_cache_salt else None

            # Warmup request (excluded from summary metrics)
            if active_model.is_decision_model:
                warmup_systemone(port, model_id, config.request_timeout_s)
            elif active_model.is_asr_model:
                warmup_asr(port, model_id, config.request_timeout_s)
            else:
                send_chat_stream(
                    port,
                    model_id,
                    "Warmup: reply with OK.",
                    4,
                    config.request_timeout_s,
                    "warmup",
                    0,
                    include_usage=include_usage,
                    cache_salt=_next_salt(),
                )
            peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

            if "prefill" in allowed_suites:
                memory_tracker.begin_sub_suite()
                for length in config.prefill_lengths:
                    ttfts: list[float] = []
                    rates: list[float] = []
                    for rep in range(1, config.reps + 1):
                        # Unique salt per rep avoids accidental prefix-cache hit during cold prefill.
                        prompt = make_prompt(length, salt=f"p{length}r{rep}")
                        sample = send_chat_stream(
                            port,
                            model_id,
                            prompt,
                            1,
                            config.request_timeout_s,
                            f"prefill_{length}",
                            rep,
                            include_usage=include_usage,
                            cache_salt=_next_salt(),
                        )
                        samples.append(sample)
                        ttfts.append(sample.ttft_ms)
                        rates.append(sample.prefill_tok_s)
                        peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                    metrics[f"prefill_{length}_ttft_ms"] = round(statistics.median(ttfts), 2)
                    metrics[f"prefill_{length}_tok_s"] = round(statistics.median(rates), 2)

            if "decode" in allowed_suites:
                memory_tracker.begin_sub_suite()
                dec_rates: list[float] = []
                dec_ttfts: list[float] = []
                prompt = (
                    "Explain how an asynchronous work-stealing runtime schedules tasks across worker threads, "
                    "including wakeups, timer wheels, and tradeoffs."
                )
                for rep in range(1, config.reps + 1):
                    sample = send_chat_stream(
                        port,
                        model_id,
                        prompt,
                        config.decode_tokens,
                        config.request_timeout_s,
                        "decode",
                        rep,
                        include_usage=include_usage,
                        cache_salt=_next_salt(),
                    )
                    samples.append(sample)
                    dec_rates.append(sample.decode_tok_s)
                    dec_ttfts.append(sample.ttft_ms)
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                metrics["decode_tok_s"] = round(statistics.median(dec_rates), 2)
                metrics["decode_ttft_ms"] = round(statistics.median(dec_ttfts), 2)
                metrics["decode_greedy_prefix"] = samples[-1].text_prefix if samples else ""

            if "cached" in allowed_suites:
                memory_tracker.begin_sub_suite()
                prompt = make_prompt(config.cached_prompt_tokens, salt="cached_replay")
                # Prime cache once, then measure replay TTFT.
                send_chat_stream(
                    port,
                    model_id,
                    prompt,
                    1,
                    config.request_timeout_s,
                    "cached_prime",
                    0,
                    include_usage=include_usage,
                )
                cached_ttfts: list[float] = []
                for rep in range(1, config.reps + 1):
                    sample = send_chat_stream(
                        port,
                        model_id,
                        prompt + f"\nFollow-up {rep}: reply OK.",
                        1,
                        config.request_timeout_s,
                        "cached",
                        rep,
                        include_usage=include_usage,
                    )
                    samples.append(sample)
                    cached_ttfts.append(sample.ttft_ms)
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                metrics["cached_ttft_ms"] = round(statistics.median(cached_ttfts), 2)

            if "concurrent" in allowed_suites:
                memory_tracker.begin_sub_suite()
                for n in config.concurrencies:
                    prompts = [
                        f"Write a short explanation of algorithm #{i} for scheduling parallel tasks."
                        for i in range(n)
                    ]
                    t0 = time.monotonic()
                    with ThreadPoolExecutor(max_workers=n) as pool:
                        futs = [
                            pool.submit(
                                send_chat_stream,
                                port,
                                model_id,
                                prompts[i],
                                config.decode_tokens,
                                config.request_timeout_s,
                                f"concurrent_{n}",
                                i + 1,
                                include_usage=include_usage,
                                cache_salt=_next_salt(),
                            )
                            for i in range(n)
                        ]
                        conc_samples = [f.result() for f in futs]
                    wall = max(1e-6, time.monotonic() - t0)
                    samples.extend(conc_samples)
                    total_out = sum(s.completion_tokens for s in conc_samples)
                    metrics[f"concurrent_{n}_agg_tok_s"] = round(total_out / wall, 2)
                    metrics[f"concurrent_{n}_p50_ms"] = round(
                        statistics.median(s.eof_ms for s in conc_samples), 2
                    )
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

            if "multiturn" in allowed_suites:
                memory_tracker.begin_sub_suite()
                mt_conc = 8
                for pct in MULTITURN_SIMILARITIES:
                    rates_1x: list[float] = []
                    for rep in range(1, config.reps + 1):
                        salt = f"mt_{pct}_1x_r{rep}"
                        turn1, turn2 = make_multiturn_prompts(pct / 100.0, salt=salt)
                        send_chat_stream(
                            port,
                            model_id,
                            turn1,
                            1,
                            config.request_timeout_s,
                            f"multiturn_{pct}_1x_prime",
                            rep,
                            include_usage=include_usage,
                        )
                        sample = send_chat_stream(
                            port,
                            model_id,
                            turn2,
                            1,
                            config.request_timeout_s,
                            f"multiturn_{pct}_1x",
                            rep,
                            include_usage=include_usage,
                        )
                        samples.append(sample)
                        rates_1x.append(sample.prefill_tok_s)
                        peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                    metrics[f"multiturn_{pct}_1x_tok_s"] = round(statistics.median(rates_1x), 2)

                    rates_8x: list[float] = []
                    walls_8x: list[float] = []
                    for rep in range(1, config.reps + 1):
                        salt = f"mt_{pct}_8x_r{rep}"
                        turn1, _ = make_multiturn_prompts(pct / 100.0, salt=salt)
                        send_chat_stream(
                            port,
                            model_id,
                            turn1,
                            1,
                            config.request_timeout_s,
                            f"multiturn_{pct}_8x_prime",
                            rep,
                            include_usage=include_usage,
                        )
                        turn2_prompts = [
                            make_multiturn_prompts(
                                pct / 100.0, salt=salt, branch_salt=f"{salt}_b{i}"
                            )[1]
                            for i in range(mt_conc)
                        ]
                        t0 = time.monotonic()
                        with ThreadPoolExecutor(max_workers=mt_conc) as pool:
                            futs = [
                                pool.submit(
                                    send_chat_stream,
                                    port,
                                    model_id,
                                    turn2_prompts[i],
                                    1,
                                    config.request_timeout_s,
                                    f"multiturn_{pct}_8x",
                                    i + 1,
                                    include_usage=include_usage,
                                )
                                for i in range(mt_conc)
                            ]
                            mt_samples = [f.result() for f in futs]
                        wall = max(1e-6, time.monotonic() - t0)
                        samples.extend(mt_samples)
                        total_prompt_tok = sum(s.prompt_tokens for s in mt_samples)
                        rates_8x.append(total_prompt_tok / wall)
                        walls_8x.append(wall)
                        peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                    metrics[f"multiturn_{pct}_8x_tok_s"] = round(statistics.median(rates_8x), 2)
                    metrics[f"multiturn_{pct}_8x_wall_s"] = round(statistics.median(walls_8x), 2)

            vision_skipped_reason: str | None = None
            if "vision" in allowed_suites or "vision_concurrent" in allowed_suites:
                memory_tracker.begin_sub_suite()
                w, h = config.vision_size
                metrics["vision_size"] = f"{w}x{h}"
                metrics["vision_prefix_cache"] = "on" if need_prefix_cache else "off"

                def _cold_vision_salt() -> str | None:
                    return f"bench-{uuid.uuid4().hex}" if engine.name == "splash" else None

                try:
                    if "vision" in allowed_suites:
                        # 1. Cold single-stream (conc=1) with unique pixel salt per rep
                        cold_ttfts: list[float] = []
                        cold_eofs: list[float] = []
                        cold_dec_rates: list[float] = []
                        cold_prompt_toks: list[int] = []
                        last_cold_prefix = ""
                        for rep in range(1, config.reps + 1):
                            png_url = png_to_data_url(
                                make_synthetic_png(w, h, salt=f"vcold_{w}x{h}_r{rep}")
                            )
                            msgs = make_vision_messages(png_url, DEFAULT_VISION_PROMPT)
                            sample = send_chat_stream(
                                port,
                                model_id,
                                DEFAULT_VISION_PROMPT,
                                config.vision_max_tokens,
                                config.request_timeout_s,
                                "vision_cold",
                                rep,
                                include_usage=include_usage,
                                cache_salt=_cold_vision_salt(),
                                messages=msgs,
                            )
                            samples.append(sample)
                            cold_ttfts.append(sample.ttft_ms)
                            cold_eofs.append(sample.eof_ms)
                            cold_dec_rates.append(sample.decode_tok_s)
                            cold_prompt_toks.append(sample.prompt_tokens)
                            last_cold_prefix = sample.text_prefix
                            peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                        metrics["vision_prompt_tokens"] = int(statistics.median(cold_prompt_toks))
                        metrics["vision_cold_ttft_ms"] = round(statistics.median(cold_ttfts), 2)
                        metrics["vision_cold_eof_ms"] = round(statistics.median(cold_eofs), 2)
                        metrics["vision_decode_tok_s"] = round(statistics.median(cold_dec_rates), 2)
                        metrics["vision_greedy_prefix"] = last_cold_prefix

                        # 2. Multi-turn same-image reuse (conc=1)
                        t1_ttfts: list[float] = []
                        t2_ttfts: list[float] = []
                        t2_dec_rates: list[float] = []
                        for rep in range(1, config.reps + 1):
                            reuse_url = png_to_data_url(
                                make_synthetic_png(w, h, salt=f"vreuse_{w}x{h}_r{rep}")
                            )
                            t1_msgs = make_vision_messages(reuse_url, DEFAULT_VISION_PROMPT)
                            t1_sample = send_chat_stream(
                                port,
                                model_id,
                                DEFAULT_VISION_PROMPT,
                                min(32, config.vision_max_tokens),
                                config.request_timeout_s,
                                "vision_reuse_t1",
                                rep,
                                include_usage=include_usage,
                                messages=t1_msgs,
                            )
                            samples.append(t1_sample)
                            t1_ttfts.append(t1_sample.ttft_ms)
                            t1_reply = t1_sample.text_prefix or "Four colored quadrants with a white center square."
                            t2_msgs = make_vision_multiturn_messages(
                                reuse_url,
                                DEFAULT_VISION_PROMPT,
                                t1_reply,
                                DEFAULT_VISION_FOLLOWUP_PROMPT,
                            )
                            t2_sample = send_chat_stream(
                                port,
                                model_id,
                                DEFAULT_VISION_FOLLOWUP_PROMPT,
                                config.vision_max_tokens,
                                config.request_timeout_s,
                                "vision_reuse_t2",
                                rep,
                                include_usage=include_usage,
                                messages=t2_msgs,
                            )
                            samples.append(t2_sample)
                            t2_ttfts.append(t2_sample.ttft_ms)
                            t2_dec_rates.append(t2_sample.decode_tok_s)
                            peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                        med_t1 = statistics.median(t1_ttfts)
                        med_t2 = statistics.median(t2_ttfts)
                        metrics["vision_reuse_t1_ttft_ms"] = round(med_t1, 2)
                        metrics["vision_reuse_t2_ttft_ms"] = round(med_t2, 2)
                        metrics["vision_reuse_decode_tok_s"] = round(
                            statistics.median(t2_dec_rates), 2
                        )
                        metrics["vision_reuse_speedup_x"] = (
                            round(med_t1 / med_t2, 2) if med_t2 > 0 else 0.0
                        )

                    if "vision_concurrent" in allowed_suites:
                        for n in config.concurrencies:
                            p50_ttfts: list[float] = []
                            max_ttfts: list[float] = []
                            walls: list[float] = []
                            agg_rates: list[float] = []
                            last_prefix = ""
                            for rep in range(1, config.reps + 1):
                                # Pre-build distinct salted PNGs outside the timed window
                                batch_msgs = [
                                    make_vision_messages(
                                        png_to_data_url(
                                            make_synthetic_png(
                                                w, h, salt=f"vconc_{n}_{w}x{h}_r{rep}_i{i}"
                                            )
                                        ),
                                        f"{DEFAULT_VISION_PROMPT} (Request #{i + 1})",
                                    )
                                    for i in range(n)
                                ]
                                t0 = time.monotonic()
                                with ThreadPoolExecutor(max_workers=n) as pool:
                                    futs = [
                                        pool.submit(
                                            send_chat_stream,
                                            port,
                                            model_id,
                                            DEFAULT_VISION_PROMPT,
                                            config.vision_max_tokens,
                                            config.request_timeout_s,
                                            f"vision_concurrent_{n}",
                                            i + 1,
                                            include_usage=include_usage,
                                            cache_salt=_cold_vision_salt(),
                                            messages=batch_msgs[i],
                                        )
                                        for i in range(n)
                                    ]
                                    vc_samples = [f.result() for f in futs]
                                wall = max(1e-6, time.monotonic() - t0)
                                samples.extend(vc_samples)
                                total_out = sum(s.completion_tokens for s in vc_samples)
                                p50_ttfts.append(statistics.median(s.ttft_ms for s in vc_samples))
                                max_ttfts.append(max(s.ttft_ms for s in vc_samples))
                                walls.append(wall)
                                agg_rates.append(total_out / wall)
                                last_prefix = vc_samples[0].text_prefix if vc_samples else ""
                                peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                            metrics[f"vision_conc_{n}_ttft_p50_ms"] = round(
                                statistics.median(p50_ttfts), 2
                            )
                            metrics[f"vision_conc_{n}_ttft_max_ms"] = round(
                                statistics.median(max_ttfts), 2
                            )
                            metrics[f"vision_conc_{n}_wall_s"] = round(
                                statistics.median(walls), 2
                            )
                            metrics[f"vision_conc_{n}_agg_tok_s"] = round(
                                statistics.median(agg_rates), 2
                            )
                            metrics[f"vision_conc_{n}_greedy_prefix"] = last_prefix

                            # When prefix cache is ON, also measure concurrent same-image reuse
                            if need_prefix_cache:
                                rp50s: list[float] = []
                                rmaxs: list[float] = []
                                rwalls: list[float] = []
                                raggs: list[float] = []
                                for rep in range(1, config.reps + 1):
                                    shared_url = png_to_data_url(
                                        make_synthetic_png(
                                            w, h, salt=f"vreuse_conc_{n}_{w}x{h}_r{rep}"
                                        )
                                    )
                                    t1_sample = send_chat_stream(
                                        port,
                                        model_id,
                                        DEFAULT_VISION_PROMPT,
                                        min(32, config.vision_max_tokens),
                                        config.request_timeout_s,
                                        f"vision_reuse_conc_{n}_prime",
                                        rep,
                                        include_usage=include_usage,
                                        messages=make_vision_messages(
                                            shared_url, DEFAULT_VISION_PROMPT
                                        ),
                                    )
                                    samples.append(t1_sample)
                                    t1_reply = (
                                        t1_sample.text_prefix
                                        or "Four colored quadrants with a white center square."
                                    )
                                    t2_batch = [
                                        make_vision_multiturn_messages(
                                            shared_url,
                                            DEFAULT_VISION_PROMPT,
                                            t1_reply,
                                            f"{DEFAULT_VISION_FOLLOWUP_PROMPT} (Branch #{i + 1})",
                                        )
                                        for i in range(n)
                                    ]
                                    t0 = time.monotonic()
                                    with ThreadPoolExecutor(max_workers=n) as pool:
                                        futs = [
                                            pool.submit(
                                                send_chat_stream,
                                                port,
                                                model_id,
                                                DEFAULT_VISION_FOLLOWUP_PROMPT,
                                                config.vision_max_tokens,
                                                config.request_timeout_s,
                                                f"vision_reuse_conc_{n}",
                                                i + 1,
                                                include_usage=include_usage,
                                                messages=t2_batch[i],
                                            )
                                            for i in range(n)
                                        ]
                                        vr_samples = [f.result() for f in futs]
                                    wall = max(1e-6, time.monotonic() - t0)
                                    samples.extend(vr_samples)
                                    total_out = sum(s.completion_tokens for s in vr_samples)
                                    rp50s.append(statistics.median(s.ttft_ms for s in vr_samples))
                                    rmaxs.append(max(s.ttft_ms for s in vr_samples))
                                    rwalls.append(wall)
                                    raggs.append(total_out / wall)
                                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())
                                metrics[f"vision_reuse_conc_{n}_ttft_p50_ms"] = round(
                                    statistics.median(rp50s), 2
                                )
                                metrics[f"vision_reuse_conc_{n}_ttft_max_ms"] = round(
                                    statistics.median(rmaxs), 2
                                )
                                metrics[f"vision_reuse_conc_{n}_wall_s"] = round(
                                    statistics.median(rwalls), 2
                                )
                                metrics[f"vision_reuse_conc_{n}_agg_tok_s"] = round(
                                    statistics.median(raggs), 2
                                )
                except VisionUnsupportedError as exc:
                    vision_skipped_reason = str(exc)
                    metrics["vision_skip_reason"] = vision_skipped_reason
                    print(
                        f"[bench] skipping vision suites for ({active_model.key}) "
                        f"{active_arm.display_name}: {vision_skipped_reason}"
                    )

            if "agentx" in allowed_suites:
                memory_tracker.begin_sub_suite()
                agentx_dir = (
                    log_dir
                    / f"agentx-{_safe_log_slug(active_model.key)}-{_safe_log_slug(active_arm.display_name)}"
                )
                agentx_metrics, agentx_peak_rss = run_agentx_suite(
                    base_url=f"http://127.0.0.1:{port}",
                    served_model=model_id,
                    model_path=model_path,
                    model=active_model,
                    artifact_dir=agentx_dir,
                    dataset=config.agentx_dataset,
                    duration_s=config.agentx_duration_s,
                    concurrency=config.agentx_concurrency,
                    max_context_length=config.context_length,
                    explicit_bin=config.agentx_bin,
                    sample_rss_fn=memory_tracker.sample_rss_kib,
                    temperature=config.agentx_temperature,
                    top_p=config.agentx_top_p,
                    top_k=config.agentx_top_k,
                    seed=config.agentx_seed,
                )
                metrics.update(agentx_metrics)
                peak_rss_kib = max(peak_rss_kib, agentx_peak_rss, memory_tracker.poll())

            for eval_suite in allowed_suites:
                if eval_suite not in EVAL_SUITES:
                    continue
                memory_tracker.begin_sub_suite()

                def _sample_eval_rss() -> int:
                    nonlocal peak_rss_kib
                    rss_val = memory_tracker.poll()
                    peak_rss_kib = max(peak_rss_kib, rss_val)
                    return rss_val

                eval_metrics, suite_records = run_eval_suite(
                    port=port,
                    model_id=model_id,
                    suite=eval_suite,
                    config=config,
                    include_usage=include_usage,
                    use_cache_salt=use_cache_salt,
                    sample_rss_fn=_sample_eval_rss,
                )
                metrics.update(eval_metrics)
                eval_items[eval_suite] = suite_records
                peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

            if "ppl" in allowed_suites and engine.name == "genie" and config.eval_ppl_corpus is None:
                raise RuntimeError("--suites ppl requires --eval-ppl-corpus <path>")

            if engine.name == "genie" and config.eval_ppl_corpus is not None and model_path is not None:
                ppl_res = run_genie_eval_ppl(
                    genie_bin=engine.executable,
                    model_path=model_path,
                    corpus_path=config.eval_ppl_corpus,
                    expected_corpus_sha256=config.eval_ppl_corpus_sha256,
                )
                metrics["eval_ppl"] = round(ppl_res.perplexity, 6)
                metrics["eval_ppl_tokens"] = ppl_res.token_count
                if ppl_res.mean_nll is not None:
                    metrics["eval_ppl_mean_nll"] = round(ppl_res.mean_nll, 6)

            if active_model.is_decision_model:
                def _sample_decision_rss() -> int:
                    nonlocal peak_rss_kib
                    rss_val = memory_tracker.poll()
                    peak_rss_kib = max(peak_rss_kib, rss_val)
                    return rss_val

                if "typed-decisions" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    td_metrics, td_records = run_typed_decisions_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_decision_rss,
                    )
                    metrics.update(td_metrics)
                    eval_items["typed-decisions"] = td_records
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

                if "safeagents-judge" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    sj_metrics, sj_records = run_safeagents_judge_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_decision_rss,
                    )
                    metrics.update(sj_metrics)
                    eval_items["safeagents-judge"] = sj_records
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

                if "workflow-evals" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    wf_metrics, wf_records = run_workflow_evals_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_decision_rss,
                    )
                    metrics.update(wf_metrics)
                    eval_items["workflow-evals"] = wf_records
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

                if "systemone" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    so_metrics = run_systemone_perf_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_decision_rss,
                    )
                    metrics.update(so_metrics)
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

            if active_model.is_asr_model:
                def _sample_asr_rss() -> int:
                    nonlocal peak_rss_kib
                    rss_val = memory_tracker.poll()
                    peak_rss_kib = max(peak_rss_kib, rss_val)
                    return rss_val

                if "asr-samples" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    sm_metrics, sm_records = run_asr_samples_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_asr_rss,
                    )
                    metrics.update(sm_metrics)
                    eval_items["asr-samples"] = sm_records
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

                if "open-asr" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    oa_metrics, oa_records = run_open_asr_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_asr_rss,
                    )
                    metrics.update(oa_metrics)
                    eval_items["open-asr"] = oa_records
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

                if "fleurs" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    fl_metrics, fl_records = run_fleurs_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_asr_rss,
                    )
                    metrics.update(fl_metrics)
                    eval_items["fleurs"] = fl_records
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

                if "asr-silence" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    si_metrics, si_records = run_asr_silence_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_asr_rss,
                    )
                    metrics.update(si_metrics)
                    eval_items["asr-silence"] = si_records
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

                if "asr-perf" in allowed_suites:
                    memory_tracker.begin_sub_suite()
                    ap_metrics = run_asr_perf_suite(
                        port=port,
                        model_id=model_id,
                        config=config,
                        sample_rss_fn=_sample_asr_rss,
                        sample_footprint_gib_fn=memory_tracker.current_suite_peak_phys_footprint_gib,
                    )
                    metrics.update(ap_metrics)
                    peak_rss_kib = max(peak_rss_kib, memory_tracker.poll())

            peak_rss_kib = max(peak_rss_kib, memory_tracker.peak_rss_kib)
            metrics["peak_rss_gib"] = round(peak_rss_kib / (1024 * 1024), 2)
            overall_fp_gib = memory_tracker.overall_peak_phys_footprint_gib()
            if overall_fp_gib is not None:
                metrics["peak_phys_footprint_gib"] = overall_fp_gib
                metrics["interval_reset_supported"] = memory_tracker.interval_reset_supported
                load_fp_gib = memory_tracker.load_peak_phys_footprint_gib()
                if load_fp_gib is not None:
                    metrics["load_peak_phys_footprint_gib"] = load_fp_gib
            if vision_only and vision_skipped_reason is not None:
                status = "skipped"
                error_reason = vision_skipped_reason
            else:
                status = "ok"
                error_reason = None
        except Exception as exc:
            status = "error"
            error_reason = f"{type(exc).__name__}: {exc}"
            print(f"[bench] ERROR ({active_model.key}) {active_arm.display_name}: {error_reason}")
        finally:
            _stop_server(proc)
            if genie_sock_tmp_dir is not None:
                shutil.rmtree(genie_sock_tmp_dir, ignore_errors=True)
            for cache_dir in (cold_cache_dir, omlx_ssd_dir, splash_cache_dir, dspark_cache_dir, kapitsa_home_dir):
                if cache_dir is not None and cache_dir.is_dir():
                    total_bytes = sum(
                        p.stat().st_size for p in cache_dir.rglob("*") if p.is_file()
                    )
                    if total_bytes > 0 and "ssd_cache_gib" not in metrics:
                        metrics["ssd_cache_gib"] = round(total_bytes / (1024**3), 2)
                    shutil.rmtree(cache_dir, ignore_errors=True)

    if status == "error" and log_path.is_file():
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        if tail:
            print(f"[bench] --- last log lines ({log_path.name}) ---")
            for line in tail:
                print(f"[bench]   {line}")

    row_out = {
        **row_base,
        "config_basis": alignment["config_basis"],
        "alignment": alignment,
        "server_cmd": cmd,
        "status": status,
        "skip_reason": error_reason,
        "metrics": metrics,
        "samples": [asdict(s) for s in samples],
    }
    if policy is not None:
        row_out["decoding_policy"] = policy
    if eval_items:
        row_out["eval_items"] = eval_items
    return row_out
