#!/usr/bin/env python3
"""Single-command cross-engine & DFlash2 benchmark runner for Apple Silicon.

Downloads/reuses cached target models and DFlash2 drafters under
$BENCH_HOME/models/, builds latest engine sources under $BENCH_HOME/engines/
(genie, llama.cpp, mlx-lm, uzu, splash), runs baseline and +dflash2 OpenAI HTTP
arms sequentially under an exclusive lock, and writes summary.md + results.json
into $BENCH_HOME/results/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from bench.config import (
    ALL_ENGINES,
    ALL_SUITES,
    BenchConfig,
    BenchPaths,
    DEFAULT_AGENTX_CONCURRENCY,
    DEFAULT_AGENTX_CONTEXT_LENGTH,
    DEFAULT_AGENTX_DATASET,
    DEFAULT_AGENTX_DURATION_S,
    DEFAULT_TEXT_SUITES,
    GENIE_ACTIVATION_FORMATS,
    GENIE_CACHED_STATE_FORMATS,
    GENIE_KV_FORMATS,
    MODEL_CATALOG,
    PREFIX_CACHE_MODES,
    SPECULATIVE_MODES,
    STRATA_PRESETS,
    detect_host_info,
    resolve_bench_home,
)
from bench.engines import prepare_engines
from bench.models import clean_models, prepare_drafts, prepare_models
from bench.report import write_outputs
from bench.runner import benchmark_engine, exclusive_lock, plan_arms
from bench.vision import parse_vision_size


def _parse_kv_pairs(items: list[str], flag: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"{flag} expects ENGINE=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in ALL_ENGINES:
            raise argparse.ArgumentTypeError(f"unknown engine {k!r} in {flag}; expected one of {ALL_ENGINES}")
        parsed[k] = v.strip()
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tools/bench/run.py",
        description="Compare genie, llama.cpp, mlx-lm, mlx-dspark, uzu, and splash (baseline vs DFlash2) from one unified cache.",
    )
    parser.add_argument(
        "--home",
        default=None,
        help="Unified benchmark cache root (defaults to $BENCH_HOME or ~/.cache/genie-bench).",
    )
    parser.add_argument(
        "--model",
        default="qwen3.8-27b",
        choices=sorted(MODEL_CATALOG),
        help="Single catalog model key (default: qwen3.8-27b; overridden when --models is set).",
    )
    parser.add_argument(
        "--models",
        default=None,
        help=f"Comma-separated catalog model keys ({', '.join(sorted(MODEL_CATALOG))}).",
    )
    parser.add_argument(
        "--engines",
        default=",".join(ALL_ENGINES),
        help=f"Comma-separated engines to benchmark (default: {','.join(ALL_ENGINES)}).",
    )
    parser.add_argument(
        "--speculative-mode",
        default="both",
        choices=SPECULATIVE_MODES,
        help="DFlash2 execution mode: off (baseline only), on (+dflash2 only), or both (default: both).",
    )
    parser.add_argument(
        "--suites",
        default=None,
        help=(
            f"Comma-separated benchmark suites (choices: {','.join(ALL_SUITES)}; "
            f"default: {','.join(DEFAULT_TEXT_SUITES)}, or 'agentx' when --agentx is set)."
        ),
    )
    parser.add_argument(
        "--agentx",
        action="store_true",
        help=(
            "Enable the InferenceX AgentX long-horizon coding trace replay suite "
            "(runs only 'agentx' if --suites is omitted, and raises default --context to 131072)."
        ),
    )
    parser.add_argument(
        "--agentx-dataset",
        default=DEFAULT_AGENTX_DATASET,
        help=f"AgentX public dataset name (default: {DEFAULT_AGENTX_DATASET}).",
    )
    parser.add_argument(
        "--agentx-duration",
        type=int,
        default=DEFAULT_AGENTX_DURATION_S,
        help=(
            f"AgentX benchmark duration in seconds (default: {DEFAULT_AGENTX_DURATION_S}; "
            "values < 900 automatically add --unsafe-override for quick local probes)."
        ),
    )
    parser.add_argument(
        "--agentx-concurrency",
        type=int,
        default=DEFAULT_AGENTX_CONCURRENCY,
        help=f"AgentX concurrent trajectory lanes (default: {DEFAULT_AGENTX_CONCURRENCY}).",
    )
    parser.add_argument(
        "--agentx-bin",
        default=None,
        help="Optional preinstalled `agentx` executable path (defaults to PATH or `uv tool run --from agentx-harness agentx`).",
    )
    parser.add_argument(
        "--vision-size",
        default="1024x1024",
        help="Synthetic image WIDTHxHEIGHT for vision suites (default: 1024x1024; e.g. 1280x720).",
    )
    parser.add_argument(
        "--vision-max-tokens",
        type=int,
        default=64,
        help="Max output tokens per multimodal vision request (default: 64).",
    )
    parser.add_argument(
        "--prefix-cache",
        default="auto",
        choices=PREFIX_CACHE_MODES,
        help="Prefix-cache server mode: auto (on for cached/multiturn/vision), on, or off (default: auto).",
    )
    parser.add_argument(
        "--prefill-lengths",
        default="512,2048",
        help="Comma-separated prompt lengths for cold prefill (default: 512,2048).",
    )
    parser.add_argument("--decode-tokens", type=int, default=128, help="Tokens per decode request (default: 128).")
    parser.add_argument("--cached-prompt-tokens", type=int, default=2048, help="Prompt size for cached TTFT replay.")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel requests for concurrent suite (default: 4).")
    parser.add_argument(
        "--concurrencies",
        default=None,
        help="Comma-separated concurrency levels for concurrent suite (e.g. 2,4,8; overrides --concurrency).",
    )
    parser.add_argument(
        "--align-concurrency",
        action="store_true",
        help="Pass explicit concurrency flags (-np N for llama.cpp, --max-batch N for mlx-dspark baseline) to match max concurrency.",
    )
    parser.add_argument("--reps", type=int, default=3, help="Measured repetitions per workload (default: 3).")
    parser.add_argument(
        "--context",
        type=int,
        default=None,
        help=(
            f"Server context capacity (default: 8192, or {DEFAULT_AGENTX_CONTEXT_LENGTH} when agentx suite is active)."
        ),
    )
    parser.add_argument("--no-update", action="store_true", help="Do not git-pull existing engine checkouts.")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing compiled engine binaries without rebuilding.")
    parser.add_argument("--prepare-only", action="store_true", help="Only prepare models, drafters, and engines; skip HTTP runs.")
    parser.add_argument(
        "--clean-models",
        action="store_true",
        help="Remove cached model entries under $BENCH_HOME/models/ (unlinks symlinks without touching targets) and exit.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without downloading, building, or serving.")
    parser.add_argument(
        "--force-drafter",
        action="store_true",
        help="Set GENIE_SPEC_FORCE=1 on Genie's +dflash2 arm to bypass the 2 GiB memory headroom gate.",
    )
    parser.add_argument(
        "--splash-disable-ane",
        action="store_true",
        help="Pass --disable-ane to splash serve for GPU-only prefill comparisons.",
    )
    parser.add_argument(
        "--splash-aligned",
        action="store_true",
        help="Pass aligned precision/verification flags (--kv-format bf16 --state-format fp32 --activations bf16 --verify-rows all) to splash serve.",
    )
    parser.add_argument(
        "--strata-preset",
        default="default",
        choices=STRATA_PRESETS,
        help="Strata runtime preset: default (SQv2-20), m5-exact (STRATA_INK_M5MAX_EXACT=1), or m5-fast (STRATA_INK_M5MAX=1, lossy).",
    )
    parser.add_argument(
        "--genie-activation-format",
        default=None,
        choices=GENIE_ACTIVATION_FORMATS,
        help="Optional --activation-format value forwarded to genie serve.",
    )
    parser.add_argument(
        "--genie-kv-format",
        default=None,
        choices=GENIE_KV_FORMATS,
        help="Optional --kv-format value forwarded to genie serve (e.g. int8 to align with splash factory defaults).",
    )
    parser.add_argument(
        "--genie-cached-state-format",
        default=None,
        choices=GENIE_CACHED_STATE_FORMATS,
        help="Optional --cached-state-format value forwarded to genie serve (exact or int8).",
    )
    parser.add_argument(
        "--genie-no-ane-accelerate",
        action="store_true",
        help="Forward --no-ane-accelerate to genie serve for explicit pure-GPU comparisons.",
    )
    parser.add_argument(
        "--genie-prefix-cache-cold",
        action="store_true",
        help="Enable Genie's scoped SSD cold prefix-cache tier inside a fresh per-run directory under logs/.",
    )
    parser.add_argument(
        "--genie-prefix-cache-disk-quota",
        default="8g",
        help="Cold-tier SSD quota forwarded to genie serve when --genie-prefix-cache-cold is set (default: 8g).",
    )
    parser.add_argument(
        "--model-dir",
        action="append",
        default=[],
        help="Override local target model path for an engine: ENGINE=/path/to/model (repeatable).",
    )
    parser.add_argument(
        "--draft-dir",
        action="append",
        default=[],
        help="Override local DFlash2 drafter path for an engine: ENGINE=/path/to/draft (repeatable).",
    )
    parser.add_argument(
        "--engine-bin",
        action="append",
        default=[],
        help="Use a prebuilt executable for an engine: ENGINE=/path/to/bin (repeatable).",
    )
    parser.add_argument(
        "--pin",
        action="append",
        default=[],
        help="Pin an engine checkout to a specific git ref: ENGINE=<sha-or-tag> (repeatable).",
    )
    return parser


def parse_config(argv: list[str] | None = None) -> BenchConfig:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.models is not None:
        raw_keys = [m.strip() for m in args.models.split(",") if m.strip()]
        if not raw_keys:
            parser.error("--models requires at least one catalog model key")
        seen_keys: list[str] = []
        for key in raw_keys:
            if key not in MODEL_CATALOG:
                parser.error(f"unknown model {key!r}; choose from {', '.join(sorted(MODEL_CATALOG))}")
            if key not in seen_keys:
                seen_keys.append(key)
        models = tuple(MODEL_CATALOG[k] for k in seen_keys)
    else:
        models = (MODEL_CATALOG[args.model],)

    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    if not engines:
        parser.error("--engines requires at least one engine")
    for e in engines:
        if e not in ALL_ENGINES:
            parser.error(f"unknown engine {e!r}; choose from {', '.join(ALL_ENGINES)}")

    if args.suites is None:
        suites = ("agentx",) if args.agentx else DEFAULT_TEXT_SUITES
    else:
        parsed_suites = [s.strip() for s in args.suites.split(",") if s.strip()]
        if args.agentx and "agentx" not in parsed_suites:
            parsed_suites.append("agentx")
        suites = tuple(parsed_suites)
    if not suites:
        parser.error("--suites requires at least one suite")
    for s in suites:
        if s not in ALL_SUITES:
            parser.error(f"unknown suite {s!r}; choose from {', '.join(ALL_SUITES)}")

    if args.agentx_duration < 1:
        parser.error("--agentx-duration must be >= 1")
    if args.agentx_concurrency < 1:
        parser.error("--agentx-concurrency must be >= 1")
    context_length = (
        args.context
        if args.context is not None
        else (DEFAULT_AGENTX_CONTEXT_LENGTH if "agentx" in suites else 8192)
    )

    prefill_lengths = tuple(int(x.strip()) for x in args.prefill_lengths.split(",") if x.strip())
    try:
        vision_size = parse_vision_size(args.vision_size)
    except ValueError as exc:
        parser.error(str(exc))
    if args.vision_max_tokens < 1:
        parser.error("--vision-max-tokens must be >= 1")
    if args.concurrencies is not None:
        concurrencies = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
        if not concurrencies or any(c < 1 for c in concurrencies):
            parser.error("--concurrencies requires positive integers")
    else:
        concurrencies = (args.concurrency,)
    repo_root = Path(__file__).resolve().parents[2]
    paths = BenchPaths(home=resolve_bench_home(args.home), repo_root=repo_root)

    try:
        model_overrides = {k: Path(v) for k, v in _parse_kv_pairs(args.model_dir, "--model-dir").items()}
        draft_overrides = {k: Path(v) for k, v in _parse_kv_pairs(args.draft_dir, "--draft-dir").items()}
        engine_bins = {k: Path(v) for k, v in _parse_kv_pairs(args.engine_bin, "--engine-bin").items()}
        engine_pins = _parse_kv_pairs(args.pin, "--pin")
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    return BenchConfig(
        paths=paths,
        models=models,
        engines=engines,
        suites=suites,
        prefill_lengths=prefill_lengths,
        decode_tokens=args.decode_tokens,
        cached_prompt_tokens=args.cached_prompt_tokens,
        vision_size=vision_size,
        vision_max_tokens=args.vision_max_tokens,
        prefix_cache_mode=args.prefix_cache,
        concurrencies=concurrencies,
        align_concurrency=args.align_concurrency,
        reps=args.reps,
        context_length=context_length,
        speculative_mode=args.speculative_mode,
        force_drafter=args.force_drafter,
        splash_disable_ane=args.splash_disable_ane,
        splash_aligned=args.splash_aligned,
        strata_preset=args.strata_preset,
        genie_activation_format=args.genie_activation_format,
        genie_kv_format=args.genie_kv_format,
        genie_cached_state_format=args.genie_cached_state_format,
        genie_no_ane_accelerate=args.genie_no_ane_accelerate,
        genie_prefix_cache_cold=args.genie_prefix_cache_cold,
        genie_prefix_cache_disk_quota=args.genie_prefix_cache_disk_quota,
        agentx_dataset=args.agentx_dataset,
        agentx_duration_s=args.agentx_duration,
        agentx_concurrency=args.agentx_concurrency,
        agentx_bin=Path(args.agentx_bin) if args.agentx_bin else None,
        update_engines=not args.no_update,
        skip_build=args.skip_build,
        prepare_only=args.prepare_only,
        clean_models=args.clean_models,
        dry_run=args.dry_run,
        model_overrides=model_overrides,
        draft_overrides=draft_overrides,
        engine_bins=engine_bins,
        engine_pins=engine_pins,
    )


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    config = parse_config(raw_argv)
    if config.clean_models:
        explicit_model_filter = any(
            arg == "--model"
            or arg.startswith("--model=")
            or arg == "--models"
            or arg.startswith("--models=")
            for arg in raw_argv
        )
        scoped_keys = [m.key for m in config.models] if explicit_model_filter else None
        removed = clean_models(config, model_keys=scoped_keys)
        print(
            f"[bench] cleaned {len(removed)} model entry/entries under {config.paths.models_dir}"
            + (" (dry-run)" if config.dry_run else "")
        )
        return 0
    config.paths.ensure_dirs()
    host = detect_host_info()
    model_keys = ",".join(m.key for m in config.models)
    print(
        f"[bench] home={config.paths.home} models={model_keys} "
        f"engines={','.join(config.engines)} speculative_mode={config.speculative_mode}"
    )

    built = prepare_engines(config)
    built_bins = {name: item.executable for name, item in built.items()}
    prepared: dict[str, tuple[dict[str, Path | None], dict[str, Path | None]]] = {}
    for model in config.models:
        model_paths = prepare_models(config, built_bins, model=model)
        draft_paths = prepare_drafts(config, model=model, model_paths=model_paths)
        prepared[model.key] = (model_paths, draft_paths)

    if config.prepare_only:
        print("[bench] preparation complete (--prepare-only).")
        return 0

    run_slug = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    model_slug = config.model.key if len(config.models) == 1 else "+".join(m.key for m in config.models)
    out_dir = config.paths.results_dir / f"{run_slug}-{model_slug}"
    log_dir = out_dir / "logs"

    results: list[dict] = []
    with exclusive_lock(config.paths.lock_file):
        for model in config.models:
            model_paths, draft_paths = prepared[model.key]
            arms = plan_arms(config, model, model_paths, draft_paths)
            for arm in arms:
                results.append(
                    benchmark_engine(
                        built[arm.engine],
                        arm.model_path,
                        config,
                        log_dir,
                        model=model,
                        arm=arm,
                    )
                )

    title_model = (
        config.model.display_name
        if len(config.models) == 1
        else ", ".join(m.display_name for m in config.models)
    )
    md_path, json_path = write_outputs(
        out_dir,
        title_model,
        host,
        results,
        config.prefill_lengths,
        config.concurrencies,
        models=config.models,
    )
    print("\n" + md_path.read_text(encoding="utf-8"))
    print(f"[bench] wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
