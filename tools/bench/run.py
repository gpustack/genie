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
    ASR_SUITES,
    BENCH_PROFILES,
    BenchConfig,
    BenchPaths,
    CLOVER_ACCEPTANCE_POLICIES,
    CLOVER_PENALTY_MODES,
    CLOVER_VERIFY_EXPERTS_CHOICES,
    DECISION_SUITES,
    DEFAULT_AGENTX_CONCURRENCY,
    DEFAULT_AGENTX_CONTEXT_LENGTH,
    DEFAULT_AGENTX_DATASET,
    DEFAULT_AGENTX_DURATION_S,
    DEFAULT_EVAL_CONCURRENCY,
    DEFAULT_EVAL_CONTEXT_LENGTH,
    DEFAULT_EVAL_DRAIN_TIMEOUT_S,
    DEFAULT_EVAL_SEED,
    DEFAULT_TEXT_SUITES,
    EVAL_REASONING_EFFORTS,
    is_valid_eval_reasoning_effort,
    GENIE_ACTIVATION_FORMATS,
    GENIE_CACHED_STATE_FORMATS,
    GENIE_KV_FORMATS,
    GENIE_SPEC_METHODS,
    INFERRAX_KV_FORMATS,
    INFERRAX_QUANTS,
    KAPITSA_PROFILES,
    MLX_DYNAMIC_VARIANTS,
    MODEL_CATALOG,
    OMLX_KV_FORMATS,
    OMLX_SPEC_METHODS,
    PREFIX_CACHE_MODES,
    SPECULATIVE_MODES,
    SPLASH_MODEL_FORMATS,
    STRATA_PRESETS,
    detect_host_info,
    format_bench_profiles_table,
    resolve_bench_home,
    resolve_bench_profile,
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
        "--agentx-temperature",
        type=float,
        default=None,
        help="Fixed sampling temperature sent in every AgentX request via --extra-inputs.",
    )
    parser.add_argument(
        "--agentx-top-p",
        type=float,
        default=None,
        help="Fixed nucleus top_p sent in every AgentX request via --extra-inputs.",
    )
    parser.add_argument(
        "--agentx-top-k",
        type=int,
        default=None,
        help="Fixed top_k sent in every AgentX request via --extra-inputs.",
    )
    parser.add_argument(
        "--agentx-seed",
        type=int,
        default=None,
        help="Fixed RNG seed sent via AgentX --random-seed and --extra-inputs.",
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
        "--cooldown-s",
        type=float,
        default=30.0,
        help="Thermal cooldown interval in seconds between consecutive executed arms (default: 30; pass 0 to disable).",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=None,
        help=(
            f"Server context capacity (default: 8192, {DEFAULT_AGENTX_CONTEXT_LENGTH} when agentx suite is active, "
            f"or {DEFAULT_EVAL_CONTEXT_LENGTH} when an eval suite runs at high/xhigh reasoning effort)."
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
        "--splash-ssd-cache-quota",
        default="8G",
        help="Splash --max-cache-disk quota during AgentX runs (default: 8G).",
    )
    parser.add_argument(
        "--splash-model-format",
        default="gguf",
        choices=SPLASH_MODEL_FORMATS,
        help="Splash model source format: gguf (factory-default GGUF, default) or mlx (symmetric same-weight MLX directory).",
    )
    parser.add_argument(
        "--mlx-dspark-kv-bits",
        type=int,
        default=None,
        choices=(0, 4, 8),
        help="Optional --kv-bits value forwarded to mlx-dspark serve (0=bf16, 4, or 8).",
    )
    parser.add_argument(
        "--strata-preset",
        default="default",
        choices=STRATA_PRESETS,
        help="Strata runtime preset: default (SQv2-20), m5-exact (STRATA_INK_M5MAX_EXACT=1), or m5-fast (STRATA_INK_M5MAX=1, lossy).",
    )
    parser.add_argument(
        "--omlx-kv-format",
        default=None,
        choices=OMLX_KV_FORMATS,
        help="Optional oMLX KV precision override in model_settings.json (bf16 factory default; affine8 aligns with Genie int8 KV).",
    )
    parser.add_argument(
        "--omlx-spec-method",
        default="dflash2",
        choices=OMLX_SPEC_METHODS,
        help="Speculative method for oMLX +spec arm: dflash2 (shared BF16 drafter, default) or mtp (native Lightning MTP).",
    )
    parser.add_argument(
        "--omlx-hot-cache-size",
        default="8GB",
        help="oMLX --hot-cache-max-size budget when prefix cache is enabled (default: 8GB).",
    )
    parser.add_argument(
        "--omlx-ssd-cache",
        action="store_true",
        help="Enable oMLX --hot-cache-write-through SSD caching explicitly (also enabled automatically for AgentX).",
    )
    parser.add_argument(
        "--omlx-ssd-cache-quota",
        default="8GB",
        help="oMLX --paged-ssd-cache-max-size quota when prefix cache is enabled (default: 8GB).",
    )
    parser.add_argument(
        "--omlx-ane-prefill",
        action="store_true",
        help="Opt into oMLX qwen35_ane_prefill_enabled=true in model_settings.json.",
    )
    parser.add_argument(
        "--omlx-a8-prefill",
        action="store_true",
        help="Opt into oMLX a8_prefill_enabled=true in model_settings.json.",
    )
    parser.add_argument(
        "--kapitsa-profile",
        default=None,
        choices=KAPITSA_PROFILES,
        help="Optional --profile forwarded to kapitsa serve (precise or fast).",
    )
    parser.add_argument(
        "--kapitsa-kv-int8",
        action="store_true",
        help="Set NI_KV_I8=1 when launching kapitsa serve (int8 KV cache).",
    )
    parser.add_argument(
        "--kapitsa-disk-cache",
        default="8G",
        help="SSD prefix cache quota forwarded to kapitsa serve --disk-cache under AgentX (default: 8G).",
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=BENCH_PROFILES,
        help=(
            "Named benchmark alignment profile: "
            "native (each engine's factory defaults), "
            "genie (align all engines to genie's bf16/exact GPU baseline), "
            "splash (align all engines to splash's int8/W4A8/ANE config), or "
            "uzu (same-model uzu checkpoint pure-GPU PK). "
            "Rejects conflicting manual precision flags."
        ),
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="Print all named --profile definitions and exit.",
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
        "--genie-no-expert-streaming",
        action="store_true",
        help="Forward --no-expert-streaming to genie serve for eager FullResident MoE loading.",
    )
    parser.add_argument(
        "--genie-mask-eos-on-ignore-eos",
        action="store_true",
        help="Forward --mask-eos-on-ignore-eos to genie serve (masks EOS logits to -inf when ignore_eos=true, matching Splash excludesStopTokens).",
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
        "--genie-spec-method",
        default="dflash2",
        choices=GENIE_SPEC_METHODS,
        help="Speculative method for Genie speculative arm: dflash2 (default) or mtp (native MTP auto-discovery).",
    )
    parser.add_argument(
        "--inferrax-quant",
        default=None,
        choices=INFERRAX_QUANTS,
        help="Optional --quant value forwarded to inferrax serve (e.g. native, mxfp4, nvfp4, int4-row).",
    )
    parser.add_argument(
        "--inferrax-kv-cache",
        default=None,
        choices=INFERRAX_KV_FORMATS,
        help="Optional --kv-cache value forwarded to inferrax serve (fp16 or fp32).",
    )
    parser.add_argument(
        "--inferrax-expert-cache-mib",
        type=int,
        default=None,
        help="Optional --expert-cache-mib SLRU budget forwarded to inferrax serve.",
    )
    parser.add_argument(
        "--inferrax-lookahead",
        type=int,
        default=None,
        help="Optional --lookahead depth (0..15) forwarded to inferrax serve.",
    )
    parser.add_argument(
        "--mlx-variant",
        default=None,
        choices=MLX_DYNAMIC_VARIANTS,
        help="Optional MLX dynamic checkpoint variant (e.g. 4bit-dynamic, 5bit-dynamic, 8bit-dynamic, oq4e-mtp).",
    )
    parser.add_argument(
        "--clover-acceptance",
        default=None,
        choices=CLOVER_ACCEPTANCE_POLICIES,
        help=(
            "Self-speculative acceptance policy label/override for Clover "
            "(entropy or exact; applies to genie — dllm.cpp fixes entropy)."
        ),
    )
    parser.add_argument(
        "--clover-verify-experts",
        type=int,
        default=None,
        choices=CLOVER_VERIFY_EXPERTS_CHOICES,
        help=(
            "Self-speculative verifier routed experts count for Clover "
            "(6 or 8; applies to genie — dllm.cpp fixes 6)."
        ),
    )
    parser.add_argument(
        "--clover-penalties",
        default=None,
        choices=CLOVER_PENALTY_MODES,
        help="Clover response-only penalty mode (on or off).",
    )
    parser.add_argument(
        "--eval-duration",
        type=float,
        default=0.0,
        help="Wall-clock seconds budget per dataset eval suite (0 = full dataset, default: 0).",
    )
    parser.add_argument(
        "--eval-drain-timeout",
        type=float,
        default=DEFAULT_EVAL_DRAIN_TIMEOUT_S,
        help=f"Seconds to wait for in-flight eval requests after --eval-duration expires (default: {DEFAULT_EVAL_DRAIN_TIMEOUT_S:g}).",
    )
    parser.add_argument(
        "--eval-max-items",
        type=int,
        default=None,
        help="Optional cap on shuffled items per dataset eval suite.",
    )
    parser.add_argument(
        "--eval-concurrency",
        type=int,
        default=DEFAULT_EVAL_CONCURRENCY,
        help=f"Concurrent in-flight requests for dataset eval suites (default: {DEFAULT_EVAL_CONCURRENCY}).",
    )
    parser.add_argument(
        "--eval-reasoning-effort",
        default=None,
        help=(
            f"Reasoning effort for dataset eval suites ({'|'.join(EVAL_REASONING_EFFORTS)} or integer 0..100; "
            "`off`/`0` maps to wire `'none'`; `high`/`xhigh`/`max` or `>= 50` auto-raise context and max_tokens)."
        ),
    )
    parser.add_argument(
        "--eval-temperature",
        type=float,
        default=None,
        help="Sampling temperature for dataset eval suites (default: 0.0 greedy).",
    )
    parser.add_argument(
        "--eval-top-p",
        type=float,
        default=None,
        help="Optional top_p sent in dataset eval requests.",
    )
    parser.add_argument(
        "--eval-top-k",
        type=int,
        default=None,
        help="Optional top_k sent in dataset eval requests.",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=DEFAULT_EVAL_SEED,
        help=f"Deterministic seed for dataset shuffling and eval sampling (default: {DEFAULT_EVAL_SEED}).",
    )
    parser.add_argument(
        "--eval-max-tokens",
        type=int,
        default=None,
        help="Max tokens per dataset eval request (auto-defaults to 32768 under high/xhigh reasoning effort).",
    )
    parser.add_argument(
        "--eval-dataset-dir",
        default=None,
        help="Optional local directory containing dataset files for offline/custom eval runs.",
    )
    parser.add_argument(
        "--eval-ppl-corpus",
        default=None,
        help="Optional pinned corpus file path for teacher-forced perplexity (`genie eval-ppl`).",
    )
    parser.add_argument(
        "--eval-ppl-corpus-sha256",
        default=None,
        help="Optional expected SHA-256 hex digest for --eval-ppl-corpus.",
    )
    parser.add_argument(
        "--eval-ppl-max-rel-delta",
        type=float,
        default=None,
        help="Optional maximum allowed relative perplexity increase for perplexity gate checks.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional --max-images forwarded to `genie serve` and used as upper bound for SystemOne multi-image perf.",
    )
    parser.add_argument(
        "--systemone-image-counts",
        default=None,
        help="Comma-separated image counts for SystemOne multi-image perf (e.g. 16,32; defaults to (16, --max-images) when --max-images > 16).",
    )
    parser.add_argument(
        "--systemone-image-size",
        default="256x256",
        help="Synthetic image WIDTHxHEIGHT for SystemOne multi-image perf (default: 256x256).",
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
        if args.agentx:
            suites: tuple[str, ...] = ("agentx",)
        elif all(m.is_decision_model for m in models):
            suites = models[0].default_suites or DECISION_SUITES
        elif all(m.is_asr_model for m in models):
            suites = models[0].default_suites or ASR_SUITES
        else:
            suites = DEFAULT_TEXT_SUITES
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
    for m in models:
        if m.is_decision_model:
            bad = [s for s in suites if s not in DECISION_SUITES]
            if bad:
                parser.error(
                    f"decision model {m.key!r} does not support non-decision suite(s) {bad}; "
                    f"supported: {', '.join(DECISION_SUITES)}"
                )
        elif m.is_asr_model:
            bad = [s for s in suites if s not in ASR_SUITES]
            if bad:
                parser.error(
                    f"ASR model {m.key!r} does not support non-ASR suite(s) {bad}; "
                    f"supported: {', '.join(ASR_SUITES)}"
                )
        else:
            bad_dec = [s for s in suites if s in DECISION_SUITES]
            if bad_dec:
                parser.error(
                    f"decision suite(s) {bad_dec} require a decision model (e.g. clef-flash, clef-2), "
                    f"got {m.key!r}"
                )
            bad_asr = [s for s in suites if s in ASR_SUITES]
            if bad_asr:
                parser.error(
                    f"ASR suite(s) {bad_asr} require an ASR model (e.g. cohere-transcribe-2.0-nano, "
                    f"cohere-transcribe-2.0), got {m.key!r}"
                )

    if args.agentx_duration < 1:
        parser.error("--agentx-duration must be >= 1")
    if args.agentx_concurrency < 1:
        parser.error("--agentx-concurrency must be >= 1")
    if args.eval_duration < 0.0:
        parser.error("--eval-duration must be >= 0")
    if args.eval_drain_timeout < 0.0:
        parser.error("--eval-drain-timeout must be >= 0")
    if args.eval_max_items is not None and args.eval_max_items < 1:
        parser.error("--eval-max-items must be >= 1")
    if args.eval_concurrency < 1:
        parser.error("--eval-concurrency must be >= 1")
    if args.eval_reasoning_effort is not None and not is_valid_eval_reasoning_effort(args.eval_reasoning_effort):
        parser.error(
            f"invalid --eval-reasoning-effort {args.eval_reasoning_effort!r}; "
            f"expected one of {', '.join(EVAL_REASONING_EFFORTS)} or integer 0..100"
        )
    if args.eval_temperature is not None and args.eval_temperature < 0.0:
        parser.error("--eval-temperature must be >= 0")
    if args.eval_top_p is not None and not (0.0 < args.eval_top_p <= 1.0):
        parser.error("--eval-top-p must be in (0, 1]")
    if args.eval_top_k is not None and args.eval_top_k < 0:
        parser.error("--eval-top-k must be >= 0")
    if args.eval_seed < 0:
        parser.error("--eval-seed must be >= 0")
    if args.eval_max_tokens is not None and args.eval_max_tokens < 1:
        parser.error("--eval-max-tokens must be >= 1")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be >= 1")
    if args.inferrax_expert_cache_mib is not None and args.inferrax_expert_cache_mib < 0:
        parser.error("--inferrax-expert-cache-mib must be >= 0")
    if args.inferrax_lookahead is not None and not (0 <= args.inferrax_lookahead <= 15):
        parser.error("--inferrax-lookahead must be in [0, 15]")
    systemone_image_counts: tuple[int, ...] | None = None
    if args.systemone_image_counts is not None:
        raw_img_counts = [x.strip() for x in args.systemone_image_counts.split(",") if x.strip()]
        if not raw_img_counts:
            parser.error("--systemone-image-counts requires at least one positive integer")
        try:
            systemone_image_counts = tuple(int(x) for x in raw_img_counts)
        except ValueError:
            parser.error("--systemone-image-counts requires comma-separated positive integers")
        if any(c < 1 for c in systemone_image_counts):
            parser.error("--systemone-image-counts requires positive integers")
    try:
        systemone_image_size = parse_vision_size(args.systemone_image_size)
    except ValueError as exc:
        parser.error(str(exc))
    context_length = args.context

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

    genie_kv_format = args.genie_kv_format
    genie_activation_format = args.genie_activation_format
    genie_cached_state_format = args.genie_cached_state_format
    genie_no_ane_accelerate = args.genie_no_ane_accelerate
    genie_no_expert_streaming = args.genie_no_expert_streaming
    genie_mask_eos_on_ignore_eos = args.genie_mask_eos_on_ignore_eos
    splash_aligned = args.splash_aligned
    splash_disable_ane = args.splash_disable_ane
    splash_ssd_cache_quota = args.splash_ssd_cache_quota
    omlx_kv_format = args.omlx_kv_format
    omlx_ane_prefill = args.omlx_ane_prefill
    omlx_a8_prefill = args.omlx_a8_prefill
    kapitsa_profile = args.kapitsa_profile
    kapitsa_kv_int8 = args.kapitsa_kv_int8
    kapitsa_disk_cache = args.kapitsa_disk_cache
    strata_preset = args.strata_preset
    mlx_dspark_kv_bits = args.mlx_dspark_kv_bits
    prefix_cache_mode = args.prefix_cache
    align_concurrency = args.align_concurrency
    force_drafter = args.force_drafter
    genie_prefix_cache_cold = args.genie_prefix_cache_cold
    genie_prefix_cache_disk_quota = args.genie_prefix_cache_disk_quota
    agentx_temperature = args.agentx_temperature
    agentx_top_p = args.agentx_top_p
    agentx_top_k = args.agentx_top_k
    agentx_seed = args.agentx_seed

    if args.profile is not None:
        prof = resolve_bench_profile(args.profile, tuple(m.key for m in models), suites)
        for flag_name, cur_val, prof_key in (
            ("--genie-kv-format", genie_kv_format, "genie_kv_format"),
            ("--genie-activation-format", genie_activation_format, "genie_activation_format"),
            ("--genie-cached-state-format", genie_cached_state_format, "genie_cached_state_format"),
            ("--omlx-kv-format", omlx_kv_format, "omlx_kv_format"),
            ("--mlx-dspark-kv-bits", mlx_dspark_kv_bits, "mlx_dspark_kv_bits"),
            ("--kapitsa-profile", kapitsa_profile, "kapitsa_profile"),
        ):
            expected = prof[prof_key]
            if expected is not None and cur_val is not None and cur_val != expected:
                parser.error(
                    f"cannot combine --profile {args.profile} with conflicting {flag_name}={cur_val} "
                    f"(profile requires {expected!r}); omit --profile for custom precision flags"
                )
        if not bool(prof["splash_aligned"]) and (splash_aligned or splash_disable_ane):
            parser.error(
                f"cannot combine --profile {args.profile} with --splash-aligned or --splash-disable-ane; "
                "use --profile genie or omit --profile"
            )
        if strata_preset != "default" and strata_preset != str(prof["strata_preset"]):
            parser.error(
                f"cannot combine --profile {args.profile} with conflicting --strata-preset={strata_preset} "
                f"(profile requires {prof['strata_preset']!r}); omit --profile for custom strata presets"
            )
        if bool(prof["genie_use_uzu_checkpoint"]):
            if len(models) > 1 and "genie" not in model_overrides:
                parser.error(
                    "--profile uzu with multiple --models requires explicit --model-dir genie=<path> "
                    "or a single --model"
                )
            if "genie" in engines and "genie" not in model_overrides:
                target_model = models[0]
                if not target_model.uzu_model_id:
                    parser.error(
                        f"--profile uzu is unsupported for model {target_model.key!r} "
                        "(no uzu_model_id in catalog); pass --model-dir genie=<path> or choose another profile"
                    )
                model_overrides["genie"] = paths.model_format_dir("uzu", target_model.key)
        genie_kv_format = prof["genie_kv_format"]  # type: ignore[assignment]
        genie_activation_format = prof["genie_activation_format"]  # type: ignore[assignment]
        genie_cached_state_format = prof["genie_cached_state_format"]  # type: ignore[assignment]
        genie_no_ane_accelerate = genie_no_ane_accelerate or bool(prof["genie_no_ane_accelerate"])
        genie_mask_eos_on_ignore_eos = genie_mask_eos_on_ignore_eos or bool(
            prof["genie_mask_eos_on_ignore_eos"]
        )
        splash_aligned = bool(prof["splash_aligned"])
        splash_disable_ane = bool(prof["splash_disable_ane"])
        if prof["omlx_kv_format"] is not None:
            omlx_kv_format = str(prof["omlx_kv_format"])
        omlx_ane_prefill = omlx_ane_prefill or bool(prof["omlx_ane_prefill"])
        omlx_a8_prefill = omlx_a8_prefill or bool(prof["omlx_a8_prefill"])
        strata_preset = str(prof["strata_preset"])
        if prof["mlx_dspark_kv_bits"] is not None:
            mlx_dspark_kv_bits = int(prof["mlx_dspark_kv_bits"])  # type: ignore[arg-type]
        if prof["kapitsa_profile"] is not None:
            kapitsa_profile = str(prof["kapitsa_profile"])
        kapitsa_kv_int8 = kapitsa_kv_int8 or bool(prof["kapitsa_kv_int8"])
        if "agentx" in suites:
            if prefix_cache_mode == "auto":
                prefix_cache_mode = str(prof["prefix_cache_mode"])
            align_concurrency = True
            force_drafter = True
            genie_prefix_cache_cold = True
            if genie_prefix_cache_disk_quota == "8g":
                genie_prefix_cache_disk_quota = str(prof["genie_prefix_cache_disk_quota"])
            if splash_ssd_cache_quota == "8G":
                splash_ssd_cache_quota = str(prof["splash_ssd_cache_quota"])
            if agentx_temperature is None:
                agentx_temperature = float(prof["agentx_temperature"])  # type: ignore[arg-type]
            if agentx_top_p is None:
                agentx_top_p = float(prof["agentx_top_p"])  # type: ignore[arg-type]
            if agentx_top_k is None:
                agentx_top_k = int(prof["agentx_top_k"])  # type: ignore[arg-type]
            if agentx_seed is None:
                agentx_seed = int(prof["agentx_seed"])  # type: ignore[arg-type]

    if "ppl" in suites and not args.eval_ppl_corpus and not args.dry_run:
        parser.error("--suites ppl requires --eval-ppl-corpus <path>")

    return BenchConfig(
        paths=paths,
        models=models,
        profile=args.profile,
        engines=engines,
        suites=suites,
        prefill_lengths=prefill_lengths,
        decode_tokens=args.decode_tokens,
        cached_prompt_tokens=args.cached_prompt_tokens,
        vision_size=vision_size,
        vision_max_tokens=args.vision_max_tokens,
        prefix_cache_mode=prefix_cache_mode,
        concurrencies=concurrencies,
        align_concurrency=align_concurrency,
        reps=args.reps,
        cooldown_s=args.cooldown_s,
        context_length=context_length,
        speculative_mode=args.speculative_mode,
        force_drafter=force_drafter,
        splash_disable_ane=splash_disable_ane,
        splash_aligned=splash_aligned,
        splash_ssd_cache_quota=splash_ssd_cache_quota,
        splash_model_format=args.splash_model_format,
        mlx_dspark_kv_bits=mlx_dspark_kv_bits,
        strata_preset=strata_preset,
        omlx_kv_format=omlx_kv_format,
        omlx_spec_method=args.omlx_spec_method,
        omlx_hot_cache_size=args.omlx_hot_cache_size,
        omlx_ssd_cache=args.omlx_ssd_cache,
        omlx_ssd_cache_quota=args.omlx_ssd_cache_quota,
        omlx_ane_prefill=omlx_ane_prefill,
        omlx_a8_prefill=omlx_a8_prefill,
        kapitsa_profile=kapitsa_profile,
        kapitsa_kv_int8=kapitsa_kv_int8,
        kapitsa_disk_cache=kapitsa_disk_cache,
        genie_activation_format=genie_activation_format,
        genie_kv_format=genie_kv_format,
        genie_cached_state_format=genie_cached_state_format,
        genie_no_ane_accelerate=genie_no_ane_accelerate,
        genie_no_expert_streaming=genie_no_expert_streaming,
        genie_mask_eos_on_ignore_eos=genie_mask_eos_on_ignore_eos,
        genie_prefix_cache_cold=genie_prefix_cache_cold,
        genie_prefix_cache_disk_quota=genie_prefix_cache_disk_quota,
        genie_spec_method=args.genie_spec_method,
        inferrax_quant=args.inferrax_quant,
        inferrax_kv_cache=args.inferrax_kv_cache,
        inferrax_expert_cache_mib=args.inferrax_expert_cache_mib,
        inferrax_lookahead=args.inferrax_lookahead,
        mlx_variant=args.mlx_variant,
        clover_acceptance=args.clover_acceptance,
        clover_verify_experts=args.clover_verify_experts,
        clover_penalties=args.clover_penalties,
        agentx_dataset=args.agentx_dataset,
        agentx_duration_s=args.agentx_duration,
        agentx_concurrency=args.agentx_concurrency,
        agentx_bin=Path(args.agentx_bin) if args.agentx_bin else None,
        agentx_temperature=agentx_temperature,
        agentx_top_p=agentx_top_p,
        agentx_top_k=agentx_top_k,
        agentx_seed=agentx_seed,
        eval_duration_s=args.eval_duration,
        eval_drain_timeout_s=args.eval_drain_timeout,
        eval_max_items=args.eval_max_items,
        eval_concurrency=args.eval_concurrency,
        eval_reasoning_effort=args.eval_reasoning_effort,
        eval_temperature=args.eval_temperature,
        eval_top_p=args.eval_top_p,
        eval_top_k=args.eval_top_k,
        eval_seed=args.eval_seed,
        eval_max_tokens=args.eval_max_tokens,
        eval_dataset_dir=Path(args.eval_dataset_dir) if args.eval_dataset_dir else None,
        eval_ppl_corpus=Path(args.eval_ppl_corpus) if args.eval_ppl_corpus else None,
        eval_ppl_corpus_sha256=args.eval_ppl_corpus_sha256,
        eval_ppl_max_rel_delta=args.eval_ppl_max_rel_delta,
        max_images=args.max_images,
        systemone_image_counts=systemone_image_counts,
        systemone_image_size=systemone_image_size,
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
    if "--list-profiles" in raw_argv:
        print(format_bench_profiles_table())
        return 0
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
        f"engines={','.join(config.engines)} speculative_mode={config.speculative_mode} "
        f"profile={config.profile or 'custom'} "
        f"genie=(kv={config.genie_kv_format or 'default'},act={config.genie_activation_format or 'default'},"
        f"state={config.genie_cached_state_format or 'default'},"
        f"no_expert_streaming={config.genie_no_expert_streaming},"
        f"cold={config.genie_prefix_cache_cold})"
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
    ran_live_arm = False
    with exclusive_lock(config.paths.lock_file):
        for model in config.models:
            model_paths, draft_paths = prepared[model.key]
            arms = plan_arms(config, model, model_paths, draft_paths)
            for arm in arms:
                is_live = (not config.dry_run) and (arm.skip_reason is None) and (arm.model_path is not None)
                if is_live and ran_live_arm and config.cooldown_s > 0:
                    print(
                        f"[bench] cooling down {config.cooldown_s:g}s before "
                        f"({model.key}) {arm.display_name}..."
                    )
                    time.sleep(config.cooldown_s)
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
                if is_live:
                    ran_live_arm = True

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
