"""Configuration, unified cache layout, model catalog, and engine registry."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import platform
import subprocess


DEFAULT_BENCH_HOME = Path.home() / ".cache" / "genie-bench"
ALL_ENGINES = ("genie", "dllm.cpp", "llama.cpp", "mlx-lm", "mlx-vlm", "mlx-dspark", "uzu", "splash", "strata", "omlx", "kapitsa", "inferrax")
STRATA_PRESETS = ("default", "m5-exact", "m5-fast")
OMLX_KV_FORMATS = ("bf16", "affine8", "affine4", "turboquant")
OMLX_SPEC_METHODS = ("dflash2", "mtp")
GENIE_SPEC_METHODS = ("dflash2", "mtp")
INFERRAX_QUANTS = ("native", "nvfp4", "mxfp4", "int4-row", "int8-row", "mxfp8", "nvfp8", "int4", "int8", "fp16", "bf16")
INFERRAX_KV_FORMATS = ("fp16", "fp32")
KAPITSA_PROFILES = ("precise", "fast")
MLX_DYNAMIC_VARIANTS = ("4bit-dynamic", "5bit-dynamic", "8bit-dynamic", "oq4e-mtp")
CLOVER_ACCEPTANCE_POLICIES = ("entropy", "exact")
CLOVER_VERIFY_EXPERTS_CHOICES = (6, 8)
CLOVER_PENALTY_MODES = ("on", "off")
DEFAULT_TEXT_SUITES = ("prefill", "decode", "cached", "concurrent", "multiturn")
VISION_SUITES = ("vision", "vision_concurrent")
VISION_EVAL_SUITES = ("mmmu-pro",)
AGENTX_SUITES = ("agentx",)
PPL_SUITES = ("ppl",)
SPLASH_MODEL_FORMATS = ("gguf", "mlx")
EVAL_SUITES = ("seceval", "humaneval", "livecodebench", "mmmu-pro", "math500", "aime2024", "aime2025", "gpqa-diamond", "zebralogic")
DECISION_EVAL_SUITES = ("typed-decisions", "safeagents-judge", "workflow-evals")
DECISION_PERF_SUITES = ("systemone",)
DECISION_SUITES = DECISION_EVAL_SUITES + DECISION_PERF_SUITES
ASR_EVAL_SUITES = ("asr-samples", "open-asr", "fleurs", "asr-silence")
ASR_PERF_SUITES = ("asr-perf",)
ASR_SUITES = ASR_EVAL_SUITES + ASR_PERF_SUITES
GENERATIVE_SUITES = DEFAULT_TEXT_SUITES + VISION_SUITES + AGENTX_SUITES + EVAL_SUITES + PPL_SUITES
ALL_SUITES = GENERATIVE_SUITES + DECISION_SUITES + ASR_SUITES
DEFAULT_AGENTX_DATASET = "semianalysis_cc_traces_weka_062126"
DEFAULT_AGENTX_DURATION_S = 900
DEFAULT_AGENTX_CONCURRENCY = 2
DEFAULT_AGENTX_CONTEXT_LENGTH = 131072
EVAL_REASONING_EFFORTS = ("off", "none", "low", "medium", "high", "xhigh", "max")
HIGH_REASONING_EFFORTS = ("high", "xhigh", "max")


def suites_require_vision(suites: tuple[str, ...]) -> bool:
    """Return True when any selected suite sends multimodal image inputs."""

    return any(s in VISION_SUITES or s in VISION_EVAL_SUITES for s in suites)


def is_valid_eval_reasoning_effort(value: str | None) -> bool:
    """Return whether `value` is a supported `--eval-reasoning-effort` token.

    Accepts canonical aliases (`off`, `none`, `low`, `medium`, `high`, `xhigh`,
    `max`) and unsigned integer percentages `"0"`..`"100"` (for models such as
    DeepSeek-V4.1 that accept numeric reasoning effort like `50`).
    """

    if value is None:
        return True
    norm = value.strip().lower()
    if norm in EVAL_REASONING_EFFORTS:
        return True
    if norm.isdigit():
        num = int(norm)
        return 0 <= num <= 100
    return False


def is_high_eval_reasoning_effort(value: str | None) -> bool:
    """Return whether `value` warrants extended eval context and output token budgets."""

    if value is None:
        return False
    norm = value.strip().lower()
    if norm in HIGH_REASONING_EFFORTS:
        return True
    if norm.isdigit():
        return int(norm) >= 50
    return False


DEFAULT_EVAL_CONTEXT_LENGTH = 65536
DEFAULT_EVAL_MAX_TOKENS_HIGH = 32768
DEFAULT_EVAL_MAX_TOKENS = 4096
DEFAULT_EVAL_REQUEST_TIMEOUT_S = 1800.0
DEFAULT_EVAL_CONCURRENCY = 4
DEFAULT_EVAL_DRAIN_TIMEOUT_S = 120.0
DEFAULT_EVAL_SEED = 42
SPECULATIVE_MODES = ("off", "on", "both")
PREFIX_CACHE_MODES = ("auto", "on", "off")
DFLASH2_FORMATS = ("genie-fp8", "gguf", "bf16")
GENIE_ACTIVATION_FORMATS = ("bf16", "fp32", "int8", "auto")
GENIE_KV_FORMATS = ("bf16", "int8", "hqk4v3", "fp32")
GENIE_CACHED_STATE_FORMATS = ("exact", "int8")
BENCH_PROFILES = ("native", "genie", "splash", "uzu")
AGENTX_CANONICAL_SAMPLING = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "seed": 42,
}


@dataclass(frozen=True)
class ProfileSpec:
    """Declarative benchmark alignment profile specification."""

    name: str
    summary: str
    genie_kv_format: str
    genie_activation_format: str
    genie_cached_state_gdn: str | None
    genie_no_ane_accelerate: bool = False
    genie_mask_eos_on_ignore_eos: bool = False
    genie_use_uzu_checkpoint: bool = False
    splash_aligned: bool = False
    splash_disable_ane_on_gdn: bool = False
    omlx_kv_format: str | None = None
    omlx_ane_prefill: bool = False
    omlx_a8_prefill: bool = False
    kapitsa_profile: str | None = None
    kapitsa_kv_int8: bool = False
    kapitsa_disk_cache: str = "8G"
    strata_preset: str = "default"
    mlx_dspark_kv_bits: int | None = None


PROFILE_SPECS: dict[str, ProfileSpec] = {
    "native": ProfileSpec(
        name="native",
        summary="Each engine's own factory defaults (no cross-engine coercion)",
        genie_kv_format="bf16",
        genie_activation_format="bf16",
        genie_cached_state_gdn="exact",
        splash_aligned=False,
        splash_disable_ane_on_gdn=False,
        strata_preset="default",
    ),
    "genie": ProfileSpec(
        name="genie",
        summary="Align all engines to genie's exact baseline (bf16 KV/act, exact GDN, GPU)",
        genie_kv_format="bf16",
        genie_activation_format="bf16",
        genie_cached_state_gdn="exact",
        splash_aligned=True,
        splash_disable_ane_on_gdn=True,
        omlx_kv_format="bf16",
        strata_preset="m5-exact",
        kapitsa_profile="precise",
        kapitsa_kv_int8=False,
    ),
    "splash": ProfileSpec(
        name="splash",
        summary="Align all engines to splash's quantized throughput config (int8 KV, auto W4A8, int8 GDN, ANE)",
        genie_kv_format="int8",
        genie_activation_format="auto",
        genie_cached_state_gdn="int8",
        genie_mask_eos_on_ignore_eos=True,
        splash_aligned=False,
        splash_disable_ane_on_gdn=False,
        omlx_kv_format="affine8",
        omlx_ane_prefill=True,
        omlx_a8_prefill=True,
        strata_preset="m5-fast",
        mlx_dspark_kv_bits=8,
        kapitsa_profile="fast",
        kapitsa_kv_int8=True,
    ),
    "uzu": ProfileSpec(
        name="uzu",
        summary="Same-model uzu checkpoint pure-GPU PK (bf16 KV/act, genie on uzu weights, ANE off)",
        genie_kv_format="bf16",
        genie_activation_format="bf16",
        genie_cached_state_gdn="exact",
        genie_no_ane_accelerate=True,
        genie_use_uzu_checkpoint=True,
        splash_aligned=False,
        splash_disable_ane_on_gdn=False,
        strata_preset="default",
    ),
}


def format_bench_profiles_table() -> str:
    """Render a concise human-readable summary of all named benchmark profiles."""
    lines = ["Named benchmark profiles (--profile <name>):"]
    for name in BENCH_PROFILES:
        spec = PROFILE_SPECS[name]
        lines.append(f"  {spec.name:<8} {spec.summary}")
    return "\n".join(lines)


def model_has_gdn_cached_state(model_key: str) -> bool:
    """Return True for hybrid GDN/recurrent architectures supporting --cached-state-format."""
    spec = MODEL_CATALOG.get(model_key)
    if spec is not None:
        return spec.has_gdn_cached_state
    return model_key.startswith(("qwen3.", "qwen4"))


def resolve_bench_profile(
    profile: str,
    model_keys: tuple[str, ...],
    suites: tuple[str, ...],
) -> dict[str, object]:
    """Resolve canonical precision/cache/sampling flags for a named benchmark profile.

    Keeping profile definitions in one table prevents CLI drift between
    docs/bench.md, tools/bench/reproduce.sh, and ad-hoc verification runs.
    """
    if profile not in PROFILE_SPECS:
        raise ValueError(f"invalid profile {profile!r}; expected one of {BENCH_PROFILES}")
    spec = PROFILE_SPECS[profile]
    has_gdn = any(model_has_gdn_cached_state(k) for k in model_keys)
    is_agentx = "agentx" in suites
    resolved: dict[str, object] = {
        "genie_kv_format": spec.genie_kv_format,
        "genie_activation_format": spec.genie_activation_format,
        "genie_cached_state_format": spec.genie_cached_state_gdn if has_gdn else None,
        "genie_no_ane_accelerate": spec.genie_no_ane_accelerate,
        "genie_mask_eos_on_ignore_eos": spec.genie_mask_eos_on_ignore_eos and is_agentx,
        "genie_use_uzu_checkpoint": spec.genie_use_uzu_checkpoint,
        "splash_aligned": spec.splash_aligned,
        "splash_disable_ane": spec.splash_disable_ane_on_gdn and has_gdn,
        "omlx_kv_format": spec.omlx_kv_format,
        "omlx_ane_prefill": spec.omlx_ane_prefill,
        "omlx_a8_prefill": spec.omlx_a8_prefill,
        "strata_preset": spec.strata_preset,
        "mlx_dspark_kv_bits": spec.mlx_dspark_kv_bits,
        "kapitsa_profile": spec.kapitsa_profile,
        "kapitsa_kv_int8": spec.kapitsa_kv_int8,
    }
    if is_agentx:
        resolved.update(
            {
                "prefix_cache_mode": "on",
                "align_concurrency": True,
                "force_drafter": True,
                "genie_prefix_cache_cold": True,
                "genie_prefix_cache_disk_quota": "8g",
                "splash_ssd_cache_quota": "8G",
                "agentx_temperature": AGENTX_CANONICAL_SAMPLING["temperature"],
                "agentx_top_p": AGENTX_CANONICAL_SAMPLING["top_p"],
                "agentx_top_k": AGENTX_CANONICAL_SAMPLING["top_k"],
                "agentx_seed": AGENTX_CANONICAL_SAMPLING["seed"],
            }
        )
    return resolved


@dataclass(frozen=True)
class ModelSpec:
    """Per-format upstream references for one logical benchmark model."""

    key: str
    display_name: str
    # GGUF (shared by llama.cpp, splash, and GGUF-only genie models)
    gguf_repo: str
    gguf_file: str
    # MLX 4-bit safetensors (shared by genie and mlx-lm)
    mlx_repo: str
    # Base HF weights for Genie conversion (tools/convert)
    base_repo: str
    # Optional multi-shard GGUF glob pattern (e.g. "IQ1_M/*.gguf") when split shards exist
    gguf_include: str = ""
    # Optional root/auxiliary PLE/Engram GGUF file in `gguf_repo`
    ple_file: str = ""
    # Optional GGUF multimodal projector sibling (`mmproj-*.gguf`) in `gguf_repo`
    mmproj_file: str = ""
    # uzu / Mirai registry identifier (empty when unavailable upstream)
    uzu_model_id: str = ""
    # Optional Splash direct model selector (defaults to local GGUF path)
    splash_model: str = ""
    # Optional Kapitsa-specific HF MLX repo (when Kapitsa requires an unfolded layout distinct from `mlx_repo`)
    kapitsa_repo: str = ""
    # Optional Strata proprietary `.strata` pack repository and filenames
    strata_repo: str = ""
    strata_file: str = ""
    strata_vision_file: str = ""
    # Verified DFlash2 drafter repositories and checkpoint selectors
    dflash2_genie_repo: str = ""
    dflash2_genie_subdir: str = ""
    dflash2_gguf_repo: str = ""
    dflash2_gguf_file: str = ""
    dflash2_bf16_repo: str = ""
    # Bundled speculator subdirectory inside target checkpoint (e.g. "dfly" for hy_v4_flash)
    bundled_speculator_subdir: str = ""
    # Speculative variant label used in arm names and tables ("dflash2", "dfly2", or "self-spec")
    speculator_label: str = "dflash2"
    # Optional named MLX dynamic checkpoint variants (`(variant_name, hf_repo)` pairs)
    mlx_variant_repos: tuple[tuple[str, str], ...] = ()
    # Explicit decoding policy labels keyed by `"<engine>:<variant>"`
    default_decoding_policies: tuple[tuple[str, str], ...] = ()
    # Model-specific unsupported engines / DFlash2 modes (`(engine, reason)` pairs)
    unsupported_engines: tuple[tuple[str, str], ...] = ()
    unsupported_dflash2_engines: tuple[tuple[str, str], ...] = ()
    # Explicit engine/architecture capability flags
    has_gdn_cached_state: bool = False
    is_sparse_moe: bool = False
    has_split_ple_shard: bool = False
    gate_vision_by_suite: bool = False
    supports_numeric_reasoning_effort: bool = False
    is_decision_model: bool = False
    is_asr_model: bool = False
    is_self_speculative: bool = False
    default_suites: tuple[str, ...] = ()
    kapitsa_uses_mtp: bool = False
    kapitsa_default_profile: str = "precise"
    inferrax_uses_mtp: bool = False

    def unsupported_engine_reason(self, engine: str) -> str | None:
        for name, reason in self.unsupported_engines:
            if name == engine:
                return reason
        return None

    def unsupported_dflash2_reason(self, engine: str) -> str | None:
        for name, reason in self.unsupported_dflash2_engines:
            if name == engine:
                return reason
        return None

    def resolve_mlx_repo(self, variant: str | None = None) -> str:
        if variant is None:
            return self.mlx_repo
        for name, repo in self.mlx_variant_repos:
            if name == variant:
                return repo
        raise ValueError(
            f"model {self.key!r} has no MLX variant {variant!r}; "
            f"available: {[name for name, _ in self.mlx_variant_repos]}"
        )

    def decoding_policy_for(self, engine: str, variant: str) -> str | None:
        lookup = f"{engine}:{variant}"
        for key, desc in self.default_decoding_policies:
            if key == lookup:
                return desc
        return None


MODEL_CATALOG: dict[str, ModelSpec] = {
    "qwen3.8-27b": ModelSpec(
        key="qwen3.8-27b",
        display_name="Qwen3.8-27B (4-bit)",
        gguf_repo="unsloth/Qwen3.8-27B-GGUF",
        gguf_file="Qwen3.8-27B-UD-Q4_K_M.gguf",
        mmproj_file="mmproj-BF16.gguf",
        mlx_repo="mlx-community/Qwen3.8-27B-4bit",
        base_repo="Qwen/Qwen3.8-27B",
        uzu_model_id="trymirai/Qwen3.8-27B-M",
        splash_model="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        dflash2_genie_repo=(
            "nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-"
            "Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2"
        ),
        dflash2_genie_subdir="BF16/DFlash2-FP8",
        dflash2_gguf_repo="z-lab/Qwen3.8-27B-DFlash2-GGUF",
        dflash2_gguf_file="Qwen3.8-27B-DFlash2-Q8_0.gguf",
        dflash2_bf16_repo="incoai/Qwen3.8-27B-DFlash2",
        has_gdn_cached_state=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "qwen3.5-9b": ModelSpec(
        key="qwen3.5-9b",
        display_name="Qwen3.5-9B (4-bit)",
        gguf_repo="unsloth/Qwen3.5-9B-GGUF",
        gguf_file="Qwen3.5-9B-Q4_K_M.gguf",
        mmproj_file="mmproj-BF16.gguf",
        mlx_repo="mlx-community/Qwen3.5-9B-4bit",
        base_repo="Qwen/Qwen3.5-9B",
        uzu_model_id="trymirai/Qwen3.5-9B-M",
        splash_model="unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
        has_gdn_cached_state=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "qwen3.5-27b": ModelSpec(
        key="qwen3.5-27b",
        display_name="Qwen3.5-27B (4-bit)",
        gguf_repo="unsloth/Qwen3.5-27B-GGUF",
        gguf_file="Qwen3.5-27B-Q4_K_M.gguf",
        mmproj_file="mmproj-BF16.gguf",
        mlx_repo="mlx-community/Qwen3.5-27B-4bit",
        base_repo="Qwen/Qwen3.5-27B",
        uzu_model_id="",
        splash_model="unsloth/Qwen3.5-27B-GGUF:Q4_K_M",
        has_gdn_cached_state=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "qwen3.6-35b-a3b": ModelSpec(
        key="qwen3.6-35b-a3b",
        display_name="Qwen3.6-35B-A3B (4-bit)",
        gguf_repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        gguf_file="Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        mmproj_file="mmproj-BF16.gguf",
        mlx_repo="mlx-community/Qwen3.6-35B-A3B-4bit",
        base_repo="Qwen/Qwen3.6-35B-A3B",
        uzu_model_id="",
        splash_model="unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
        dflash2_bf16_repo="incoai/Qwen3.6-35B-A3B-DFlash2",
        has_gdn_cached_state=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "inkling-2-mini": ModelSpec(
        key="inkling-2-mini",
        display_name="Inkling-2-Mini (4-bit)",
        gguf_repo="unsloth/Inkling-2-Mini-GGUF",
        gguf_file="Inkling-2-Mini-UD-Q4_K_M.gguf",
        mmproj_file="mmproj-BF16.gguf",
        mlx_repo="mlx-community/Inkling-2-Mini-4bit",
        base_repo="thinkingmachines/Inkling-2-Mini",
        uzu_model_id="",
        splash_model="unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M",
        strata_repo="strata-engine/Inkling-2-Mini-Strata",
        strata_file="Inkling-2-Mini-SQ-20.strata",
        strata_vision_file="Inkling-2-Mini-Vision.strata",
        dflash2_bf16_repo="incoai/Inkling-2-Mini-DFlash2",
        is_sparse_moe=True,
        kapitsa_default_profile="fast",
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("mlx-lm", "mlx-lm does not support inkling2_loop architecture"),
            ("uzu", "uzu does not support inkling2_loop architecture"),
            ("inferrax", "inferrax does not support inkling2_loop architecture"),
        ),
        unsupported_dflash2_engines=(
            (
                "llama.cpp",
                "llama.cpp does not support DFlash2 speculative decoding on inkling2_loop",
            ),
            (
                "omlx",
                "oMLX does not support external DFlash2 on inkling2_loop (requires bundled mtp.safetensors)",
            ),
        ),
    ),
    "hy4-flash": ModelSpec(
        key="hy4-flash",
        display_name="Hy4-Flash (MLX Q4s)",
        gguf_repo="",
        gguf_file="",
        mmproj_file="",
        mlx_repo="inferencerlabs/Hy4-flash-MLX-Q4s",
        base_repo="tencent/Hy4-flash",
        uzu_model_id="",
        splash_model="",
        dflash2_genie_repo="inferencerlabs/Hy4-flash-MLX-Q4s",
        dflash2_genie_subdir="dfly",
        bundled_speculator_subdir="dfly",
        speculator_label="dfly2",
        is_sparse_moe=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            (
                "llama.cpp",
                "llama.cpp does not support hy_v4_flash architecture (MLA + DSA + Engram)",
            ),
            (
                "mlx-lm",
                "mlx-lm does not support hy_v4_flash architecture (Engram + DFly2)",
            ),
            (
                "mlx-dspark",
                "mlx-dspark does not support hy_v4_flash architecture or DFly2",
            ),
            ("uzu", "uzu does not support hy_v4_flash architecture"),
            (
                "splash",
                "splash does not support hy_v4_flash architecture (Engram + DFly2)",
            ),
            (
                "strata",
                "strata-inkling only supports Inkling-2-Mini (.strata)",
            ),
            (
                "omlx",
                "oMLX model discovery does not recognize Hy4-flash-MLX-Q4s engrams/ shard layout without a top-level safetensors index",
            ),
            (
                "mlx-vlm",
                "mlx-vlm does not support hy_v4_flash architecture (Engram + DFly2)",
            ),
            (
                "inferrax",
                "inferrax does not support hy_v4_flash architecture (Engram + DFly2)",
            ),
        ),
    ),
    "minicpm5-15b-a2.5b": ModelSpec(
        key="minicpm5-15b-a2.5b",
        display_name="MiniCPM5-15B-A2.5B (4-bit)",
        gguf_repo="openbmb/MiniCPM5-15B-A2.5B-GGUF",
        gguf_file="MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        mmproj_file="",
        mlx_repo="openbmb/MiniCPM5-15B-A2.5B-MLX",
        base_repo="openbmb/MiniCPM5-15B-A2.5B",
        uzu_model_id="",
        splash_model="",
        is_sparse_moe=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("mlx-lm", "mlx-lm does not support minicpm5_moe architecture"),
            ("mlx-dspark", "mlx-dspark does not support minicpm5_moe architecture"),
            ("uzu", "uzu does not support minicpm5_moe architecture"),
            ("splash", "splash does not support minicpm5_moe architecture"),
            ("strata", "strata does not support minicpm5_moe architecture"),
            ("omlx", "omlx relies on mlx-lm which does not support minicpm5_moe"),
            ("kapitsa", "kapitsa does not support minicpm5_moe architecture"),
            ("inferrax", "inferrax does not support minicpm5_moe architecture"),
        ),
    ),
    "qwen4-35b-a3b": ModelSpec(
        key="qwen4-35b-a3b",
        display_name="Qwen4-35B-A3B (4-bit)",
        gguf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        gguf_file="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        mmproj_file="",
        mlx_repo="mlx-community/Qwen4-35B-A3B-4bit",
        base_repo="Qwen/Qwen4-35B-A3B",
        uzu_model_id="",
        splash_model="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        kapitsa_repo="nace-ai/Qwen4-35B-A3B-MLX-4bit",
        dflash2_bf16_repo="RadixArk/Qwen4-35B-A3B-Dflash2",
        has_gdn_cached_state=True,
        kapitsa_uses_mtp=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("uzu", "uzu does not support qwen4_moe architecture"),
            ("mlx-dspark", "mlx-dspark does not support qwen4_moe architecture"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "swift-qwen4-35b-a3b": ModelSpec(
        key="swift-qwen4-35b-a3b",
        display_name="Swift-Qwen4-35B-A3B (4-bit)",
        gguf_repo="ukisai/Swift-Qwen4-35B-A3B-GGUF",
        gguf_file="",
        mmproj_file="",
        mlx_repo="gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic",
        base_repo="ukisai/Swift-Qwen4-35B-A3B",
        uzu_model_id="",
        splash_model="",
        dflash2_bf16_repo="RadixArk/Qwen4-35B-A3B-Dflash2",
        bundled_speculator_subdir="speculator",
        mlx_variant_repos=(
            ("4bit-dynamic", "gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic"),
            ("5bit-dynamic", "gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic"),
            ("8bit-dynamic", "gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic"),
        ),
        has_gdn_cached_state=True,
        kapitsa_uses_mtp=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("uzu", "uzu does not support qwen4_moe architecture"),
            ("mlx-dspark", "mlx-dspark does not support qwen4_moe architecture"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "cyber-frost-35b": ModelSpec(
        key="cyber-frost-35b",
        display_name="Cyber-Frost-35B (4-bit)",
        gguf_repo="",
        gguf_file="",
        mmproj_file="",
        mlx_repo="gpustack/Cyber-Frost-35B-MLX-4bit-dynamic",
        base_repo="Blackfrost-AI/Cyber-Frost-35B",
        uzu_model_id="",
        splash_model="",
        dflash2_bf16_repo="Blackfrost-AI/Cyber-Frost-35B-DFlash2",
        bundled_speculator_subdir="speculator",
        has_gdn_cached_state=True,
        kapitsa_uses_mtp=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("uzu", "uzu does not support qwen4_moe architecture"),
            ("mlx-dspark", "mlx-dspark does not support qwen4_moe architecture"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "nemochonk-nano-95b": ModelSpec(
        key="nemochonk-nano-95b",
        display_name="NemoChonk-Nano-95B-A7B-Preview (4-bit)",
        gguf_repo="",
        gguf_file="",
        mmproj_file="",
        mlx_repo="gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic",
        base_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        uzu_model_id="",
        splash_model="",
        dflash2_bf16_repo="TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
        bundled_speculator_subdir="speculator",
        mlx_variant_repos=(
            ("4bit-dynamic", "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic"),
            ("5bit-dynamic", "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-5bit-dynamic"),
            ("8bit-dynamic", "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-8bit-dynamic"),
            ("oq4e-mtp", "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"),
        ),
        has_gdn_cached_state=True,
        is_sparse_moe=True,
        inferrax_uses_mtp=True,
        unsupported_engines=(
            ("dllm.cpp", "dllm.cpp only supports block-diffusion models (clover_moe)"),
            ("llama.cpp", "llama.cpp has no GGUF configured for mistral_large5 (nemochonk-nano-95b)"),
            ("mlx-dspark", "mlx-dspark does not support mistral_large5 architecture"),
            ("uzu", "uzu does not support mistral_large5 architecture"),
            ("splash", "splash does not support mistral_large5 architecture"),
            ("strata", "strata-inkling only supports Inkling-2-Mini (.strata)"),
        ),
    ),
    "muse-glimmer-1.5-30b": ModelSpec(
        key="muse-glimmer-1.5-30b",
        display_name="Muse-Glimmer-1.5-30B (4-bit)",
        gguf_repo="meta-models/Muse-Glimmer-1.5-30B-GGUF",
        gguf_file="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        mmproj_file="mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        mlx_repo="gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic",
        base_repo="meta-models/Muse-Glimmer-1.5-30B",
        uzu_model_id="",
        splash_model="meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
        dflash2_bf16_repo="meta-models/Muse-Glimmer-1.5-30B-assistant",
        bundled_speculator_subdir="speculator",
        mlx_variant_repos=(
            ("4bit-dynamic", "gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic"),
            ("5bit-dynamic", "gpustack/Muse-Glimmer-1.5-30B-MLX-5bit-dynamic"),
            ("8bit-dynamic", "gpustack/Muse-Glimmer-1.5-30B-MLX-8bit-dynamic"),
        ),
        has_gdn_cached_state=False,
        unsupported_engines=tuple(
            (eng, f"{eng} does not support muse_glimmer architecture")
            for eng in ALL_ENGINES
            if eng not in ("genie", "splash")
        ),
    ),
    "clover-35b-a3b": ModelSpec(
        key="clover-35b-a3b",
        display_name="Clover-35B-A3B-Preview (MLX dynamic)",
        gguf_repo="Diffuspace/Clover-35B-A3B-Preview-GGUF",
        gguf_file="Clover-35B-A3B-Preview-Q4_0.gguf",
        mlx_repo="gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic",
        base_repo="Diffuspace/Clover-35B-A3B-Preview",
        mlx_variant_repos=(
            ("4bit-dynamic", "gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic"),
            ("5bit-dynamic", "gpustack/Clover-35B-A3B-Preview-MLX-5bit-dynamic"),
            ("8bit-dynamic", "gpustack/Clover-35B-A3B-Preview-MLX-8bit-dynamic"),
        ),
        speculator_label="self-spec",
        has_gdn_cached_state=True,
        is_self_speculative=True,
        default_decoding_policies=(
            ("genie:baseline", "AR (width=1, exact, e=8, penalties=off)"),
            ("genie:self-spec", "self-spec (width=16, entropy, e=8, coreset_top_p=0.9, penalties=on)"),
            ("dllm.cpp:baseline", "AR (width=0, exact, e=8, penalties=off)"),
            ("dllm.cpp:self-spec", "self-spec (width=16, entropy, e=6, coreset_top_p=0.9, penalties=on, c=1, T=0)"),
        ),
        unsupported_engines=tuple(
            (
                eng,
                f"{eng} does not support clover_moe block-diffusion architecture",
            )
            for eng in ALL_ENGINES
            if eng not in ("genie", "dllm.cpp")
        ),
    ),
    "clef-flash": ModelSpec(
        key="clef-flash",
        display_name="Clef-Flash",
        gguf_repo="",
        gguf_file="",
        mmproj_file="",
        mlx_repo="",
        base_repo="Cloudflare/clef-flash",
        uzu_model_id="",
        splash_model="",
        has_gdn_cached_state=True,
        is_decision_model=True,
        default_suites=DECISION_SUITES,
        unsupported_engines=tuple(
            (
                eng,
                f"{eng} does not support decision models / POST /v1/systemone (clef-flash)",
            )
            for eng in ALL_ENGINES
            if eng != "genie"
        ),
    ),
    "clef-2": ModelSpec(
        key="clef-2",
        display_name="Clef-2",
        gguf_repo="",
        gguf_file="",
        mmproj_file="",
        mlx_repo="gpustack/Clef-2-MLX-4bit-dynamic",
        base_repo="Cloudflare/clef-2",
        mlx_variant_repos=(
            ("4bit-dynamic", "gpustack/Clef-2-MLX-4bit-dynamic"),
            ("5bit-dynamic", "gpustack/Clef-2-MLX-5bit-dynamic"),
            ("8bit-dynamic", "gpustack/Clef-2-MLX-8bit-dynamic"),
        ),
        uzu_model_id="",
        splash_model="",
        has_gdn_cached_state=True,
        is_decision_model=True,
        default_suites=DECISION_SUITES,
        unsupported_engines=tuple(
            (
                eng,
                f"{eng} does not support decision models / POST /v1/systemone (clef-2)",
            )
            for eng in ALL_ENGINES
            if eng != "genie"
        ),
    ),
    "cohere-transcribe-2.0-nano": ModelSpec(
        key="cohere-transcribe-2.0-nano",
        display_name="Cohere-Transcribe-2.0-Nano",
        gguf_repo="",
        gguf_file="",
        mmproj_file="",
        mlx_repo="gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic",
        base_repo="CohereLabs/cohere-transcribe-2.0-nano",
        mlx_variant_repos=(
            ("4bit-dynamic", "gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic"),
            ("5bit-dynamic", "gpustack/Cohere-Transcribe-2.0-Nano-MLX-5bit-dynamic"),
            ("8bit-dynamic", "gpustack/Cohere-Transcribe-2.0-Nano-MLX-8bit-dynamic"),
        ),
        uzu_model_id="",
        splash_model="",
        is_asr_model=True,
        default_suites=ASR_SUITES,
        unsupported_engines=tuple(
            (
                eng,
                f"{eng} does not support ASR models / POST /v1/audio/* (cohere-transcribe-2.0-nano)",
            )
            for eng in ALL_ENGINES
            if eng != "genie"
        ),
    ),
    "cohere-transcribe-2.0": ModelSpec(
        key="cohere-transcribe-2.0",
        display_name="Cohere-Transcribe-2.0",
        gguf_repo="",
        gguf_file="",
        mmproj_file="",
        mlx_repo="gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic",
        base_repo="CohereLabs/cohere-transcribe-2.0",
        mlx_variant_repos=(
            ("4bit-dynamic", "gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic"),
            ("5bit-dynamic", "gpustack/Cohere-Transcribe-2.0-MLX-5bit-dynamic"),
            ("8bit-dynamic", "gpustack/Cohere-Transcribe-2.0-MLX-8bit-dynamic"),
        ),
        uzu_model_id="",
        splash_model="",
        is_asr_model=True,
        default_suites=ASR_SUITES,
        unsupported_engines=tuple(
            (
                eng,
                f"{eng} does not support ASR models / POST /v1/audio/* (cohere-transcribe-2.0)",
            )
            for eng in ALL_ENGINES
            if eng != "genie"
        ),
    ),
    "deepseek-v4.1-flash-iq1m": ModelSpec(
        key="deepseek-v4.1-flash-iq1m",
        display_name="DeepSeek-V4.1-Flash-1214 (IQ1_M)",
        gguf_repo="ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
        gguf_file="",
        gguf_include="DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-*.gguf",
        ple_file="DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
        mmproj_file="mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
        mlx_repo="",
        base_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        is_sparse_moe=True,
        supports_numeric_reasoning_effort=True,
        has_gdn_cached_state=False,
        unsupported_engines=tuple(
            (
                eng,
                f"{eng} does not support deepseek41 GGUF architecture (IQ1_M + NVMe IQ4_NL Engram)",
            )
            for eng in ALL_ENGINES
            if eng not in ("genie", "llama.cpp")
        ),
    ),
    "deepseek-v4.1-flash-iq2xxs": ModelSpec(
        key="deepseek-v4.1-flash-iq2xxs",
        display_name="DeepSeek-V4.1-Flash-1214 (IQ2_XXS)",
        gguf_repo="ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
        gguf_file="",
        gguf_include="DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf",
        ple_file="DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
        mmproj_file="mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
        mlx_repo="",
        base_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        is_sparse_moe=True,
        supports_numeric_reasoning_effort=True,
        has_gdn_cached_state=False,
        unsupported_engines=tuple(
            (
                eng,
                f"{eng} does not support deepseek41 GGUF architecture (IQ2_XXS + NVMe IQ4_NL Engram)",
            )
            for eng in ALL_ENGINES
            if eng not in ("genie", "llama.cpp")
        ),
    ),
    **{
        key: ModelSpec(
            key=key,
            display_name=display_name,
            gguf_repo=gguf_repo,
            gguf_file="",
            gguf_include=f"{variant}/*.gguf",
            ple_file="",
            mmproj_file="mmproj-Qwen3.8-Flash-Next-BF16.gguf",
            mlx_repo="",
            base_repo="Qwen/Qwen3.8-Flash-Next",
            is_sparse_moe=True,
            has_gdn_cached_state=True,
            has_split_ple_shard=True,
            gate_vision_by_suite=True,
            unsupported_engines=tuple(
                (
                    eng,
                    f"{eng} does not support qwen4exp GGUF architecture ({variant} + split-shard NVMe IQ4_NL PLE)",
                )
                for eng in ALL_ENGINES
                if eng not in ("genie", "llama.cpp")
            ),
        )
        for key, display_name, gguf_repo, variant in (
            (
                "qwen3.8-flash-next-coder-iq1m",
                "Qwen3.8-Flash-Next-Coder (IQ1_M)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
                "IQ1_M",
            ),
            (
                "qwen3.8-flash-next-iq3s",
                "Qwen3.8-Flash-Next (IQ3_S)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "IQ3_S",
            ),
            (
                "qwen3.8-flash-next-iq3xxs",
                "Qwen3.8-Flash-Next (IQ3_XXS)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "IQ3_XXS",
            ),
            (
                "qwen3.8-flash-next-iq2xs",
                "Qwen3.8-Flash-Next (IQ2_XS)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "IQ2_XS",
            ),
        )
    },
}


@dataclass(frozen=True)
class EngineRepo:
    """Upstream source repository, DFlash2 capability, and factory defaults."""

    name: str
    repo_url: str
    model_format: str  # "genie" | "gguf" | "mlx" | "uzu"
    dflash2_mode: str = "unsupported"  # "toggleable" | "always-on" | "bundled" | "unsupported"
    draft_format: str = ""  # "genie-fp8" | "gguf" | "bf16" | ""
    kv_cache_default: str = "bf16/bf16"
    default_concurrency: str = "1"
    vision_support: str = "unsupported"  # "native" | "mlx-or-mmproj" | "mmproj" | "unsupported"


ENGINE_REPOS: dict[str, EngineRepo] = {
    "genie": EngineRepo(
        name="genie",
        repo_url="",
        model_format="genie",
        dflash2_mode="toggleable",
        draft_format="bf16",
        kv_cache_default="bf16/bf16 (GDN fp32)",
        default_concurrency="8 (auto batch/spec)",
        vision_support="native",
    ),
    "dllm.cpp": EngineRepo(
        name="dllm.cpp",
        repo_url="https://github.com/DiffuSpace/dllm.cpp.git",
        model_format="gguf",
        dflash2_mode="toggleable",
        draft_format="",
        kv_cache_default="f16/f16",
        default_concurrency="1 (--spec-type self -np 1)",
        vision_support="unsupported",
    ),
    "llama.cpp": EngineRepo(
        name="llama.cpp",
        repo_url="https://github.com/ggml-org/llama.cpp.git",
        model_format="gguf",
        dflash2_mode="toggleable",
        draft_format="gguf",
        kv_cache_default="f16/f16",
        default_concurrency="4 (-np auto)",
        vision_support="mmproj",
    ),
    "mlx-lm": EngineRepo(
        name="mlx-lm",
        repo_url="https://github.com/ml-explore/mlx-lm.git",
        model_format="mlx",
        dflash2_mode="unsupported",
        draft_format="",
        kv_cache_default="bf16/bf16",
        default_concurrency="32 decode / 8 prompt",
        vision_support="unsupported",
    ),
    "mlx-vlm": EngineRepo(
        name="mlx-vlm",
        repo_url="https://github.com/Blaizzy/mlx-vlm.git",
        model_format="mlx",
        dflash2_mode="unsupported",
        draft_format="",
        kv_cache_default="bf16/bf16",
        default_concurrency="4 (--max-num-seqs)",
        vision_support="native",
    ),
    "mlx-dspark": EngineRepo(
        name="mlx-dspark",
        repo_url="https://github.com/ARahim3/mlx-dspark.git",
        model_format="mlx",
        dflash2_mode="toggleable",
        draft_format="bf16",
        kv_cache_default="bf16/bf16",
        default_concurrency="1 (--max-batch 1)",
        vision_support="unsupported",
    ),
    "uzu": EngineRepo(
        name="uzu",
        repo_url="https://github.com/trymirai/uzu.git",
        model_format="uzu",
        dflash2_mode="bundled",
        draft_format="",
        kv_cache_default="bf16/bf16",
        default_concurrency="1 (single Mutex session)",
        vision_support="unsupported",
    ),
    "splash": EngineRepo(
        name="splash",
        repo_url="https://github.com/incoai/splash.git",
        model_format="gguf",
        dflash2_mode="always-on",
        draft_format="bf16",
        kv_cache_default="int8/int8",
        default_concurrency="4",
        vision_support="mlx-or-mmproj",
    ),
    "strata": EngineRepo(
        name="strata",
        repo_url="https://github.com/Niko1221/Strata.git",
        model_format="strata",
        dflash2_mode="toggleable",
        draft_format="",
        kv_cache_default="fp16/fp16 (fp8 under M5 FAST)",
        default_concurrency="8 (--parallel)",
        vision_support="native",
    ),
    "omlx": EngineRepo(
        name="omlx",
        repo_url="https://github.com/jundot/omlx.git",
        model_format="mlx",
        dflash2_mode="toggleable",
        draft_format="bf16",
        kv_cache_default="bf16/bf16",
        default_concurrency="8 (--max-concurrent-requests 8)",
        vision_support="native",
    ),
    "kapitsa": EngineRepo(
        name="kapitsa",
        repo_url="https://github.com/nace-ai/kapitsa.git",
        model_format="mlx",
        dflash2_mode="toggleable",
        draft_format="bf16",
        kv_cache_default="fp16/fp16 (NI_KV_I8=1 for int8)",
        default_concurrency="4 (--slots auto)",
        vision_support="native",
    ),
    "inferrax": EngineRepo(
        name="inferrax",
        repo_url="https://github.com/erfanzar/inferrax.git",
        model_format="mlx",
        dflash2_mode="toggleable",
        draft_format="bf16",
        kv_cache_default="fp16/fp16 (--kv-cache fp16)",
        default_concurrency="8 (--cc 8)",
        vision_support="unsupported",
    ),
}


@dataclass
class BenchPaths:
    """Unified directory layout under BENCH_HOME."""

    home: Path
    repo_root: Path

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def engines_dir(self) -> Path:
        return self.home / "engines"

    @property
    def results_dir(self) -> Path:
        return self.home / "results"

    @property
    def datasets_dir(self) -> Path:
        return self.home / "datasets"

    @property
    def lock_file(self) -> Path:
        return self.home / "bench.lock"

    def model_format_dir(self, fmt: str, model_key: str) -> Path:
        return self.models_dir / model_key / fmt

    def draft_dir(self, fmt: str, model_key: str) -> Path:
        if fmt not in DFLASH2_FORMATS:
            raise ValueError(f"unsupported DFlash2 format {fmt!r}; expected one of {DFLASH2_FORMATS}")
        return self.models_dir / model_key / f"dflash2-{fmt}"

    def engine_dir(self, engine: str) -> Path:
        return self.engines_dir / engine

    def ensure_dirs(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.engines_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)


@dataclass(init=False)
class BenchConfig:
    """Runtime benchmark options."""

    paths: BenchPaths
    models: tuple[ModelSpec, ...]
    engines: tuple[str, ...] = ALL_ENGINES
    suites: tuple[str, ...] = DEFAULT_TEXT_SUITES
    prefill_lengths: tuple[int, ...] = (512, 2048)
    decode_tokens: int = 128
    cached_prompt_tokens: int = 2048
    vision_size: tuple[int, int] = (1024, 1024)
    vision_max_tokens: int = 64
    prefix_cache_mode: str = "auto"
    concurrency: int = 4
    concurrencies: tuple[int, ...] = (4,)
    align_concurrency: bool = False
    reps: int = 3
    context_length: int = 8192
    speculative_mode: str = "both"
    force_drafter: bool = False
    splash_disable_ane: bool = False
    splash_aligned: bool = False
    splash_model_format: str = "gguf"
    strata_preset: str = "default"
    omlx_kv_format: str | None = None
    omlx_spec_method: str = "dflash2"
    omlx_hot_cache_size: str = "8GB"
    omlx_ssd_cache_quota: str = "8GB"
    omlx_ssd_cache: bool = False
    omlx_ane_prefill: bool = False
    omlx_a8_prefill: bool = False
    kapitsa_profile: str | None = None
    kapitsa_kv_int8: bool = False
    kapitsa_disk_cache: str = "8G"
    genie_activation_format: str | None = None
    genie_kv_format: str | None = None
    genie_cached_state_format: str | None = None
    genie_no_ane_accelerate: bool = False
    genie_no_expert_streaming: bool = False
    genie_mask_eos_on_ignore_eos: bool = False
    genie_prefix_cache_cold: bool = False
    genie_prefix_cache_disk_quota: str = "8g"
    genie_spec_method: str = "dflash2"
    inferrax_quant: str | None = None
    inferrax_kv_cache: str | None = None
    inferrax_expert_cache_mib: int | None = None
    inferrax_lookahead: int | None = None
    mlx_variant: str | None = None
    clover_acceptance: str | None = None
    clover_verify_experts: int | None = None
    clover_penalties: str | None = None
    agentx_dataset: str = DEFAULT_AGENTX_DATASET
    agentx_duration_s: int = DEFAULT_AGENTX_DURATION_S
    agentx_concurrency: int = DEFAULT_AGENTX_CONCURRENCY
    agentx_bin: Path | None = None
    eval_duration_s: float = 0.0
    eval_drain_timeout_s: float = DEFAULT_EVAL_DRAIN_TIMEOUT_S
    eval_max_items: int | None = None
    eval_concurrency: int = DEFAULT_EVAL_CONCURRENCY
    eval_reasoning_effort: str | None = None
    eval_temperature: float | None = None
    eval_top_p: float | None = None
    eval_top_k: int | None = None
    eval_seed: int = DEFAULT_EVAL_SEED
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS
    eval_dataset_dir: Path | None = None
    eval_ppl_corpus: Path | None = None
    eval_ppl_corpus_sha256: str | None = None
    eval_ppl_max_rel_delta: float | None = None
    max_images: int | None = None
    systemone_image_counts: tuple[int, ...] = ()
    systemone_image_size: tuple[int, int] = (256, 256)
    update_engines: bool = True
    skip_build: bool = False
    prepare_only: bool = False
    clean_models: bool = False
    dry_run: bool = False
    model_overrides: dict[str, Path] = field(default_factory=dict)
    draft_overrides: dict[str, Path] = field(default_factory=dict)
    engine_bins: dict[str, Path] = field(default_factory=dict)
    engine_pins: dict[str, str] = field(default_factory=dict)
    ready_timeout_s: float = 180.0
    request_timeout_s: float = 300.0
    profile: str | None = None

    def __init__(
        self,
        paths: BenchPaths,
        models: tuple[ModelSpec, ...] | list[ModelSpec] | None = None,
        *,
        model: ModelSpec | None = None,
        profile: str | None = None,
        engines: tuple[str, ...] = ALL_ENGINES,
        suites: tuple[str, ...] | None = None,
        prefill_lengths: tuple[int, ...] = (512, 2048),
        decode_tokens: int = 128,
        cached_prompt_tokens: int = 2048,
        vision_size: tuple[int, int] = (1024, 1024),
        vision_max_tokens: int = 64,
        prefix_cache_mode: str = "auto",
        concurrency: int = 4,
        concurrencies: tuple[int, ...] | list[int] | None = None,
        align_concurrency: bool = False,
        reps: int = 3,
        context_length: int | None = None,
        speculative_mode: str = "both",
        force_drafter: bool = False,
        splash_disable_ane: bool = False,
        splash_aligned: bool = False,
        splash_ssd_cache_quota: str = "8G",
        splash_model_format: str = "gguf",
        mlx_dspark_kv_bits: int | None = None,
        strata_preset: str = "default",
        omlx_kv_format: str | None = None,
        omlx_spec_method: str = "dflash2",
        omlx_hot_cache_size: str = "8GB",
        omlx_ssd_cache_quota: str = "8GB",
        omlx_ssd_cache: bool = False,
        omlx_ane_prefill: bool = False,
        omlx_a8_prefill: bool = False,
        kapitsa_profile: str | None = None,
        kapitsa_kv_int8: bool = False,
        kapitsa_disk_cache: str = "8G",
        genie_activation_format: str | None = None,
        genie_kv_format: str | None = None,
        genie_cached_state_format: str | None = None,
        genie_no_ane_accelerate: bool = False,
        genie_no_expert_streaming: bool = False,
        genie_mask_eos_on_ignore_eos: bool = False,
        genie_prefix_cache_cold: bool = False,
        genie_prefix_cache_disk_quota: str = "8g",
        genie_spec_method: str = "dflash2",
        inferrax_quant: str | None = None,
        inferrax_kv_cache: str | None = None,
        inferrax_expert_cache_mib: int | None = None,
        inferrax_lookahead: int | None = None,
        mlx_variant: str | None = None,
        clover_acceptance: str | None = None,
        clover_verify_experts: int | None = None,
        clover_penalties: str | None = None,
        agentx_dataset: str = DEFAULT_AGENTX_DATASET,
        agentx_duration_s: int = DEFAULT_AGENTX_DURATION_S,
        agentx_concurrency: int = DEFAULT_AGENTX_CONCURRENCY,
        agentx_bin: Path | None = None,
        agentx_temperature: float | None = None,
        agentx_top_p: float | None = None,
        agentx_top_k: int | None = None,
        agentx_seed: int | None = None,
        eval_duration_s: float = 0.0,
        eval_drain_timeout_s: float = DEFAULT_EVAL_DRAIN_TIMEOUT_S,
        eval_max_items: int | None = None,
        eval_concurrency: int = DEFAULT_EVAL_CONCURRENCY,
        eval_reasoning_effort: str | None = None,
        eval_temperature: float | None = None,
        eval_top_p: float | None = None,
        eval_top_k: int | None = None,
        eval_seed: int = DEFAULT_EVAL_SEED,
        eval_max_tokens: int | None = None,
        eval_dataset_dir: Path | None = None,
        eval_ppl_corpus: Path | None = None,
        eval_ppl_corpus_sha256: str | None = None,
        eval_ppl_max_rel_delta: float | None = None,
        max_images: int | None = None,
        systemone_image_counts: tuple[int, ...] | list[int] | None = None,
        systemone_image_size: tuple[int, int] = (256, 256),
        update_engines: bool = True,
        skip_build: bool = False,
        prepare_only: bool = False,
        clean_models: bool = False,
        dry_run: bool = False,
        model_overrides: dict[str, Path] | None = None,
        draft_overrides: dict[str, Path] | None = None,
        engine_bins: dict[str, Path] | None = None,
        engine_pins: dict[str, str] | None = None,
        ready_timeout_s: float = 180.0,
        request_timeout_s: float | None = None,
        cooldown_s: float = 30.0,
    ) -> None:
        if models is not None and model is not None:
            raise ValueError("pass either `models` or `model` to BenchConfig, not both")
        if models is not None:
            resolved_models = tuple(models)
        elif model is not None:
            resolved_models = (model,)
        else:
            resolved_models = (MODEL_CATALOG["qwen3.8-27b"],)
        if not resolved_models:
            raise ValueError("BenchConfig.models must contain at least one ModelSpec")
        if speculative_mode not in SPECULATIVE_MODES:
            raise ValueError(
                f"invalid speculative_mode {speculative_mode!r}; expected one of {SPECULATIVE_MODES}"
            )
        if prefix_cache_mode not in PREFIX_CACHE_MODES:
            raise ValueError(
                f"invalid prefix_cache_mode {prefix_cache_mode!r}; expected one of {PREFIX_CACHE_MODES}"
            )
        if len(vision_size) != 2 or vision_size[0] < 32 or vision_size[1] < 32:
            raise ValueError(f"vision_size must be a (width, height) pair >= (32, 32), got {vision_size!r}")
        if vision_max_tokens < 1:
            raise ValueError(f"vision_max_tokens must be >= 1, got {vision_max_tokens!r}")
        if genie_activation_format is not None and genie_activation_format not in GENIE_ACTIVATION_FORMATS:
            raise ValueError(
                f"invalid genie_activation_format {genie_activation_format!r}; "
                f"expected one of {GENIE_ACTIVATION_FORMATS}"
            )
        if genie_kv_format is not None and genie_kv_format not in GENIE_KV_FORMATS:
            raise ValueError(
                f"invalid genie_kv_format {genie_kv_format!r}; "
                f"expected one of {GENIE_KV_FORMATS}"
            )
        if genie_cached_state_format is not None and genie_cached_state_format not in GENIE_CACHED_STATE_FORMATS:
            raise ValueError(
                f"invalid genie_cached_state_format {genie_cached_state_format!r}; "
                f"expected one of {GENIE_CACHED_STATE_FORMATS}"
            )
        if mlx_variant is not None and mlx_variant not in MLX_DYNAMIC_VARIANTS:
            raise ValueError(
                f"invalid mlx_variant {mlx_variant!r}; expected one of {MLX_DYNAMIC_VARIANTS}"
            )
        if clover_acceptance is not None and clover_acceptance not in CLOVER_ACCEPTANCE_POLICIES:
            raise ValueError(
                f"invalid clover_acceptance {clover_acceptance!r}; expected one of {CLOVER_ACCEPTANCE_POLICIES}"
            )
        if clover_verify_experts is not None and clover_verify_experts not in CLOVER_VERIFY_EXPERTS_CHOICES:
            raise ValueError(
                f"invalid clover_verify_experts {clover_verify_experts!r}; expected one of {CLOVER_VERIFY_EXPERTS_CHOICES}"
            )
        if clover_penalties is not None and clover_penalties not in CLOVER_PENALTY_MODES:
            raise ValueError(
                f"invalid clover_penalties {clover_penalties!r}; expected one of {CLOVER_PENALTY_MODES}"
            )
        if strata_preset not in STRATA_PRESETS:
            raise ValueError(
                f"invalid strata_preset {strata_preset!r}; expected one of {STRATA_PRESETS}"
            )
        if splash_model_format not in SPLASH_MODEL_FORMATS:
            raise ValueError(
                f"invalid splash_model_format {splash_model_format!r}; "
                f"expected one of {SPLASH_MODEL_FORMATS}"
            )
        if eval_ppl_max_rel_delta is not None and eval_ppl_max_rel_delta < 0.0:
            raise ValueError(
                f"eval_ppl_max_rel_delta must be >= 0, got {eval_ppl_max_rel_delta!r}"
            )
        if omlx_kv_format is not None and omlx_kv_format not in OMLX_KV_FORMATS:
            raise ValueError(
                f"invalid omlx_kv_format {omlx_kv_format!r}; expected one of {OMLX_KV_FORMATS}"
            )
        if omlx_spec_method not in OMLX_SPEC_METHODS:
            raise ValueError(
                f"invalid omlx_spec_method {omlx_spec_method!r}; expected one of {OMLX_SPEC_METHODS}"
            )
        if kapitsa_profile is not None and kapitsa_profile not in KAPITSA_PROFILES:
            raise ValueError(
                f"invalid kapitsa_profile {kapitsa_profile!r}; expected one of {KAPITSA_PROFILES}"
            )
        if genie_spec_method not in GENIE_SPEC_METHODS:
            raise ValueError(
                f"invalid genie_spec_method {genie_spec_method!r}; expected one of {GENIE_SPEC_METHODS}"
            )
        if inferrax_quant is not None and inferrax_quant not in INFERRAX_QUANTS:
            raise ValueError(
                f"invalid inferrax_quant {inferrax_quant!r}; expected one of {INFERRAX_QUANTS}"
            )
        if inferrax_kv_cache is not None and inferrax_kv_cache not in INFERRAX_KV_FORMATS:
            raise ValueError(
                f"invalid inferrax_kv_cache {inferrax_kv_cache!r}; expected one of {INFERRAX_KV_FORMATS}"
            )
        if inferrax_expert_cache_mib is not None and inferrax_expert_cache_mib < 0:
            raise ValueError(
                f"inferrax_expert_cache_mib must be >= 0, got {inferrax_expert_cache_mib!r}"
            )
        if inferrax_lookahead is not None and not (0 <= inferrax_lookahead <= 15):
            raise ValueError(
                f"inferrax_lookahead must be in [0, 15], got {inferrax_lookahead!r}"
            )
        if agentx_duration_s < 1:
            raise ValueError(f"agentx_duration_s must be >= 1, got {agentx_duration_s!r}")
        if agentx_concurrency < 1:
            raise ValueError(f"agentx_concurrency must be >= 1, got {agentx_concurrency!r}")
        if mlx_dspark_kv_bits is not None and mlx_dspark_kv_bits not in (0, 4, 8):
            raise ValueError(f"mlx_dspark_kv_bits must be one of (0, 4, 8), got {mlx_dspark_kv_bits!r}")
        if agentx_temperature is not None and agentx_temperature < 0.0:
            raise ValueError(f"agentx_temperature must be >= 0, got {agentx_temperature!r}")
        if agentx_top_p is not None and not (0.0 < agentx_top_p <= 1.0):
            raise ValueError(f"agentx_top_p must be in (0, 1], got {agentx_top_p!r}")
        if agentx_top_k is not None and agentx_top_k < 0:
            raise ValueError(f"agentx_top_k must be >= 0, got {agentx_top_k!r}")
        if eval_duration_s < 0.0:
            raise ValueError(f"eval_duration_s must be >= 0, got {eval_duration_s!r}")
        if eval_drain_timeout_s < 0.0:
            raise ValueError(f"eval_drain_timeout_s must be >= 0, got {eval_drain_timeout_s!r}")
        if eval_max_items is not None and eval_max_items < 1:
            raise ValueError(f"eval_max_items must be >= 1, got {eval_max_items!r}")
        if eval_concurrency < 1:
            raise ValueError(f"eval_concurrency must be >= 1, got {eval_concurrency!r}")
        if eval_reasoning_effort is not None and not is_valid_eval_reasoning_effort(eval_reasoning_effort):
            raise ValueError(
                f"invalid eval_reasoning_effort {eval_reasoning_effort!r}; "
                f"expected one of {EVAL_REASONING_EFFORTS} or integer 0..100"
            )
        if eval_reasoning_effort is not None:
            norm_effort = eval_reasoning_effort.strip().lower()
            if norm_effort.isdigit() and int(norm_effort) > 0:
                unsupported_models = [
                    m.key for m in resolved_models if not m.supports_numeric_reasoning_effort
                ]
                if unsupported_models:
                    raise ValueError(
                        f"numeric eval_reasoning_effort {eval_reasoning_effort!r} is only "
                        f"supported on models with numeric reasoning effort support, not "
                        f"{', '.join(unsupported_models)}; use one of {EVAL_REASONING_EFFORTS}"
                    )
        if eval_temperature is not None and eval_temperature < 0.0:
            raise ValueError(f"eval_temperature must be >= 0, got {eval_temperature!r}")
        if eval_top_p is not None and not (0.0 < eval_top_p <= 1.0):
            raise ValueError(f"eval_top_p must be in (0, 1], got {eval_top_p!r}")
        if eval_top_k is not None and eval_top_k < 0:
            raise ValueError(f"eval_top_k must be >= 0, got {eval_top_k!r}")
        if eval_seed < 0:
            raise ValueError(f"eval_seed must be >= 0, got {eval_seed!r}")
        if eval_max_tokens is not None and eval_max_tokens < 1:
            raise ValueError(f"eval_max_tokens must be >= 1, got {eval_max_tokens!r}")
        if max_images is not None and max_images < 1:
            raise ValueError(f"max_images must be >= 1, got {max_images!r}")
        if len(systemone_image_size) != 2 or systemone_image_size[0] < 32 or systemone_image_size[1] < 32:
            raise ValueError(
                f"systemone_image_size must be a (width, height) pair >= (32, 32), got {systemone_image_size!r}"
            )
        if systemone_image_counts is not None:
            resolved_so_img_counts = tuple(int(c) for c in systemone_image_counts)
            if any(c < 1 for c in resolved_so_img_counts):
                raise ValueError("systemone_image_counts must contain positive integers")
        elif max_images is not None:
            resolved_so_img_counts = (16, int(max_images)) if max_images > 16 else (int(max_images),)
        else:
            resolved_so_img_counts = ()
        if cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be >= 0, got {cooldown_s!r}")
        if profile is not None and profile not in BENCH_PROFILES:
            raise ValueError(f"invalid profile {profile!r}; expected one of {BENCH_PROFILES}")
        if concurrencies is not None:
            resolved_concurrencies = tuple(int(c) for c in concurrencies)
            if not resolved_concurrencies or any(c < 1 for c in resolved_concurrencies):
                raise ValueError("concurrencies must contain positive integers")
            resolved_concurrency = resolved_concurrencies[0]
        else:
            if concurrency < 1:
                raise ValueError("concurrency must be at least 1")
            resolved_concurrency = int(concurrency)
            resolved_concurrencies = (resolved_concurrency,)

        if suites is None:
            if all(m.is_decision_model for m in resolved_models):
                resolved_suites = resolved_models[0].default_suites or DECISION_SUITES
            elif all(m.is_asr_model for m in resolved_models):
                resolved_suites = resolved_models[0].default_suites or ASR_SUITES
            else:
                resolved_suites = DEFAULT_TEXT_SUITES
        else:
            resolved_suites = tuple(suites)
        has_eval = any(s in EVAL_SUITES for s in resolved_suites)
        is_high_reasoning = is_high_eval_reasoning_effort(eval_reasoning_effort)
        if context_length is not None:
            resolved_context_length = int(context_length)
        elif "agentx" in resolved_suites:
            resolved_context_length = DEFAULT_AGENTX_CONTEXT_LENGTH
        elif has_eval and is_high_reasoning:
            resolved_context_length = DEFAULT_EVAL_CONTEXT_LENGTH
        else:
            resolved_context_length = 8192

        if eval_max_tokens is not None:
            resolved_eval_max_tokens = int(eval_max_tokens)
        elif is_high_reasoning:
            resolved_eval_max_tokens = DEFAULT_EVAL_MAX_TOKENS_HIGH
        else:
            resolved_eval_max_tokens = DEFAULT_EVAL_MAX_TOKENS

        if request_timeout_s is not None:
            resolved_request_timeout_s = float(request_timeout_s)
        elif has_eval and is_high_reasoning:
            resolved_request_timeout_s = DEFAULT_EVAL_REQUEST_TIMEOUT_S
        else:
            resolved_request_timeout_s = 300.0

        self.paths = paths
        self.models = resolved_models
        self.engines = tuple(engines)
        self.suites = resolved_suites
        self.prefill_lengths = tuple(prefill_lengths)
        self.decode_tokens = decode_tokens
        self.cached_prompt_tokens = cached_prompt_tokens
        self.vision_size = (int(vision_size[0]), int(vision_size[1]))
        self.vision_max_tokens = int(vision_max_tokens)
        self.prefix_cache_mode = prefix_cache_mode
        self.concurrency = resolved_concurrency
        self.concurrencies = resolved_concurrencies
        self.align_concurrency = align_concurrency
        self.reps = reps
        self.context_length = resolved_context_length
        self.speculative_mode = speculative_mode
        self.force_drafter = force_drafter
        self.splash_disable_ane = splash_disable_ane
        self.splash_aligned = splash_aligned
        self.splash_ssd_cache_quota = str(splash_ssd_cache_quota)
        self.splash_model_format = str(splash_model_format)
        self.mlx_dspark_kv_bits = mlx_dspark_kv_bits
        self.strata_preset = strata_preset
        self.omlx_kv_format = omlx_kv_format
        self.omlx_spec_method = omlx_spec_method
        self.omlx_hot_cache_size = str(omlx_hot_cache_size)
        self.omlx_ssd_cache_quota = str(omlx_ssd_cache_quota)
        self.omlx_ssd_cache = bool(omlx_ssd_cache)
        self.omlx_ane_prefill = bool(omlx_ane_prefill)
        self.omlx_a8_prefill = bool(omlx_a8_prefill)
        self.kapitsa_profile = kapitsa_profile
        self.kapitsa_kv_int8 = bool(kapitsa_kv_int8)
        self.kapitsa_disk_cache = str(kapitsa_disk_cache)
        self.genie_activation_format = genie_activation_format
        self.genie_kv_format = genie_kv_format
        self.genie_cached_state_format = genie_cached_state_format
        self.genie_no_ane_accelerate = genie_no_ane_accelerate
        self.genie_no_expert_streaming = bool(genie_no_expert_streaming)
        self.genie_mask_eos_on_ignore_eos = genie_mask_eos_on_ignore_eos
        self.genie_prefix_cache_cold = bool(genie_prefix_cache_cold)
        self.genie_prefix_cache_disk_quota = str(genie_prefix_cache_disk_quota)
        self.genie_spec_method = genie_spec_method
        self.inferrax_quant = inferrax_quant
        self.inferrax_kv_cache = inferrax_kv_cache
        self.inferrax_expert_cache_mib = (
            int(inferrax_expert_cache_mib) if inferrax_expert_cache_mib is not None else None
        )
        self.inferrax_lookahead = (
            int(inferrax_lookahead) if inferrax_lookahead is not None else None
        )
        self.mlx_variant = mlx_variant
        self.clover_acceptance = clover_acceptance
        self.clover_verify_experts = clover_verify_experts
        self.clover_penalties = clover_penalties
        self.agentx_dataset = agentx_dataset
        self.agentx_duration_s = int(agentx_duration_s)
        self.agentx_concurrency = int(agentx_concurrency)
        self.agentx_bin = Path(agentx_bin) if agentx_bin is not None else None
        self.agentx_temperature = float(agentx_temperature) if agentx_temperature is not None else None
        self.agentx_top_p = float(agentx_top_p) if agentx_top_p is not None else None
        self.agentx_top_k = int(agentx_top_k) if agentx_top_k is not None else None
        self.agentx_seed = int(agentx_seed) if agentx_seed is not None else None
        self.eval_duration_s = float(eval_duration_s)
        self.eval_drain_timeout_s = float(eval_drain_timeout_s)
        self.eval_max_items = int(eval_max_items) if eval_max_items is not None else None
        self.eval_concurrency = int(eval_concurrency)
        self.eval_reasoning_effort = eval_reasoning_effort
        self.eval_temperature = float(eval_temperature) if eval_temperature is not None else None
        self.eval_top_p = float(eval_top_p) if eval_top_p is not None else None
        self.eval_top_k = int(eval_top_k) if eval_top_k is not None else None
        self.eval_seed = int(eval_seed)
        self.eval_max_tokens = resolved_eval_max_tokens
        self.eval_dataset_dir = Path(eval_dataset_dir) if eval_dataset_dir is not None else None
        self.eval_ppl_corpus = Path(eval_ppl_corpus) if eval_ppl_corpus is not None else None
        self.eval_ppl_corpus_sha256 = str(eval_ppl_corpus_sha256) if eval_ppl_corpus_sha256 else None
        self.eval_ppl_max_rel_delta = (
            float(eval_ppl_max_rel_delta) if eval_ppl_max_rel_delta is not None else None
        )
        self.max_images = int(max_images) if max_images is not None else None
        self.systemone_image_counts = resolved_so_img_counts
        self.systemone_image_size = (int(systemone_image_size[0]), int(systemone_image_size[1]))
        self.update_engines = update_engines
        self.skip_build = skip_build
        self.prepare_only = prepare_only
        self.clean_models = clean_models
        self.dry_run = dry_run
        self.model_overrides = dict(model_overrides) if model_overrides else {}
        self.draft_overrides = dict(draft_overrides) if draft_overrides else {}
        self.engine_bins = dict(engine_bins) if engine_bins else {}
        self.engine_pins = dict(engine_pins) if engine_pins else {}
        self.ready_timeout_s = ready_timeout_s
        self.request_timeout_s = resolved_request_timeout_s
        self.cooldown_s = float(cooldown_s)
        self.profile = profile

    @property
    def model(self) -> ModelSpec:
        """Primary model (first entry of `models`, kept for backward compatibility)."""
        return self.models[0]


def resolve_bench_home(explicit: str | None = None) -> Path:
    raw = explicit or os.environ.get("BENCH_HOME")
    return Path(raw).expanduser().resolve() if raw else DEFAULT_BENCH_HOME.resolve()


def detect_host_info() -> dict[str, str | int]:
    """Collect Apple Silicon hardware and OS metadata."""

    def sysctl(key: str) -> str:
        try:
            return subprocess.check_output(
                ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    mem_bytes = sysctl("hw.memsize")
    mem_gib = int(mem_bytes) // (1024**3) if mem_bytes.isdigit() else 0
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "chip": sysctl("machdep.cpu.brand_string"),
        "memory_gib": mem_gib,
    }
