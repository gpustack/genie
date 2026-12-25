"""InferenceX AgentX long-horizon coding trace replay integration."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

from .config import ModelSpec


AGENTX_PACKAGE = "agentx-harness"
DEFAULT_AGENTX_DATASET = "semianalysis_cc_traces_weka_062126"
DEFAULT_AGENTX_DURATION_S = 900
DEFAULT_AGENTX_CONCURRENCY = 2
OFFICIAL_AGENTX_MIN_DURATION_S = 900
SHORT_RUN_WARMUP_REQUESTS_PER_LANE = 2


def resolve_agentx_command(explicit_bin: Path | None = None) -> list[str]:
    """Return argv prefix to invoke the `agentx` CLI."""

    if explicit_bin is not None:
        return [str(explicit_bin)]
    which_agentx = shutil.which("agentx")
    if which_agentx:
        return [which_agentx]
    which_uv = shutil.which("uv")
    if which_uv:
        return [which_uv, "tool", "run", "--from", AGENTX_PACKAGE, "agentx"]
    raise RuntimeError(
        "agentx CLI not found; install `agentx-harness`, pass --agentx-bin, "
        "or install `uv` so tools/bench can invoke `uv tool run --from agentx-harness agentx`."
    )


def resolve_agentx_tokenizer(model_path: Path, model: ModelSpec) -> str:
    """Resolve a tokenizer directory or Hugging Face repo id for AgentX trace replay."""

    search_dirs: list[Path] = []
    if model_path.is_dir():
        search_dirs.append(model_path)
    elif model_path.is_file() or model_path.suffix.lower() == ".gguf":
        search_dirs.extend([model_path.parent, model_path.parent.parent])

    for candidate in search_dirs:
        if (candidate / "tokenizer.json").is_file() or (
            candidate / "tokenizer_config.json"
        ).is_file():
            return str(candidate)
    return model.mlx_repo or model.base_repo


def build_agentx_command(
    base_cmd: list[str],
    *,
    base_url: str,
    served_model: str,
    tokenizer: str,
    artifact_dir: Path,
    dataset: str = DEFAULT_AGENTX_DATASET,
    duration_s: int = DEFAULT_AGENTX_DURATION_S,
    concurrency: int = DEFAULT_AGENTX_CONCURRENCY,
    max_context_length: int | None = None,
    warmup_requests_per_lane: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
) -> list[str]:
    """Build an `agentx profile --scenario agentx` command.

    Runs shorter than `OFFICIAL_AGENTX_MIN_DURATION_S` (900s) keep the exact
    `AGENTIC_REPLAY` scenario invariants via `--unsafe-override` and use a
    smaller per-lane warmup budget (`2` by default) so local verification probes
    complete cleanly while stamping `submission_valid=false`.
    """

    cmd = [
        *base_cmd,
        "profile",
        "--scenario",
        "agentx",
        "--url",
        base_url,
        "--model",
        served_model,
        "--tokenizer",
        tokenizer,
        "--public-dataset",
        dataset,
        "--concurrency",
        str(concurrency),
        "--benchmark-duration",
        str(duration_s),
        "--artifact-dir",
        str(artifact_dir),
        "--ui-type",
        "simple",
    ]
    if max_context_length is not None and max_context_length > 0:
        cmd.extend(["--max-context-length", str(max_context_length)])
    extra_inputs: dict[str, float | int] = {}
    if temperature is not None:
        extra_inputs["temperature"] = float(temperature)
    if top_p is not None:
        extra_inputs["top_p"] = float(top_p)
    if top_k is not None:
        extra_inputs["top_k"] = int(top_k)
    if seed is not None:
        extra_inputs["seed"] = int(seed)
        cmd.extend(["--random-seed", str(int(seed))])
    if extra_inputs:
        cmd.extend(["--extra-inputs", json.dumps(extra_inputs, separators=(",", ":"))])
    if duration_s < OFFICIAL_AGENTX_MIN_DURATION_S:
        cmd.append("--unsafe-override")
        effective_warmup = (
            SHORT_RUN_WARMUP_REQUESTS_PER_LANE
            if warmup_requests_per_lane is None
            else warmup_requests_per_lane
        )
        cmd.extend(["--warmup-requests-per-lane", str(effective_warmup)])
    elif warmup_requests_per_lane is not None:
        cmd.extend(["--warmup-requests-per-lane", str(warmup_requests_per_lane)])
    return cmd


def _to_ms(value: float | None, unit: str | None) -> float | None:
    if value is None:
        return None
    norm = (unit or "ms").strip().lower()
    if norm in ("ms", "millisecond", "milliseconds"):
        return round(float(value), 2)
    if norm in ("s", "sec", "secs", "second", "seconds"):
        return round(float(value) * 1000.0, 2)
    if norm in ("us", "µs", "microsecond", "microseconds"):
        return round(float(value) / 1000.0, 2)
    if norm in ("ns", "nanosecond", "nanoseconds"):
        return round(float(value) / 1e6, 2)
    return round(float(value), 2)


def _metric_value(
    payload: dict[str, Any],
    key: str,
    stat: str = "avg",
) -> tuple[float | None, str | None]:
    raw = payload.get(key)
    if not isinstance(raw, dict):
        return None, None
    val = raw.get(stat)
    if val is None and stat != "avg":
        val = raw.get("avg")
    if val is None:
        return None, raw.get("unit")
    try:
        return float(val), str(raw.get("unit") or "")
    except (TypeError, ValueError):
        return None, str(raw.get("unit") or "")


def find_agentx_export_json(artifact_dir: Path) -> Path | None:
    """Locate the primary `profile_export_aiperf.json` written by `agentx profile`."""

    direct = artifact_dir / "profile_export_aiperf.json"
    if direct.is_file():
        return direct
    candidates = sorted(
        p
        for p in artifact_dir.rglob("profile_export*.json")
        if not p.name.endswith("_timeslices.json") and not p.name.endswith("_raw.json")
    )
    return candidates[0] if candidates else None


def parse_agentx_export(
    export_path: Path,
    *,
    dataset: str,
    duration_s: int,
    concurrency: int,
) -> dict[str, float | int | str | bool]:
    """Extract normalized AgentX metrics from an AIPerf JSON export."""

    payload = json.loads(export_path.read_text(encoding="utf-8"))

    ttft_p50, ttft_unit = _metric_value(payload, "time_to_first_token", "p50")
    ttft_p90, _ = _metric_value(payload, "time_to_first_token", "p90")
    ttft_p99, _ = _metric_value(payload, "time_to_first_token", "p99")
    itl_p50, itl_unit = _metric_value(payload, "inter_token_latency", "p50")
    itl_p90, _ = _metric_value(payload, "inter_token_latency", "p90")

    out_tps, _ = _metric_value(payload, "output_token_throughput", "avg")
    per_user_tps, _ = _metric_value(payload, "output_token_throughput_per_user", "p50")
    if per_user_tps is None:
        per_user_tps, _ = _metric_value(payload, "output_token_throughput_per_user", "avg")
    req_tps, _ = _metric_value(payload, "request_throughput", "avg")

    req_count, _ = _metric_value(payload, "request_count", "avg")
    if req_count is None:
        req_count, _ = _metric_value(payload, "completed_request_count", "avg")
    err_count, _ = _metric_value(payload, "error_request_count", "avg")
    overflow_count, _ = _metric_value(payload, "context_overflow_count", "avg")

    prompt_tokens, _ = _metric_value(payload, "total_usage_prompt_tokens", "avg")
    if prompt_tokens is None:
        prompt_tokens, _ = _metric_value(payload, "total_isl", "avg")
    output_tokens, _ = _metric_value(payload, "total_usage_completion_tokens", "avg")
    if output_tokens is None:
        output_tokens, _ = _metric_value(payload, "total_output_tokens", "avg")
    if output_tokens is None:
        output_tokens, _ = _metric_value(payload, "total_osl", "avg")
    cached_tokens, _ = _metric_value(payload, "total_usage_prompt_cache_read_tokens", "avg")

    run_meta = payload.get("run_metadata")
    submission_valid = duration_s >= OFFICIAL_AGENTX_MIN_DURATION_S
    if isinstance(run_meta, dict) and "submission_valid" in run_meta:
        submission_valid = bool(run_meta["submission_valid"])

    metrics: dict[str, float | int | str | bool] = {
        "agentx_dataset": dataset,
        "agentx_duration_s": int(duration_s),
        "agentx_concurrency": int(concurrency),
        "agentx_submission_valid": submission_valid,
        "agentx_requests": int(round(req_count)) if req_count is not None else 0,
        "agentx_error_requests": int(round(err_count)) if err_count is not None else 0,
        "agentx_context_overflows": int(round(overflow_count)) if overflow_count is not None else 0,
        "agentx_artifact_dir": str(export_path.parent),
    }

    ttft_p50_ms = _to_ms(ttft_p50, ttft_unit)
    ttft_p90_ms = _to_ms(ttft_p90, ttft_unit)
    ttft_p99_ms = _to_ms(ttft_p99, ttft_unit)
    itl_p50_ms = _to_ms(itl_p50, itl_unit)
    itl_p90_ms = _to_ms(itl_p90, itl_unit)

    if ttft_p50_ms is not None:
        metrics["agentx_ttft_p50_ms"] = ttft_p50_ms
    if ttft_p90_ms is not None:
        metrics["agentx_ttft_p90_ms"] = ttft_p90_ms
    if ttft_p99_ms is not None:
        metrics["agentx_ttft_p99_ms"] = ttft_p99_ms
    if itl_p50_ms is not None:
        metrics["agentx_itl_p50_ms"] = itl_p50_ms
    if itl_p90_ms is not None:
        metrics["agentx_itl_p90_ms"] = itl_p90_ms
    if out_tps is not None:
        metrics["agentx_output_tok_s"] = round(out_tps, 2)
    if per_user_tps is not None:
        metrics["agentx_per_user_tok_s"] = round(per_user_tps, 2)
    if req_tps is not None:
        metrics["agentx_req_s"] = round(req_tps, 3)
    if prompt_tokens is not None:
        metrics["agentx_prompt_tokens"] = int(round(prompt_tokens))
    if output_tokens is not None:
        metrics["agentx_output_tokens"] = int(round(output_tokens))
    if cached_tokens is not None:
        metrics["agentx_cached_prompt_tokens"] = int(round(cached_tokens))
        if prompt_tokens is not None and prompt_tokens > 0:
            metrics["agentx_cache_hit_pct"] = round(100.0 * cached_tokens / prompt_tokens, 1)

    return metrics


def run_agentx_suite(
    *,
    base_url: str,
    served_model: str,
    model_path: Path,
    model: ModelSpec,
    artifact_dir: Path,
    dataset: str = DEFAULT_AGENTX_DATASET,
    duration_s: int = DEFAULT_AGENTX_DURATION_S,
    concurrency: int = DEFAULT_AGENTX_CONCURRENCY,
    max_context_length: int | None = None,
    explicit_bin: Path | None = None,
    sample_rss_fn: Callable[[], int] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
) -> tuple[dict[str, float | int | str | bool], int]:
    """Run InferenceX AgentX against a live OpenAI-compatible server and parse artifacts."""

    artifact_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = resolve_agentx_command(explicit_bin)
    tokenizer = resolve_agentx_tokenizer(model_path, model)
    cmd = build_agentx_command(
        base_cmd,
        base_url=base_url,
        served_model=served_model,
        tokenizer=tokenizer,
        artifact_dir=artifact_dir,
        dataset=dataset,
        duration_s=duration_s,
        concurrency=concurrency,
        max_context_length=max_context_length,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
    )
    log_path = artifact_dir / "agentx.log"
    print(f"[bench] [agentx] $ {' '.join(cmd)}")

    env = dict(os.environ)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("AIPERF_DATASET_WEKA_PARALLEL_WORKERS", "0")

    peak_rss_kib = 0
    max_attempts = 40
    returncode = 1
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            for child in list(artifact_dir.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            time.sleep(0.5 + 0.35 * (attempt % 5))
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            while proc.poll() is None:
                if sample_rss_fn is not None:
                    peak_rss_kib = max(peak_rss_kib, sample_rss_fn())
                time.sleep(1.0)
            if sample_rss_fn is not None:
                peak_rss_kib = max(peak_rss_kib, sample_rss_fn())
            returncode = proc.returncode
        if returncode == 0:
            break
        aiperf_log = artifact_dir / "logs" / "aiperf.log"
        if (
            attempt < max_attempts
            and aiperf_log.is_file()
            and "has no attribute '_conversation_cache'"
            in aiperf_log.read_text(encoding="utf-8", errors="replace")
        ):
            print(
                f"[bench] [agentx] retrying after transient AIPerf Worker startup race "
                f"(attempt {attempt}/{max_attempts})..."
            )
            time.sleep(0.5)
            continue
        break

    if returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        snippet = "\n".join(tail)
        raise RuntimeError(
            f"agentx exited with status {returncode} (log: {log_path}):\n{snippet}"
        )

    export_path = find_agentx_export_json(artifact_dir)
    if export_path is None:
        raise RuntimeError(
            f"agentx finished without writing profile_export_aiperf.json under {artifact_dir}"
        )

    metrics = parse_agentx_export(
        export_path,
        dataset=dataset,
        duration_s=duration_s,
        concurrency=concurrency,
    )
    return metrics, peak_rss_kib
