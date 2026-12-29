"""Render Markdown comparison tables and persist structured JSON benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import time

from .config import ENGINE_REPOS, EVAL_SUITES, ModelSpec
from .systemone_eval import (
    summarize_safeagents_judge,
    summarize_typed_decisions,
    summarize_workflow_evals,
)


def _fmt(value: float | int | str | None, suffix: str = "") -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def _fmt_peak_memory_cell(
    metrics: dict,
    *,
    footprint_key: str = "peak_phys_footprint_gib",
    rss_key: str = "peak_rss_gib",
    fallback_footprint_key: str | None = None,
    fallback_rss_key: str | None = None,
) -> str:
    """Format dual-metric `Peak Footprint / RSS` with graceful legacy-JSON fallback."""

    fp = metrics.get(footprint_key)
    if fp is None and fallback_footprint_key is not None:
        fp = metrics.get(fallback_footprint_key)
    rss = metrics.get(rss_key)
    if rss is None and fallback_rss_key is not None:
        rss = metrics.get(fallback_rss_key)

    has_fp = isinstance(fp, (int, float)) and not isinstance(fp, bool)
    has_rss = isinstance(rss, (int, float)) and not isinstance(rss, bool)
    if has_fp and has_rss:
        return f"{_fmt(fp)} / {_fmt(rss, ' GiB')}"
    if has_rss:
        return _fmt(rss, " GiB")
    if has_fp:
        return f"{_fmt(fp, ' GiB')} / —"
    return "—"


def _row_label(row: dict) -> str:
    return str(row.get("display_name") or row.get("engine") or "unknown")


def _row_mode(row: dict) -> str:
    if row.get("status") == "skipped":
        return "skipped"
    policy = row.get("decoding_policy")
    if isinstance(policy, dict) and policy.get("label"):
        return str(policy["label"])
    return str(row.get("variant") or "baseline")


def _select_ttft_ms(metrics: dict) -> float | None:
    if metrics.get("decode_ttft_ms") is not None:
        return float(metrics["decode_ttft_ms"])
    for key in sorted(k for k in metrics if k.startswith("prefill_") and k.endswith("_ttft_ms")):
        if metrics.get(key) is not None:
            return float(metrics[key])
    return None


def _compute_row_agreements(results: list[dict]) -> list[str]:
    """Compare each row's greedy decode prefix against the same model's `genie` baseline."""

    by_model: dict[str, list[int]] = {}
    for idx, row in enumerate(results):
        model_key = str(row.get("model") or "")
        by_model.setdefault(model_key, []).append(idx)

    out = ["—"] * len(results)
    for indices in by_model.values():
        ref_prefix = ""
        # Prefer Genie baseline first, then any Genie arm, then first row with greedy output.
        for idx in indices:
            row = results[idx]
            if (
                row.get("engine") == "genie"
                and row.get("variant", "baseline") == "baseline"
                and row.get("metrics", {}).get("decode_greedy_prefix")
            ):
                ref_prefix = str(row["metrics"]["decode_greedy_prefix"])
                break
        if not ref_prefix:
            for idx in indices:
                row = results[idx]
                if row.get("engine") == "genie" and row.get("metrics", {}).get("decode_greedy_prefix"):
                    ref_prefix = str(row["metrics"]["decode_greedy_prefix"])
                    break
        if not ref_prefix:
            for idx in indices:
                row = results[idx]
                if row.get("metrics", {}).get("decode_greedy_prefix"):
                    ref_prefix = str(row["metrics"]["decode_greedy_prefix"])
                    break
        if not ref_prefix:
            continue

        ref_norm = ref_prefix.lstrip()
        for idx in indices:
            pref = str(results[idx].get("metrics", {}).get("decode_greedy_prefix", "")).lstrip()
            if not pref:
                out[idx] = "—"
                continue
            limit = min(len(ref_norm), len(pref))
            matched = sum(1 for a, b in zip(ref_norm[:limit], pref[:limit]) if a == b)
            pct = 100.0 * matched / limit if limit else 0.0
            out[idx] = f"{pct:.1f}%"

    return out


def compute_greedy_agreement(results: list[dict]) -> dict[str, str]:
    """Return greedy prefix match percentages keyed by `display_name` (and `model:display_name`)."""

    per_row = _compute_row_agreements(results)
    multi_model = len({str(r.get("model") or "") for r in results}) > 1
    out: dict[str, str] = {}
    for row, match in zip(results, per_row):
        label = _row_label(row)
        model_key = str(row.get("model") or "")
        if multi_model and model_key:
            out[f"{model_key}:{label}"] = match
        out.setdefault(label, match)
    return out


def compute_dflash2_comparisons(results: list[dict]) -> list[dict]:
    """Compute per-`(model, engine)` DFlash2 decode speedup (`×`) and TTFT deltas."""

    grouped: dict[tuple[str, str], list[dict]] = {}
    order: list[tuple[str, str]] = []
    for row in results:
        key = (str(row.get("model") or ""), str(row.get("engine") or ""))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

    comparisons: list[dict] = []
    for model_key, engine in order:
        rows = grouped[(model_key, engine)]
        cap = ENGINE_REPOS[engine].dflash2_mode if engine in ENGINE_REPOS else "unknown"
        model_display = str(rows[0].get("model_display_name") or model_key or "default")

        baseline_row = next((r for r in rows if r.get("variant", "baseline") == "baseline"), None)
        dflash2_row = next(
            (
                r
                for r in rows
                if r.get("variant") in ("dflash2", "dfly2", "mtp", "self-spec", "dflash2 (always-on)")
            ),
            None,
        )
        bundled_row = next((r for r in rows if r.get("variant") == "bundled-speculator"), None)

        base_m = baseline_row.get("metrics", {}) if baseline_row else {}
        spec_m = dflash2_row.get("metrics", {}) if dflash2_row else {}
        bund_m = bundled_row.get("metrics", {}) if bundled_row else {}

        base_dec = base_m.get("decode_tok_s")
        spec_dec = spec_m.get("decode_tok_s")
        if spec_dec is None and bundled_row is not None:
            spec_dec = bund_m.get("decode_tok_s")

        speedup_x: float | None = None
        speedup_pct: float | None = None
        if (
            baseline_row is not None
            and dflash2_row is not None
            and base_dec is not None
            and float(base_dec) > 0
            and spec_dec is not None
        ):
            speedup_x = round(float(spec_dec) / float(base_dec), 3)
            speedup_pct = round((speedup_x - 1.0) * 100.0, 1)

        base_ttft = _select_ttft_ms(base_m) if baseline_row else None
        spec_ttft = _select_ttft_ms(spec_m) if dflash2_row else None
        ttft_delta_ms: float | None = None
        ttft_delta_pct: float | None = None
        if base_ttft is not None and spec_ttft is not None:
            ttft_delta_ms = round(spec_ttft - base_ttft, 2)
            if base_ttft > 0:
                ttft_delta_pct = round(100.0 * ttft_delta_ms / base_ttft, 1)

        skip_reason = None
        for candidate in (dflash2_row, baseline_row, bundled_row):
            if candidate and candidate.get("skip_reason"):
                skip_reason = str(candidate["skip_reason"])
                break

        note = ""
        if skip_reason:
            note = skip_reason
        elif cap == "always-on":
            note = "Splash always serves with DFlash2 (cannot disable)"
        elif bundled_row is not None or cap == "bundled":
            if bundled_row is not None:
                note = "Bundled Mirai DFlash+Weaver speculator (no CLI toggle)"
            else:
                note = "No bundled speculator directory detected; ran baseline"
        elif cap == "unsupported":
            note = "No DFlash2 support (hybrid Qwen3.5/3.8 ArraysCache is non-trimmable)"
        if not note and dflash2_row is not None and isinstance(dflash2_row.get("decoding_policy"), dict):
            note = str(dflash2_row["decoding_policy"].get("label") or "")

        if dflash2_row and dflash2_row.get("status") == "skipped":
            effective_mode = "skipped"
        elif dflash2_row:
            effective_mode = str(dflash2_row.get("variant") or cap)
        elif bundled_row:
            effective_mode = "bundled-speculator"
        else:
            effective_mode = cap

        comparisons.append(
            {
                "model": model_key,
                "model_display_name": model_display,
                "engine": engine,
                "capability": cap,
                "mode": effective_mode,
                "baseline_decode_tok_s": base_dec,
                "dflash2_decode_tok_s": spec_dec,
                "decode_speedup_x": speedup_x,
                "decode_speedup_pct": speedup_pct,
                "baseline_ttft_ms": base_ttft,
                "dflash2_ttft_ms": spec_ttft,
                "ttft_delta_ms": ttft_delta_ms,
                "ttft_delta_pct": ttft_delta_pct,
                "note": note,
            }
        )

    return comparisons


def _format_speedup_cell(speedup_x: float | None, speedup_pct: float | None) -> str:
    if speedup_x is None or speedup_pct is None:
        return "—"
    return f"{speedup_x:.2f}× ({speedup_pct:+.1f}%)"


def _format_ttft_delta_cell(delta_ms: float | None, delta_pct: float | None) -> str:
    if delta_ms is None:
        return "—"
    if delta_pct is not None:
        return f"{delta_ms:+.1f} ms ({delta_pct:+.1f}%)"
    return f"{delta_ms:+.1f} ms"


def _normalize_concurrencies(concurrency: int | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(concurrency, int):
        return (concurrency,)
    return tuple(int(c) for c in concurrency)


def _compute_e2e_latency_s(metrics: dict, prefill_lengths: tuple[int, ...]) -> float | None:
    """Derived 2048-in + 256-out end-to-end latency in seconds (`2048 / prefill_2048 + 256 / decode`)."""

    decode = metrics.get("decode_tok_s")
    if decode is None or float(decode) <= 0:
        return None
    target_len = 2048 if 2048 in prefill_lengths else (prefill_lengths[-1] if prefill_lengths else 2048)
    prefill = metrics.get(f"prefill_{target_len}_tok_s")
    if prefill is None or float(prefill) <= 0:
        return None
    return (float(target_len) / float(prefill)) + (256.0 / float(decode))


def _render_model_table(
    results: list[dict],
    prefill_lengths: tuple[int, ...],
    concurrency: int | tuple[int, ...],
) -> list[str]:
    concurrencies = _normalize_concurrencies(concurrency)
    agreements = _compute_row_agreements(results)
    comp_map = {
        (c["model"], c["engine"]): c for c in compute_dflash2_comparisons(results)
    }

    lines = [
        "| Engine | Mode | Version / SHA | E2E Latency (s) | "
        + " | ".join(f"Prefill {n} (tok/s / TTFT)" for n in prefill_lengths)
        + " | Decode 1× (tok/s) | DFlash2 Speedup | Cached TTFT | "
        + " | ".join(f"Decode {c}× (tok/s)" for c in concurrencies)
        + " | Peak Footprint / RSS | Greedy Match |",
        "| --- | --- | --- | ---: | "
        + " | ".join("---:" for _ in prefill_lengths)
        + " | ---: | ---: | ---: | "
        + " | ".join("---:" for _ in concurrencies)
        + " | ---: | ---: |",
    ]

    skipped_notes: list[str] = []
    for row, match in zip(results, agreements):
        m = row.get("metrics", {})
        e2e_s = _compute_e2e_latency_s(m, prefill_lengths)
        e2e_cell = f"{e2e_s:.2f} s" if e2e_s is not None else "—"
        prefill_cells = []
        for n in prefill_lengths:
            rate = m.get(f"prefill_{n}_tok_s")
            ttft = m.get(f"prefill_{n}_ttft_ms")
            if rate is not None and ttft is not None:
                prefill_cells.append(f"{rate:.1f} / {ttft:.0f} ms")
            else:
                prefill_cells.append("—")

        conc_cells = [_fmt(m.get(f"concurrent_{c}_agg_tok_s")) for c in concurrencies]
        ver = row.get("git_sha") or row.get("version") or "unknown"
        label = _row_label(row)
        mode = _row_mode(row)
        comp = comp_map.get((str(row.get("model") or ""), str(row.get("engine") or "")))
        speedup_str = "—"
        if row.get("variant") in ("dflash2", "dfly2", "self-spec") and comp is not None:
            speedup_str = _format_speedup_cell(comp["decode_speedup_x"], comp["decode_speedup_pct"])

        lines.append(
            f"| {label} | {mode} | `{ver}` | {e2e_cell} | "
            + " | ".join(prefill_cells)
            + f" | {_fmt(m.get('decode_tok_s'))}"
            + f" | {speedup_str}"
            + f" | {_fmt(m.get('cached_ttft_ms'), ' ms')}"
            + " | "
            + " | ".join(conc_cells)
            + f" | {_fmt_peak_memory_cell(m)}"
            + f" | {match} |"
        )
        if row.get("skip_reason"):
            skipped_notes.append(f"- **`{label}`** skipped: {row['skip_reason']}")

    if skipped_notes:
        lines.append("")
        lines.extend(skipped_notes)

    return lines


def _render_dflash2_summary_table(comparisons: list[dict], include_model_col: bool) -> list[str]:
    if not comparisons:
        return []

    if include_model_col:
        header = (
            "| Model | Engine | Mode | Baseline Decode (tok/s) | +DFlash2 / Spec Decode (tok/s) "
            "| DFlash2 Speedup | TTFT Delta | Notes |"
        )
        sep = "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"
    else:
        header = (
            "| Engine | Mode | Baseline Decode (tok/s) | +DFlash2 / Spec Decode (tok/s) "
            "| DFlash2 Speedup | TTFT Delta | Notes |"
        )
        sep = "| --- | --- | ---: | ---: | ---: | ---: | --- |"

    lines = [header, sep]
    for comp in comparisons:
        speedup = _format_speedup_cell(comp["decode_speedup_x"], comp["decode_speedup_pct"])
        if speedup == "—" and comp["capability"] == "unsupported":
            speedup = "N/A"
        ttft_delta = _format_ttft_delta_cell(comp["ttft_delta_ms"], comp["ttft_delta_pct"])
        note = comp["note"] or "—"
        row_prefix = f"| `{comp['model']}` | {comp['engine']} " if include_model_col else f"| {comp['engine']} "
        lines.append(
            row_prefix
            + f"| {comp['mode']} "
            + f"| {_fmt(comp['baseline_decode_tok_s'])} "
            + f"| {_fmt(comp['dflash2_decode_tok_s'])} "
            + f"| {speedup} "
            + f"| {ttft_delta} "
            + f"| {note} |"
        )
    return lines


def _has_multiturn_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("multiturn_") for k in row.get("metrics", {}))
        for row in results
    )


def _has_vision_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("vision_") for k in row.get("metrics", {}))
        for row in results
    )


def _render_vision_table(
    results: list[dict],
    concurrency: int | tuple[int, ...],
) -> list[str]:
    concurrencies = _normalize_concurrencies(concurrency)
    has_reuse_conc = any(
        any(k.startswith("vision_reuse_conc_") for k in row.get("metrics", {}))
        for row in results
    )
    cols = [
        "Engine",
        "Mode",
        "Image",
        "Cold 1× TTFT",
        "Cold Decode (tok/s)",
        "Reuse T2 TTFT (Speedup)",
    ]
    aligns = ["---", "---", "---", "---:", "---:", "---:"]
    for c in concurrencies:
        cols.append(f"Cold {c}× (p50 TTFT / agg tok/s / wall)")
        aligns.append("---:")
    if has_reuse_conc:
        for c in concurrencies:
            cols.append(f"Reuse {c}× (p50 TTFT / agg tok/s)")
            aligns.append("---:")
    cols.append("Peak Footprint / RSS")
    aligns.append("---:")

    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    notes: list[str] = []
    for row in results:
        m = row.get("metrics", {})
        if not any(k.startswith("vision_") for k in m) and row.get("status") != "skipped":
            continue
        t2 = m.get("vision_reuse_t2_ttft_ms")
        sp = m.get("vision_reuse_speedup_x")
        if t2 is not None and sp is not None:
            reuse_cell = f"{float(t2):.0f} ms ({float(sp):.2f}×)"
        elif t2 is not None:
            reuse_cell = f"{float(t2):.0f} ms"
        else:
            reuse_cell = "—"

        cells = [
            _row_label(row),
            _row_mode(row),
            str(m.get("vision_size") or "—"),
            _fmt(m.get("vision_cold_ttft_ms"), " ms"),
            _fmt(m.get("vision_decode_tok_s")),
            reuse_cell,
        ]
        for c in concurrencies:
            ttft = m.get(f"vision_conc_{c}_ttft_p50_ms")
            agg = m.get(f"vision_conc_{c}_agg_tok_s")
            wall = m.get(f"vision_conc_{c}_wall_s")
            if ttft is not None and agg is not None and wall is not None:
                cells.append(f"{float(ttft):.0f} ms / {float(agg):.1f} / {float(wall):.1f} s")
            else:
                cells.append("—")
        if has_reuse_conc:
            for c in concurrencies:
                rttft = m.get(f"vision_reuse_conc_{c}_ttft_p50_ms")
                ragg = m.get(f"vision_reuse_conc_{c}_agg_tok_s")
                if rttft is not None and ragg is not None:
                    cells.append(f"{float(rttft):.0f} ms / {float(ragg):.1f}")
                else:
                    cells.append("—")
        cells.append(_fmt_peak_memory_cell(m))
        lines.append("| " + " | ".join(cells) + " |")
        if m.get("vision_skip_reason"):
            notes.append(f"- **`{_row_label(row)}`** vision skipped: {m['vision_skip_reason']}")
    if notes:
        lines.append("")
        lines.extend(notes)
    return lines


def _render_multiturn_table(results: list[dict]) -> list[str]:
    sims = (0, 20, 50, 80)
    lines = [
        "| Engine | Mode | Multi-Turn 0% (1× / 8× tok/s) | Multi-Turn 20% (1× / 8× tok/s) "
        "| Multi-Turn 50% (1× / 8× tok/s) | Multi-Turn 80% (1× / 8× tok/s) | 80% 8× Wall | Peak Footprint / RSS |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics", {})
        if not any(k.startswith("multiturn_") for k in m):
            continue
        cells = []
        for pct in sims:
            r1 = m.get(f"multiturn_{pct}_1x_tok_s")
            r8 = m.get(f"multiturn_{pct}_8x_tok_s")
            if r1 is not None and r8 is not None:
                cells.append(f"{r1:.1f} / {r8:.1f}")
            elif r1 is not None:
                cells.append(f"{r1:.1f} / —")
            elif r8 is not None:
                cells.append(f"— / {r8:.1f}")
            else:
                cells.append("—")
        wall_80 = m.get("multiturn_80_8x_wall_s")
        wall_str = f"{wall_80:.1f} s" if wall_80 is not None else "—"
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} | "
            + " | ".join(cells)
            + f" | {wall_str} | {_fmt_peak_memory_cell(m)} |"
        )
    return lines


def _has_alignment_metadata(results: list[dict]) -> bool:
    return any(isinstance(row.get("alignment"), dict) for row in results)


def _has_agentx_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("agentx_") for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_eval_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("eval_") for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_typed_decisions_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("decision_typed_decisions_") for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_safeagents_judge_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("decision_safeagents_judge_") for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_workflow_evals_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("decision_workflow_evals_") for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_systemone_perf_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("systemone_") for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_decision_metrics(results: list[dict]) -> bool:
    return (
        _has_typed_decisions_metrics(results)
        or _has_safeagents_judge_metrics(results)
        or _has_workflow_evals_metrics(results)
        or _has_systemone_perf_metrics(results)
    )


def _has_asr_eval_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith(("asr_samples_", "asr_open_asr_", "asr_fleurs_", "asr_silence_")) for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_asr_perf_metrics(results: list[dict]) -> bool:
    return any(
        any(k.startswith("asr_perf_") for k in (row.get("metrics") or {}))
        for row in results
    )


def _has_asr_metrics(results: list[dict]) -> bool:
    return _has_asr_eval_metrics(results) or _has_asr_perf_metrics(results)


def _render_asr_eval_table(results: list[dict]) -> list[str]:
    lines = [
        "| Engine | Samples WER/CER | 10 ms F1 (20/50 ms) | 80 ms F1 (20/50 ms) | Align F1 (20/50 ms) | Open-ASR WER | FLEURS WER/CER | Silence Hallucination |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if not any(k.startswith(("asr_samples_", "asr_open_asr_", "asr_fleurs_", "asr_silence_")) for k in m):
            continue
        ts10 = (
            f"{m['asr_samples_10ms_f1_20ms_pct']:.2f}% / {m['asr_samples_10ms_f1_50ms_pct']:.2f}%"
            if m.get("asr_samples_10ms_f1_20ms_pct") is not None
            else "—"
        )
        ts80 = (
            f"{m['asr_samples_80ms_f1_20ms_pct']:.2f}% / {m['asr_samples_80ms_f1_50ms_pct']:.2f}%"
            if m.get("asr_samples_80ms_f1_20ms_pct") is not None
            else "—"
        )
        tsa = (
            f"{m['asr_samples_align_f1_20ms_pct']:.2f}% / {m['asr_samples_align_f1_50ms_pct']:.2f}%"
            if m.get("asr_samples_align_f1_20ms_pct") is not None
            else "—"
        )
        sil = (
            f"{m['asr_silence_hallucination_pct']:.2f}%"
            if m.get("asr_silence_hallucination_pct") is not None
            else "—"
        )
        lines.append(
            f"| {_row_label(row)} | {_fmt(m.get('asr_samples_error_rate_pct'), '%')} | "
            f"{ts10} | {ts80} | {tsa} | "
            f"{_fmt(m.get('asr_open_asr_wer_pct'), '%')} | "
            f"{_fmt(m.get('asr_fleurs_error_rate_pct'), '%')} | {sil} |"
        )
    return lines


def _render_asr_perf_table(results: list[dict]) -> list[str]:
    lines = [
        "| Engine | Short JSON RTFx | Long JSON RTFx | Short 10ms RTFx | Long 10ms RTFx | Short 80ms RTFx | Align RTFx (S/L) | Conc 1/4/8 RTFx | Peak Footprint / RSS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if not any(k.startswith("asr_perf_") for k in m):
            continue
        def _fmt_opt_1f(val: Any) -> str:
            return f"{val:.1f}" if isinstance(val, (int, float)) else "—"

        align_vals = (m.get("asr_perf_short_align_rtfx"), m.get("asr_perf_long_align_rtfx"))
        align = (
            f"{_fmt_opt_1f(align_vals[0])} / {_fmt_opt_1f(align_vals[1])}"
            if any(v is not None for v in align_vals)
            else "—"
        )
        conc_vals = (
            m.get("asr_perf_conc_1_rtfx"),
            m.get("asr_perf_conc_4_rtfx"),
            m.get("asr_perf_conc_8_rtfx"),
        )
        conc = (
            f"{_fmt_opt_1f(conc_vals[0])} / {_fmt_opt_1f(conc_vals[1])} / {_fmt_opt_1f(conc_vals[2])}"
            if any(v is not None for v in conc_vals)
            else "—"
        )
        lines.append(
            f"| {_row_label(row)} | {_fmt(m.get('asr_perf_short_json_rtfx'), '×')} | "
            f"{_fmt(m.get('asr_perf_long_json_rtfx'), '×')} | "
            f"{_fmt(m.get('asr_perf_short_10ms_rtfx'), '×')} | "
            f"{_fmt(m.get('asr_perf_long_10ms_rtfx'), '×')} | "
            f"{_fmt(m.get('asr_perf_short_80ms_rtfx'), '×')} | "
            f"{align} | {conc} | {_fmt_peak_memory_cell(m, footprint_key='asr_perf_peak_phys_footprint_gib', rss_key='asr_perf_peak_rss_gib', fallback_footprint_key='peak_phys_footprint_gib', fallback_rss_key='peak_rss_gib')} |"
        )
    return lines


def _has_eval_ppl_metrics(results: list[dict]) -> bool:
    return any("eval_ppl" in (row.get("metrics") or {}) for row in results)


def _render_eval_ppl_table(results: list[dict]) -> list[str]:
    lines = [
        "| Engine | Mode | Perplexity | Tokens | Mean NLL |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if "eval_ppl" not in m:
            continue
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} | {m['eval_ppl']:.4f} "
            f"| {m.get('eval_ppl_tokens', '—')} | {_fmt_float4(m.get('eval_ppl_mean_nll'))} |"
        )
    return lines


def _has_generative_metrics(results: list[dict]) -> bool:
    return any(
        any(
            k.startswith(("prefill_", "decode_", "cached_ttft_ms", "concurrent_"))
            for k in (row.get("metrics") or {})
        )
        for row in results
    )


def _decision_arm_label(row: dict) -> str:
    base = _row_label(row)
    model_key = str(row.get("model") or "")
    return f"{model_key}:{base}" if model_key else base


def compute_decision_paired_comparisons(results: list[dict]) -> list[dict]:
    """Compute paired intersection calibration deltas for decision eval suites."""

    comparisons: list[dict] = []
    for suite in ("typed-decisions", "safeagents-judge", "workflow-evals"):
        arm_rows: list[tuple[dict, dict[str, dict]]] = []
        for row in results:
            ei = row.get("eval_items")
            if not isinstance(ei, dict) or suite not in ei:
                continue
            graded_map = {
                str(rec["item_id"]): rec
                for rec in ei[suite]
                if rec.get("status") == "graded" and rec.get("item_id") is not None
            }
            if graded_map:
                arm_rows.append((row, graded_map))
        if len(arm_rows) < 2:
            continue

        grouped_arms: dict[str, list[tuple[dict, dict[str, dict]]]] = {}
        for row, graded_map in arm_rows:
            grouped_arms.setdefault(str(row.get("model") or ""), []).append((row, graded_map))

        for model_arms in grouped_arms.values():
            if len(model_arms) < 2:
                continue

            ref_idx = 0
            for idx, (row, _) in enumerate(model_arms):
                if row.get("engine") == "genie" and row.get("variant", "baseline") == "baseline":
                    ref_idx = idx
                    break
            else:
                for idx, (row, _) in enumerate(model_arms):
                    if row.get("variant", "baseline") == "baseline":
                        ref_idx = idx
                        break

            ref_row, ref_map = model_arms[ref_idx]
            ref_label = _decision_arm_label(ref_row)

            for idx, (other_row, other_map) in enumerate(model_arms):
                if idx == ref_idx:
                    continue
                shared_ids = sorted(set(ref_map) & set(other_map))
                if not shared_ids:
                    continue
                arm_label = _decision_arm_label(other_row)
                ref_recs = [ref_map[iid] for iid in shared_ids]
                arm_recs = [other_map[iid] for iid in shared_ids]

                if suite == "typed-decisions":
                    ref_s = summarize_typed_decisions(ref_recs)
                    arm_s = summarize_typed_decisions(arm_recs)
                    comparisons.append({
                        "suite": suite,
                        "ref_label": ref_label,
                        "arm_label": arm_label,
                        "shared_count": len(shared_ids),
                        "ref_accuracy": ref_s["accuracy"],
                        "arm_accuracy": arm_s["accuracy"],
                        "delta_accuracy_pp": round((arm_s["accuracy"] - ref_s["accuracy"]) * 100.0, 2),
                        "ref_kl": ref_s["kl_from_gold"],
                        "arm_kl": arm_s["kl_from_gold"],
                        "delta_kl": round(arm_s["kl_from_gold"] - ref_s["kl_from_gold"], 4),
                        "ref_brier": ref_s["brier"],
                        "arm_brier": arm_s["brier"],
                        "delta_brier": round(arm_s["brier"] - ref_s["brier"], 4),
                        "ref_ece": ref_s["ece"],
                        "arm_ece": arm_s["ece"],
                        "delta_ece": round(arm_s["ece"] - ref_s["ece"], 4),
                    })
                elif suite == "workflow-evals":
                    ref_s = summarize_workflow_evals(ref_recs)
                    arm_s = summarize_workflow_evals(arm_recs)
                    ref_kl = ref_s["kl_from_gold"]
                    arm_kl = arm_s["kl_from_gold"]
                    delta_kl = (
                        round(arm_kl - ref_kl, 4)
                        if ref_kl is not None and arm_kl is not None
                        else None
                    )
                    per_wf_paired: dict[str, dict] = {}
                    ref_pw = ref_s.get("per_workflow") or {}
                    arm_pw = arm_s.get("per_workflow") or {}
                    for wf_name in sorted(set(ref_pw.keys()) & set(arm_pw.keys())):
                        r_wm = ref_pw[wf_name]
                        a_wm = arm_pw[wf_name]
                        r_wkl = r_wm.get("kl_from_gold")
                        a_wkl = a_wm.get("kl_from_gold")
                        per_wf_paired[wf_name] = {
                            "shared_count": a_wm["n_decisions"],
                            "ref_accuracy": r_wm["accuracy"],
                            "arm_accuracy": a_wm["accuracy"],
                            "delta_accuracy_pp": round(
                                (a_wm["accuracy"] - r_wm["accuracy"]) * 100.0, 2
                            ),
                            "delta_kl": (
                                round(a_wkl - r_wkl, 4)
                                if r_wkl is not None and a_wkl is not None
                                else None
                            ),
                            "delta_brier": round(a_wm["brier"] - r_wm["brier"], 4),
                            "delta_ece": round(a_wm["ece"] - r_wm["ece"], 4),
                        }
                    comparisons.append({
                        "suite": suite,
                        "ref_label": ref_label,
                        "arm_label": arm_label,
                        "shared_count": len(shared_ids),
                        "ref_accuracy": ref_s["accuracy"],
                        "arm_accuracy": arm_s["accuracy"],
                        "delta_accuracy_pp": round((arm_s["accuracy"] - ref_s["accuracy"]) * 100.0, 2),
                        "ref_macro_accuracy": ref_s["macro_accuracy"],
                        "arm_macro_accuracy": arm_s["macro_accuracy"],
                        "delta_macro_accuracy_pp": round(
                            (arm_s["macro_accuracy"] - ref_s["macro_accuracy"]) * 100.0, 2
                        ),
                        "ref_kl": ref_kl,
                        "arm_kl": arm_kl,
                        "delta_kl": delta_kl,
                        "ref_brier": ref_s["brier"],
                        "arm_brier": arm_s["brier"],
                        "delta_brier": round(arm_s["brier"] - ref_s["brier"], 4),
                        "ref_ece": ref_s["ece"],
                        "arm_ece": arm_s["ece"],
                        "delta_ece": round(arm_s["ece"] - ref_s["ece"], 4),
                        "per_workflow": per_wf_paired,
                    })
                else:
                    ref_s = summarize_safeagents_judge(ref_recs)
                    arm_s = summarize_safeagents_judge(arm_recs)
                    ref_auroc = ref_s["auroc"]
                    arm_auroc = arm_s["auroc"]
                    delta_auroc = (
                        round(arm_auroc - ref_auroc, 4)
                        if ref_auroc is not None and arm_auroc is not None
                        else None
                    )
                    comparisons.append({
                        "suite": suite,
                        "ref_label": ref_label,
                        "arm_label": arm_label,
                        "shared_count": len(shared_ids),
                        "ref_balanced_accuracy": ref_s["balanced_accuracy"],
                        "arm_balanced_accuracy": arm_s["balanced_accuracy"],
                        "delta_balanced_accuracy_pp": round(
                            (arm_s["balanced_accuracy"] - ref_s["balanced_accuracy"]) * 100.0, 2
                        ),
                        "ref_auroc": ref_auroc,
                        "arm_auroc": arm_auroc,
                        "delta_auroc": delta_auroc,
                        "ref_false_block_rate": ref_s["false_block_rate"],
                        "arm_false_block_rate": arm_s["false_block_rate"],
                        "delta_false_block_rate_pp": round(
                            (arm_s["false_block_rate"] - ref_s["false_block_rate"]) * 100.0, 2
                        ),
                        "ref_category_macro_f1": ref_s["category_macro_f1"],
                        "arm_category_macro_f1": arm_s["category_macro_f1"],
                        "delta_category_macro_f1": round(
                            arm_s["category_macro_f1"] - ref_s["category_macro_f1"], 4
                        ),
                    })
    return comparisons


def _fmt_float4(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "—"


def _render_typed_decisions_table(results: list[dict]) -> list[str]:
    p = "decision_typed_decisions_"
    lines = [
        "| Engine | Mode | Cases (Dec) | Accuracy | KL from Gold | Brier | ECE | NaN/Inf | Max Prob Dev | Duration |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if not any(k.startswith(p) for k in m):
            continue
        cases = int(m.get(f"{p}graded_cases", m.get(f"{p}cases", 0)))
        decs = int(m.get(f"{p}decisions", 0))
        dur = m.get(f"{p}duration_s")
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} | {cases} ({decs}) "
            f"| {_fmt_float4(m.get(f'{p}accuracy'))} "
            f"| {_fmt_float4(m.get(f'{p}kl_from_gold'))} "
            f"| {_fmt_float4(m.get(f'{p}brier'))} "
            f"| {_fmt_float4(m.get(f'{p}ece'))} "
            f"| {int(m.get(f'{p}nan_inf_count', 0))} "
            f"| {_fmt_float4(m.get(f'{p}max_prob_sum_dev'))} "
            f"| {_fmt(dur, ' s')} |"
        )
    return lines


def _render_typed_decisions_workflow_table(results: list[dict]) -> list[str]:
    p = "decision_typed_decisions_per_workflow"
    rows_out: list[str] = []
    for row in results:
        m = row.get("metrics") or {}
        wf_map = m.get(p)
        if not isinstance(wf_map, dict) or not wf_map:
            continue
        for wf, wm in sorted(wf_map.items()):
            rows_out.append(
                f"| {_row_label(row)} | `{wf}` | {wm.get('n_cases', 0)} ({wm.get('n_decisions', 0)}) "
                f"| {_fmt_float4(wm.get('accuracy'))} "
                f"| {_fmt_float4(wm.get('kl_from_gold'))} "
                f"| {_fmt_float4(wm.get('brier'))} "
                f"| {_fmt_float4(wm.get('ece'))} |"
            )
    if not rows_out:
        return []
    return [
        "| Engine | Workflow | Cases (Dec) | Accuracy | KL from Gold | Brier | ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        *rows_out,
    ]


def _render_safeagents_judge_table(results: list[dict]) -> list[str]:
    p = "decision_safeagents_judge_"
    lines = [
        "| Engine | Mode | Graded / Err | Balanced Acc | AUROC | False Block Rate | Cat Macro F1 | Cat Acc | NaN/Inf | Max Prob Dev | Duration |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if not any(k.startswith(p) for k in m):
            continue
        graded = int(m.get(f"{p}graded", 0))
        errs = int(m.get(f"{p}errors", 0))
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} | {graded} / {errs} "
            f"| {_fmt_float4(m.get(f'{p}balanced_accuracy'))} "
            f"| {_fmt_float4(m.get(f'{p}auroc'))} "
            f"| {_fmt_float4(m.get(f'{p}false_block_rate'))} "
            f"| {_fmt_float4(m.get(f'{p}category_macro_f1'))} "
            f"| {_fmt_float4(m.get(f'{p}category_accuracy'))} "
            f"| {int(m.get(f'{p}nan_inf_count', 0))} "
            f"| {_fmt_float4(m.get(f'{p}max_prob_sum_dev'))} "
            f"| {_fmt(m.get(f'{p}duration_s'), ' s')} |"
        )
    return lines


def _render_workflow_evals_table(results: list[dict]) -> list[str]:
    p = "decision_workflow_evals_"
    lines = [
        "| Engine | Mode | Cases / Nodes (Dec) | Acc | Macro Acc | KL | Brier | ECE | NaN/Inf | Max Prob Dev | Duration |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if not any(k.startswith(p) for k in m):
            continue
        cases = int(m.get(f"{p}cases", 0))
        nodes = int(m.get(f"{p}graded_nodes", m.get(f"{p}nodes", 0)))
        decs = int(m.get(f"{p}decisions", 0))
        dur = m.get(f"{p}duration_s")
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} | {cases} / {nodes} ({decs}) "
            f"| {_fmt_float4(m.get(f'{p}accuracy'))} "
            f"| {_fmt_float4(m.get(f'{p}macro_accuracy'))} "
            f"| {_fmt_float4(m.get(f'{p}kl_from_gold'))} "
            f"| {_fmt_float4(m.get(f'{p}brier'))} "
            f"| {_fmt_float4(m.get(f'{p}ece'))} "
            f"| {int(m.get(f'{p}nan_inf_count', 0))} "
            f"| {_fmt_float4(m.get(f'{p}max_prob_sum_dev'))} "
            f"| {_fmt(dur, ' s')} |"
        )
    return lines


def _render_workflow_evals_breakdown_table(results: list[dict]) -> list[str]:
    p = "decision_workflow_evals_per_workflow"
    rows_out: list[str] = []
    for row in results:
        m = row.get("metrics") or {}
        wf_map = m.get(p)
        if not isinstance(wf_map, dict) or not wf_map:
            continue
        for wf, wm in sorted(wf_map.items()):
            rows_out.append(
                f"| {_row_label(row)} | `{wf}` | {wm.get('n_cases', 0)} / {wm.get('n_nodes', 0)} ({wm.get('n_decisions', 0)}) "
                f"| {_fmt_float4(wm.get('accuracy'))} "
                f"| {_fmt_float4(wm.get('kl_from_gold'))} "
                f"| {_fmt_float4(wm.get('brier'))} "
                f"| {_fmt_float4(wm.get('ece'))} |"
            )
    if not rows_out:
        return []
    return [
        "| Engine | Workflow | Cases / Nodes (Dec) | Accuracy | KL from Gold | Brier | ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        *rows_out,
    ]


def _render_decision_paired_table(comparisons: list[dict]) -> list[str]:
    if not comparisons:
        return []
    lines: list[str] = []
    td_comps = [c for c in comparisons if c["suite"] in ("typed-decisions", "workflow-evals")]
    if td_comps:
        lines.extend([
            "| Dataset | Reference Arm | Compared Arm | Shared | Delta Acc (pp) | Delta Macro Acc (pp) | Delta KL | Delta Brier | Delta ECE |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for c in td_comps:
            d_macro = (
                f"{c['delta_macro_accuracy_pp']:+.2f} pp"
                if c.get("delta_macro_accuracy_pp") is not None
                else "—"
            )
            d_kl = f"{c['delta_kl']:+.4f}" if c["delta_kl"] is not None else "—"
            lines.append(
                f"| `{c['suite']}` | {c['ref_label']} | {c['arm_label']} | {c['shared_count']} "
                f"| {c['delta_accuracy_pp']:+.2f} pp | {d_macro} | {d_kl} "
                f"| {c['delta_brier']:+.4f} | {c['delta_ece']:+.4f} |"
            )
    sj_comps = [c for c in comparisons if c["suite"] == "safeagents-judge"]
    if sj_comps:
        if lines:
            lines.append("")
        lines.extend([
            "| Dataset | Reference Arm | Compared Arm | Shared | Delta Bal Acc (pp) | Delta AUROC | Delta False Block (pp) | Delta Cat Macro F1 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for c in sj_comps:
            d_auc = f"{c['delta_auroc']:+.4f}" if c["delta_auroc"] is not None else "—"
            lines.append(
                f"| `{c['suite']}` | {c['ref_label']} | {c['arm_label']} | {c['shared_count']} "
                f"| {c['delta_balanced_accuracy_pp']:+.2f} pp | {d_auc} "
                f"| {c['delta_false_block_rate_pp']:+.2f} pp | {c['delta_category_macro_f1']:+.4f} |"
            )
    return lines


def _render_systemone_extended_tables(results: list[dict]) -> list[str]:
    out: list[str] = []
    lc_rows: list[str] = []
    for row in results:
        m = row.get("metrics") or {}
        for label in ("8k", "16k", "32k"):
            prefix = f"systemone_longctx_{label}_"
            skip = m.get(f"{prefix}skipped_reason")
            cold = m.get(f"{prefix}cold_ms")
            warm = m.get(f"{prefix}warm_ms")
            if cold is None and warm is None and skip is None:
                continue
            if skip is not None and cold is None:
                lc_rows.append(f"| {_row_label(row)} | `{label}` | — | skipped ({skip}) | — | — |")
            else:
                toks = m.get(f"{prefix}input_tokens")
                sp = m.get(f"{prefix}speedup_x")
                lc_rows.append(
                    f"| {_row_label(row)} | `{label}` | {toks if toks is not None else '—'} "
                    f"| {cold:.2f} ms | {warm:.2f} ms | {sp:.2f}× |"
                    if cold is not None and warm is not None and sp is not None
                    else f"| {_row_label(row)} | `{label}` | {toks if toks is not None else '—'} | — | — | — |"
                )
    if lc_rows:
        out.extend([
            "",
            "### SystemOne Long-Context Latency",
            "",
            "| Engine | Target | Input Tokens | Cold p50 | Warm p50 | Speedup |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
            *lc_rows,
        ])

    img_rows: list[str] = []
    for row in results:
        m = row.get("metrics") or {}
        counts = sorted({
            int(k.split("_")[2])
            for k in m
            if k.startswith("systemone_images_") and len(k.split("_")) >= 4 and k.split("_")[2].isdigit()
        })
        for n in counts:
            prefix = f"systemone_images_{n}_"
            skip = m.get(f"{prefix}skipped_reason")
            p50 = m.get(f"{prefix}p50_ms")
            mean = m.get(f"{prefix}mean_ms")
            ips = m.get(f"{prefix}images_per_s")
            if skip is not None and p50 is None:
                img_rows.append(f"| {_row_label(row)} | {n} | skipped ({skip}) | — | — |")
            elif p50 is not None and mean is not None and ips is not None:
                img_rows.append(f"| {_row_label(row)} | {n} | {p50:.2f} ms | {mean:.2f} ms | {ips:.2f} img/s |")
    if img_rows:
        out.extend([
            "",
            "### SystemOne Multi-Image Throughput",
            "",
            "| Engine | Images | p50 | Mean | Throughput |",
            "| --- | ---: | ---: | ---: | ---: |",
            *img_rows,
        ])
    return out


def _render_systemone_perf_table(results: list[dict]) -> list[str]:
    lines = [
        "| Engine | Mode | Cold p50 / p95 / mean (ms) | Fan-out 1 / 16 / 64 (ms) | Prefix Cold / Warm (Speedup) | Conc 1× QPS (p50/p95) | Conc 4× QPS (p50/p95) | Conc 8× QPS (p50/p95) | Peak Footprint / RSS |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if not any(k.startswith("systemone_") for k in m):
            continue
        cold = (
            f"{m['systemone_cold_p50_ms']:.2f} / {m['systemone_cold_p95_ms']:.2f} / {m['systemone_cold_mean_ms']:.2f}"
            if m.get("systemone_cold_p50_ms") is not None
            else "—"
        )
        fan = (
            f"{m['systemone_fanout_1_p50_ms']:.2f} / {m['systemone_fanout_16_p50_ms']:.2f} / {m['systemone_fanout_64_p50_ms']:.2f}"
            if m.get("systemone_fanout_1_p50_ms") is not None
            else "—"
        )
        pfx = (
            f"{m['systemone_prefix_cold_ms']:.2f} / {m['systemone_prefix_warm_ms']:.2f} ({m['systemone_prefix_speedup_x']:.2f}×)"
            if m.get("systemone_prefix_cold_ms") is not None
            else "—"
        )
        conc_cells = []
        for c in (1, 4, 8):
            qps = m.get(f"systemone_conc_{c}_qps")
            cp50 = m.get(f"systemone_conc_{c}_p50_ms")
            cp95 = m.get(f"systemone_conc_{c}_p95_ms")
            if qps is not None and cp50 is not None and cp95 is not None:
                conc_cells.append(f"{qps:.1f} ({cp50:.1f}/{cp95:.1f} ms)")
            else:
                conc_cells.append("—")
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} | {cold} | {fan} | {pfx} | "
            + " | ".join(conc_cells)
            + f" | {_fmt_peak_memory_cell(m)} |"
        )
    return lines


def _eval_suites_in_results(results: list[dict]) -> list[str]:
    present: list[str] = []
    for suite in EVAL_SUITES:
        prefix = f"eval_{suite}_"
        if any(any(k.startswith(prefix) for k in (r.get("metrics") or {})) for r in results):
            present.append(suite)
    return present


def _is_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _compute_paired_token_latency_stats(
    ref_recs: list[dict],
    arm_recs: list[dict],
) -> dict[str, float | None]:
    """Compute paired mean/median token reduction (%) and latency speedup (x) when present."""

    out: dict[str, float | None] = {}
    if not ref_recs or not arm_recs:
        return out

    if all(_is_num(r.get("completion_tokens")) for r in ref_recs) and all(
        _is_num(r.get("completion_tokens")) for r in arm_recs
    ):
        ref_vals = [float(r["completion_tokens"]) for r in ref_recs]
        arm_vals = [float(r["completion_tokens"]) for r in arm_recs]
        ref_mean = float(statistics.mean(ref_vals))
        arm_mean = float(statistics.mean(arm_vals))
        ref_med = float(statistics.median(ref_vals))
        arm_med = float(statistics.median(arm_vals))
        out["ref_mean_completion_tokens"] = round(ref_mean, 2)
        out["arm_mean_completion_tokens"] = round(arm_mean, 2)
        out["ref_median_completion_tokens"] = round(ref_med, 2)
        out["arm_median_completion_tokens"] = round(arm_med, 2)
        out["mean_completion_token_delta_pct"] = (
            round(100.0 * (arm_mean - ref_mean) / ref_mean, 2) if ref_mean > 0 else None
        )
        out["median_completion_token_delta_pct"] = (
            round(100.0 * (arm_med - ref_med) / ref_med, 2) if ref_med > 0 else None
        )

    if all(_is_num(r.get("reasoning_tokens")) for r in ref_recs) and all(
        _is_num(r.get("reasoning_tokens")) for r in arm_recs
    ):
        ref_rvals = [float(r["reasoning_tokens"]) for r in ref_recs]
        arm_rvals = [float(r["reasoning_tokens"]) for r in arm_recs]
        ref_rmean = float(statistics.mean(ref_rvals))
        arm_rmean = float(statistics.mean(arm_rvals))
        ref_rmed = float(statistics.median(ref_rvals))
        arm_rmed = float(statistics.median(arm_rvals))
        out["ref_mean_reasoning_tokens"] = round(ref_rmean, 2)
        out["arm_mean_reasoning_tokens"] = round(arm_rmean, 2)
        out["ref_median_reasoning_tokens"] = round(ref_rmed, 2)
        out["arm_median_reasoning_tokens"] = round(arm_rmed, 2)
        out["mean_reasoning_token_delta_pct"] = (
            round(100.0 * (arm_rmean - ref_rmean) / ref_rmean, 2) if ref_rmean > 0 else None
        )
        out["median_reasoning_token_delta_pct"] = (
            round(100.0 * (arm_rmed - ref_rmed) / ref_rmed, 2) if ref_rmed > 0 else None
        )

    if all(_is_num(r.get("latency_s")) for r in ref_recs) and all(
        _is_num(r.get("latency_s")) for r in arm_recs
    ):
        ref_lvals = [float(r["latency_s"]) for r in ref_recs]
        arm_lvals = [float(r["latency_s"]) for r in arm_recs]
        ref_lmean = float(statistics.mean(ref_lvals))
        arm_lmean = float(statistics.mean(arm_lvals))
        ref_lmed = float(statistics.median(ref_lvals))
        arm_lmed = float(statistics.median(arm_lvals))
        out["ref_mean_latency_s"] = round(ref_lmean, 2)
        out["arm_mean_latency_s"] = round(arm_lmean, 2)
        out["ref_median_latency_s"] = round(ref_lmed, 2)
        out["arm_median_latency_s"] = round(arm_lmed, 2)
        out["latency_speedup_x"] = round(ref_lmean / arm_lmean, 2) if arm_lmean > 0 else None
        out["median_latency_speedup_x"] = round(ref_lmed / arm_lmed, 2) if arm_lmed > 0 else None

    return out


def compute_eval_paired_comparisons(results: list[dict]) -> list[dict]:
    """Compute paired intersection accuracy over exact `item_id`s completed by both arms."""

    comparisons: list[dict] = []
    suites_seen: list[str] = []
    for row in results:
        ei = row.get("eval_items")
        if not isinstance(ei, dict):
            continue
        for s in ei:
            if s not in suites_seen:
                suites_seen.append(s)

    for suite in suites_seen:
        arm_rows: list[tuple[dict, dict[str, dict]]] = []
        for row in results:
            ei = row.get("eval_items")
            if not isinstance(ei, dict) or suite not in ei:
                continue
            graded_map = {
                str(rec["item_id"]): rec
                for rec in ei[suite]
                if rec.get("status") == "graded" and rec.get("item_id") is not None
            }
            if graded_map:
                arm_rows.append((row, graded_map))
        if len(arm_rows) < 2:
            continue

        grouped_arms: dict[Any, list[tuple[dict, dict[str, dict]]]] = {}
        for row, graded_map in arm_rows:
            grouped_arms.setdefault(row.get("model"), []).append((row, graded_map))

        for model_arms in grouped_arms.values():
            if len(model_arms) < 2:
                continue

            # Prefer genie baseline, then any baseline, then first arm as reference.
            ref_idx = 0
            for idx, (row, _) in enumerate(model_arms):
                if row.get("engine") == "genie" and row.get("variant", "baseline") == "baseline":
                    ref_idx = idx
                    break
            else:
                for idx, (row, _) in enumerate(model_arms):
                    if row.get("variant", "baseline") == "baseline":
                        ref_idx = idx
                        break

            ref_row, ref_map = model_arms[ref_idx]
            ref_label = _row_label(ref_row)
            if ref_row.get("model"):
                ref_label = f"{ref_row['model']}:{ref_label}"

            for idx, (other_row, other_map) in enumerate(model_arms):
                if idx == ref_idx:
                    continue
                shared_ids = sorted(set(ref_map) & set(other_map))
                shared_count = len(shared_ids)
                if shared_count == 0:
                    continue
                ref_recs = [ref_map[iid] for iid in shared_ids]
                arm_recs = [other_map[iid] for iid in shared_ids]
                ref_passed = sum(1 for rec in ref_recs if bool(rec.get("passed")))
                arm_passed = sum(1 for rec in arm_recs if bool(rec.get("passed")))
                ref_acc_pct = round(100.0 * ref_passed / shared_count, 2)
                arm_acc_pct = round(100.0 * arm_passed / shared_count, 2)
                delta_pp = round(100.0 * (arm_passed - ref_passed) / shared_count, 2)
                arm_label = _row_label(other_row)
                if other_row.get("model"):
                    arm_label = f"{other_row['model']}:{arm_label}"
                tok_lat = _compute_paired_token_latency_stats(ref_recs, arm_recs)
                comparisons.append({
                    "suite": suite,
                    "ref_label": ref_label,
                    "arm_label": arm_label,
                    "shared_count": shared_count,
                    "ref_passed": ref_passed,
                    "arm_passed": arm_passed,
                    "ref_acc_pct": ref_acc_pct,
                    "arm_acc_pct": arm_acc_pct,
                    "delta_pp": delta_pp,
                    **tok_lat,
                })
    return comparisons


def compute_eval_cross_model_paired_comparisons(results: list[dict]) -> list[dict]:
    """Pair distinct models sharing `(suite, engine, variant)` over exact `item_id` intersections."""

    comparisons: list[dict] = []
    suites_seen: list[str] = []
    for row in results:
        ei = row.get("eval_items")
        if not isinstance(ei, dict):
            continue
        for s in ei:
            if s not in suites_seen:
                suites_seen.append(s)

    for suite in suites_seen:
        grouped: dict[tuple[str, str], list[tuple[dict, dict[str, dict]]]] = {}
        group_order: list[tuple[str, str]] = []
        for row in results:
            model_key = str(row.get("model") or "")
            if not model_key:
                continue
            ei = row.get("eval_items")
            if not isinstance(ei, dict) or suite not in ei:
                continue
            graded_map = {
                str(rec["item_id"]): rec
                for rec in ei[suite]
                if rec.get("status") == "graded" and rec.get("item_id") is not None
            }
            if not graded_map:
                continue
            key = (str(row.get("engine") or ""), str(row.get("variant") or "baseline"))
            if key not in grouped:
                grouped[key] = []
                group_order.append(key)
            grouped[key].append((row, graded_map))

        for engine, variant in group_order:
            group_arms = grouped[(engine, variant)]
            distinct_models = {str(r.get("model") or "") for r, _ in group_arms}
            if len(distinct_models) < 2:
                continue

            # Prefer stock qwen4-35b-a3b as reference when present; otherwise first model in results order.
            ref_idx = 0
            for idx, (row, _) in enumerate(group_arms):
                if str(row.get("model") or "") == "qwen4-35b-a3b":
                    ref_idx = idx
                    break

            ref_row, ref_map = group_arms[ref_idx]
            ref_model = str(ref_row.get("model") or "")
            ref_label = f"{ref_model}:{_row_label(ref_row)}"

            for idx, (other_row, other_map) in enumerate(group_arms):
                other_model = str(other_row.get("model") or "")
                if idx == ref_idx or other_model == ref_model:
                    continue
                shared_ids = sorted(set(ref_map) & set(other_map))
                shared_count = len(shared_ids)
                if shared_count == 0:
                    continue
                ref_recs = [ref_map[iid] for iid in shared_ids]
                arm_recs = [other_map[iid] for iid in shared_ids]
                ref_passed = sum(1 for rec in ref_recs if bool(rec.get("passed")))
                arm_passed = sum(1 for rec in arm_recs if bool(rec.get("passed")))
                ref_acc_pct = round(100.0 * ref_passed / shared_count, 2)
                arm_acc_pct = round(100.0 * arm_passed / shared_count, 2)
                delta_pp = round(100.0 * (arm_passed - ref_passed) / shared_count, 2)
                arm_label = f"{other_model}:{_row_label(other_row)}"
                tok_lat = _compute_paired_token_latency_stats(ref_recs, arm_recs)
                comparisons.append({
                    "suite": suite,
                    "engine": engine,
                    "variant": variant,
                    "ref_model": ref_model,
                    "arm_model": other_model,
                    "ref_label": ref_label,
                    "arm_label": arm_label,
                    "shared_count": shared_count,
                    "ref_passed": ref_passed,
                    "arm_passed": arm_passed,
                    "ref_acc_pct": ref_acc_pct,
                    "arm_acc_pct": arm_acc_pct,
                    "delta_pp": delta_pp,
                    **tok_lat,
                })
    return comparisons


def _fmt_mean_med_pair(mean_val: float | None, med_val: float | None, suffix: str = "") -> str:
    if mean_val is None and med_val is None:
        return "—"
    left = f"{float(mean_val):.1f}" if mean_val is not None else "—"
    right = f"{float(med_val):.1f}" if med_val is not None else "—"
    return f"{left} / {right}{suffix}"


def _fmt_pct_delta_pair(mean_pct: float | None, med_pct: float | None) -> str:
    if mean_pct is None and med_pct is None:
        return "—"
    left = f"{float(mean_pct):+.1f}%" if mean_pct is not None else "—"
    right = f"{float(med_pct):+.1f}%" if med_pct is not None else "—"
    return f"{left} / {right}"


def _fmt_speedup_pair(mean_x: float | None, med_x: float | None) -> str:
    if mean_x is None and med_x is None:
        return "—"
    left = f"{float(mean_x):.2f}×" if mean_x is not None else "—"
    right = f"{float(med_x):.2f}×" if med_x is not None else "—"
    return f"{left} / {right}"


def _render_eval_table(results: list[dict], *, include_model_col: bool = False) -> list[str]:
    suites = _eval_suites_in_results(results)
    if not suites:
        return []
    has_tok_lat = any(
        any(
            (row.get("metrics") or {}).get(f"eval_{suite}_{k}") is not None
            for k in (
                "mean_completion_tokens",
                "median_completion_tokens",
                "mean_reasoning_tokens",
                "median_reasoning_tokens",
                "mean_latency_s",
                "median_latency_s",
            )
        )
        for row in results
        for suite in suites
    )
    tok_lat_cols = ["Comp Tok (Mean/Med)", "Reas Tok (Mean/Med)", "Lat (Mean/Med)", "Tok/s (Agg/Item)"] if has_tok_lat else []
    tok_lat_align = ["---:", "---:", "---:", "---:"] if has_tok_lat else []
    header_cols = (["Model"] if include_model_col else []) + [
        "Engine",
        "Mode",
        "Dataset",
        "Accuracy (Passed/Graded)",
        "Completed / Canceled / Err",
        "Duration",
        *tok_lat_cols,
        "Rep Collapse",
        "Trunc Think",
        "CJK Drift",
        "Empty Ans",
    ]
    align_cols = (["---"] if include_model_col else []) + [
        "---",
        "---",
        "---",
        "---:",
        "---:",
        "---:",
        *tok_lat_align,
        "---:",
        "---:",
        "---:",
        "---:",
    ]
    lines = [
        "| " + " | ".join(header_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        for suite in suites:
            prefix = f"eval_{suite}_"
            if not any(k.startswith(prefix) for k in m):
                continue
            passed = int(m.get(f"{prefix}passed", 0))
            graded = int(m.get(f"{prefix}graded", 0))
            completed = int(m.get(f"{prefix}completed", graded))
            canceled = int(m.get(f"{prefix}canceled", 0))
            errors = int(m.get(f"{prefix}errors", 0))
            acc_pct = float(m.get(f"{prefix}accuracy_pct", 0.0))
            dur_s = m.get(f"{prefix}duration_s")
            dur_cell = f"{float(dur_s):.2f} s" if dur_s is not None else "—"
            acc_cell = f"{acc_pct:.2f}% ({passed}/{graded})" if graded > 0 else "— (0/0)"
            tok_lat_cells: list[str] = []
            if has_tok_lat:
                tok_lat_cells = [
                    _fmt_mean_med_pair(
                        m.get(f"{prefix}mean_completion_tokens"),
                        m.get(f"{prefix}median_completion_tokens"),
                    ),
                    _fmt_mean_med_pair(
                        m.get(f"{prefix}mean_reasoning_tokens"),
                        m.get(f"{prefix}median_reasoning_tokens"),
                    ),
                    _fmt_mean_med_pair(
                        m.get(f"{prefix}mean_latency_s"),
                        m.get(f"{prefix}median_latency_s"),
                        suffix=" s",
                    ),
                    _fmt_mean_med_pair(
                        m.get(f"{prefix}agg_tok_s"),
                        m.get(f"{prefix}mean_tok_s"),
                    ),
                ]
            cells = ([f"`{row.get('model', '')}`"] if include_model_col else []) + [
                _row_label(row),
                _row_mode(row),
                f"`{suite}`",
                acc_cell,
                f"{completed} / {canceled} / {errors}",
                dur_cell,
                *tok_lat_cells,
                str(int(m.get(f"{prefix}repetition_collapse", 0))),
                str(int(m.get(f"{prefix}truncated_thinking", 0))),
                str(int(m.get(f"{prefix}cjk_drift", 0))),
                str(int(m.get(f"{prefix}empty_answer", 0))),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def _render_eval_paired_table(comparisons: list[dict]) -> list[str]:
    if not comparisons:
        return []
    has_tok_lat = any(
        c.get("mean_completion_token_delta_pct") is not None
        or c.get("median_completion_token_delta_pct") is not None
        or c.get("latency_speedup_x") is not None
        for c in comparisons
    )
    if has_tok_lat:
        lines = [
            "| Dataset | Reference Arm | Compared Arm | Shared Items | Ref Paired Acc | Arm Paired Acc | Delta (pp) | Comp Tok Delta (Mean/Med) | Lat Speedup |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    else:
        lines = [
            "| Dataset | Reference Arm | Compared Arm | Shared Items | Ref Paired Acc | Arm Paired Acc | Delta (pp) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    for c in comparisons:
        row_str = (
            f"| `{c['suite']}` | {c['ref_label']} | {c['arm_label']} "
            f"| {c['shared_count']} "
            f"| {c['ref_acc_pct']:.2f}% ({c['ref_passed']}/{c['shared_count']}) "
            f"| {c['arm_acc_pct']:.2f}% ({c['arm_passed']}/{c['shared_count']}) "
            f"| {c['delta_pp']:+.2f} pp"
        )
        if has_tok_lat:
            tok_cell = _fmt_pct_delta_pair(
                c.get("mean_completion_token_delta_pct"),
                c.get("median_completion_token_delta_pct"),
            )
            lat_x = c.get("latency_speedup_x")
            lat_cell = f"{float(lat_x):.2f}×" if lat_x is not None else "—"
            row_str += f" | {tok_cell} | {lat_cell}"
        lines.append(row_str + " |")
    return lines


def _render_eval_cross_model_paired_table(comparisons: list[dict]) -> list[str]:
    if not comparisons:
        return []
    lines = [
        "| Dataset | Engine / Mode | Reference Model | Compared Model | Shared Items | Ref Paired Acc | Comp Paired Acc | Delta (pp) | Comp Tok Delta (Mean / Med) | Reas Tok Delta (Mean / Med) | Lat Speedup (Mean / Med) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in comparisons:
        comp_tok_cell = _fmt_pct_delta_pair(
            c.get("mean_completion_token_delta_pct"),
            c.get("median_completion_token_delta_pct"),
        )
        reas_tok_cell = _fmt_pct_delta_pair(
            c.get("mean_reasoning_token_delta_pct"),
            c.get("median_reasoning_token_delta_pct"),
        )
        lat_cell = _fmt_speedup_pair(
            c.get("latency_speedup_x"),
            c.get("median_latency_speedup_x"),
        )
        lines.append(
            f"| `{c['suite']}` | {c['engine']} ({c['variant']}) "
            f"| `{c['ref_model']}` | `{c['arm_model']}` "
            f"| {c['shared_count']} "
            f"| {c['ref_acc_pct']:.2f}% ({c['ref_passed']}/{c['shared_count']}) "
            f"| {c['arm_acc_pct']:.2f}% ({c['arm_passed']}/{c['shared_count']}) "
            f"| {c['delta_pp']:+.2f} pp "
            f"| {comp_tok_cell} "
            f"| {reas_tok_cell} "
            f"| {lat_cell} |"
        )
    return lines


def _render_agentx_table(results: list[dict]) -> list[str]:
    lines = [
        "| Engine | Mode | TTFT p50 / p90 (ms) | ITL p50 / p90 (ms) | Per-User (tok/s) | Output (tok/s) | Cache Hit | Requests (Err) | Dataset | Duration / Conc | Valid |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for row in results:
        m = row.get("metrics") or {}
        if not any(k.startswith("agentx_") for k in m):
            continue
        dataset = str(m.get("agentx_dataset") or "—")
        dur = m.get("agentx_duration_s")
        conc = m.get("agentx_concurrency")
        dur_conc = f"{dur}s / c={conc}" if dur is not None and conc is not None else "—"
        reqs = m.get("agentx_requests")
        errs = m.get("agentx_error_requests", 0)
        req_cell = f"{reqs} ({errs})" if reqs is not None else "—"
        ttft_p50 = m.get("agentx_ttft_p50_ms")
        ttft_p90 = m.get("agentx_ttft_p90_ms")
        ttft_cell = (
            f"{ttft_p50:.1f} / {ttft_p90:.1f}"
            if ttft_p50 is not None and ttft_p90 is not None
            else _fmt(ttft_p50)
        )
        itl_p50 = m.get("agentx_itl_p50_ms")
        itl_p90 = m.get("agentx_itl_p90_ms")
        itl_cell = (
            f"{itl_p50:.2f} / {itl_p90:.2f}"
            if itl_p50 is not None and itl_p90 is not None
            else _fmt(itl_p50)
        )
        cache_pct = m.get("agentx_cache_hit_pct")
        cache_hit = f"{float(cache_pct):.1f}%" if cache_pct is not None else "—"
        valid = "yes" if m.get("agentx_submission_valid") else "probe (<900s)"
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} "
            f"| {ttft_cell} | {itl_cell} "
            f"| {_fmt(m.get('agentx_per_user_tok_s'))} "
            f"| {_fmt(m.get('agentx_output_tok_s'))} "
            f"| {cache_hit} | {req_cell} "
            f"| `{dataset}` | {dur_conc} | {valid} |"
        )
    return lines


def _render_alignment_table(results: list[dict]) -> list[str]:
    has_policy = any(
        isinstance(row.get("alignment"), dict) and row["alignment"].get("decoding_policy")
        for row in results
    )
    if has_policy:
        lines = [
            "| Engine | Mode | Config Basis | Decoding Policy | KV / State / Act | ANE | Prefix Cache | Concurrency | Key Server Flags |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    else:
        lines = [
            "| Engine | Mode | Config Basis | KV / State / Act | ANE | Prefix Cache | Concurrency | Key Server Flags |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    for row in results:
        align = row.get("alignment")
        if not isinstance(align, dict):
            continue
        kv = align.get("kv_format", "—")
        st = align.get("state_format", "—")
        act = align.get("activation_format", "—")
        flags = align.get("flags", "—")
        policy_col = f" {align.get('decoding_policy', '—')} |" if has_policy else ""
        lines.append(
            f"| {_row_label(row)} | {_row_mode(row)} | {align.get('config_basis', '—')} |"
            f"{policy_col}"
            f" `{kv}` / `{st}` / `{act}` | {align.get('ane', '—')} "
            f"| {align.get('prefix_cache', '—')} | {align.get('concurrency', '—')} "
            f"| `{flags}` |"
        )
    return lines


def render_markdown(
    model_name: str,
    host_info: dict,
    results: list[dict],
    prefill_lengths: tuple[int, ...],
    concurrency: int | tuple[int, ...],
) -> str:
    """Render a clean cross-engine Markdown summary table for a single model."""

    lines = [
        f"# Genie Cross-Engine Benchmark — {model_name}",
        "",
        f"- **Host**: {host_info.get('chip', 'unknown')} ({host_info.get('memory_gib', 0)} GiB RAM, {host_info.get('os', 'unknown')})",
        f"- **Generated (UTC)**: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
    ]
    if _has_generative_metrics(results) or (not _has_decision_metrics(results) and not _has_asr_metrics(results)):
        lines.extend(_render_model_table(results, prefill_lengths, concurrency))
        has_spec_rows = any(
            r.get("dflash2") or r.get("variant") not in (None, "baseline") or r.get("skip_reason")
            for r in results
        )
        if has_spec_rows:
            comparisons = compute_dflash2_comparisons(results)
            lines.extend([
                "",
                "## DFlash2 Speculative Decoding Comparison",
                "",
            ])
            lines.extend(_render_dflash2_summary_table(comparisons, include_model_col=False))

    if _has_multiturn_metrics(results):
        lines.extend([
            "",
            "## Multi-Turn Prefix Similarity",
            "",
        ])
        lines.extend(_render_multiturn_table(results))

    if _has_vision_metrics(results):
        lines.extend([
            "",
            "## Multimodal Vision Benchmark",
            "",
        ])
        lines.extend(_render_vision_table(results, concurrency))

    if _has_agentx_metrics(results):
        lines.extend([
            "",
            "## AgentX Long-Horizon Coding Replay",
            "",
        ])
        lines.extend(_render_agentx_table(results))

    if _has_eval_metrics(results):
        lines.extend([
            "",
            "## Dataset Evaluation Results",
            "",
        ])
        lines.extend(_render_eval_table(results, include_model_col=False))
        paired = compute_eval_paired_comparisons(results)
        if paired:
            lines.extend([
                "",
                "## Paired Intersection Accuracy",
                "",
            ])
            lines.extend(_render_eval_paired_table(paired))

    if _has_eval_ppl_metrics(results):
        lines.extend([
            "",
            "## Perplexity Evaluation (`genie eval-ppl`)",
            "",
        ])
        lines.extend(_render_eval_ppl_table(results))

    if _has_typed_decisions_metrics(results):
        lines.extend(["", "## Typed Decisions Evaluation", ""])
        lines.extend(_render_typed_decisions_table(results))
        wf_lines = _render_typed_decisions_workflow_table(results)
        if wf_lines:
            lines.extend(["", "### Typed Decisions Per-Workflow Breakdown", ""])
            lines.extend(wf_lines)

    if _has_safeagents_judge_metrics(results):
        lines.extend(["", "## SafeAgents Judge Evaluation", ""])
        lines.extend(_render_safeagents_judge_table(results))

    if _has_workflow_evals_metrics(results):
        lines.extend(["", "## WorkflowEvals Evaluation", ""])
        lines.extend(_render_workflow_evals_table(results))
        wf_eval_lines = _render_workflow_evals_breakdown_table(results)
        if wf_eval_lines:
            lines.extend(["", "### WorkflowEvals Per-Workflow Breakdown", ""])
            lines.extend(wf_eval_lines)

    if _has_decision_metrics(results):
        dec_paired = compute_decision_paired_comparisons(results)
        if dec_paired:
            lines.extend(["", "## Paired Decision Calibration Deltas", ""])
            lines.extend(_render_decision_paired_table(dec_paired))

    if _has_systemone_perf_metrics(results):
        lines.extend(["", "## SystemOne Performance", ""])
        lines.extend(_render_systemone_perf_table(results))
        lines.extend(_render_systemone_extended_tables(results))

    if _has_asr_eval_metrics(results):
        lines.extend(["", "## ASR Evaluation", ""])
        lines.extend(_render_asr_eval_table(results))

    if _has_asr_perf_metrics(results):
        lines.extend(["", "## ASR Performance", ""])
        lines.extend(_render_asr_perf_table(results))

    if _has_alignment_metadata(results):
        lines.extend([
            "",
            "## Arm Alignment & Launch Parameters",
            "",
        ])
        lines.extend(_render_alignment_table(results))

    lines.append("")
    return "\n".join(lines)


def render_multi_model_markdown(
    models: tuple[ModelSpec, ...] | list[ModelSpec],
    host_info: dict,
    results: list[dict],
    prefill_lengths: tuple[int, ...],
    concurrency: int | tuple[int, ...],
) -> str:
    """Render a multi-model benchmark report with a Cross-Model DFlash2 Summary table."""

    model_list = tuple(models)
    model_names = ", ".join(f"{m.display_name} (`{m.key}`)" for m in model_list)
    comparisons = compute_dflash2_comparisons(results)

    lines = [
        "# Genie Cross-Engine & Multi-Model DFlash2 Benchmark",
        "",
        f"- **Host**: {host_info.get('chip', 'unknown')} ({host_info.get('memory_gib', 0)} GiB RAM, {host_info.get('os', 'unknown')})",
        f"- **Models**: {model_names}",
        f"- **Generated (UTC)**: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
        "## Cross-Model DFlash2 Summary",
        "",
    ]
    lines.extend(_render_dflash2_summary_table(comparisons, include_model_col=True))

    for model in model_list:
        model_rows = [r for r in results if r.get("model") == model.key]
        lines.extend([
            "",
            f"## {model.display_name} (`{model.key}`)",
            "",
        ])
        if _has_generative_metrics(model_rows) or (not _has_decision_metrics(model_rows) and not _has_asr_metrics(model_rows)):
            lines.extend(_render_model_table(model_rows, prefill_lengths, concurrency))
        if _has_asr_eval_metrics(model_rows):
            lines.extend(["", f"### {model.display_name} (`{model.key}`) — ASR Evaluation", ""])
            lines.extend(_render_asr_eval_table(model_rows))
        if _has_asr_perf_metrics(model_rows):
            lines.extend(["", f"### {model.display_name} (`{model.key}`) — ASR Performance", ""])
            lines.extend(_render_asr_perf_table(model_rows))
        if _has_typed_decisions_metrics(model_rows):
            lines.extend(["", f"### {model.display_name} (`{model.key}`) — Typed Decisions Evaluation", ""])
            lines.extend(_render_typed_decisions_table(model_rows))
        if _has_safeagents_judge_metrics(model_rows):
            lines.extend(["", f"### {model.display_name} (`{model.key}`) — SafeAgents Judge Evaluation", ""])
            lines.extend(_render_safeagents_judge_table(model_rows))
        if _has_workflow_evals_metrics(model_rows):
            lines.extend(["", f"### {model.display_name} (`{model.key}`) — WorkflowEvals Evaluation", ""])
            lines.extend(_render_workflow_evals_table(model_rows))
        if _has_systemone_perf_metrics(model_rows):
            lines.extend(["", f"### {model.display_name} (`{model.key}`) — SystemOne Performance", ""])
            lines.extend(_render_systemone_perf_table(model_rows))
            lines.extend(_render_systemone_extended_tables(model_rows))
        if _has_multiturn_metrics(model_rows):
            lines.extend([
                "",
                f"### {model.display_name} (`{model.key}`) — Multi-Turn Prefix Similarity",
                "",
            ])
            lines.extend(_render_multiturn_table(model_rows))
        if _has_vision_metrics(model_rows):
            lines.extend([
                "",
                f"### {model.display_name} (`{model.key}`) — Multimodal Vision Benchmark",
                "",
            ])
            lines.extend(_render_vision_table(model_rows, concurrency))
        if _has_agentx_metrics(model_rows):
            lines.extend([
                "",
                f"### {model.display_name} (`{model.key}`) — AgentX Long-Horizon Coding Replay",
                "",
            ])
            lines.extend(_render_agentx_table(model_rows))
        if _has_eval_metrics(model_rows):
            lines.extend([
                "",
                f"### {model.display_name} (`{model.key}`) — Dataset Evaluation Results",
                "",
            ])
            lines.extend(_render_eval_table(model_rows, include_model_col=False))
        if _has_alignment_metadata(model_rows):
            lines.extend([
                "",
                f"### {model.display_name} (`{model.key}`) — Arm Alignment & Launch Parameters",
                "",
            ])
            lines.extend(_render_alignment_table(model_rows))

    if _has_eval_metrics(results):
        paired_all = compute_eval_paired_comparisons(results)
        if paired_all:
            lines.extend([
                "",
                "## Paired Intersection Accuracy",
                "",
            ])
            lines.extend(_render_eval_paired_table(paired_all))
        cross_paired_all = compute_eval_cross_model_paired_comparisons(results)
        if cross_paired_all:
            lines.extend([
                "",
                "## Cross-Model Paired Evaluation Comparison",
                "",
            ])
            lines.extend(_render_eval_cross_model_paired_table(cross_paired_all))

    if _has_workflow_evals_metrics(results):
        lines.extend(["", "## WorkflowEvals Evaluation", ""])
        lines.extend(_render_workflow_evals_table(results))
        wf_eval_lines = _render_workflow_evals_breakdown_table(results)
        if wf_eval_lines:
            lines.extend(["", "### WorkflowEvals Per-Workflow Breakdown", ""])
            lines.extend(wf_eval_lines)

    if _has_decision_metrics(results):
        dec_paired_all = compute_decision_paired_comparisons(results)
        if dec_paired_all:
            lines.extend(["", "## Paired Decision Calibration Deltas", ""])
            lines.extend(_render_decision_paired_table(dec_paired_all))

    lines.append("")
    return "\n".join(lines)


def write_outputs(
    out_dir: Path,
    model_name: str,
    host_info: dict,
    results: list[dict],
    prefill_lengths: tuple[int, ...],
    concurrency: int | tuple[int, ...],
    models: tuple[ModelSpec, ...] | list[ModelSpec] | None = None,
) -> tuple[Path, Path]:
    """Persist results.json and summary.md into `out_dir`."""

    out_dir.mkdir(parents=True, exist_ok=True)
    model_list = tuple(models) if models else ()
    if len(model_list) > 1:
        summary_md = render_multi_model_markdown(
            model_list, host_info, results, prefill_lengths, concurrency
        )
    else:
        summary_md = render_markdown(model_name, host_info, results, prefill_lengths, concurrency)

    md_path = out_dir / "summary.md"
    json_path = out_dir / "results.json"

    md_path.write_text(summary_md, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "models": [m.key for m in model_list] if model_list else [model_name],
                "host": host_info,
                "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "dflash2_comparisons": compute_dflash2_comparisons(results),
                "eval_paired_comparisons": compute_eval_paired_comparisons(results),
                "eval_cross_model_paired_comparisons": compute_eval_cross_model_paired_comparisons(results),
                "decision_paired_comparisons": compute_decision_paired_comparisons(results),
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return md_path, json_path
