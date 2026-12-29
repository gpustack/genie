"""ASR (`POST /v1/audio/transcriptions`, `POST /v1/audio/alignments`) evaluation and perf suites.

Pure Python standard library implementation (uses optional `pyarrow.parquet.ParquetFile`
when installed, otherwise seek-based pure-stdlib row-group streaming from `parquet_stdlib`).

Implements:
- `asr-samples`: official `CohereLabs/cohere-transcribe-2.0` `tests/samples.json` +
  `tests/audio/*.wav` (28 clips across 14 languages), scoring WER/CER, 10 ms & 80 ms
  word-timestamp boundary F1 / error, and standalone forced alignment.
- `open-asr`: pinned `hf-audio/esb-datasets-test-only-sorted`
  (`de79e57adf9983993bcc72586d7313460825f5eb`) public subsets using streaming row-group
  Parquet iteration stratified across shards (no full 348 MB shard load, no shard-0 bias).
- `fleurs`: pinned `google/fleurs` (`70bb2e84b976b7e960aa89f1c648e09c59f894dd`) with
  explicit 14-language locale-to-ISO-639-1 mapping, scoring WER (CER for `zh`/`ja`/`ko`).
- `asr-silence`: deterministic digital-silence (0.0 PCM) and `-60 dBFS` noise WAV clips
  checking non-speech hallucination rate (`<= 1.0%`).
- `asr-perf`: short-form (5-15 s) and long-form (> 60 s) latency and RTFx for JSON
  transcription, 10 ms & 80 ms word timestamps, standalone forced alignment, concurrent
  throughput (`c = 1, 4, 8`), and Peak RSS.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import http.client
import io
import json
import math
import os
from pathlib import Path
import random
import resource
import socket
import statistics
import struct
import sys
import threading
import time
from typing import Any, Callable, Iterator
import unicodedata
import urllib.request
import uuid
import wave

from .config import BenchConfig, BenchPaths
from .parquet_stdlib import (
    ParquetFileMeta,
    ParquetRowGroupMeta,
    read_parquet_metadata,
    read_parquet_row_group,
)


# ---------------------------------------------------------------------------
# Pinned official ASR dataset manifests and constants
# ---------------------------------------------------------------------------

ASR_SAMPLES_REPO = "CohereLabs/cohere-transcribe-2.0"
ASR_SAMPLES_COMMIT = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
ASR_SAMPLES_NANO_REPO = "CohereLabs/cohere-transcribe-2.0-nano"
ASR_SAMPLES_NANO_COMMIT = "d99838e261282b5198596c33d7a106ca66230ff0"
ASR_SAMPLES_REVISIONS: dict[str, str] = {
    ASR_SAMPLES_REPO: ASR_SAMPLES_COMMIT,
    ASR_SAMPLES_NANO_REPO: ASR_SAMPLES_NANO_COMMIT,
}
ASR_SAMPLES_MANIFEST_PATH = "tests/samples.json"

OPEN_ASR_DATASET_REPO = "hf-audio/esb-datasets-test-only-sorted"
OPEN_ASR_DATASET_COMMIT = "de79e57adf9983993bcc72586d7313460825f5eb"
OPEN_ASR_SUBSETS: tuple[str, ...] = (
    "ami",
    "earnings22",
    "gigaspeech",
    "spgispeech",
    "urgent2024",
    "voxpopuli",
)

FLEURS_DATASET_REPO = "google/fleurs"
FLEURS_DATASET_COMMIT = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"

FLEURS_LOCALE_TO_ISO: dict[str, str] = {
    "ar_eg": "ar",
    "de_de": "de",
    "el_gr": "el",
    "en_us": "en",
    "es_419": "es",
    "fr_fr": "fr",
    "it_it": "it",
    "ja_jp": "ja",
    "ko_kr": "ko",
    "nl_nl": "nl",
    "pl_pl": "pl",
    "pt_br": "pt",
    "vi_vn": "vi",
    "cmn_hans_cn": "zh",
}
ISO_TO_FLEURS_LOCALE: dict[str, str] = {iso: loc for loc, iso in FLEURS_LOCALE_TO_ISO.items()}
ASR_SUPPORTED_LANGUAGES: tuple[str, ...] = tuple(sorted(ISO_TO_FLEURS_LOCALE))
CJK_CER_LANGUAGES: frozenset[str] = frozenset({"zh", "ja", "ko"})

DEFAULT_SAMPLE_RATE = 16000
SILENCE_DURATIONS_S: tuple[float, ...] = (1.0, 5.0, 15.0, 30.0)
SILENCE_NOISE_DBFS = -60.0
SILENCE_HALLUCINATION_MAX_PCT = 1.0
PERF_SHORT_DURATIONS_S: tuple[float, ...] = (5.0, 10.0, 15.0)
PERF_LONG_DURATION_S = 65.0
PERF_CONCURRENCIES: tuple[int, ...] = (1, 4, 8)
DEFAULT_TIMESTAMP_TOLERANCES_MS: tuple[float, ...] = (20.0, 50.0)

ASR_ANTI_COLLAPSE_TOLERANCES: dict[str, dict[str, float]] = {
    "8bit-dynamic": {
        "max_wer_delta_pp": 0.15,
        "max_f1_drop_pp": 0.50,
        "max_silence_hallucination_pct": SILENCE_HALLUCINATION_MAX_PCT,
    },
    "5bit-dynamic": {
        "max_wer_delta_pp": 0.35,
        "max_f1_drop_pp": 1.00,
        "max_silence_hallucination_pct": SILENCE_HALLUCINATION_MAX_PCT,
    },
    "4bit-dynamic": {
        "max_wer_delta_pp": 0.75,
        "max_f1_drop_pp": 1.50,
        "max_silence_hallucination_pct": SILENCE_HALLUCINATION_MAX_PCT,
    },
}


@dataclass(frozen=True)
class PinnedAsrDataset:
    """Immutable commit-pinned upstream ASR dataset reference."""

    name: str
    repo_id: str
    revision: str
    subsets: tuple[str, ...] = ()
    locale_map: tuple[tuple[str, str], ...] = ()


PINNED_ASR_DATASETS: dict[str, PinnedAsrDataset] = {
    "asr-samples": PinnedAsrDataset(
        name="asr-samples",
        repo_id=ASR_SAMPLES_REPO,
        revision=ASR_SAMPLES_COMMIT,
        subsets=ASR_SUPPORTED_LANGUAGES,
    ),
    "open-asr": PinnedAsrDataset(
        name="open-asr",
        repo_id=OPEN_ASR_DATASET_REPO,
        revision=OPEN_ASR_DATASET_COMMIT,
        subsets=OPEN_ASR_SUBSETS,
    ),
    "fleurs": PinnedAsrDataset(
        name="fleurs",
        repo_id=FLEURS_DATASET_REPO,
        revision=FLEURS_DATASET_COMMIT,
        subsets=tuple(FLEURS_LOCALE_TO_ISO.keys()),
        locale_map=tuple(FLEURS_LOCALE_TO_ISO.items()),
    ),
}


def resolve_fleurs_iso(locale: str) -> str:
    """Map a pinned FLEURS locale code (e.g. `cmn_hans_cn`) to ISO-639-1 (e.g. `zh`)."""

    key = locale.strip().lower()
    if key not in FLEURS_LOCALE_TO_ISO:
        raise ValueError(
            f"unsupported FLEURS locale {locale!r}; expected one of {sorted(FLEURS_LOCALE_TO_ISO)}"
        )
    return FLEURS_LOCALE_TO_ISO[key]


def resolve_fleurs_locale(iso_code: str) -> str:
    """Map an ISO-639-1 language code (e.g. `zh`) to its pinned FLEURS locale (`cmn_hans_cn`)."""

    key = iso_code.strip().lower()
    if key not in ISO_TO_FLEURS_LOCALE:
        raise ValueError(
            f"unsupported ASR language {iso_code!r}; expected one of {sorted(ISO_TO_FLEURS_LOCALE)}"
        )
    return ISO_TO_FLEURS_LOCALE[key]


# ---------------------------------------------------------------------------
# Streaming row-group Parquet stratified sampler
# ---------------------------------------------------------------------------


def _spread_indices(total: int, count: int) -> list[int]:
    """Pick `count` evenly spaced distinct indices across `[0, total)`."""

    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    chosen: list[int] = []
    seen: set[int] = set()
    for i in range(count):
        idx = int(round(i * (total - 1) / (count - 1)))
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    if len(chosen) < count:
        for idx in range(total):
            if idx not in seen:
                chosen.append(idx)
                if len(chosen) == count:
                    break
    return sorted(chosen)


def select_stratified_row_groups(
    shard_metas: list[ParquetFileMeta] | tuple[ParquetFileMeta, ...],
    max_items: int | None = None,
    *,
    seed: int = 42,
) -> list[tuple[int, int, int]]:
    """Plan `(shard_idx, row_group_idx, row_budget)` stratified across shards and row groups.

    Shards in `hf-audio/esb-datasets-test-only-sorted` are sorted by duration descending.
    Selecting row groups evenly across *every* shard and across start/middle/end row-group
    positions guarantees long, medium, and short duration coverage without loading full
    348 MB shards or biasing to shard 0.
    """

    total_rows = sum(rg.num_rows for meta in shard_metas for rg in meta.row_groups if rg.num_rows > 0)
    if total_rows == 0:
        return []
    if max_items is None or max_items >= total_rows:
        return [
            (shard_idx, rg.index, rg.num_rows)
            for shard_idx, meta in enumerate(shard_metas)
            for rg in meta.row_groups
            if rg.num_rows > 0
        ]
    if max_items <= 0:
        return []

    non_empty_shards = [
        (si, [rg for rg in meta.row_groups if rg.num_rows > 0])
        for si, meta in enumerate(shard_metas)
        if any(rg.num_rows > 0 for rg in meta.row_groups)
    ]
    if not non_empty_shards:
        return []

    # Step 1: divide item budget evenly across shards, respecting each shard's capacity.
    shard_caps = {si: sum(rg.num_rows for rg in rgs) for si, rgs in non_empty_shards}
    shard_budgets = {si: 0 for si, _ in non_empty_shards}
    remaining = max_items
    rng = random.Random(seed)
    order = [si for si, _ in non_empty_shards]
    while remaining > 0:
        progressed = False
        open_shards = [si for si in order if shard_budgets[si] < shard_caps[si]]
        if not open_shards:
            break
        share = max(1, remaining // len(open_shards))
        for si in open_shards:
            if remaining <= 0:
                break
            give = min(share, shard_caps[si] - shard_budgets[si], remaining)
            if give > 0:
                shard_budgets[si] += give
                remaining -= give
                progressed = True
        if not progressed:
            break

    # Step 2: within each shard, spread picks across row-group positions (long/mid/short).
    plan: list[tuple[int, int, int]] = []
    for si, rgs in non_empty_shards:
        budget = shard_budgets[si]
        if budget <= 0:
            continue
        rg_count = len(rgs)
        n_groups = min(rg_count, budget)
        chosen_positions = _spread_indices(rg_count, n_groups)
        rg_budgets = {rgs[pos].index: 0 for pos in chosen_positions}
        rg_caps = {rgs[pos].index: rgs[pos].num_rows for pos in chosen_positions}
        rem_rg = budget
        while rem_rg > 0:
            open_rgs = [rgi for rgi in rg_budgets if rg_budgets[rgi] < rg_caps[rgi]]
            if not open_rgs:
                # Expand to any remaining row group in this shard if chosen groups filled up.
                for rg in rgs:
                    if rg.index not in rg_budgets and rg.num_rows > 0:
                        rg_budgets[rg.index] = 0
                        rg_caps[rg.index] = rg.num_rows
                        open_rgs.append(rg.index)
                if not open_rgs:
                    break
            step = max(1, rem_rg // len(open_rgs))
            for rgi in open_rgs:
                if rem_rg <= 0:
                    break
                give = min(step, rg_caps[rgi] - rg_budgets[rgi], rem_rg)
                rg_budgets[rgi] += give
                rem_rg -= give
        shard_entries = [(si, rgi, cnt) for rgi, cnt in sorted(rg_budgets.items()) if cnt > 0]
        plan.extend(shard_entries)

    # Rotate order deterministically so partial consumption still mixes shards.
    if len(plan) > 1:
        offset = rng.randrange(len(plan))
        plan = plan[offset:] + plan[:offset]
    return plan


def _parquet_meta_from_pyarrow_file(pf: Any) -> ParquetFileMeta:
    md = pf.metadata
    num_rgs = int(md.num_row_groups)
    rgs = tuple(
        ParquetRowGroupMeta(
            index=i,
            num_rows=int(md.row_group(i).num_rows),
            total_byte_size=int(md.row_group(i).total_byte_size),
        )
        for i in range(num_rgs)
    )
    col_names: tuple[str, ...] = ()
    schema = getattr(pf, "schema_arrow", None)
    if schema is not None and hasattr(schema, "names"):
        col_names = tuple(schema.names)
    return ParquetFileMeta(
        num_rows=int(md.num_rows),
        column_names=col_names,
        row_groups=rgs,
    )


def iter_stratified_parquet_rows(
    shard_paths: list[Path] | tuple[Path, ...],
    *,
    max_items: int | None = None,
    columns: list[str] | tuple[str, ...] | None = None,
    seed: int = 42,
    force_stdlib: bool = False,
    parquet_file_factory: Callable[[Path], Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream rows from selected row groups stratified across all Parquet shards.

    Uses `parquet_file_factory` (for tests or `pyarrow.parquet.ParquetFile`) when supplied
    or when `pyarrow` is installed, otherwise falls back to seek-based row-group reads in
    `parquet_stdlib` without ever loading an entire shard into RAM.
    """

    paths = [Path(p) for p in shard_paths]
    if not paths:
        return

    factory = parquet_file_factory
    if factory is None and not force_stdlib:
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            factory = lambda p: pq.ParquetFile(str(p))  # noqa: E731
        except ImportError:
            factory = None

    open_files: list[Any] = []
    try:
        metas: list[ParquetFileMeta] = []
        if factory is not None:
            for p in paths:
                pf = factory(p)
                open_files.append(pf)
                metas.append(_parquet_meta_from_pyarrow_file(pf))
        else:
            for p in paths:
                metas.append(read_parquet_metadata(p, force_stdlib=True))

        plan = select_stratified_row_groups(metas, max_items=max_items, seed=seed)
        col_list = list(columns) if columns is not None else None
        shard_schema_cols = [set(m.column_names) for m in metas]
        yielded = 0

        for shard_idx, rg_idx, rg_budget in plan:
            if max_items is not None and yielded >= max_items:
                break
            if factory is not None:
                schema_cols = shard_schema_cols[shard_idx]
                if col_list is not None and schema_cols:
                    rg_cols = [c for c in col_list if c in schema_cols]
                    if col_list and not rg_cols:
                        raise RuntimeError(
                            f"none of the requested columns {col_list} exist in shard "
                            f"{paths[shard_idx]} (schema: {sorted(schema_cols)})"
                        )
                else:
                    rg_cols = col_list
                table = open_files[shard_idx].read_row_group(rg_idx, columns=rg_cols)
                rows = table.to_pylist()
            else:
                rows = read_parquet_row_group(
                    paths[shard_idx],
                    rg_idx,
                    columns=col_list,
                    force_stdlib=True,
                )
            rng = random.Random(f"{seed}:{shard_idx}:{rg_idx}")
            if rg_budget < len(rows):
                picked_indices = sorted(rng.sample(range(len(rows)), rg_budget))
                selected_rows = [rows[i] for i in picked_indices]
            else:
                selected_rows = rows
            for row in selected_rows:
                if max_items is not None and yielded >= max_items:
                    return
                yielded += 1
                yield row
    finally:
        for pf in open_files:
            close_fn = getattr(pf, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Open ASR text normalization and exact Levenshtein WER/CER scoring
# ---------------------------------------------------------------------------


def normalize_asr_text(text: str, *, language: str = "en") -> str:
    """Apply Open ASR-style normalization: NFKC, casefold, drop punctuation/symbols, collapse spaces.

    Preserves combining marks and non-Latin scripts so multilingual evaluation (`ar`, `de`,
    `el`, `fr`, `vi`, `zh`, `ja`, `ko`, etc.) stays faithful. Apostrophes inside words are
    removed without splitting contractions; other punctuation/symbols become spaces.
    """

    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text).casefold()
    out: list[str] = []
    for ch in norm:
        cat = unicodedata.category(ch)
        if ch in ("'", "\u2019", "\u02bc"):
            continue
        if cat.startswith(("P", "S")):
            out.append(" ")
        elif cat.startswith("Z") or ch in ("\t", "\n", "\r"):
            out.append(" ")
        else:
            out.append(ch)
    collapsed = " ".join("".join(out).split())
    if language.strip().lower() in CJK_CER_LANGUAGES:
        return collapsed.replace(" ", "")
    return collapsed


def tokenize_for_error_rate(text: str, *, language: str = "en") -> list[str]:
    """Tokenize normalized text into characters (`zh`/`ja`/`ko`) or whitespace words."""

    norm = normalize_asr_text(text, language=language)
    if not norm:
        return []
    if language.strip().lower() in CJK_CER_LANGUAGES:
        return list(norm)
    return norm.split(" ")


def edit_distance(ref: list[str] | tuple[str, ...], hyp: list[str] | tuple[str, ...]) -> int:
    """Compute exact Levenshtein edit distance in O(min(|ref|, |hyp|)) memory."""

    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        ref, hyp = hyp, ref
        n, m = m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def score_asr_error_rate(ref_text: str, hyp_text: str, *, language: str = "en") -> dict[str, Any]:
    """Compute exact WER (or CER for `zh`/`ja`/`ko`) after Open ASR text normalization."""

    lang = language.strip().lower()
    metric = "cer" if lang in CJK_CER_LANGUAGES else "wer"
    ref_tokens = tokenize_for_error_rate(ref_text, language=lang)
    hyp_tokens = tokenize_for_error_rate(hyp_text, language=lang)
    errors = edit_distance(ref_tokens, hyp_tokens)
    ref_len = len(ref_tokens)
    if ref_len == 0:
        rate = 0.0 if errors == 0 else 1.0
    else:
        rate = errors / ref_len
    return {
        "metric": metric,
        "language": lang,
        "errors": errors,
        "ref_len": ref_len,
        "hyp_len": len(hyp_tokens),
        "rate": rate,
        "rate_pct": round(rate * 100.0, 4),
        "ref_normalized": normalize_asr_text(ref_text, language=lang),
        "hyp_normalized": normalize_asr_text(hyp_text, language=lang),
    }


def summarize_asr_error_rates(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate corpus-level WER/CER (`sum(errors) / sum(ref_len)`) and per-language stats."""

    total_errors = 0
    total_ref_len = 0
    per_lang: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("status") != "graded":
            continue
        errs = int(rec.get("errors", 0))
        rlen = int(rec.get("ref_len", 0))
        lang = str(rec.get("language") or "en")
        metric = str(rec.get("metric") or ("cer" if lang in CJK_CER_LANGUAGES else "wer"))
        total_errors += errs
        total_ref_len += rlen
        bucket = per_lang.setdefault(
            lang, {"metric": metric, "errors": 0, "ref_len": 0, "count": 0}
        )
        bucket["errors"] += errs
        bucket["ref_len"] += rlen
        bucket["count"] += 1

    corpus_rate_pct = (
        round((total_errors / total_ref_len) * 100.0, 4) if total_ref_len > 0 else 0.0
    )
    per_lang_out: dict[str, dict[str, Any]] = {}
    for lang, b in sorted(per_lang.items()):
        pct = round((b["errors"] / b["ref_len"]) * 100.0, 4) if b["ref_len"] > 0 else 0.0
        per_lang_out[lang] = {
            "metric": b["metric"],
            "count": b["count"],
            "errors": b["errors"],
            "ref_len": b["ref_len"],
            "error_rate_pct": pct,
        }
    return {
        "count": sum(b["count"] for b in per_lang.values()),
        "total_errors": total_errors,
        "total_ref_len": total_ref_len,
        "error_rate_pct": corpus_rate_pct,
        "per_language": per_lang_out,
    }


# ---------------------------------------------------------------------------
# Word-timestamp alignment and 20 ms / 50 ms boundary F1 scorer
# ---------------------------------------------------------------------------


def _normalize_word_entry(entry: dict[str, Any], language: str) -> tuple[str, float, float] | None:
    raw = str(entry.get("word") or entry.get("text") or "")
    tok = normalize_asr_text(raw, language=language)
    if not tok:
        return None
    start = float(entry.get("start", 0.0))
    end = float(entry.get("end", start))
    return tok, start, end


def align_word_timestamps(
    ref_words: list[dict[str, Any]],
    hyp_words: list[dict[str, Any]],
    *,
    language: str = "en",
) -> tuple[list[tuple[tuple[str, float, float], tuple[str, float, float]]], int, int]:
    """Align normalized hypothesis words to reference words via exact Levenshtein DP.

    Returns `(matched_pairs, total_ref_words, total_hyp_words)` where only exact token
    matches are paired (insertions, deletions, and substitutions do not misalign later words).
    """

    norm_ref = [x for w in ref_words if (x := _normalize_word_entry(w, language)) is not None]
    norm_hyp = [x for w in hyp_words if (x := _normalize_word_entry(w, language)) is not None]
    n = len(norm_ref)
    m = len(norm_hyp)
    if n == 0 or m == 0:
        return [], n, m

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        rt = norm_ref[i - 1][0]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rt == norm_hyp[j - 1][0] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    pairs: list[tuple[tuple[str, float, float], tuple[str, float, float]]] = []
    i, j = n, m
    while i > 0 and j > 0:
        rt = norm_ref[i - 1][0]
        ht = norm_hyp[j - 1][0]
        if rt == ht and dp[i][j] == dp[i - 1][j - 1]:
            pairs.append((norm_ref[i - 1], norm_hyp[j - 1]))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs, n, m


def score_word_timestamps(
    ref_words: list[dict[str, Any]],
    hyp_words: list[dict[str, Any]],
    *,
    language: str = "en",
    tolerances_ms: tuple[float, ...] = DEFAULT_TIMESTAMP_TOLERANCES_MS,
) -> dict[str, Any]:
    """Compute exact 20 ms / 50 ms boundary F1 and mean/max start/end boundary errors.

    Each word contributes two boundaries (`start`, `end`). Matched token pairs whose
    `|hyp - ref| <= tolerance_ms` count as true-positive boundary hits.
    """

    pairs, n_ref, n_hyp = align_word_timestamps(ref_words, hyp_words, language=language)
    ref_boundaries = 2 * n_ref
    hyp_boundaries = 2 * n_hyp

    start_errs_ms = [abs(h[1] - r[1]) * 1000.0 for r, h in pairs]
    end_errs_ms = [abs(h[2] - r[2]) * 1000.0 for r, h in pairs]
    all_errs_ms = start_errs_ms + end_errs_ms

    out: dict[str, Any] = {
        "ref_words": n_ref,
        "hyp_words": n_hyp,
        "matched_words": len(pairs),
        "mean_start_err_ms": round(statistics.mean(start_errs_ms), 3) if start_errs_ms else None,
        "max_start_err_ms": round(max(start_errs_ms), 3) if start_errs_ms else None,
        "mean_end_err_ms": round(statistics.mean(end_errs_ms), 3) if end_errs_ms else None,
        "max_end_err_ms": round(max(end_errs_ms), 3) if end_errs_ms else None,
        "mean_boundary_err_ms": round(statistics.mean(all_errs_ms), 3) if all_errs_ms else None,
        "max_boundary_err_ms": round(max(all_errs_ms), 3) if all_errs_ms else None,
    }

    for tol_ms in tolerances_ms:
        tol_label = f"{int(round(tol_ms))}ms"
        if ref_boundaries == 0 and hyp_boundaries == 0:
            prec = 1.0
            rec = 1.0
            f1 = 1.0
            hits = 0
        elif ref_boundaries == 0 or hyp_boundaries == 0:
            prec = 0.0
            rec = 0.0
            f1 = 0.0
            hits = 0
        else:
            hits = sum(1 for e in all_errs_ms if e <= tol_ms + 1e-9)
            prec = hits / hyp_boundaries
            rec = hits / ref_boundaries
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        out[f"hits_{tol_label}"] = hits
        out[f"precision_{tol_label}"] = round(prec, 6)
        out[f"recall_{tol_label}"] = round(rec, 6)
        out[f"f1_{tol_label}"] = round(f1, 6)
        out[f"f1_{tol_label}_pct"] = round(f1 * 100.0, 4)

    return out


def summarize_word_timestamp_scores(
    scores: list[dict[str, Any]],
    *,
    tolerances_ms: tuple[float, ...] = DEFAULT_TIMESTAMP_TOLERANCES_MS,
) -> dict[str, Any]:
    """Aggregate corpus-level boundary F1 and mean/max boundary errors across clips."""

    total_ref_b = sum(2 * int(s.get("ref_words", 0)) for s in scores)
    total_hyp_b = sum(2 * int(s.get("hyp_words", 0)) for s in scores)
    start_means = [float(s["mean_start_err_ms"]) for s in scores if s.get("mean_start_err_ms") is not None]
    start_maxs = [float(s["max_start_err_ms"]) for s in scores if s.get("max_start_err_ms") is not None]
    end_means = [float(s["mean_end_err_ms"]) for s in scores if s.get("mean_end_err_ms") is not None]
    end_maxs = [float(s["max_end_err_ms"]) for s in scores if s.get("max_end_err_ms") is not None]
    bnd_means = [float(s["mean_boundary_err_ms"]) for s in scores if s.get("mean_boundary_err_ms") is not None]
    bnd_maxs = [float(s["max_boundary_err_ms"]) for s in scores if s.get("max_boundary_err_ms") is not None]

    out: dict[str, Any] = {
        "clips": len(scores),
        "ref_words": total_ref_b // 2,
        "hyp_words": total_hyp_b // 2,
        "matched_words": sum(int(s.get("matched_words", 0)) for s in scores),
        "mean_start_err_ms": round(statistics.mean(start_means), 3) if start_means else None,
        "max_start_err_ms": round(max(start_maxs), 3) if start_maxs else None,
        "mean_end_err_ms": round(statistics.mean(end_means), 3) if end_means else None,
        "max_end_err_ms": round(max(end_maxs), 3) if end_maxs else None,
        "mean_boundary_err_ms": round(statistics.mean(bnd_means), 3) if bnd_means else None,
        "max_boundary_err_ms": round(max(bnd_maxs), 3) if bnd_maxs else None,
    }
    for tol_ms in tolerances_ms:
        tol_label = f"{int(round(tol_ms))}ms"
        total_hits = sum(int(s.get(f"hits_{tol_label}", 0)) for s in scores)
        if total_ref_b == 0 and total_hyp_b == 0:
            prec = rec = f1 = 1.0
        elif total_ref_b == 0 or total_hyp_b == 0:
            prec = rec = f1 = 0.0
        else:
            prec = total_hits / total_hyp_b
            rec = total_hits / total_ref_b
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        out[f"f1_{tol_label}_pct"] = round(f1 * 100.0, 4)
        out[f"precision_{tol_label}_pct"] = round(prec * 100.0, 4)
        out[f"recall_{tol_label}_pct"] = round(rec * 100.0, 4)
    return out


# ---------------------------------------------------------------------------
# Deterministic WAV audio generators
# ---------------------------------------------------------------------------


def make_wav_bytes(samples_i16: list[int] | bytes, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Encode mono 16-bit PCM samples as a canonical RIFF WAV byte buffer."""

    if isinstance(samples_i16, (bytes, bytearray)):
        pcm = bytes(samples_i16)
    else:
        pcm = struct.pack(f"<{len(samples_i16)}h", *samples_i16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def make_silence_wav_bytes(duration_s: float, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Generate exact 0.0 PCM digital silence WAV bytes of length `duration_s`."""

    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s!r}")
    n_samples = int(round(duration_s * sample_rate))
    return make_wav_bytes(b"\x00\x00" * n_samples, sample_rate=sample_rate)


def make_noise_wav_bytes(
    duration_s: float,
    *,
    dbfs: float = SILENCE_NOISE_DBFS,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 42,
) -> bytes:
    """Generate deterministic low-level white-noise WAV bytes scaled to `dbfs` RMS."""

    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s!r}")
    n_samples = int(round(duration_s * sample_rate))
    rng = random.Random(f"noise:{seed}:{duration_s}:{dbfs}")
    # Uniform[-1, 1] has RMS 1/sqrt(3); scale to target dBFS RMS relative to 32767.
    target_rms = 32767.0 * (10.0 ** (dbfs / 20.0))
    amp = target_rms * math.sqrt(3.0)
    samples = [
        max(-32768, min(32767, int(round(rng.uniform(-amp, amp)))))
        for _ in range(n_samples)
    ]
    return make_wav_bytes(samples, sample_rate=sample_rate)


def make_probe_speech_wav_bytes(
    duration_s: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 42,
) -> bytes:
    """Generate deterministic multi-tone modulated PCM WAV bytes for offline perf probes."""

    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s!r}")
    n_samples = int(round(duration_s * sample_rate))
    rng = random.Random(f"probe:{seed}:{duration_s}")
    f0 = 180.0 + rng.uniform(0.0, 40.0)
    two_pi = 2.0 * math.pi
    samples: list[int] = []
    for i in range(n_samples):
        t = i / sample_rate
        env = 0.5 * (1.0 + math.sin(two_pi * 2.5 * t))
        sig = (
            0.55 * math.sin(two_pi * f0 * t)
            + 0.30 * math.sin(two_pi * 2.0 * f0 * t)
            + 0.15 * math.sin(two_pi * 3.0 * f0 * t)
        )
        samples.append(int(round(12000.0 * env * sig)))
    return make_wav_bytes(samples, sample_rate=sample_rate)


def wav_duration_s(wav_bytes: bytes) -> float:
    """Parse WAV header and return exact audio duration in seconds."""

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        fr = wf.getframerate()
        return wf.getnframes() / float(fr) if fr > 0 else 0.0


def _read_server_rss_kib(sample_rss_fn: Callable[[], int] | None) -> int:
    if sample_rss_fn is not None:
        return int(sample_rss_fn())
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    return int(ru // 1024) if sys.platform == "darwin" else int(ru)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo))


# ---------------------------------------------------------------------------
# Pure-stdlib multipart/form-data HTTP client
# ---------------------------------------------------------------------------


def encode_multipart_form_data(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
    *,
    boundary: str | None = None,
) -> tuple[bytes, str]:
    """Encode `fields` and `files` as RFC 7578 `multipart/form-data`.

    Each item in `files` is `(field_name, filename, content_bytes, content_type)`.
    Returns `(body_bytes, content_type_header)`.
    """

    bnd = boundary or f"----genie-bench-{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            (
                f"--{bnd}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    for field_name, filename, payload, mime in files:
        header = (
            f"--{bnd}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("utf-8")
        parts.append(header + payload + b"\r\n")
    parts.append(f"--{bnd}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={bnd}"


def _guess_audio_mime(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".wav"):
        return "audio/wav"
    if lower.endswith(".flac"):
        return "audio/flac"
    if lower.endswith(".mp3"):
        return "audio/mpeg"
    if lower.endswith(".m4a"):
        return "audio/mp4"
    if lower.endswith(".ogg") or lower.endswith(".opus"):
        return "audio/ogg"
    return "application/octet-stream"


def _post_multipart(
    *,
    port: int,
    path: str,
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
    timeout_s: float,
    expect_json: bool = True,
) -> tuple[dict[str, Any] | str, float]:
    body, content_type = encode_multipart_form_data(fields, files)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    t0 = time.perf_counter()
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": content_type,
                "Content-Length": str(len(body)),
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        raw = resp.read()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = raw.decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status} from {path}: {text[:400]}")
        if not expect_json:
            return text, latency_ms
        decoded = json.loads(text)
        if not isinstance(decoded, dict):
            raise RuntimeError(f"expected JSON object from {path}, got {type(decoded).__name__}")
        return decoded, latency_ms
    except (OSError, socket.timeout, http.client.HTTPException) as exc:
        raise RuntimeError(f"{path} request failed: {type(exc).__name__}: {exc}") from exc
    finally:
        try:
            conn.close()
        except OSError:
            pass


def send_audio_transcription(
    *,
    port: int,
    model_id: str,
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language: str | None = None,
    response_format: str = "json",
    transcript_mode: str | None = None,
    timestamp_granularities: tuple[str, ...] | list[str] | None = None,
    timestamp_resolution: str | None = None,
    temperature: float | None = None,
    timeout_s: float = 300.0,
) -> tuple[dict[str, Any] | str, float]:
    """Send one `POST /v1/audio/transcriptions` multipart request."""

    fields: list[tuple[str, str]] = [
        ("model", model_id),
        ("response_format", response_format),
    ]
    if language is not None and language != "":
        fields.append(("language", language))
    if transcript_mode is not None:
        fields.append(("transcript_mode", transcript_mode))
    if timestamp_granularities:
        for gran in timestamp_granularities:
            fields.append(("timestamp_granularities[]", gran))
    if timestamp_resolution is not None:
        fields.append(("timestamp_resolution", timestamp_resolution))
    if temperature is not None:
        fields.append(("temperature", str(temperature)))
    expect_json = response_format in ("json", "verbose_json")
    return _post_multipart(
        port=port,
        path="/v1/audio/transcriptions",
        fields=fields,
        files=[("file", filename, audio_bytes, _guess_audio_mime(filename))],
        timeout_s=timeout_s,
        expect_json=expect_json,
    )


def send_audio_alignment(
    *,
    port: int,
    model_id: str,
    audio_bytes: bytes,
    filename: str = "audio.wav",
    text: str,
    language: str | None = None,
    timestamp_resolution: str = "10ms",
    timeout_s: float = 300.0,
) -> tuple[dict[str, Any], float]:
    """Send one `POST /v1/audio/alignments` multipart forced-alignment request."""

    fields: list[tuple[str, str]] = [
        ("model", model_id),
        ("text", text),
        ("timestamp_resolution", timestamp_resolution),
    ]
    if language is not None and language != "":
        fields.append(("language", language))
    resp, latency_ms = _post_multipart(
        port=port,
        path="/v1/audio/alignments",
        fields=fields,
        files=[("file", filename, audio_bytes, _guess_audio_mime(filename))],
        timeout_s=timeout_s,
        expect_json=True,
    )
    assert isinstance(resp, dict)
    return resp, latency_ms


def warmup_asr(port: int, model_id: str, timeout_s: float = 300.0) -> dict[str, Any]:
    """Warm up an ASR server with a deterministic 1 s silence clip."""

    wav = make_silence_wav_bytes(1.0)
    resp, _ = send_audio_transcription(
        port=port,
        model_id=model_id,
        audio_bytes=wav,
        filename="warmup.wav",
        response_format="json",
        timeout_s=timeout_s,
    )
    assert isinstance(resp, dict)
    return resp


# ---------------------------------------------------------------------------
# Paired anti-collapse comparison helper vs native BF16
# ---------------------------------------------------------------------------


def compare_asr_variant_against_bf16(
    ref_items: list[dict[str, Any]],
    arm_items: list[dict[str, Any]],
    *,
    variant: str,
    timestamp_key: str = "f1_20ms_pct",
    silence_hallucination_pct: float | None = None,
) -> dict[str, Any]:
    """Compare one quantized ASR arm against native BF16 on paired `item_id`s.

    Anti-collapse gates:
    - `8bit-dynamic`: WER/CER delta `<= +0.15 pp`, timestamp F1 drop `<= 0.50 pp`, silence `<= 1.0%`
    - `5bit-dynamic`: WER/CER delta `<= +0.35 pp`, timestamp F1 drop `<= 1.00 pp`, silence `<= 1.0%`
    - `4bit-dynamic`: WER/CER delta `<= +0.75 pp`, timestamp F1 drop `<= 1.50 pp`, silence `<= 1.0%`
    """

    if variant not in ASR_ANTI_COLLAPSE_TOLERANCES:
        raise ValueError(
            f"unknown ASR quantization variant {variant!r}; "
            f"expected one of {sorted(ASR_ANTI_COLLAPSE_TOLERANCES)}"
        )
    tol = ASR_ANTI_COLLAPSE_TOLERANCES[variant]
    ref_map = {
        str(r["item_id"]): r
        for r in ref_items
        if r.get("status") == "graded" and r.get("item_id") is not None
    }
    arm_map = {
        str(r["item_id"]): r
        for r in arm_items
        if r.get("status") == "graded" and r.get("item_id") is not None
    }
    shared_ids = sorted(set(ref_map) & set(arm_map))
    if not shared_ids:
        return {
            "variant": variant,
            "shared_count": 0,
            "passed": False,
            "violations": ["no shared graded items between BF16 reference and quantized arm"],
        }

    ref_s = summarize_asr_error_rates([ref_map[i] for i in shared_ids])
    arm_s = summarize_asr_error_rates([arm_map[i] for i in shared_ids])
    error_delta_pp = round(arm_s["error_rate_pct"] - ref_s["error_rate_pct"], 4)

    violations: list[str] = []
    if error_delta_pp > tol["max_wer_delta_pp"] + 1e-9:
        violations.append(
            f"WER/CER delta +{error_delta_pp:.4f} pp exceeds {variant} limit +{tol['max_wer_delta_pp']:.2f} pp"
        )

    ref_f1_vals = [float(ref_map[i][timestamp_key]) for i in shared_ids if ref_map[i].get(timestamp_key) is not None]
    arm_f1_vals = [float(arm_map[i][timestamp_key]) for i in shared_ids if arm_map[i].get(timestamp_key) is not None]
    ref_f1_pct: float | None = None
    arm_f1_pct: float | None = None
    f1_drop_pp: float | None = None
    if ref_f1_vals and arm_f1_vals:
        ref_f1_pct = round(statistics.mean(ref_f1_vals), 4)
        arm_f1_pct = round(statistics.mean(arm_f1_vals), 4)
        f1_drop_pp = round(ref_f1_pct - arm_f1_pct, 4)
        if f1_drop_pp > tol["max_f1_drop_pp"] + 1e-9:
            violations.append(
                f"{timestamp_key} drop {f1_drop_pp:.4f} pp exceeds {variant} limit {tol['max_f1_drop_pp']:.2f} pp"
            )

    if silence_hallucination_pct is not None and silence_hallucination_pct > tol["max_silence_hallucination_pct"] + 1e-9:
        violations.append(
            f"silence hallucination {silence_hallucination_pct:.4f}% exceeds {tol['max_silence_hallucination_pct']:.2f}%"
        )

    return {
        "variant": variant,
        "shared_count": len(shared_ids),
        "ref_error_rate_pct": ref_s["error_rate_pct"],
        "arm_error_rate_pct": arm_s["error_rate_pct"],
        "error_delta_pp": error_delta_pp,
        "ref_f1_pct": ref_f1_pct,
        "arm_f1_pct": arm_f1_pct,
        "f1_drop_pp": f1_drop_pp,
        "silence_hallucination_pct": silence_hallucination_pct,
        "tolerances": dict(tol),
        "passed": len(violations) == 0,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Dataset loading helpers (offline `--eval-dataset-dir` + pinned HF download)
# ---------------------------------------------------------------------------


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310
        tmp.write_bytes(resp.read())
    tmp.replace(dest)
    return dest


def _find_samples_json(root: Path) -> Path | None:
    for rel in (
        Path("asr-samples") / "tests" / "samples.json",
        Path("asr-samples") / "samples.json",
        Path("tests") / "samples.json",
        Path("samples.json"),
    ):
        cand = root / rel
        if cand.is_file():
            return cand
    return None


def _extract_audio_bytes_and_name(row: dict[str, Any], fallback_name: str) -> tuple[bytes, str]:
    audio = row.get("audio")
    if isinstance(audio, dict):
        raw = audio.get("bytes")
        path_val = str(audio.get("path") or fallback_name)
        if isinstance(raw, (bytes, bytearray)) and raw:
            return bytes(raw), Path(path_val).name or fallback_name
        if audio.get("path") and Path(str(audio["path"])).is_file():
            p = Path(str(audio["path"]))
            return p.read_bytes(), p.name
    elif isinstance(audio, (bytes, bytearray)) and audio:
        return bytes(audio), fallback_name
    elif isinstance(audio, str) and Path(audio).is_file():
        p = Path(audio)
        return p.read_bytes(), p.name
    raise ValueError(f"row missing readable audio bytes: keys={sorted(row)}")


def _normalize_ref_words(raw_words: Any) -> list[dict[str, Any]]:
    """Normalize word timestamps from either `[word, start, end]` lists or dicts."""

    if not isinstance(raw_words, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in raw_words:
        if isinstance(entry, dict):
            word = str(entry.get("word") or entry.get("text") or "")
            if word:
                out.append({
                    "word": word,
                    "start": float(entry.get("start", 0.0)),
                    "end": float(entry.get("end", entry.get("start", 0.0))),
                })
        elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
            word = str(entry[0] or "")
            if word:
                out.append({
                    "word": word,
                    "start": float(entry[1]),
                    "end": float(entry[2]),
                })
    return out


def _is_nano_model_hint(model_id: str | None, config: BenchConfig | None = None) -> bool:
    if model_id:
        low = model_id.lower()
        if "nano" in low:
            return True
        if "cohere-transcribe-2.0" in low or "cohere_asr" in low:
            return False
    if config is not None:
        if any("nano" in str(m).lower() for m in getattr(config, "models", ())):
            return True
        for path in getattr(config, "model_dirs", {}).values():
            if "nano" in str(path).lower():
                return True
    return False


def _resolve_samples_json_path(config: BenchConfig, model_id: str | None) -> tuple[Path, str]:
    """Resolve per-model `tests/samples.json` path and its upstream repo ID."""

    is_nano = _is_nano_model_hint(model_id, config)
    repo_id = ASR_SAMPLES_NANO_REPO if is_nano else ASR_SAMPLES_REPO
    model_subdir = "asr-samples-nano" if is_nano else "asr-samples"

    # 1. Explicit `--eval-dataset-dir` (check model-specific subdir first).
    if config.eval_dataset_dir is not None:
        if is_nano:
            for rel in (
                Path("asr-samples-nano") / "tests" / "samples.json",
                Path("asr-samples-nano") / "samples.json",
                Path("cohere-transcribe-2.0-nano") / "tests" / "samples.json",
                Path("nano") / "tests" / "samples.json",
            ):
                cand = config.eval_dataset_dir / rel
                if cand.is_file():
                    return cand, repo_id
        else:
            found = _find_samples_json(config.eval_dataset_dir)
            if found is not None:
                return found, repo_id

    # 2. Local model checkpoint directory (explicit `--model-dir` / `model_overrides`),
    #    configured `models_dir`, or `BENCH_MODELS_DIR` / `HF_HOME` environment roots.
    local_dirs: list[Path] = []
    if model_id:
        p = Path(model_id)
        if p.is_dir():
            local_dirs.append(p)
    for ov in config.model_overrides.values():
        ov_path = Path(ov)
        if ov_path.is_dir():
            local_dirs.append(ov_path)
    for local_dir in local_dirs:
        for cand in (
            local_dir / "tests" / "samples.json",
            local_dir.parent.parent / repo_id / "tests" / "samples.json",
        ):
            if cand.is_file():
                return cand, repo_id

    search_roots: list[Path] = [config.paths.models_dir]
    for env_var in ("BENCH_MODELS_DIR", "HF_HOME"):
        raw_root = os.environ.get(env_var)
        if raw_root:
            search_roots.append(Path(raw_root).expanduser())
    for base in search_roots:
        cand = base / repo_id / "tests" / "samples.json"
        if cand.is_file():
            return cand, repo_id
        hub_snapshots = base / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        if hub_snapshots.is_dir():
            for snap in sorted(hub_snapshots.iterdir(), reverse=True):
                cand = snap / "tests" / "samples.json"
                if cand.is_file():
                    return cand, repo_id

    # 2b. Fallback to generic `--eval-dataset-dir` for Nano only if no Nano manifest exists locally.
    if is_nano and config.eval_dataset_dir is not None:
        found = _find_samples_json(config.eval_dataset_dir)
        if found is not None:
            return found, repo_id

    # 3. Cached dataset directory (per-model cache dir for Nano vs 2.0).
    cache_dir = config.paths.datasets_dir / model_subdir
    found = _find_samples_json(cache_dir)
    if found is not None:
        return found, repo_id
    rev = ASR_SAMPLES_REVISIONS[repo_id]
    url = f"https://huggingface.co/{repo_id}/resolve/{rev}/{ASR_SAMPLES_MANIFEST_PATH}"
    return _download_file(url, cache_dir / ASR_SAMPLES_MANIFEST_PATH), repo_id


def load_asr_samples(config: BenchConfig, *, model_id: str | None = None) -> list[dict[str, Any]]:
    """Load official `tests/samples.json` + audio clips from local dir or cached HF repo."""

    samples_path, repo_id = _resolve_samples_json_path(config, model_id)
    raw_data = json.loads(samples_path.read_text(encoding="utf-8"))
    entries = raw_data if isinstance(raw_data, list) else raw_data.get("samples", [])
    base_dir = samples_path.parent
    repo_root = base_dir.parent if base_dir.name == "tests" else base_dir
    shared_audio_dir = config.paths.datasets_dir / "asr-samples" / "tests"
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        rel_audio = str(entry.get("audio") or entry.get("path") or entry.get("file") or "")
        if not rel_audio:
            continue
        audio_path: Path | None = None
        for cand in (
            base_dir / rel_audio,
            repo_root / rel_audio,
            base_dir / "audio" / Path(rel_audio).name,
            shared_audio_dir / rel_audio,
            shared_audio_dir / "audio" / Path(rel_audio).name,
        ):
            if cand.is_file():
                audio_path = cand
                break
        if audio_path is None:
            cache_dest = repo_root / rel_audio if rel_audio.startswith("tests/") else base_dir / rel_audio
            rev = ASR_SAMPLES_REVISIONS[repo_id]
            url = (
                f"https://huggingface.co/{repo_id}/resolve/{rev}/"
                + (rel_audio if rel_audio.startswith("tests/") else f"tests/{rel_audio.lstrip('./')}")
            )
            audio_path = _download_file(url, cache_dest)

        outputs = entry.get("outputs")
        verbatim = outputs.get("verbatim") if isinstance(outputs, dict) else None
        if not isinstance(verbatim, dict):
            verbatim = {}

        oracle_text = str(
            verbatim.get("nemo_transcript")
            or verbatim.get("transcript")
            or entry.get("nemo_transcript")
            or entry.get("transcript")
            or entry.get("text")
            or ""
        )
        gt_text = str(entry.get("reference") or "")
        ref_text = gt_text or oracle_text
        ref_words_10ms = _normalize_ref_words(
            verbatim.get("words") or entry.get("words_10ms") or entry.get("words") or []
        )
        ref_words_80ms = _normalize_ref_words(
            verbatim.get("ctc_words") or entry.get("words_80ms") or []
        )
        lang = str(entry.get("language") or entry.get("lang") or "en").lower()
        out.append({
            "item_id": str(
                entry.get("sample_id") or entry.get("id") or Path(rel_audio).stem or f"sample_{idx}"
            ),
            "language": lang,
            "audio_path": audio_path,
            "reference_text": ref_text,
            "oracle_text": oracle_text,
            "reference_words_10ms": ref_words_10ms,
            "reference_words_80ms": ref_words_80ms,
        })
    return out


# ---------------------------------------------------------------------------
# Suite runners
# ---------------------------------------------------------------------------


def run_asr_samples_suite(
    *,
    port: int,
    model_id: str,
    config: BenchConfig,
    sample_rss_fn: Callable[[], int] | None = None,
    samples_override: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run `asr-samples` (WER/CER, 10 ms / 80 ms word-timestamp F1, and forced alignment)."""

    items = (
        list(samples_override)
        if samples_override is not None
        else load_asr_samples(config, model_id=model_id)
    )
    if config.eval_max_items is not None:
        items = items[: config.eval_max_items]
    for it in items:
        if not str(it.get("reference_text") or "").strip():
            raise RuntimeError(
                f"asr-samples item '{it.get('item_id', '<unknown>')}' has empty "
                "reference_text (refusing to grade or report 0.0% WER)"
            )

    records: list[dict[str, Any]] = []
    oracle_records: list[dict[str, Any]] = []
    ts10_scores: list[dict[str, Any]] = []
    ts80_scores: list[dict[str, Any]] = []
    align_scores: list[dict[str, Any]] = []
    total_audio_s = 0.0
    total_wall_s = 0.0
    errors = 0

    for item in items:
        item_id = str(item["item_id"])
        lang = str(item.get("language") or "en").lower()
        ref_text = str(item.get("reference_text") or "")
        oracle_text = str(item.get("oracle_text") or "")
        audio_bytes = (
            bytes(item["audio_bytes"])
            if "audio_bytes" in item
            else Path(item["audio_path"]).read_bytes()
        )
        filename = str(item.get("filename") or Path(str(item.get("audio_path") or f"{item_id}.wav")).name)
        try:
            dur_s = wav_duration_s(audio_bytes) if filename.lower().endswith(".wav") else 0.0
        except Exception:
            dur_s = 0.0

        try:
            resp10, lat10_ms = send_audio_transcription(
                port=port,
                model_id=model_id,
                audio_bytes=audio_bytes,
                filename=filename,
                language=lang,
                response_format="verbose_json",
                timestamp_granularities=("word",),
                timestamp_resolution="10ms",
                timeout_s=config.request_timeout_s,
            )
            assert isinstance(resp10, dict)
            hyp_text = str(resp10.get("text") or "")
            wer_info = score_asr_error_rate(ref_text, hyp_text, language=lang)
            total_audio_s += dur_s
            total_wall_s += lat10_ms / 1000.0

            rec: dict[str, Any] = {
                "item_id": item_id,
                "status": "graded",
                "language": lang,
                "metric": wer_info["metric"],
                "errors": wer_info["errors"],
                "ref_len": wer_info["ref_len"],
                "error_rate_pct": wer_info["rate_pct"],
                "latency_10ms_ms": round(lat10_ms, 2),
                "duration_s": round(dur_s, 3),
            }

            if oracle_text.strip():
                oracle_info = score_asr_error_rate(oracle_text, hyp_text, language=lang)
                rec["oracle_errors"] = oracle_info["errors"]
                rec["oracle_ref_len"] = oracle_info["ref_len"]
                rec["oracle_error_rate_pct"] = oracle_info["rate_pct"]
                oracle_records.append({
                    "item_id": item_id,
                    "status": "graded",
                    "language": lang,
                    "metric": oracle_info["metric"],
                    "errors": oracle_info["errors"],
                    "ref_len": oracle_info["ref_len"],
                })

            ref_w10 = _normalize_ref_words(list(item.get("reference_words_10ms") or []))
            hyp_w10 = list(resp10.get("words") or [])
            if ref_w10:
                s10 = score_word_timestamps(ref_w10, hyp_w10, language=lang)
                ts10_scores.append(s10)
                rec["f1_20ms_pct"] = s10["f1_20ms_pct"]
                rec["f1_50ms_pct"] = s10["f1_50ms_pct"]
                rec["mean_boundary_err_ms"] = s10["mean_boundary_err_ms"]
                rec["max_boundary_err_ms"] = s10["max_boundary_err_ms"]

            ref_w80 = _normalize_ref_words(list(item.get("reference_words_80ms") or []))
            if ref_w80:
                resp80, lat80_ms = send_audio_transcription(
                    port=port,
                    model_id=model_id,
                    audio_bytes=audio_bytes,
                    filename=filename,
                    language=lang,
                    response_format="verbose_json",
                    timestamp_granularities=("word",),
                    timestamp_resolution="80ms",
                    timeout_s=config.request_timeout_s,
                )
                assert isinstance(resp80, dict)
                s80 = score_word_timestamps(ref_w80, list(resp80.get("words") or []), language=lang)
                ts80_scores.append(s80)
                rec["f1_80ms_20ms_pct"] = s80["f1_20ms_pct"]
                rec["f1_80ms_50ms_pct"] = s80["f1_50ms_pct"]
                rec["latency_80ms_ms"] = round(lat80_ms, 2)

            align_text = oracle_text.strip() or ref_text.strip()
            if align_text:
                align_resp, align_ms = send_audio_alignment(
                    port=port,
                    model_id=model_id,
                    audio_bytes=audio_bytes,
                    filename=filename,
                    text=align_text,
                    language=lang,
                    timestamp_resolution="10ms",
                    timeout_s=config.request_timeout_s,
                )
                rec["align_latency_ms"] = round(align_ms, 2)
                rec["align_error"] = align_resp.get("alignment_error")
                if ref_w10:
                    sa = score_word_timestamps(
                        ref_w10, list(align_resp.get("words") or []), language=lang
                    )
                    align_scores.append(sa)
                    rec["align_f1_20ms_pct"] = sa["f1_20ms_pct"]
                    rec["align_f1_50ms_pct"] = sa["f1_50ms_pct"]

            records.append(rec)
        except Exception as exc:
            errors += 1
            records.append({
                "item_id": item_id,
                "status": "error",
                "language": lang,
                "error": f"{type(exc).__name__}: {exc}",
            })
        _read_server_rss_kib(sample_rss_fn)

    summary = summarize_asr_error_rates(records)
    if summary["count"] == 0:
        raise RuntimeError(
            f"asr-samples graded 0 items (errors={errors}); refusing to report 0.0% WER"
        )
    if summary["total_ref_len"] == 0:
        raise RuntimeError(
            "asr-samples produced total_ref_len == 0 across graded items "
            "(refusing to report 0.0% WER)"
        )
    metrics: dict[str, Any] = {
        "asr_samples_count": summary["count"],
        "asr_samples_errors": errors,
        "asr_samples_error_rate_pct": summary["error_rate_pct"],
        "asr_samples_rtfx": round(total_audio_s / total_wall_s, 2) if total_wall_s > 0.0 else 0.0,
    }
    if oracle_records:
        oracle_sum = summarize_asr_error_rates(oracle_records)
        metrics["asr_samples_oracle_error_rate_pct"] = oracle_sum["error_rate_pct"]
    if ts10_scores:
        s10_sum = summarize_word_timestamp_scores(ts10_scores)
        metrics["asr_samples_10ms_f1_20ms_pct"] = s10_sum["f1_20ms_pct"]
        metrics["asr_samples_10ms_f1_50ms_pct"] = s10_sum["f1_50ms_pct"]
        metrics["asr_samples_10ms_mean_bnd_err_ms"] = s10_sum["mean_boundary_err_ms"]
        metrics["asr_samples_10ms_max_bnd_err_ms"] = s10_sum["max_boundary_err_ms"]
    if ts80_scores:
        s80_sum = summarize_word_timestamp_scores(ts80_scores)
        metrics["asr_samples_80ms_f1_20ms_pct"] = s80_sum["f1_20ms_pct"]
        metrics["asr_samples_80ms_f1_50ms_pct"] = s80_sum["f1_50ms_pct"]
    if align_scores:
        sa_sum = summarize_word_timestamp_scores(align_scores)
        metrics["asr_samples_align_f1_20ms_pct"] = sa_sum["f1_20ms_pct"]
        metrics["asr_samples_align_f1_50ms_pct"] = sa_sum["f1_50ms_pct"]
    return metrics, records


def _discover_subset_parquet_shards(root: Path, subset: str) -> list[Path]:
    for cand in (root / "open-asr" / subset, root / subset):
        if cand.is_dir():
            shards = sorted(cand.rglob("*.parquet"))
            if shards:
                return shards
    return []


def run_open_asr_suite(
    *,
    port: int,
    model_id: str,
    config: BenchConfig,
    sample_rss_fn: Callable[[], int] | None = None,
    subset_shards: dict[str, list[Path]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run pinned `open-asr` (`hf-audio/esb-datasets-test-only-sorted`) via streaming Parquet."""

    per_subset_budget: int | None = None
    if config.eval_max_items is not None:
        per_subset_budget = max(1, math.ceil(config.eval_max_items / len(OPEN_ASR_SUBSETS)))

    records: list[dict[str, Any]] = []
    subset_stats: dict[str, dict[str, Any]] = {}
    errors = 0

    for subset in OPEN_ASR_SUBSETS:
        if subset_shards is not None:
            shards = [Path(p) for p in subset_shards.get(subset, [])]
        elif config.eval_dataset_dir is not None:
            shards = _discover_subset_parquet_shards(config.eval_dataset_dir, subset)
        else:
            shards = _discover_subset_parquet_shards(config.paths.datasets_dir, subset)

        if not shards:
            subset_stats[subset] = {"status": "missing", "count": 0}
            continue

        sub_recs: list[dict[str, Any]] = []
        for idx, row in enumerate(
            iter_stratified_parquet_rows(
                shards,
                max_items=per_subset_budget,
                columns=("id", "audio", "text", "transcript"),
                seed=config.eval_seed,
            )
        ):
            item_id = f"{subset}:{row.get('id') or idx}"
            ref_text = str(row.get("text") or row.get("transcript") or "")
            if not ref_text.strip():
                raise RuntimeError(
                    f"open-asr item '{item_id}' has empty reference_text "
                    "(refusing to grade or report 0.0% WER)"
                )
            try:
                audio_bytes, filename = _extract_audio_bytes_and_name(row, f"{subset}_{idx}.wav")
                resp, lat_ms = send_audio_transcription(
                    port=port,
                    model_id=model_id,
                    audio_bytes=audio_bytes,
                    filename=filename,
                    language="en",
                    response_format="json",
                    timeout_s=config.request_timeout_s,
                )
                assert isinstance(resp, dict)
                wer_info = score_asr_error_rate(ref_text, str(resp.get("text") or ""), language="en")
                rec = {
                    "item_id": item_id,
                    "subset": subset,
                    "status": "graded",
                    "language": "en",
                    "metric": wer_info["metric"],
                    "errors": wer_info["errors"],
                    "ref_len": wer_info["ref_len"],
                    "error_rate_pct": wer_info["rate_pct"],
                    "latency_ms": round(lat_ms, 2),
                }
                sub_recs.append(rec)
                records.append(rec)
            except Exception as exc:
                errors += 1
                records.append({
                    "item_id": item_id,
                    "subset": subset,
                    "status": "error",
                    "language": "en",
                    "error": f"{type(exc).__name__}: {exc}",
                })
            _read_server_rss_kib(sample_rss_fn)
        sub_sum = summarize_asr_error_rates(sub_recs)
        subset_stats[subset] = {
            "status": "ok",
            "count": sub_sum["count"],
            "wer_pct": sub_sum["error_rate_pct"],
        }

    overall = summarize_asr_error_rates(records)
    if overall["count"] == 0:
        missing_subsets = [s for s, st in subset_stats.items() if st.get("status") == "missing"]
        raise RuntimeError(
            f"open-asr graded 0 items (errors={errors}, missing_subsets={len(missing_subsets)}/{len(OPEN_ASR_SUBSETS)}); "
            "refusing to report 0.0% WER"
        )
    if overall["total_ref_len"] == 0:
        raise RuntimeError(
            "open-asr produced total_ref_len == 0 across graded items "
            "(refusing to report 0.0% WER)"
        )
    metrics: dict[str, Any] = {
        "asr_open_asr_commit": OPEN_ASR_DATASET_COMMIT,
        "asr_open_asr_count": overall["count"],
        "asr_open_asr_errors": errors,
        "asr_open_asr_wer_pct": overall["error_rate_pct"],
        "asr_open_asr_subsets": subset_stats,
    }
    return metrics, records


def _discover_fleurs_shards(root: Path, locale: str) -> list[Path]:
    for cand in (root / "fleurs" / locale, root / locale):
        if cand.is_dir():
            shards = sorted(cand.rglob("*.parquet"))
            if shards:
                return shards
    return []


def run_fleurs_suite(
    *,
    port: int,
    model_id: str,
    config: BenchConfig,
    sample_rss_fn: Callable[[], int] | None = None,
    locale_shards: dict[str, list[Path]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run pinned 14-language `google/fleurs` evaluation (WER; CER for `zh`/`ja`/`ko`)."""

    per_lang_budget: int | None = None
    if config.eval_max_items is not None:
        per_lang_budget = max(1, math.ceil(config.eval_max_items / len(FLEURS_LOCALE_TO_ISO)))

    records: list[dict[str, Any]] = []
    errors = 0
    for locale, iso in sorted(FLEURS_LOCALE_TO_ISO.items()):
        if locale_shards is not None:
            shards = [Path(p) for p in locale_shards.get(locale, [])]
        elif config.eval_dataset_dir is not None:
            shards = _discover_fleurs_shards(config.eval_dataset_dir, locale)
        else:
            shards = _discover_fleurs_shards(config.paths.datasets_dir, locale)
        if not shards:
            continue

        for idx, row in enumerate(
            iter_stratified_parquet_rows(
                shards,
                max_items=per_lang_budget,
                columns=("id", "audio", "transcription", "raw_transcription"),
                seed=config.eval_seed,
            )
        ):
            item_id = f"{locale}:{row.get('id') or idx}"
            ref_text = str(row.get("transcription") or row.get("raw_transcription") or "")
            if not ref_text.strip():
                raise RuntimeError(
                    f"fleurs item '{item_id}' has empty reference_text "
                    "(refusing to grade or report 0.0% WER)"
                )
            try:
                audio_bytes, filename = _extract_audio_bytes_and_name(row, f"{locale}_{idx}.wav")
                resp, lat_ms = send_audio_transcription(
                    port=port,
                    model_id=model_id,
                    audio_bytes=audio_bytes,
                    filename=filename,
                    language=iso,
                    response_format="json",
                    timeout_s=config.request_timeout_s,
                )
                assert isinstance(resp, dict)
                err_info = score_asr_error_rate(ref_text, str(resp.get("text") or ""), language=iso)
                records.append({
                    "item_id": item_id,
                    "locale": locale,
                    "language": iso,
                    "status": "graded",
                    "metric": err_info["metric"],
                    "errors": err_info["errors"],
                    "ref_len": err_info["ref_len"],
                    "error_rate_pct": err_info["rate_pct"],
                    "latency_ms": round(lat_ms, 2),
                })
            except Exception as exc:
                errors += 1
                records.append({
                    "item_id": item_id,
                    "locale": locale,
                    "language": iso,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                })
            _read_server_rss_kib(sample_rss_fn)

    overall = summarize_asr_error_rates(records)
    if overall["count"] == 0:
        raise RuntimeError(
            f"fleurs graded 0 items (errors={errors}); refusing to report 0.0% WER"
        )
    if overall["total_ref_len"] == 0:
        raise RuntimeError(
            "fleurs produced total_ref_len == 0 across graded items "
            "(refusing to report 0.0% WER)"
        )
    metrics: dict[str, Any] = {
        "asr_fleurs_commit": FLEURS_DATASET_COMMIT,
        "asr_fleurs_count": overall["count"],
        "asr_fleurs_errors": errors,
        "asr_fleurs_error_rate_pct": overall["error_rate_pct"],
        "asr_fleurs_per_language": overall["per_language"],
    }
    return metrics, records


def generate_silence_probes(
    durations_s: tuple[float, ...] = SILENCE_DURATIONS_S,
    *,
    noise_dbfs: float = SILENCE_NOISE_DBFS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic digital silence (0.0 PCM) and `-60 dBFS` noise WAV probes."""

    probes: list[dict[str, Any]] = []
    for dur_s in durations_s:
        probes.append({
            "item_id": f"silence_zero_{int(dur_s)}s",
            "kind": "digital_silence",
            "duration_s": float(dur_s),
            "audio_bytes": make_silence_wav_bytes(dur_s),
        })
        probes.append({
            "item_id": f"silence_noise_{int(dur_s)}s",
            "kind": f"noise_{int(round(noise_dbfs))}dbfs",
            "duration_s": float(dur_s),
            "audio_bytes": make_noise_wav_bytes(dur_s, dbfs=noise_dbfs, seed=seed),
        })
    return probes


def run_asr_silence_suite(
    *,
    port: int,
    model_id: str,
    config: BenchConfig,
    sample_rss_fn: Callable[[], int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run `asr-silence`: measure non-speech hallucination rate (pass gate `<= 1.0%`)."""

    probes = generate_silence_probes(seed=config.eval_seed)
    records: list[dict[str, Any]] = []
    hallucinated = 0
    errors = 0

    for probe in probes:
        item_id = probe["item_id"]
        try:
            resp, lat_ms = send_audio_transcription(
                port=port,
                model_id=model_id,
                audio_bytes=probe["audio_bytes"],
                filename=f"{item_id}.wav",
                response_format="json",
                timeout_s=config.request_timeout_s,
            )
            assert isinstance(resp, dict)
            raw_text = str(resp.get("text") or "")
            norm_text = normalize_asr_text(raw_text, language="en")
            is_hallucination = bool(norm_text)
            if is_hallucination:
                hallucinated += 1
            records.append({
                "item_id": item_id,
                "kind": probe["kind"],
                "duration_s": probe["duration_s"],
                "status": "graded",
                "hallucination": is_hallucination,
                "text": raw_text,
                "latency_ms": round(lat_ms, 2),
            })
        except Exception as exc:
            errors += 1
            records.append({
                "item_id": item_id,
                "kind": probe["kind"],
                "duration_s": probe["duration_s"],
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            })
        _read_server_rss_kib(sample_rss_fn)

    graded = sum(1 for r in records if r["status"] == "graded")
    if graded == 0:
        raise RuntimeError(
            f"asr-silence graded 0 probes (errors={errors}); refusing to report 0.0% hallucination"
        )
    hallucination_pct = round((hallucinated / graded) * 100.0, 4)
    metrics: dict[str, Any] = {
        "asr_silence_count": graded,
        "asr_silence_errors": errors,
        "asr_silence_hallucinated": hallucinated,
        "asr_silence_hallucination_pct": hallucination_pct,
        "asr_silence_max_pct": SILENCE_HALLUCINATION_MAX_PCT,
        "asr_silence_passed": (errors == 0 and graded > 0 and hallucination_pct <= SILENCE_HALLUCINATION_MAX_PCT),
    }
    return metrics, records


def run_asr_perf_suite(
    *,
    port: int,
    model_id: str,
    config: BenchConfig,
    sample_rss_fn: Callable[[], int] | None = None,
    sample_footprint_gib_fn: Callable[[], float | None] | None = None,
    short_durations_s: tuple[float, ...] = PERF_SHORT_DURATIONS_S,
    long_duration_s: float = PERF_LONG_DURATION_S,
    concurrencies: tuple[int, ...] = PERF_CONCURRENCIES,
    reps: int | None = None,
) -> dict[str, Any]:
    """Run `asr-perf`: short/long RTFx across json, 10 ms, 80 ms, alignment, and concurrency."""

    run_reps = max(1, int(reps if reps is not None else config.reps))
    short_clips = [(d, make_probe_speech_wav_bytes(d, seed=config.eval_seed)) for d in short_durations_s]
    long_clip = (long_duration_s, make_probe_speech_wav_bytes(long_duration_s, seed=config.eval_seed))
    peak_rss_kib = _read_server_rss_kib(sample_rss_fn)
    total_errors = 0
    total_successes = 0

    def _measure_mode(
        clips: list[tuple[float, bytes]],
        fn: Callable[[bytes, str], tuple[Any, float]],
        prefix: str,
    ) -> None:
        nonlocal peak_rss_kib, total_errors, total_successes
        lats_ms: list[float] = []
        audio_s = 0.0
        wall_s = 0.0
        for rep in range(run_reps):
            for dur_s, wav in clips:
                try:
                    _, lat_ms = fn(wav, f"{prefix}_{int(dur_s)}s_r{rep}.wav")
                    lats_ms.append(lat_ms)
                    audio_s += dur_s
                    wall_s += lat_ms / 1000.0
                    total_successes += 1
                except Exception as exc:
                    total_errors += 1
                    print(
                        f"  [asr-perf] {prefix} ({dur_s:.1f}s rep={rep}) failed: {exc}",
                        file=sys.stderr,
                    )
                peak_rss_kib = max(peak_rss_kib, _read_server_rss_kib(sample_rss_fn))
        if lats_ms:
            metrics[f"{prefix}_p50_ms"] = round(_percentile(lats_ms, 50.0), 2)
            metrics[f"{prefix}_p95_ms"] = round(_percentile(lats_ms, 95.0), 2)
            metrics[f"{prefix}_rtfx"] = round(audio_s / wall_s, 2) if wall_s > 0.0 else None
        else:
            metrics[f"{prefix}_p50_ms"] = None
            metrics[f"{prefix}_p95_ms"] = None
            metrics[f"{prefix}_rtfx"] = None

    metrics: dict[str, Any] = {}

    # 1. Transcription only (response_format=json)
    _measure_mode(
        short_clips,
        lambda b, fn: send_audio_transcription(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            response_format="json", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_short_json",
    )
    _measure_mode(
        [long_clip],
        lambda b, fn: send_audio_transcription(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            response_format="json", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_long_json",
    )

    # 2. Transcription with 10 ms word timestamps
    _measure_mode(
        short_clips,
        lambda b, fn: send_audio_transcription(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            response_format="verbose_json", timestamp_granularities=("word",),
            timestamp_resolution="10ms", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_short_10ms",
    )
    _measure_mode(
        [long_clip],
        lambda b, fn: send_audio_transcription(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            response_format="verbose_json", timestamp_granularities=("word",),
            timestamp_resolution="10ms", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_long_10ms",
    )

    # 3. Transcription with 80 ms word timestamps
    _measure_mode(
        short_clips,
        lambda b, fn: send_audio_transcription(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            response_format="verbose_json", timestamp_granularities=("word",),
            timestamp_resolution="80ms", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_short_80ms",
    )
    _measure_mode(
        [long_clip],
        lambda b, fn: send_audio_transcription(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            response_format="verbose_json", timestamp_granularities=("word",),
            timestamp_resolution="80ms", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_long_80ms",
    )

    # 4. Standalone encoder-only forced alignment (POST /v1/audio/alignments)
    align_text = "hello world benchmark alignment probe"
    _measure_mode(
        short_clips[:1],
        lambda b, fn: send_audio_alignment(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            text=align_text, timestamp_resolution="10ms", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_short_align",
    )
    _measure_mode(
        [long_clip],
        lambda b, fn: send_audio_alignment(
            port=port, model_id=model_id, audio_bytes=b, filename=fn,
            text=align_text, timestamp_resolution="10ms", timeout_s=config.request_timeout_s,
        ),
        "asr_perf_long_align",
    )

    # 5. Concurrent throughput (c = 1, 4, 8)
    conc_dur, conc_wav = short_clips[0]
    for conc in concurrencies:
        conc_lats: list[float] = []
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(
                    send_audio_transcription,
                    port=port,
                    model_id=model_id,
                    audio_bytes=conc_wav,
                    filename=f"conc_{conc}_{i}.wav",
                    response_format="json",
                    timeout_s=config.request_timeout_s,
                )
                for i in range(conc)
            ]
            for fut in futs:
                try:
                    _, lat_ms = fut.result()
                    conc_lats.append(lat_ms)
                    total_successes += 1
                except Exception as exc:
                    total_errors += 1
                    print(
                        f"  [asr-perf] asr_perf_conc_{conc} failed: {exc}",
                        file=sys.stderr,
                    )
        wall_s = max(1e-9, time.perf_counter() - t0)
        peak_rss_kib = max(peak_rss_kib, _read_server_rss_kib(sample_rss_fn))
        if conc_lats:
            metrics[f"asr_perf_conc_{conc}_rtfx"] = round((len(conc_lats) * conc_dur) / wall_s, 2)
            metrics[f"asr_perf_conc_{conc}_p50_ms"] = round(_percentile(conc_lats, 50.0), 2)
            metrics[f"asr_perf_conc_{conc}_p95_ms"] = round(_percentile(conc_lats, 95.0), 2)
        else:
            metrics[f"asr_perf_conc_{conc}_rtfx"] = None
            metrics[f"asr_perf_conc_{conc}_p50_ms"] = None
            metrics[f"asr_perf_conc_{conc}_p95_ms"] = None

    if total_successes == 0 and total_errors > 0:
        raise RuntimeError(
            f"asr-perf failed: all {total_errors} requests across every mode errored"
        )

    metrics["asr_perf_peak_rss_gib"] = round(peak_rss_kib / (1024 * 1024), 2)
    if sample_footprint_gib_fn is not None:
        fp_gib = sample_footprint_gib_fn()
        if isinstance(fp_gib, (int, float)):
            metrics["asr_perf_peak_phys_footprint_gib"] = round(float(fp_gib), 2)
    metrics["asr_perf_errors"] = total_errors
    return metrics
