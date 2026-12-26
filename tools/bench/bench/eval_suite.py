"""Generic time-bounded dataset evaluation suites (SecEval, HumanEval, MATH-500, AIME 2024).

Pure Python standard library implementation: immutable SHA-256 dataset caching,
separated reasoning vs answer SSE streaming, deterministic shuffling, OS-sandboxed
HumanEval execution, collapse counters, and deadline-bounded draining.
"""

from __future__ import annotations

import ast
import base64
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import gzip
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import pwd
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.request
import xml.etree.ElementTree as ET
import zlib

from .config import BenchConfig, BenchPaths
from .parquet_stdlib import read_parquet_bytes


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable commit-pinned dataset definition with expected SHA-256 checksum."""

    name: str
    url: str
    filename: str
    sha256: str
    fmt: str  # "json" | "jsonl" | "jsonl.gz" | "parquet"
    extra_files: tuple[tuple[str, str, str], ...] = ()


DATASET_MANIFESTS: dict[str, DatasetManifest] = {
    "seceval": DatasetManifest(
        name="seceval",
        url="https://huggingface.co/datasets/XuanwuAI/SecEval/raw/205dab7b0888a06f4b53ca7d9c7093e1326683e1/questions.json",
        filename="questions.json",
        sha256="194c3a511104be422a678675a71d44315d0c0392b040745155aeebc321e692e0",
        fmt="json",
    ),
    "humaneval": DatasetManifest(
        name="humaneval",
        url="https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
        filename="HumanEval.jsonl.gz",
        sha256="b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        fmt="jsonl.gz",
    ),
    "math500": DatasetManifest(
        name="math500",
        url="https://huggingface.co/datasets/HuggingFaceH4/MATH-500/raw/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
        filename="test.jsonl",
        sha256="35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        fmt="jsonl",
    ),
    "aime2024": DatasetManifest(
        name="aime2024",
        url="https://raw.githubusercontent.com/QwenLM/Qwen2.5-Math/a45202bd16f1ec06f433442dc1152d0074773465/evaluation/data/aime24/test.jsonl",
        filename="test.jsonl",
        sha256="af2b8bd2aa911b6333ad0df32f3ca05c7ae8ed10f1731f4372c8ae26990bf7ac",
        fmt="jsonl",
    ),
    "aime2025": DatasetManifest(
        name="aime2025",
        url="https://huggingface.co/datasets/math-ai/aime25/raw/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl",
        filename="test.jsonl",
        sha256="b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331",
        fmt="jsonl",
    ),
    "typed-decisions": DatasetManifest(
        name="typed-decisions",
        url="https://huggingface.co/datasets/LocalLLaMA/typed-decisions/resolve/56e5fa72b1313a16c0b93eeda8ee101ea765583c/all/test-00000-of-00001.parquet",
        filename="test-00000-of-00001.parquet",
        sha256="4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c",
        fmt="parquet",
    ),
    "safeagents-judge": DatasetManifest(
        name="safeagents-judge",
        url="https://huggingface.co/datasets/harness-hub/safeagents-judge-bench/resolve/c71a3e14081d683b72fd332a32e9fa253fe96a48/data/test-00000-of-00001.parquet",
        filename="test-00000-of-00001.parquet",
        sha256="bb09723e15ef951d5194306efc56440be5ec88af43cf3095ad95db221624b557",
        fmt="parquet",
    ),
    "evalsafe-invoice-processing": DatasetManifest(
        name="evalsafe-invoice-processing",
        url="https://huggingface.co/datasets/typesafeAI/evalsafe-invoice-processing/resolve/6beeb2d2acd65c086c835022f5f4d7434114cafc/data/questions.parquet",
        filename="questions.parquet",
        sha256="416db987cf173b5916c79f7f1d537d2a237e32301aeab4a6d3813bc61d1080bb",
        fmt="parquet",
    ),
    "evalsafe-customer-service": DatasetManifest(
        name="evalsafe-customer-service",
        url="https://huggingface.co/datasets/typesafeAI/evalsafe-customer-service/resolve/b1342f5a704587dbc465867c38c2694348ff86e4/data/questions.parquet",
        filename="questions.parquet",
        sha256="06fdb2f494d3254c1a11cbead5cb6743fe4f5d6827d3cec861e63d68d41a7c92",
        fmt="parquet",
    ),
    "evalsafe-security-incidents": DatasetManifest(
        name="evalsafe-security-incidents",
        url="https://huggingface.co/datasets/typesafeAI/evalsafe-security-incidents/resolve/fbe1ea5c69cf494157fd23f2002a0d9d9a418443/data/questions.parquet",
        filename="questions.parquet",
        sha256="2de7a62ca43f3f8460ffb7cd3aee5475f105e0dd5e4f6a3afe490eb500617cab",
        fmt="parquet",
    ),
    "evalsafe-agent-trace-observability": DatasetManifest(
        name="evalsafe-agent-trace-observability",
        url="https://huggingface.co/datasets/typesafeAI/evalsafe-agent-trace-observability/resolve/8635540973910a92465fe2bc53e195375aa6e1a8/data/questions.parquet",
        filename="questions.parquet",
        sha256="4faad8d1b26a0ec1921c86b0603a1df997963a7bcaa2ef5abfb2c61b3b5f8faf",
        fmt="parquet",
    ),
    "gpqa-diamond": DatasetManifest(
        name="gpqa-diamond",
        url="https://huggingface.co/datasets/fingertap/GPQA-Diamond/resolve/68be7564497676e07a77a042fdb587deb88c51c3/test/gpqa_diamond.parquet",
        filename="gpqa_diamond.parquet",
        sha256="fdd6e95117cdf87075f56bf673a5bae4680b143bc2d29b486470810122c33f39",
        fmt="parquet",
    ),
    "zebralogic": DatasetManifest(
        name="zebralogic",
        url="https://huggingface.co/datasets/WildEval/ZebraLogic/resolve/0a473f5a0054835754ed156d5a79c6ce27178bb1/grid_mode/test-00000-of-00001.parquet",
        filename="test-00000-of-00001.parquet",
        sha256="545cd5cce9c54575c7f74769b8f1250b8bb94f5745519c83b99b8db01f95924d",
        fmt="parquet",
    ),
    "livecodebench": DatasetManifest(
        name="livecodebench",
        url="https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl",
        filename="test6.jsonl",
        sha256="bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
        fmt="jsonl",
    ),
    "mmmu-pro": DatasetManifest(
        name="mmmu-pro",
        url="https://huggingface.co/datasets/MMMU/MMMU_Pro/resolve/0d7426df4ccb3d8704a992fe6850abee7c262127/standard%20%2810%20options%29/test-00000-of-00002.parquet",
        filename="test-00000-of-00002.parquet",
        sha256="1a4e66a232e89fd3f3b4cb8090ca429c046b0cd00c8171a8c38b31ad518ea957",
        fmt="parquet",
        extra_files=(
            (
                "https://huggingface.co/datasets/MMMU/MMMU_Pro/resolve/0d7426df4ccb3d8704a992fe6850abee7c262127/standard%20%2810%20options%29/test-00001-of-00002.parquet",
                "test-00001-of-00002.parquet",
                "cdb73c3bfbfc79401c354e50e8f9baf245c5520e7d035f10574452645c37c751",
            ),
        ),
    ),
}

WORKFLOW_EVALS_MANIFEST_KEYS: dict[str, str] = {
    "invoice-processing": "evalsafe-invoice-processing",
    "customer-service": "evalsafe-customer-service",
    "security-incidents": "evalsafe-security-incidents",
    "agent-trace-observability": "evalsafe-agent-trace-observability",
}


@dataclass(frozen=True)
class EvalItem:
    """Single normalized dataset evaluation item."""

    item_id: str
    suite: str
    prompt: str
    gold: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedThinking:
    """Separated reasoning trace and final post-think answer."""

    reasoning: str
    answer: str
    truncated_thinking: bool
    empty_answer: bool


def normalize_eval_reasoning_effort(effort: str | None) -> str | None:
    """Map CLI reasoning effort to OpenAI wire `reasoning_effort` (`off`/`0` -> `none`)."""

    if effort is None:
        return None
    norm = effort.strip().lower()
    if norm in ("off", "0"):
        return "none"
    return norm


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_dataset_bytes(raw: bytes, fmt: str) -> list[dict[str, Any]]:
    if fmt == "parquet":
        return read_parquet_bytes(raw)
    if fmt == "jsonl.gz":
        text = gzip.decompress(raw).decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if fmt == "jsonl":
        text = raw.decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if fmt == "json":
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, list):
            return [dict(item) for item in parsed]
        if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
            return [dict(item) for item in parsed["data"]]
        raise ValueError("expected JSON list of dataset items")
    raise ValueError(f"unsupported dataset format {fmt!r}")


def _infer_format(path: Path, default_fmt: str) -> str:
    name = path.name.lower()
    if name.endswith(".parquet"):
        return "parquet"
    if name.endswith(".jsonl.gz"):
        return "jsonl.gz"
    if name.endswith(".jsonl"):
        return "jsonl"
    if name.endswith(".json"):
        return "json"
    return default_fmt


def _build_eval_item(suite: str, idx: int, row: dict[str, Any]) -> EvalItem | None:
    if suite == "seceval":
        gold = str(row.get("answer") or "").strip()
        if not gold:
            return None
        question = str(row.get("question") or "").strip()
        choices = row.get("choices") or []
        choices_block = "\n".join(str(c) for c in choices)
        prompt = (
            "Answer the following cybersecurity multiple-choice question. "
            'Select all correct option letters (e.g. A, or AB if multiple apply) and end your response with "Answer: <LETTERS>" (letters only, no spaces).\n\n'
            f"Question: {question}\n{choices_block}"
        )
        return EvalItem(
            item_id=str(row.get("id") or f"seceval_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=gold,
        )

    if suite == "humaneval":
        raw_prompt = str(row.get("prompt") or "")
        entry_point = str(row.get("entry_point") or "")
        test_code = str(row.get("test") or "")
        prompt = (
            "Complete the following Python function. Return only valid Python code inside a ```python ... ``` block.\n\n"
            f"{raw_prompt}"
        )
        return EvalItem(
            item_id=str(row.get("task_id") or f"humaneval_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=entry_point,
            meta={
                "raw_prompt": raw_prompt,
                "entry_point": entry_point,
                "test": test_code,
            },
        )

    if suite == "math500":
        problem = str(row.get("problem") or "").strip()
        answer = str(row.get("answer") or "").strip()
        prompt = (
            "Solve the following math problem step by step. Put your final answer inside \\boxed{...}.\n\n"
            f"{problem}"
        )
        return EvalItem(
            item_id=str(row.get("unique_id") or row.get("id") or f"math500_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=answer,
        )

    if suite in ("aime2024", "aime2025"):
        problem = str(row.get("problem") or row.get("question") or "").strip()
        raw_answer = row.get("answer")
        answer = "" if raw_answer is None else str(raw_answer).strip()
        prompt = (
            "Solve the following AIME math problem step by step. "
            "The answer is an integer from 0 to 999. Put your final integer answer inside \\boxed{...}.\n\n"
            f"{problem}"
        )
        return EvalItem(
            item_id=str(row.get("id") or f"{suite}_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=answer,
        )

    if suite == "gpqa-diamond":
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip().upper()
        if not question or answer not in ("A", "B", "C", "D"):
            return None
        prompt = (
            "Answer the following multiple-choice science question step by step. "
            'Select the single correct option letter (A, B, C, or D) and put your final answer inside \\boxed{...} or end with "Answer: <LETTER>".\n\n'
            f"{question}"
        )
        return EvalItem(
            item_id=str(row.get("id") or f"gpqa-diamond_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=answer,
        )

    if suite == "zebralogic":
        puzzle = str(row.get("puzzle") or "").strip()
        solution = row.get("solution")
        if isinstance(solution, str):
            try:
                solution = json.loads(solution)
            except json.JSONDecodeError:
                return None
        if not puzzle or not isinstance(solution, dict):
            return None
        header = [str(h) for h in (solution.get("header") or [])]
        grid_rows = [[str(c) for c in r] for r in (solution.get("rows") or [])]
        if not header or not grid_rows:
            return None
        header_json = json.dumps(header)
        prompt = (
            "Solve the following logic grid puzzle step by step. "
            f'Provide the final solution table as a JSON object with keys "header" and "rows" '
            f"(using exact column headers {header_json}, with rows ordered from House 1 to House {len(grid_rows)}).\n\n"
            f"{puzzle}"
        )
        sol_norm = {"header": header, "rows": grid_rows}
        return EvalItem(
            item_id=str(row.get("id") or f"zebralogic_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=json.dumps(sol_norm),
            meta={"size": str(row.get("size") or ""), "solution": sol_norm},
        )

    if suite == "livecodebench":
        title = str(row.get("question_title") or "").strip()
        content = str(row.get("question_content") or "").strip()
        if not content:
            return None
        starter_code = str(row.get("starter_code") or "")
        meta_raw = row.get("metadata")
        meta_obj: dict[str, Any] = {}
        if isinstance(meta_raw, dict):
            meta_obj = meta_raw
        elif isinstance(meta_raw, str) and meta_raw.strip():
            try:
                parsed_meta = json.loads(meta_raw)
                if isinstance(parsed_meta, dict):
                    meta_obj = parsed_meta
            except ValueError:
                pass
        func_name = str(meta_obj.get("func_name") or "").strip()
        test_cases = _parse_livecodebench_test_cases(row.get("public_test_cases"))
        test_cases.extend(_parse_livecodebench_test_cases(row.get("private_test_cases")))
        if not test_cases:
            return None
        header_line = f"Problem: {title}\n\n" if title else ""
        starter_block = f"\n\nStarter code:\n```python\n{starter_code}\n```" if starter_code.strip() else ""
        mode_hint = (
            f"Implement `{func_name}` using the starter code."
            if func_name
            else "Write a complete Python 3 program that reads from standard input and writes to standard output."
        )
        prompt = (
            f"Solve the following competitive programming problem. {mode_hint} "
            "Return your final solution inside a ```python ... ``` code block.\n\n"
            f"{header_line}{content}{starter_block}"
        )
        return EvalItem(
            item_id=str(row.get("question_id") or f"livecodebench_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=func_name or "stdin",
            meta={
                "starter_code": starter_code,
                "func_name": func_name,
                "test_cases": test_cases,
                "difficulty": str(row.get("difficulty") or ""),
            },
        )

    if suite == "mmmu-pro":
        question = str(row.get("question") or "").strip()
        gold = str(row.get("answer") or "").strip().upper()
        if not question or len(gold) != 1 or gold not in "ABCDEFGHIJ":
            return None
        raw_options = row.get("options")
        options_list: list[str] = []
        if isinstance(raw_options, list):
            options_list = [str(o) for o in raw_options]
        elif isinstance(raw_options, str) and raw_options.strip():
            try:
                parsed_opts = json.loads(raw_options)
                if isinstance(parsed_opts, list):
                    options_list = [str(o) for o in parsed_opts]
            except ValueError:
                try:
                    parsed_opts = ast.literal_eval(raw_options)
                    if isinstance(parsed_opts, list):
                        options_list = [str(o) for o in parsed_opts]
                except (SyntaxError, ValueError):
                    pass
        option_lines = [
            f"{chr(ord('A') + i)}. {opt}"
            for i, opt in enumerate(options_list[:10])
        ]
        options_block = ("\n\nOptions:\n" + "\n".join(option_lines)) if option_lines else ""
        images = _extract_mmmu_images(row)
        prompt = (
            "Answer the following multiple-choice question step by step. "
            'Select the single correct option letter (A through J) and put your final answer inside \\boxed{...} or end with "Answer: <LETTER>".\n\n'
            f"{question}{options_block}"
        )
        return EvalItem(
            item_id=str(row.get("id") or f"mmmu-pro_{idx}"),
            suite=suite,
            prompt=prompt,
            gold=gold,
            meta={
                "images": images,
                "subject": str(row.get("subject") or ""),
            },
        )

    raise ValueError(f"unknown eval suite {suite!r}")


def _parse_livecodebench_test_cases(raw: Any) -> list[dict[str, Any]]:
    """Decode LiveCodeBench test cases strictly as JSON (never pickle)."""

    if not raw:
        return []
    parsed: Any = None
    if isinstance(raw, list):
        parsed = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except ValueError:
            # LiveCodeBench private_test_cases may be base64 + zlib compressed UTF-8 JSON.
            try:
                decompressed = zlib.decompress(base64.b64decode(text))
                parsed = json.loads(decompressed.decode("utf-8"))
            except Exception:
                return []
    if not isinstance(parsed, list):
        return []
    cases: list[dict[str, Any]] = []
    for entry in parsed:
        if isinstance(entry, dict) and "input" in entry and "output" in entry:
            cases.append(
                {
                    "input": str(entry["input"]),
                    "output": str(entry["output"]),
                    "testtype": str(entry.get("testtype") or "stdin").strip().lower(),
                }
            )
    return cases


def _sniff_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "image/png"


def _extract_mmmu_images(row: dict[str, Any]) -> list[str]:
    """Extract embedded image_1..image_7 fields into base64 data URLs."""

    urls: list[str] = []
    for idx in range(1, 8):
        val = row.get(f"image_{idx}")
        if val is None:
            continue
        raw_bytes: bytes | None = None
        if isinstance(val, (bytes, bytearray)):
            raw_bytes = bytes(val)
        elif isinstance(val, dict):
            if isinstance(val.get("bytes"), (bytes, bytearray)):
                raw_bytes = bytes(val["bytes"])
            elif isinstance(val.get("bytes_b64"), str) and val["bytes_b64"]:
                try:
                    raw_bytes = base64.b64decode(val["bytes_b64"])
                except ValueError:
                    raw_bytes = None
        elif isinstance(val, str) and val.startswith("data:image/"):
            urls.append(val)
            continue
        if raw_bytes:
            mime = _sniff_image_mime(raw_bytes)
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            urls.append(f"data:{mime};base64,{b64}")
    return urls


def _fetch_verified_dataset_file(
    suite: str,
    *,
    url: str,
    filename: str,
    sha256: str,
    paths: BenchPaths,
) -> bytes:
    """Read or download one pinned dataset file and verify its SHA-256 checksum."""

    cache_path = paths.datasets_dir / suite / filename
    if cache_path.is_file():
        raw_bytes = cache_path.read_bytes()
        actual = _sha256_bytes(raw_bytes)
        if actual != sha256:
            raise RuntimeError(
                f"cached dataset {suite!r} ({cache_path}) failed SHA-256 verification: "
                f"expected {sha256}, got {actual}"
            )
        return raw_bytes

    req = urllib.request.Request(url, headers={"User-Agent": "genie-bench/1.0"})
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        raw_bytes = resp.read()
    actual = _sha256_bytes(raw_bytes)
    if actual != sha256:
        raise RuntimeError(
            f"downloaded dataset {suite!r} from {url} failed SHA-256 verification: "
            f"expected {sha256}, got {actual}"
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}")
    tmp_path.write_bytes(raw_bytes)
    os.replace(tmp_path, cache_path)
    return raw_bytes


def _read_dataset_rows_raw(
    suite: str,
    *,
    paths: BenchPaths,
    dataset_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch/read, SHA-256 verify, and parse raw dataset rows without shuffling."""

    if suite not in DATASET_MANIFESTS:
        raise ValueError(f"unknown eval suite {suite!r}; expected one of {tuple(DATASET_MANIFESTS)}")
    spec = DATASET_MANIFESTS[suite]

    if dataset_dir is not None:
        base_dir = Path(dataset_dir).expanduser().resolve()
        suite_dir = base_dir / suite
        if spec.extra_files and suite_dir.is_dir():
            shard_names = [spec.filename] + [fn for _, fn, _ in spec.extra_files]
            present = [fn for fn in shard_names if (suite_dir / fn).is_file()]
            missing = [fn for fn in shard_names if not (suite_dir / fn).is_file()]
            if not missing:
                all_rows: list[dict[str, Any]] = []
                for fn in shard_names:
                    p = suite_dir / fn
                    all_rows.extend(_parse_dataset_bytes(p.read_bytes(), _infer_format(p, spec.fmt)))
                return all_rows
            if present:
                raise FileNotFoundError(
                    f"incomplete sharded dataset for {suite!r} under {suite_dir}: "
                    f"missing shard(s) {missing} (found {present})"
                )
        candidates = (
            base_dir / f"{suite}.parquet",
            base_dir / f"{suite}.jsonl",
            base_dir / f"{suite}.json",
            base_dir / f"{suite}.jsonl.gz",
            base_dir / suite / spec.filename,
            base_dir / spec.filename,
        )
        chosen = next((p for p in candidates if p.is_file()), None)
        if chosen is None:
            raise FileNotFoundError(
                f"no local dataset file for {suite!r} under --eval-dataset-dir={base_dir}"
            )
        raw_bytes = chosen.read_bytes()
        fmt = _infer_format(chosen, spec.fmt)
        return _parse_dataset_bytes(raw_bytes, fmt)

    shards: list[tuple[str, str, str]] = [(spec.url, spec.filename, spec.sha256)]
    shards.extend(spec.extra_files)
    verified_blobs: list[bytes] = [
        _fetch_verified_dataset_file(
            suite,
            url=url,
            filename=filename,
            sha256=sha256,
            paths=paths,
        )
        for url, filename, sha256 in shards
    ]
    all_rows = []
    for raw_bytes in verified_blobs:
        all_rows.extend(_parse_dataset_bytes(raw_bytes, spec.fmt))
    return all_rows


def load_pinned_dataset_rows(
    suite: str,
    *,
    paths: BenchPaths,
    seed: int = 42,
    max_items: int | None = None,
    dataset_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch/read, SHA-256 verify, parse, shuffle, and slice raw dataset rows."""

    rows = _read_dataset_rows_raw(suite, paths=paths, dataset_dir=dataset_dir)
    rng = random.Random(int(seed))
    rng.shuffle(rows)
    if max_items is not None:
        rows = rows[: int(max_items)]
    return rows


def load_eval_dataset(
    suite: str,
    *,
    paths: BenchPaths,
    seed: int = 42,
    max_items: int | None = None,
    dataset_dir: Path | None = None,
) -> list[EvalItem]:
    """Load, verify SHA-256 (for pinned cache/remote), and deterministically shuffle a dataset."""

    rows = _read_dataset_rows_raw(suite, paths=paths, dataset_dir=dataset_dir)
    items: list[EvalItem] = []
    for idx, row in enumerate(rows):
        item = _build_eval_item(suite, idx, row)
        if item is not None:
            items.append(item)

    rng = random.Random(int(seed))
    rng.shuffle(items)
    if max_items is not None:
        items = items[: int(max_items)]
    return items


def _split_tag_pair(
    answer: str,
    open_tag: str,
    close_tag: str,
    reasoning_parts: list[str],
) -> tuple[str, bool]:
    """Extract `<think>...</think>` or `[THINK]...[/THINK]` segments out of `answer`."""

    if open_tag not in answer and close_tag not in answer:
        return answer, False

    pos = 0
    out_parts: list[str] = []
    n = len(answer)
    has_unclosed = False
    saw_pair = False
    while pos < n:
        open_idx = answer.find(open_tag, pos)
        close_idx = answer.find(close_tag, pos)
        if open_idx == -1 and close_idx == -1:
            out_parts.append(answer[pos:])
            break
        if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
            if not saw_pair:
                # Orphan close tag before any complete pair (template prefilled open tag in prompt):
                # prior segment is thinking.
                prior = "".join(out_parts) + answer[pos:close_idx]
                if prior:
                    reasoning_parts.append(prior)
                out_parts.clear()
                saw_pair = True
            else:
                # Stray close tag after a completed pair: drop the tag without demoting prior answer.
                if close_idx > pos:
                    out_parts.append(answer[pos:close_idx])
            pos = close_idx + len(close_tag)
            continue
        if open_idx > pos:
            out_parts.append(answer[pos:open_idx])
        think_start = open_idx + len(open_tag)
        matching_close = answer.find(close_tag, think_start)
        if matching_close == -1:
            reasoning_parts.append(answer[think_start:])
            has_unclosed = True
            out_parts.clear()
            break
        reasoning_parts.append(answer[think_start:matching_close])
        saw_pair = True
        pos = matching_close + len(close_tag)
    return ("".join(out_parts) if not has_unclosed else ""), has_unclosed


def split_thinking_and_answer(
    raw_reasoning: str,
    raw_content: str,
    finish_reason: str,
) -> ParsedThinking:
    """Keep `reasoning_content` separate from `content` and split inline `<think>` / `[THINK]`."""

    reasoning_parts: list[str] = []
    if raw_reasoning:
        reasoning_parts.append(raw_reasoning)

    has_unclosed_think = False
    answer = raw_content

    # Handle leaked Muse Glimmer recipient-channel framing (`to=self`/`to=commentary`/`to=user`).
    if "<|message|>" in answer and re.search(r"(?:<\|start\|>\s*assistant\s+)?to=[A-Za-z0-9_.\-]+<\|message\|>", answer):
        seg_re = re.compile(r"(?:<\|start\|>\s*assistant\s+)?to=([A-Za-z0-9_.\-]+)<\|message\|>")
        matches = list(seg_re.finditer(answer))
        user_parts: list[str] = []
        saw_self = False
        for i, m in enumerate(matches):
            recipient = m.group(1).strip().lower()
            seg_start = m.end()
            seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(answer)
            body = answer[seg_start:seg_end]
            body = re.sub(r"(?:<\|eom\|>|<\|eot\|>|<\|end_of_text\|>)+\s*$", "", body)
            if recipient in ("self", "commentary"):
                saw_self = True
                if body:
                    reasoning_parts.append(body)
            elif recipient == "user":
                if body:
                    user_parts.append(body)
        if user_parts:
            answer = "\n".join(user_parts)
        elif saw_self:
            has_unclosed_think = True
            answer = ""

    for open_tag, close_tag in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        answer, unclosed = _split_tag_pair(answer, open_tag, close_tag, reasoning_parts)
        if unclosed:
            has_unclosed_think = True

    combined_reasoning = "\n".join(p for p in reasoning_parts if p).strip()
    ans_stripped = answer.strip()
    truncated_thinking = has_unclosed_think or (
        finish_reason == "length" and ans_stripped == "" and combined_reasoning != ""
    )
    empty_answer = (not truncated_thinking) and (ans_stripped == "")

    return ParsedThinking(
        reasoning=combined_reasoning,
        answer=answer,
        truncated_thinking=truncated_thinking,
        empty_answer=empty_answer,
    )


def detect_repetition_collapse(text: str) -> bool:
    """Detect degenerative repetition loops in O(N) time."""

    if not text:
        return False

    # 1. Line-level repetition check
    line_counts: dict[str, int] = {}
    prev_line = ""
    consec_lines = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if len(line) < 16:
            consec_lines = 0
            prev_line = ""
            continue
        if line == prev_line:
            consec_lines += 1
            if consec_lines >= 5:
                return True
        else:
            prev_line = line
            consec_lines = 1
        cnt = line_counts.get(line, 0) + 1
        if cnt >= 10:
            return True
        line_counts[line] = cnt

    # 2. Word 8-gram consecutive repetition check
    words = text.split()
    n = 8
    if len(words) >= n * 5:
        idx = 0
        limit = len(words) - n
        while idx <= limit:
            block = words[idx : idx + n]
            repeats = 1
            while idx + (repeats + 1) * n <= len(words) and words[idx + repeats * n : idx + (repeats + 1) * n] == block:
                repeats += 1
            if repeats >= 5:
                return True
            idx += repeats * n if repeats > 1 else 1

    # 3. Tail character periodicity check (catches nospace/CJK/punctuation tail loops)
    tail = text[-2048:]
    max_period = min(256, len(tail) // 5)
    for period in range(16, max_period + 1):
        unit = tail[-period:]
        if tail.endswith(unit * 5):
            return True

    return False


def detect_cjk_drift(text: str) -> bool:
    """Detect unexpected CJK character spam on English evaluation prompts."""

    if not text:
        return False
    cjk_count = 0
    for ch in text:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            cjk_count += 1
            if cjk_count >= 16:
                return True
    return False


def extract_boxed(text: str) -> str | None:
    """Extract the last balanced-brace `\\boxed{...}` (or `\\fbox{...}`) payload."""

    if not text:
        return None
    last_val: str | None = None
    for marker in ("\\boxed", "\\fbox", "\\framebox"):
        start = 0
        while True:
            idx = text.find(marker, start)
            if idx == -1:
                break
            pos = idx + len(marker)
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                start = pos
                continue
            depth = 0
            content_start = pos + 1
            end = -1
            cur = pos
            while cur < len(text):
                ch = text[cur]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = cur
                        break
                cur += 1
            if end != -1:
                last_val = text[content_start:end]
                start = end + 1
            else:
                start = pos + 1
        if last_val is not None:
            return last_val
    return None


def _replace_latex_frac(expr: str) -> str:
    """Recursively convert balanced `\\frac{a}{b}` and `\\frac ab` to `((a)/(b))`."""

    out: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        if expr.startswith("\\frac", i):
            j = i + 5
            while j < n and expr[j].isspace():
                j += 1
            args: list[str] = []
            ok = True
            for _ in range(2):
                while j < n and expr[j].isspace():
                    j += 1
                if j >= n:
                    ok = False
                    break
                if expr[j] == "{":
                    depth = 0
                    start = j + 1
                    end = -1
                    while j < n:
                        if expr[j] == "{":
                            depth += 1
                        elif expr[j] == "}":
                            depth -= 1
                            if depth == 0:
                                end = j
                                j += 1
                                break
                        j += 1
                    if end == -1:
                        ok = False
                        break
                    args.append(_replace_latex_frac(expr[start:end]))
                else:
                    args.append(expr[j])
                    j += 1
            if ok and len(args) == 2:
                out.append(f"(({args[0]})/({args[1]}))")
                i = j
                continue
        out.append(expr[i])
        i += 1
    return "".join(out)


def _strip_latex_wrapper(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "")
    for cmd in ("\\dfrac", "\\tfrac", "\\cfrac"):
        s = s.replace(cmd, "\\frac")
    for cmd in ("\\left", "\\right", "\\displaystyle", "\\textstyle", "\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad"):
        s = s.replace(cmd, "")
    for wrap in ("\\text", "\\mathrm", "\\mathbf", "\\mathit"):
        s = re.sub(re.escape(wrap) + r"\s*\{([^{}]*)\}", r"\1", s)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?", s):
        s = s.replace(",", "")
    s = s.replace("\\%", "%").replace("\\cdot", "*").replace("\\times", "*")
    s = s.strip().rstrip(".,;")
    return s


_SAFE_BINOPS: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def _eval_fraction_ast(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_fraction_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, int):
            return Fraction(node.value)
        try:
            return Fraction(Decimal(str(node.value)))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("invalid float literal") from exc
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_fraction_ast(node.operand)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_fraction_ast(node.left)
        right = _eval_fraction_ast(node.right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > 20:
                raise ValueError("unsupported exponent")
            return left ** int(right.numerator)
        fn = _SAFE_BINOPS.get(type(node.op))
        if fn is None:
            raise ValueError("unsupported op")
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("division by zero")
        return fn(left, right)
    raise ValueError(f"unsupported AST node {type(node).__name__}")


def _to_fraction(expr: str) -> Fraction | None:
    cleaned = _strip_latex_wrapper(expr)
    if not cleaned:
        return None
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    cleaned = _replace_latex_frac(cleaned)
    # Implicit multiplication like 2(3) or (2)(3) is intentionally minimal; handle simple pure expressions.
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = re.sub(r"(?<![\d.])0+(\d+)", r"\1", cleaned)
    if not cleaned or not re.fullmatch(r"[0-9+\-*/().]+", cleaned):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        return _eval_fraction_ast(tree)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def _normalize_math_string(expr: str) -> str:
    s = _strip_latex_wrapper(expr)
    s = re.sub(r"\\sqrt\s+([A-Za-z0-9])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s+([A-Za-z0-9])\s*([A-Za-z0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\s+", "", s)
    return s


def extract_math_answer(prediction: str, *, aime: bool = False) -> str:
    """Extract final math answer from post-think prediction."""

    boxed = extract_boxed(prediction)
    if boxed is not None:
        return boxed.strip()

    for pat in (
        r"####\s*(.+)$",
        r"(?i)final\s+answer(?:\s+is)?\s*[:：]\s*(.+)$",
        r"(?i)answer\s*[:：]\s*(.+)$",
    ):
        matches = re.findall(pat, prediction, flags=re.MULTILINE)
        if matches:
            return matches[-1].strip()

    lines = [ln.strip() for ln in prediction.splitlines() if ln.strip()]
    if not lines:
        return ""
    if aime:
        m = re.findall(r"\b(\d{1,3})\b", lines[-1])
        if m:
            return m[-1]
    return lines[-1]


def grade_math(prediction: str, gold: str, *, aime: bool = False) -> tuple[bool, str]:
    """Grade MATH-500 or AIME 2024 using balanced `\\boxed{...}` extraction and Fraction equivalence."""

    extracted = extract_math_answer(prediction, aime=aime)
    if not extracted:
        return False, ""

    pred_frac = _to_fraction(extracted)
    gold_frac = _to_fraction(gold)

    if aime:
        if pred_frac is not None and gold_frac is not None:
            if pred_frac.denominator == 1 and gold_frac.denominator == 1:
                p_int = int(pred_frac.numerator)
                g_int = int(gold_frac.numerator)
                if 0 <= p_int <= 999 and p_int == g_int:
                    return True, str(p_int)
        return False, extracted

    if pred_frac is not None and gold_frac is not None:
        return pred_frac == gold_frac, extracted

    return _normalize_math_string(extracted) == _normalize_math_string(gold), extracted


def _extract_mcq_letters(segment: str) -> str:
    cleaned = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mathit)\s*\{([^{}]*)\}", r"\1", segment)
    cleaned = cleaned.replace("*", "").replace("_", "").replace("`", "")
    cleaned = re.sub(r"(?i)\band\b", " ", cleaned)
    letters = re.findall(r"\b([A-E])\b|(?<![A-Za-z])([A-E])(?![A-Za-z])", cleaned)
    flat = [a or b for a, b in letters]
    if not flat:
        compact = cleaned.strip()
        if re.fullmatch(r"[A-E]+", compact):
            flat = list(compact)
    return "".join(sorted(set(flat)))


def grade_seceval(prediction: str, gold: str) -> tuple[bool, str]:
    """Grade SecEval single- or multi-letter MCQ answers."""

    gold_norm = "".join(sorted(set(ch for ch in gold.upper() if ch in "ABCDE")))
    if not gold_norm:
        return False, ""

    candidate = ""
    boxed = extract_boxed(prediction)
    if boxed is not None:
        candidate = _extract_mcq_letters(boxed)

    if not candidate:
        norm_pred = prediction.replace("*", "").replace("_", "").replace("`", "")
        ans_matches = re.findall(
            r"(?i)(?:final[ \t]+)?answer(?:[ \t]+is)?[ \t]*[:：][ \t]*([^\r\n]+)",
            norm_pred,
        )
        for match in reversed(ans_matches):
            head_m = re.match(
                r"[ \t]*[\(\[]*([A-E](?:[ \t,/]*(?:(?:and|AND|And)[ \t]+)?[A-E])*)[\)\]\.]*(?:[ \t]*(?:$|[.\-–—]))",
                match,
            )
            if head_m:
                candidate = _extract_mcq_letters(head_m.group(1))
                if candidate:
                    break

    if not candidate:
        lines = [ln.strip() for ln in prediction.splitlines() if ln.strip()]
        if lines:
            last = lines[-1].replace("*", "").replace("_", "").replace("`", "").strip()
            m = re.fullmatch(r"[\(\[]*([A-E](?:[ \t,/]*(?:(?:and|AND|And)[ \t]+)?[A-E])*)[\)\]\.]*", last)
            if m:
                candidate = _extract_mcq_letters(m.group(1))

    return bool(candidate) and candidate == gold_norm, candidate


def _extract_gpqa_letter_from_boxed(segment: str) -> str:
    cleaned = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mathit)\s*\{([^{}]*)\}", r"\1", segment)
    cleaned = cleaned.replace("*", "").replace("_", "").replace("`", "").strip()
    m = re.fullmatch(r"[\(\[]*([A-D])[\)\]]*\.?", cleaned, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m_lead = re.match(r"^[\(\[]*([A-D])(?:[.)\]:\s].*)?$", cleaned, flags=re.IGNORECASE)
    if m_lead:
        return m_lead.group(1).upper()
    return ""


def grade_gpqa_diamond(prediction: str, gold: str) -> tuple[bool, str]:
    """Extract and grade single-choice A/B/C/D GPQA-Diamond answers."""

    gold_norm = gold.strip().upper()
    if gold_norm not in ("A", "B", "C", "D"):
        return False, ""

    candidate = ""
    boxed = extract_boxed(prediction)
    if boxed is not None:
        candidate = _extract_gpqa_letter_from_boxed(boxed)

    if not candidate:
        norm_pred = prediction.replace("*", "").replace("_", "").replace("`", "")
        for pat in (
            r"(?i)(?:final[ \t]+)?answer(?:[ \t]+is)?[ \t]*[:：][ \t]*[\(\[]*([A-D])[\)\]\.]*(?:[ \t]*(?:$|[.\-–—\s]))",
            r"(?i)(?:the[ \t]+)?(?:correct|final)[ \t]+(?:answer|option|choice)[ \t]+is[ \t]*[:：]?[ \t]*[\(\[]*([A-D])[\)\]\.]*(?:[ \t]*(?:$|[.\-–—\s]))",
            r"(?i)####[ \t]*[\(\[]*([A-D])[\)\]\.]*(?:\b|$)",
        ):
            matches = re.findall(pat, norm_pred)
            if matches:
                candidate = matches[-1].upper()
                break

    if not candidate:
        lines = [ln.strip() for ln in prediction.splitlines() if ln.strip()]
        if lines:
            last = lines[-1].replace("*", "").replace("_", "").replace("`", "").strip()
            for pat in (
                r"^[\(\[]*([A-D])[\)\]]*\.?$",
                r"(?i)^(?:option|choice)[ \t]+[\(\[]*([A-D])[\)\]]*\.?$",
                r"^([A-D])\.\s+\S.*$",
            ):
                m = re.fullmatch(pat, last)
                if m:
                    candidate = m.group(1).upper()
                    break

    return bool(candidate) and candidate == gold_norm, candidate


def grade_mmmu_pro(prediction: str, gold: str) -> tuple[bool, str]:
    """Extract and grade single-choice A-J MMMU-Pro answers."""

    gold_norm = gold.strip().upper()
    if len(gold_norm) != 1 or gold_norm not in "ABCDEFGHIJ":
        return False, ""

    candidate = ""
    boxed = extract_boxed(prediction)
    if boxed is not None:
        cleaned = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mathit)\s*\{([^{}]*)\}", r"\1", boxed)
        cleaned = cleaned.replace("*", "").replace("_", "").replace("`", "").strip()
        m = re.fullmatch(r"[\(\[]*([A-J])[\)\]]*\.?", cleaned, flags=re.IGNORECASE)
        if m:
            candidate = m.group(1).upper()
        else:
            m_lead = re.match(r"^[\(\[]*([A-J])(?:[.)\]:\s].*)?$", cleaned, flags=re.IGNORECASE)
            if m_lead:
                candidate = m_lead.group(1).upper()

    if not candidate:
        norm_pred = prediction.replace("*", "").replace("_", "").replace("`", "")
        for pat in (
            r"(?i)(?:final[ \t]+)?answer(?:[ \t]+is)?[ \t]*[:：][ \t]*[\(\[]*([A-J])[\)\]\.]*(?:[ \t]*(?:$|[.\-–—\s]))",
            r"(?i)(?:the[ \t]+)?(?:correct|final)[ \t]+(?:answer|option|choice)[ \t]+is[ \t]*[:：]?[ \t]*[\(\[]*([A-J])[\)\]\.]*(?:[ \t]*(?:$|[.\-–—\s]))",
            r"(?i)####[ \t]*[\(\[]*([A-J])[\)\]\.]*(?:\b|$)",
        ):
            matches = re.findall(pat, norm_pred)
            if matches:
                candidate = matches[-1].upper()
                break

    if not candidate:
        lines = [ln.strip() for ln in prediction.splitlines() if ln.strip()]
        if lines:
            last = lines[-1].replace("*", "").replace("_", "").replace("`", "").strip()
            for pat in (
                r"^[\(\[]*([A-J])[\)\]]*\.?$",
                r"(?i)^(?:option|choice)[ \t]+[\(\[]*([A-J])[\)\]]*\.?$",
                r"^([A-J])\.\s+\S.*$",
            ):
                m = re.fullmatch(pat, last)
                if m:
                    candidate = m.group(1).upper()
                    break

    return bool(candidate) and candidate == gold_norm, candidate


@dataclass(frozen=True)
class AtemComplianceResult:
    """Validation summary for `<atem:function_calls>` XML tool-call syntax."""

    has_tool_call: bool
    well_formed: bool
    call_count: int
    unclosed_tag_count: int
    malformed_count: int
    tool_names: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def validate_atem_tool_calls(
    text: str,
    *,
    expected_tools: set[str] | None = None,
) -> AtemComplianceResult:
    """Validate Muse Glimmer `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` blocks."""

    if not text or "<atem:" not in text:
        return AtemComplianceResult(
            has_tool_call=False,
            well_formed=True,
            call_count=0,
            unclosed_tag_count=0,
            malformed_count=0,
        )

    errors: list[str] = []
    unclosed = 0
    for tag in ("function_calls", "invoke", "parameter"):
        opens = len(re.findall(rf"<atem:{tag}\b[^>]*?(?<!/)>", text))
        closes = len(re.findall(rf"</atem:{tag}\s*>", text))
        if opens != closes:
            diff = abs(opens - closes)
            unclosed += diff
            errors.append(f"unbalanced <atem:{tag}> tags (open={opens}, close={closes})")

    blocks = re.findall(r"<atem:function_calls\b[^>]*>.*?</atem:function_calls>", text, flags=re.DOTALL)
    if not blocks:
        errors.append("no complete <atem:function_calls>...</atem:function_calls> block found")
        return AtemComplianceResult(
            has_tool_call=True,
            well_formed=False,
            call_count=0,
            unclosed_tag_count=max(1, unclosed),
            malformed_count=1,
            errors=tuple(errors),
        )

    ns = "urn:atem"
    tool_names: list[str] = []
    malformed = 0
    for idx, block in enumerate(blocks):
        wrapped = f'<root xmlns:atem="{ns}">{block}</root>'
        try:
            root = ET.fromstring(wrapped)
        except ET.ParseError as exc:
            malformed += 1
            errors.append(f"block {idx} XML parse error: {exc}")
            continue
        fc = root.find(f"{{{ns}}}function_calls")
        if fc is None:
            malformed += 1
            errors.append(f"block {idx} missing <atem:function_calls> root")
            continue
        invokes = list(fc.findall(f"{{{ns}}}invoke"))
        if not invokes:
            malformed += 1
            errors.append(f"block {idx} has no <atem:invoke> elements")
            continue
        for inv in invokes:
            name = (inv.attrib.get("name") or "").strip()
            if not name:
                malformed += 1
                errors.append(f"block {idx} <atem:invoke> missing non-empty name attribute")
                continue
            tool_names.append(name)
            if expected_tools is not None and name not in expected_tools:
                malformed += 1
                errors.append(f"unexpected tool name {name!r}")
            for param in inv.findall(f"{{{ns}}}parameter"):
                pname = (param.attrib.get("name") or "").strip()
                if not pname:
                    malformed += 1
                    errors.append(f"invoke {name!r} has <atem:parameter> without name attribute")

    well_formed = (unclosed == 0) and (malformed == 0) and (len(tool_names) > 0) and (not errors)
    return AtemComplianceResult(
        has_tool_call=True,
        well_formed=well_formed,
        call_count=len(tool_names),
        unclosed_tag_count=unclosed,
        malformed_count=malformed + (1 if unclosed > 0 and malformed == 0 else 0),
        tool_names=tuple(tool_names),
        errors=tuple(errors),
    )


def summarize_atem_compliance(results: list[AtemComplianceResult]) -> dict[str, int | float]:
    """Aggregate `<atem:...>` compliance results across evaluated responses."""

    checked = [r for r in results if r.has_tool_call]
    checked_count = len(checked)
    well_formed_count = sum(1 for r in checked if r.well_formed)
    malformed_count = checked_count - well_formed_count
    unclosed_count = sum(r.unclosed_tag_count for r in checked)
    pct = round(100.0 * well_formed_count / checked_count, 2) if checked_count > 0 else 0.0
    return {
        "atem_checked_count": checked_count,
        "atem_well_formed_count": well_formed_count,
        "atem_malformed_count": malformed_count,
        "atem_unclosed_tag_count": unclosed_count,
        "atem_compliance_pct": pct,
    }


def _norm_zebra_cell(val: Any) -> str:
    return " ".join(str(val).strip().split()).lower()


def _coerce_json_grid(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, dict) and isinstance(obj.get("solution"), dict):
        obj = obj["solution"]
    if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
        raw_rows = obj["rows"]
        raw_header = obj.get("header")
        if raw_rows and all(isinstance(r, dict) for r in raw_rows):
            hdr = [str(h) for h in raw_header] if isinstance(raw_header, list) and raw_header else [
                str(k) for k in raw_rows[0].keys()
            ]
            rows = [[str(r.get(h, "")) for h in hdr] for r in raw_rows]
            return {"header": hdr, "rows": rows}
        if isinstance(raw_header, list) and all(isinstance(r, list) for r in raw_rows):
            hdr = [str(h) for h in raw_header]
            rows = [[str(c) for c in r] for r in raw_rows]
            return {"header": hdr, "rows": rows}
    return None


def _extract_last_json_grid(text: str) -> dict[str, Any] | None:
    candidates: list[str] = []
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend(blocks)
    boxed = extract_boxed(text)
    if boxed is not None:
        candidates.append(boxed)

    for cand in reversed(candidates):
        try:
            parsed = json.loads(cand.strip())
            grid = _coerce_json_grid(parsed)
            if grid is not None:
                return grid
        except ValueError:
            pass

    decoder = json.JSONDecoder()
    last_grid: dict[str, Any] | None = None
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            grid = _coerce_json_grid(obj)
            if grid is not None:
                last_grid = grid
            idx = end
        except ValueError:
            idx = pos + 1
    return last_grid


def _extract_last_markdown_grid(text: str) -> dict[str, Any] | None:
    lines = text.splitlines()
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        s = ln.strip()
        if "|" in s and (s.startswith("|") or s.count("|") >= 2):
            cur.append(s)
        else:
            if cur:
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)

    for block in reversed(blocks):
        parsed_rows: list[list[str]] = []
        for row_str in block:
            stripped = row_str.strip()
            if stripped.startswith("|"):
                stripped = stripped[1:]
            if stripped.endswith("|"):
                stripped = stripped[:-1]
            cells = [c.strip() for c in stripped.split("|")]
            if cells and all(re.fullmatch(r"[:\-\s]+", c) and "-" in c for c in cells):
                continue
            parsed_rows.append(cells)
        if len(parsed_rows) >= 2:
            hdr = parsed_rows[0]
            data = [r for r in parsed_rows[1:] if len(r) == len(hdr)]
            if data:
                return {"header": hdr, "rows": data}
    return None


def extract_zebralogic_grid(prediction: str) -> dict[str, Any] | None:
    """Extract the final JSON or Markdown solution grid from a ZebraLogic response."""

    if not prediction:
        return None
    json_grid = _extract_last_json_grid(prediction)
    if json_grid is not None:
        return json_grid
    return _extract_last_markdown_grid(prediction)


def grade_zebralogic_detailed(prediction: str, gold: str | dict[str, Any]) -> dict[str, Any]:
    """Grade ZebraLogic grid at both cell level and puzzle-level exact match."""

    gold_obj = json.loads(gold) if isinstance(gold, str) else gold
    gold_header = [str(h) for h in gold_obj["header"]]
    gold_rows = [[str(c) for c in r] for r in gold_obj["rows"]]
    total_cells = sum(len(r) for r in gold_rows)

    pred_grid = extract_zebralogic_grid(prediction)
    if pred_grid is None:
        return {
            "passed": False,
            "extracted": "",
            "matched_cells": 0,
            "total_cells": total_cells,
            "cell_accuracy": 0.0,
        }

    pred_header = pred_grid["header"]
    pred_rows = pred_grid["rows"]
    gold_norm_hdr = [_norm_zebra_cell(h) for h in gold_header]
    pred_norm_hdr = [_norm_zebra_cell(h) for h in pred_header]

    header_ok = len(pred_norm_hdr) == len(gold_norm_hdr) and sorted(pred_norm_hdr) == sorted(gold_norm_hdr)
    col_map: list[int | None] = [
        pred_norm_hdr.index(gh) if gh in pred_norm_hdr else None
        for gh in gold_norm_hdr
    ]

    matched_cells = 0
    for ri in range(min(len(gold_rows), len(pred_rows))):
        prow = pred_rows[ri]
        grow = gold_rows[ri]
        for gi, gval in enumerate(grow):
            pi = col_map[gi]
            if pi is not None and pi < len(prow):
                if _norm_zebra_cell(prow[pi]) == _norm_zebra_cell(gval):
                    matched_cells += 1

    passed = (
        header_ok
        and len(pred_rows) == len(gold_rows)
        and total_cells > 0
        and matched_cells == total_cells
    )
    cell_accuracy = round(matched_cells / total_cells, 6) if total_cells > 0 else 0.0
    return {
        "passed": passed,
        "extracted": json.dumps(pred_grid),
        "matched_cells": matched_cells,
        "total_cells": total_cells,
        "cell_accuracy": cell_accuracy,
    }


def grade_zebralogic(prediction: str, gold: str | dict[str, Any]) -> tuple[bool, str]:
    """Grade ZebraLogic puzzle-level exact match against gold solution grid."""

    res = grade_zebralogic_detailed(prediction, gold)
    return bool(res["passed"]), str(res["extracted"])


def extract_humaneval_code(prediction: str, prompt: str, entry_point: str) -> str:
    """Extract executable Python source combining HumanEval prompt and candidate code."""

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", prediction, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the block defining entry_point, else the last fenced block.
        chosen = next((b for b in reversed(blocks) if f"def {entry_point}" in b), blocks[-1])
    else:
        chosen = prediction

    chosen = chosen.strip("\n")
    def_marker = f"def {entry_point}("
    if def_marker in chosen or re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", chosen):
        # Keep helper imports/functions preceding `def <entry_point>` in prompt.
        m = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, flags=re.MULTILINE)
        prefix = prompt[: m.start()].rstrip() if m else ""
        return f"{prefix}\n\n{chosen}" if prefix else chosen

    # Body-only completion: ensure 4-space indentation if unindented.
    lines = chosen.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        chosen = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
    return f"{prompt.rstrip()}\n{chosen}"


_HF_TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{16,}")


def _scrub_sandbox_stderr(text: str) -> str:
    scrubbed = _HF_TOKEN_PATTERN.sub("[REDACTED]", text)
    env_tok = os.environ.get("HF_TOKEN")
    if env_tok:
        scrubbed = scrubbed.replace(env_tok, "[REDACTED]")
    return scrubbed


def _host_sensitive_read_paths(tmp_real: str) -> list[str]:
    homes: set[str] = set()
    try:
        homes.add(os.path.realpath(pwd.getpwuid(os.getuid()).pw_dir))
    except Exception:
        pass
    env_home = os.environ.get("HOME")
    if env_home:
        homes.add(os.path.realpath(env_home))
    rel_targets = (
        ".cache/huggingface",
        ".huggingface",
        ".ssh",
        ".aws",
        ".gnupg",
        ".netrc",
        ".config/gh",
    )
    denied: list[str] = []
    for home in sorted(homes):
        for rel in rel_targets:
            candidate = os.path.join(home, rel)
            if candidate != tmp_real and not tmp_real.startswith(candidate + os.sep):
                denied.append(candidate)
    return denied


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _build_macos_sandbox_profile(tmp_real: str) -> str:
    def _esc(path: str) -> str:
        return path.replace("\\", "\\\\").replace('"', '\\"')

    deny_lines = "\n".join(
        f'  (subpath "{_esc(p)}")' for p in _host_sensitive_read_paths(tmp_real)
    )
    deny_block = f"(deny file-read*\n{deny_lines}\n)\n" if deny_lines else ""
    return (
        "(version 1)\n"
        "(deny default)\n"
        "(allow process-exec)\n"
        "(allow process-fork)\n"
        "(allow sysctl-read)\n"
        "(allow mach-lookup)\n"
        "(allow file-read*)\n"
        f"{deny_block}"
        "(allow file-write*\n"
        f'  (subpath "{_esc(tmp_real)}")\n'
        '  (literal "/dev/null")\n'
        ")\n"
        "(deny network*)\n"
    )


def grade_humaneval_item(
    prediction: str,
    *,
    prompt: str,
    entry_point: str,
    test_code: str,
    timeout_s: float = 10.0,
) -> tuple[bool, str]:
    """Execute HumanEval candidate + tests inside an OS/env/process-group sandbox."""

    code = extract_humaneval_code(prediction, prompt, entry_point)
    full_script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"

    with tempfile.TemporaryDirectory(prefix="genie-eval-he-") as tmpdir:
        tmp_real = os.path.realpath(tmpdir)
        script_path = os.path.join(tmp_real, "solution.py")
        stderr_path = os.path.join(tmp_real, "stderr.log")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(full_script)

        # Strictly constructed allowlist env: never inherit os.environ (e.g. HF_TOKEN, HOME).
        sandbox_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": tmp_real,
            "TMPDIR": tmp_real,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        cpu_limit = max(1, int(math.ceil(timeout_s)))
        fsize_blocks = 16384  # 16 MiB (1024-byte blocks on macOS /bin/sh, 8 MiB on 512-byte POSIX sh)
        nofile_limit = 256
        # Enforce hard+soft RLIMIT_* via /bin/sh ulimit instead of preexec_fn so Popen uses
        # thread-safe posix_spawn inside ThreadPoolExecutor and lowers hard limits irreversibly.
        # Set soft (-S) before hard (-H) in separate calls because POSIX dash (Ubuntu /bin/sh)
        # lets the last of -H/-S override the other when both flags are combined.
        ulimit_cmd = [
            "/bin/sh",
            "-c",
            (
                f"ulimit -S -t {cpu_limit} && ulimit -H -t {cpu_limit} && "
                f"ulimit -S -f {fsize_blocks} && ulimit -H -f {fsize_blocks} && "
                f"ulimit -S -n {nofile_limit} && ulimit -H -n {nofile_limit} && "
                'exec "$@"'
            ),
            "sh",
            sys.executable,
            "-I",
            "-B",
            "-S",
            script_path,
        ]
        if sys.platform == "darwin" and os.path.isfile("/usr/bin/sandbox-exec"):
            profile = _build_macos_sandbox_profile(tmp_real)
            cmd = ["/usr/bin/sandbox-exec", "-p", profile, *ulimit_cmd]
        else:
            cmd = ulimit_cmd

        with open(stderr_path, "wb") as stderr_handle:
            proc = subprocess.Popen(
                cmd,
                env=sandbox_env,
                cwd=tmp_real,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr_handle,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc.pid)
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                return False, f"timeout after {timeout_s:.2f}s"
            finally:
                _kill_process_group(proc.pid)

        if rc == 0:
            return True, "ok"
        try:
            with open(stderr_path, "rb") as err_in:
                stderr_b = err_in.read(65536)
        except OSError:
            stderr_b = b""
        err = _scrub_sandbox_stderr(stderr_b.decode("utf-8", errors="replace").strip())
        return False, f"exit {rc}: {err[-240:]}" if err else f"exit {rc}"


def _extract_python_code(prediction: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", prediction, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip("\n")
    return prediction.strip("\n")


def _normalize_lcb_output(text: str) -> str:
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _run_sandboxed_python(
    *,
    tmp_real: str,
    script_path: str,
    stdin_bytes: bytes | None,
    timeout_s: float,
    max_stdout_bytes: int = 1024 * 1024,
) -> tuple[int | None, str, str]:
    """Execute `script_path` inside macOS sandbox-exec + strict env + hard/soft RLIMITs."""

    stdin_path = os.path.join(tmp_real, "stdin.txt")
    stdout_path = os.path.join(tmp_real, "stdout.log")
    stderr_path = os.path.join(tmp_real, "stderr.log")
    if stdin_bytes is not None:
        with open(stdin_path, "wb") as handle:
            handle.write(stdin_bytes)

    sandbox_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": tmp_real,
        "TMPDIR": tmp_real,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    cpu_limit = max(1, int(math.ceil(timeout_s)))
    fsize_blocks = 16384  # 16 MiB on macOS 1024-byte blocks (8 MiB on 512-byte POSIX sh)
    nofile_limit = 256
    ulimit_cmd = [
        "/bin/sh",
        "-c",
        (
            f"ulimit -S -t {cpu_limit} && ulimit -H -t {cpu_limit} && "
            f"ulimit -S -f {fsize_blocks} && ulimit -H -f {fsize_blocks} && "
            f"ulimit -S -n {nofile_limit} && ulimit -H -n {nofile_limit} && "
            'exec "$@"'
        ),
        "sh",
        sys.executable,
        "-I",
        "-B",
        "-S",
        script_path,
    ]
    if sys.platform == "darwin" and os.path.isfile("/usr/bin/sandbox-exec"):
        profile = _build_macos_sandbox_profile(tmp_real)
        cmd = ["/usr/bin/sandbox-exec", "-p", profile, *ulimit_cmd]
    else:
        cmd = ulimit_cmd

    stdin_fh = open(stdin_path, "rb") if stdin_bytes is not None else None
    try:
        with open(stdout_path, "wb") as stdout_fh, open(stderr_path, "wb") as stderr_fh:
            proc = subprocess.Popen(
                cmd,
                env=sandbox_env,
                cwd=tmp_real,
                stdin=stdin_fh if stdin_fh is not None else subprocess.DEVNULL,
                stdout=stdout_fh,
                stderr=stderr_fh,
                start_new_session=True,
            )
            try:
                rc: int | None = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc.pid)
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                return None, "", f"timeout after {timeout_s:.2f}s"
            finally:
                _kill_process_group(proc.pid)
    finally:
        if stdin_fh is not None:
            stdin_fh.close()

    try:
        with open(stdout_path, "rb") as out_in:
            stdout_text = out_in.read(max_stdout_bytes).decode("utf-8", errors="replace")
    except OSError:
        stdout_text = ""
    try:
        with open(stderr_path, "rb") as err_in:
            stderr_b = err_in.read(65536)
    except OSError:
        stderr_b = b""
    stderr_text = _scrub_sandbox_stderr(stderr_b.decode("utf-8", errors="replace").strip())
    return rc, stdout_text, stderr_text


def grade_livecodebench_item(
    prediction: str,
    *,
    test_cases: list[dict[str, Any]],
    starter_code: str = "",
    func_name: str = "",
    timeout_s: float = 5.0,
    max_total_timeout_s: float = 60.0,
) -> tuple[bool, str]:
    """Execute LiveCodeBench stdin/functional tests inside the OS/RLIMIT sandbox."""

    code = _extract_python_code(prediction)
    if not code.strip():
        return False, "empty code"
    if not test_cases:
        return False, "no test cases"

    t_start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="genie-eval-lcb-") as tmpdir:
        tmp_real = os.path.realpath(tmpdir)
        for idx, tc in enumerate(test_cases):
            elapsed = time.monotonic() - t_start
            if elapsed >= max_total_timeout_s:
                return False, f"item timeout after {elapsed:.2f}s at case {idx}"
            case_timeout = min(timeout_s, max(0.5, max_total_timeout_s - elapsed))
            testtype = str(tc.get("testtype") or "stdin").strip().lower()
            tc_input = str(tc.get("input") or "")
            tc_expected = str(tc.get("output") or "")

            if testtype == "functional" and func_name:
                driver = (
                    "import ast, json, sys\n"
                    f"{starter_code}\n\n"
                    f"{code}\n\n"
                    "def _parse_arg(raw_line):\n"
                    "    try:\n"
                    "        return json.loads(raw_line)\n"
                    "    except Exception:\n"
                    "        return ast.literal_eval(raw_line)\n"
                    "_raw = sys.stdin.read()\n"
                    "_args = [_parse_arg(ln) for ln in _raw.splitlines() if ln.strip()]\n"
                    f"_target = getattr(Solution(), {func_name!r}) if 'Solution' in globals() and hasattr(Solution, {func_name!r}) else globals()[{func_name!r}]\n"
                    "_res = _target(*_args)\n"
                    "print(json.dumps(_res))\n"
                )
                script_path = os.path.join(tmp_real, "driver.py")
                with open(script_path, "w", encoding="utf-8") as handle:
                    handle.write(driver)
                rc, stdout_text, stderr_text = _run_sandboxed_python(
                    tmp_real=tmp_real,
                    script_path=script_path,
                    stdin_bytes=tc_input.encode("utf-8"),
                    timeout_s=case_timeout,
                )
                if rc is None:
                    return False, f"case {idx}: {stderr_text}"
                if rc != 0:
                    return False, f"case {idx} exit {rc}: {stderr_text[-240:]}" if stderr_text else f"case {idx} exit {rc}"
                try:
                    actual_obj = json.loads(stdout_text.strip())
                    expected_obj = json.loads(tc_expected.strip())
                    matched = actual_obj == expected_obj
                except ValueError:
                    matched = _normalize_lcb_output(stdout_text) == _normalize_lcb_output(tc_expected)
                if not matched:
                    return False, f"case {idx} mismatch"
            else:
                script_path = os.path.join(tmp_real, "solution.py")
                with open(script_path, "w", encoding="utf-8") as handle:
                    handle.write(code + "\n")
                rc, stdout_text, stderr_text = _run_sandboxed_python(
                    tmp_real=tmp_real,
                    script_path=script_path,
                    stdin_bytes=tc_input.encode("utf-8"),
                    timeout_s=case_timeout,
                )
                if rc is None:
                    return False, f"case {idx}: {stderr_text}"
                if rc != 0:
                    return False, f"case {idx} exit {rc}: {stderr_text[-240:]}" if stderr_text else f"case {idx} exit {rc}"
                if _normalize_lcb_output(stdout_text) != _normalize_lcb_output(tc_expected):
                    return False, f"case {idx} mismatch"

    return True, f"ok ({len(test_cases)} cases)"


@dataclass(frozen=True)
class EvalRequestMeta:
    """Raw completion strings plus streaming token usage and latency metadata."""

    raw_reasoning: str
    raw_content: str
    finish_reason: str
    latency_s: float
    prompt_tokens: int | None
    usage_completion_tokens: int | None
    usage_reasoning_tokens: int | None
    reasoning_chunks: int
    content_chunks: int


def _opt_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int) and val >= 0:
        return val
    return None


def _parse_usage_dict(usage: Any) -> tuple[int | None, int | None, int | None]:
    """Extract (prompt_tokens, completion_tokens, reasoning_tokens) from OpenAI usage JSON."""

    if not isinstance(usage, dict):
        return None, None, None
    prompt_tokens = _opt_nonneg_int(usage.get("prompt_tokens"))
    completion_tokens = _opt_nonneg_int(usage.get("completion_tokens"))
    reasoning_tokens: int | None = None
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        reasoning_tokens = _opt_nonneg_int(details.get("reasoning_tokens"))
    if reasoning_tokens is None:
        reasoning_tokens = _opt_nonneg_int(usage.get("reasoning_tokens"))
    return prompt_tokens, completion_tokens, reasoning_tokens


def _send_eval_request_with_meta(
    *,
    port: int,
    model_id: str,
    prompt: str,
    config: BenchConfig,
    include_usage: bool,
    cache_salt: str | None,
    active_conns: set[http.client.HTTPConnection],
    conns_lock: threading.Lock,
    cancel_event: threading.Event,
    images: list[str] | None = None,
) -> EvalRequestMeta:
    """Stream one chat completion and collect reasoning/content, usage, and wall-clock latency."""

    user_content: str | list[dict[str, Any]]
    if images:
        user_content = [
            {"type": "image_url", "image_url": {"url": url}}
            for url in images
        ]
        user_content.append({"type": "text", "text": prompt})
    else:
        user_content = prompt

    body_obj: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": user_content}],
        "max_tokens": int(config.eval_max_tokens),
        "temperature": float(config.eval_temperature) if config.eval_temperature is not None else 0.0,
        "stream": True,
    }
    wire_effort = normalize_eval_reasoning_effort(config.eval_reasoning_effort)
    if wire_effort is not None:
        body_obj["reasoning_effort"] = wire_effort
    if config.eval_top_p is not None:
        body_obj["top_p"] = float(config.eval_top_p)
    if config.eval_top_k is not None:
        body_obj["top_k"] = int(config.eval_top_k)
    body_obj["seed"] = int(config.eval_seed)
    if include_usage:
        body_obj["stream_options"] = {"include_usage": True}
    if cache_salt:
        body_obj["cache_salt"] = cache_salt

    payload = json.dumps(body_obj).encode("utf-8")
    conn: http.client.HTTPConnection | None = None
    resp: http.client.HTTPResponse | None = None
    t_req = 0.0

    for attempt in range(4):
        if cancel_event.is_set():
            raise InterruptedError("canceled at deadline")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=config.request_timeout_s)
        registered = False
        succeeded = False
        try:
            conn.connect()
            with conns_lock:
                if cancel_event.is_set():
                    sock = getattr(conn, "sock", None)
                    if sock is not None:
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        try:
                            sock.close()
                        except OSError:
                            pass
                    raise InterruptedError("canceled at deadline")
                active_conns.add(conn)
                registered = True
            t_req = time.monotonic()
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
            succeeded = True
            break
        except InterruptedError:
            raise
        except (BrokenPipeError, ConnectionResetError, ConnectionRefusedError, http.client.RemoteDisconnected):
            if cancel_event.is_set():
                raise InterruptedError("canceled at deadline")
            if attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))
        except (OSError, http.client.HTTPException) as exc:
            if cancel_event.is_set():
                raise InterruptedError("canceled at deadline") from exc
            raise
        finally:
            if not succeeded:
                if registered:
                    with conns_lock:
                        active_conns.discard(conn)
                try:
                    conn.close()
                except OSError:
                    pass
                conn = None

    assert conn is not None and resp is not None
    try:
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {err[:300]}")

        content_type = (resp.getheader("Content-Type") or "").lower()
        if "application/json" in content_type and "text/event-stream" not in content_type:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            prompt_tokens, usage_comp, usage_reas = _parse_usage_dict(data.get("usage"))
            latency_s = round(max(0.0, time.monotonic() - t_req), 3)
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                raw_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                raw_content = str(msg.get("content") or "")
                finish_reason = str(choices[0].get("finish_reason") or "stop")
                return EvalRequestMeta(
                    raw_reasoning=raw_reasoning,
                    raw_content=raw_content,
                    finish_reason=finish_reason,
                    latency_s=latency_s,
                    prompt_tokens=prompt_tokens,
                    usage_completion_tokens=usage_comp,
                    usage_reasoning_tokens=usage_reas,
                    reasoning_chunks=1 if raw_reasoning else 0,
                    content_chunks=1 if raw_content else 0,
                )
            return EvalRequestMeta(
                raw_reasoning="",
                raw_content="",
                finish_reason="unknown",
                latency_s=latency_s,
                prompt_tokens=prompt_tokens,
                usage_completion_tokens=usage_comp,
                usage_reasoning_tokens=usage_reas,
                reasoning_chunks=0,
                content_chunks=0,
            )

        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        reasoning_chunks = 0
        content_chunks = 0
        prompt_tokens: int | None = None
        usage_comp: int | None = None
        usage_reas: int | None = None
        finish_reason = ""
        while True:
            if cancel_event.is_set():
                raise InterruptedError("canceled at deadline")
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
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                raise RuntimeError(f"SSE error: {str(event['error'])[:300]}")
            if isinstance(event.get("usage"), dict):
                pt, ct, rt = _parse_usage_dict(event["usage"])
                if pt is not None:
                    prompt_tokens = pt
                if ct is not None:
                    usage_comp = ct
                if rt is not None:
                    usage_reas = rt
            choices = event.get("choices") or []
            if choices and isinstance(choices[0], dict):
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_piece = delta.get("content") or ""
                if r_piece:
                    reasoning_parts.append(str(r_piece))
                    reasoning_chunks += 1
                if c_piece:
                    content_parts.append(str(c_piece))
                    content_chunks += 1

        if cancel_event.is_set():
            raise InterruptedError("canceled at deadline")
        latency_s = round(max(0.0, time.monotonic() - t_req), 3)
        return EvalRequestMeta(
            raw_reasoning="".join(reasoning_parts),
            raw_content="".join(content_parts),
            finish_reason=(finish_reason or "unknown"),
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            usage_completion_tokens=usage_comp,
            usage_reasoning_tokens=usage_reas,
            reasoning_chunks=reasoning_chunks,
            content_chunks=content_chunks,
        )
    except (OSError, http.client.HTTPException) as exc:
        if cancel_event.is_set():
            raise InterruptedError("canceled at deadline") from exc
        raise
    finally:
        with conns_lock:
            active_conns.discard(conn)
        try:
            conn.close()
        except OSError:
            pass


def _send_eval_request(
    *,
    port: int,
    model_id: str,
    prompt: str,
    config: BenchConfig,
    include_usage: bool,
    cache_salt: str | None,
    active_conns: set[http.client.HTTPConnection],
    conns_lock: threading.Lock,
    cancel_event: threading.Event,
    images: list[str] | None = None,
) -> tuple[str, str, str]:
    """Stream one chat completion keeping `reasoning_content` separate from `content`."""

    meta = _send_eval_request_with_meta(
        port=port,
        model_id=model_id,
        prompt=prompt,
        config=config,
        include_usage=include_usage,
        cache_salt=cache_salt,
        active_conns=active_conns,
        conns_lock=conns_lock,
        cancel_event=cancel_event,
        images=images,
    )
    return meta.raw_reasoning, meta.raw_content, meta.finish_reason


def _abort_active_connections(
    active_conns: set[http.client.HTTPConnection],
    conns_lock: threading.Lock,
    cancel_event: threading.Event,
) -> None:
    with conns_lock:
        cancel_event.set()
        conns = list(active_conns)
    for conn in conns:
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        try:
            conn.close()
        except OSError:
            pass


def _grade_eval_item(item: EvalItem, answer: str) -> tuple[bool, str]:
    if item.suite == "seceval":
        return grade_seceval(answer, item.gold)
    if item.suite == "math500":
        return grade_math(answer, item.gold, aime=False)
    if item.suite in ("aime2024", "aime2025"):
        return grade_math(answer, item.gold, aime=True)
    if item.suite == "gpqa-diamond":
        return grade_gpqa_diamond(answer, item.gold)
    if item.suite == "zebralogic":
        return grade_zebralogic(answer, item.gold)
    if item.suite == "humaneval":
        return grade_humaneval_item(
            answer,
            prompt=str(item.meta["raw_prompt"]),
            entry_point=str(item.meta["entry_point"]),
            test_code=str(item.meta["test"]),
        )
    if item.suite == "livecodebench":
        return grade_livecodebench_item(
            answer,
            test_cases=list(item.meta.get("test_cases") or ()),
            starter_code=str(item.meta.get("starter_code") or ""),
            func_name=str(item.meta.get("func_name") or ""),
        )
    if item.suite == "mmmu-pro":
        return grade_mmmu_pro(answer, item.gold)
    raise ValueError(f"unsupported eval suite {item.suite!r}")


def run_eval_suite(
    *,
    port: int,
    model_id: str,
    suite: str,
    config: BenchConfig,
    include_usage: bool = True,
    use_cache_salt: bool = False,
    sample_rss_fn: Callable[[], int] | None = None,
) -> tuple[dict[str, float | int | str], list[dict[str, Any]]]:
    """Execute one dataset evaluation suite with time-bounded dispatch and drain timeout."""

    items = load_eval_dataset(
        suite,
        paths=config.paths,
        seed=config.eval_seed,
        max_items=config.eval_max_items,
        dataset_dir=config.eval_dataset_dir,
    )
    concurrency = max(1, int(config.eval_concurrency))
    duration_s = float(config.eval_duration_s)
    drain_s = float(config.eval_drain_timeout_s)

    t_start = time.monotonic()
    deadline = (t_start + duration_s) if duration_s > 0.0 else None

    active_conns: set[http.client.HTTPConnection] = set()
    conns_lock = threading.Lock()
    cancel_event = threading.Event()

    def _run_item(idx: int, item: EvalItem) -> dict[str, Any]:
        salt = f"eval-{suite}-{idx}-{config.eval_seed}" if use_cache_salt else None
        try:
            req_meta = _send_eval_request_with_meta(
                port=port,
                model_id=model_id,
                prompt=item.prompt,
                config=config,
                include_usage=include_usage,
                cache_salt=salt,
                active_conns=active_conns,
                conns_lock=conns_lock,
                cancel_event=cancel_event,
                images=list(item.meta.get("images") or ()) or None,
            )
        except InterruptedError:
            return {
                "item_id": item.item_id,
                "status": "canceled_at_deadline",
                "passed": False,
                "repetition_collapse": False,
                "truncated_thinking": False,
                "cjk_drift": False,
                "empty_answer": False,
            }
        except Exception as exc:
            if cancel_event.is_set():
                return {
                    "item_id": item.item_id,
                    "status": "canceled_at_deadline",
                    "passed": False,
                    "repetition_collapse": False,
                    "truncated_thinking": False,
                    "cjk_drift": False,
                    "empty_answer": False,
                }
            return {
                "item_id": item.item_id,
                "status": "error",
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "repetition_collapse": False,
                "truncated_thinking": False,
                "cjk_drift": False,
                "empty_answer": False,
            }

        raw_reasoning = req_meta.raw_reasoning
        raw_content = req_meta.raw_content
        finish_reason = req_meta.finish_reason
        parsed = split_thinking_and_answer(raw_reasoning, raw_content, finish_reason)
        combined_text = "\n".join(p for p in (parsed.reasoning, parsed.answer) if p)
        rep_collapse = detect_repetition_collapse(combined_text)
        cjk = detect_cjk_drift(combined_text)
        atem_res = validate_atem_tool_calls(combined_text)
        extra_fields: dict[str, Any] = {}
        if atem_res.has_tool_call:
            extra_fields["atem_well_formed"] = atem_res.well_formed
            extra_fields["atem_unclosed_tags"] = atem_res.unclosed_tag_count
            extra_fields["atem_call_count"] = atem_res.call_count
        if item.suite == "zebralogic":
            zres = grade_zebralogic_detailed(parsed.answer, item.gold)
            passed = bool(zres["passed"])
            extracted = str(zres["extracted"])
            extra_fields.update({
                "matched_cells": int(zres["matched_cells"]),
                "total_cells": int(zres["total_cells"]),
                "cell_accuracy": float(zres["cell_accuracy"]),
            })
        else:
            passed, extracted = _grade_eval_item(item, parsed.answer)

        completion_tokens: int | None
        reasoning_tokens: int | None
        if req_meta.usage_completion_tokens is not None:
            completion_tokens = req_meta.usage_completion_tokens
            token_count_source = "usage"
            if req_meta.usage_reasoning_tokens is not None:
                reasoning_tokens = req_meta.usage_reasoning_tokens
                reasoning_token_source = "usage"
            elif not parsed.reasoning:
                reasoning_tokens = 0
                reasoning_token_source = "usage"
            elif not parsed.answer:
                reasoning_tokens = completion_tokens
                reasoning_token_source = "usage"
            else:
                reasoning_tokens = int(
                    round(
                        completion_tokens
                        * len(parsed.reasoning)
                        / max(1, len(parsed.reasoning) + len(parsed.answer))
                    )
                )
                reasoning_token_source = "estimated"
        else:
            completion_tokens = None
            token_count_source = "unavailable"
            reasoning_tokens = req_meta.usage_reasoning_tokens
            reasoning_token_source = (
                "usage" if req_meta.usage_reasoning_tokens is not None else "unavailable"
            )

        return {
            "item_id": item.item_id,
            "status": "graded",
            "passed": bool(passed),
            "extracted": extracted,
            "finish_reason": finish_reason,
            "latency_s": req_meta.latency_s,
            "prompt_tokens": req_meta.prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "token_count_source": token_count_source,
            "reasoning_token_source": reasoning_token_source,
            "reasoning_chars": len(parsed.reasoning),
            "answer_chars": len(parsed.answer),
            "repetition_collapse": rep_collapse,
            "truncated_thinking": parsed.truncated_thinking,
            "cjk_drift": cjk,
            "empty_answer": parsed.empty_answer,
            **extra_fields,
        }

    records: list[dict[str, Any]] = []
    in_flight: dict[Future[dict[str, Any]], EvalItem] = {}
    item_iter = iter(enumerate(items))
    exhausted = False

    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        while not exhausted and len(in_flight) < concurrency:
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                idx, item = next(item_iter)
            except StopIteration:
                exhausted = True
                break
            fut = pool.submit(_run_item, idx, item)
            in_flight[fut] = item

        while in_flight:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                break
            step_timeout = (deadline - now) if deadline is not None else None
            done, _ = wait(in_flight.keys(), timeout=step_timeout, return_when="FIRST_COMPLETED")
            if not done:
                continue
            for fut in done:
                in_flight.pop(fut)
                records.append(fut.result())
                if sample_rss_fn is not None:
                    sample_rss_fn()
                if not exhausted and (deadline is None or time.monotonic() < deadline):
                    try:
                        idx, item = next(item_iter)
                        new_fut = pool.submit(_run_item, idx, item)
                        in_flight[new_fut] = item
                    except StopIteration:
                        exhausted = True

        # Drain remaining in-flight futures up to eval_drain_timeout_s.
        if in_flight:
            drain_deadline = time.monotonic() + drain_s
            while in_flight:
                remaining = drain_deadline - time.monotonic()
                if remaining <= 0:
                    break
                done, _ = wait(in_flight.keys(), timeout=remaining, return_when="FIRST_COMPLETED")
                if not done:
                    break
                for fut in done:
                    in_flight.pop(fut)
                    records.append(fut.result())
                    if sample_rss_fn is not None:
                        sample_rss_fn()

        if in_flight:
            _abort_active_connections(active_conns, conns_lock, cancel_event)
            wait(in_flight.keys(), timeout=5.0)
            for fut, item in list(in_flight.items()):
                in_flight.pop(fut)
                if fut.done():
                    records.append(fut.result())
                else:
                    records.append({
                        "item_id": item.item_id,
                        "status": "canceled_at_deadline",
                        "passed": False,
                        "repetition_collapse": False,
                        "truncated_thinking": False,
                        "cjk_drift": False,
                        "empty_answer": False,
                    })
    finally:
        pool.shutdown(wait=False)

    raw_wall_s = max(0.0, time.monotonic() - t_start)
    wall_s = round(raw_wall_s, 2)
    graded_rows = [r for r in records if r["status"] == "graded"]
    canceled_rows = [r for r in records if r["status"] == "canceled_at_deadline"]
    error_rows = [r for r in records if r["status"] == "error"]
    passed_count = sum(1 for r in graded_rows if r["passed"])
    graded_count = len(graded_rows)
    acc_pct = round(100.0 * passed_count / graded_count, 2) if graded_count > 0 else 0.0

    rep_collapse_count = sum(1 for r in graded_rows if r["repetition_collapse"])
    trunc_thinking_count = sum(1 for r in graded_rows if r["truncated_thinking"])
    mean_comp_tokens: float | None
    median_comp_tokens: float | None
    mean_reas_tokens: float | None
    median_reas_tokens: float | None
    agg_tok_s: float | None
    mean_tok_s: float | None
    median_tok_s: float | None
    if graded_count > 0:
        comp_toks = [
            int(r["completion_tokens"])
            for r in graded_rows
            if isinstance(r.get("completion_tokens"), int)
            and not isinstance(r.get("completion_tokens"), bool)
        ]
        reas_toks = [
            int(r["reasoning_tokens"])
            for r in graded_rows
            if isinstance(r.get("reasoning_tokens"), int)
            and not isinstance(r.get("reasoning_tokens"), bool)
        ]
        latencies = [float(r.get("latency_s", 0.0)) for r in graded_rows]
        mean_comp_tokens = round(float(statistics.mean(comp_toks)), 2) if comp_toks else None
        median_comp_tokens = round(float(statistics.median(comp_toks)), 2) if comp_toks else None
        mean_reas_tokens = round(float(statistics.mean(reas_toks)), 2) if reas_toks else None
        median_reas_tokens = round(float(statistics.median(reas_toks)), 2) if reas_toks else None
        mean_latency_s = round(float(statistics.mean(latencies)), 2)
        median_latency_s = round(float(statistics.median(latencies)), 2)
        total_comp_tokens = sum(comp_toks)
        if len(comp_toks) == graded_count and raw_wall_s > 0.0 and total_comp_tokens > 0:
            agg_tok_s = round(total_comp_tokens / raw_wall_s, 2)
        else:
            agg_tok_s = None
        item_tok_s = [
            int(r["completion_tokens"]) / float(r["latency_s"])
            for r in graded_rows
            if isinstance(r.get("completion_tokens"), int)
            and not isinstance(r.get("completion_tokens"), bool)
            and int(r["completion_tokens"]) > 0
            and isinstance(r.get("latency_s"), (int, float))
            and not isinstance(r.get("latency_s"), bool)
            and float(r["latency_s"]) > 0.0
        ]
        mean_tok_s = round(float(statistics.mean(item_tok_s)), 2) if item_tok_s else None
        median_tok_s = round(float(statistics.median(item_tok_s)), 2) if item_tok_s else None
    else:
        mean_comp_tokens = 0.0
        median_comp_tokens = 0.0
        mean_reas_tokens = 0.0
        median_reas_tokens = 0.0
        mean_latency_s = 0.0
        median_latency_s = 0.0
        agg_tok_s = 0.0
        mean_tok_s = 0.0
        median_tok_s = 0.0

    prefix = f"eval_{suite}"
    metrics: dict[str, float | int | str] = {
        f"{prefix}_total_items": len(items),
        f"{prefix}_passed": passed_count,
        f"{prefix}_graded": graded_count,
        f"{prefix}_completed": graded_count,
        f"{prefix}_canceled": len(canceled_rows),
        f"{prefix}_errors": len(error_rows),
        f"{prefix}_accuracy_pct": acc_pct,
        f"{prefix}_duration_s": wall_s,
        f"{prefix}_mean_latency_s": mean_latency_s,
        f"{prefix}_median_latency_s": median_latency_s,
        f"{prefix}_repetition_collapse": rep_collapse_count,
        f"{prefix}_repetition_collapse_count": rep_collapse_count,
        f"{prefix}_truncated_thinking": trunc_thinking_count,
        f"{prefix}_truncated_thinking_count": trunc_thinking_count,
        f"{prefix}_cjk_drift": sum(1 for r in graded_rows if r["cjk_drift"]),
        f"{prefix}_empty_answer": sum(1 for r in graded_rows if r["empty_answer"]),
    }
    if mean_comp_tokens is not None:
        metrics[f"{prefix}_mean_completion_tokens"] = mean_comp_tokens
    if median_comp_tokens is not None:
        metrics[f"{prefix}_median_completion_tokens"] = median_comp_tokens
    if mean_reas_tokens is not None:
        metrics[f"{prefix}_mean_reasoning_tokens"] = mean_reas_tokens
    if median_reas_tokens is not None:
        metrics[f"{prefix}_median_reasoning_tokens"] = median_reas_tokens
    if agg_tok_s is not None:
        metrics[f"{prefix}_agg_tok_s"] = agg_tok_s
    if mean_tok_s is not None:
        metrics[f"{prefix}_mean_tok_s"] = mean_tok_s
    if median_tok_s is not None:
        metrics[f"{prefix}_median_tok_s"] = median_tok_s
    atem_rows = [r for r in graded_rows if "atem_well_formed" in r]
    if atem_rows:
        atem_ok = sum(1 for r in atem_rows if r["atem_well_formed"])
        metrics[f"{prefix}_atem_checked_count"] = len(atem_rows)
        metrics[f"{prefix}_atem_well_formed_count"] = atem_ok
        metrics[f"{prefix}_atem_malformed_count"] = len(atem_rows) - atem_ok
        metrics[f"{prefix}_atem_unclosed_tag_count"] = sum(int(r.get("atem_unclosed_tags", 0)) for r in atem_rows)
        metrics[f"{prefix}_atem_compliance_pct"] = round(100.0 * atem_ok / len(atem_rows), 2)
    if suite == "zebralogic":
        total_cells = sum(int(r.get("total_cells", 0)) for r in graded_rows)
        matched_cells = sum(int(r.get("matched_cells", 0)) for r in graded_rows)
        metrics[f"{prefix}_cell_accuracy_pct"] = (
            round(100.0 * matched_cells / total_cells, 2) if total_cells > 0 else 0.0
        )
    return metrics, records
