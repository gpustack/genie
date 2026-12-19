"""Generic time-bounded dataset evaluation suites (SecEval, HumanEval, MATH-500, AIME 2024).

Pure Python standard library implementation: immutable SHA-256 dataset caching,
separated reasoning vs answer SSE streaming, deterministic shuffling, OS-sandboxed
HumanEval execution, collapse counters, and deadline-bounded draining.
"""

from __future__ import annotations

import ast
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
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.request

from .config import BenchConfig, BenchPaths
from .parquet_stdlib import read_parquet_bytes


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable commit-pinned dataset definition with expected SHA-256 checksum."""

    name: str
    url: str
    filename: str
    sha256: str
    fmt: str  # "json" | "jsonl" | "jsonl.gz"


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
    """Map CLI reasoning effort to OpenAI wire `reasoning_effort` (`off` -> `none`)."""

    if effort is None:
        return None
    norm = effort.strip().lower()
    if norm == "off":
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

    if suite == "aime2024":
        problem = str(row.get("problem") or row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        prompt = (
            "Solve the following AIME math problem step by step. "
            "The answer is an integer from 0 to 999. Put your final integer answer inside \\boxed{...}.\n\n"
            f"{problem}"
        )
        return EvalItem(
            item_id=str(row.get("id") or f"aime2024_{idx}"),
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

    raise ValueError(f"unknown eval suite {suite!r}")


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
    else:
        cache_path = paths.datasets_dir / suite / spec.filename
        if cache_path.is_file():
            raw_bytes = cache_path.read_bytes()
            actual = _sha256_bytes(raw_bytes)
            if actual != spec.sha256:
                raise RuntimeError(
                    f"cached dataset {suite!r} ({cache_path}) failed SHA-256 verification: "
                    f"expected {spec.sha256}, got {actual}"
                )
        else:
            req = urllib.request.Request(spec.url, headers={"User-Agent": "genie-bench/1.0"})
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                raw_bytes = resp.read()
            actual = _sha256_bytes(raw_bytes)
            if actual != spec.sha256:
                raise RuntimeError(
                    f"downloaded dataset {suite!r} from {spec.url} failed SHA-256 verification: "
                    f"expected {spec.sha256}, got {actual}"
                )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}")
            tmp_path.write_bytes(raw_bytes)
            os.replace(tmp_path, cache_path)
        fmt = spec.fmt

    return _parse_dataset_bytes(raw_bytes, fmt)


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


def split_thinking_and_answer(
    raw_reasoning: str,
    raw_content: str,
    finish_reason: str,
) -> ParsedThinking:
    """Keep `reasoning_content` separate from `content` and split inline `<think>...</think>`."""

    reasoning_parts: list[str] = []
    if raw_reasoning:
        reasoning_parts.append(raw_reasoning)

    has_unclosed_think = False
    answer = raw_content

    if "<think>" in answer or "</think>" in answer:
        open_tag = "<think>"
        close_tag = "</think>"
        pos = 0
        out_parts: list[str] = []
        n = len(answer)
        while pos < n:
            open_idx = answer.find(open_tag, pos)
            close_idx = answer.find(close_tag, pos)
            if open_idx == -1 and close_idx == -1:
                out_parts.append(answer[pos:])
                break
            if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
                # Orphan </think> (e.g., template prefilled <think> in prompt): prior segment is thinking.
                prior = "".join(out_parts) + answer[pos:close_idx]
                if prior:
                    reasoning_parts.append(prior)
                out_parts.clear()
                pos = close_idx + len(close_tag)
                continue
            # Found <think> before </think>.
            if open_idx > pos:
                out_parts.append(answer[pos:open_idx])
            think_start = open_idx + len(open_tag)
            matching_close = answer.find(close_tag, think_start)
            if matching_close == -1:
                reasoning_parts.append(answer[think_start:])
                has_unclosed_think = True
                out_parts.clear()
                break
            reasoning_parts.append(answer[think_start:matching_close])
            pos = matching_close + len(close_tag)
        answer = "".join(out_parts) if not has_unclosed_think else ""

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
) -> tuple[str, str, str]:
    """Stream one chat completion keeping `reasoning_content` separate from `content`."""

    body_obj: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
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
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                raw_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                raw_content = str(msg.get("content") or "")
                finish_reason = str(choices[0].get("finish_reason") or "stop")
                return raw_reasoning, raw_content, finish_reason
            return "", "", "unknown"

        reasoning_parts: list[str] = []
        content_parts: list[str] = []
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
            if isinstance(event, dict) and event.get("error"):
                raise RuntimeError(f"SSE error: {str(event['error'])[:300]}")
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
                if c_piece:
                    content_parts.append(str(c_piece))

        if cancel_event.is_set():
            raise InterruptedError("canceled at deadline")
        return "".join(reasoning_parts), "".join(content_parts), (finish_reason or "unknown")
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
    if item.suite == "aime2024":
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
    raise ValueError(f"unsupported eval suite {item.suite!r}")


def run_eval_suite(
    *,
    port: int,
    model_id: str,
    suite: str,
    config: BenchConfig,
    include_usage: bool = False,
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
            raw_reasoning, raw_content, finish_reason = _send_eval_request(
                port=port,
                model_id=model_id,
                prompt=item.prompt,
                config=config,
                include_usage=include_usage,
                cache_salt=salt,
                active_conns=active_conns,
                conns_lock=conns_lock,
                cancel_event=cancel_event,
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

        parsed = split_thinking_and_answer(raw_reasoning, raw_content, finish_reason)
        combined_text = "\n".join(p for p in (parsed.reasoning, parsed.answer) if p)
        rep_collapse = detect_repetition_collapse(combined_text)
        cjk = detect_cjk_drift(combined_text)
        extra_fields: dict[str, Any] = {}
        if item.suite == "zebralogic":
            zres = grade_zebralogic_detailed(parsed.answer, item.gold)
            passed = bool(zres["passed"])
            extracted = str(zres["extracted"])
            extra_fields = {
                "matched_cells": int(zres["matched_cells"]),
                "total_cells": int(zres["total_cells"]),
                "cell_accuracy": float(zres["cell_accuracy"]),
            }
        else:
            passed, extracted = _grade_eval_item(item, parsed.answer)

        return {
            "item_id": item.item_id,
            "status": "graded",
            "passed": bool(passed),
            "extracted": extracted,
            "finish_reason": finish_reason,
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

    wall_s = round(max(0.0, time.monotonic() - t_start), 2)
    graded_rows = [r for r in records if r["status"] == "graded"]
    canceled_rows = [r for r in records if r["status"] == "canceled_at_deadline"]
    error_rows = [r for r in records if r["status"] == "error"]
    passed_count = sum(1 for r in graded_rows if r["passed"])
    graded_count = len(graded_rows)
    acc_pct = round(100.0 * passed_count / graded_count, 2) if graded_count > 0 else 0.0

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
        f"{prefix}_repetition_collapse": sum(1 for r in graded_rows if r["repetition_collapse"]),
        f"{prefix}_truncated_thinking": sum(1 for r in graded_rows if r["truncated_thinking"]),
        f"{prefix}_cjk_drift": sum(1 for r in graded_rows if r["cjk_drift"]),
        f"{prefix}_empty_answer": sum(1 for r in graded_rows if r["empty_answer"]),
    }
    if suite == "zebralogic":
        total_cells = sum(int(r.get("total_cells", 0)) for r in graded_rows)
        matched_cells = sum(int(r.get("matched_cells", 0)) for r in graded_rows)
        metrics[f"{prefix}_cell_accuracy_pct"] = (
            round(100.0 * matched_cells / total_cells, 2) if total_cells > 0 else 0.0
        )
    return metrics, records
