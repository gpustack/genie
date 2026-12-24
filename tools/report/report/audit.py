"""Privacy/PII scanner and metadata validator for submission bundles."""

from __future__ import annotations

import json
import re
from typing import Any

from report.models import BundleAudit

ALLOWED_NOT_REPORTED: frozenset[str] = frozenset({"kvCacheDtype"})

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Leak detection patterns. Reports describe the matched category and line number
# without echoing sensitive secret material verbatim.
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home_path_macos", re.compile(r"/Users/[^\s\"'`,;)]*")),
    ("home_path_linux", re.compile(r"/home/[^\s\"'`,;)]*")),
    ("home_path_windows", re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`,;)]*")),
    ("local_claude_path", re.compile(r"(?:^|[\s\"'`,;(/\\])\.claude(?:/|\\)")),
    (
        "email_address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    ("bearer_token", re.compile(r"\bBearer\s+\S+", re.IGNORECASE)),
    (
        "api_token_prefix",
        re.compile(
            r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{16,}|"
            r"gh[pous]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
            r"dmx_[A-Za-z0-9_-]{12,})\b"
        ),
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?i)(?:api[_-]?key|upload[_-]?token|auth[_-]?token|access[_-]?token|"
            r"secret[_-]?key)\s*[:=]\s*[\"']?[A-Za-z0-9._~+/=-]{8,}"
        ),
    ),
)

_NOT_REPORTED_LINE_RE = re.compile(
    r"(?i)\bnot\s+reported\b\s*[:\-]\s*(.*)$"
)


def scan_bundle_for_leaks(
    raw_text: str,
    *,
    allow_paths: tuple[str, ...] = (),
) -> list[str]:
    """Scan raw text for home paths, emails, tokens, and local .claude paths.

    `allow_paths` may be supplied ONLY for non-uploaded local CLI output (such
    as `--weights-dir` or `--out` echoed by a dry-run command), never for
    uploaded bundle JSON payloads. Returns a list of finding descriptions
    (empty when clean) without echoing secret values verbatim.
    """
    findings: list[str] = []
    if not raw_text:
        return findings

    cleaned = raw_text
    for allowed in allow_paths:
        if allowed:
            cleaned = cleaned.replace(allowed, "<allowed_local_path>")

    for line_no, line in enumerate(cleaned.splitlines(), start=1):
        for kind, pattern in _LEAK_PATTERNS:
            if pattern.search(line):
                findings.append(f"{kind} detected on line {line_no}")
    return findings


def parse_not_reported_fields(
    cli_output: str | None = None,
    bundle_json: dict[str, Any] | None = None,
) -> list[str]:
    """Extract field names listed under `not reported` in CLI output or bundle JSON."""
    fields: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        cleaned = name.strip().strip("`'\".;()")
        if cleaned and cleaned.lower() not in {"none", "(none)", "-"} and cleaned not in seen:
            seen.add(cleaned)
            fields.append(cleaned)

    if isinstance(bundle_json, dict):
        for key in ("notReported", "not_reported"):
            raw = bundle_json.get(key)
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, str):
                        _add(item)
            elif isinstance(raw, str):
                for part in re.split(r"[,\s]+", raw):
                    _add(part)

    if cli_output:
        lines = cli_output.splitlines()
        in_block = False
        for line in lines:
            match = _NOT_REPORTED_LINE_RE.search(line)
            if match:
                tail = match.group(1).strip()
                if tail:
                    for part in re.split(r"[,;]+", tail):
                        token = part.strip().split(" ")[0]
                        _add(token)
                in_block = True
                continue
            if in_block:
                stripped = line.strip()
                if stripped.startswith(("-", "*")):
                    token = stripped.lstrip("-* ").split(" ")[0].rstrip(":")
                    _add(token)
                elif not stripped:
                    in_block = False
                elif ":" in stripped and not stripped.startswith(" "):
                    in_block = False

    return fields


def _lookup_field(
    record: dict[str, Any],
    bundle: dict[str, Any],
    keys: tuple[str, ...],
) -> Any:
    """Resolve a metadata field across a run record and bundle-level containers."""
    containers: list[dict[str, Any]] = [record]
    for sub in ("stack", "model", "runtime", "engine", "meta", "metadata", "inference"):
        nested = record.get(sub)
        if isinstance(nested, dict):
            containers.append(nested)
    if bundle is not record:
        containers.append(bundle)
        for sub in ("stack", "model", "runtime", "engine", "meta", "metadata", "inference"):
            nested = bundle.get(sub)
            if isinstance(nested, dict):
                containers.append(nested)

    for container in containers:
        for key in keys:
            if key in container and container[key] is not None:
                val = container[key]
                # Skip dict containers when looking for scalar `engine` string.
                if key == "engine" and isinstance(val, dict):
                    continue
                return val
    return None


def audit_bundle(
    bundle_json: dict[str, Any],
    *,
    expected_engine: str = "Genie",
    expected_backend: str = "Metal",
    expected_version: str | None = None,
    expected_quant: str | None = None,
    expected_weights_hash: str | None = None,
    raw_text: str | None = None,
    cli_output: str | None = None,
    cli_allow_paths: tuple[str, ...] = (),
    bundle_path: str = "",
    eval_slug: str = "",
    model_id: str = "",
) -> BundleAudit:
    """Validate bundle metadata, PII cleanliness, and `not reported` allowlist."""
    errors: list[str] = []

    if not isinstance(bundle_json, dict):
        return BundleAudit(
            bundle_path=bundle_path,
            eval_slug=eval_slug,
            model_id=model_id,
            ok=False,
            errors=["bundle_json must be a JSON object"],
        )

    # Uploaded bundle JSON is ALWAYS scanned strictly with zero allowlisted paths.
    serialized = raw_text if raw_text is not None else json.dumps(bundle_json, sort_keys=True)
    pii_leaks = scan_bundle_for_leaks(serialized)
    if cli_output:
        allow = tuple(p for p in (*cli_allow_paths, bundle_path) if p)
        cli_leaks = scan_bundle_for_leaks(cli_output, allow_paths=allow)
        for leak in cli_leaks:
            pii_leaks.append(f"cli_output: {leak}")

    format_version_raw = bundle_json.get("formatVersion")
    format_version: str | None = None
    if format_version_raw is None or (
        isinstance(format_version_raw, str) and not format_version_raw.strip()
    ) or isinstance(format_version_raw, bool):
        errors.append("missing or empty formatVersion")
    else:
        format_version = str(format_version_raw).strip()

    runs_raw = bundle_json.get("runs")
    if isinstance(runs_raw, list):
        if not runs_raw:
            errors.append("runs list is empty")
            records: list[dict[str, Any]] = [bundle_json]
        else:
            records = [r for r in runs_raw if isinstance(r, dict)]
            if len(records) != len(runs_raw):
                errors.append("runs list contains non-object entries")
    else:
        records = [bundle_json]

    first_engine: str | None = None
    first_backend: str | None = None
    first_version: str | None = None
    first_weights_hash: str | None = None
    first_quant: str | None = None
    first_context_length: int | None = None

    for idx, rec in enumerate(records):
        prefix = f"run[{idx}]: " if isinstance(runs_raw, list) else ""

        engine = _lookup_field(rec, bundle_json, ("engine", "engineName"))
        if not isinstance(engine, str) or not engine.strip():
            errors.append(f"{prefix}missing or empty engine")
        else:
            engine = engine.strip()
            if first_engine is None:
                first_engine = engine
            if expected_engine and engine != expected_engine:
                errors.append(
                    f"{prefix}engine mismatch: got {engine!r}, expected {expected_engine!r}"
                )

        backend = _lookup_field(rec, bundle_json, ("engineBackend", "backend"))
        if not isinstance(backend, str) or not backend.strip():
            errors.append(f"{prefix}missing or empty engineBackend")
        else:
            backend = backend.strip()
            if first_backend is None:
                first_backend = backend
            if expected_backend and backend != expected_backend:
                errors.append(
                    f"{prefix}engineBackend mismatch: got {backend!r}, expected {expected_backend!r}"
                )

        version = _lookup_field(rec, bundle_json, ("engineVersion",))
        if not isinstance(version, str) or not version.strip():
            errors.append(f"{prefix}missing or empty engineVersion")
        else:
            version = version.strip()
            if first_version is None:
                first_version = version
            if expected_version and version != expected_version:
                errors.append(
                    f"{prefix}engineVersion mismatch: got {version!r}, expected {expected_version!r}"
                )

        weights_hash = _lookup_field(rec, bundle_json, ("weightsHash",))
        if not isinstance(weights_hash, str) or not _HEX64_RE.match(weights_hash.strip()):
            errors.append(
                f"{prefix}missing or invalid weightsHash (expected 64-character hex string)"
            )
        else:
            weights_hash = weights_hash.strip()
            if first_weights_hash is None:
                first_weights_hash = weights_hash
            if expected_weights_hash and weights_hash.lower() != expected_weights_hash.lower():
                errors.append(
                    f"{prefix}weightsHash mismatch: got {weights_hash!r}, expected {expected_weights_hash!r}"
                )

        quant = _lookup_field(rec, bundle_json, ("quant", "quantization"))
        if not isinstance(quant, str) or not quant.strip():
            errors.append(f"{prefix}missing or empty quant")
        else:
            quant = quant.strip()
            if first_quant is None:
                first_quant = quant
            if expected_quant and quant != expected_quant:
                errors.append(
                    f"{prefix}quant mismatch: got {quant!r}, expected {expected_quant!r}"
                )

        context_length = _lookup_field(rec, bundle_json, ("contextLength",))
        if (
            not isinstance(context_length, int)
            or isinstance(context_length, bool)
            or context_length <= 0
        ):
            errors.append(f"{prefix}missing or non-positive contextLength")
        elif first_context_length is None:
            first_context_length = context_length

    not_reported = parse_not_reported_fields(cli_output=cli_output, bundle_json=bundle_json)
    disallowed = [f for f in not_reported if f not in ALLOWED_NOT_REPORTED]
    if disallowed:
        errors.append(
            "disallowed fields in 'not reported': "
            + ", ".join(disallowed)
            + " (allowed: "
            + ", ".join(sorted(ALLOWED_NOT_REPORTED))
            + ")"
        )

    ok = len(pii_leaks) == 0 and len(errors) == 0
    return BundleAudit(
        bundle_path=bundle_path,
        eval_slug=eval_slug,
        model_id=model_id,
        ok=ok,
        format_version=format_version,
        engine=first_engine,
        engine_backend=first_backend,
        engine_version=first_version,
        weights_hash=first_weights_hash,
        quant=first_quant,
        context_length=first_context_length,
        not_reported=not_reported,
        pii_leaks=pii_leaks,
        errors=errors,
    )
