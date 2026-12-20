"""Teacher-forced perplexity runner invoking `genie eval-ppl` and quality gate checks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


@dataclass(frozen=True)
class PerplexityResult:
    """Parsed output from `genie eval-ppl`."""

    perplexity: float
    token_count: int
    mean_nll: float | None = None
    raw_output: str = ""


@dataclass(frozen=True)
class PerplexityGateResult:
    """Pass/fail verdict comparing candidate perplexity against a reference checkpoint."""

    passed: bool
    candidate_ppl: float
    reference_ppl: float
    abs_delta: float
    rel_delta: float
    reason: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_genie_eval_ppl_output(stdout: str) -> PerplexityResult:
    """Parse JSON or key=value stdout emitted by `genie eval-ppl` (fail-closed on NaN/Inf)."""

    text = stdout.strip()
    if not text:
        raise RuntimeError("genie eval-ppl produced empty output")

    # Prefer last JSON object line if present.
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(obj, dict) and "perplexity" in obj:
                ppl = float(obj["perplexity"])
                if not math.isfinite(ppl) or ppl <= 0.0:
                    raise RuntimeError(f"invalid non-finite or non-positive perplexity: {ppl!r}")
                tok_raw = obj.get("token_count", obj.get("tokens", 0))
                tok_count = int(tok_raw) if tok_raw is not None else 0
                nll_raw = obj.get("mean_nll", obj.get("nll"))
                mean_nll = float(nll_raw) if nll_raw is not None else None
                if mean_nll is not None and not math.isfinite(mean_nll):
                    raise RuntimeError(f"invalid non-finite mean_nll: {mean_nll!r}")
                return PerplexityResult(
                    perplexity=ppl,
                    token_count=tok_count,
                    mean_nll=mean_nll,
                    raw_output=text,
                )

    m_ppl = re.search(r"(?i)\b(?:perplexity|ppl)\s*[=:]\s*([A-Za-z0-9_.+\-]+)", text)
    if not m_ppl:
        raise RuntimeError(f"could not parse perplexity from genie eval-ppl output: {text[-240:]}")
    try:
        ppl = float(m_ppl.group(1))
    except ValueError as exc:
        raise RuntimeError(f"unparseable perplexity value {m_ppl.group(1)!r}") from exc
    if not math.isfinite(ppl) or ppl <= 0.0:
        raise RuntimeError(f"invalid non-finite or non-positive perplexity: {ppl!r}")

    m_tok = re.search(r"(?i)\b(?:token_count|tokens)\s*[=:]\s*(\d+)", text)
    tok_count = int(m_tok.group(1)) if m_tok else 0
    m_nll = re.search(r"(?i)\b(?:mean_nll|nll)\s*[=:]\s*([0-9_.+\-eE]+)", text)
    mean_nll = float(m_nll.group(1)) if m_nll else None
    if mean_nll is not None and not math.isfinite(mean_nll):
        raise RuntimeError(f"invalid non-finite mean_nll: {mean_nll!r}")

    return PerplexityResult(
        perplexity=ppl,
        token_count=tok_count,
        mean_nll=mean_nll,
        raw_output=text,
    )


def run_genie_eval_ppl(
    *,
    genie_bin: Path,
    model_path: Path,
    corpus_path: Path,
    expected_corpus_sha256: str | None = None,
    max_tokens: int | None = None,
    timeout_s: float = 600.0,
) -> PerplexityResult:
    """Verify corpus SHA-256 (when provided) and run `genie eval-ppl <model> --corpus <corpus>`."""

    corpus = Path(corpus_path).expanduser().resolve()
    if not corpus.is_file():
        raise FileNotFoundError(f"perplexity corpus not found: {corpus}")
    if expected_corpus_sha256:
        actual = _sha256_file(corpus)
        if actual != expected_corpus_sha256.lower():
            raise RuntimeError(
                f"perplexity corpus {corpus} failed SHA-256 verification: "
                f"expected {expected_corpus_sha256}, got {actual}"
            )

    cmd = [str(genie_bin), "eval-ppl", str(model_path), "--corpus", str(corpus)]
    if max_tokens is not None:
        cmd.extend(["--max-tokens", str(int(max_tokens))])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[-300:]
        raise RuntimeError(f"genie eval-ppl exited with code {proc.returncode}: {err}")
    return parse_genie_eval_ppl_output(proc.stdout)


def evaluate_perplexity_gate(
    candidate_ppl: float,
    reference_ppl: float,
    *,
    max_rel_delta: float | None = None,
    max_abs_delta: float | None = None,
) -> PerplexityGateResult:
    """Gate candidate perplexity against a reference (rejects NaN/Inf/degraded weights)."""

    if not math.isfinite(candidate_ppl) or candidate_ppl <= 0.0:
        return PerplexityGateResult(
            passed=False,
            candidate_ppl=candidate_ppl,
            reference_ppl=reference_ppl,
            abs_delta=float("nan"),
            rel_delta=float("nan"),
            reason=f"invalid candidate perplexity {candidate_ppl!r}",
        )
    if not math.isfinite(reference_ppl) or reference_ppl <= 0.0:
        return PerplexityGateResult(
            passed=False,
            candidate_ppl=candidate_ppl,
            reference_ppl=reference_ppl,
            abs_delta=float("nan"),
            rel_delta=float("nan"),
            reason=f"invalid reference perplexity {reference_ppl!r}",
        )

    abs_delta = candidate_ppl - reference_ppl
    rel_delta = abs_delta / reference_ppl

    if max_rel_delta is not None and rel_delta > max_rel_delta:
        return PerplexityGateResult(
            passed=False,
            candidate_ppl=candidate_ppl,
            reference_ppl=reference_ppl,
            abs_delta=abs_delta,
            rel_delta=rel_delta,
            reason=(
                f"relative perplexity increase {rel_delta:.4%} exceeds threshold "
                f"{max_rel_delta:.4%} (candidate={candidate_ppl:.4f}, ref={reference_ppl:.4f})"
            ),
        )
    if max_abs_delta is not None and abs_delta > max_abs_delta:
        return PerplexityGateResult(
            passed=False,
            candidate_ppl=candidate_ppl,
            reference_ppl=reference_ppl,
            abs_delta=abs_delta,
            rel_delta=rel_delta,
            reason=(
                f"absolute perplexity increase {abs_delta:.4f} exceeds threshold "
                f"{max_abs_delta:.4f} (candidate={candidate_ppl:.4f}, ref={reference_ppl:.4f})"
            ),
        )
    return PerplexityGateResult(
        passed=True,
        candidate_ppl=candidate_ppl,
        reference_ppl=reference_ppl,
        abs_delta=abs_delta,
        rel_delta=rel_delta,
        reason="ok",
    )
