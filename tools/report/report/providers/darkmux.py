"""Darkmux leaderboard provider (evals.darkmux.com)."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from report.audit import audit_bundle
from report.models import (
    BundleAudit,
    ComparisonRow,
    EvalSpec,
    LeaderboardRow,
    ModelCandidate,
    RunPlan,
    RunRecord,
    SubmitPlan,
    SyncSnapshot,
)
from report.providers.base import ReportProvider

DEFAULT_SITE_URL = "https://evals.darkmux.com"
DEFAULT_MACHINE = "apple-m5-max"
DEFAULT_COOLDOWN_SECS = 30
DEFAULT_REPLICATES = 3
DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8000
DEFAULT_ENGINE = "Genie"
DEFAULT_BACKEND = "Metal"
DARKMUX_LATEST_RELEASE_URL = (
    "https://api.github.com/repos/kstrat2001/darkmux/releases/latest"
)
DARKMUX_UPGRADE_COMMAND = "brew update && brew upgrade kstrat2001/tap/darkmux"

_MODEL_TYPE_CONST_RE = re.compile(
    r'pub\s+const\s+[A-Z0-9_]*MODEL_TYPE\s*:\s*&str\s*=\s*"([^"]+)"'
)
_GGUF_OR_CUSTOM_QUANT_RE = re.compile(
    r"(?i)^(?:q[2-8]_[0-9a-z_]+|iq[1-4]_[0-9a-z_]+|[0-9.]+bpw|int4|int8)$"
)

# Default mapping from evals.darkmux.com evalSlug -> darkmux lab workload IDs.
DEFAULT_EVAL_WORKLOADS: dict[str, tuple[str, ...]] = {
    "biz-scrape-fixture": ("biz-scrape-easy-wix", "biz-scrape-easy-wordpress"),
    "path-traversal-eval": ("path-traversal",),
    "idor-check-eval": ("idor-check",),
    "webhook-forgery-eval": ("webhook-forgery",),
    "salt-shaker": ("salt-shaker",),
    "pepper-grinder": ("pepper-grinder",),
    "invoice-coding-eval": (
        "invoice-coding-batch-01",
        "invoice-coding-batch-02",
        "invoice-coding-batch-03",
        "invoice-coding-batch-04",
    ),
}

_DATA_PAGE_DOUBLE_RE = re.compile(r'data-page="([^"]+)"')
_DATA_PAGE_SINGLE_RE = re.compile(r"data-page='([^']+)'")
_RUN_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\brun[_\s-]*id\s*[:=]\s*([A-Za-z0-9._-]+)"),
    re.compile(r"\b(run[-_][A-Za-z0-9._-]+)\b"),
    re.compile(r"\b(\d{8}T\d{6}Z-[A-Za-z0-9_-]+)\b"),
)
_URL_RE = re.compile(r"https?://[^\s\"'<>)]+")
_GENIE_VERSION_RE = re.compile(r"([0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?)")


def extract_metric_median(value: Any) -> float | None:
    """Extract a numeric median from either `{median: x}` or a bare scalar."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        med = value.get("median")
        if isinstance(med, (int, float)) and not isinstance(med, bool):
            return float(med)
    return None


def parse_inertia_page(raw_content: str) -> dict[str, Any]:
    """Parse Inertia `data-page` JSON from HTML (or accept raw JSON directly)."""
    stripped = raw_content.lstrip()
    if stripped.startswith("{"):
        parsed = json.loads(raw_content)
        if not isinstance(parsed, dict):
            raise ValueError("expected JSON object in snapshot content")
        return parsed

    match = _DATA_PAGE_DOUBLE_RE.search(raw_content) or _DATA_PAGE_SINGLE_RE.search(
        raw_content
    )
    if not match:
        raise ValueError("could not locate Inertia data-page attribute in HTML")
    decoded = html.unescape(match.group(1))
    parsed = json.loads(decoded)
    if not isinstance(parsed, dict):
        raise ValueError("Inertia data-page payload is not a JSON object")
    return parsed


def fetch_url_text(url: str, timeout_secs: int = 30) -> str:
    """Fetch a remote URL as UTF-8 text using Python stdlib urllib."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "genie-report/0.1 (Python stdlib)",
            "Accept": "text/html,application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_secs) as response:
        return response.read().decode("utf-8", errors="replace")


def parse_darkmux_leaderboard(
    page_data: dict[str, Any],
    *,
    machine: str = DEFAULT_MACHINE,
    site_url: str = DEFAULT_SITE_URL,
    source_url: str = "",
) -> SyncSnapshot:
    """Extract `current: true` eval specs and leaderboard rows from Inertia JSON."""
    props = page_data.get("props")
    if not isinstance(props, dict):
        # Allow passing a pre-saved SyncSnapshot JSON directly.
        if "current_evals" in page_data and "provider" in page_data:
            return SyncSnapshot.from_dict(page_data)
        # Allow passing an unwrapped Inertia `props` payload directly.
        if isinstance(page_data.get("evals"), list):
            props = page_data
        else:
            raise ValueError("missing 'props' object in Inertia data-page payload")

    machine_meta = props.get("machine")
    resolved_machine = machine
    if isinstance(machine_meta, dict) and machine_meta.get("slug"):
        resolved_machine = str(machine_meta["slug"])

    evals_raw = props.get("evals")
    if not isinstance(evals_raw, list):
        raise ValueError("missing 'props.evals' list in Inertia data-page payload")

    current_evals: list[EvalSpec] = []
    for entry in evals_raw:
        if not isinstance(entry, dict):
            continue
        eval_meta = entry.get("eval")
        if not isinstance(eval_meta, dict):
            continue
        if not bool(eval_meta.get("current", False)):
            continue

        eval_slug = str(
            eval_meta.get("evalSlug")
            or eval_meta.get("evalName")
            or eval_meta.get("slug")
            or ""
        )
        slug = str(eval_meta.get("slug") or eval_slug)
        rows: list[LeaderboardRow] = []
        for raw_row in entry.get("rows") or []:
            if not isinstance(raw_row, dict):
                continue
            ctx = raw_row.get("contextLength")
            rows.append(
                LeaderboardRow(
                    eval_slug=eval_slug,
                    engine=str(raw_row.get("engine") or ""),
                    engine_backend=str(raw_row.get("engineBackend") or ""),
                    engine_version=str(raw_row.get("engineVersion") or ""),
                    model=str(raw_row.get("model") or ""),
                    quant=str(raw_row.get("quant") or ""),
                    weights_hash=str(raw_row.get("weightsHash") or ""),
                    passed=int(raw_row.get("passed") or 0),
                    runs=int(raw_row.get("runs") or 0),
                    active_seconds_median=extract_metric_median(
                        raw_row.get("activeSeconds")
                    ),
                    tokens_per_second_median=extract_metric_median(
                        raw_row.get("tokensPerSecond")
                    ),
                    context_length=(
                        int(ctx)
                        if isinstance(ctx, int) and not isinstance(ctx, bool)
                        else None
                    ),
                    machine_slug=str(
                        raw_row.get("machineSlug") or resolved_machine
                    ),
                    comparable=bool(raw_row.get("comparable", True)),
                    row_id=str(raw_row.get("rowId") or ""),
                )
            )

        workloads = list(DEFAULT_EVAL_WORKLOADS.get(eval_slug, (eval_slug,)))
        current_evals.append(
            EvalSpec(
                slug=slug,
                eval_slug=eval_slug,
                title=str(eval_meta.get("title") or eval_slug),
                version=str(eval_meta.get("version") or ""),
                current=True,
                repo=str(eval_meta.get("repo") or ""),
                commit_sha=str(eval_meta.get("commitSha") or ""),
                kind=str(eval_meta.get("kind") or ""),
                language=str(eval_meta.get("language") or ""),
                workloads=workloads,
                rows=rows,
            )
        )

    return SyncSnapshot(
        provider="darkmux",
        site_url=site_url.rstrip("/"),
        machine=resolved_machine,
        source_url=source_url
        or f"{site_url.rstrip('/')}/machines/{resolved_machine}",
        current_evals=current_evals,
        total_evals_seen=len(evals_raw),
        environment={},
    )


def _run_capture(
    cmd: list[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    timeout: int = 30,
) -> tuple[bool, int, str, str]:
    """Run a command safely, returning `(found, returncode, stdout, stderr)`."""
    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        return True, proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return False, 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return True, 124, "", f"command timed out: {' '.join(cmd)}"


def _parse_fixture_paths(fixture_list_output: str) -> dict[str, str]:
    """Parse `darkmux lab fixture list` output into `{fixture_name: path}`."""
    mapping: dict[str, str] = {}
    current_name: str | None = None
    for line in fixture_list_output.splitlines():
        if line.startswith("  ") and not line.startswith("    ") and line.strip():
            current_name = line.strip()
        elif current_name and line.strip().startswith("path:"):
            path_val = line.split("path:", 1)[1].strip()
            if path_val:
                mapping[current_name] = path_val
    return mapping


def parse_genie_version(raw_output: str) -> str:
    """Extract the semantic version string from `genie --version` output."""
    match = _GENIE_VERSION_RE.search(raw_output or "")
    return match.group(1) if match else raw_output.strip()


def parse_semver_tuple(raw: str) -> tuple[int, ...] | None:
    """Extract a numeric `(major, minor, patch)` tuple from a version string."""
    match = re.search(r"v?([0-9]+)\.([0-9]+)\.([0-9]+)", raw or "")
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def is_version_outdated(installed: str, latest: str) -> bool | None:
    """Return True when `installed` SemVer is strictly older than `latest`."""
    inst_t = parse_semver_tuple(installed)
    lat_t = parse_semver_tuple(latest)
    if inst_t is None or lat_t is None:
        return None
    return inst_t < lat_t


def fetch_latest_darkmux_version(
    *,
    fetch_fn: Callable[[str, int], str] = fetch_url_text,
    timeout_secs: int = 10,
) -> str | None:
    """Best-effort fetch of the latest upstream `darkmux` release version."""
    try:
        payload = json.loads(fetch_fn(DARKMUX_LATEST_RELEASE_URL, timeout_secs))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    tag = str(payload.get("tag_name") or "").strip()
    if not tag:
        return None
    match = _GENIE_VERSION_RE.search(tag)
    return match.group(1) if match else tag.lstrip("v")


def probe_local_environment(
    evals: list[EvalSpec],
    *,
    fixtures_dir: Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    fetch_latest_fn: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Probe local `darkmux`, `genie`, and eval repo checkouts against pinned SHAs."""
    dm_ok, dm_rc, dm_out, dm_err = _run_capture(
        ["darkmux", "--version"], runner=runner
    )
    doc_ok, doc_rc, doc_out, doc_err = _run_capture(
        ["darkmux", "lab", "doctor"], runner=runner
    )
    genie_ok, genie_rc, genie_out, genie_err = _run_capture(
        ["genie", "--version"], runner=runner
    )
    fix_ok, fix_rc, fix_out, _ = _run_capture(
        ["darkmux", "lab", "fixture", "list"], runner=runner
    )

    fixture_paths = _parse_fixture_paths(fix_out) if (fix_ok and fix_rc == 0) else {}

    for ev in evals:
        checkout: Path | None = None
        if ev.eval_slug in fixture_paths:
            checkout = Path(fixture_paths[ev.eval_slug])
        elif fixtures_dir is not None:
            repo_name = ev.repo.rsplit("/", 1)[-1] if ev.repo else ev.eval_slug
            for candidate_name in (ev.eval_slug, repo_name):
                candidate = fixtures_dir / candidate_name
                if candidate.is_dir():
                    checkout = candidate
                    break

        if checkout is not None and checkout.is_dir():
            ev.local_checkout = str(checkout)
            git_ok, git_rc, git_out, _ = _run_capture(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"],
                runner=runner,
            )
            if git_ok and git_rc == 0 and git_out:
                ev.local_commit = git_out.strip()
                if ev.commit_sha:
                    ev.checkout_matches = ev.local_commit.lower() == ev.commit_sha.lower()

    installed_dm_ver = parse_genie_version(dm_out) if (dm_ok and dm_rc == 0) else ""
    if parse_semver_tuple(installed_dm_ver) is None:
        installed_dm_ver = ""
    latest_fn = fetch_latest_fn or fetch_latest_darkmux_version
    latest_dm_ver = latest_fn() or ""
    dm_outdated = (
        is_version_outdated(installed_dm_ver, latest_dm_ver)
        if installed_dm_ver and latest_dm_ver
        else None
    )

    return {
        "offline": False,
        "darkmux_available": dm_ok and dm_rc == 0,
        "darkmux_version": dm_out if dm_rc == 0 else dm_err,
        "darkmux_installed_version": installed_dm_ver,
        "darkmux_latest_version": latest_dm_ver,
        "darkmux_outdated": dm_outdated,
        "darkmux_upgrade_command": DARKMUX_UPGRADE_COMMAND,
        "doctor_ok": doc_ok and doc_rc == 0,
        "doctor_summary": (doc_out or doc_err).splitlines()[:10],
        "genie_available": genie_ok and genie_rc == 0,
        "genie_version": parse_genie_version(genie_out) if genie_rc == 0 else "",
        "genie_raw_version": genie_out if genie_rc == 0 else genie_err,
    }


def resolve_hf_hub_root(hf_home: Path | None = None) -> Path:
    """Resolve the Hugging Face Hub cache directory containing `models--*`."""
    if hf_home is not None:
        hub_sub = hf_home / "hub"
        if hub_sub.is_dir():
            return hub_sub
        return hf_home

    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub).expanduser()

    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home).expanduser() / "hub"

    return Path.home() / ".cache" / "huggingface" / "hub"


def _looks_like_weights_dir(path: Path) -> bool:
    """Return True if `path` contains checkpoint files directly."""
    if not path.is_dir():
        return False
    if (path / "config.json").is_file():
        return True
    for child in path.iterdir():
        if child.suffix in {".safetensors", ".gguf", ".bin"}:
            return True
    return False


def is_hf_model_parent_dir(path: str | Path) -> bool:
    """Return True when `path` is an HF `models--*` wrapper instead of `snapshots/<hash>`."""
    p = Path(path)
    if p.name.startswith("models--"):
        return True
    if p.is_dir() and (p / "snapshots").is_dir() and not _looks_like_weights_dir(p):
        return True
    return False


def ensure_concrete_weights_dir(path: str | Path) -> Path:
    """Validate that `path` is NOT a parent `models--...` cache folder."""
    p = Path(path)
    if is_hf_model_parent_dir(p):
        raise ValueError(
            f"weights_dir must point to an exact snapshots/<hash> directory, "
            f"not the parent Hugging Face cache directory: {p}"
        )
    return p


def _pick_snapshot_under_repo_dir(
    repo_dir: Path, revision: str | None = None
) -> tuple[Path, str]:
    """Resolve `snapshots/<hash>` inside a `models--<org>--<repo>` directory."""
    snapshots_dir = repo_dir / "snapshots"
    refs_dir = repo_dir / "refs"
    if not snapshots_dir.is_dir():
        raise FileNotFoundError(
            f"Hugging Face cache directory has no snapshots/ folder: {repo_dir}"
        )

    if revision:
        ref_file = refs_dir / revision
        if ref_file.is_file():
            rev_hash = ref_file.read_text(encoding="utf-8").strip()
            candidate = snapshots_dir / rev_hash
            if candidate.is_dir():
                return candidate.resolve(), rev_hash
        direct = snapshots_dir / revision
        if direct.is_dir():
            return direct.resolve(), revision
        raise FileNotFoundError(
            f"revision {revision!r} not found under {snapshots_dir}"
        )

    main_ref = refs_dir / "main"
    if main_ref.is_file():
        rev_hash = main_ref.read_text(encoding="utf-8").strip()
        candidate = snapshots_dir / rev_hash
        if candidate.is_dir():
            return candidate.resolve(), rev_hash

    valid_snaps = sorted(
        (d for d in snapshots_dir.iterdir() if d.is_dir() and _looks_like_weights_dir(d)),
        key=lambda d: (d.stat().st_mtime, d.name),
        reverse=True,
    )
    if valid_snaps:
        chosen = valid_snaps[0]
        return chosen.resolve(), chosen.name

    any_snaps = sorted(
        (d for d in snapshots_dir.iterdir() if d.is_dir()),
        key=lambda d: (d.stat().st_mtime, d.name),
        reverse=True,
    )
    if any_snaps:
        chosen = any_snaps[0]
        return chosen.resolve(), chosen.name

    raise FileNotFoundError(f"no snapshot directories found under {snapshots_dir}")


def resolve_hf_snapshot_dir(
    repo_or_path: str,
    *,
    hf_home: Path | None = None,
    revision: str | None = None,
) -> tuple[Path, str | None]:
    """Resolve a Hugging Face repo ID or local path to an exact `snapshots/<hash>` dir.

    Never returns the parent `models--<org>--<repo>` directory.
    """
    raw = repo_or_path.strip()
    if not raw:
        raise ValueError("empty model repo or weights path")

    local_path = Path(raw).expanduser()
    if local_path.exists():
        if is_hf_model_parent_dir(local_path):
            raise ValueError(
                f"refusing parent HF cache directory {local_path}; pass a repo ID "
                f"or an exact snapshots/<hash> directory"
            )
        resolved = local_path.resolve()
        snap_rev = (
            resolved.name if resolved.parent.name == "snapshots" else None
        )
        return resolved, snap_rev

    # Parse `owner/repo@rev` syntax.
    repo_id = raw
    parsed_rev = revision
    if "@" in raw and not raw.startswith("/"):
        repo_id, parsed_rev = raw.split("@", 1)

    if "/" not in repo_id or repo_id.startswith("/"):
        raise FileNotFoundError(f"weights path does not exist: {repo_or_path}")

    org, name = repo_id.split("/", 1)
    hub_root = resolve_hf_hub_root(hf_home)
    repo_dir = hub_root / f"models--{org}--{name}"
    if not repo_dir.is_dir():
        raise FileNotFoundError(
            f"model {repo_id!r} not cached under {hub_root} (expected {repo_dir})"
        )
    return _pick_snapshot_under_repo_dir(repo_dir, revision=parsed_rev)


def dir_size_bytes(path: Path) -> int:
    """Compute total regular file bytes under `path` (following symlinks once)."""
    total = 0
    if not path.is_dir():
        return 0
    for root, _, files in os.walk(path, followlinks=True):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.stat().st_size
            except OSError:
                continue
    return total


def detect_host_resources(
    disk_path: Path | None = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[float, float]:
    """Detect `(host_uma_gb, free_disk_gb)` via sysctl / POSIX sysconf and shutil."""
    uma_bytes = 0
    ok, rc, out, _ = _run_capture(["sysctl", "-n", "hw.memsize"], runner=runner)
    if ok and rc == 0 and out.strip().isdigit():
        uma_bytes = int(out.strip())
    elif hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
                uma_bytes = pages * page_size
        except (ValueError, OSError):
            uma_bytes = 0

    target = disk_path or Path.home()
    try:
        free_bytes = shutil.disk_usage(target).free
    except OSError:
        free_bytes = 0

    gib = float(1024**3)
    return round(uma_bytes / gib, 2), round(free_bytes / gib, 2)


def _infer_served_name(model_id: str) -> str:
    tail = model_id.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", tail).strip("-").lower()
    return slug or "genie"


def _infer_quant_from_name(model_id: str) -> str:
    lower = model_id.lower()
    for token in (
        "4bit-dynamic",
        "5bit-dynamic",
        "6bit-dynamic",
        "8bit-dynamic",
        "4bit",
        "5bit",
        "6bit",
        "8bit",
        "bf16",
        "fp16",
        "fp8",
    ):
        if token in lower:
            return token
    return "unknown"


def discover_supported_genie_model_types(repo_root: Path | None = None) -> set[str]:
    """Scan `crates/models/*/src/config.rs` for Genie's supported `model_type`s."""
    root = repo_root or Path(__file__).resolve().parents[4]
    models_dir = root / "crates" / "models"
    if not models_dir.is_dir():
        return set()
    supported: set[str] = set()
    for cfg in sorted(models_dir.glob("*/src/config.rs")):
        try:
            text = cfg.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in _MODEL_TYPE_CONST_RE.finditer(text):
            mt = match.group(1).strip()
            if mt:
                supported.add(mt)
    return supported


def read_checkpoint_model_type(weights_dir: Path) -> str | None:
    """Read `model_type` (or `text_config.model_type`) from a checkpoint's `config.json`."""
    cfg_path = weights_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict):
        return None
    top_mt = doc.get("model_type")
    if isinstance(top_mt, str) and top_mt.strip():
        return top_mt.strip()
    text_cfg = doc.get("text_config")
    if isinstance(text_cfg, dict):
        text_mt = text_cfg.get("model_type")
        if isinstance(text_mt, str) and text_mt.strip():
            return text_mt.strip()
    return None


def _quant_bit_family(quant: str) -> str | None:
    """Extract base bit-width/dtype family (e.g. `4bit`, `8bit`, `bf16`, `fp16`)."""
    lower = (quant or "").strip().lower()
    m = re.search(r"(?:^|[^0-9])([2-8])bit", lower)
    if m:
        return f"{m.group(1)}bit"
    m_q = re.match(r"^i?q([2-8])(?:_|$)", lower)
    if m_q:
        return f"{m_q.group(1)}bit"
    for token in ("bf16", "fp16", "fp8", "int4", "int8"):
        if token in lower:
            return "4bit" if token == "int4" else ("8bit" if token == "int8" else token)
    return None


def _find_cached_hf_repo_by_family(
    label: str,
    *,
    desired_quant: str | None = None,
    hf_home: Path | None = None,
) -> tuple[str, Path, str] | None:
    """Best-effort match from a leaderboard model label to a locally cached HF repo.

    Prefers exact quant matches and refuses aligning across incompatible
    bit-width families (e.g. an 8bit leaderboard row to a 4bit local checkpoint).
    """
    target_key = _normalize_model_key(label)
    if not target_key:
        return None
    hub_root = resolve_hf_hub_root(hf_home)
    if not hub_root.is_dir():
        return None

    desired_norm = (desired_quant or "").strip().lower()
    desired_family = _quant_bit_family(desired_norm) if desired_norm else None
    exact_matches: list[tuple[str, Path, str]] = []
    family_matches: list[tuple[str, Path, str]] = []

    for child in sorted(hub_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("models--"):
            continue
        parts = child.name[len("models--") :].split("--", 1)
        if len(parts) != 2:
            continue
        repo_id = f"{parts[0]}/{parts[1]}"
        repo_key = _normalize_model_key(repo_id)
        if repo_key != target_key:
            continue
        try:
            snap_dir, rev = _pick_snapshot_under_repo_dir(child)
        except FileNotFoundError:
            continue

        cached_quant = _infer_quant_from_name(repo_id).lower()
        cached_family = _quant_bit_family(cached_quant)
        if desired_family and cached_family and desired_family != cached_family:
            # Refuse silently aligning mismatched bit-widths (e.g. 8bit vs 4bit).
            continue
        if desired_norm and cached_quant == desired_norm:
            exact_matches.append((repo_id, snap_dir, rev))
        else:
            family_matches.append((repo_id, snap_dir, rev))

    if exact_matches:
        return exact_matches[0]
    if family_matches:
        return family_matches[0]
    return None


def discover_leaderboard_models(
    snapshot: SyncSnapshot,
    *,
    target_engines: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover distinct `(model, quant)` candidates directly from synced leaderboard rows."""
    engine_filter = (
        {e.strip().lower() for e in target_engines if e.strip()}
        if target_engines
        else None
    )
    discovered: dict[tuple[str, str], dict[str, Any]] = {}
    for ev in snapshot.current_evals:
        for row in ev.rows:
            if not row.model:
                continue
            if engine_filter is not None and row.engine.lower() not in engine_filter:
                continue
            key = (row.model.strip(), (row.quant or _infer_quant_from_name(row.model)).strip())
            entry = discovered.get(key)
            if entry is None:
                entry = {
                    "model_id": key[0],
                    "quant": key[1] or _infer_quant_from_name(key[0]),
                    "source": "leaderboard",
                    "leaderboard_engines": [],
                    "leaderboard_evals": [],
                }
                discovered[key] = entry
            if row.engine and row.engine not in entry["leaderboard_engines"]:
                entry["leaderboard_engines"].append(row.engine)
            if ev.eval_slug and ev.eval_slug not in entry["leaderboard_evals"]:
                entry["leaderboard_evals"].append(ev.eval_slug)
    return list(discovered.values())


def build_plan(
    snapshot: SyncSnapshot,
    *,
    model_specs: list[dict[str, Any]] | None = None,
    target_engines: list[str] | None = None,
    eval_filter: list[str] | None = None,
    replicates: int = DEFAULT_REPLICATES,
    cooldown_secs: int = DEFAULT_COOLDOWN_SECS,
    clear_cache: bool = True,
    hf_home: Path | None = None,
    host_uma_gb: float | None = None,
    free_disk_gb: float | None = None,
    genie_version: str = "",
    serve_host: str = DEFAULT_SERVE_HOST,
    serve_port: int = DEFAULT_SERVE_PORT,
    supported_model_types: set[str] | None = None,
    drafter: str | None = None,
) -> RunPlan:
    """Create a leaderboard-driven, hardware- and HF-cache-aware sequential RunPlan."""
    if replicates < 1:
        raise ValueError("replicates must be >= 1")
    if cooldown_secs < 0:
        raise ValueError("cooldown_secs must be >= 0")

    if host_uma_gb is None or free_disk_gb is None:
        det_uma, det_disk = detect_host_resources(hf_home)
        if host_uma_gb is None:
            host_uma_gb = det_uma
        if free_disk_gb is None:
            free_disk_gb = det_disk

    selected_evals = list(snapshot.current_evals)
    if target_engines and not eval_filter:
        engine_set = {e.strip().lower() for e in target_engines if e.strip()}
        matched_evals = [
            ev
            for ev in selected_evals
            if any(r.engine.lower() in engine_set for r in ev.rows)
        ]
        if matched_evals:
            selected_evals = matched_evals
        else:
            print(
                f"WARNING: --target-engines {sorted(engine_set)} matched no eval rows "
                "in snapshot; falling back to all current evals",
                file=sys.stderr,
            )

    if eval_filter:
        wanted = {e.strip() for e in eval_filter if e.strip()}
        selected_evals = [
            ev
            for ev in selected_evals
            if ev.eval_slug in wanted or ev.slug in wanted
        ]
        known = {ev.eval_slug for ev in selected_evals} | {
            ev.slug for ev in selected_evals
        }
        for w in eval_filter:
            w = w.strip()
            if w and w not in known:
                selected_evals.append(
                    EvalSpec(
                        slug=w,
                        eval_slug=w,
                        title=w,
                        version="",
                        current=True,
                        workloads=list(DEFAULT_EVAL_WORKLOADS.get(w, (w,))),
                    )
                )

    eval_slugs = [ev.eval_slug for ev in selected_evals]
    eval_workloads = {
        ev.eval_slug: list(ev.workloads or DEFAULT_EVAL_WORKLOADS.get(ev.eval_slug, (ev.eval_slug,)))
        for ev in selected_evals
    }

    if model_specs:
        specs = [dict(m) for m in model_specs]
    else:
        specs = discover_leaderboard_models(snapshot, target_engines=target_engines)
        if drafter:
            for spec in specs:
                spec.setdefault("drafter", drafter)
    if not specs:
        raise ValueError(
            "no models to plan: pass --snapshot with leaderboard rows (optionally "
            "--target-engines) or specify one or more --model values"
        )

    known_supported = (
        supported_model_types
        if supported_model_types is not None
        else discover_supported_genie_model_types()
    )

    candidates: list[ModelCandidate] = []
    for spec in specs:
        raw_model_id = str(spec["model_id"])
        source = str(spec.get("source") or "explicit")
        quant = str(spec.get("quant") or _infer_quant_from_name(raw_model_id))
        lb_engines = [str(e) for e in spec.get("leaderboard_engines", [])]
        lb_evals = [str(e) for e in spec.get("leaderboard_evals", [])]
        spec_drafter = spec.get("drafter") or drafter
        notes: list[str] = []

        resolved_model_id = raw_model_id
        weights_dir = ""
        hf_rev: str | None = None
        weights_bytes: int | None = None
        cached_ok = False
        try:
            snap_dir, hf_rev = resolve_hf_snapshot_dir(raw_model_id, hf_home=hf_home)
            weights_dir = str(snap_dir)
            weights_bytes = dir_size_bytes(snap_dir)
            cached_ok = True
        except (FileNotFoundError, ValueError) as exc:
            family_match = (
                _find_cached_hf_repo_by_family(
                    raw_model_id, desired_quant=quant, hf_home=hf_home
                )
                if source == "leaderboard"
                else None
            )
            if family_match is not None:
                matched_repo, snap_dir, hf_rev = family_match
                resolved_model_id = matched_repo
                weights_dir = str(snap_dir)
                weights_bytes = dir_size_bytes(snap_dir)
                cached_ok = True
                cached_quant = _infer_quant_from_name(matched_repo)
                if matched_repo != raw_model_id:
                    notes.append(
                        f"aligned leaderboard label {raw_model_id!r} to local HF cache {matched_repo!r}"
                    )
                if cached_quant != "unknown" and cached_quant.lower() != quant.lower():
                    notes.append(
                        f"leaderboard quant {quant!r} differs from cached checkpoint "
                        f"quant {cached_quant!r}; using cached quant {cached_quant!r}"
                    )
                    quant = cached_quant
            else:
                notes.append(str(exc))

        served_name = str(
            spec.get("served_model_name") or _infer_served_name(resolved_model_id)
        )

        model_type: str | None = None
        arch_supported = True
        if cached_ok and weights_dir:
            model_type = read_checkpoint_model_type(Path(weights_dir))
            if model_type and known_supported and model_type not in known_supported:
                arch_supported = False
                notes.append(
                    f"unsupported model_type {model_type!r} in Genie "
                    "(bring-up candidate via .agents/skills/genie-model-bringup/SKILL.md)"
                )

        # Derive UMA/disk needs from actual checkpoint byte size unless explicitly overridden.
        empty_checkpoint = False
        if "min_uma_gb" in spec and spec["min_uma_gb"] is not None:
            min_uma = float(spec["min_uma_gb"])
        elif weights_bytes:
            weights_gib = weights_bytes / float(1024**3)
            min_uma = round(max(weights_gib * 1.25 + 4.0, 8.0), 1)
        elif cached_ok:
            min_uma = 0.0
            empty_checkpoint = True
            notes.append(
                "cached checkpoint size is 0 bytes (empty or unreadable); UMA check cannot be verified"
            )
        else:
            min_uma = 0.0

        if "min_disk_gb" in spec and spec["min_disk_gb"] is not None:
            min_disk = float(spec["min_disk_gb"])
        else:
            min_disk = 5.0 if cached_ok else 0.0

        drafter_dir: str | None = None
        drafter_rev: str | None = None
        if spec_drafter:
            try:
                d_snap, drafter_rev = resolve_hf_snapshot_dir(
                    str(spec_drafter), hf_home=hf_home
                )
                drafter_dir = str(d_snap)
            except (FileNotFoundError, ValueError) as exc:
                notes.append(f"drafter: {exc}")

        fits_uma = host_uma_gb >= min_uma if (host_uma_gb > 0 and min_uma > 0) else True
        needed_disk = 5.0 if cached_ok else min_disk
        fits_disk = (
            free_disk_gb >= needed_disk
            if (free_disk_gb > 0 and needed_disk > 0)
            else True
        )
        if not fits_uma:
            notes.append(f"UMA {host_uma_gb:.1f} GiB < required {min_uma:.1f} GiB")
        if not fits_disk:
            notes.append(f"free disk {free_disk_gb:.1f} GiB < needed {needed_disk:.1f} GiB")

        if not arch_supported:
            support_status = "bringup_candidate"
        elif empty_checkpoint:
            support_status = "needs_mapping_or_bringup"
        elif not cached_ok:
            if "/" in raw_model_id and not _GGUF_OR_CUSTOM_QUANT_RE.match(quant):
                support_status = "needs_download"
            else:
                support_status = "needs_mapping_or_bringup"
                notes.append(
                    "pass --model <aligned-hf-repo> if Genie supports this family, "
                    "or implement support via genie-model-bringup first"
                )
        elif not fits_uma or not fits_disk:
            support_status = "resource_limited"
        else:
            support_status = "ready"

        feasible = cached_ok and not empty_checkpoint and arch_supported and fits_uma and fits_disk
        candidate = ModelCandidate(
            model_id=resolved_model_id,
            served_model_name=served_name,
            quant=quant,
            weights_dir=weights_dir,
            hf_repo=(
                resolved_model_id
                if "/" in resolved_model_id and not resolved_model_id.startswith("/")
                else ""
            ),
            hf_revision=hf_rev,
            weights_bytes=weights_bytes,
            drafter=str(spec_drafter) if spec_drafter else None,
            drafter_dir=drafter_dir,
            drafter_revision=drafter_rev,
            min_uma_gb=min_uma,
            min_disk_gb=min_disk,
            fits_uma=fits_uma,
            fits_disk=fits_disk,
            feasible=feasible,
            source=source,
            support_status=support_status,
            model_type=model_type,
            leaderboard_engines=lb_engines,
            leaderboard_evals=lb_evals,
            notes=notes,
            extra_serve_args=[str(a) for a in spec.get("extra_serve_args", [])],
        )

        # Deduplicate leaderboard labels that resolve to the same local checkpoint.
        if source == "leaderboard" and weights_dir:
            existing = next(
                (
                    c
                    for c in candidates
                    if c.source == "leaderboard"
                    and c.weights_dir == weights_dir
                    and c.drafter == candidate.drafter
                ),
                None,
            )
            if existing is not None:
                for eng in candidate.leaderboard_engines:
                    if eng not in existing.leaderboard_engines:
                        existing.leaderboard_engines.append(eng)
                for ev_s in candidate.leaderboard_evals:
                    if ev_s not in existing.leaderboard_evals:
                        existing.leaderboard_evals.append(ev_s)
                continue
        candidates.append(candidate)

    total_workloads = sum(len(ws) for ws in eval_workloads.values())
    feasible_models = [c for c in candidates if c.feasible]
    active_model_count = len(feasible_models)
    total_scheduled_runs = active_model_count * total_workloads * replicates

    resolved_ver = genie_version or str(snapshot.environment.get("genie_version", ""))
    return RunPlan(
        provider="darkmux",
        machine=snapshot.machine,
        genie_version=resolved_ver,
        host_uma_gb=host_uma_gb,
        free_disk_gb=free_disk_gb,
        cooldown_secs=cooldown_secs,
        clear_cache=clear_cache,
        replicates=replicates,
        serve_host=serve_host,
        serve_port=serve_port,
        site_url=snapshot.site_url or DEFAULT_SITE_URL,
        models=candidates,
        evals=eval_slugs,
        eval_workloads=eval_workloads,
        total_scheduled_runs=total_scheduled_runs,
    )


def render_plan_markdown(plan: RunPlan) -> str:
    """Render a concise Markdown plan table with leaderboard discovery and feasibility details."""
    lines = [
        f"## Evaluation Run Plan ({plan.provider} / {plan.machine})",
        "",
        f"- **Genie version**: `{plan.genie_version or 'unknown'}`",
        f"- **Host UMA**: `{plan.host_uma_gb:.1f} GiB` | **Free disk**: `{plan.free_disk_gb:.1f} GiB`",
        f"- **Replicates**: `{plan.replicates}` | **Cooldown**: `{plan.cooldown_secs}s` | **Clear prefix cache**: `{plan.clear_cache}`",
        f"- **Evals ({len(plan.evals)})**: {', '.join(f'`{e}`' for e in plan.evals) or '(none)'}",
        f"- **Ready models**: `{sum(1 for m in plan.models if m.feasible)}/{len(plan.models)}` | **Total scheduled runs**: `{plan.total_scheduled_runs}`",
        "",
        "| Model | Quant | Source / Engines | Arch | Status | Snapshot Dir | Drafter (Rev) | UMA / Disk | Feasible | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in plan.models:
        src_cell = (
            f"leaderboard ({', '.join(m.leaderboard_engines)})"
            if m.source == "leaderboard" and m.leaderboard_engines
            else m.source
        )
        arch_cell = f"`{m.model_type}`" if m.model_type else "—"
        snap = f"`{m.weights_dir}`" if m.weights_dir else "_not cached_"
        if m.drafter:
            rev = m.drafter_revision[:12] if m.drafter_revision else "unpinned"
            drafter_cell = f"`{m.drafter}` (`{rev}`)"
        else:
            drafter_cell = "—"
        res_cell = f"{'OK' if m.fits_uma else 'NO'} / {'OK' if m.fits_disk else 'NO'}"
        feas_cell = "YES" if m.feasible else "NO"
        note_cell = "; ".join(m.notes) if m.notes else "—"
        lines.append(
            f"| `{m.model_id}` | `{m.quant}` | {src_cell} | {arch_cell} | "
            f"`{m.support_status}` | {snap} | {drafter_cell} | {res_cell} | {feas_cell} | {note_cell} |"
        )

    bringup_or_unready = [
        m
        for m in plan.models
        if m.support_status in {"bringup_candidate", "needs_mapping_or_bringup", "needs_download"}
    ]
    if bringup_or_unready:
        lines.extend(
            [
                "",
                "### Leaderboard Alignment & Bring-Up Candidates",
                "",
            ]
        )
        for m in bringup_or_unready:
            eval_count = len(m.leaderboard_evals)
            eval_info = f" ({eval_count} eval(s))" if eval_count else ""
            lines.append(
                f"- `{m.model_id}` (`{m.quant}`){eval_info} -> `{m.support_status}`"
                + (f": {'; '.join(m.notes)}" if m.notes else "")
            )
    return "\n".join(lines) + "\n"


def build_transition_commands(*, clear_cache: bool) -> list[list[str]]:
    """Build cold-start transition commands executed before each model/eval transition."""
    cmds: list[list[str]] = [["genie", "stop"]]
    if clear_cache:
        cmds.append(["genie", "cache", "rm", "--all", "--yes"])
    return cmds


def build_serve_command(
    candidate: ModelCandidate,
    *,
    host: str = DEFAULT_SERVE_HOST,
    port: int = DEFAULT_SERVE_PORT,
) -> list[str]:
    """Build the `genie serve` command for a planned model candidate."""
    if not candidate.weights_dir:
        raise ValueError(f"model {candidate.model_id!r} has no resolved weights_dir")
    weights_dir = ensure_concrete_weights_dir(candidate.weights_dir)
    cmd = [
        "genie",
        "serve",
        "--model",
        str(weights_dir),
        "--served-model-name",
        candidate.served_model_name,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if candidate.drafter_dir:
        drafter_dir = ensure_concrete_weights_dir(candidate.drafter_dir)
        cmd.extend(["--speculative", str(drafter_dir)])
    elif candidate.drafter:
        cmd.extend(["--speculative-hf", candidate.drafter])
    cmd.extend(candidate.extra_serve_args)
    return cmd


def build_lab_run_command(
    workload: str,
    *,
    profile: str | None = None,
    repeat: int = 1,
) -> list[str]:
    """Build a `darkmux lab run` invocation."""
    cmd = ["darkmux", "lab", "run"]
    if profile:
        cmd.extend(["--profile", profile])
    if repeat != 1:
        cmd.extend(["--repeat", str(repeat)])
    cmd.append(workload)
    return cmd


def extract_run_id(output: str, fallback: str) -> str:
    """Extract a darkmux run ID from `darkmux lab run` output."""
    for pattern in _RUN_ID_PATTERNS:
        match = pattern.search(output or "")
        if match:
            return match.group(1)
    return fallback


def verify_served_model(
    host: str,
    port: int,
    expected_model: str,
    *,
    timeout_secs: float = 5.0,
) -> bool:
    """Return True when `/v1/models` returns HTTP 200 listing `expected_model`."""
    url = f"http://{host}:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout_secs) as resp:
            if resp.status != 200:
                return False
            raw = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    data = payload.get("data")
    if not isinstance(data, list):
        return False
    served_ids = {
        str(item.get("id"))
        for item in data
        if isinstance(item, dict) and item.get("id") is not None
    }
    return expected_model in served_ids


def wait_for_models_ready(
    host: str,
    port: int,
    *,
    timeout_secs: int = 300,
    poll_interval_secs: float = 1.0,
    expected_model: str | None = None,
) -> bool:
    """Poll `http://<host>:<port>/v1/models` until ready (and matching model if set)."""
    url = f"http://{host}:{port}/v1/models"
    deadline = time.monotonic() + timeout_secs
    while time.monotonic() < deadline:
        if expected_model:
            if verify_served_model(host, port, expected_model, timeout_secs=5.0):
                return True
        else:
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
        time.sleep(poll_interval_secs)
    return False


def execute_plan(
    plan: RunPlan,
    *,
    out_manifest: Path,
    dry_run: bool = False,
    profile: str | None = None,
    ready_timeout_secs: int = 300,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    sleep_fn: Callable[[float], None] = time.sleep,
    poll_ready_fn: Callable[..., bool] | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Execute a RunPlan sequentially, persisting EVERY run ID incrementally."""
    out = stream or sys.stdout

    records: list[RunRecord] = []
    groups: list[dict[str, Any]] = []
    planned_commands: list[list[str]] = []

    active_models = [m for m in plan.models if m.feasible]
    if not active_models:
        if dry_run:
            active_models = list(plan.models)
        else:
            infeasible = ", ".join(m.model_id for m in plan.models) or "(none)"
            raise RuntimeError(
                f"no feasible models to execute (infeasible: {infeasible}); "
                f"re-run `plan` after resolving cache/disk/UMA/architecture constraints"
            )

    def _build_manifest_payload(
        *,
        aborted: bool = False,
        abort_reason: str | None = None,
        extra_group: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        all_groups = list(groups)
        if extra_group is not None and extra_group.get("run_ids"):
            all_groups.append(extra_group)
        payload: dict[str, Any] = {
            "provider": plan.provider,
            "site_url": plan.site_url,
            "machine": plan.machine,
            "genie_version": plan.genie_version,
            "dry_run": dry_run,
            "aborted": aborted,
            "cooldown_secs": plan.cooldown_secs,
            "clear_cache": plan.clear_cache,
            "groups": all_groups,
            "runs": [r.to_dict() for r in records],
            "commands": planned_commands,
        }
        if abort_reason:
            payload["abort_reason"] = abort_reason
        return payload

    def _persist_manifest(
        *,
        aborted: bool = False,
        abort_reason: str | None = None,
        extra_group: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = _build_manifest_payload(
            aborted=aborted, abort_reason=abort_reason, extra_group=extra_group
        )
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_manifest.with_suffix(out_manifest.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, out_manifest)
        return payload

    current_group: dict[str, Any] | None = None
    try:
        for model in active_models:
            if not model.weights_dir:
                raise ValueError(
                    f"model {model.model_id!r} cannot run without a resolved weights_dir"
                )
            serve_cmd = build_serve_command(
                model, host=plan.serve_host, port=plan.serve_port
            )

            for eval_slug in plan.evals:
                workloads = plan.eval_workloads.get(eval_slug) or [eval_slug]
                transition_cmds = build_transition_commands(clear_cache=plan.clear_cache)

                for tcmd in transition_cmds:
                    planned_commands.append(tcmd)
                    if dry_run:
                        print(f"[dry-run] {shlex.join(tcmd)}", file=out)
                    else:
                        runner(tcmd, capture_output=True, text=True, check=False)

                if plan.cooldown_secs > 0:
                    if dry_run:
                        print(f"[dry-run] cooldown {plan.cooldown_secs}s", file=out)
                    else:
                        sleep_fn(float(plan.cooldown_secs))

                planned_commands.append(serve_cmd)
                server_proc = None
                serve_log_fh = None
                group_run_ids: list[str] = []
                current_group = {
                    "model_id": model.model_id,
                    "served_model_name": model.served_model_name,
                    "eval_slug": eval_slug,
                    "run_ids": group_run_ids,
                    "weights_dir": model.weights_dir,
                    "quant": model.quant,
                    "drafter": model.drafter,
                    "drafter_revision": model.drafter_revision,
                    "genie_version": plan.genie_version,
                }

                try:
                    if dry_run:
                        print(f"[dry-run] {shlex.join(serve_cmd)}", file=out)
                        print(
                            f"[dry-run] wait http://{plan.serve_host}:{plan.serve_port}/v1/models "
                            f"(model={model.served_model_name})",
                            file=out,
                        )
                    else:
                        logs_dir = out_manifest.parent / "logs"
                        logs_dir.mkdir(parents=True, exist_ok=True)
                        serve_log_path = logs_dir / (
                            f"{_safe_filename(model.served_model_name)}__{_safe_filename(eval_slug)}.serve.log"
                        )
                        # Redirect stderr to a log file instead of PIPE to prevent 64 KiB pipe deadlocks.
                        serve_log_fh = serve_log_path.open("ab")
                        server_proc = popen_fn(
                            serve_cmd,
                            stdout=subprocess.DEVNULL,
                            stderr=serve_log_fh,
                        )
                        if poll_ready_fn is not None:
                            ready = poll_ready_fn(
                                plan.serve_host, plan.serve_port, ready_timeout_secs
                            )
                        else:
                            ready = wait_for_models_ready(
                                plan.serve_host,
                                plan.serve_port,
                                timeout_secs=ready_timeout_secs,
                                expected_model=model.served_model_name,
                            )
                        if not ready:
                            raise RuntimeError(
                                f"genie serve failed to become ready with model "
                                f"{model.served_model_name!r} on "
                                f"http://{plan.serve_host}:{plan.serve_port}/v1/models "
                                f"(see {serve_log_path})"
                            )

                    for workload in workloads:
                        lab_cmd = build_lab_run_command(workload, profile=profile, repeat=1)
                        for rep_idx in range(1, plan.replicates + 1):
                            planned_commands.append(lab_cmd)
                            fallback_id = (
                                f"dryrun-{model.served_model_name}-{workload}-r{rep_idx}"
                                if dry_run
                                else f"unparsed-{model.served_model_name}-{workload}-r{rep_idx}"
                            )
                            if dry_run:
                                print(
                                    f"[dry-run] {shlex.join(lab_cmd)}  # replicate {rep_idx}/{plan.replicates}",
                                    file=out,
                                )
                                run_id = fallback_id
                                status = "dry_run"
                                rc = 0
                                notes = "dry-run placeholder"
                            else:
                                proc = runner(
                                    lab_cmd,
                                    capture_output=True,
                                    text=True,
                                    check=False,
                                )
                                combined = "\n".join(
                                    part for part in (proc.stdout, proc.stderr) if part
                                )
                                run_id = extract_run_id(combined, fallback_id)
                                rc = proc.returncode
                                status = "passed" if rc == 0 else "failed"
                                notes = "" if rc == 0 else f"nonzero exit code {rc}"

                            # Hard rule: record EVERY formal run ID (both pass and fail)
                            # and persist incrementally so a later failure never drops runs.
                            group_run_ids.append(run_id)
                            records.append(
                                RunRecord(
                                    model_id=model.model_id,
                                    served_model_name=model.served_model_name,
                                    eval_slug=eval_slug,
                                    workload=workload,
                                    replicate_index=rep_idx,
                                    run_id=run_id,
                                    status=status,
                                    exit_code=rc,
                                    weights_dir=model.weights_dir,
                                    quant=model.quant,
                                    genie_version=plan.genie_version,
                                    drafter=model.drafter,
                                    drafter_revision=model.drafter_revision,
                                    command=list(lab_cmd),
                                    notes=notes,
                                )
                            )
                            if not dry_run:
                                _persist_manifest(extra_group=current_group)
                finally:
                    stop_cmd = ["genie", "stop"]
                    planned_commands.append(stop_cmd)
                    if dry_run:
                        print(f"[dry-run] {shlex.join(stop_cmd)}", file=out)
                    else:
                        if server_proc is not None:
                            server_proc.terminate()
                            try:
                                server_proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                server_proc.kill()
                        if serve_log_fh is not None:
                            serve_log_fh.close()
                        runner(stop_cmd, capture_output=True, text=True, check=False)

                groups.append(current_group)
                current_group = None
    except Exception as exc:
        if records or groups:
            _persist_manifest(
                aborted=True,
                abort_reason=str(exc),
                extra_group=current_group,
            )
        raise

    return _persist_manifest(aborted=False)


def build_submit_command(
    run_ids: list[str],
    *,
    weights_dir: str,
    quant: str,
    engine_version: str,
    engine: str = DEFAULT_ENGINE,
    engine_backend: str = DEFAULT_BACKEND,
    site_url: str = DEFAULT_SITE_URL,
    dry_run: bool = True,
    out_bundle: str | None = None,
    commit: str | None = None,
    hardware: str | None = None,
    replace: bool = False,
) -> list[str]:
    """Construct the exact `darkmux lab submit` CLI command."""
    if not run_ids:
        raise ValueError("run_ids must not be empty")
    concrete_weights = ensure_concrete_weights_dir(weights_dir)
    if not quant.strip():
        raise ValueError("quant must not be empty")
    if not engine_version.strip():
        raise ValueError("engine_version must not be empty")

    cmd = ["darkmux", "lab", "submit"]
    if dry_run:
        cmd.append("--dry-run")
    if out_bundle:
        cmd.extend(["--out", out_bundle])
    if site_url:
        cmd.extend(["--site", site_url])
    if replace:
        cmd.append("--replace")
    if commit:
        cmd.extend(["--commit", commit])
    if hardware:
        cmd.extend(["--hardware", hardware])

    cmd.extend(
        [
            "--engine",
            engine,
            "--engine-backend",
            engine_backend,
            "--engine-version",
            engine_version,
            "--quant",
            quant,
            "--weights-dir",
            str(concrete_weights),
        ]
    )
    cmd.extend(run_ids)
    return cmd


def _safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "group"


def _extract_bundle_run_metrics(
    bundle_json: dict[str, Any],
    fallback_records: list[dict[str, Any]],
) -> tuple[int, int, float | None, float | None]:
    """Compute `(passed, total, median_active_seconds, median_tps)` from bundle runs."""
    runs = bundle_json.get("runs")
    active_vals: list[float] = []
    tps_vals: list[float] = []
    passed = 0
    total = 0

    if isinstance(runs, list) and runs:
        for item in runs:
            if not isinstance(item, dict):
                continue
            total += 1
            if item.get("passed") is True or str(item.get("status", "")).lower() == "passed":
                passed += 1
            act = extract_metric_median(item.get("activeSeconds"))
            if act is not None:
                active_vals.append(act)
            tps = extract_metric_median(item.get("tokensPerSecond"))
            if tps is not None:
                tps_vals.append(tps)
    elif fallback_records:
        for rec in fallback_records:
            total += 1
            if str(rec.get("status", "")).lower() == "passed":
                passed += 1
            if rec.get("active_seconds") is not None:
                active_vals.append(float(rec["active_seconds"]))
            if rec.get("tokens_per_second") is not None:
                tps_vals.append(float(rec["tokens_per_second"]))

    med_active = round(statistics.median(active_vals), 2) if active_vals else None
    med_tps = round(statistics.median(tps_vals), 2) if tps_vals else None
    return passed, total, med_active, med_tps


def _normalize_model_key(name: str) -> str:
    """Normalize a repo ID or leaderboard model label to its base family slug."""
    tail = name.rstrip("/").rsplit("/", 1)[-1].lower()
    tail = re.sub(
        r"(?:[-_](?:mlx|genie|gguf|dynamic|4bit|5bit|6bit|8bit|bf16|fp16|fp8|q[4568]))+$",
        "",
        tail,
    )
    return tail


def _find_leaderboard_references(
    snapshot: SyncSnapshot | None,
    eval_slug: str,
    model_id: str,
) -> tuple[LeaderboardRow | None, LeaderboardRow | None]:
    """Return `(prior_genie_row, top_leaderboard_row)` for `eval_slug`."""
    if snapshot is None:
        return None, None
    target_eval = None
    for ev in snapshot.current_evals:
        if ev.eval_slug == eval_slug or ev.slug == eval_slug:
            target_eval = ev
            break
    if target_eval is None or not target_eval.rows:
        return None, None

    genie_rows = [
        r for r in target_eval.rows if r.engine.lower() == DEFAULT_ENGINE.lower()
    ]
    prior_genie: LeaderboardRow | None = None
    if genie_rows:
        target_key = _normalize_model_key(model_id)
        matching = [
            r
            for r in genie_rows
            if _normalize_model_key(r.model) == target_key
            or (target_key and target_key in r.model.lower())
            or (_normalize_model_key(r.model) and _normalize_model_key(r.model) in target_key)
        ]
        prior_genie = matching[0] if matching else None

    def _row_sort_key(row: LeaderboardRow) -> tuple[float, float, float]:
        rate = (row.passed / row.runs) if row.runs > 0 else 0.0
        # Higher pass rate, lower active_seconds (faster completion), higher tok/s.
        inv_active = -(row.active_seconds_median if row.active_seconds_median is not None else 1e9)
        tps = row.tokens_per_second_median if row.tokens_per_second_median is not None else 0.0
        return (rate, inv_active, tps)

    top_row = max(target_eval.rows, key=_row_sort_key)
    return prior_genie, top_row


def _locate_offline_bundle(
    bundles_dir: Path,
    model_id: str,
    served_name: str,
    eval_slug: str,
) -> Path | None:
    """Locate a pre-generated bundle JSON file inside `bundles_dir`."""
    candidates = [
        bundles_dir / f"{_safe_filename(served_name)}__{_safe_filename(eval_slug)}.json",
        bundles_dir / f"{_safe_filename(model_id)}__{_safe_filename(eval_slug)}.json",
        bundles_dir / f"{_safe_filename(eval_slug)}.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def format_drafter_disclosure(groups: list[dict[str, Any]]) -> list[str]:
    """Emit copy-pasteable drafter disclosure notes (for darkmux#3993) when used."""
    notes: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for grp in groups:
        drafter = grp.get("drafter")
        if not drafter:
            continue
        model_id = str(grp.get("model_id", ""))
        rev = str(grp.get("drafter_revision") or "unknown")
        key = (model_id, str(drafter), rev)
        if key in seen:
            continue
        seen.add(key)
        notes.append(
            f"Speculative decoding disclosure (darkmux#3993): model `{model_id}` "
            f"ran with drafter `{drafter}` at HF snapshot revision `{rev}`."
        )
    return notes


def _fmt_opt(value: float | None, suffix: str = "") -> str:
    return f"{value:.1f}{suffix}" if value is not None else "—"


def _fmt_delta(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "—"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.1f}{suffix}"


def render_summary_markdown(
    comparisons: list[ComparisonRow],
    audits: list[BundleAudit],
    drafter_notes: list[str],
) -> str:
    """Render side-by-side summary and bundle audit report as Markdown."""
    all_ok = all(a.ok for a in audits) and bool(audits)
    lines = [
        "# External Evaluation Summary",
        "",
        f"- **Bundle audit gate**: `{'PASS' if all_ok else 'FAIL'}` ({sum(1 for a in audits if a.ok)}/{len(audits)} clean)",
        "",
        "## Leaderboard Comparison",
        "",
        "| Eval | Model | Quant | Version | Pass | Median Active (s) | Median tok/s | Prior Genie | Delta Active / tok/s | Top Leaderboard | Audit |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for row in comparisons:
        if row.prior_genie_version:
            prior = (
                f"`v{row.prior_genie_version}` "
                f"({row.prior_genie_passed}/{row.prior_genie_runs}, "
                f"{_fmt_opt(row.prior_genie_active_seconds, 's')}, "
                f"{_fmt_opt(row.prior_genie_tps, ' tok/s')})"
            )
            delta = (
                f"{_fmt_delta(row.delta_active_seconds, 's')} / "
                f"{_fmt_delta(row.delta_tps, ' tok/s')}"
            )
        else:
            prior = "—"
            delta = "—"

        if row.top_leaderboard_engine:
            top = (
                f"{row.top_leaderboard_engine} / {row.top_leaderboard_model} "
                f"({row.top_leaderboard_passed}/{row.top_leaderboard_runs}, "
                f"{_fmt_opt(row.top_leaderboard_active_seconds, 's')}, "
                f"{_fmt_opt(row.top_leaderboard_tps, ' tok/s')})"
            )
        else:
            top = "—"

        lines.append(
            f"| `{row.eval_slug}` | `{row.model_id}` | `{row.quant}` | `{row.engine_version}` | "
            f"{row.passed}/{row.runs} | {_fmt_opt(row.active_seconds_median)} | "
            f"{_fmt_opt(row.tokens_per_second_median)} | {prior} | {delta} | {top} | "
            f"{'PASS' if row.audit_ok else 'FAIL'} |"
        )

    lines.extend(["", "## Bundle Audit Details", ""])
    for audit in audits:
        status = "PASS" if audit.ok else "FAIL"
        not_rep = ", ".join(audit.not_reported) if audit.not_reported else "none"
        lines.append(
            f"- **{audit.eval_slug}** (`{audit.model_id}`): **{status}** "
            f"(formatVersion=`{audit.format_version}`, weightsHash=`{(audit.weights_hash or '')[:12]}...`, "
            f"quant=`{audit.quant}`, contextLength=`{audit.context_length}`, not_reported=`{not_rep}`)"
        )
        for leak in audit.pii_leaks:
            lines.append(f"  - PII/LEAK: {leak}")
        for err in audit.errors:
            lines.append(f"  - ERROR: {err}")

    if drafter_notes:
        lines.extend(["", "## Drafter Disclosures", ""])
        for note in drafter_notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"


def render_summary_tsv(comparisons: list[ComparisonRow]) -> str:
    """Render machine-readable tab-separated summary."""
    header = [
        "eval_slug",
        "model_id",
        "quant",
        "engine",
        "engine_version",
        "passed",
        "runs",
        "active_seconds_median",
        "tokens_per_second_median",
        "prior_genie_version",
        "delta_active_seconds",
        "delta_tps",
        "top_leaderboard_engine",
        "top_leaderboard_model",
        "top_leaderboard_active_seconds",
        "top_leaderboard_tps",
        "audit_ok",
    ]
    rows = ["\t".join(header)]
    for c in comparisons:
        vals = [
            c.eval_slug,
            c.model_id,
            c.quant,
            c.engine,
            c.engine_version,
            str(c.passed),
            str(c.runs),
            "" if c.active_seconds_median is None else f"{c.active_seconds_median:.2f}",
            "" if c.tokens_per_second_median is None else f"{c.tokens_per_second_median:.2f}",
            c.prior_genie_version or "",
            "" if c.delta_active_seconds is None else f"{c.delta_active_seconds:.2f}",
            "" if c.delta_tps is None else f"{c.delta_tps:.2f}",
            c.top_leaderboard_engine or "",
            c.top_leaderboard_model or "",
            "" if c.top_leaderboard_active_seconds is None else f"{c.top_leaderboard_active_seconds:.2f}",
            "" if c.top_leaderboard_tps is None else f"{c.top_leaderboard_tps:.2f}",
            "true" if c.audit_ok else "false",
        ]
        rows.append("\t".join(vals))
    return "\n".join(rows) + "\n"


def render_upload_script(
    live_commands: list[list[str]],
    *,
    site_url: str = DEFAULT_SITE_URL,
    drafter_notes: list[str] | None = None,
) -> str:
    """Generate a reviewable upload shell script (never containing tokens)."""
    lines = [
        "#!/usr/bin/env bash",
        "# Generated by tools/report/run.py summarize.",
        f"# Prerequisite: run `darkmux lab submit login --site {site_url}` interactively yourself.",
        "# Never store or pass upload tokens on the command line or in committed files.",
        "set -euo pipefail",
        "",
    ]
    if drafter_notes:
        for note in drafter_notes:
            lines.append(f"# {note}")
        lines.append("")
    for cmd in live_commands:
        lines.append(shlex.join(cmd))
    return "\n".join(lines) + "\n"


def manifest_from_bundles_dir(
    bundles_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Auto-discover pre-generated `*.json` bundles in `bundles_dir` for offline auditing."""
    if not bundles_dir.is_dir():
        raise FileNotFoundError(f"bundles directory does not exist: {bundles_dir}")

    bundle_files = sorted(p for p in bundles_dir.glob("*.json") if p.is_file())
    if not bundle_files:
        raise ValueError(f"no *.json bundle files found in {bundles_dir}")

    cli_version = getattr(args, "engine_version", None)
    cli_quant = getattr(args, "quant", None)
    groups: list[dict[str, Any]] = []

    for bpath in bundle_files:
        eval_slug = bpath.stem
        model_id = bpath.stem
        served_name = _infer_served_name(bpath.stem)
        quant = cli_quant or ""
        engine_version = cli_version or ""
        load_error: str | None = None
        try:
            data = json.loads(bpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            data = {}
            load_error = f"unreadable or invalid bundle {bpath.name}: {exc}"

        if isinstance(data, dict):
            fixture = data.get("fixture")
            if isinstance(fixture, dict) and fixture.get("name"):
                eval_slug = str(fixture["name"])
            runs = data.get("runs")
            first_run = runs[0] if isinstance(runs, list) and runs and isinstance(runs[0], dict) else {}
            stack = first_run.get("stack") if isinstance(first_run.get("stack"), dict) else first_run
            if isinstance(stack, dict):
                if stack.get("model"):
                    model_id = str(stack["model"])
                if stack.get("servedModel"):
                    served_name = str(stack["servedModel"])
                else:
                    served_name = _infer_served_name(model_id)
                if not quant and stack.get("quant"):
                    quant = str(stack["quant"])
                if not engine_version and stack.get("engineVersion"):
                    engine_version = str(stack["engineVersion"])

        group_entry: dict[str, Any] = {
            "model_id": model_id,
            "served_model_name": served_name,
            "eval_slug": eval_slug,
            "run_ids": [],
            "weights_dir": "",
            "quant": quant,
            "drafter": getattr(args, "drafter", None),
            "drafter_revision": getattr(args, "drafter_revision", None),
            "genie_version": engine_version,
            "bundle_path": str(bpath),
        }
        if load_error:
            group_entry["load_error"] = load_error
        groups.append(group_entry)

    return {
        "provider": "darkmux",
        "site_url": getattr(args, "site_url", DEFAULT_SITE_URL) or DEFAULT_SITE_URL,
        "machine": getattr(args, "machine", DEFAULT_MACHINE) or DEFAULT_MACHINE,
        "genie_version": cli_version or (groups[0]["genie_version"] if groups else ""),
        "groups": groups,
        "runs": [],
    }


def manifest_from_explicit_args(args: argparse.Namespace) -> dict[str, Any]:
    """Build a single-group manifest from explicit CLI flags."""
    run_ids: list[str] = []
    for raw in getattr(args, "run_ids", None) or []:
        for part in str(raw).split(","):
            part = part.strip()
            if part:
                run_ids.append(part)
    if not run_ids:
        raise ValueError("provide --manifest or at least one --run-ids value")

    weights_dir = getattr(args, "weights_dir", None)
    quant = getattr(args, "quant", None)
    engine_version = getattr(args, "engine_version", None)
    if not weights_dir or not quant or not engine_version:
        raise ValueError(
            "explicit run mode requires --weights-dir, --quant, and --engine-version"
        )
    ensure_concrete_weights_dir(weights_dir)

    eval_slug = getattr(args, "eval_slug", None) or "custom-eval"
    model_id = getattr(args, "model_id", None) or Path(weights_dir).name
    return {
        "provider": "darkmux",
        "site_url": getattr(args, "site_url", DEFAULT_SITE_URL) or DEFAULT_SITE_URL,
        "machine": getattr(args, "machine", DEFAULT_MACHINE) or DEFAULT_MACHINE,
        "genie_version": engine_version,
        "groups": [
            {
                "model_id": model_id,
                "served_model_name": _infer_served_name(model_id),
                "eval_slug": eval_slug,
                "run_ids": run_ids,
                "weights_dir": str(weights_dir),
                "quant": quant,
                "drafter": getattr(args, "drafter", None),
                "drafter_revision": getattr(args, "drafter_revision", None),
                "genie_version": engine_version,
            }
        ],
        "runs": [],
    }


def _audit_manifest_groups(
    manifest: dict[str, Any],
    *,
    bundles_dir: Path | None,
    out_dir: Path,
    site_url: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[list[BundleAudit], list[dict[str, Any]], list[list[str]]]:
    """Run dry-run bundle generation (or load offline bundles) and audit every group."""
    groups = manifest.get("groups") or []
    if not groups:
        raise ValueError("manifest contains no (model, eval) groups")

    bundles_out = out_dir / "bundles"
    bundles_out.mkdir(parents=True, exist_ok=True)

    audits: list[BundleAudit] = []
    bundle_payloads: list[dict[str, Any]] = []
    live_commands: list[list[str]] = []

    for grp in groups:
        model_id = str(grp.get("model_id", ""))
        served_name = str(grp.get("served_model_name") or _infer_served_name(model_id))
        eval_slug = str(grp.get("eval_slug", ""))
        run_ids = [str(r) for r in grp.get("run_ids", [])]
        weights_dir = str(grp.get("weights_dir", ""))
        quant = str(grp.get("quant", ""))
        engine_version = str(
            grp.get("genie_version") or manifest.get("genie_version") or ""
        )

        if grp.get("load_error"):
            audits.append(
                BundleAudit(
                    bundle_path=str(grp.get("bundle_path") or ""),
                    eval_slug=eval_slug,
                    model_id=model_id,
                    ok=False,
                    errors=[str(grp["load_error"])],
                )
            )
            bundle_payloads.append({})
            continue

        if run_ids and weights_dir:
            try:
                live_cmd = build_submit_command(
                    run_ids,
                    weights_dir=weights_dir,
                    quant=quant,
                    engine_version=engine_version,
                    site_url=site_url,
                    dry_run=False,
                )
            except ValueError as exc:
                audits.append(
                    BundleAudit(
                        bundle_path=str(grp.get("bundle_path") or ""),
                        eval_slug=eval_slug,
                        model_id=model_id,
                        ok=False,
                        errors=[f"cannot build submit command: {exc}"],
                    )
                )
                bundle_payloads.append({})
                continue
            live_commands.append(live_cmd)

        bundle_path: Path
        cli_output = ""
        explicit_bundle = grp.get("bundle_path")
        if explicit_bundle:
            bundle_path = Path(str(explicit_bundle))
            if not bundle_path.is_file():
                audits.append(
                    BundleAudit(
                        bundle_path=str(bundle_path),
                        eval_slug=eval_slug,
                        model_id=model_id,
                        ok=False,
                        errors=[f"bundle file not found: {bundle_path}"],
                    )
                )
                bundle_payloads.append({})
                continue
            sidecar_log = bundle_path.with_suffix(".log")
            if sidecar_log.is_file():
                cli_output = sidecar_log.read_text(encoding="utf-8", errors="replace")
        elif bundles_dir is not None:
            located = _locate_offline_bundle(bundles_dir, model_id, served_name, eval_slug)
            if located is None:
                audits.append(
                    BundleAudit(
                        bundle_path=str(bundles_dir),
                        eval_slug=eval_slug,
                        model_id=model_id,
                        ok=False,
                        errors=[
                            f"offline bundle not found in {bundles_dir} for "
                            f"({model_id}, {eval_slug})"
                        ],
                    )
                )
                bundle_payloads.append({})
                continue
            bundle_path = located
            sidecar_log = bundle_path.with_suffix(".log")
            if sidecar_log.is_file():
                cli_output = sidecar_log.read_text(encoding="utf-8", errors="replace")
        else:
            bundle_path = bundles_out / (
                f"{_safe_filename(served_name)}__{_safe_filename(eval_slug)}.json"
            )
            try:
                dry_cmd = build_submit_command(
                    run_ids,
                    weights_dir=weights_dir,
                    quant=quant,
                    engine_version=engine_version,
                    site_url=site_url,
                    dry_run=True,
                    out_bundle=str(bundle_path),
                )
            except ValueError as exc:
                audits.append(
                    BundleAudit(
                        bundle_path=str(bundle_path),
                        eval_slug=eval_slug,
                        model_id=model_id,
                        ok=False,
                        errors=[f"cannot build dry-run submit command: {exc}"],
                    )
                )
                bundle_payloads.append({})
                continue
            ok_bin, rc, stdout_txt, stderr_txt = _run_capture(
                dry_cmd, runner=runner, timeout=120
            )
            cli_output = "\n".join(p for p in (stdout_txt, stderr_txt) if p)
            if not ok_bin or rc != 0 or not bundle_path.is_file():
                audits.append(
                    BundleAudit(
                        bundle_path=str(bundle_path),
                        eval_slug=eval_slug,
                        model_id=model_id,
                        ok=False,
                        errors=[
                            f"darkmux lab submit --dry-run failed (exit {rc}): "
                            f"{(stderr_txt or stdout_txt)[:240]}"
                        ],
                    )
                )
                bundle_payloads.append({})
                continue

        try:
            raw_text = bundle_path.read_text(encoding="utf-8")
            bundle_json = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            audits.append(
                BundleAudit(
                    bundle_path=str(bundle_path),
                    eval_slug=eval_slug,
                    model_id=model_id,
                    ok=False,
                    errors=[f"invalid or unreadable bundle: {exc}"],
                )
            )
            bundle_payloads.append({})
            continue

        audit = audit_bundle(
            bundle_json,
            expected_engine=DEFAULT_ENGINE,
            expected_backend=DEFAULT_BACKEND,
            expected_version=engine_version or None,
            expected_quant=quant or None,
            raw_text=raw_text,
            cli_output=cli_output,
            cli_allow_paths=(weights_dir,) if weights_dir else (),
            bundle_path=str(bundle_path),
            eval_slug=eval_slug,
            model_id=model_id,
        )
        audits.append(audit)
        bundle_payloads.append(bundle_json)

    return audits, bundle_payloads, live_commands


def summarize_runs(
    manifest: dict[str, Any],
    *,
    snapshot: SyncSnapshot | None = None,
    bundles_dir: Path | None = None,
    out_dir: Path,
    site_url: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[list[BundleAudit], list[ComparisonRow], bool]:
    """Audit all dry-run bundles, compute medians + leaderboard diffs, and write outputs."""
    resolved_site = site_url or str(manifest.get("site_url") or DEFAULT_SITE_URL)
    out_dir.mkdir(parents=True, exist_ok=True)

    audits, bundle_payloads, live_commands = _audit_manifest_groups(
        manifest,
        bundles_dir=bundles_dir,
        out_dir=out_dir,
        site_url=resolved_site,
        runner=runner,
    )

    groups = manifest.get("groups") or []
    all_records = manifest.get("runs") or []
    comparisons: list[ComparisonRow] = []

    for grp, audit, bundle_json in zip(groups, audits, bundle_payloads):
        model_id = str(grp.get("model_id", ""))
        eval_slug = str(grp.get("eval_slug", ""))
        quant = str(grp.get("quant", ""))
        engine_version = str(
            grp.get("genie_version") or manifest.get("genie_version") or ""
        )
        grp_records = [
            r
            for r in all_records
            if r.get("model_id") == model_id and r.get("eval_slug") == eval_slug
        ]
        passed, total, med_active, med_tps = _extract_bundle_run_metrics(
            bundle_json, grp_records
        )
        prior_genie, top_row = _find_leaderboard_references(
            snapshot, eval_slug, model_id
        )

        delta_active: float | None = None
        delta_tps: float | None = None
        if prior_genie is not None:
            if med_active is not None and prior_genie.active_seconds_median is not None:
                delta_active = round(med_active - prior_genie.active_seconds_median, 2)
            if med_tps is not None and prior_genie.tokens_per_second_median is not None:
                delta_tps = round(med_tps - prior_genie.tokens_per_second_median, 2)

        comparisons.append(
            ComparisonRow(
                eval_slug=eval_slug,
                model_id=model_id,
                quant=quant,
                engine=DEFAULT_ENGINE,
                engine_version=engine_version,
                passed=passed,
                runs=total,
                active_seconds_median=med_active,
                tokens_per_second_median=med_tps,
                audit_ok=audit.ok,
                prior_genie_version=prior_genie.engine_version if prior_genie else None,
                prior_genie_passed=prior_genie.passed if prior_genie else None,
                prior_genie_runs=prior_genie.runs if prior_genie else None,
                prior_genie_active_seconds=(
                    prior_genie.active_seconds_median if prior_genie else None
                ),
                prior_genie_tps=(
                    prior_genie.tokens_per_second_median if prior_genie else None
                ),
                delta_active_seconds=delta_active,
                delta_tps=delta_tps,
                top_leaderboard_engine=top_row.engine if top_row else None,
                top_leaderboard_model=top_row.model if top_row else None,
                top_leaderboard_passed=top_row.passed if top_row else None,
                top_leaderboard_runs=top_row.runs if top_row else None,
                top_leaderboard_active_seconds=(
                    top_row.active_seconds_median if top_row else None
                ),
                top_leaderboard_tps=(
                    top_row.tokens_per_second_median if top_row else None
                ),
            )
        )

    drafter_notes = format_drafter_disclosure(groups)
    (out_dir / "summary.md").write_text(
        render_summary_markdown(comparisons, audits, drafter_notes),
        encoding="utf-8",
    )
    (out_dir / "summary.tsv").write_text(
        render_summary_tsv(comparisons),
        encoding="utf-8",
    )
    upload_script = out_dir / "upload-commands.sh"
    upload_script.write_text(
        render_upload_script(
            live_commands, site_url=resolved_site, drafter_notes=drafter_notes
        ),
        encoding="utf-8",
    )
    upload_script.chmod(0o755)

    all_passed = bool(audits) and all(a.ok for a in audits)
    return audits, comparisons, all_passed


def check_login_prerequisite(
    site_url: str = DEFAULT_SITE_URL,
    *,
    darkmux_home: Path | None = None,
) -> tuple[bool, str]:
    """Check login prerequisite without ever reading, printing, or storing tokens.

    Only verifies whether darkmux's local config directory exists; never opens
    or reads any token file contents.
    """
    dm_dir = darkmux_home or (Path.home() / ".darkmux")
    if not dm_dir.is_dir():
        return (
            False,
            f"darkmux login prerequisite not detected. Run "
            f"`darkmux lab submit login --site {site_url}` interactively in your terminal.",
        )
    return (
        True,
        f"Verify you are logged in for {site_url} via `darkmux lab submit login` "
        f"(tokens are never read, printed, prompted for, or stored by this tool).",
    )


def submit_runs(
    manifest: dict[str, Any],
    *,
    bundles_dir: Path | None = None,
    out_dir: Path,
    confirm_upload: bool = False,
    site_url: str | None = None,
    check_login_fn: Callable[[str], tuple[bool, str]] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> SubmitPlan:
    """Re-audit bundles and refuse live upload unless `confirm_upload=True`."""
    resolved_site = site_url or str(manifest.get("site_url") or DEFAULT_SITE_URL)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = list(manifest.get("groups") or [])
    drafter_notes = format_drafter_disclosure(groups)

    audits, _, live_commands = _audit_manifest_groups(
        manifest,
        bundles_dir=bundles_dir,
        out_dir=out_dir,
        site_url=resolved_site,
        runner=runner,
    )

    login_checker = check_login_fn or (lambda url: check_login_prerequisite(url))
    logged_in, login_msg = login_checker(resolved_site)

    all_clean = bool(audits) and all(a.ok for a in audits)
    if not all_clean:
        return SubmitPlan(
            provider="darkmux",
            site_url=resolved_site,
            dry_run=True,
            confirmed=False,
            logged_in=logged_in,
            refused=True,
            refusal_reason="bundle audit failed (PII leak or metadata error); upload blocked",
            groups=groups,
            audits=audits,
            commands=live_commands,
            published_urls=[],
            drafter_disclosures=drafter_notes,
        )

    if not live_commands:
        return SubmitPlan(
            provider="darkmux",
            site_url=resolved_site,
            dry_run=True,
            confirmed=False,
            logged_in=logged_in,
            refused=True,
            refusal_reason=(
                "no live upload commands available; provide --manifest or --run-ids "
                "with --weights-dir, --quant, and --engine-version"
            ),
            groups=groups,
            audits=audits,
            commands=live_commands,
            published_urls=[],
            drafter_disclosures=drafter_notes,
        )

    if not confirm_upload:
        return SubmitPlan(
            provider="darkmux",
            site_url=resolved_site,
            dry_run=True,
            confirmed=False,
            logged_in=logged_in,
            refused=True,
            refusal_reason=(
                "dry-run preview only; pass --confirm-upload to execute live uploads "
                f"after running `darkmux lab submit login --site {resolved_site}`"
            ),
            groups=groups,
            audits=audits,
            commands=live_commands,
            published_urls=[],
            drafter_disclosures=drafter_notes,
        )

    if not logged_in:
        return SubmitPlan(
            provider="darkmux",
            site_url=resolved_site,
            dry_run=True,
            confirmed=False,
            logged_in=False,
            refused=True,
            refusal_reason=login_msg,
            groups=groups,
            audits=audits,
            commands=live_commands,
            published_urls=[],
            drafter_disclosures=drafter_notes,
        )

    published_urls: list[str] = []
    for cmd in live_commands:
        ok_bin, rc, stdout_txt, stderr_txt = _run_capture(
            cmd, runner=runner, timeout=180
        )
        combined = "\n".join(p for p in (stdout_txt, stderr_txt) if p)
        if not ok_bin or rc != 0:
            auth_hint = ""
            if any(
                tok in combined.lower()
                for tok in ("login", "token", "unauthorized", "401", "not logged")
            ):
                auth_hint = (
                    f" Run `darkmux lab submit login --site {resolved_site}` "
                    "personally in your terminal and retry."
                )
            return SubmitPlan(
                provider="darkmux",
                site_url=resolved_site,
                dry_run=False,
                confirmed=True,
                logged_in=logged_in,
                refused=True,
                refusal_reason=(
                    f"live upload command failed (exit {rc}).{auth_hint}"
                ),
                groups=groups,
                audits=audits,
                commands=live_commands,
                published_urls=published_urls,
                drafter_disclosures=drafter_notes,
            )
        for url in _URL_RE.findall(combined):
            if url not in published_urls:
                published_urls.append(url)

    return SubmitPlan(
        provider="darkmux",
        site_url=resolved_site,
        dry_run=False,
        confirmed=True,
        logged_in=logged_in,
        refused=False,
        refusal_reason=None,
        groups=groups,
        audits=audits,
        commands=live_commands,
        published_urls=published_urls,
        drafter_disclosures=drafter_notes,
    )


def _warn_outdated_darkmux(
    environment: dict[str, Any],
    *,
    context: str = "local",
    stream: Any = None,
) -> None:
    """Emit a single clear warning when `environment` reports an outdated darkmux CLI."""
    if environment.get("darkmux_outdated") is not True:
        return
    inst = environment.get("darkmux_installed_version", "unknown")
    latest = environment.get("darkmux_latest_version", "unknown")
    upgrade_cmd = environment.get("darkmux_upgrade_command", DARKMUX_UPGRADE_COMMAND)
    out = stream or sys.stderr
    if context == "snapshot":
        print(
            f"WARNING: snapshot was synced with outdated darkmux {inst} "
            f"(latest: {latest}). Upgrade first (`{upgrade_cmd}`) and re-run sync "
            f"before executing formal evals.",
            file=out,
        )
    else:
        print(
            f"WARNING: local darkmux {inst} is older than latest release "
            f"{latest}. Upgrade before running formal evals: {upgrade_cmd}",
            file=out,
        )


class DarkmuxProvider(ReportProvider):
    """External evaluation & leaderboard reporting provider for evals.darkmux.com."""

    name = "darkmux"
    description = "Sync, plan, run, audit, and submit Genie evals for evals.darkmux.com."

    def sync(self, args: argparse.Namespace) -> int:
        site_url = (getattr(args, "site_url", None) or DEFAULT_SITE_URL).rstrip("/")
        machine = getattr(args, "machine", None) or DEFAULT_MACHINE
        source_url = getattr(args, "url", None) or f"{site_url}/machines/{machine}"

        snapshot_file = getattr(args, "snapshot_file", None)
        if snapshot_file:
            raw = Path(snapshot_file).read_text(encoding="utf-8")
            page_data = parse_inertia_page(raw)
        else:
            raw = fetch_url_text(source_url)
            page_data = parse_inertia_page(raw)

        snapshot = parse_darkmux_leaderboard(
            page_data, machine=machine, site_url=site_url, source_url=source_url
        )

        if getattr(args, "offline", False):
            snapshot.environment = {"offline": True}
        else:
            fixtures_dir = (
                Path(args.fixtures_dir).expanduser()
                if getattr(args, "fixtures_dir", None)
                else None
            )
            snapshot.environment = probe_local_environment(
                snapshot.current_evals, fixtures_dir=fixtures_dir
            )
            _warn_outdated_darkmux(snapshot.environment, context="local")

        out_path = getattr(args, "out", None)
        payload = json.dumps(snapshot.to_dict(), indent=2) + "\n"
        if out_path:
            out_file = Path(out_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(payload, encoding="utf-8")
            print(
                f"Synced {len(snapshot.current_evals)} current eval(s) "
                f"(of {snapshot.total_evals_seen}) for {snapshot.machine} -> {out_file}"
            )
        else:
            print(payload, end="")
        return 0

    def plan(self, args: argparse.Namespace) -> int:
        snapshot_path = getattr(args, "snapshot", None)
        if snapshot_path:
            raw = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
            snapshot = SyncSnapshot.from_dict(raw)
        else:
            snapshot = SyncSnapshot(
                provider="darkmux",
                site_url=(getattr(args, "site_url", None) or DEFAULT_SITE_URL).rstrip("/"),
                machine=getattr(args, "machine", None) or DEFAULT_MACHINE,
                source_url="",
            )

        model_specs: list[dict[str, Any]] | None = None
        cli_models = getattr(args, "model", None) or []
        if cli_models:
            model_specs = []
            for item in cli_models:
                model_specs.append(
                    {
                        "model_id": item,
                        "quant": getattr(args, "quant", None)
                        or _infer_quant_from_name(item),
                        "drafter": getattr(args, "drafter", None),
                    }
                )

        target_engines: list[str] | None = None
        if getattr(args, "target_engines", None):
            target_engines = [
                e.strip() for e in str(args.target_engines).split(",") if e.strip()
            ]

        eval_filter: list[str] | None = None
        if getattr(args, "evals", None):
            eval_filter = [
                e.strip() for e in str(args.evals).split(",") if e.strip()
            ]

        hf_home = (
            Path(args.hf_home).expanduser()
            if getattr(args, "hf_home", None)
            else None
        )
        run_plan = build_plan(
            snapshot,
            model_specs=model_specs,
            target_engines=target_engines,
            eval_filter=eval_filter,
            replicates=int(getattr(args, "replicates", DEFAULT_REPLICATES)),
            cooldown_secs=int(getattr(args, "cooldown_secs", DEFAULT_COOLDOWN_SECS)),
            clear_cache=bool(getattr(args, "clear_cache", True)),
            hf_home=hf_home,
            genie_version=getattr(args, "engine_version", None) or "",
            serve_host=getattr(args, "serve_host", DEFAULT_SERVE_HOST),
            serve_port=int(getattr(args, "serve_port", DEFAULT_SERVE_PORT)),
            drafter=getattr(args, "drafter", None),
        )

        _warn_outdated_darkmux(snapshot.environment, context="snapshot")

        out_path = getattr(args, "out", None)
        if out_path:
            out_file = Path(out_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(
                json.dumps(run_plan.to_dict(), indent=2) + "\n", encoding="utf-8"
            )

        md = render_plan_markdown(run_plan)
        md_out = getattr(args, "markdown_out", None)
        if md_out:
            Path(md_out).parent.mkdir(parents=True, exist_ok=True)
            Path(md_out).write_text(md, encoding="utf-8")
        print(md, end="")
        return 0

    def run(self, args: argparse.Namespace) -> int:
        plan_path = Path(args.plan)
        run_plan = RunPlan.from_dict(
            json.loads(plan_path.read_text(encoding="utf-8"))
        )
        out_manifest = Path(args.out)
        manifest = execute_plan(
            run_plan,
            out_manifest=out_manifest,
            dry_run=bool(getattr(args, "dry_run", False)),
            profile=getattr(args, "profile", None),
            ready_timeout_secs=int(getattr(args, "ready_timeout_secs", 300)),
        )
        print(
            f"Recorded {len(manifest['runs'])} run(s) across "
            f"{len(manifest['groups'])} group(s) -> {out_manifest}"
        )
        return 0

    def summarize(self, args: argparse.Namespace) -> int:
        bundles_dir = (
            Path(args.bundles_dir) if getattr(args, "bundles_dir", None) else None
        )
        if getattr(args, "manifest", None):
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        elif getattr(args, "run_ids", None):
            manifest = manifest_from_explicit_args(args)
        elif bundles_dir is not None:
            manifest = manifest_from_bundles_dir(bundles_dir, args)
        else:
            manifest = manifest_from_explicit_args(args)

        snapshot: SyncSnapshot | None = None
        if getattr(args, "snapshot", None):
            snapshot = SyncSnapshot.from_dict(
                json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
            )

        out_dir = Path(args.out_dir)

        audits, comparisons, all_passed = summarize_runs(
            manifest,
            snapshot=snapshot,
            bundles_dir=bundles_dir,
            out_dir=out_dir,
            site_url=getattr(args, "site_url", None),
        )
        print(
            f"Summarized {len(comparisons)} group(s) -> {out_dir / 'summary.md'} "
            f"(audit: {'PASS' if all_passed else 'FAIL'})"
        )
        if not all_passed:
            for audit in audits:
                if not audit.ok:
                    print(
                        f"AUDIT FAILED [{audit.eval_slug} / {audit.model_id}]: "
                        f"leaks={audit.pii_leaks} errors={audit.errors}",
                        file=sys.stderr,
                    )
            return 2
        return 0

    def submit(self, args: argparse.Namespace) -> int:
        if getattr(args, "manifest", None):
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        else:
            manifest = manifest_from_explicit_args(args)

        bundles_dir = (
            Path(args.bundles_dir) if getattr(args, "bundles_dir", None) else None
        )
        out_dir = Path(args.out_dir)
        confirm_upload = bool(getattr(args, "confirm_upload", False))
        explicit_dry_run = bool(getattr(args, "dry_run", False))

        plan = submit_runs(
            manifest,
            bundles_dir=bundles_dir,
            out_dir=out_dir,
            confirm_upload=confirm_upload and not explicit_dry_run,
            site_url=getattr(args, "site_url", None),
        )

        print(f"Provider: {plan.provider} | Site: {plan.site_url}")
        print(
            f"Audit: {sum(1 for a in plan.audits if a.ok)}/{len(plan.audits)} clean | "
            f"Confirmed: {plan.confirmed}"
        )
        for cmd in plan.commands:
            prefix = "[uploaded]" if (plan.confirmed and not plan.refused) else "[preview]"
            print(f"{prefix} {shlex.join(cmd)}")
        for url in plan.published_urls:
            print(f"Published: {url}")
        for note in plan.drafter_disclosures:
            print(f"Disclosure: {note}")

        if plan.refused:
            print(f"Notice: {plan.refusal_reason}", file=sys.stderr)
            if explicit_dry_run and all(a.ok for a in plan.audits) and plan.audits:
                return 0
            return 2
        return 0
