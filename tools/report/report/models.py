"""Structured data models for external evaluation and leaderboard reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LeaderboardRow:
    """Single published leaderboard entry for an evaluation."""

    eval_slug: str
    engine: str
    engine_backend: str
    engine_version: str
    model: str
    quant: str
    weights_hash: str
    passed: int
    runs: int
    active_seconds_median: float | None = None
    tokens_per_second_median: float | None = None
    context_length: int | None = None
    machine_slug: str = ""
    comparable: bool = True
    row_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeaderboardRow:
        return cls(
            eval_slug=str(data.get("eval_slug", "")),
            engine=str(data.get("engine", "")),
            engine_backend=str(data.get("engine_backend", "")),
            engine_version=str(data.get("engine_version", "")),
            model=str(data.get("model", "")),
            quant=str(data.get("quant", "")),
            weights_hash=str(data.get("weights_hash", "")),
            passed=int(data.get("passed", 0)),
            runs=int(data.get("runs", 0)),
            active_seconds_median=(
                float(data["active_seconds_median"])
                if data.get("active_seconds_median") is not None
                else None
            ),
            tokens_per_second_median=(
                float(data["tokens_per_second_median"])
                if data.get("tokens_per_second_median") is not None
                else None
            ),
            context_length=(
                int(data["context_length"])
                if data.get("context_length") is not None
                else None
            ),
            machine_slug=str(data.get("machine_slug", "")),
            comparable=bool(data.get("comparable", True)),
            row_id=str(data.get("row_id", "")),
        )


@dataclass
class EvalSpec:
    """Metadata and leaderboard rows for one current evaluation."""

    slug: str
    eval_slug: str
    title: str
    version: str
    current: bool = True
    repo: str = ""
    commit_sha: str = ""
    kind: str = ""
    language: str = ""
    workloads: list[str] = field(default_factory=list)
    local_checkout: str | None = None
    local_commit: str | None = None
    checkout_matches: bool | None = None
    rows: list[LeaderboardRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rows"] = [row.to_dict() for row in self.rows]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalSpec:
        return cls(
            slug=str(data.get("slug", "")),
            eval_slug=str(data.get("eval_slug", "")),
            title=str(data.get("title", "")),
            version=str(data.get("version", "")),
            current=bool(data.get("current", True)),
            repo=str(data.get("repo", "")),
            commit_sha=str(data.get("commit_sha", "")),
            kind=str(data.get("kind", "")),
            language=str(data.get("language", "")),
            workloads=[str(w) for w in data.get("workloads", [])],
            local_checkout=data.get("local_checkout"),
            local_commit=data.get("local_commit"),
            checkout_matches=data.get("checkout_matches"),
            rows=[LeaderboardRow.from_dict(r) for r in data.get("rows", [])],
        )


@dataclass
class SyncSnapshot:
    """Synced snapshot of an external leaderboard and local environment probes."""

    provider: str
    site_url: str
    machine: str
    source_url: str
    current_evals: list[EvalSpec] = field(default_factory=list)
    total_evals_seen: int = 0
    environment: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "site_url": self.site_url,
            "machine": self.machine,
            "source_url": self.source_url,
            "total_evals_seen": self.total_evals_seen,
            "current_evals": [ev.to_dict() for ev in self.current_evals],
            "environment": dict(self.environment),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SyncSnapshot:
        return cls(
            provider=str(data.get("provider", "")),
            site_url=str(data.get("site_url", "")),
            machine=str(data.get("machine", "")),
            source_url=str(data.get("source_url", "")),
            total_evals_seen=int(data.get("total_evals_seen", 0)),
            current_evals=[
                EvalSpec.from_dict(ev) for ev in data.get("current_evals", [])
            ],
            environment=dict(data.get("environment", {})),
        )


@dataclass
class ModelCandidate:
    """Resolved model checkpoint and feasibility assessment for an eval run."""

    model_id: str
    served_model_name: str
    quant: str
    weights_dir: str
    hf_repo: str = ""
    hf_revision: str | None = None
    weights_bytes: int | None = None
    drafter: str | None = None
    drafter_dir: str | None = None
    drafter_revision: str | None = None
    min_uma_gb: float = 0.0
    min_disk_gb: float = 0.0
    fits_uma: bool = True
    fits_disk: bool = True
    feasible: bool = True
    source: str = "explicit"
    support_status: str = "ready"
    model_type: str | None = None
    leaderboard_engines: list[str] = field(default_factory=list)
    leaderboard_evals: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    extra_serve_args: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCandidate:
        return cls(
            model_id=str(data.get("model_id", "")),
            served_model_name=str(data.get("served_model_name", "")),
            quant=str(data.get("quant", "")),
            weights_dir=str(data.get("weights_dir", "")),
            hf_repo=str(data.get("hf_repo", "")),
            hf_revision=data.get("hf_revision"),
            weights_bytes=(
                int(data["weights_bytes"])
                if data.get("weights_bytes") is not None
                else None
            ),
            drafter=data.get("drafter"),
            drafter_dir=data.get("drafter_dir"),
            drafter_revision=data.get("drafter_revision"),
            min_uma_gb=float(data.get("min_uma_gb", 0.0)),
            min_disk_gb=float(data.get("min_disk_gb", 0.0)),
            fits_uma=bool(data.get("fits_uma", True)),
            fits_disk=bool(data.get("fits_disk", True)),
            feasible=bool(data.get("feasible", True)),
            source=str(data.get("source", "explicit")),
            support_status=str(data.get("support_status", "ready")),
            model_type=(
                str(data["model_type"])
                if data.get("model_type") is not None
                else None
            ),
            leaderboard_engines=[str(e) for e in data.get("leaderboard_engines", [])],
            leaderboard_evals=[str(e) for e in data.get("leaderboard_evals", [])],
            notes=[str(n) for n in data.get("notes", [])],
            extra_serve_args=[str(a) for a in data.get("extra_serve_args", [])],
        )


@dataclass
class RunPlan:
    """Machine-readable plan for sequential cold-start evaluation runs."""

    provider: str
    machine: str
    genie_version: str
    host_uma_gb: float
    free_disk_gb: float
    cooldown_secs: int = 30
    clear_cache: bool = True
    replicates: int = 3
    serve_host: str = "127.0.0.1"
    serve_port: int = 8000
    site_url: str = "https://evals.darkmux.com"
    models: list[ModelCandidate] = field(default_factory=list)
    evals: list[str] = field(default_factory=list)
    eval_workloads: dict[str, list[str]] = field(default_factory=dict)
    total_scheduled_runs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "machine": self.machine,
            "genie_version": self.genie_version,
            "host_uma_gb": round(self.host_uma_gb, 2),
            "free_disk_gb": round(self.free_disk_gb, 2),
            "cooldown_secs": self.cooldown_secs,
            "clear_cache": self.clear_cache,
            "replicates": self.replicates,
            "serve_host": self.serve_host,
            "serve_port": self.serve_port,
            "site_url": self.site_url,
            "models": [m.to_dict() for m in self.models],
            "evals": list(self.evals),
            "eval_workloads": {k: list(v) for k, v in self.eval_workloads.items()},
            "total_scheduled_runs": self.total_scheduled_runs,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunPlan:
        return cls(
            provider=str(data.get("provider", "")),
            machine=str(data.get("machine", "")),
            genie_version=str(data.get("genie_version", "")),
            host_uma_gb=float(data.get("host_uma_gb", 0.0)),
            free_disk_gb=float(data.get("free_disk_gb", 0.0)),
            cooldown_secs=int(data.get("cooldown_secs", 30)),
            clear_cache=bool(data.get("clear_cache", True)),
            replicates=int(data.get("replicates", 3)),
            serve_host=str(data.get("serve_host", "127.0.0.1")),
            serve_port=int(data.get("serve_port", 8000)),
            site_url=str(data.get("site_url", "https://evals.darkmux.com")),
            models=[ModelCandidate.from_dict(m) for m in data.get("models", [])],
            evals=[str(e) for e in data.get("evals", [])],
            eval_workloads={
                str(k): [str(w) for w in v]
                for k, v in data.get("eval_workloads", {}).items()
            },
            total_scheduled_runs=int(data.get("total_scheduled_runs", 0)),
        )


@dataclass
class RunRecord:
    """Single formal evaluation replicate record (pass or fail; never dropped)."""

    model_id: str
    served_model_name: str
    eval_slug: str
    workload: str
    replicate_index: int
    run_id: str
    status: str
    exit_code: int
    weights_dir: str
    quant: str
    genie_version: str
    drafter: str | None = None
    drafter_revision: str | None = None
    command: list[str] = field(default_factory=list)
    active_seconds: float | None = None
    tokens_per_second: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        return cls(
            model_id=str(data.get("model_id", "")),
            served_model_name=str(data.get("served_model_name", "")),
            eval_slug=str(data.get("eval_slug", "")),
            workload=str(data.get("workload", "")),
            replicate_index=int(data.get("replicate_index", 0)),
            run_id=str(data.get("run_id", "")),
            status=str(data.get("status", "")),
            exit_code=int(data.get("exit_code", 0)),
            weights_dir=str(data.get("weights_dir", "")),
            quant=str(data.get("quant", "")),
            genie_version=str(data.get("genie_version", "")),
            drafter=data.get("drafter"),
            drafter_revision=data.get("drafter_revision"),
            command=[str(c) for c in data.get("command", [])],
            active_seconds=(
                float(data["active_seconds"])
                if data.get("active_seconds") is not None
                else None
            ),
            tokens_per_second=(
                float(data["tokens_per_second"])
                if data.get("tokens_per_second") is not None
                else None
            ),
            notes=str(data.get("notes", "")),
        )


@dataclass
class BundleAudit:
    """Audit outcome for a single dry-run submission bundle."""

    bundle_path: str
    eval_slug: str
    model_id: str
    ok: bool
    format_version: str | None = None
    engine: str | None = None
    engine_backend: str | None = None
    engine_version: str | None = None
    weights_hash: str | None = None
    quant: str | None = None
    context_length: int | None = None
    not_reported: list[str] = field(default_factory=list)
    pii_leaks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComparisonRow:
    """Side-by-side summary comparing local runs against the synced leaderboard."""

    eval_slug: str
    model_id: str
    quant: str
    engine: str
    engine_version: str
    passed: int
    runs: int
    active_seconds_median: float | None = None
    tokens_per_second_median: float | None = None
    audit_ok: bool = True
    prior_genie_version: str | None = None
    prior_genie_passed: int | None = None
    prior_genie_runs: int | None = None
    prior_genie_active_seconds: float | None = None
    prior_genie_tps: float | None = None
    delta_active_seconds: float | None = None
    delta_tps: float | None = None
    top_leaderboard_engine: str | None = None
    top_leaderboard_model: str | None = None
    top_leaderboard_passed: int | None = None
    top_leaderboard_runs: int | None = None
    top_leaderboard_active_seconds: float | None = None
    top_leaderboard_tps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubmitPlan:
    """Audit-gated submission plan and execution result."""

    provider: str
    site_url: str
    dry_run: bool
    confirmed: bool
    logged_in: bool
    refused: bool = False
    refusal_reason: str | None = None
    groups: list[dict[str, Any]] = field(default_factory=list)
    audits: list[BundleAudit] = field(default_factory=list)
    commands: list[list[str]] = field(default_factory=list)
    published_urls: list[str] = field(default_factory=list)
    drafter_disclosures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "site_url": self.site_url,
            "dry_run": self.dry_run,
            "confirmed": self.confirmed,
            "logged_in": self.logged_in,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "groups": list(self.groups),
            "audits": [a.to_dict() for a in self.audits],
            "commands": [list(cmd) for cmd in self.commands],
            "published_urls": list(self.published_urls),
            "drafter_disclosures": list(self.drafter_disclosures),
        }
