"""Provider registry for external evaluation and leaderboard targets."""

from __future__ import annotations

from report.providers.base import ReportProvider
from report.providers.darkmux import DarkmuxProvider

_PROVIDER_REGISTRY: dict[str, type[ReportProvider]] = {
    DarkmuxProvider.name: DarkmuxProvider,
}


def register_provider(provider_cls: type[ReportProvider]) -> None:
    """Register a ReportProvider subclass under its `name`."""
    if not provider_cls.name:
        raise ValueError("provider class must define a non-empty `name`")
    _PROVIDER_REGISTRY[provider_cls.name] = provider_cls


def list_providers() -> list[str]:
    """Return sorted registered provider names."""
    return sorted(_PROVIDER_REGISTRY.keys())


def get_provider(name: str) -> ReportProvider:
    """Instantiate a registered provider by name."""
    if name not in _PROVIDER_REGISTRY:
        available = ", ".join(list_providers())
        raise ValueError(
            f"unknown report provider {name!r}; available providers: {available}"
        )
    return _PROVIDER_REGISTRY[name]()
