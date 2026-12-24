"""Abstract base class for pluggable external leaderboard providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse


class ReportProvider(ABC):
    """Contract implemented by each external evaluation / leaderboard provider."""

    name: str = ""
    description: str = ""

    @abstractmethod
    def sync(self, args: argparse.Namespace) -> int:
        """Fetch current leaderboard evals and probe local environment."""

    @abstractmethod
    def plan(self, args: argparse.Namespace) -> int:
        """Build a hardware- and cache-aware execution plan from a sync snapshot."""

    @abstractmethod
    def run(self, args: argparse.Namespace) -> int:
        """Execute a planned evaluation run sequentially without dropping failures."""

    @abstractmethod
    def summarize(self, args: argparse.Namespace) -> int:
        """Audit dry-run bundles, compute medians, and diff against the leaderboard."""

    @abstractmethod
    def submit(self, args: argparse.Namespace) -> int:
        """Audit and (only with explicit confirmation) submit runs to the leaderboard."""
