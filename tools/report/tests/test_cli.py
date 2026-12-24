"""Deterministic unit tests for tools/report/run.py CLI and provider registry."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from report.providers import get_provider, list_providers, register_provider
from report.providers.base import ReportProvider
import run as report_cli
from tests.test_darkmux_provider import _make_inertia_html


class _DummyProvider(ReportProvider):
    name = "dummy-test"
    description = "Dummy test provider"
    called: list[str] = []

    def sync(self, args: argparse.Namespace) -> int:
        self.called.append("sync")
        return 0

    def plan(self, args: argparse.Namespace) -> int:
        self.called.append("plan")
        return 0

    def run(self, args: argparse.Namespace) -> int:
        self.called.append("run")
        return 0

    def summarize(self, args: argparse.Namespace) -> int:
        self.called.append("summarize")
        return 0

    def submit(self, args: argparse.Namespace) -> int:
        self.called.append("submit")
        return 0


class TestCliAndRegistry(unittest.TestCase):
    def test_default_provider_is_darkmux(self) -> None:
        self.assertIn("darkmux", list_providers())
        parser = report_cli.build_parser()
        args = parser.parse_args(["sync", "--offline"])
        self.assertEqual(args.provider, "darkmux")
        self.assertEqual(args.command, "sync")
        self.assertTrue(args.offline)

    def test_unknown_provider_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_provider("nonexistent-provider")

    def test_subcommand_argument_parsing(self) -> None:
        parser = report_cli.build_parser()

        plan_args = parser.parse_args(
            [
                "--provider",
                "darkmux",
                "plan",
                "--snapshot",
                "snap.json",
                "--model",
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                "--target-engines",
                "splash,tensorfold",
                "--quant",
                "4bit-dynamic",
                "--drafter",
                "incoai/Qwen4-35B-A3B-DFlash2",
                "--replicates",
                "5",
                "--evals",
                "pepper-grinder,salt-shaker",
                "--cooldown-secs",
                "45",
                "--no-clear-cache",
            ]
        )
        self.assertEqual(plan_args.replicates, 5)
        self.assertEqual(plan_args.cooldown_secs, 45)
        self.assertFalse(plan_args.clear_cache)
        self.assertEqual(plan_args.drafter, "incoai/Qwen4-35B-A3B-DFlash2")

        run_args = parser.parse_args(
            ["run", "--plan", "plan.json", "--out", "manifest.json", "--dry-run"]
        )
        self.assertTrue(run_args.dry_run)

        sum_args = parser.parse_args(
            [
                "summarize",
                "--run-ids",
                "r1,r2",
                "--weights-dir",
                "snapshots/abc",
                "--quant",
                "4bit",
                "--engine-version",
                "0.5.0",
                "--out-dir",
                "out",
            ]
        )
        self.assertEqual(sum_args.run_ids, ["r1,r2"])

        sub_args = parser.parse_args(
            ["submit", "--manifest", "manifest.json", "--out-dir", "out"]
        )
        self.assertFalse(sub_args.confirm_upload)
        self.assertFalse(sub_args.dry_run)

    def test_cli_end_to_end_offline_sync_and_provider_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_file = Path(tmp) / "page.html"
            out_json = Path(tmp) / "sync.json"
            html_file.write_text(_make_inertia_html(), encoding="utf-8")

            with mock.patch("sys.stdout", new_callable=io.StringIO):
                rc = report_cli.main(
                    [
                        "sync",
                        "--snapshot-file",
                        str(html_file),
                        "--offline",
                        "--out",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["provider"], "darkmux")
            self.assertEqual(len(data["current_evals"]), 2)

    def test_custom_provider_registration_dispatch(self) -> None:
        _DummyProvider.called = []
        register_provider(_DummyProvider)
        try:
            rc = report_cli.main(["--provider", "dummy-test", "sync", "--offline"])
            self.assertEqual(rc, 0)
            self.assertEqual(_DummyProvider.called, ["sync"])
        finally:
            # Remove test provider from global registry to keep tests isolated.
            from report.providers import _PROVIDER_REGISTRY

            _PROVIDER_REGISTRY.pop("dummy-test", None)

    def test_cli_submit_refuses_without_confirm_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_dir = root / "snapshots" / ("f" * 40)
            snap_dir.mkdir(parents=True)
            (snap_dir / "config.json").write_text("{}", encoding="utf-8")

            bundles_dir = root / "bundles"
            bundles_dir.mkdir()
            (bundles_dir / "m__ev.json").write_text(
                json.dumps(
                    {
                        "formatVersion": "2",
                        "runs": [
                            {
                                "engine": "Genie",
                                "engineBackend": "Metal",
                                "engineVersion": "0.5.0",
                                "weightsHash": "d" * 64,
                                "quant": "4bit",
                                "contextLength": 131072,
                                "passed": True,
                                "activeSeconds": 100.0,
                                "tokensPerSecond": 80.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "provider": "darkmux",
                        "site_url": "https://evals.darkmux.com",
                        "genie_version": "0.5.0",
                        "groups": [
                            {
                                "model_id": "m",
                                "served_model_name": "m",
                                "eval_slug": "ev",
                                "run_ids": ["run-1"],
                                "weights_dir": str(snap_dir),
                                "quant": "4bit",
                                "genie_version": "0.5.0",
                            }
                        ],
                        "runs": [],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch(
                "sys.stderr", new_callable=io.StringIO
            ):
                rc = report_cli.main(
                    [
                        "submit",
                        "--manifest",
                        str(manifest_path),
                        "--bundles-dir",
                        str(bundles_dir),
                        "--out-dir",
                        str(root / "out"),
                    ]
                )
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
