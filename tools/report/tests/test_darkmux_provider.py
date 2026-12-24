"""Deterministic unit tests for the darkmux leaderboard provider."""

from __future__ import annotations

import html
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from report.models import SyncSnapshot
from report.providers.darkmux import (
    DARKMUX_UPGRADE_COMMAND,
    build_plan,
    build_submit_command,
    discover_leaderboard_models,
    discover_supported_genie_model_types,
    execute_plan,
    format_drafter_disclosure,
    is_version_outdated,
    parse_darkmux_leaderboard,
    parse_inertia_page,
    parse_semver_tuple,
    probe_local_environment,
    render_plan_markdown,
    resolve_hf_snapshot_dir,
    submit_runs,
    summarize_runs,
    verify_served_model,
)

VALID_HASH = "c" * 64


def _make_inertia_html() -> str:
    payload = {
        "component": "Machines/Show",
        "props": {
            "machine": {"slug": "apple-m5-max", "label": "Apple M5 Max"},
            "evals": [
                {
                    "eval": {
                        "slug": "pepper-grinder-2-3",
                        "evalSlug": "pepper-grinder",
                        "title": "Pepper Grinder",
                        "version": "2.3",
                        "current": True,
                        "repo": "kstrat2001/pepper-grinder",
                        "commitSha": "ffb6216e4af8d3a8a38cdf3f96322f43b3185d45",
                        "kind": "coding",
                        "language": "js",
                    },
                    "rows": [
                        {
                            "rowId": "row-genie-prior",
                            "engine": "Genie",
                            "engineBackend": "Metal",
                            "engineVersion": "0.4.0",
                            "model": "Qwen4-35B-A3B-genie",
                            "quant": "4bit-dynamic",
                            "weightsHash": "2" * 64,
                            "runs": 3,
                            "passed": 3,
                            "activeSeconds": {"median": 306.8, "min": None, "max": None},
                            "tokensPerSecond": {"median": 109.7, "min": None, "max": None},
                            "contextLength": 262144,
                        },
                        {
                            "rowId": "row-other",
                            "engine": "mlx-serve",
                            "engineBackend": "MLX",
                            "engineVersion": "26.10.3",
                            "model": "OtherModel",
                            "quant": "4bit",
                            "weightsHash": "3" * 64,
                            "runs": 3,
                            "passed": 3,
                            "activeSeconds": {"median": 280.0, "min": None, "max": None},
                            "tokensPerSecond": {"median": 120.0, "min": None, "max": None},
                            "contextLength": 262144,
                        },
                    ],
                },
                {
                    "eval": {
                        "slug": "pepper-grinder-2-0",
                        "evalSlug": "pepper-grinder",
                        "title": "Pepper Grinder Legacy",
                        "version": "2.0",
                        "current": False,
                        "repo": "kstrat2001/pepper-grinder",
                        "commitSha": "0000000000000000000000000000000000000000",
                    },
                    "rows": [],
                },
                {
                    "eval": {
                        "slug": "salt-shaker-1-3",
                        "evalSlug": "salt-shaker",
                        "title": "Salt Shaker",
                        "version": "1.3",
                        "current": True,
                        "repo": "kstrat2001/salt-shaker",
                        "commitSha": "71acd9a27d3a0c26fb33946f0cd55b8d85e190c3",
                        "kind": "coding",
                    },
                    "rows": [],
                },
            ],
        },
    }
    encoded = html.escape(json.dumps(payload), quote=True)
    return f'<!doctype html><html><body><div id="app" data-page="{encoded}"></div></body></html>'


def _create_fake_hf_snapshot(hub_root: Path, org: str, repo: str, rev: str) -> Path:
    model_root = hub_root / f"models--{org}--{repo}"
    refs = model_root / "refs"
    snap = model_root / "snapshots" / rev
    refs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(rev + "\n", encoding="utf-8")
    (snap / "config.json").write_text('{"model_type":"qwen4_moe"}\n', encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"\x00" * 1024)
    return snap


class TestInertiaSync(unittest.TestCase):
    def test_parses_inertia_html_and_filters_current_evals(self) -> None:
        page = parse_inertia_page(_make_inertia_html())
        snapshot = parse_darkmux_leaderboard(page)
        self.assertEqual(snapshot.provider, "darkmux")
        self.assertEqual(snapshot.machine, "apple-m5-max")
        self.assertEqual(snapshot.total_evals_seen, 3)
        self.assertEqual(len(snapshot.current_evals), 2)
        slugs = [ev.eval_slug for ev in snapshot.current_evals]
        self.assertEqual(slugs, ["pepper-grinder", "salt-shaker"])

        pg = snapshot.current_evals[0]
        self.assertEqual(pg.version, "2.3")
        self.assertEqual(pg.repo, "kstrat2001/pepper-grinder")
        self.assertEqual(pg.commit_sha, "ffb6216e4af8d3a8a38cdf3f96322f43b3185d45")
        self.assertEqual(len(pg.rows), 2)
        self.assertEqual(pg.rows[0].engine, "Genie")
        self.assertEqual(pg.rows[0].engine_version, "0.4.0")
        self.assertEqual(pg.rows[0].active_seconds_median, 306.8)
        self.assertEqual(pg.rows[0].tokens_per_second_median, 109.7)

    def test_parses_unwrapped_inertia_props_json(self) -> None:
        page = parse_inertia_page(_make_inertia_html())
        unwrapped_props = page["props"]
        snapshot = parse_darkmux_leaderboard(unwrapped_props)
        self.assertEqual(snapshot.machine, "apple-m5-max")
        self.assertEqual(snapshot.total_evals_seen, 3)
        self.assertEqual(len(snapshot.current_evals), 2)

    def test_detects_outdated_local_darkmux_version(self) -> None:
        self.assertEqual(parse_semver_tuple("darkmux 5.13.2 (release abc)"), (5, 13, 2))
        self.assertEqual(parse_semver_tuple("v5.14.0"), (5, 14, 0))
        self.assertTrue(is_version_outdated("5.13.2", "v5.14.0"))
        self.assertFalse(is_version_outdated("5.14.0", "v5.14.0"))
        self.assertFalse(is_version_outdated("5.15.0", "v5.14.0"))

        def fake_runner(cmd, **_kwargs):
            if cmd == ["darkmux", "--version"]:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="darkmux 5.13.2 (release abc123)\n", stderr=""
                )
            if cmd == ["darkmux", "lab", "doctor"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
            if cmd == ["genie", "--version"]:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="genie 0.8.2 (1275a577)\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        env = probe_local_environment(
            [],
            runner=fake_runner,
            fetch_latest_fn=lambda: "5.14.0",
        )
        self.assertEqual(env["darkmux_installed_version"], "5.13.2")
        self.assertEqual(env["darkmux_latest_version"], "5.14.0")
        self.assertTrue(env["darkmux_outdated"])
        self.assertEqual(env["darkmux_upgrade_command"], DARKMUX_UPGRADE_COMMAND)

        env_fresh = probe_local_environment(
            [],
            runner=fake_runner,
            fetch_latest_fn=lambda: "5.13.2",
        )
        self.assertFalse(env_fresh["darkmux_outdated"])

        # Unparsable non-SemVer version output normalizes to "" instead of leaking raw text.
        def unparsable_runner(cmd, **_kwargs):
            if cmd == ["darkmux", "--version"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="darkmux dev-build\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        env_unparsable = probe_local_environment(
            [],
            runner=unparsable_runner,
            fetch_latest_fn=lambda: "5.14.0",
        )
        self.assertEqual(env_unparsable["darkmux_installed_version"], "")
        self.assertIsNone(env_unparsable["darkmux_outdated"])


class TestHfSnapshotResolution(unittest.TestCase):
    def test_resolves_exact_snapshot_and_refuses_parent_models_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            rev = "1111222233334444555566667777888899990000"
            expected_snap = _create_fake_hf_snapshot(
                hub, "gpustack", "Qwen4-35B-A3B-MLX-4bit-dynamic", rev
            )

            resolved, resolved_rev = resolve_hf_snapshot_dir(
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic", hf_home=Path(tmp)
            )
            self.assertEqual(resolved, expected_snap.resolve())
            self.assertEqual(resolved_rev, rev)

            parent_dir = hub / "models--gpustack--Qwen4-35B-A3B-MLX-4bit-dynamic"
            with self.assertRaises(ValueError):
                resolve_hf_snapshot_dir(str(parent_dir))

            with self.assertRaises(ValueError):
                build_submit_command(
                    ["run-1"],
                    weights_dir=str(parent_dir),
                    quant="4bit-dynamic",
                    engine_version="0.5.0",
                )


class TestPlanAndRun(unittest.TestCase):
    def test_plan_generation_and_markdown_table(self) -> None:
        snapshot = parse_darkmux_leaderboard(parse_inertia_page(_make_inertia_html()))
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            q4_rev = "aaaa1111bbbb2222cccc3333dddd4444eeee5555"
            q38_rev = "bbbb1111cccc2222dddd3333eeee4444ffff5555"
            draft_rev = "dddd9999eeee8888ffff7777aaaa6666bbbb5555"
            q4_snap = _create_fake_hf_snapshot(
                hub, "gpustack", "Qwen4-35B-A3B-MLX-4bit-dynamic", q4_rev
            )
            _create_fake_hf_snapshot(hub, "mlx-community", "Qwen3.8-27B-4bit", q38_rev)
            _create_fake_hf_snapshot(hub, "incoai", "Qwen4-35B-A3B-DFlash2", draft_rev)

            plan = build_plan(
                snapshot,
                model_specs=[
                    {
                        "model_id": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                        "quant": "4bit-dynamic",
                        "drafter": "incoai/Qwen4-35B-A3B-DFlash2",
                        "min_uma_gb": 48.0,
                        "min_disk_gb": 45.0,
                    }
                ],
                eval_filter=["pepper-grinder"],
                replicates=3,
                cooldown_secs=30,
                clear_cache=True,
                hf_home=Path(tmp),
                host_uma_gb=128.0,
                free_disk_gb=250.0,
                genie_version="0.5.0",
            )
            self.assertEqual(len(plan.models), 1)
            self.assertTrue(plan.models[0].feasible)
            self.assertEqual(plan.models[0].weights_dir, str(q4_snap.resolve()))
            self.assertEqual(plan.models[0].drafter_revision, draft_rev)
            self.assertEqual(plan.total_scheduled_runs, 3)

            md = render_plan_markdown(plan)
            self.assertIn("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic", md)
            self.assertIn(draft_rev[:12], md)
            self.assertIn("Total scheduled runs", md)

            # Negative control: insufficient UMA marks model infeasible.
            tight_plan = build_plan(
                snapshot,
                model_specs=[
                    {
                        "model_id": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                        "quant": "4bit-dynamic",
                        "min_uma_gb": 48.0,
                        "min_disk_gb": 45.0,
                    }
                ],
                eval_filter=["pepper-grinder"],
                hf_home=Path(tmp),
                host_uma_gb=16.0,
                free_disk_gb=250.0,
                genie_version="0.5.0",
            )
            self.assertFalse(tight_plan.models[0].fits_uma)
            self.assertFalse(tight_plan.models[0].feasible)
            self.assertEqual(tight_plan.models[0].support_status, "resource_limited")

    def test_plan_discovers_leaderboard_models_and_flags_bringup_candidates(self) -> None:
        snapshot = parse_darkmux_leaderboard(parse_inertia_page(_make_inertia_html()))
        supported = discover_supported_genie_model_types()
        self.assertIn("qwen4_moe", supported)
        self.assertIn("qwen3_5", supported)

        discovered = discover_leaderboard_models(snapshot)
        self.assertEqual(
            [d["model_id"] for d in discovered],
            ["Qwen4-35B-A3B-genie", "OtherModel"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            q4_rev = "aaaa1111bbbb2222cccc3333dddd4444eeee5555"
            _create_fake_hf_snapshot(
                hub, "gpustack", "Qwen4-35B-A3B-MLX-4bit-dynamic", q4_rev
            )
            # Unsupported model_type cached locally -> bringup_candidate.
            llama_snap = _create_fake_hf_snapshot(
                hub, "meta-llama", "Llama-3-8B-4bit", "1111" * 10
            )
            (llama_snap / "config.json").write_text(
                '{"model_type":"llama"}\n', encoding="utf-8"
            )

            # Dynamic leaderboard discovery without hardcoded defaults:
            plan = build_plan(
                snapshot,
                hf_home=Path(tmp),
                host_uma_gb=128.0,
                free_disk_gb=250.0,
                genie_version="0.8.2",
            )
            by_id = {m.model_id: m for m in plan.models}
            self.assertIn("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic", by_id)
            q4 = by_id["gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic"]
            self.assertEqual(q4.source, "leaderboard")
            self.assertEqual(q4.support_status, "ready")
            self.assertEqual(q4.model_type, "qwen4_moe")
            self.assertTrue(q4.feasible)

            other = by_id["OtherModel"]
            self.assertEqual(other.support_status, "needs_mapping_or_bringup")
            self.assertFalse(other.feasible)

            md = render_plan_markdown(plan)
            self.assertIn("Leaderboard Alignment & Bring-Up Candidates", md)
            self.assertIn("OtherModel", md)

            # Explicit unsupported model_type -> bringup_candidate.
            bringup_plan = build_plan(
                snapshot,
                model_specs=[{"model_id": "meta-llama/Llama-3-8B-4bit", "quant": "4bit"}],
                hf_home=Path(tmp),
                host_uma_gb=128.0,
                free_disk_gb=250.0,
                genie_version="0.8.2",
            )
            self.assertEqual(bringup_plan.models[0].support_status, "bringup_candidate")
            self.assertFalse(bringup_plan.models[0].feasible)

            # Target-engine filtering narrows discovered models and evals.
            filtered = build_plan(
                snapshot,
                target_engines=["mlx-serve"],
                hf_home=Path(tmp),
                host_uma_gb=128.0,
                free_disk_gb=250.0,
                genie_version="0.8.2",
            )
            self.assertEqual([m.model_id for m in filtered.models], ["OtherModel"])
            self.assertEqual(filtered.evals, ["pepper-grinder"])

            # Empty snapshot with no --model fails cleanly instead of using a locked list.
            empty_snap = SyncSnapshot(
                provider="darkmux",
                site_url="https://evals.darkmux.com",
                machine="apple-m5-max",
                source_url="",
            )
            with self.assertRaises(ValueError):
                build_plan(empty_snap, hf_home=Path(tmp))

            # Unmatched --target-engines warns instead of silently falling back.
            from unittest import mock

            with mock.patch("sys.stderr", new_callable=io.StringIO) as err_buf:
                build_plan(
                    snapshot,
                    model_specs=[
                        {"model_id": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic", "quant": "4bit-dynamic"}
                    ],
                    target_engines=["nonexistent-engine"],
                    hf_home=Path(tmp),
                    host_uma_gb=128.0,
                    free_disk_gb=250.0,
                )
            self.assertIn("matched no eval rows", err_buf.getvalue())

            # Family matching refuses aligning mismatched bit-width quant (e.g. 8bit vs 4bit).
            mismatched_snap = SyncSnapshot.from_dict(snapshot.to_dict())
            mismatched_snap.current_evals[0].rows[0].quant = "8bit"
            mismatched_plan = build_plan(
                mismatched_snap,
                target_engines=["Genie"],
                hf_home=Path(tmp),
                host_uma_gb=128.0,
                free_disk_gb=250.0,
            )
            self.assertEqual(mismatched_plan.models[0].support_status, "needs_mapping_or_bringup")
            self.assertFalse(mismatched_plan.models[0].feasible)

            # Empty 0-byte snapshot dir cannot silently pass UMA check.
            empty_dir = Path(tmp) / "empty-snap"
            empty_dir.mkdir()
            empty_plan = build_plan(
                snapshot,
                model_specs=[{"model_id": str(empty_dir), "quant": "4bit"}],
                eval_filter=["pepper-grinder"],
                hf_home=Path(tmp),
                host_uma_gb=128.0,
                free_disk_gb=250.0,
            )
            self.assertFalse(empty_plan.models[0].feasible)
            self.assertTrue(any("0 bytes" in n for n in empty_plan.models[0].notes))

    def test_run_dry_run_commands_and_zero_dropped_failed_runs(self) -> None:
        snapshot = parse_darkmux_leaderboard(parse_inertia_page(_make_inertia_html()))
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            q4_rev = "1234" * 10
            _create_fake_hf_snapshot(
                hub, "gpustack", "Qwen4-35B-A3B-MLX-4bit-dynamic", q4_rev
            )
            plan = build_plan(
                snapshot,
                model_specs=[
                    {
                        "model_id": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                        "quant": "4bit-dynamic",
                        "min_uma_gb": 48.0,
                        "min_disk_gb": 45.0,
                    }
                ],
                eval_filter=["pepper-grinder"],
                replicates=3,
                cooldown_secs=30,
                clear_cache=True,
                hf_home=Path(tmp),
                host_uma_gb=128.0,
                free_disk_gb=250.0,
                genie_version="0.5.0",
            )

            buf = io.StringIO()
            manifest_path = Path(tmp) / "dry-manifest.json"
            dry_manifest = execute_plan(
                plan, out_manifest=manifest_path, dry_run=True, stream=buf
            )
            output = buf.getvalue()
            self.assertIn("genie stop", output)
            self.assertIn("genie cache rm --all --yes", output)
            self.assertIn("cooldown 30s", output)
            self.assertIn("genie serve --model", output)
            self.assertIn("darkmux lab run pepper-grinder", output)
            self.assertEqual(len(dry_manifest["runs"]), 3)

            # Live-mock test: second replicate fails; MUST still be recorded!
            sleep_calls: list[float] = []
            lab_attempt = {"n": 0}

            def fake_runner(cmd, **_kwargs):
                if cmd[:3] == ["darkmux", "lab", "run"]:
                    lab_attempt["n"] += 1
                    idx = lab_attempt["n"]
                    rc = 1 if idx == 2 else 0
                    return subprocess.CompletedProcess(
                        cmd, rc, stdout=f"run_id: run-live-00{idx}\n", stderr=""
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

            class FakeProc:
                def terminate(self) -> None:
                    return

                def wait(self, timeout: int = 15) -> int:
                    return 0

                def kill(self) -> None:
                    return

            live_manifest_path = Path(tmp) / "live-manifest.json"
            live_manifest = execute_plan(
                plan,
                out_manifest=live_manifest_path,
                dry_run=False,
                runner=fake_runner,
                popen_fn=lambda *a, **k: FakeProc(),
                sleep_fn=lambda s: sleep_calls.append(s),
                poll_ready_fn=lambda h, p, t: True,
                stream=io.StringIO(),
            )
            self.assertEqual(sleep_calls, [30.0])
            self.assertEqual(
                live_manifest["groups"][0]["run_ids"],
                ["run-live-001", "run-live-002", "run-live-003"],
            )
            statuses = [r["status"] for r in live_manifest["runs"]]
            self.assertEqual(statuses, ["passed", "failed", "passed"])

    def test_execute_plan_fails_fast_on_infeasible_models_and_persists_partial_runs(self) -> None:
        from unittest import mock

        snapshot = parse_darkmux_leaderboard(parse_inertia_page(_make_inertia_html()))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "hub"
            _create_fake_hf_snapshot(
                hub, "gpustack", "Qwen4-35B-A3B-MLX-4bit-dynamic", "1234" * 10
            )
            # 1. Zero feasible models in non-dry-run mode raises RuntimeError.
            infeasible_plan = build_plan(
                snapshot,
                model_specs=[
                    {
                        "model_id": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                        "quant": "4bit-dynamic",
                        "min_uma_gb": 512.0,
                    }
                ],
                eval_filter=["pepper-grinder"],
                hf_home=root,
                host_uma_gb=64.0,
                free_disk_gb=250.0,
                genie_version="0.8.2",
            )
            with self.assertRaises(RuntimeError):
                execute_plan(
                    infeasible_plan,
                    out_manifest=root / "none.json",
                    dry_run=False,
                )

            # 2. Mid-plan failure (eval #2 readiness timeout) persists eval #1 runs
            #    and redirects server stderr to a file (not subprocess.PIPE).
            two_eval_plan = build_plan(
                snapshot,
                model_specs=[
                    {
                        "model_id": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                        "quant": "4bit-dynamic",
                    }
                ],
                eval_filter=["pepper-grinder", "salt-shaker"],
                replicates=2,
                cooldown_secs=0,
                hf_home=root,
                host_uma_gb=128.0,
                free_disk_gb=250.0,
                genie_version="0.8.2",
            )

            seen_stderr: list[object] = []
            ready_calls = {"n": 0}
            run_counter = {"n": 0}

            def fake_runner(cmd, **_kwargs):
                if cmd[:3] == ["darkmux", "lab", "run"]:
                    run_counter["n"] += 1
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=f"run_id: run-ok-00{run_counter['n']}\n", stderr=""
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

            class FakeProc:
                def terminate(self) -> None:
                    return

                def wait(self, timeout: int = 15) -> int:
                    return 0

                def kill(self) -> None:
                    return

            def spy_popen(cmd, **kwargs):
                seen_stderr.append(kwargs.get("stderr"))
                return FakeProc()

            def flaky_ready(_h, _p, _t):
                ready_calls["n"] += 1
                return ready_calls["n"] == 1

            partial_manifest = root / "partial-manifest.json"
            with self.assertRaises(RuntimeError):
                execute_plan(
                    two_eval_plan,
                    out_manifest=partial_manifest,
                    dry_run=False,
                    runner=fake_runner,
                    popen_fn=spy_popen,
                    sleep_fn=lambda _s: None,
                    poll_ready_fn=flaky_ready,
                    stream=io.StringIO(),
                )

            # Stderr was redirected to real file handles (never subprocess.PIPE) and closed.
            self.assertEqual(len(seen_stderr), 2)
            for fh in seen_stderr:
                self.assertNotEqual(fh, subprocess.PIPE)
                self.assertTrue(getattr(fh, "closed", False))

            # Eval #1 runs were persisted on disk with aborted=True.
            self.assertTrue(partial_manifest.is_file())
            saved = json.loads(partial_manifest.read_text(encoding="utf-8"))
            self.assertTrue(saved["aborted"])
            self.assertEqual(len(saved["runs"]), 2)
            self.assertEqual(saved["groups"][0]["run_ids"], ["run-ok-001", "run-ok-002"])

            # 3. verify_served_model rejects stale server serving a different model ID.
            class FakeResp:
                status = 200

                def __init__(self, body: str) -> None:
                    self._body = body.encode("utf-8")

                def read(self) -> bytes:
                    return self._body

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            with mock.patch(
                "urllib.request.urlopen",
                return_value=FakeResp('{"data": [{"id": "wrong-model"}]}'),
            ):
                self.assertFalse(verify_served_model("127.0.0.1", 8000, "qwen4-35b-a3b"))

            with mock.patch(
                "urllib.request.urlopen",
                return_value=FakeResp('{"data": [{"id": "qwen4-35b-a3b"}]}'),
            ):
                self.assertTrue(verify_served_model("127.0.0.1", 8000, "qwen4-35b-a3b"))


class TestSummarizeAndSubmit(unittest.TestCase):
    def _setup_manifest_and_bundle(
        self,
        tmp_path: Path,
        *,
        drafter: str | None = None,
        drafter_rev: str | None = None,
        bundle_override: dict | None = None,
    ) -> tuple[dict, SyncSnapshot, Path]:
        snapshot = parse_darkmux_leaderboard(parse_inertia_page(_make_inertia_html()))
        snap_dir = tmp_path / "snapshots" / ("e" * 40)
        snap_dir.mkdir(parents=True, exist_ok=True)
        (snap_dir / "config.json").write_text("{}", encoding="utf-8")

        manifest = {
            "provider": "darkmux",
            "site_url": "https://evals.darkmux.com",
            "machine": "apple-m5-max",
            "genie_version": "0.5.0",
            "groups": [
                {
                    "model_id": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                    "served_model_name": "qwen4-35b-a3b",
                    "eval_slug": "pepper-grinder",
                    "run_ids": ["run-101", "run-102", "run-103"],
                    "weights_dir": str(snap_dir),
                    "quant": "4bit-dynamic",
                    "drafter": drafter,
                    "drafter_revision": drafter_rev,
                    "genie_version": "0.5.0",
                }
            ],
            "runs": [],
        }

        bundles_dir = tmp_path / "bundles"
        bundles_dir.mkdir(parents=True, exist_ok=True)
        bundle_data = bundle_override or {
            "formatVersion": "2",
            "runs": [
                {
                    "runId": "run-101",
                    "engine": "Genie",
                    "engineBackend": "Metal",
                    "engineVersion": "0.5.0",
                    "weightsHash": VALID_HASH,
                    "quant": "4bit-dynamic",
                    "contextLength": 262144,
                    "passed": True,
                    "activeSeconds": 250.0,
                    "tokensPerSecond": 130.0,
                },
                {
                    "runId": "run-102",
                    "engine": "Genie",
                    "engineBackend": "Metal",
                    "engineVersion": "0.5.0",
                    "weightsHash": VALID_HASH,
                    "quant": "4bit-dynamic",
                    "contextLength": 262144,
                    "passed": True,
                    "activeSeconds": 260.0,
                    "tokensPerSecond": 125.0,
                },
                {
                    "runId": "run-103",
                    "engine": "Genie",
                    "engineBackend": "Metal",
                    "engineVersion": "0.5.0",
                    "weightsHash": VALID_HASH,
                    "quant": "4bit-dynamic",
                    "contextLength": 262144,
                    "passed": False,
                    "activeSeconds": 310.0,
                    "tokensPerSecond": 115.0,
                },
            ],
        }
        bundle_file = bundles_dir / "qwen4-35b-a3b__pepper-grinder.json"
        bundle_file.write_text(json.dumps(bundle_data, indent=2), encoding="utf-8")
        bundle_file.with_suffix(".log").write_text(
            "not reported: kvCacheDtype\n", encoding="utf-8"
        )
        return manifest, snapshot, bundles_dir

    def test_summarize_computes_medians_diffs_and_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, snapshot, bundles_dir = self._setup_manifest_and_bundle(root)
            out_dir = root / "summary"

            audits, comparisons, all_passed = summarize_runs(
                manifest,
                snapshot=snapshot,
                bundles_dir=bundles_dir,
                out_dir=out_dir,
            )
            self.assertTrue(all_passed)
            self.assertEqual(len(audits), 1)
            self.assertEqual(len(comparisons), 1)
            comp = comparisons[0]
            self.assertEqual(comp.passed, 2)
            self.assertEqual(comp.runs, 3)
            self.assertEqual(comp.active_seconds_median, 260.0)
            self.assertEqual(comp.tokens_per_second_median, 125.0)
            self.assertEqual(comp.prior_genie_version, "0.4.0")
            self.assertEqual(comp.delta_active_seconds, -46.8)
            self.assertEqual(comp.delta_tps, 15.3)
            self.assertEqual(comp.top_leaderboard_engine, "mlx-serve")

            md = (out_dir / "summary.md").read_text(encoding="utf-8")
            tsv = (out_dir / "summary.tsv").read_text(encoding="utf-8")
            script = (out_dir / "upload-commands.sh").read_text(encoding="utf-8")
            self.assertIn("pepper-grinder", md)
            self.assertIn("260.0", md)
            self.assertIn("pepper-grinder\tgpustack/Qwen4-35B-A3B-MLX-4bit-dynamic", tsv)
            self.assertIn("darkmux lab submit", script)
            self.assertIn("--engine Genie", script)
            self.assertIn("--engine-backend Metal", script)

    def test_summarize_fails_gate_on_bad_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_bundle = {
                "formatVersion": "2",
                "runs": [
                    {
                        "engine": "Genie",
                        "engineBackend": "Metal",
                        "engineVersion": "0.5.0",
                        "weightsHash": "",
                        "quant": "4bit-dynamic",
                        "contextLength": 262144,
                        "notes": "/Users/" + "alice/secret",
                    }
                ],
            }
            manifest, snapshot, bundles_dir = self._setup_manifest_and_bundle(
                root, bundle_override=bad_bundle
            )
            audits, _, all_passed = summarize_runs(
                manifest,
                snapshot=snapshot,
                bundles_dir=bundles_dir,
                out_dir=root / "summary",
            )
            self.assertFalse(all_passed)
            self.assertFalse(audits[0].ok)

    def test_submit_refuses_without_confirm_and_emits_exact_flags_and_drafter_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drafter_rev = "9999888877776666555544443333222211110000"
            manifest, _, bundles_dir = self._setup_manifest_and_bundle(
                root,
                drafter="incoai/Qwen4-35B-A3B-DFlash2",
                drafter_rev=drafter_rev,
            )

            called_cmds: list[list[str]] = []

            def spy_runner(cmd, **_kwargs):
                called_cmds.append(list(cmd))
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="Published: https://evals.darkmux.com/runs/run-101\n",
                    stderr="",
                )

            # 1. Without --confirm-upload: refused, zero live runner calls!
            preview = submit_runs(
                manifest,
                bundles_dir=bundles_dir,
                out_dir=root / "submit-preview",
                confirm_upload=False,
                check_login_fn=lambda url: (True, "ok"),
                runner=spy_runner,
            )
            self.assertTrue(preview.refused)
            self.assertFalse(preview.confirmed)
            self.assertEqual(called_cmds, [])
            self.assertEqual(len(preview.commands), 1)
            cmd = preview.commands[0]
            self.assertEqual(cmd[:3], ["darkmux", "lab", "submit"])
            self.assertNotIn("--dry-run", cmd)
            self.assertIn("--engine", cmd)
            self.assertEqual(cmd[cmd.index("--engine") + 1], "Genie")
            self.assertEqual(cmd[cmd.index("--engine-backend") + 1], "Metal")
            self.assertEqual(cmd[cmd.index("--engine-version") + 1], "0.5.0")
            self.assertEqual(cmd[cmd.index("--quant") + 1], "4bit-dynamic")
            self.assertIn("--weights-dir", cmd)
            self.assertEqual(cmd[-3:], ["run-101", "run-102", "run-103"])

            self.assertEqual(len(preview.drafter_disclosures), 1)
            self.assertIn("darkmux#3993", preview.drafter_disclosures[0])
            self.assertIn("incoai/Qwen4-35B-A3B-DFlash2", preview.drafter_disclosures[0])
            self.assertIn(drafter_rev, preview.drafter_disclosures[0])

            # 2. Missing login prerequisite blocks even with confirm_upload=True.
            no_login = submit_runs(
                manifest,
                bundles_dir=bundles_dir,
                out_dir=root / "submit-nologin",
                confirm_upload=True,
                check_login_fn=lambda url: (False, "run darkmux lab submit login"),
                runner=spy_runner,
            )
            self.assertTrue(no_login.refused)
            self.assertFalse(no_login.logged_in)
            self.assertEqual(called_cmds, [])

            # 3. With confirm_upload=True and login ok: executes live command and collects URL.
            live = submit_runs(
                manifest,
                bundles_dir=bundles_dir,
                out_dir=root / "submit-live",
                confirm_upload=True,
                check_login_fn=lambda url: (True, "ok"),
                runner=spy_runner,
            )
            self.assertFalse(live.refused)
            self.assertTrue(live.confirmed)
            self.assertEqual(len(called_cmds), 1)
            self.assertEqual(
                live.published_urls, ["https://evals.darkmux.com/runs/run-101"]
            )

    def test_format_drafter_disclosure_empty_when_no_drafter(self) -> None:
        self.assertEqual(format_drafter_disclosure([{"model_id": "m", "drafter": None}]), [])

    def test_cli_summarize_autodiscovers_format8_bundles_dir(self) -> None:
        import run as report_cli
        from unittest import mock

        snapshot = parse_darkmux_leaderboard(parse_inertia_page(_make_inertia_html()))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_file = root / "sync.json"
            snap_file.write_text(json.dumps(snapshot.to_dict()), encoding="utf-8")

            bundles_dir = root / "bundles"
            bundles_dir.mkdir()
            (bundles_dir / "qwen38-pepper.json").write_text(
                json.dumps(
                    {
                        "format": "darkmux-lab-submission",
                        "formatVersion": 8,
                        "fixture": {
                            "repo": "kstrat2001/pepper-grinder",
                            "commitSha": "ffb6216e4af8d3a8a38cdf3f96322f43b3185d45",
                            "name": "pepper-grinder",
                            "version": "2.3",
                        },
                        "runs": [
                            {
                                "key": "k1",
                                "passed": True,
                                "activeSeconds": 210.0,
                                "tokensPerSecond": 95.5,
                                "stack": {
                                    "engine": "Genie",
                                    "engineBackend": "Metal",
                                    "engineVersion": "0.8.0",
                                    "model": "mlx-community/Qwen3.8-27B-4bit",
                                    "servedModel": "mlx-community/Qwen3.8-27B-4bit",
                                    "weightsHash": VALID_HASH,
                                    "quant": "4bit",
                                    "contextLength": 262144,
                                    "kvCacheDtype": None,
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "summary"
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out_buf:
                rc = report_cli.main(
                    [
                        "summarize",
                        "--bundles-dir",
                        str(bundles_dir),
                        "--snapshot",
                        str(snap_file),
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("audit: PASS", out_buf.getvalue())
            tsv = (out_dir / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("pepper-grinder\tmlx-community/Qwen3.8-27B-4bit\t4bit\tGenie\t0.8.0\t1\t1\t210.00\t95.50\t\t\t\tmlx-serve", tsv)

            # Corrupted JSON bundle in --bundles-dir surfaces a failed audit cleanly.
            (bundles_dir / "corrupted.json").write_text("{not valid json", encoding="utf-8")
            with mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch(
                "sys.stderr", new_callable=io.StringIO
            ) as err_buf:
                rc_bad = report_cli.main(
                    [
                        "summarize",
                        "--bundles-dir",
                        str(bundles_dir),
                        "--out-dir",
                        str(root / "summary-bad"),
                    ]
                )
            self.assertEqual(rc_bad, 2)
            self.assertIn("unreadable or invalid bundle corrupted.json", err_buf.getvalue())

    def test_summarize_handles_missing_version_or_quant_as_failed_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, snapshot, bundles_dir = self._setup_manifest_and_bundle(root)
            manifest["genie_version"] = ""
            manifest["groups"][0]["genie_version"] = ""

            audits, _, all_passed = summarize_runs(
                manifest,
                snapshot=snapshot,
                bundles_dir=bundles_dir,
                out_dir=root / "summary-missing-ver",
            )
            self.assertFalse(all_passed)
            self.assertFalse(audits[0].ok)
            self.assertTrue(any("engine_version" in e for e in audits[0].errors))


if __name__ == "__main__":
    unittest.main()
