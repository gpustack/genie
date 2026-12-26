"""Deterministic offline unit tests for DeepSeek-V4.1-Flash GGUF + Engram bench support."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from bench.agentx import build_agentx_command, resolve_agentx_tokenizer
from bench.config import BenchConfig, BenchPaths, MODEL_CATALOG, suites_require_vision
from bench.engines import BuiltEngine
from bench.models import (
    ensure_genie,
    ensure_gguf,
    find_gguf_shard1,
    find_mmproj_sibling,
    find_ple_sibling,
    prepare_models,
)
from bench.runner import (
    benchmark_engine,
    describe_arm_alignment,
    plan_arms,
    server_command,
)
from run import parse_config


def _create_split_gguf_repo(
    root: Path,
    quant_subdir: str,
    prefix: str,
    num_shards: int = 5,
    ple_file: str = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
) -> tuple[Path, Path]:
    """Create a synthetic multi-shard GGUF directory plus root PLE Engram file."""

    quant_dir = root / quant_subdir if quant_subdir else root
    quant_dir.mkdir(parents=True, exist_ok=True)
    shard1: Path | None = None
    for idx in range(1, num_shards + 1):
        p = quant_dir / f"{prefix}-{idx:05d}-of-{num_shards:05d}.gguf"
        p.write_bytes(b"GGUF-SHARD")
        if idx == 1:
            shard1 = p
    ple_path = root / ple_file
    ple_path.write_bytes(b"GGUF-PLE-ENGRAM")
    assert shard1 is not None
    return shard1, ple_path


class DeepSeekV4BenchTests(unittest.TestCase):
    def test_catalog_entries_and_agentx_cli_defaults(self) -> None:
        iq1m = MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]
        self.assertEqual(iq1m.display_name, "DeepSeek-V4.1-Flash-1214 (IQ1_M)")
        self.assertEqual(iq1m.gguf_repo, "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
        self.assertEqual(iq1m.gguf_include, "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-*.gguf")
        self.assertEqual(iq1m.ple_file, "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf")
        self.assertEqual(iq1m.mmproj_file, "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf")
        self.assertEqual(iq1m.mlx_repo, "")
        self.assertEqual(iq1m.base_repo, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertTrue(iq1m.is_sparse_moe)
        self.assertFalse(iq1m.has_gdn_cached_state)
        self.assertIsNone(iq1m.unsupported_engine_reason("genie"))
        self.assertIsNone(iq1m.unsupported_engine_reason("llama.cpp"))
        self.assertIsNotNone(iq1m.unsupported_engine_reason("mlx-lm"))
        self.assertIsNotNone(iq1m.unsupported_engine_reason("splash"))

        iq2xxs = MODEL_CATALOG["deepseek-v4.1-flash-iq2xxs"]
        self.assertEqual(iq2xxs.display_name, "DeepSeek-V4.1-Flash-1214 (IQ2_XXS)")
        self.assertEqual(iq2xxs.gguf_repo, "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
        self.assertEqual(iq2xxs.gguf_include, "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf")
        self.assertEqual(iq2xxs.ple_file, "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf")
        self.assertEqual(iq2xxs.mmproj_file, "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf")
        self.assertEqual(iq2xxs.mlx_repo, "")
        self.assertTrue(suites_require_vision(("mmmu-pro",)))
        self.assertTrue(suites_require_vision(("vision",)))
        self.assertFalse(suites_require_vision(("prefill", "decode", "agentx")))
        self.assertIsNone(iq2xxs.unsupported_engine_reason("genie"))
        self.assertIsNone(iq2xxs.unsupported_engine_reason("llama.cpp"))

        cfg = parse_config([
            "--home",
            "/tmp/test-dsv4-bench",
            "--model",
            "deepseek-v4.1-flash-iq1m",
            "--engines",
            "genie,llama.cpp",
            "--agentx",
        ])
        self.assertEqual(cfg.model.key, "deepseek-v4.1-flash-iq1m")
        self.assertEqual(cfg.suites, ("agentx",))
        self.assertEqual(cfg.context_length, 131072)
        self.assertEqual(cfg.agentx_concurrency, 2)

    def test_multishard_and_ple_resolution_and_incomplete_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1, ple_path = _create_split_gguf_repo(
                root,
                "",
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M",
                num_shards=5,
            )

            resolved = find_gguf_shard1(
                root,
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-*.gguf",
                ple_file="DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
            )
            self.assertEqual(resolved, shard1)
            self.assertEqual(
                find_ple_sibling(shard1, MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]),
                ple_path,
            )
            self.assertEqual(
                find_ple_sibling(shard1.parent, MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]),
                ple_path,
            )

            # Negative control: missing shard 3 invalidates incomplete split set.
            shard3 = shard1.parent / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf"
            shard3.unlink()
            self.assertIsNone(
                find_gguf_shard1(
                    root,
                    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-*.gguf",
                    ple_file="DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
                )
            )

            # Empty shard also fails completeness check.
            shard3.write_bytes(b"")
            self.assertIsNone(
                find_gguf_shard1(
                    root,
                    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-*.gguf",
                    ple_file="DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
                )
            )

    def test_ensure_gguf_and_ensure_genie_hf_cache_and_download_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            hf_hub = root / "hf-hub"
            iq1m = MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]
            iq2xxs = MODEL_CATALOG["deepseek-v4.1-flash-iq2xxs"]

            # 1. Dry-run download command includes both IQ1_M/*.gguf and root Engram GGUF.
            dry_cmds: list[list[str]] = []

            def _record_dry(cmd: list[str], env=None, dry_run: bool = False) -> None:
                dry_cmds.append(cmd)

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch("bench.models._run", side_effect=_record_dry),
            ):
                cfg_dry = BenchConfig(
                    paths=paths,
                    model=iq1m,
                    engines=("genie", "llama.cpp"),
                    dry_run=True,
                )
                resolved_dry = prepare_models(cfg_dry)

            self.assertEqual(len(dry_cmds), 1)
            self.assertIn("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", dry_cmds[0])
            self.assertIn("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-*.gguf", dry_cmds[0])
            self.assertIn("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", dry_cmds[0])
            self.assertEqual(resolved_dry["genie"], resolved_dry["llama.cpp"])
            self.assertIsNotNone(resolved_dry["genie"])

            # 2. Cached HF Hub snapshot links ALL 5 split shards + root Engram GGUF into BENCH_HOME.
            repo_slug = f"models--{iq1m.gguf_repo.replace('/', '--')}"
            snap_dir = hf_hub / repo_slug / "snapshots" / "rev001"
            refs_dir = hf_hub / repo_slug / "refs"
            refs_dir.mkdir(parents=True)
            (refs_dir / "main").write_text("rev001\n", encoding="utf-8")
            snap_shard1, snap_ple = _create_split_gguf_repo(
                snap_dir,
                "",
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M",
                num_shards=5,
            )

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")),
            ):
                cfg_snap = BenchConfig(
                    paths=paths,
                    model=iq1m,
                    engines=("genie", "llama.cpp"),
                )
                resolved_snap = prepare_models(cfg_snap)

            self.assertEqual(resolved_snap["genie"], snap_shard1)
            self.assertEqual(resolved_snap["llama.cpp"], snap_shard1)
            dest_gguf = paths.model_format_dir("gguf", iq1m.key)
            for idx in range(1, 6):
                link_shard = dest_gguf / f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-{idx:05d}-of-00005.gguf"
                self.assertTrue(link_shard.is_symlink())
                self.assertEqual(link_shard.resolve(), snap_shard1.parent / link_shard.name)
            link_ple = dest_gguf / iq1m.ple_file
            self.assertTrue(link_ple.is_symlink())
            self.assertEqual(link_ple.resolve(), snap_ple)

            # 3. Simulated download for IQ2_XXS populates dest and verifies completeness;
            #    missing PLE raises RuntimeError.
            def _fake_download_complete(cmd: list[str], env=None, dry_run: bool = False) -> None:
                local_dir = Path(cmd[cmd.index("--local-dir") + 1])
                _create_split_gguf_repo(
                    local_dir,
                    "",
                    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS",
                    num_shards=5,
                )

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch("bench.models._hf_cli", return_value=["hf", "download"]),
                mock.patch("bench.models._run", side_effect=_fake_download_complete),
            ):
                cfg_iq2 = BenchConfig(paths=paths, model=iq2xxs, engines=("genie",))
                shard1_iq2 = ensure_genie(cfg_iq2, iq2xxs)
            self.assertEqual(
                shard1_iq2,
                paths.model_format_dir("gguf", iq2xxs.key)
                / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf",
            )
            self.assertEqual(
                find_ple_sibling(shard1_iq2, iq2xxs),
                paths.model_format_dir("gguf", iq2xxs.key) / iq2xxs.ple_file,
            )

            # Remove cached PLE and confirm ensure_gguf rejects incomplete state if download leaves PLE missing.
            (paths.model_format_dir("gguf", iq2xxs.key) / iq2xxs.ple_file).unlink()
            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch("bench.models._hf_cli", return_value=["hf", "download"]),
                mock.patch("bench.models._run", return_value=None),
            ):
                with self.assertRaises(RuntimeError):
                    ensure_gguf(cfg_iq2, iq2xxs)

    def test_genie_and_llama_server_commands_with_ple_and_agentx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            def eng(name: str, exe: str) -> BuiltEngine:
                return BuiltEngine(name, Path(exe), root, "deadbeef", "1.0")

            for model_key, quant_subdir, prefix in (
                ("deepseek-v4.1-flash-iq1m", "IQ1_M", "DeepSeek-V4.1-Flash-1214-IQ1_M"),
                ("deepseek-v4.1-flash-iq2xxs", "IQ2_XXS", "DeepSeek-V4.1-Flash-1214-IQ2_XXS"),
            ):
                with self.subTest(model_key=model_key):
                    spec = MODEL_CATALOG[model_key]
                    repo_dir = root / model_key
                    shard1, ple_path = _create_split_gguf_repo(
                        repo_dir,
                        quant_subdir,
                        prefix,
                        num_shards=5,
                    )

                    cfg = BenchConfig(
                        paths=paths,
                        model=spec,
                        engines=("genie", "llama.cpp", "mlx-lm"),
                        suites=("prefill", "decode", "cached", "concurrent", "multiturn", "agentx"),
                        context_length=131072,
                        agentx_concurrency=2,
                        align_concurrency=True,
                        speculative_mode="both",
                        genie_prefix_cache_cold=True,
                    )

                    # Genie serve command: --model <shard-1.gguf> --ple <engram.gguf>
                    cmd_g, mid_g, _ = server_command(
                        eng("genie", "/bin/genie"),
                        shard1,
                        8010,
                        cfg,
                        prefix_cache=True,
                        model=spec,
                        prefix_cache_cold_dir=root / "cold",
                    )
                    self.assertEqual(cmd_g[:4], ["/bin/genie", "serve", "--model", str(shard1)])
                    self.assertIn("--ple", cmd_g)
                    self.assertEqual(cmd_g[cmd_g.index("--ple") + 1], str(ple_path))
                    self.assertIn("--context", cmd_g)
                    self.assertEqual(cmd_g[cmd_g.index("--context") + 1], "131072")
                    self.assertIn("--concurrency", cmd_g)
                    self.assertEqual(cmd_g[cmd_g.index("--concurrency") + 1], "4")
                    self.assertIn("--no-speculative", cmd_g)
                    self.assertEqual(mid_g, shard1.name)

                    # Directory override also resolves shard 1 + root PLE cleanly.
                    cmd_g_dir, _, _ = server_command(
                        eng("genie", "/bin/genie"),
                        shard1.parent,
                        8010,
                        cfg,
                        prefix_cache=False,
                        model=spec,
                    )
                    self.assertEqual(cmd_g_dir[cmd_g_dir.index("--model") + 1], str(shard1))
                    self.assertEqual(cmd_g_dir[cmd_g_dir.index("--ple") + 1], str(ple_path))
                    self.assertIn("--no-prefix-cache", cmd_g_dir)

                    # llama.cpp serve command: -m <shard-1.gguf> --ple <engram.gguf> --lazy-mode auto
                    cmd_l, mid_l, _ = server_command(
                        eng("llama.cpp", "/bin/llama-server"),
                        shard1,
                        8011,
                        cfg,
                        prefix_cache=True,
                        model=spec,
                    )
                    self.assertEqual(cmd_l[:3], ["/bin/llama-server", "-m", str(shard1)])
                    self.assertIn("--ple", cmd_l)
                    self.assertEqual(cmd_l[cmd_l.index("--ple") + 1], str(ple_path))
                    self.assertIn("--lazy-mode", cmd_l)
                    self.assertEqual(cmd_l[cmd_l.index("--lazy-mode") + 1], "auto")
                    self.assertEqual(mid_l, shard1.name)

                    # Alignment omits raw --ple path from concise flags summary.
                    align_g = describe_arm_alignment("genie", spec.key, cmd_g, cfg, True)
                    self.assertNotIn(str(ple_path), align_g["flags"])

                    # AgentX tokenizer falls back to base_repo for GGUF files without local tokenizer.json,
                    # and picks up local tokenizer.json if provided beside shards.
                    self.assertEqual(
                        resolve_agentx_tokenizer(shard1, spec),
                        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                    )
                    ax_cmd = build_agentx_command(
                        ["agentx"],
                        base_url="http://127.0.0.1:8010",
                        served_model=mid_g,
                        tokenizer=resolve_agentx_tokenizer(shard1, spec),
                        artifact_dir=root / "ax-artifacts",
                        duration_s=900,
                        concurrency=2,
                        max_context_length=131072,
                    )
                    self.assertIn("--tokenizer", ax_cmd)
                    self.assertEqual(
                        ax_cmd[ax_cmd.index("--tokenizer") + 1],
                        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                    )
                    (repo_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
                    self.assertEqual(resolve_agentx_tokenizer(shard1, spec), str(repo_dir))

                    # Arm planning schedules baseline genie & llama.cpp and skips unsupported arms.
                    arms = plan_arms(
                        cfg,
                        spec,
                        {"genie": shard1, "llama.cpp": shard1, "mlx-lm": None},
                        {"genie": None, "llama.cpp": None, "mlx-lm": None},
                    )
                    active = [a.display_name for a in arms if a.skip_reason is None]
                    self.assertEqual(active, ["genie", "llama.cpp"])

                    # Dry-run execution through benchmark_engine emits valid server_cmd + agentx cmd.
                    cfg_dry = BenchConfig(
                        paths=paths,
                        model=spec,
                        engines=("genie", "llama.cpp"),
                        suites=("agentx",),
                        align_concurrency=True,
                        speculative_mode="off",
                        dry_run=True,
                    )
                    row = benchmark_engine(
                        eng("genie", "/bin/genie"),
                        shard1,
                        cfg_dry,
                        root / "logs",
                        model=spec,
                    )
                    self.assertEqual(row["status"], "dry-run")
                    self.assertIn("--ple", row["server_cmd"])

    def test_aime2025_and_numeric_eval_reasoning_effort(self) -> None:
        from bench.config import ALL_SUITES, EVAL_SUITES
        from bench.eval_suite import (
            DATASET_MANIFESTS,
            _build_eval_item,
            _grade_eval_item,
            normalize_eval_reasoning_effort,
        )

        self.assertIn("aime2025", EVAL_SUITES)
        self.assertIn("aime2025", ALL_SUITES)
        self.assertIn("aime2025", DATASET_MANIFESTS)
        manifest = DATASET_MANIFESTS["aime2025"]
        self.assertEqual(
            manifest.sha256,
            "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331",
        )

        # Handles both non-zero and zero integer answers cleanly.
        item70 = _build_eval_item("aime2025", 0, {"id": "0", "problem": "Find x.", "answer": 70})
        self.assertIsNotNone(item70)
        assert item70 is not None
        self.assertEqual(item70.gold, "70")
        ok, extracted = _grade_eval_item(item70, "Therefore \\boxed{070}.")
        self.assertTrue(ok)
        self.assertEqual(extracted, "70")

        item0 = _build_eval_item("aime2025", 1, {"id": "1", "problem": "Find y.", "answer": 0})
        self.assertIsNotNone(item0)
        assert item0 is not None
        self.assertEqual(item0.gold, "0")
        ok0, _ = _grade_eval_item(item0, "\\boxed{0}")
        self.assertTrue(ok0)

        # Numeric effort 50 matches ISTA-DASLab's GSQ-RCO evaluation setting.
        cfg = parse_config([
            "--home",
            "/tmp/test-dsv4-eval",
            "--model",
            "deepseek-v4.1-flash-iq1m",
            "--engines",
            "genie",
            "--suites",
            "aime2025,gpqa-diamond,livecodebench",
            "--eval-reasoning-effort",
            "50",
            "--eval-temperature",
            "1.0",
            "--eval-top-p",
            "1.0",
        ])
        self.assertEqual(cfg.eval_reasoning_effort, "50")
        self.assertEqual(cfg.context_length, 65536)
        self.assertEqual(cfg.eval_max_tokens, 32768)
        self.assertEqual(normalize_eval_reasoning_effort("50"), "50")
        self.assertEqual(normalize_eval_reasoning_effort("0"), "none")

        with self.assertRaises(SystemExit):
            parse_config([
                "--home",
                "/tmp/test-dsv4-eval",
                "--model",
                "deepseek-v4.1-flash-iq1m",
                "--engines",
                "genie",
                "--suites",
                "aime2025",
                "--eval-reasoning-effort",
                "101",
            ])
        # Non-DeepSeek models reject numeric reasoning-effort levels (1..100).
        with self.assertRaises(ValueError):
            BenchConfig(
                paths=BenchPaths(Path("/tmp/test-non-dsv4-eval"), Path(".")),
                model=MODEL_CATALOG["qwen3.8-27b"],
                engines=("genie",),
                suites=("aime2025",),
                eval_reasoning_effort="50",
            )
        # Disabling with "0" remains accepted on non-DeepSeek models.
        cfg_zero = BenchConfig(
            paths=BenchPaths(Path("/tmp/test-non-dsv4-eval"), Path(".")),
            model=MODEL_CATALOG["qwen3.8-27b"],
            engines=("genie",),
            suites=("aime2025",),
            eval_reasoning_effort="0",
        )
        self.assertEqual(cfg_zero.eval_reasoning_effort, "0")
        with self.assertRaises(SystemExit):
            parse_config([
                "--home",
                "/tmp/test-dsv4-eval",
                "--model",
                "deepseek-v4.1-flash-iq1m",
                "--engines",
                "genie",
                "--suites",
                "aime2025",
                "--eval-reasoning-effort",
                "50.5",
            ])

    def test_find_gguf_shard1_ignores_mmproj_and_ranks_bf16_over_q8_0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1, _ = _create_split_gguf_repo(
                root,
                "",
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M",
                num_shards=5,
            )
            mmproj_q8 = root / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
            mmproj_q8.write_bytes(b"MMPROJ-Q8")
            mmproj_bf16 = root / "mmproj-DeepSeek-V4.1-Flash-1214-bf16.gguf"
            mmproj_bf16.write_bytes(b"MMPROJ-BF16")
            # Even a deceptive split-numbered mmproj file must be ignored by shard1 discovery.
            deceptive_mmproj = root / "mmproj-DeepSeek-V4.1-Flash-1214-00001-of-00001.gguf"
            deceptive_mmproj.write_bytes(b"MMPROJ-DECEPTIVE")

            self.assertEqual(
                find_gguf_shard1(root, "*.gguf", ple_file="DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"),
                shard1,
            )
            # BF16 ranks ahead of Q8_0 even when lowercase 'bf16' sorts after uppercase 'Q8_0',
            # both with ModelSpec and without ModelSpec.
            iq1m = MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]
            self.assertEqual(find_mmproj_sibling(shard1, iq1m), mmproj_bf16)
            self.assertEqual(find_mmproj_sibling(shard1, None), mmproj_bf16)

            # Removing BF16 falls back cleanly to Q8_0.
            mmproj_bf16.unlink()
            self.assertEqual(find_mmproj_sibling(shard1, iq1m), mmproj_q8)

            # Single-file backbone alongside mmproj picks backbone, never mmproj.
            single_dir = root / "single"
            single_dir.mkdir()
            backbone = single_dir / "model.gguf"
            backbone.write_bytes(b"BACKBONE")
            (single_dir / "mmproj-BF16.gguf").write_bytes(b"MMPROJ")
            self.assertEqual(find_gguf_shard1(single_dir, "*.gguf"), backbone)

            # Directory containing only mmproj files returns None for find_gguf_shard1.
            mmproj_only = root / "mmproj-only"
            mmproj_only.mkdir()
            (mmproj_only / "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf").write_bytes(b"MMPROJ")
            (mmproj_only / "mmproj-DeepSeek-V4.1-Flash-1214-00001-of-00001.gguf").write_bytes(b"MMPROJ")
            self.assertIsNone(find_gguf_shard1(mmproj_only, "*.gguf"))

    def test_ensure_gguf_and_ensure_genie_mmproj_hf_cache_and_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            iq1m = MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]
            iq2xxs = MODEL_CATALOG["deepseek-v4.1-flash-iq2xxs"]

            # 1. Dry-run download for vision and mmmu-pro includes mmproj_file alongside shards + PLE.
            for suite in ("vision", "mmmu-pro"):
                dry_cmds: list[list[str]] = []
                paths = BenchPaths(home=root / f"bench-{suite}", repo_root=root)
                hf_hub = root / f"hf-empty-{suite}"
                with (
                    mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                    mock.patch("bench.models._run", side_effect=lambda cmd, env=None, dry_run=False: dry_cmds.append(cmd)),
                ):
                    cfg_dry = BenchConfig(
                        paths=paths,
                        model=iq1m,
                        engines=("genie", "llama.cpp"),
                        suites=(suite,),
                        dry_run=True,
                    )
                    resolved_dry = prepare_models(cfg_dry)
                self.assertEqual(len(dry_cmds), 1)
                self.assertIn(iq1m.gguf_include, dry_cmds[0])
                self.assertIn(iq1m.ple_file, dry_cmds[0])
                self.assertIn(iq1m.mmproj_file, dry_cmds[0])
                self.assertEqual(resolved_dry["genie"], resolved_dry["llama.cpp"])

            # 2. Cached HF Hub snapshot with Q8_0 mmproj (no BF16) links Q8_0 into BENCH_HOME without downloading BF16.
            hf_q8 = root / "hf-q8"
            repo_slug = f"models--{iq1m.gguf_repo.replace('/', '--')}"
            snap_q8 = hf_q8 / repo_slug / "snapshots" / "rev_q8"
            refs_q8 = hf_q8 / repo_slug / "refs"
            refs_q8.mkdir(parents=True)
            (refs_q8 / "main").write_text("rev_q8\n", encoding="utf-8")
            snap_shard1, _ = _create_split_gguf_repo(
                snap_q8,
                "",
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M",
                num_shards=5,
            )
            snap_mmproj_q8 = snap_q8 / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
            snap_mmproj_q8.write_bytes(b"MMPROJ-Q8")

            paths_q8 = BenchPaths(home=root / "bench-q8", repo_root=root)
            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_q8)}, clear=False),
                mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")),
            ):
                cfg_q8 = BenchConfig(
                    paths=paths_q8,
                    model=iq1m,
                    engines=("genie", "llama.cpp"),
                    suites=("mmmu-pro",),
                )
                resolved_q8 = prepare_models(cfg_q8)

            self.assertEqual(resolved_q8["genie"], snap_shard1)
            link_q8 = paths_q8.model_format_dir("gguf", iq1m.key) / snap_mmproj_q8.name
            self.assertTrue(link_q8.is_symlink())
            self.assertEqual(link_q8.resolve(), snap_mmproj_q8)

            # 3. Cached text-only dest (no mmproj) running mmmu-pro fetches missing mmproj without re-downloading shards.
            paths_upgrade = BenchPaths(home=root / "bench-upgrade", repo_root=root)
            dest_up = paths_upgrade.model_format_dir("gguf", iq2xxs.key)
            _create_split_gguf_repo(
                dest_up,
                "",
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS",
                num_shards=5,
            )
            dl_cmds: list[list[str]] = []

            def _fake_mmproj_download(cmd: list[str], env=None, dry_run: bool = False) -> None:
                dl_cmds.append(cmd)
                local_dir = Path(cmd[cmd.index("--local-dir") + 1])
                (local_dir / iq2xxs.mmproj_file).write_bytes(b"MMPROJ-BF16")

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(root / "hf-none")}, clear=False),
                mock.patch("bench.models._hf_cli", return_value=["hf", "download"]),
                mock.patch("bench.models._run", side_effect=_fake_mmproj_download),
            ):
                cfg_up = BenchConfig(
                    paths=paths_upgrade,
                    model=iq2xxs,
                    engines=("genie",),
                    suites=("mmmu-pro",),
                )
                shard1_up = ensure_genie(cfg_up, iq2xxs)
            self.assertEqual(len(dl_cmds), 1)
            self.assertIn(iq2xxs.mmproj_file, dl_cmds[0])
            self.assertNotIn(iq2xxs.gguf_include, dl_cmds[0])
            self.assertEqual(find_mmproj_sibling(shard1_up, iq2xxs), dest_up / iq2xxs.mmproj_file)

            # 4. Simulated full download for vision raises RuntimeError if mmproj is missing after download.
            paths_missing = BenchPaths(home=root / "bench-missing-mmproj", repo_root=root)

            def _fake_missing_mmproj_dl(cmd: list[str], env=None, dry_run: bool = False) -> None:
                local_dir = Path(cmd[cmd.index("--local-dir") + 1])
                _create_split_gguf_repo(
                    local_dir,
                    "",
                    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS",
                    num_shards=5,
                )

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(root / "hf-none")}, clear=False),
                mock.patch("bench.models._hf_cli", return_value=["hf", "download"]),
                mock.patch("bench.models._run", side_effect=_fake_missing_mmproj_dl),
            ):
                cfg_fail = BenchConfig(
                    paths=paths_missing,
                    model=iq2xxs,
                    engines=("genie",),
                    suites=("vision",),
                )
                with self.assertRaises(RuntimeError):
                    ensure_gguf(cfg_fail, iq2xxs)

    def test_genie_and_llama_server_commands_with_mmproj_present_and_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            def eng(name: str, exe: str) -> BuiltEngine:
                return BuiltEngine(name, Path(exe), root, "deadbeef", "1.0")

            for model_key, quant_subdir, prefix in (
                ("deepseek-v4.1-flash-iq1m", "IQ1_M", "DeepSeek-V4.1-Flash-1214-IQ1_M"),
                ("deepseek-v4.1-flash-iq2xxs", "IQ2_XXS", "DeepSeek-V4.1-Flash-1214-IQ2_XXS"),
            ):
                with self.subTest(model_key=model_key):
                    spec = MODEL_CATALOG[model_key]
                    repo_dir = root / model_key
                    shard1, ple_path = _create_split_gguf_repo(
                        repo_dir,
                        quant_subdir,
                        prefix,
                        num_shards=5,
                    )
                    cfg = BenchConfig(
                        paths=paths,
                        model=spec,
                        engines=("genie", "llama.cpp"),
                        suites=("vision", "mmmu-pro"),
                        speculative_mode="off",
                    )

                    # Without mmproj on disk, both genie and llama.cpp omit --mmproj.
                    cmd_g_no, _, _ = server_command(
                        eng("genie", "/bin/genie"), shard1, 8010, cfg, model=spec
                    )
                    cmd_l_no, _, _ = server_command(
                        eng("llama.cpp", "/bin/llama-server"), shard1, 8011, cfg, model=spec
                    )
                    self.assertNotIn("--mmproj", cmd_g_no)
                    self.assertNotIn("--mmproj", cmd_l_no)

                    # Add Q8_0 first, then BF16 in repo_dir (parent of quant_subdir); BF16 wins.
                    mmproj_q8 = repo_dir / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
                    mmproj_q8.write_bytes(b"MMPROJ-Q8")
                    cmd_g_q8, _, _ = server_command(
                        eng("genie", "/bin/genie"), shard1, 8010, cfg, model=spec
                    )
                    self.assertEqual(cmd_g_q8[cmd_g_q8.index("--mmproj") + 1], str(mmproj_q8))

                    mmproj_bf16 = repo_dir / spec.mmproj_file
                    mmproj_bf16.write_bytes(b"MMPROJ-BF16")
                    cmd_g_bf16, _, _ = server_command(
                        eng("genie", "/bin/genie"), shard1, 8010, cfg, model=spec
                    )
                    cmd_l_bf16, _, _ = server_command(
                        eng("llama.cpp", "/bin/llama-server"), shard1, 8011, cfg, model=spec
                    )
                    self.assertIn("--mmproj", cmd_g_bf16)
                    self.assertEqual(cmd_g_bf16[cmd_g_bf16.index("--mmproj") + 1], str(mmproj_bf16))
                    self.assertIn("--ple", cmd_g_bf16)
                    self.assertEqual(cmd_g_bf16[cmd_g_bf16.index("--ple") + 1], str(ple_path))

                    self.assertIn("--mmproj", cmd_l_bf16)
                    self.assertEqual(cmd_l_bf16[cmd_l_bf16.index("--mmproj") + 1], str(mmproj_bf16))
                    self.assertIn("--ple", cmd_l_bf16)
                    self.assertEqual(cmd_l_bf16[cmd_l_bf16.index("--ple") + 1], str(ple_path))

                    # Alignment summary omits raw --mmproj path.
                    align_g = describe_arm_alignment("genie", spec.key, cmd_g_bf16, cfg, True)
                    self.assertNotIn(str(mmproj_bf16), align_g["flags"])

                    # Directory input also resolves shard1 + --ple + --mmproj.
                    cmd_g_dir, _, _ = server_command(
                        eng("genie", "/bin/genie"), shard1.parent, 8010, cfg, model=spec
                    )
                    self.assertEqual(cmd_g_dir[cmd_g_dir.index("--model") + 1], str(shard1))
                    self.assertEqual(cmd_g_dir[cmd_g_dir.index("--mmproj") + 1], str(mmproj_bf16))

    def test_vision_and_mmmu_pro_cli_dry_run_and_arm_planning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            hf_hub = root / "hf-empty"

            def eng(name: str, exe: str) -> BuiltEngine:
                return BuiltEngine(name, Path(exe), root, "deadbeef", "1.0")

            for model_key in ("deepseek-v4.1-flash-iq1m", "deepseek-v4.1-flash-iq2xxs"):
                for suite_arg, expected_suites in (
                    ("mmmu-pro", ("mmmu-pro",)),
                    ("vision", ("vision",)),
                ):
                    with self.subTest(model_key=model_key, suite=suite_arg):
                        bench_home = root / f"home-{model_key}-{suite_arg}"
                        cfg = parse_config([
                            "--home",
                            str(bench_home),
                            "--model",
                            model_key,
                            "--engines",
                            "genie,llama.cpp",
                            "--suites",
                            suite_arg,
                            "--speculative-mode",
                            "off",
                            "--dry-run",
                        ])
                        self.assertEqual(cfg.model.key, model_key)
                        self.assertEqual(cfg.engines, ("genie", "llama.cpp"))
                        self.assertEqual(cfg.suites, expected_suites)
                        self.assertTrue(cfg.dry_run)

                        with (
                            mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                            mock.patch("bench.models._run", return_value=None),
                        ):
                            model_paths = prepare_models(cfg, model=cfg.model)

                        arms = plan_arms(
                            cfg,
                            cfg.model,
                            model_paths,
                            {"genie": None, "llama.cpp": None},
                        )
                        self.assertEqual(
                            [(a.engine, a.skip_reason) for a in arms],
                            [("genie", None), ("llama.cpp", None)],
                        )

                        for engine_name, exe_path in (
                            ("genie", "/bin/genie"),
                            ("llama.cpp", "/bin/llama-server"),
                        ):
                            row = benchmark_engine(
                                eng(engine_name, exe_path),
                                model_paths[engine_name],
                                cfg,
                                root / "logs",
                                model=cfg.model,
                                arm=arms[0] if engine_name == "genie" else arms[1],
                            )
                            self.assertEqual(row["status"], "dry-run")
                            self.assertIn("--ple", row["server_cmd"])
                            self.assertIn("--mmproj", row["server_cmd"])
                            mm_arg = row["server_cmd"][row["server_cmd"].index("--mmproj") + 1]
                            self.assertTrue(mm_arg.endswith(cfg.model.mmproj_file))

            # Negative control: non-dry-run with missing mmproj skips both genie and llama.cpp for vision/mmmu-pro.
            spec = MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]
            no_mmproj_dir = root / "no-mmproj-repo"
            shard1_no_mm, _ = _create_split_gguf_repo(
                no_mmproj_dir,
                "IQ1_M",
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M",
                num_shards=5,
            )
            for suite in ("vision", "mmmu-pro"):
                cfg_no_mm = BenchConfig(
                    paths=BenchPaths(home=root / f"bench-no-mm-{suite}", repo_root=root),
                    model=spec,
                    engines=("genie", "llama.cpp"),
                    suites=(suite,),
                    speculative_mode="off",
                    dry_run=False,
                )
                arms_no_mm = plan_arms(
                    cfg_no_mm,
                    spec,
                    {"genie": shard1_no_mm, "llama.cpp": shard1_no_mm},
                    {"genie": None, "llama.cpp": None},
                )
                for arm in arms_no_mm:
                    self.assertIsNotNone(
                        arm.skip_reason,
                        f"expected {arm.engine} without mmproj to be skipped for {suite}",
                    )

    def test_find_mmproj_sibling_prefers_exact_match_across_dirs_and_mmmu_pro_splash_mlx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            spec = MODEL_CATALOG["deepseek-v4.1-flash-iq1m"]
            subdir = root / "IQ1_M"
            subdir.mkdir()
            shard1 = subdir / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf"
            shard1.write_bytes(b"GGUF-stub")
            # Lower-precision sibling directly in subdir must NOT beat exact model.mmproj_file in parent dir.
            q8_local = subdir / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
            q8_local.write_bytes(b"q8-local")
            bf16_parent = root / spec.mmproj_file
            bf16_parent.write_bytes(b"bf16-parent")

            found = find_mmproj_sibling(shard1, spec)
            self.assertEqual(found, bf16_parent)

            # mmmu-pro-only suite must treat splash as vision-only (selecting MLX rather than GGUF).
            qwen_spec = MODEL_CATALOG["qwen4-35b-a3b"]
            paths = BenchPaths(home=root / "bench-splash-mmmu", repo_root=root)
            cfg_mmmu = BenchConfig(
                paths=paths,
                model=qwen_spec,
                engines=("splash",),
                suites=("mmmu-pro",),
                dry_run=True,
            )
            with mock.patch("bench.models.ensure_mlx", return_value=root / "mlx-dir") as mock_mlx:
                resolved = prepare_models(cfg_mmmu, model=qwen_spec)
            mock_mlx.assert_called_once()
            self.assertEqual(resolved["splash"], root / "mlx-dir")


if __name__ == "__main__":
    unittest.main()
