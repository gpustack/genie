"""Deterministic offline unit tests for Qwen3.8-Flash-Next GGUF bench support."""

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


MMPROJ_FILENAME = "mmproj-Qwen3.8-Flash-Next-BF16.gguf"


def _create_two_shard_subdir_gguf(
    root: Path,
    quant_subdir: str,
    prefix: str,
    *,
    with_mmproj: bool = True,
) -> tuple[Path, Path | None]:
    """Create a synthetic 2-shard GGUF layout (subdir or flat) with optional root mmproj."""

    target_dir = root / quant_subdir if quant_subdir else root
    target_dir.mkdir(parents=True, exist_ok=True)
    shard1 = target_dir / f"{prefix}-00001-of-00002.gguf"
    shard2 = target_dir / f"{prefix}-00002-of-00002.gguf"
    shard1.write_bytes(b"GGUF-SHARD-1-BACKBONE")
    shard2.write_bytes(b"GGUF-SHARD-2-PLE-IQ4NL")
    mmproj_path: Path | None = None
    if with_mmproj:
        mmproj_path = root / MMPROJ_FILENAME
        mmproj_path.write_bytes(b"GGUF-MMPROJ-BF16")
    return shard1, mmproj_path


class Qwen38FlashNextBenchTests(unittest.TestCase):
    def test_catalog_entries_and_defaults(self) -> None:
        expected = (
            (
                "qwen3.8-flash-next-coder-iq1m",
                "Qwen3.8-Flash-Next-Coder (IQ1_M)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
                "IQ1_M/*.gguf",
            ),
            (
                "qwen3.8-flash-next-iq3s",
                "Qwen3.8-Flash-Next (IQ3_S)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "IQ3_S/*.gguf",
            ),
            (
                "qwen3.8-flash-next-iq3xxs",
                "Qwen3.8-Flash-Next (IQ3_XXS)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "IQ3_XXS/*.gguf",
            ),
            (
                "qwen3.8-flash-next-iq2xs",
                "Qwen3.8-Flash-Next (IQ2_XS)",
                "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "IQ2_XS/*.gguf",
            ),
        )
        for key, display_name, repo, include_glob in expected:
            with self.subTest(key=key):
                spec = MODEL_CATALOG[key]
                self.assertEqual(spec.display_name, display_name)
                self.assertEqual(spec.gguf_repo, repo)
                self.assertEqual(spec.gguf_include, include_glob)
                self.assertEqual(spec.ple_file, "")
                self.assertEqual(spec.mmproj_file, MMPROJ_FILENAME)
                self.assertEqual(spec.mlx_repo, "")
                self.assertEqual(spec.base_repo, "Qwen/Qwen3.8-Flash-Next")
                self.assertTrue(spec.is_sparse_moe)
                self.assertTrue(spec.has_gdn_cached_state)
                self.assertTrue(spec.has_split_ple_shard)
                self.assertFalse(spec.supports_numeric_reasoning_effort)
                self.assertIsNone(spec.unsupported_engine_reason("genie"))
                self.assertIsNone(spec.unsupported_engine_reason("llama.cpp"))
                for unsupported in (
                    "dllm.cpp",
                    "mlx-lm",
                    "mlx-vlm",
                    "mlx-dspark",
                    "uzu",
                    "splash",
                    "strata",
                    "omlx",
                    "kapitsa",
                    "inferrax",
                ):
                    self.assertIsNotNone(spec.unsupported_engine_reason(unsupported))

        cfg_agentx = parse_config([
            "--home",
            "/tmp/test-q38fn-bench",
            "--models",
            "qwen3.8-flash-next-coder-iq1m",
            "--engines",
            "genie,llama.cpp",
            "--suites",
            "agentx",
        ])
        self.assertEqual(cfg_agentx.model.key, "qwen3.8-flash-next-coder-iq1m")
        self.assertEqual(cfg_agentx.suites, ("agentx",))
        self.assertEqual(cfg_agentx.context_length, 131072)
        self.assertEqual(cfg_agentx.agentx_concurrency, 2)
        self.assertFalse(suites_require_vision(cfg_agentx.suites))

        cfg_vis = parse_config([
            "--home",
            "/tmp/test-q38fn-bench",
            "--models",
            "qwen3.8-flash-next-iq3xxs",
            "--engines",
            "genie,llama.cpp",
            "--suites",
            "decode,vision",
        ])
        self.assertEqual(cfg_vis.model.key, "qwen3.8-flash-next-iq3xxs")
        self.assertEqual(cfg_vis.suites, ("decode", "vision"))
        self.assertTrue(suites_require_vision(cfg_vis.suites))

    def test_two_shard_subdir_and_flat_discovery_and_incomplete_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coder = MODEL_CATALOG["qwen3.8-flash-next-coder-iq1m"]
            shard1, mmproj = _create_two_shard_subdir_gguf(
                root / "coder-repo",
                "IQ1_M",
                "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M",
            )
            assert mmproj is not None

            resolved = find_gguf_shard1(root / "coder-repo", coder.gguf_include, ple_file=coder.ple_file)
            self.assertEqual(resolved, shard1)
            # Split Shard 2 is not misclassified as an external --ple file.
            self.assertIsNone(find_ple_sibling(shard1, coder))
            self.assertIsNone(find_ple_sibling(shard1.parent, coder))
            # Root mmproj resolves from shard1, subdir, and repo root.
            self.assertEqual(find_mmproj_sibling(shard1, coder), mmproj)
            self.assertEqual(find_mmproj_sibling(shard1.parent, coder), mmproj)
            self.assertEqual(find_mmproj_sibling(root / "coder-repo", coder), mmproj)

            # Negative control: missing or empty Shard 2 invalidates the split set.
            shard2 = shard1.parent / "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf"
            shard2.unlink()
            self.assertIsNone(find_gguf_shard1(root / "coder-repo", coder.gguf_include))
            shard2.write_bytes(b"")
            self.assertIsNone(find_gguf_shard1(root / "coder-repo", coder.gguf_include))

            # Flat local layout also resolves shard1 + sibling mmproj.
            flat_dir = root / "flat-local"
            flat_shard1, flat_mmproj = _create_two_shard_subdir_gguf(
                flat_dir,
                "",
                "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M",
            )
            self.assertEqual(find_gguf_shard1(flat_dir, "*.gguf"), flat_shard1)
            self.assertEqual(find_mmproj_sibling(flat_shard1, coder), flat_mmproj)

    def test_hf_snapshot_links_only_selected_variant_and_download_globs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            hf_hub = root / "hf-hub"
            coder = MODEL_CATALOG["qwen3.8-flash-next-coder-iq1m"]
            iq3xxs = MODEL_CATALOG["qwen3.8-flash-next-iq3xxs"]
            iq3s = MODEL_CATALOG["qwen3.8-flash-next-iq3s"]

            # 1. Dry-run text-only download uses variant subdir glob without mmproj.
            dry_text_cmds: list[list[str]] = []
            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch(
                    "bench.models._run",
                    side_effect=lambda cmd, env=None, dry_run=False: dry_text_cmds.append(cmd),
                ),
            ):
                cfg_text = BenchConfig(
                    paths=paths,
                    model=coder,
                    engines=("genie", "llama.cpp"),
                    suites=("agentx",),
                    dry_run=True,
                )
                resolved_text = prepare_models(cfg_text)

            self.assertEqual(len(dry_text_cmds), 1)
            self.assertIn("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", dry_text_cmds[0])
            self.assertIn("IQ1_M/*.gguf", dry_text_cmds[0])
            self.assertNotIn(MMPROJ_FILENAME, dry_text_cmds[0])
            self.assertEqual(resolved_text["genie"], resolved_text["llama.cpp"])
            self.assertTrue(str(resolved_text["genie"]).endswith("-00001-of-00002.gguf"))

            # 2. Dry-run vision download includes root mmproj alongside variant subdir glob.
            dry_vis_cmds: list[list[str]] = []
            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch(
                    "bench.models._run",
                    side_effect=lambda cmd, env=None, dry_run=False: dry_vis_cmds.append(cmd),
                ),
            ):
                cfg_vis = BenchConfig(
                    paths=paths,
                    model=iq3xxs,
                    engines=("genie", "llama.cpp"),
                    suites=("decode", "vision"),
                    dry_run=True,
                )
                resolved_vis = prepare_models(cfg_vis)

            self.assertEqual(len(dry_vis_cmds), 1)
            self.assertIn("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", dry_vis_cmds[0])
            self.assertIn("IQ3_XXS/*.gguf", dry_vis_cmds[0])
            self.assertIn(MMPROJ_FILENAME, dry_vis_cmds[0])
            self.assertEqual(resolved_vis["genie"], resolved_vis["llama.cpp"])
            self.assertTrue(str(resolved_vis["genie"]).endswith("-00001-of-00002.gguf"))

            # 3. Cached HF Hub snapshot containing IQ3_S + IQ3_XXS + IQ2_XS + root mmproj
            #    links ONLY IQ3_XXS shards (+ root mmproj) for qwen3.8-flash-next-iq3xxs.
            repo_slug = f"models--{iq3xxs.gguf_repo.replace('/', '--')}"
            snap_dir = hf_hub / repo_slug / "snapshots" / "rev001"
            refs_dir = hf_hub / repo_slug / "refs"
            refs_dir.mkdir(parents=True)
            (refs_dir / "main").write_text("rev001\n", encoding="utf-8")
            _create_two_shard_subdir_gguf(
                snap_dir, "IQ3_S", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S", with_mmproj=False
            )
            snap_iq3xxs_s1, snap_mmproj = _create_two_shard_subdir_gguf(
                snap_dir, "IQ3_XXS", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS", with_mmproj=True
            )
            _create_two_shard_subdir_gguf(
                snap_dir, "IQ2_XS", "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS", with_mmproj=False
            )
            assert snap_mmproj is not None

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")),
            ):
                cfg_snap = BenchConfig(
                    paths=paths,
                    model=iq3xxs,
                    engines=("genie", "llama.cpp"),
                    suites=("decode", "vision"),
                )
                resolved_snap = prepare_models(cfg_snap)

            self.assertEqual(resolved_snap["genie"], snap_iq3xxs_s1)
            self.assertEqual(resolved_snap["llama.cpp"], snap_iq3xxs_s1)
            dest_iq3xxs = paths.model_format_dir("gguf", iq3xxs.key)
            for idx in (1, 2):
                link = (
                    dest_iq3xxs
                    / "IQ3_XXS"
                    / f"Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-{idx:05d}-of-00002.gguf"
                )
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.resolve(), snap_iq3xxs_s1.parent / link.name)
            self.assertFalse((dest_iq3xxs / "IQ3_S").exists())
            self.assertFalse((dest_iq3xxs / "IQ2_XS").exists())
            link_mmproj = dest_iq3xxs / MMPROJ_FILENAME
            self.assertTrue(link_mmproj.is_symlink())
            self.assertEqual(link_mmproj.resolve(), snap_mmproj)

            # 4. Simulated download for IQ3_S populates IQ3_S/ + checks missing mmproj on vision.
            def _fake_dl(cmd: list[str], env=None, dry_run: bool = False) -> None:
                local_dir = Path(cmd[cmd.index("--local-dir") + 1])
                _create_two_shard_subdir_gguf(
                    local_dir,
                    "IQ3_S",
                    "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S",
                    with_mmproj=MMPROJ_FILENAME in cmd,
                )

            # Delete IQ3_S from snap first so ensure_gguf triggers download path.
            for p in (snap_dir / "IQ3_S").iterdir():
                p.unlink()
            (snap_dir / "IQ3_S").rmdir()

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch("bench.models._hf_cli", return_value=["hf", "download"]),
                mock.patch("bench.models._run", side_effect=_fake_dl),
            ):
                cfg_dl = BenchConfig(
                    paths=paths,
                    model=iq3s,
                    engines=("genie",),
                    suites=("decode",),
                )
                s1_dl = ensure_genie(cfg_dl, iq3s)
            self.assertEqual(
                s1_dl,
                paths.model_format_dir("gguf", iq3s.key)
                / "IQ3_S"
                / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            )
            # Negative control: vision suite errors when download leaves mmproj missing.
            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(root / "hf-empty")}, clear=False),
                mock.patch("bench.models._hf_cli", return_value=["hf", "download"]),
                mock.patch("bench.models._run", return_value=None),
            ):
                cfg_vis_fail = BenchConfig(
                    paths=paths,
                    model=iq3s,
                    engines=("genie",),
                    suites=("vision",),
                )
                with self.assertRaises(RuntimeError):
                    ensure_gguf(cfg_vis_fail, iq3s)

    def test_genie_and_llama_server_commands_for_text_agentx_and_vision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            def eng(name: str, exe: str) -> BuiltEngine:
                return BuiltEngine(name, Path(exe), root, "deadbeef", "1.0")

            for model_key, quant_subdir, prefix in (
                ("qwen3.8-flash-next-coder-iq1m", "IQ1_M", "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M"),
                ("qwen3.8-flash-next-iq3s", "IQ3_S", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"),
                ("qwen3.8-flash-next-iq3xxs", "IQ3_XXS", "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS"),
                ("qwen3.8-flash-next-iq2xs", "IQ2_XS", "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS"),
            ):
                with self.subTest(model_key=model_key):
                    spec = MODEL_CATALOG[model_key]
                    repo_dir = root / model_key
                    shard1, mmproj_path = _create_two_shard_subdir_gguf(
                        repo_dir, quant_subdir, prefix, with_mmproj=True
                    )
                    assert mmproj_path is not None

                    # 1. Text-only AgentX (even with mmproj on disk!):
                    #    - genie passes --no-vision and omits --mmproj / --ple
                    #    - llama.cpp passes -lm mmap --lazy-mode on --jinja and omits --mmproj / --ple
                    cfg_ax = BenchConfig(
                        paths=paths,
                        model=spec,
                        engines=("genie", "llama.cpp"),
                        suites=("agentx",),
                        context_length=131072,
                        agentx_concurrency=2,
                        align_concurrency=True,
                        speculative_mode="off",
                        genie_prefix_cache_cold=True,
                    )
                    cmd_g_ax, mid_g, _ = server_command(
                        eng("genie", "/bin/genie"),
                        shard1,
                        8010,
                        cfg_ax,
                        prefix_cache=True,
                        model=spec,
                        prefix_cache_cold_dir=root / "cold",
                    )
                    self.assertEqual(cmd_g_ax[:4], ["/bin/genie", "serve", "--model", str(shard1)])
                    self.assertIn("--no-vision", cmd_g_ax)
                    self.assertNotIn("--mmproj", cmd_g_ax)
                    self.assertNotIn("--ple", cmd_g_ax)
                    self.assertEqual(mid_g, shard1.name)

                    cmd_l_ax, mid_l, _ = server_command(
                        eng("llama.cpp", "/bin/llama-server"),
                        shard1,
                        8011,
                        cfg_ax,
                        prefix_cache=True,
                        model=spec,
                    )
                    self.assertEqual(cmd_l_ax[:3], ["/bin/llama-server", "-m", str(shard1)])
                    self.assertIn("-lm", cmd_l_ax)
                    self.assertEqual(cmd_l_ax[cmd_l_ax.index("-lm") + 1], "mmap")
                    self.assertIn("--lazy-mode", cmd_l_ax)
                    self.assertEqual(cmd_l_ax[cmd_l_ax.index("--lazy-mode") + 1], "on")
                    self.assertIn("--jinja", cmd_l_ax)
                    self.assertNotIn("--mmproj", cmd_l_ax)
                    self.assertNotIn("--ple", cmd_l_ax)
                    self.assertEqual(mid_l, shard1.name)

                    # 2. Vision suite: both genie and llama.cpp attach --mmproj <mmproj_path>
                    #    and genie omits --no-vision.
                    cfg_vis = BenchConfig(
                        paths=paths,
                        model=spec,
                        engines=("genie", "llama.cpp"),
                        suites=("decode", "vision"),
                        speculative_mode="off",
                    )
                    cmd_g_vis, _, _ = server_command(
                        eng("genie", "/bin/genie"),
                        shard1,
                        8010,
                        cfg_vis,
                        model=spec,
                    )
                    self.assertIn("--mmproj", cmd_g_vis)
                    self.assertEqual(cmd_g_vis[cmd_g_vis.index("--mmproj") + 1], str(mmproj_path))
                    self.assertNotIn("--no-vision", cmd_g_vis)

                    cmd_l_vis, _, _ = server_command(
                        eng("llama.cpp", "/bin/llama-server"),
                        shard1,
                        8011,
                        cfg_vis,
                        model=spec,
                    )
                    self.assertIn("--mmproj", cmd_l_vis)
                    self.assertEqual(cmd_l_vis[cmd_l_vis.index("--mmproj") + 1], str(mmproj_path))
                    self.assertIn("-lm", cmd_l_vis)
                    self.assertEqual(cmd_l_vis[cmd_l_vis.index("-lm") + 1], "mmap")
                    self.assertIn("--lazy-mode", cmd_l_vis)
                    self.assertEqual(cmd_l_vis[cmd_l_vis.index("--lazy-mode") + 1], "on")
                    self.assertIn("--jinja", cmd_l_vis)

                    # 3. Directory overrides (repo root, quant subdir, flat dir) resolve shard1 + mmproj.
                    for dir_override in (repo_dir, shard1.parent):
                        cmd_dir, _, _ = server_command(
                            eng("genie", "/bin/genie"),
                            dir_override,
                            8010,
                            cfg_vis,
                            model=spec,
                        )
                        self.assertEqual(cmd_dir[cmd_dir.index("--model") + 1], str(shard1))
                        self.assertEqual(cmd_dir[cmd_dir.index("--mmproj") + 1], str(mmproj_path))

                    # Alignment summary omits raw --mmproj path and reflects GDN/sparse-MoE state.
                    align_g = describe_arm_alignment("genie", spec.key, cmd_g_vis, cfg_vis, False)
                    self.assertNotIn(str(mmproj_path), align_g["flags"])
                    self.assertIn("exact cached", align_g["state_format"])
                    self.assertIn("sparse-MoE", align_g["ane"])

                    # AgentX tokenizer falls back to Qwen/Qwen3.8-Flash-Next.
                    self.assertEqual(resolve_agentx_tokenizer(shard1, spec), "Qwen/Qwen3.8-Flash-Next")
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
                    self.assertEqual(ax_cmd[ax_cmd.index("--tokenizer") + 1], "Qwen/Qwen3.8-Flash-Next")

            # Flat local --model-dir layout also resolves shard1 + mmproj cleanly.
            flat_dir = root / "flat-local"
            flat_s1, flat_mm = _create_two_shard_subdir_gguf(
                flat_dir, "", "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M", with_mmproj=True
            )
            coder = MODEL_CATALOG["qwen3.8-flash-next-coder-iq1m"]
            cfg_flat = BenchConfig(
                paths=paths,
                model=coder,
                engines=("genie",),
                suites=("vision",),
                speculative_mode="off",
            )
            cmd_flat, _, _ = server_command(
                eng("genie", "/bin/genie"), flat_dir, 8010, cfg_flat, model=coder
            )
            self.assertEqual(cmd_flat[cmd_flat.index("--model") + 1], str(flat_s1))
            self.assertEqual(cmd_flat[cmd_flat.index("--mmproj") + 1], str(flat_mm))

            # Missing mmproj in non-dry-run vision suite skips both genie and llama.cpp.
            no_mm_dir = root / "no-mm-repo"
            no_mm_s1, _ = _create_two_shard_subdir_gguf(
                no_mm_dir, "IQ1_M", "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M", with_mmproj=False
            )
            arms_no_mm = plan_arms(
                cfg_flat,
                coder,
                {"genie": no_mm_s1, "llama.cpp": no_mm_s1},
                {"genie": None, "llama.cpp": None},
            )
            for arm in arms_no_mm:
                self.assertIsNotNone(arm.skip_reason)

    def test_dry_run_cli_verification_for_agentx_and_decode_vision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            hf_hub = root / "hf-empty"

            def eng(name: str, exe: str) -> BuiltEngine:
                return BuiltEngine(name, Path(exe), root, "deadbeef", "1.0")

            for model_key, suite_arg, expect_mmproj in (
                ("qwen3.8-flash-next-coder-iq1m", "agentx", False),
                ("qwen3.8-flash-next-iq3xxs", "decode,vision", True),
            ):
                with self.subTest(model_key=model_key, suite=suite_arg):
                    bench_home = root / f"home-{model_key}"
                    cfg = parse_config([
                        "--home",
                        str(bench_home),
                        "--models",
                        model_key,
                        "--engines",
                        "genie,llama.cpp",
                        "--suites",
                        suite_arg,
                        "--dry-run",
                    ])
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
                        [(a.engine, a.skip_reason) for a in arms if a.variant == "baseline"],
                        [("genie", None), ("llama.cpp", None)],
                    )

                    baseline_arms = {a.engine: a for a in arms if a.variant == "baseline"}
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
                            arm=baseline_arms[engine_name],
                        )
                        self.assertEqual(row["status"], "dry-run")
                        cmd = row["server_cmd"]
                        if expect_mmproj:
                            self.assertIn("--mmproj", cmd)
                            mm_arg = cmd[cmd.index("--mmproj") + 1]
                            self.assertTrue(mm_arg.endswith(MMPROJ_FILENAME))
                            if engine_name == "genie":
                                self.assertNotIn("--no-vision", cmd)
                        else:
                            self.assertNotIn("--mmproj", cmd)
                            if engine_name == "genie":
                                self.assertIn("--no-vision", cmd)
                        if engine_name == "llama.cpp":
                            self.assertIn("-lm", cmd)
                            self.assertEqual(cmd[cmd.index("-lm") + 1], "mmap")
                            self.assertIn("--lazy-mode", cmd)
                            self.assertEqual(cmd[cmd.index("--lazy-mode") + 1], "on")
                            self.assertIn("--jinja", cmd)

    def test_model_dir_override_preserves_hf_symlinked_gguf_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            blobs_dir = root / "blobs"
            snap_dir = root / "snapshots" / "rev001" / "IQ1_M"
            blobs_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)
            blob = blobs_dir / "deadbeef01234567"
            blob.write_bytes(b"GGUF")
            shard1 = snap_dir / "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"
            shard1.symlink_to("../../../blobs/deadbeef01234567")

            paths = BenchPaths(home=root / "bench", repo_root=root)
            coder = MODEL_CATALOG["qwen3.8-flash-next-coder-iq1m"]
            cfg = BenchConfig(
                paths=paths,
                model=coder,
                engines=("genie", "llama.cpp"),
                suites=("decode",),
                model_overrides={"genie": shard1, "llama.cpp": shard1},
            )
            resolved = prepare_models(cfg, model=coder)
            for eng_name in ("genie", "llama.cpp"):
                self.assertEqual(resolved[eng_name].name, shard1.name)
                self.assertEqual(resolved[eng_name].parent.name, "IQ1_M")


if __name__ == "__main__":
    unittest.main()
