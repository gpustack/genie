"""Unit tests for the cross-engine & DFlash2 benchmark suite."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from bench.config import BenchConfig, BenchPaths, ENGINE_REPOS, MODEL_CATALOG
from bench.engines import BuiltEngine, build_splash
from bench.models import (
    is_dflash2_dir_ready,
    is_dflash2_gguf_ready,
    is_genie_ready,
    is_gguf_ready,
    is_mlx_ready,
    prepare_drafts,
    prepare_models,
)
from bench.report import (
    compute_dflash2_comparisons,
    compute_greedy_agreement,
    render_markdown,
    render_multi_model_markdown,
    write_outputs,
)
from bench.runner import (
    VisionUnsupportedError,
    benchmark_engine,
    describe_arm_alignment,
    detect_vision_capability,
    make_multiturn_prompts,
    make_prompt,
    make_synthetic_png,
    make_vision_messages,
    make_vision_multiturn_messages,
    omlx_model_settings,
    plan_arms,
    png_to_data_url,
    sample_rss_kib,
    send_chat_stream,
    server_command,
)
from bench.vision import is_vision_unsupported_error, parse_vision_size
from run import main as bench_main, parse_config


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "mock-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        max_tokens = int(req.get("max_tokens", 1))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        tokens = ["OK"] if max_tokens == 1 else ["Hello", " world", " from", " mock"]
        for tok in tokens[:max_tokens]:
            chunk = {"choices": [{"delta": {"content": tok}, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()

        final = {
            "choices": [{"delta": {}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 64, "completion_tokens": min(max_tokens, len(tokens))},
        }
        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class BenchSuiteTests(unittest.TestCase):
    def test_parse_config_defaults_and_overrides(self) -> None:
        cfg = parse_config([
            "--home",
            "/tmp/test-genie-bench",
            "--model",
            "qwen3.8-27b",
            "--engines",
            "genie,uzu,splash",
            "--suites",
            "prefill,decode",
            "--model-dir",
            "genie=/tmp/my-genie",
            "--pin",
            "uzu=abc123",
            "--no-update",
            "--dry-run",
        ])
        self.assertEqual(cfg.model.key, "qwen3.8-27b")
        self.assertEqual([m.key for m in cfg.models], ["qwen3.8-27b"])
        self.assertEqual(cfg.engines, ("genie", "uzu", "splash"))
        self.assertEqual(cfg.suites, ("prefill", "decode"))
        self.assertEqual(cfg.speculative_mode, "both")
        self.assertFalse(cfg.force_drafter)
        self.assertFalse(cfg.splash_disable_ane)
        self.assertFalse(cfg.update_engines)
        self.assertTrue(cfg.dry_run)
        self.assertEqual(cfg.model_overrides["genie"], Path("/tmp/my-genie"))
        self.assertEqual(cfg.engine_pins["uzu"], "abc123")

    def test_parse_config_multi_model_and_dflash2_flags_and_rejections(self) -> None:
        cfg = parse_config([
            "--home",
            "/tmp/test-genie-bench",
            "--models",
            "qwen3.8-27b,qwen3.5-9b,qwen3.8-27b",
            "--speculative-mode",
            "on",
            "--draft-dir",
            "genie=/tmp/draft-genie",
            "--draft-dir",
            "llama.cpp=/tmp/draft.gguf",
            "--force-drafter",
            "--splash-disable-ane",
        ])
        self.assertEqual([m.key for m in cfg.models], ["qwen3.8-27b", "qwen3.5-9b"])
        self.assertEqual(cfg.model.key, "qwen3.8-27b")
        self.assertEqual(cfg.speculative_mode, "on")
        self.assertTrue(cfg.force_drafter)
        self.assertTrue(cfg.splash_disable_ane)
        self.assertEqual(cfg.draft_overrides["genie"], Path("/tmp/draft-genie"))
        self.assertEqual(cfg.draft_overrides["llama.cpp"], Path("/tmp/draft.gguf"))

        # Validation gates: reject unknown models, modes, and malformed overrides.
        for bad_argv in (
            ["--models", "nonexistent-model"],
            ["--models", ","],
            ["--speculative-mode", "auto"],
            ["--draft-dir", "badengine=/tmp/x"],
            ["--draft-dir", "genie_missing_equals"],
        ):
            with self.subTest(bad_argv=bad_argv), mock.patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_config(bad_argv)

        paths = BenchPaths(home=Path("/tmp/x"), repo_root=Path("/tmp/x"))
        with self.assertRaises(ValueError):
            paths.draft_dir("unknown-fmt", "qwen3.8-27b")
        with self.assertRaises(ValueError):
            BenchConfig(
                paths=paths,
                models=(MODEL_CATALOG["qwen3.8-27b"],),
                model=MODEL_CATALOG["qwen3.5-9b"],
            )

    def test_catalog_verified_entries_and_engine_capabilities(self) -> None:
        q38 = MODEL_CATALOG["qwen3.8-27b"]
        self.assertEqual(q38.gguf_file, "Qwen3.8-27B-UD-Q4_K_M.gguf")
        self.assertEqual(q38.uzu_model_id, "trymirai/Qwen3.8-27B-M")
        self.assertEqual(q38.dflash2_genie_subdir, "BF16/DFlash2-FP8")
        self.assertEqual(q38.dflash2_gguf_repo, "z-lab/Qwen3.8-27B-DFlash2-GGUF")
        self.assertEqual(q38.dflash2_gguf_file, "Qwen3.8-27B-DFlash2-Q8_0.gguf")
        self.assertEqual(q38.dflash2_bf16_repo, "incoai/Qwen3.8-27B-DFlash2")

        q9b = MODEL_CATALOG["qwen3.5-9b"]
        self.assertEqual(q9b.gguf_file, "Qwen3.5-9B-Q4_K_M.gguf")
        self.assertEqual(q9b.uzu_model_id, "trymirai/Qwen3.5-9B-M")
        self.assertEqual(q9b.dflash2_genie_repo, "")
        self.assertEqual(q9b.dflash2_gguf_repo, "")
        self.assertEqual(q9b.dflash2_bf16_repo, "")

        q27b = MODEL_CATALOG["qwen3.5-27b"]
        self.assertEqual(q27b.gguf_file, "Qwen3.5-27B-Q4_K_M.gguf")
        self.assertEqual(q27b.uzu_model_id, "")

        q36 = MODEL_CATALOG["qwen3.6-35b-a3b"]
        self.assertEqual(q36.gguf_file, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
        self.assertEqual(q36.dflash2_bf16_repo, "incoai/Qwen3.6-35B-A3B-DFlash2")

        ink = MODEL_CATALOG["inkling-2-mini"]
        self.assertEqual(ink.display_name, "Inkling-2-Mini (4-bit)")
        self.assertEqual(ink.gguf_repo, "unsloth/Inkling-2-Mini-GGUF")
        self.assertEqual(ink.gguf_file, "Inkling-2-Mini-UD-Q4_K_M.gguf")
        self.assertEqual(ink.mmproj_file, "mmproj-BF16.gguf")
        self.assertEqual(ink.mlx_repo, "mlx-community/Inkling-2-Mini-4bit")
        self.assertEqual(ink.base_repo, "thinkingmachines/Inkling-2-Mini")
        self.assertEqual(ink.splash_model, "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M")
        self.assertEqual(ink.dflash2_bf16_repo, "incoai/Inkling-2-Mini-DFlash2")
        self.assertIn("inkling2_loop", ink.unsupported_engine_reason("mlx-lm") or "")
        self.assertIn("inkling2_loop", ink.unsupported_engine_reason("uzu") or "")
        self.assertIsNone(ink.unsupported_engine_reason("genie"))
        self.assertIn("inkling2_loop", ink.unsupported_dflash2_reason("llama.cpp") or "")
        self.assertIsNone(ink.unsupported_dflash2_reason("genie"))
        # ModelSpec remains hashable as a frozen dataclass.
        self.assertEqual(len({q38, ink}), 2)

        self.assertEqual(ENGINE_REPOS["genie"].dflash2_mode, "toggleable")
        self.assertEqual(ENGINE_REPOS["llama.cpp"].dflash2_mode, "toggleable")
        self.assertEqual(ENGINE_REPOS["mlx-dspark"].dflash2_mode, "toggleable")
        self.assertEqual(ENGINE_REPOS["splash"].dflash2_mode, "always-on")
        self.assertEqual(ENGINE_REPOS["uzu"].dflash2_mode, "bundled")
        self.assertEqual(ENGINE_REPOS["mlx-lm"].dflash2_mode, "unsupported")

    def test_model_cache_reuse_skips_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = BenchPaths(home=root, repo_root=root)
            model = MODEL_CATALOG["qwen3.8-27b"]

            gguf_dir = paths.model_format_dir("gguf", model.key)
            gguf_dir.mkdir(parents=True)
            (gguf_dir / model.gguf_file).write_bytes(b"GGUF-DATA")

            mlx_dir = paths.model_format_dir("mlx", model.key)
            mlx_dir.mkdir(parents=True)
            (mlx_dir / "config.json").write_text("{}")
            (mlx_dir / "tokenizer.json").write_text("{}")
            (mlx_dir / "model.safetensors").write_bytes(b"MLX")

            genie_dir = paths.model_format_dir("genie", model.key)
            genie_dir.mkdir(parents=True)
            (genie_dir / "index.json").write_text("{}")
            (genie_dir / "config.json").write_text("{}")
            (genie_dir / "tokenizer.json").write_text("{}")
            (genie_dir / "shard.safetensors").write_bytes(b"GENIE")

            self.assertTrue(is_gguf_ready(gguf_dir, model.gguf_file))
            self.assertTrue(is_mlx_ready(mlx_dir))
            self.assertTrue(is_genie_ready(genie_dir))

            cfg = BenchConfig(
                paths=paths,
                model=model,
                engines=("genie", "llama.cpp", "mlx-lm", "splash"),
            )
            resolved = prepare_models(cfg)
            self.assertEqual(resolved["llama.cpp"], gguf_dir / model.gguf_file)
            self.assertEqual(resolved["splash"], gguf_dir / model.gguf_file)
            self.assertEqual(resolved["mlx-lm"], mlx_dir)
            self.assertEqual(resolved["genie"], genie_dir)

            # When no separate converted Genie dir exists, Genie shares the cached MLX dir.
            for child in genie_dir.iterdir():
                child.unlink()
            genie_dir.rmdir()
            resolved_shared = prepare_models(cfg)
            self.assertEqual(resolved_shared["genie"], mlx_dir)

            # Models without an upstream uzu_model_id resolve uzu -> None cleanly.
            q27b = MODEL_CATALOG["qwen3.5-27b"]
            cfg_uzu = BenchConfig(paths=paths, model=q27b, engines=("uzu",))
            self.assertEqual(prepare_models(cfg_uzu, model=q27b), {"uzu": None})

    def test_dflash2_draft_cache_reuse_and_hf_hub_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            hf_hub = root / "hf-hub"
            model = MODEL_CATALOG["qwen3.8-27b"]

            gguf_draft_dir = paths.draft_dir("gguf", model.key)
            gguf_draft_dir.mkdir(parents=True)
            gguf_draft_file = gguf_draft_dir / model.dflash2_gguf_file
            gguf_draft_file.write_bytes(b"GGUF-DFLASH2")

            bf16_draft_dir = paths.draft_dir("bf16", model.key)
            bf16_draft_dir.mkdir(parents=True)
            (bf16_draft_dir / "config.json").write_text("{}")
            (bf16_draft_dir / "model.safetensors").write_bytes(b"BF16")

            self.assertEqual(bf16_draft_dir, paths.models_dir / model.key / "dflash2-bf16")
            self.assertEqual(gguf_draft_dir, paths.models_dir / model.key / "dflash2-gguf")
            self.assertTrue(is_dflash2_gguf_ready(gguf_draft_dir, model.dflash2_gguf_file))
            self.assertTrue(is_dflash2_dir_ready(bf16_draft_dir))

            with (
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_hub)}, clear=False),
                mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")),
            ):
                cfg_both = BenchConfig(paths=paths, model=model, speculative_mode="both")
                drafts_both = prepare_drafts(cfg_both, model)
                # genie, mlx-dspark, and splash share one DFlash2 BF16 directory.
                self.assertEqual(drafts_both["genie"], bf16_draft_dir)
                self.assertEqual(drafts_both["mlx-dspark"], bf16_draft_dir)
                self.assertEqual(drafts_both["splash"], bf16_draft_dir)
                self.assertEqual(drafts_both["llama.cpp"], gguf_draft_file)
                self.assertIsNone(drafts_both["uzu"])
                self.assertIsNone(drafts_both["mlx-lm"])

                # Under speculative_mode="off", Splash still gets its mandatory BF16 draft,
                # while toggleable engines do not request drafts.
                cfg_off = BenchConfig(paths=paths, model=model, speculative_mode="off")
                drafts_off = prepare_drafts(cfg_off, model)
                self.assertIsNone(drafts_off["genie"])
                self.assertIsNone(drafts_off["llama.cpp"])
                self.assertEqual(drafts_off["splash"], bf16_draft_dir)

                # Remove BENCH_HOME BF16 draft and verify local HF Hub snapshot fallback.
                for child in bf16_draft_dir.iterdir():
                    child.unlink()
                bf16_draft_dir.rmdir()
                repo_slug = f"models--{model.dflash2_bf16_repo.replace('/', '--')}"
                snap_dir = hf_hub / repo_slug / "snapshots" / "deadbeef1234"
                snap_dir.mkdir(parents=True)
                (snap_dir / "config.json").write_text("{}")
                (snap_dir / "model.safetensors").write_bytes(b"HF-BF16")
                refs_dir = hf_hub / repo_slug / "refs"
                refs_dir.mkdir(parents=True)
                (refs_dir / "main").write_text("deadbeef1234\n")

                drafts_hf = prepare_drafts(cfg_both, model)
                self.assertEqual(drafts_hf["genie"], snap_dir)
                self.assertEqual(drafts_hf["mlx-dspark"], snap_dir)
                self.assertEqual(drafts_hf["splash"], snap_dir)

            # Missing explicit --draft-dir override must fail immediately when not dry-run.
            bad_cfg = BenchConfig(
                paths=paths,
                model=model,
                engines=("genie",),
                speculative_mode="on",
                draft_overrides={"genie": root / "does-not-exist"},
            )
            with self.assertRaises(RuntimeError):
                prepare_drafts(bad_cfg, model)

    def test_plan_arms_across_speculative_modes_and_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = BenchPaths(home=root, repo_root=root)
            q38 = MODEL_CATALOG["qwen3.8-27b"]
            q9b = MODEL_CATALOG["qwen3.5-9b"]

            uzu_plain = root / "uzu-plain"
            uzu_plain.mkdir()
            uzu_bundled = root / "uzu-bundled"
            (uzu_bundled / "speculator").mkdir(parents=True)

            model_paths = {
                "genie": root / "mlx",
                "llama.cpp": root / "model.gguf",
                "mlx-lm": root / "mlx",
                "mlx-vlm": root / "mlx",
                "mlx-dspark": root / "mlx",
                "uzu": uzu_plain,
                "splash": root / "model.gguf",
                "omlx": root / "mlx",
                "kapitsa": root / "mlx",
                "inferrax": root / "mlx",
            }
            draft_paths_q38 = {
                "genie": root / "draft-fp8",
                "llama.cpp": root / "draft.gguf",
                "mlx-lm": None,
                "mlx-vlm": None,
                "mlx-dspark": root / "draft-bf16",
                "uzu": None,
                "splash": root / "draft-bf16",
                "omlx": root / "draft-bf16",
                "kapitsa": root / "draft-bf16",
                "inferrax": root / "draft-bf16",
            }

            # 1. speculative_mode == "off"
            cfg_off = BenchConfig(paths=paths, model=q38, speculative_mode="off")
            arms_off = plan_arms(cfg_off, q38, model_paths, draft_paths_q38)
            self.assertEqual(
                [(a.display_name, a.variant, a.dflash2, a.skip_reason) for a in arms_off],
                [
                    ("genie", "baseline", False, None),
                    ("dllm.cpp", "baseline", False, "dllm.cpp only supports block-diffusion models (clover_moe)"),
                    ("llama.cpp", "baseline", False, None),
                    ("mlx-lm", "baseline", False, None),
                    ("mlx-vlm", "baseline", False, None),
                    ("mlx-dspark", "baseline", False, None),
                    ("uzu", "baseline", False, None),
                    ("splash+dflash2", "dflash2 (always-on)", True, None),
                    ("strata", "baseline", False, "strata-inkling only supports Inkling-2-Mini (.strata)"),
                    ("omlx", "baseline", False, None),
                    ("kapitsa", "baseline", False, None),
                    ("inferrax", "baseline", False, None),
                ],
            )
            # uzu with <model>/speculator/ detected even under "off"
            arms_off_bundled = plan_arms(
                cfg_off, q38, {**model_paths, "uzu": uzu_bundled}, draft_paths_q38
            )
            uzu_arm = next(a for a in arms_off_bundled if a.engine == "uzu")
            self.assertEqual((uzu_arm.display_name, uzu_arm.variant), ("uzu (bundled df2)", "bundled-speculator"))

            # 2. speculative_mode == "on"
            cfg_on = BenchConfig(paths=paths, model=q38, speculative_mode="on")
            arms_on = plan_arms(cfg_on, q38, model_paths, draft_paths_q38)
            self.assertEqual(
                [(a.display_name, a.variant, a.dflash2, bool(a.skip_reason)) for a in arms_on],
                [
                    ("genie+dflash2", "dflash2", True, False),
                    ("dllm.cpp", "baseline", False, True),
                    ("llama.cpp+dflash2", "dflash2", True, False),
                    ("mlx-lm", "dflash2", False, True),
                    ("mlx-vlm", "dflash2", False, True),
                    ("mlx-dspark+dflash2", "dflash2", True, False),
                    ("uzu (bundled df2)", "bundled-speculator", False, False),
                    ("splash+dflash2", "dflash2 (always-on)", True, False),
                    ("strata", "baseline", False, True),
                    ("omlx+dflash2", "dflash2", True, False),
                    ("kapitsa+dflash2", "dflash2", True, False),
                    ("inferrax+dflash2", "dflash2", True, False),
                ],
            )
            mlx_arm_on = next(a for a in arms_on if a.engine == "mlx-lm")
            self.assertIn("ArraysCache", mlx_arm_on.skip_reason or "")

            # 3. speculative_mode == "both" on qwen3.8-27b
            cfg_both = BenchConfig(paths=paths, model=q38, speculative_mode="both")
            arms_both = plan_arms(cfg_both, q38, {**model_paths, "uzu": uzu_bundled}, draft_paths_q38)
            self.assertEqual(
                [a.display_name for a in arms_both],
                [
                    "genie",
                    "genie+dflash2",
                    "dllm.cpp",
                    "llama.cpp",
                    "llama.cpp+dflash2",
                    "mlx-lm",
                    "mlx-vlm",
                    "mlx-dspark",
                    "mlx-dspark+dflash2",
                    "uzu (bundled df2)",
                    "splash+dflash2",
                    "strata",
                    "omlx",
                    "omlx+dflash2",
                    "kapitsa",
                    "kapitsa+dflash2",
                    "inferrax",
                    "inferrax+dflash2",
                ],
            )

            # 4. speculative_mode == "both" on qwen3.5-9b (no DFlash2 drafters configured)
            no_drafts = {k: None for k in model_paths}
            arms_q9b = plan_arms(cfg_both, q9b, model_paths, no_drafts)
            by_disp = {a.display_name: a for a in arms_q9b}
            self.assertIsNone(by_disp["genie"].skip_reason)
            self.assertIn("qwen3.5-9b", by_disp["genie+dflash2"].skip_reason or "")
            self.assertIsNone(by_disp["llama.cpp"].skip_reason)
            self.assertIn("qwen3.5-9b", by_disp["llama.cpp+dflash2"].skip_reason or "")
            self.assertIn("qwen3.5-9b", by_disp["splash+dflash2"].skip_reason or "")

    def test_server_command_all_five_engines_and_dflash2(self) -> None:
        paths = BenchPaths(home=Path("/bench"), repo_root=Path("/repo"))
        q38 = MODEL_CATALOG["qwen3.8-27b"]
        cfg = BenchConfig(paths=paths, model=q38, context_length=8192)
        cfg_flags = BenchConfig(
            paths=paths,
            model=q38,
            context_length=4096,
            force_drafter=True,
            splash_disable_ane=True,
        )

        def eng(name: str, bin_path: str) -> BuiltEngine:
            return BuiltEngine(name, Path(bin_path), Path("/src"), "deadbeef", "1.0")

        # 1. genie baseline (prefix cache off -> --no-prefix-cache), cached (default on), aligned concurrency & +dflash2
        cmd_g, mid_g, env_g = server_command(eng("genie", "/bin/genie"), Path("/m/qwen38"), 8001, cfg)
        self.assertEqual(
            cmd_g,
            [
                "/bin/genie",
                "serve",
                "--model",
                "/m/qwen38",
                "--host",
                "127.0.0.1",
                "--port",
                "8001",
                "--context",
                "8192",
                "--no-speculative",
                "--no-prefix-cache",
            ],
        )
        self.assertEqual(mid_g, "qwen38")
        self.assertEqual(env_g, {})

        cmd_g_cached, _, _ = server_command(
            eng("genie", "/bin/genie"),
            Path("/m/qwen38"),
            8001,
            cfg,
            prefix_cache=True,
        )
        self.assertNotIn("--prefix-cache", cmd_g_cached)
        self.assertNotIn("--no-prefix-cache", cmd_g_cached)
        self.assertIn("--prefix-cache-page-size", cmd_g_cached)
        self.assertIn("--prefix-cache-salt", cmd_g_cached)

        cmd_gd, _, env_gd = server_command(
            eng("genie", "/bin/genie"),
            Path("/m/qwen38"),
            8001,
            cfg_flags,
            draft_path=Path("/d/genie-fp8"),
            dflash2=True,
        )
        self.assertIn("--speculative", cmd_gd)
        self.assertEqual(cmd_gd[cmd_gd.index("--speculative") + 1], "/d/genie-fp8")
        self.assertIn("--no-prefix-cache", cmd_gd)
        self.assertEqual(env_gd, {"GENIE_SPEC_FORCE": "1"})

        with self.assertRaises(ValueError):
            server_command(eng("genie", "/bin/genie"), Path("/m/qwen38"), 8001, cfg, dflash2=True)

        # 2. llama.cpp baseline & +dflash2
        cmd_l, _, _ = server_command(
            eng("llama.cpp", "/bin/llama-server"),
            Path("/m/qwen38.gguf"),
            8002,
            cfg,
            prefix_cache=False,
            draft_path=Path("/d/dflash2.gguf"),
            dflash2=True,
        )
        self.assertEqual(
            cmd_l,
            [
                "/bin/llama-server",
                "-m",
                "/m/qwen38.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "8002",
                "-c",
                "8192",
                "-ngl",
                "999",
                "-fa",
                "auto",
                "-md",
                "/d/dflash2.gguf",
                "--spec-type",
                "draft-dflash2",
                "--spec-draft-n-max",
                "7",
                "-ngld",
                "999",
                "-cram",
                "0",
                "-sps",
                "0",
                "--no-context-shift",
            ],
        )

        # 3. mlx-lm
        cmd_m, mid_m, _ = server_command(eng("mlx-lm", "/bin/mlx_lm.server"), Path("/m/mlx"), 8003, cfg)
        self.assertEqual(
            cmd_m,
            [
                "/bin/mlx_lm.server",
                "--model",
                "/m/mlx",
                "--host",
                "127.0.0.1",
                "--port",
                "8003",
                "--prompt-cache-size",
                "0",
            ],
        )
        self.assertEqual(mid_m, "/m/mlx")

        # 3b. mlx-dspark baseline & +dflash2 & aligned concurrency
        cfg_aligned = BenchConfig(
            paths=paths,
            model=q38,
            context_length=8192,
            concurrencies=(2, 4, 8),
            align_concurrency=True,
        )
        cmd_ds_base, mid_ds, _ = server_command(
            eng("mlx-dspark", "/bin/mlx-dspark"), Path("/m/mlx"), 8006, cfg_aligned, prefix_cache=False
        )
        self.assertEqual(
            cmd_ds_base,
            [
                "/bin/mlx-dspark",
                "serve",
                "--mode",
                "baseline",
                "--model",
                "/m/mlx",
                "--host",
                "127.0.0.1",
                "--port",
                "8006",
                "--context-window",
                "8192",
                "--max-batch",
                "8",
                "--no-prefix-cache",
            ],
        )
        self.assertEqual(mid_ds, "mlx")
        cmd_ds_spec, _, _ = server_command(
            eng("mlx-dspark", "/bin/mlx-dspark"),
            Path("/m/mlx"),
            8006,
            cfg_aligned,
            prefix_cache=True,
            draft_path=Path("/d/bf16"),
            dflash2=True,
        )
        self.assertEqual(
            cmd_ds_spec,
            [
                "/bin/mlx-dspark",
                "serve",
                "--mode",
                "dflash",
                "--model",
                "/m/mlx",
                "--host",
                "127.0.0.1",
                "--port",
                "8006",
                "--context-window",
                "8192",
                "--drafter",
                "/d/bf16",
                "--max-draft",
                "7",
                "--max-batch",
                "8",
            ],
        )
        cmd_l_aligned, _, _ = server_command(
            eng("llama.cpp", "/bin/llama-server"), Path("/m/qwen38.gguf"), 8002, cfg_aligned
        )
        self.assertIn("-np", cmd_l_aligned)
        self.assertEqual(cmd_l_aligned[cmd_l_aligned.index("-np") + 1], "8")
        cmd_g_aligned, _, _ = server_command(
            eng("genie", "/bin/genie"), Path("/m/qwen38"), 8001, cfg_aligned
        )
        self.assertIn("--concurrency", cmd_g_aligned)
        self.assertEqual(cmd_g_aligned[cmd_g_aligned.index("--concurrency") + 1], "8")
        self.assertIn("--no-prefix-cache", cmd_g_aligned)

        # 4. uzu (verified `server --model` CLI)
        cmd_u, _, _ = server_command(eng("uzu", "/bin/cli"), Path("/m/uzu-q38"), 8004, cfg, prefix_cache=False)
        self.assertEqual(
            cmd_u,
            ["/bin/cli", "server", "--model", "/m/uzu-q38", "--host", "127.0.0.1", "--port", "8004", "--no-prefix-cache"],
        )

        # 5. splash (verified `serve --model local/... --model-dir ... --draft-model ... --disable-ane`)
        cmd_s, mid_s, _ = server_command(
            eng("splash", "/bin/splash"),
            Path("/m/qwen38.gguf"),
            8005,
            cfg_flags,
            model=q38,
            draft_path=Path("/d/bf16"),
            dflash2=True,
        )
        self.assertEqual(
            cmd_s,
            [
                "/bin/splash",
                "serve",
                "--model",
                "local/qwen3.8-27b",
                "--model-dir",
                "/m/qwen38.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "8005",
                "--max-context",
                "4096",
                "--draft-model",
                "/d/bf16",
                "--max-cache-disk",
                "0",
                "--disable-ane",
            ],
        )
        self.assertEqual(mid_s, "local/qwen3.8-27b")

        # 5b. splash aligned + align_concurrency + prefix_cache=True + genie activation format
        cfg_splash_aligned = BenchConfig(
            paths=paths,
            model=q38,
            context_length=8192,
            concurrencies=(1, 8),
            align_concurrency=True,
            splash_aligned=True,
            splash_disable_ane=True,
            genie_activation_format="bf16",
        )
        cmd_s_aligned, _, _ = server_command(
            eng("splash", "/bin/splash"),
            Path("/m/qwen38.gguf"),
            8005,
            cfg_splash_aligned,
            prefix_cache=False,
            model=q38,
            draft_path=Path("/d/bf16"),
            dflash2=True,
        )
        self.assertEqual(
            cmd_s_aligned,
            [
                "/bin/splash",
                "serve",
                "--model",
                "local/qwen3.8-27b",
                "--model-dir",
                "/m/qwen38.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "8005",
                "--max-context",
                "8192",
                "--draft-model",
                "/d/bf16",
                "--kv-format",
                "bf16",
                "--state-format",
                "fp32",
                "--cached-states",
                "exact",
                "--activations",
                "bf16",
                "--verify-rows",
                "all",
                "--max-cache-disk",
                "0",
                "--max-concurrent-requests",
                "8",
                "--disable-ane",
            ],
        )

        # prefix_cache=True omits --max-cache-disk 0; conc=1 clamps --max-concurrent-requests to 1
        cfg_splash_conc1 = BenchConfig(
            paths=paths,
            model=q38,
            concurrencies=(1,),
            align_concurrency=True,
            splash_aligned=True,
        )
        cmd_s_cached, _, _ = server_command(
            eng("splash", "/bin/splash"),
            Path("/m/qwen38.gguf"),
            8005,
            cfg_splash_conc1,
            prefix_cache=True,
            model=q38,
            draft_path=Path("/d/bf16"),
            dflash2=True,
        )
        self.assertNotIn("--max-cache-disk", cmd_s_cached)
        self.assertEqual(
            cmd_s_cached[cmd_s_cached.index("--max-concurrent-requests") + 1],
            "1",
        )

        # genie --activation-format passthrough
        cmd_g_act, _, _ = server_command(
            eng("genie", "/bin/genie"),
            Path("/m/qwen38"),
            8001,
            cfg_splash_aligned,
        )
        self.assertIn("--activation-format", cmd_g_act)
        self.assertEqual(cmd_g_act[cmd_g_act.index("--activation-format") + 1], "bf16")

    def test_streaming_sse_client_measures_ttft_and_decode(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            sample = send_chat_stream(port, "mock-model", make_prompt(64), 4, 10.0, "decode", 1)
            self.assertEqual(sample.prompt_tokens, 64)
            self.assertEqual(sample.completion_tokens, 4)
            self.assertEqual(sample.finish_reason, "length")
            self.assertEqual(sample.text_prefix, "Hello world from mock")
            self.assertGreater(sample.ttft_ms, 0.0)
            self.assertGreaterEqual(sample.eof_ms, sample.ttft_ms)
        finally:
            server.shutdown()
            server.server_close()

    def test_report_rendering_speedup_and_multi_model_summary(self) -> None:
        q38 = MODEL_CATALOG["qwen3.8-27b"]
        q9b = MODEL_CATALOG["qwen3.5-9b"]
        rows = [
            {
                "model": "qwen3.8-27b",
                "model_display_name": q38.display_name,
                "engine": "genie",
                "variant": "baseline",
                "display_name": "genie",
                "dflash2": False,
                "status": "ok",
                "git_sha": "8c87c379",
                "metrics": {
                    "prefill_512_tok_s": 420.5,
                    "prefill_512_ttft_ms": 1218.0,
                    "prefill_2048_tok_s": 231.2,
                    "prefill_2048_ttft_ms": 8859.5,
                    "decode_tok_s": 20.0,
                    "decode_ttft_ms": 100.0,
                    "cached_ttft_ms": 115.0,
                    "concurrent_4_agg_tok_s": 72.0,
                    "peak_rss_gib": 18.2,
                    "decode_greedy_prefix": "An asynchronous runtime schedules tasks",
                },
            },
            {
                "model": "qwen3.8-27b",
                "model_display_name": q38.display_name,
                "engine": "genie",
                "variant": "dflash2",
                "display_name": "genie+dflash2",
                "dflash2": True,
                "status": "ok",
                "git_sha": "8c87c379",
                "metrics": {
                    "prefill_512_tok_s": 418.0,
                    "prefill_512_ttft_ms": 1225.0,
                    "prefill_2048_tok_s": 230.0,
                    "prefill_2048_ttft_ms": 8900.0,
                    "decode_tok_s": 37.0,
                    "decode_ttft_ms": 105.0,
                    "cached_ttft_ms": 118.0,
                    "concurrent_4_agg_tok_s": 120.4,
                    "peak_rss_gib": 20.9,
                    "decode_greedy_prefix": "An asynchronous runtime schedules tasks",
                },
            },
            {
                "model": "qwen3.8-27b",
                "model_display_name": q38.display_name,
                "engine": "splash",
                "variant": "dflash2 (always-on)",
                "display_name": "splash+dflash2",
                "dflash2": True,
                "status": "ok",
                "git_sha": "1988a72f",
                "metrics": {
                    "decode_tok_s": 44.0,
                    "decode_greedy_prefix": "An asynchronous runtime schedules tasks",
                },
            },
            {
                "model": "qwen3.5-9b",
                "model_display_name": q9b.display_name,
                "engine": "genie",
                "variant": "baseline",
                "display_name": "genie",
                "dflash2": False,
                "status": "ok",
                "git_sha": "8c87c379",
                "metrics": {
                    "decode_tok_s": 62.5,
                    "decode_greedy_prefix": "Work-stealing queues balance threads",
                },
            },
            {
                "model": "qwen3.5-9b",
                "model_display_name": q9b.display_name,
                "engine": "genie",
                "variant": "dflash2",
                "display_name": "genie+dflash2",
                "dflash2": True,
                "status": "skipped",
                "skip_reason": "no DFlash2 drafter configured for qwen3.5-9b",
                "git_sha": "8c87c379",
                "metrics": {},
            },
        ]

        q38_rows = [r for r in rows if r["model"] == "qwen3.8-27b"]
        agreements = compute_greedy_agreement(q38_rows)
        self.assertEqual(agreements["genie"], "100.0%")
        self.assertEqual(agreements["genie+dflash2"], "100.0%")
        self.assertEqual(agreements["splash+dflash2"], "100.0%")

        comparisons = compute_dflash2_comparisons(rows)
        genie_q38_comp = next(
            c for c in comparisons if c["model"] == "qwen3.8-27b" and c["engine"] == "genie"
        )
        # Reference: 37.0 / 20.0 = 1.85x (+85.0%), TTFT 105.0 - 100.0 = +5.0 ms (+5.0%)
        self.assertAlmostEqual(genie_q38_comp["decode_speedup_x"], 1.85, places=3)
        self.assertAlmostEqual(genie_q38_comp["decode_speedup_pct"], 85.0, places=1)
        self.assertAlmostEqual(genie_q38_comp["ttft_delta_ms"], 5.0, places=2)
        self.assertAlmostEqual(genie_q38_comp["ttft_delta_pct"], 5.0, places=1)

        single_md = render_markdown(
            q38.display_name,
            {"chip": "Apple M2 Ultra", "memory_gib": 192, "os": "macOS"},
            q38_rows,
            (512, 2048),
            4,
        )
        self.assertIn("| Engine | Mode | Version / SHA | E2E Latency (s) |", single_md)
        self.assertIn("| Decode 1× (tok/s) | DFlash2 Speedup | Cached TTFT | Decode 4× (tok/s) |", single_md)
        self.assertIn("| genie | baseline | `8c87c379` |", single_md)
        self.assertIn("| genie+dflash2 | dflash2 | `8c87c379` |", single_md)
        self.assertIn("| splash+dflash2 | dflash2 (always-on) | `1988a72f` |", single_md)
        self.assertIn("1.85× (+85.0%)", single_md)
        self.assertIn("+5.0 ms (+5.0%)", single_md)
        self.assertIn("231.2 / 8860 ms", single_md)

        multi_md = render_multi_model_markdown(
            (q38, q9b),
            {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
            rows,
            (512, 2048),
            4,
        )
        self.assertIn("## Cross-Model DFlash2 Summary", multi_md)
        self.assertIn("## Qwen3.8-27B (4-bit) (`qwen3.8-27b`)", multi_md)
        self.assertIn("## Qwen3.5-9B (4-bit) (`qwen3.5-9b`)", multi_md)
        self.assertIn("no DFlash2 drafter configured for qwen3.5-9b", multi_md)

        with tempfile.TemporaryDirectory() as tmp:
            md_path, json_path = write_outputs(
                Path(tmp),
                "Qwen3.8-27B (4-bit), Qwen3.5-9B (4-bit)",
                {"chip": "Apple M5 Max"},
                rows,
                (512, 2048),
                4,
                models=(q38, q9b),
            )
            self.assertTrue(md_path.is_file())
            self.assertTrue(json_path.is_file())
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["models"], ["qwen3.8-27b", "qwen3.5-9b"])
            self.assertEqual(len(parsed["results"]), 5)
            self.assertEqual(len(parsed["dflash2_comparisons"]), 3)

    def test_cli_dry_run_multi_model_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch("sys.stdout", new=io.StringIO()):
            rc = bench_main([
                "--home",
                tmp,
                "--models",
                "qwen3.8-27b,qwen3.5-9b",
                "--speculative-mode",
                "both",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            results_dirs = list((Path(tmp) / "results").iterdir())
            self.assertEqual(len(results_dirs), 1)
            out_dir = results_dirs[0]
            self.assertTrue((out_dir / "summary.md").is_file())
            self.assertTrue((out_dir / "results.json").is_file())

            payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["models"], ["qwen3.8-27b", "qwen3.5-9b"])
            by_key = {(r["model"], r["display_name"]): r for r in payload["results"]}
            self.assertEqual(by_key[("qwen3.8-27b", "genie")]["status"], "dry-run")
            self.assertEqual(by_key[("qwen3.8-27b", "genie+dflash2")]["status"], "dry-run")
            self.assertEqual(by_key[("qwen3.8-27b", "llama.cpp+dflash2")]["status"], "dry-run")
            self.assertEqual(by_key[("qwen3.8-27b", "mlx-dspark")]["status"], "dry-run")
            self.assertEqual(by_key[("qwen3.8-27b", "mlx-dspark+dflash2")]["status"], "dry-run")
            self.assertEqual(by_key[("qwen3.8-27b", "splash+dflash2")]["status"], "dry-run")
            self.assertEqual(by_key[("qwen3.5-9b", "genie")]["status"], "dry-run")
            self.assertEqual(by_key[("qwen3.5-9b", "genie+dflash2")]["status"], "skipped")
            self.assertEqual(by_key[("qwen3.5-9b", "llama.cpp+dflash2")]["status"], "skipped")
            self.assertEqual(by_key[("qwen3.5-9b", "mlx-dspark+dflash2")]["status"], "skipped")
            self.assertEqual(by_key[("qwen3.5-9b", "splash+dflash2")]["status"], "skipped")

    def test_build_splash_command_and_launcher_executable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = BenchPaths(home=root, repo_root=root)
            splash_dir = paths.engine_dir("splash")
            (splash_dir / ".git").mkdir(parents=True)
            (splash_dir / "build").mkdir(parents=True)
            (splash_dir / "build" / "splash").write_text("#!/bin/sh\n")
            (splash_dir / "splash").write_text("#!/usr/bin/env python3\n")

            cfg = BenchConfig(
                paths=paths,
                model=MODEL_CATALOG["qwen3.8-27b"],
                engines=("splash",),
                update_engines=False,
                skip_build=False,
            )
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd: list[str], cwd: Path | None = None, dry_run: bool = False) -> None:
                recorded_cmds.append(cmd)

            with (
                mock.patch("bench.engines._run", side_effect=fake_run),
                mock.patch("bench.engines.os.cpu_count", return_value=16),
                mock.patch("bench.engines._git_head", return_value="abc123def456"),
                mock.patch("bench.engines._probe_version", return_value="splash 0.1"),
            ):
                built = build_splash(cfg)

            self.assertEqual(built.executable, splash_dir / "splash")
            self.assertEqual(recorded_cmds, [["make", "-j16", "all", "install-environment"]])

    def test_sample_rss_kib_process_tree_walk(self) -> None:
        ps_output = (
            "  100     1  50000\n"
            "  200   100 150000\n"
            "  300   200 200000\n"
            "  400     1 999999\n"
            "  500   400 888888\n"
        )
        with mock.patch("bench.runner.subprocess.check_output", return_value=ps_output):
            self.assertEqual(sample_rss_kib(100), 400000)
            self.assertEqual(sample_rss_kib(200), 350000)
            self.assertEqual(sample_rss_kib(999), 0)

    def test_cache_salt_and_include_usage_only_when_splash_no_prefix_cache(self) -> None:
        recorded_bodies: list[dict] = []

        class _RecordingHandler(_MockOpenAIHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_bodies.append(req)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]}
                final = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 1},
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        class _FakeProc:
            pid = 12345

            def poll(self) -> None:
                return None

            def send_signal(self, sig: int) -> None:
                return None

            def wait(self, timeout: float | None = None) -> int:
                return 0

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = BenchPaths(home=root, repo_root=root)
                q38 = MODEL_CATALOG["qwen3.8-27b"]
                splash_eng = BuiltEngine("splash", Path("/bin/splash"), root, "abc", "1.0")
                genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "abc", "1.0")

                with (
                    mock.patch("bench.runner.free_loopback_port", return_value=port),
                    mock.patch("bench.runner.subprocess.Popen", return_value=_FakeProc()),
                    mock.patch("bench.runner.wait_server_ready", return_value="local/qwen3.8-27b"),
                    mock.patch("bench.runner.sample_rss_kib", return_value=1024),
                ):
                    # 1. splash with prefix_cache=False (no cached/multiturn) -> unique cache_salt + include_usage
                    cfg_no_pc = BenchConfig(
                        paths=paths,
                        model=q38,
                        engines=("splash",),
                        suites=("decode",),
                        reps=2,
                        decode_tokens=1,
                    )
                    benchmark_engine(splash_eng, root / "m.gguf", cfg_no_pc, root / "logs", model=q38)
                    splash_no_pc_bodies = list(recorded_bodies)
                    recorded_bodies.clear()
                    self.assertEqual(len(splash_no_pc_bodies), 3)  # 1 warmup + 2 decode reps
                    salts = [b.get("cache_salt") for b in splash_no_pc_bodies]
                    self.assertTrue(all(isinstance(s, str) and s.startswith("bench-") for s in salts))
                    self.assertEqual(len(set(salts)), 3)
                    self.assertTrue(
                        all(b.get("stream_options") == {"include_usage": True} for b in splash_no_pc_bodies)
                    )

                    # 2. splash with prefix_cache=True (cached suite) -> no cache_salt, still include_usage
                    cfg_pc = BenchConfig(
                        paths=paths,
                        model=q38,
                        engines=("splash",),
                        suites=("cached",),
                        reps=1,
                        cached_prompt_tokens=64,
                    )
                    benchmark_engine(splash_eng, root / "m.gguf", cfg_pc, root / "logs", model=q38)
                    splash_pc_bodies = list(recorded_bodies)
                    recorded_bodies.clear()
                    self.assertTrue(all("cache_salt" not in b for b in splash_pc_bodies))
                    self.assertTrue(
                        all(b.get("stream_options") == {"include_usage": True} for b in splash_pc_bodies)
                    )

                    # 3. genie with prefix_cache=False -> no cache_salt
                    benchmark_engine(genie_eng, root / "m", cfg_no_pc, root / "logs", model=q38)
                    genie_bodies = list(recorded_bodies)
                    self.assertTrue(all("cache_salt" not in b for b in genie_bodies))
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_genie_activation_format_and_splash_aligned_parsing(self) -> None:
        cfg = parse_config([
            "--home",
            "/tmp/test-genie-bench",
            "--genie-activation-format",
            "fp32",
            "--genie-cached-state-format",
            "int8",
            "--genie-no-ane-accelerate",
            "--genie-no-expert-streaming",
            "--splash-aligned",
            "--suites",
            "prefill,decode,concurrent,multiturn",
        ])
        self.assertEqual(cfg.genie_activation_format, "fp32")
        self.assertEqual(cfg.genie_cached_state_format, "int8")
        self.assertTrue(cfg.genie_no_ane_accelerate)
        self.assertTrue(cfg.genie_no_expert_streaming)
        self.assertTrue(cfg.splash_aligned)
        self.assertIn("multiturn", cfg.suites)

        with mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_config(["--genie-activation-format", "fp16"])
            with self.assertRaises(SystemExit):
                parse_config(["--genie-cached-state-format", "fp8"])

    def test_arm_alignment_provenance_and_report_rendering(self) -> None:
        from bench.runner import describe_arm_alignment

        with tempfile.TemporaryDirectory() as tmp:
            paths = BenchPaths(Path(tmp), Path(tmp))
            q38 = MODEL_CATALOG["qwen3.8-27b"]
            genie_bin = BuiltEngine("genie", Path("/repo/genie"), Path("/bin/genie"), "abc", "0.1")
            splash_bin = BuiltEngine("splash", Path("/repo/splash"), Path("/bin/splash"), "def", "1.7")

            # 1. genie with --genie-no-ane-accelerate and --genie-no-expert-streaming forwards both.
            cfg_gpu = BenchConfig(
                paths=paths,
                model=q38,
                genie_no_ane_accelerate=True,
                genie_no_expert_streaming=True,
                align_concurrency=True,
                concurrencies=(2, 4, 8),
            )
            g_cmd, _, _ = server_command(genie_bin, Path("/m"), 8000, cfg_gpu, prefix_cache=False)
            self.assertIn("--no-ane-accelerate", g_cmd)
            self.assertIn("--no-expert-streaming", g_cmd)
            g_align = describe_arm_alignment("genie", q38.key, g_cmd, cfg_gpu, prefix_cache=False)
            self.assertIn("GPU-only", g_align["config_basis"])
            self.assertIn("--no-ane-accelerate", g_align["ane"])

            # 2. splash with --splash-disable-ane alone is NEVER labeled genie config.
            cfg_splash_gpu_only = BenchConfig(paths=paths, model=q38, splash_disable_ane=True)
            s_cmd, _, _ = server_command(
                splash_bin, Path("/m"), 8000, cfg_splash_gpu_only, prefix_cache=True
            )
            s_align = describe_arm_alignment("splash", q38.key, s_cmd, cfg_splash_gpu_only, True)
            self.assertIn("factory + GPU-only", s_align["config_basis"])
            self.assertNotIn("genie config", s_align["config_basis"])

            # 3. splash with --splash-aligned + --splash-disable-ane is labeled genie config.
            cfg_splash_genie = BenchConfig(
                paths=paths, model=q38, splash_aligned=True, splash_disable_ane=True
            )
            sg_cmd, _, _ = server_command(
                splash_bin, Path("/m"), 8000, cfg_splash_genie, prefix_cache=True
            )
            sg_align = describe_arm_alignment("splash", q38.key, sg_cmd, cfg_splash_genie, True)
            self.assertIn("genie config", sg_align["config_basis"])
            self.assertEqual(sg_align["activation_format"], "bf16")
            self.assertEqual(sg_align["verify_rows"], "all")

            # 4. Rendered summary.md includes the Arm Alignment & Launch Parameters table.
            md = render_markdown(
                q38.display_name,
                {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                [
                    {
                        "model": q38.key,
                        "engine": "splash",
                        "variant": "dflash2 (always-on)",
                        "display_name": "splash+dflash2",
                        "dflash2": True,
                        "git_sha": "def",
                        "alignment": sg_align,
                        "metrics": {},
                    }
                ],
                (512, 2048),
                (2, 4, 8),
            )
            self.assertIn("## Arm Alignment & Launch Parameters", md)
            self.assertIn("genie config", md)
            self.assertIn("--activations bf16", md)

    def test_multiturn_prompt_builder_prefix_sharing_ratios(self) -> None:
        for pct in (0, 20, 50, 80):
            turn1, turn2 = make_multiturn_prompts(pct / 100.0, approx_tokens=3900, salt="mt")
            # Header + 120 units (~3850 tokens)
            self.assertGreater(len(turn1), 12000)
            self.assertAlmostEqual(len(turn2), len(turn1), delta=200)

            t1_lines = turn1.splitlines()
            t2_lines = turn2.splitlines()
            # First two lines are header + blank line; remaining 120 lines are code units.
            t1_units = t1_lines[2:]
            t2_units = t2_lines[2:]
            self.assertEqual(len(t1_units), 70)
            self.assertEqual(len(t2_units), 70)

            shared = 0
            for a, b in zip(t1_units, t2_units):
                if a == b:
                    shared += 1
                else:
                    break
            self.assertEqual(shared, round(70 * (pct / 100.0)))
            if pct == 0:
                self.assertNotEqual(t1_lines[0], t2_lines[0])
            else:
                self.assertEqual(t1_lines[0], t2_lines[0])

        # Verify multiturn report table rendering
        md = render_markdown(
            "Qwen3.8-27B (4-bit)",
            {"chip": "Apple M2 Ultra", "memory_gib": 192, "os": "macOS"},
            [
                {
                    "model": "qwen3.8-27b",
                    "engine": "genie",
                    "variant": "baseline",
                    "display_name": "genie",
                    "metrics": {
                        "multiturn_0_1x_tok_s": 268.0,
                        "multiturn_0_8x_tok_s": 273.0,
                        "multiturn_20_1x_tok_s": 327.0,
                        "multiturn_20_8x_tok_s": 325.0,
                        "multiturn_50_1x_tok_s": 488.0,
                        "multiturn_50_8x_tok_s": 481.0,
                        "multiturn_80_1x_tok_s": 1264.0,
                        "multiturn_80_8x_tok_s": 1112.0,
                        "multiturn_80_8x_wall_s": 28.2,
                        "peak_rss_gib": 28.56,
                    },
                }
            ],
            (512, 2048),
            (1, 8),
        )
        self.assertIn("## Multi-Turn Prefix Similarity", md)
        self.assertIn("| genie | baseline | 268.0 / 273.0 | 327.0 / 325.0 | 488.0 / 481.0 | 1264.0 / 1112.0 | 28.2 s | 28.56 GiB |", md)

    def test_synthetic_png_determinism_structure_and_salt_uniqueness(self) -> None:
        import struct
        import zlib

        png_a1 = make_synthetic_png(128, 96, salt="cold_1")
        png_a2 = make_synthetic_png(128, 96, salt="cold_1")
        png_b = make_synthetic_png(128, 96, salt="cold_2")

        # Byte-exact determinism for same salt; distinct bytes for different salts.
        self.assertEqual(png_a1, png_a2)
        self.assertNotEqual(png_a1, png_b)

        # Validate PNG signature, IHDR geometry (128x96, 8-bit RGB), and IDAT raw length.
        self.assertTrue(png_a1.startswith(b"\x89PNG\r\n\x1a\n"))
        ihdr_len = struct.unpack(">I", png_a1[8:12])[0]
        self.assertEqual(ihdr_len, 13)
        self.assertEqual(png_a1[12:16], b"IHDR")
        w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", png_a1[16:29])
        self.assertEqual((w, h, bit_depth, color_type, comp, filt, interlace), (128, 96, 8, 2, 0, 0, 0))

        # Parse IDAT chunk and verify decompressed scanline payload matches (1 + w*3) * h.
        pos = 8
        idat_parts: list[bytes] = []
        while pos < len(png_a1):
            clen = struct.unpack(">I", png_a1[pos : pos + 4])[0]
            ctag = png_a1[pos + 4 : pos + 8]
            cdata = png_a1[pos + 8 : pos + 8 + clen]
            if ctag == b"IDAT":
                idat_parts.append(cdata)
            pos += 12 + clen
        raw = zlib.decompress(b"".join(idat_parts))
        self.assertEqual(len(raw), (1 + 128 * 3) * 96)

        url = png_to_data_url(png_a1)
        self.assertTrue(url.startswith("data:image/png;base64,"))

        # Reject invalid sizes below 32x32.
        with self.assertRaises(ValueError):
            make_synthetic_png(16, 64)
        with self.assertRaises(ValueError):
            parse_vision_size("1024")
        with self.assertRaises(ValueError):
            parse_vision_size("16x16")
        self.assertEqual(parse_vision_size("1280x720"), (1280, 720))

    def test_vision_cli_parsing_and_unsupported_engine_skip_planning(self) -> None:
        cfg = parse_config([
            "--home",
            "/tmp/test-genie-bench",
            "--suites",
            "vision,vision_concurrent",
            "--vision-size",
            "1280x720",
            "--vision-max-tokens",
            "48",
            "--prefix-cache",
            "off",
            "--concurrencies",
            "1,2,4,8",
            "--dry-run",
        ])
        self.assertEqual(cfg.suites, ("vision", "vision_concurrent"))
        self.assertEqual(cfg.vision_size, (1280, 720))
        self.assertEqual(cfg.vision_max_tokens, 48)
        self.assertEqual(cfg.prefix_cache_mode, "off")
        self.assertEqual(cfg.concurrencies, (1, 2, 4, 8))

        for bad_argv in (
            ["--vision-size", "bad"],
            ["--vision-size", "16x64"],
            ["--vision-max-tokens", "0"],
            ["--prefix-cache", "always"],
        ):
            with self.subTest(bad_argv=bad_argv), mock.patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_config(bad_argv)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = BenchPaths(home=root, repo_root=root)
            q38 = MODEL_CATALOG["qwen3.8-27b"]

            mlx_vlm = root / "mlx-vlm"
            mlx_vlm.mkdir()
            (mlx_vlm / "config.json").write_text(json.dumps({"vision_config": {"depth": 27}}))
            (mlx_vlm / "tokenizer.json").write_text("{}")
            (mlx_vlm / "model.safetensors").write_bytes(b"MLX")

            mlx_text_only = root / "mlx-text"
            mlx_text_only.mkdir()
            (mlx_text_only / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))

            gguf_no_mmproj = root / "gguf" / "model.gguf"
            gguf_no_mmproj.parent.mkdir()
            gguf_no_mmproj.write_bytes(b"GGUF")

            # Verify capability checks
            self.assertEqual(detect_vision_capability("genie", mlx_vlm)[0], True)
            self.assertEqual(detect_vision_capability("genie", mlx_text_only)[0], False)
            self.assertEqual(detect_vision_capability("splash", mlx_vlm)[0], True)
            self.assertEqual(detect_vision_capability("splash", gguf_no_mmproj)[0], False)
            self.assertEqual(detect_vision_capability("llama.cpp", gguf_no_mmproj)[0], False)
            self.assertEqual(detect_vision_capability("mlx-lm", mlx_vlm)[0], False)
            self.assertEqual(detect_vision_capability("mlx-dspark", mlx_vlm)[0], False)
            self.assertEqual(detect_vision_capability("uzu", root / "uzu")[0], False)

            # Adding an mmproj sibling enables llama.cpp vision capability.
            (gguf_no_mmproj.parent / "mmproj-f16.gguf").write_bytes(b"MMPROJ")
            self.assertEqual(detect_vision_capability("llama.cpp", gguf_no_mmproj)[0], True)

            # Verify plan_arms marks non-VLM engines skipped on vision-only suites.
            gguf_only = root / "gguf_only" / "model.gguf"
            gguf_only.parent.mkdir()
            gguf_only.write_bytes(b"GGUF")
            cfg_vis = BenchConfig(
                paths=paths,
                model=q38,
                suites=("vision", "vision_concurrent"),
                speculative_mode="off",
            )
            arms = plan_arms(
                cfg_vis,
                q38,
                {
                    "genie": mlx_vlm,
                    "llama.cpp": gguf_only,
                    "mlx-lm": mlx_vlm,
                    "mlx-dspark": mlx_vlm,
                    "uzu": root / "uzu",
                    "splash": mlx_vlm,
                },
                {
                    "genie": None,
                    "llama.cpp": None,
                    "mlx-lm": None,
                    "mlx-dspark": None,
                    "uzu": None,
                    "splash": root / "draft-bf16",
                },
            )
            by_eng = {a.engine: a for a in arms}
            self.assertIsNone(by_eng["genie"].skip_reason)
            self.assertIsNone(by_eng["splash"].skip_reason)
            self.assertIsNotNone(by_eng["llama.cpp"].skip_reason)
            self.assertIsNotNone(by_eng["mlx-lm"].skip_reason)
            self.assertIsNotNone(by_eng["mlx-dspark"].skip_reason)
            self.assertIsNotNone(by_eng["uzu"].skip_reason)

    def test_vision_suites_mock_execution_skip_handling_and_report_rendering(self) -> None:
        recorded_reqs: list[dict] = []
        reject_images = {"enabled": False}

        class _VisionMockHandler(_MockOpenAIHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_reqs.append(req)
                has_img = any(
                    isinstance(m.get("content"), list)
                    and any(p.get("type") == "image_url" for p in m["content"])
                    for m in req.get("messages", [])
                )
                if reject_images["enabled"] and has_img:
                    err = json.dumps({"error": "Only 'text' content type is supported."}).encode()
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                tokens = ["Red", " green", " blue", " yellow"]
                for tok in tokens:
                    chunk = {"choices": [{"delta": {"content": tok}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                final = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1088, "completion_tokens": len(tokens)},
                }
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _VisionMockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        class _FakeProc:
            pid = 23456

            def poll(self) -> None:
                return None

            def send_signal(self, sig: int) -> None:
                return None

            def wait(self, timeout: float | None = None) -> int:
                return 0

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = BenchPaths(home=root, repo_root=root)
                q38 = MODEL_CATALOG["qwen3.8-27b"]
                genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "deadbeef", "0.1")
                mlx_eng = BuiltEngine("mlx-lm", Path("/bin/mlx"), root, "cafebabe", "0.1")

                with (
                    mock.patch("bench.runner.free_loopback_port", return_value=port),
                    mock.patch("bench.runner.subprocess.Popen", return_value=_FakeProc()),
                    mock.patch("bench.runner.wait_server_ready", return_value="mock-vlm"),
                    mock.patch("bench.runner.sample_rss_kib", return_value=2 * 1024 * 1024),
                ):
                    cfg = BenchConfig(
                        paths=paths,
                        model=q38,
                        engines=("genie",),
                        suites=("vision", "vision_concurrent"),
                        concurrencies=(2,),
                        reps=2,
                        vision_size=(64, 64),
                        vision_max_tokens=16,
                        prefix_cache_mode="on",
                    )
                    res = benchmark_engine(genie_eng, root / "mlx", cfg, root / "logs", model=q38)
                    self.assertEqual(res["status"], "ok")
                    m = res["metrics"]
                    self.assertEqual(m["vision_size"], "64x64")
                    self.assertEqual(m["vision_prompt_tokens"], 1088)
                    self.assertIn("vision_cold_ttft_ms", m)
                    self.assertIn("vision_reuse_t2_ttft_ms", m)
                    self.assertIn("vision_conc_2_agg_tok_s", m)
                    self.assertIn("vision_reuse_conc_2_agg_tok_s", m)
                    self.assertEqual(m["vision_greedy_prefix"], "Red green blue yellow")

                    # Cold vision requests must carry unique PNG data URLs; reuse T1 & T2 share exact PNG.
                    img_reqs = [r for r in recorded_reqs if isinstance(r["messages"][0]["content"], list)]
                    cold_urls = [
                        r["messages"][0]["content"][0]["image_url"]["url"]
                        for r in img_reqs[:2]
                    ]
                    self.assertNotEqual(cold_urls[0], cold_urls[1])
                    # Turn-1 & Turn-2 of reuse rep 1 share identical image_url and Turn-2 has 3 messages.
                    t1_url = img_reqs[2]["messages"][0]["content"][0]["image_url"]["url"]
                    t2_url = img_reqs[3]["messages"][0]["content"][0]["image_url"]["url"]
                    self.assertEqual(t1_url, t2_url)
                    self.assertEqual(len(img_reqs[3]["messages"]), 3)

                    # Runtime unsupported-engine refusal cleanly marks arm skipped (not error).
                    reject_images["enabled"] = True
                    cfg_skip = BenchConfig(
                        paths=paths,
                        model=q38,
                        engines=("mlx-lm",),
                        suites=("vision",),
                        reps=1,
                        vision_size=(64, 64),
                    )
                    res_skip = benchmark_engine(mlx_eng, root / "mlx", cfg_skip, root / "logs", model=q38)
                    self.assertEqual(res_skip["status"], "skipped")
                    self.assertIn("vision unsupported", str(res_skip["skip_reason"]))

                    # Report rendering includes Multimodal Vision Benchmark table.
                    md = render_markdown(
                        q38.display_name,
                        {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                        [res, res_skip],
                        (512,),
                        (2,),
                    )
                    self.assertIn("## Multimodal Vision Benchmark", md)
                    self.assertIn("64x64", md)
                    self.assertIn("Cold 2× (p50 TTFT / agg tok/s / wall)", md)
                    self.assertIn("Reuse 2× (p50 TTFT / agg tok/s)", md)
                    self.assertIn("vision skipped:", md)
        finally:
            server.shutdown()
            server.server_close()

        # SSE stream error events (HTTP 200 with {"error": ...}) must raise instead of returning 0 tok/s.
        class _SseErrorHandler(_MockOpenAIHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                err_ev = {"error": {"message": "GPU page fault during visual capture"}}
                self.wfile.write(f"data: {json.dumps(err_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        err_server = ThreadingHTTPServer(("127.0.0.1", 0), _SseErrorHandler)
        err_port = err_server.server_address[1]
        err_thread = threading.Thread(target=err_server.serve_forever, daemon=True)
        err_thread.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "SSE error"):
                send_chat_stream(err_port, "mock", "hi", 8, 5.0, "vision_cold", 1)
        finally:
            err_server.shutdown()
            err_server.server_close()

        self.assertTrue(is_vision_unsupported_error(404, '{"error": "Only \'text\' content type is supported."}'))
        self.assertTrue(is_vision_unsupported_error(500, "image input is not supported - mmproj"))
        self.assertFalse(is_vision_unsupported_error(200, "ok"))
        self.assertFalse(is_vision_unsupported_error(500, "internal OOM"))

    def test_ensure_mmproj_runs_only_for_vision_suites_with_mmproj_spec(self) -> None:
        from bench.config import ModelSpec
        from bench.models import ensure_mmproj

        with tempfile.TemporaryDirectory() as tmp:
            paths = BenchPaths(Path(tmp), Path(tmp))
            q38 = MODEL_CATALOG["qwen3.8-27b"]
            self.assertEqual(q38.mmproj_file, "mmproj-BF16.gguf")

            # Text-only model spec (empty mmproj_file) skips cleanly with None.
            text_only = ModelSpec(
                key="text-only",
                display_name="Text Only",
                gguf_repo="example/text-only",
                gguf_file="text.gguf",
                mlx_repo="example/text-mlx",
                base_repo="example/text-base",
            )
            cfg_vis = BenchConfig(
                paths=paths,
                model=text_only,
                engines=("llama.cpp",),
                suites=("vision",),
                dry_run=True,
            )
            self.assertIsNone(ensure_mmproj(cfg_vis, text_only))

            # Vision suite with mmproj_file triggers dry-run download plan.
            cfg_q38 = BenchConfig(
                paths=paths,
                model=q38,
                engines=("llama.cpp",),
                suites=("vision",),
                dry_run=True,
            )
            mm_path = ensure_mmproj(cfg_q38, q38)
            self.assertEqual(
                mm_path,
                paths.model_format_dir("gguf", q38.key) / "mmproj-BF16.gguf",
            )

            # Inkling-2-Mini also resolves mmproj-BF16.gguf for llama.cpp vision.
            ink = MODEL_CATALOG["inkling-2-mini"]
            cfg_ink = BenchConfig(
                paths=paths,
                model=ink,
                engines=("llama.cpp",),
                suites=("vision",),
                dry_run=True,
            )
            ink_mm_path = ensure_mmproj(cfg_ink, ink)
            self.assertEqual(
                ink_mm_path,
                paths.model_format_dir("gguf", ink.key) / "mmproj-BF16.gguf",
            )
            gguf_dir = paths.model_format_dir("gguf", ink.key)
            gguf_dir.mkdir(parents=True, exist_ok=True)
            ink_gguf = gguf_dir / ink.gguf_file
            ink_gguf.write_bytes(b"GGUF-INK")
            (gguf_dir / ink.mmproj_file).write_bytes(b"MMPROJ-INK")
            self.assertEqual(detect_vision_capability("llama.cpp", ink_gguf), (True, None))

    def test_inkling_2_mini_cache_layout_arm_planning_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            ink = MODEL_CATALOG["inkling-2-mini"]

            # Populate local cache layout (`mlx-q4-dynamic`, `gguf`, `dflash2-bf16`, `dflash2-fp8`).
            mlx_dyn = paths.model_format_dir("mlx-q4-dynamic", ink.key)
            mlx_dyn.mkdir(parents=True)
            (mlx_dyn / "config.json").write_text("{}")
            (mlx_dyn / "tokenizer.json").write_text("{}")
            (mlx_dyn / "model-00001-of-00004.safetensors").write_bytes(b"MLX-INK")

            gguf_dir = paths.model_format_dir("gguf", ink.key)
            gguf_dir.mkdir(parents=True)
            gguf_file = gguf_dir / ink.gguf_file
            gguf_file.write_bytes(b"GGUF-INK")

            bf16_draft = paths.draft_dir("bf16", ink.key)
            bf16_draft.mkdir(parents=True)
            (bf16_draft / "config.json").write_text("{}")
            (bf16_draft / "model.safetensors").write_bytes(b"BF16-DRAFT")

            fp8_draft = paths.models_dir / ink.key / "dflash2-fp8"
            fp8_draft.mkdir(parents=True)
            (fp8_draft / "config.json").write_text("{}")
            (fp8_draft / "model.safetensors").write_bytes(b"FP8-DRAFT")

            strata_dir = paths.model_format_dir("strata", ink.key)
            strata_dir.mkdir(parents=True)
            strata_file = strata_dir / ink.strata_file
            strata_file.write_bytes(b"STRATA-INK")

            with mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")):
                cfg = BenchConfig(paths=paths, model=ink, speculative_mode="both")
                model_paths = prepare_models(cfg, model=ink)
                draft_paths = prepare_drafts(cfg, model=ink)

            self.assertEqual(model_paths["genie"], mlx_dyn)
            self.assertEqual(model_paths["mlx-dspark"], mlx_dyn)
            self.assertEqual(model_paths["llama.cpp"], gguf_file)
            self.assertEqual(model_paths["splash"], gguf_file)
            self.assertEqual(model_paths["strata"], strata_file)
            self.assertIsNone(model_paths["mlx-lm"])
            self.assertIsNone(model_paths["uzu"])

            self.assertEqual(draft_paths["genie"], fp8_draft)
            self.assertEqual(draft_paths["mlx-dspark"], bf16_draft)
            self.assertEqual(draft_paths["splash"], bf16_draft)
            self.assertIsNone(draft_paths["llama.cpp"])
            self.assertIsNone(draft_paths["mlx-lm"])
            self.assertIsNone(draft_paths["uzu"])

            arms = plan_arms(cfg, ink, model_paths, draft_paths)
            by_name = {a.display_name: a for a in arms}
            self.assertEqual(
                [a.display_name for a in arms],
                [
                    "genie",
                    "genie+dflash2",
                    "dllm.cpp",
                    "llama.cpp",
                    "llama.cpp+dflash2",
                    "mlx-lm",
                    "mlx-vlm",
                    "mlx-dspark",
                    "mlx-dspark+dflash2",
                    "uzu",
                    "splash+dflash2",
                    "strata",
                    "strata+dflash2",
                    "omlx",
                    "omlx+dflash2",
                    "kapitsa",
                    "kapitsa+dflash2",
                    "inferrax",
                ],
            )
            self.assertIsNone(by_name["omlx"].skip_reason)
            self.assertIn("inkling2_loop", by_name["omlx+dflash2"].skip_reason or "")
            self.assertIsNone(draft_paths["omlx"])
            self.assertIsNone(by_name["genie"].skip_reason)
            self.assertIsNone(by_name["genie+dflash2"].skip_reason)
            self.assertEqual(by_name["genie+dflash2"].draft_path, fp8_draft)
            self.assertIsNone(by_name["llama.cpp"].skip_reason)
            self.assertIn("inkling2_loop", by_name["llama.cpp+dflash2"].skip_reason or "")
            self.assertIn("inkling2_loop", by_name["mlx-lm"].skip_reason or "")
            self.assertIsNone(by_name["mlx-dspark"].skip_reason)
            self.assertIsNone(by_name["mlx-dspark+dflash2"].skip_reason)
            self.assertIn("inkling2_loop", by_name["uzu"].skip_reason or "")
            self.assertIsNone(by_name["splash+dflash2"].skip_reason)

            # End-to-end CLI `--model inkling-2-mini --dry-run` exits 0 and writes summary + JSON.
            rc = bench_main([
                "--home",
                str(paths.home),
                "--model",
                "inkling-2-mini",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            result_dirs = list(paths.results_dir.glob("*-inkling-2-mini"))
            self.assertEqual(len(result_dirs), 1)
            summary_md = (result_dirs[0] / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Inkling-2-Mini (4-bit)", summary_md)
            self.assertIn("genie+dflash2", summary_md)

    def test_inkling_2_mini_vision_suites_planning_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            ink = MODEL_CATALOG["inkling-2-mini"]

            mlx_dyn = paths.model_format_dir("mlx-q4-dynamic", ink.key)
            mlx_dyn.mkdir(parents=True)
            (mlx_dyn / "config.json").write_text(
                json.dumps({"model_type": "inkling2_loop", "vision_config": {"hidden_size": 1024}}),
                encoding="utf-8",
            )
            (mlx_dyn / "tokenizer.json").write_text("{}", encoding="utf-8")
            (mlx_dyn / "model-00001-of-00004.safetensors").write_bytes(b"MLX-INK-VLM")

            fp8_draft = paths.models_dir / ink.key / "dflash2-fp8"
            fp8_draft.mkdir(parents=True)
            (fp8_draft / "config.json").write_text("{}", encoding="utf-8")
            (fp8_draft / "model.safetensors").write_bytes(b"FP8-DRAFT")

            bf16_draft = paths.draft_dir("bf16", ink.key)
            bf16_draft.mkdir(parents=True)
            (bf16_draft / "config.json").write_text("{}", encoding="utf-8")
            (bf16_draft / "model.safetensors").write_bytes(b"BF16-DRAFT")

            with mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")):
                cfg = BenchConfig(
                    paths=paths,
                    model=ink,
                    engines=("genie", "splash", "mlx-dspark"),
                    suites=("vision", "vision_concurrent"),
                    speculative_mode="both",
                )
                model_paths = prepare_models(cfg, model=ink)
                draft_paths = prepare_drafts(cfg, model=ink)

            self.assertEqual(model_paths["genie"], mlx_dyn)
            self.assertEqual(model_paths["splash"], mlx_dyn)
            self.assertEqual(detect_vision_capability("genie", mlx_dyn), (True, None))
            self.assertEqual(detect_vision_capability("splash", mlx_dyn), (True, None))

            arms = plan_arms(cfg, ink, model_paths, draft_paths)
            by_name = {a.display_name: a for a in arms}
            self.assertIsNone(by_name["genie"].skip_reason)
            self.assertIsNone(by_name["genie+dflash2"].skip_reason)
            self.assertIsNone(by_name["splash+dflash2"].skip_reason)
            self.assertIsNotNone(by_name["mlx-dspark"].skip_reason)

            rc = bench_main([
                "--home",
                str(paths.home),
                "--model",
                "inkling-2-mini",
                "--engines",
                "genie,splash",
                "--suites",
                "vision,vision_concurrent",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)

    def test_clean_models_unlinks_symlinks_without_touching_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench_home = root / "bench"
            hf_store = root / "Documents" / "huggingface.co" / "gpustack" / "Demo-MLX-4bit"
            hf_store.mkdir(parents=True)
            sentinel = hf_store / "model.safetensors"
            sentinel.write_bytes(b"KEEP-ME-INTACT")

            hf_dir_link_target = root / "Documents" / "huggingface.co" / "unsloth" / "Demo-GGUF"
            hf_dir_link_target.mkdir(parents=True)
            gguf_sentinel = hf_dir_link_target / "model.gguf"
            gguf_sentinel.write_bytes(b"KEEP-GGUF")

            q38_dir = bench_home / "models" / "qwen3.8-27b"
            q38_dir.mkdir(parents=True)
            (q38_dir / "mlx").symlink_to(hf_store)
            real_copy = q38_dir / "uzu"
            real_copy.mkdir()
            (real_copy / "weights.bin").write_bytes(b"LOCAL-COPY")

            ink_dir = bench_home / "models" / "inkling-2-mini"
            ink_dir.mkdir(parents=True)
            (ink_dir / "gguf").symlink_to(hf_dir_link_target)

            # 1. Dry run touches nothing.
            rc = bench_main(["--home", str(bench_home), "--clean-models", "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertTrue((q38_dir / "mlx").is_symlink())
            self.assertTrue(real_copy.is_dir())
            self.assertTrue((ink_dir / "gguf").is_symlink())

            # 2. Scoped --model qwen3.8-27b cleans only qwen3.8-27b, preserving symlink target & inkling-2-mini.
            rc = bench_main(["--home", str(bench_home), "--model", "qwen3.8-27b", "--clean-models"])
            self.assertEqual(rc, 0)
            self.assertFalse((q38_dir / "mlx").exists())
            self.assertFalse((q38_dir / "mlx").is_symlink())
            self.assertFalse(real_copy.exists())
            self.assertTrue(sentinel.is_file())
            self.assertEqual(sentinel.read_bytes(), b"KEEP-ME-INTACT")
            self.assertTrue((ink_dir / "gguf").is_symlink())

            # 3. Unscoped --clean-models cleans remaining models while preserving symlink target.
            rc = bench_main(["--home", str(bench_home), "--clean-models"])
            self.assertEqual(rc, 0)
            self.assertFalse((ink_dir / "gguf").is_symlink())
            self.assertTrue(gguf_sentinel.is_file())
            self.assertEqual(gguf_sentinel.read_bytes(), b"KEEP-GGUF")

    def test_hy4_flash_catalog_entry_and_bundled_dfly2_planning(self) -> None:
        hy4 = MODEL_CATALOG["hy4-flash"]
        self.assertEqual(hy4.display_name, "Hy4-Flash (MLX Q4s)")
        self.assertEqual(hy4.mlx_repo, "inferencerlabs/Hy4-flash-MLX-Q4s")
        self.assertEqual(hy4.base_repo, "tencent/Hy4-flash")
        self.assertEqual(hy4.dflash2_genie_repo, "inferencerlabs/Hy4-flash-MLX-Q4s")
        self.assertEqual(hy4.dflash2_genie_subdir, "dfly")
        self.assertEqual(hy4.bundled_speculator_subdir, "dfly")
        self.assertEqual(hy4.speculator_label, "dfly2")
        self.assertIsNone(hy4.unsupported_engine_reason("genie"))
        for rival in ("llama.cpp", "mlx-lm", "mlx-dspark", "uzu", "splash"):
            self.assertIn("hy_v4_flash", hy4.unsupported_engine_reason(rival) or "")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            ckpt = root / "Hy4-flash-MLX-Q4s"
            ckpt.mkdir(parents=True)
            (ckpt / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash"}))
            (ckpt / "tokenizer.json").write_text("{}")
            (ckpt / "model-00001.safetensors").write_bytes(b"HY4")
            dfly = ckpt / "dfly"
            dfly.mkdir()
            (dfly / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash_dfly"}))
            (dfly / "model.safetensors").write_bytes(b"DFLY2")

            cfg = BenchConfig(
                paths=paths,
                model=hy4,
                engines=("genie", "llama.cpp", "mlx-lm", "splash"),
                speculative_mode="both",
                model_overrides={"genie": ckpt},
                dry_run=True,
            )
            model_paths = prepare_models(cfg, model=hy4)
            draft_paths = prepare_drafts(cfg, model=hy4, model_paths=model_paths)
            self.assertEqual(model_paths["genie"], ckpt)
            self.assertEqual(draft_paths["genie"], dfly)
            self.assertIsNone(model_paths["llama.cpp"])
            self.assertIsNone(model_paths["mlx-lm"])
            self.assertIsNone(model_paths["splash"])

            arms = plan_arms(cfg, hy4, model_paths, draft_paths)
            by_name = {a.display_name: a for a in arms}
            self.assertIsNone(by_name["genie"].skip_reason)
            self.assertEqual(by_name["genie"].variant, "baseline")
            self.assertIsNone(by_name["genie+dfly2"].skip_reason)
            self.assertEqual(by_name["genie+dfly2"].variant, "dfly2")
            self.assertEqual(by_name["genie+dfly2"].draft_path, dfly)
            self.assertIsNotNone(by_name["llama.cpp"].skip_reason)
            self.assertIsNotNone(by_name["splash"].skip_reason)

            # Report speedup & alignment handle variant="dfly2" and sparse-MoE hy_v4_flash cleanly.
            from bench.runner import describe_arm_alignment

            genie_bin = BuiltEngine("genie", Path("/bin/genie"), root, "abc123", "0.1")
            cmd_spec, _, _ = server_command(
                genie_bin,
                ckpt,
                8000,
                cfg,
                prefix_cache=False,
                model=hy4,
                draft_path=dfly,
                dflash2=True,
            )
            self.assertIn("--speculative", cmd_spec)
            self.assertEqual(cmd_spec[cmd_spec.index("--speculative") + 1], str(dfly))
            align = describe_arm_alignment("genie", hy4.key, cmd_spec, cfg, prefix_cache=False)
            self.assertEqual(align["ane"], "off (sparse-MoE)")
            self.assertEqual(align["state_format"], "n/a")

            comps = compute_dflash2_comparisons([
                {
                    "model": hy4.key,
                    "model_display_name": hy4.display_name,
                    "engine": "genie",
                    "variant": "baseline",
                    "display_name": "genie",
                    "metrics": {"decode_tok_s": 28.0, "decode_ttft_ms": 120.0},
                },
                {
                    "model": hy4.key,
                    "model_display_name": hy4.display_name,
                    "engine": "genie",
                    "variant": "dfly2",
                    "display_name": "genie+dfly2",
                    "metrics": {"decode_tok_s": 56.0, "decode_ttft_ms": 132.0},
                },
            ])
            self.assertEqual(len(comps), 1)
            self.assertAlmostEqual(comps[0]["decode_speedup_x"], 2.0, places=3)

            rc = bench_main([
                "--home",
                str(paths.home),
                "--model",
                "hy4-flash",
                "--engines",
                "genie,llama.cpp",
                "--speculative-mode",
                "both",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)

    def test_agentx_cli_command_export_parsing_and_report(self) -> None:
        from bench.agentx import (
            build_agentx_command,
            parse_agentx_export,
            resolve_agentx_tokenizer,
        )

        # 1. --agentx switches default suite to ("agentx",) and default context to 131072.
        cfg_only = parse_config(["--home", "/tmp/test-agentx", "--agentx"])
        self.assertEqual(cfg_only.suites, ("agentx",))
        self.assertEqual(cfg_only.context_length, 131072)
        self.assertEqual(cfg_only.agentx_duration_s, 900)
        self.assertEqual(cfg_only.agentx_concurrency, 2)

        # 2. --agentx appends to explicit --suites and respects explicit --context.
        cfg_combo = parse_config([
            "--home",
            "/tmp/test-agentx",
            "--suites",
            "decode",
            "--agentx",
            "--context",
            "65536",
            "--agentx-duration",
            "180",
            "--agentx-concurrency",
            "4",
        ])
        self.assertEqual(cfg_combo.suites, ("decode", "agentx"))
        self.assertEqual(cfg_combo.context_length, 65536)
        self.assertEqual(cfg_combo.agentx_duration_s, 180)
        self.assertEqual(cfg_combo.agentx_concurrency, 4)

        # 2b. --genie-prefix-cache-cold passes isolated cold dir + disk quota instead of --no-prefix-cache-cold.
        cfg_cold = parse_config([
            "--home",
            "/tmp/test-agentx",
            "--agentx",
            "--genie-prefix-cache-cold",
            "--genie-prefix-cache-disk-quota",
            "12g",
        ])
        self.assertTrue(cfg_cold.genie_prefix_cache_cold)
        self.assertEqual(cfg_cold.genie_prefix_cache_disk_quota, "12g")
        cold_cmd, _, _ = server_command(
            BuiltEngine("genie", Path("/bin/genie"), Path("/repo"), "abc", "0.1"),
            Path("/m"),
            8000,
            cfg_cold,
            prefix_cache=True,
            prefix_cache_cold_dir=Path("/tmp/test-agentx/logs/cold"),
        )
        self.assertNotIn("--no-prefix-cache-cold", cold_cmd)
        self.assertIn("--prefix-cache-cold-dir", cold_cmd)
        self.assertIn("--prefix-cache-disk-quota", cold_cmd)
        self.assertEqual(cold_cmd[cold_cmd.index("--prefix-cache-disk-quota") + 1], "12g")

        # 3. Official >=900s command has no --unsafe-override; short <900s probe adds it + warmup=2.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "model"
            ckpt.mkdir()
            (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
            q38 = MODEL_CATALOG["qwen3.8-27b"]
            self.assertEqual(resolve_agentx_tokenizer(ckpt, q38), str(ckpt))

            official_cmd = build_agentx_command(
                ["agentx"],
                base_url="http://127.0.0.1:8000",
                served_model="genie",
                tokenizer=str(ckpt),
                artifact_dir=root / "art-official",
                duration_s=900,
                concurrency=2,
                max_context_length=131072,
            )
            self.assertIn("--scenario", official_cmd)
            self.assertNotIn("--unsafe-override", official_cmd)
            self.assertIn("--max-context-length", official_cmd)

            probe_cmd = build_agentx_command(
                ["agentx"],
                base_url="http://127.0.0.1:8000",
                served_model="genie",
                tokenizer=str(ckpt),
                artifact_dir=root / "art-probe",
                duration_s=180,
                concurrency=2,
                max_context_length=131072,
            )
            self.assertIn("--unsafe-override", probe_cmd)
            self.assertIn("--warmup-requests-per-lane", probe_cmd)
            self.assertEqual(probe_cmd[probe_cmd.index("--warmup-requests-per-lane") + 1], "2")

            # 4. Unit-aware JSON export parsing and Markdown report rendering.
            export_file = root / "art-probe" / "profile_export_aiperf.json"
            export_file.parent.mkdir(parents=True, exist_ok=True)
            export_file.write_text(
                json.dumps({
                    "time_to_first_token": {"unit": "ms", "p50": 412.5, "p90": 980.2, "p99": 1520.0},
                    "inter_token_latency": {"unit": "ms", "p50": 18.4, "p90": 26.1},
                    "output_token_throughput": {"unit": "tokens/sec", "avg": 92.4},
                    "output_token_throughput_per_user": {"unit": "tokens/sec/user", "p50": 48.2},
                    "request_throughput": {"unit": "requests/sec", "avg": 0.42},
                    "request_count": {"unit": "requests", "avg": 75},
                    "error_request_count": {"unit": "requests", "avg": 0},
                    "total_usage_prompt_tokens": {"unit": "tokens", "avg": 500000},
                    "total_usage_completion_tokens": {"unit": "tokens", "avg": 16600},
                    "total_usage_prompt_cache_read_tokens": {"unit": "tokens", "avg": 425000},
                    "run_metadata": {"submission_valid": False},
                }),
                encoding="utf-8",
            )
            parsed = parse_agentx_export(
                export_file,
                dataset="semianalysis_cc_traces_weka_062126",
                duration_s=180,
                concurrency=2,
            )
            self.assertEqual(parsed["agentx_requests"], 75)
            self.assertAlmostEqual(parsed["agentx_ttft_p50_ms"], 412.5)
            self.assertAlmostEqual(parsed["agentx_cache_hit_pct"], 85.0)
            self.assertFalse(parsed["agentx_submission_valid"])

            md = render_markdown(
                q38.display_name,
                {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                [
                    {
                        "model": q38.key,
                        "engine": "genie",
                        "variant": "dflash2",
                        "display_name": "genie+dflash2",
                        "dflash2": True,
                        "git_sha": "abc123",
                        "metrics": parsed,
                    }
                ],
                (512, 2048),
                (2,),
            )
            self.assertIn("## AgentX Long-Horizon Coding Replay", md)
            self.assertIn("85.0%", md)
            self.assertIn("probe (<900s)", md)

    def test_strata_catalog_model_prepare_server_cmd_and_presets(self) -> None:
        from bench.runner import describe_arm_alignment, strata_serve_config

        ink = MODEL_CATALOG["inkling-2-mini"]
        q38 = MODEL_CATALOG["qwen3.8-27b"]
        self.assertEqual(ink.strata_repo, "strata-engine/Inkling-2-Mini-Strata")
        self.assertEqual(ink.strata_file, "Inkling-2-Mini-SQ-20.strata")
        self.assertEqual(ink.strata_vision_file, "Inkling-2-Mini-Vision.strata")
        self.assertIsNotNone(q38.unsupported_engine_reason("strata"))
        self.assertIsNone(ink.unsupported_engine_reason("strata"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = BenchPaths(root / "bench", root / "repo")
            strata_dir = paths.model_format_dir("strata", ink.key)
            strata_dir.mkdir(parents=True)
            main_pack = strata_dir / ink.strata_file
            vision_pack = strata_dir / ink.strata_vision_file
            main_pack.write_bytes(b"STRATA")
            vision_pack.write_bytes(b"VISION")

            cfg = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "inkling-2-mini",
                "--engines",
                "strata",
                "--strata-preset",
                "m5-fast",
                "--speculative-mode",
                "both",
                "--concurrencies",
                "2,4,8",
                "--align-concurrency",
            ])
            self.assertEqual(cfg.strata_preset, "m5-fast")
            resolved = prepare_models(cfg, {}, model=ink)
            self.assertEqual(resolved["strata"], main_pack.resolve())
            drafts = prepare_drafts(cfg, model=ink, model_paths=resolved)
            arms = plan_arms(cfg, ink, resolved, drafts)
            self.assertEqual([a.display_name for a in arms], ["strata", "strata+dflash2"])

            eng = BuiltEngine(
                "strata",
                root / "strata" / "build-inkling" / "strata-inkling",
                root / "strata",
                "4560d0379",
                "strata-inkling 0.1.70",
            )
            serve_cfg, env_fast = strata_serve_config(
                eng, main_pack, 8000, cfg, model=ink, dflash2=True
            )
            self.assertEqual(env_fast, {"STRATA_INK_M5MAX": "1"})
            self.assertIn("--draft", serve_cfg["args"])
            self.assertEqual(serve_cfg["args"][serve_cfg["args"].index("--draft") + 1], "on")
            self.assertIn("--vision", serve_cfg["args"])
            cmd, served_id, env_cmd = server_command(
                eng, main_pack, 8000, cfg, prefix_cache=False, model=ink, dflash2=True
            )
            self.assertEqual(served_id, "inkling-2-mini")
            self.assertEqual(env_cmd, {"STRATA_INK_M5MAX": "1"})
            self.assertIn("--engine", cmd)
            align = describe_arm_alignment("strata", ink.key, cmd, cfg, prefix_cache=False)
            self.assertIn("M5 FAST", align["config_basis"])

    def test_omlx_cli_settings_server_cmd_alignment_and_planning(self) -> None:
        q38 = MODEL_CATALOG["qwen3.8-27b"]
        hy4 = MODEL_CATALOG["hy4-flash"]
        self.assertEqual(ENGINE_REPOS["omlx"].model_format, "mlx")
        self.assertEqual(ENGINE_REPOS["omlx"].draft_format, "bf16")
        self.assertEqual(ENGINE_REPOS["omlx"].dflash2_mode, "toggleable")
        self.assertIn("engrams", hy4.unsupported_engine_reason("omlx") or "")

        # Reject invalid oMLX CLI knobs.
        for bad_argv in (
            ["--omlx-kv-format", "fp8"],
            ["--omlx-spec-method", "eagle"],
        ):
            with self.subTest(bad_argv=bad_argv), mock.patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_config(bad_argv)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(root / "bench", root / "repo")
            mlx_dir = paths.model_format_dir("mlx", q38.key)
            mlx_dir.mkdir(parents=True)
            (mlx_dir / "config.json").write_text("{}")
            (mlx_dir / "tokenizer.json").write_text("{}")
            (mlx_dir / "model.safetensors").write_bytes(b"MLX")
            bf16_draft = paths.draft_dir("bf16", q38.key)
            bf16_draft.mkdir(parents=True)
            (bf16_draft / "config.json").write_text("{}")
            (bf16_draft / "model.safetensors").write_bytes(b"BF16")

            cfg_dflash = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "qwen3.8-27b",
                "--engines",
                "omlx",
                "--speculative-mode",
                "both",
                "--concurrencies",
                "2,4,8",
                "--align-concurrency",
            ])
            self.assertIsNone(cfg_dflash.omlx_kv_format)
            self.assertEqual(cfg_dflash.omlx_spec_method, "dflash2")
            with mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")):
                m_paths = prepare_models(cfg_dflash, model=q38)
                d_paths = prepare_drafts(cfg_dflash, model=q38)
            self.assertEqual(m_paths["omlx"], mlx_dir)
            self.assertEqual(d_paths["omlx"], bf16_draft)
            arms = plan_arms(cfg_dflash, q38, m_paths, d_paths)
            self.assertEqual([a.display_name for a in arms], ["omlx", "omlx+dflash2"])

            ms_base = omlx_model_settings(cfg_dflash, model=q38, dflash2=False)
            self.assertEqual(ms_base["version"], 3)
            self.assertFalse(ms_base["models"][q38.key]["dflash_enabled"])
            self.assertFalse(ms_base["models"][q38.key]["turboquant_kv_enabled"])

            ms_df = omlx_model_settings(cfg_dflash, model=q38, draft_path=bf16_draft, dflash2=True)
            self.assertTrue(ms_df["models"][q38.key]["dflash_enabled"])
            self.assertEqual(ms_df["models"][q38.key]["dflash_draft_model"], str(bf16_draft))
            self.assertEqual(ms_df["models"][q38.key]["dflash_block_size"], 8)

            eng = BuiltEngine("omlx", root / "omlx" / ".venv" / "bin" / "omlx", root / "omlx", "bc55984", "0.8.4")
            base_dir = root / "base"
            models_dir = root / "models-link"
            ssd_dir = root / "ssd"
            cmd_off, served_id, env_off = server_command(
                eng,
                mlx_dir,
                8123,
                cfg_dflash,
                prefix_cache=False,
                model=q38,
                draft_path=bf16_draft,
                dflash2=True,
                omlx_base_dir=base_dir,
                omlx_models_dir=models_dir,
                omlx_ssd_dir=ssd_dir,
            )
            self.assertEqual(served_id, "qwen3.8-27b")
            self.assertEqual(env_off, {"OMLX_BASE_PATH": str(base_dir)})
            self.assertIn("--no-cache", cmd_off)
            self.assertIn("--headless", cmd_off)
            self.assertIn("--max-concurrent-requests", cmd_off)
            self.assertNotIn("--paged-ssd-cache-dir", cmd_off)
            align_off = describe_arm_alignment("omlx", q38.key, cmd_off, cfg_dflash, prefix_cache=False)
            self.assertIn("factory (bf16 KV", align_off["config_basis"])
            self.assertEqual(align_off["prefix_cache"], "off (--no-cache)")

            # AgentX / SSD + affine8 + MTP configuration skips BF16 draft download and sets write-through.
            cfg_mtp = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "qwen3.8-27b",
                "--engines",
                "omlx",
                "--suites",
                "agentx",
                "--speculative-mode",
                "both",
                "--omlx-kv-format",
                "affine8",
                "--omlx-spec-method",
                "mtp",
                "--omlx-hot-cache-size",
                "8GB",
                "--omlx-ssd-cache",
                "--omlx-ssd-cache-quota",
                "8GB",
            ])
            with mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")):
                d_mtp = prepare_drafts(cfg_mtp, model=q38)
            self.assertIsNone(d_mtp["omlx"])
            arms_mtp = plan_arms(cfg_mtp, q38, m_paths, d_mtp)
            self.assertEqual(
                [(a.display_name, a.variant, a.draft_path) for a in arms_mtp],
                [("omlx", "baseline", None), ("omlx+mtp", "mtp", None)],
            )
            ms_mtp = omlx_model_settings(cfg_mtp, model=q38, dflash2=True)
            entry_mtp = ms_mtp["models"][q38.key]
            self.assertTrue(entry_mtp["mtp_enabled"])
            self.assertFalse(entry_mtp["dflash_enabled"])
            self.assertTrue(entry_mtp["turboquant_kv_enabled"])
            self.assertEqual(entry_mtp["turboquant_kv_scheme"], "affine8")
            self.assertEqual(entry_mtp["turboquant_kv_bits"], 8)

            cmd_on, _, _ = server_command(
                eng,
                mlx_dir,
                8123,
                cfg_mtp,
                prefix_cache=True,
                model=q38,
                dflash2=True,
                omlx_base_dir=base_dir,
                omlx_models_dir=models_dir,
                omlx_ssd_dir=ssd_dir,
            )
            self.assertNotIn("--no-cache", cmd_on)
            self.assertIn("--paged-ssd-cache-dir", cmd_on)
            self.assertIn("--hot-cache-write-through", cmd_on)
            align_on = describe_arm_alignment("omlx", q38.key, cmd_on, cfg_mtp, prefix_cache=True)
            self.assertIn("affine8 KV", align_on["config_basis"])
            self.assertIn("write-through", align_on["prefix_cache"])

            # Report speedup table picks up `mtp` variant cleanly.
            comps = compute_dflash2_comparisons([
                {"model": "qwen3.8-27b", "engine": "omlx", "variant": "baseline", "metrics": {"decode_tok_s": 50.0}},
                {"model": "qwen3.8-27b", "engine": "omlx", "variant": "mtp", "metrics": {"decode_tok_s": 100.0}},
            ])
            self.assertEqual(len(comps), 1)
            self.assertEqual(comps[0]["decode_speedup_x"], 2.0)

            # Leading newline from oMLX reasoning parser still scores 100.0% greedy match.
            agree = compute_greedy_agreement([
                {"model": "qwen3.8-27b", "engine": "genie", "variant": "baseline", "display_name": "genie", "metrics": {"decode_greedy_prefix": "Hello world"}},
                {"model": "qwen3.8-27b", "engine": "omlx", "variant": "baseline", "display_name": "omlx", "metrics": {"decode_greedy_prefix": "\nHello world"}},
            ])
            self.assertEqual(agree["omlx"], "100.0%")

            # AgentX fixed sampling knobs forward --extra-inputs and --random-seed cleanly.
            from bench.agentx import build_agentx_command

            cfg_ax = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "qwen3.8-27b",
                "--engines",
                "genie,omlx,mlx-dspark,splash",
                "--agentx",
                "--agentx-duration",
                "300",
                "--agentx-concurrency",
                "2",
                "--agentx-temperature",
                "0.6",
                "--agentx-top-p",
                "0.95",
                "--agentx-top-k",
                "20",
                "--agentx-seed",
                "42",
                "--mlx-dspark-kv-bits",
                "8",
                "--splash-ssd-cache-quota",
                "8G",
            ])
            ax_cmd = build_agentx_command(
                ["agentx"],
                base_url="http://127.0.0.1:8000",
                served_model="qwen3.8-27b",
                tokenizer=str(mlx_dir),
                artifact_dir=root / "ax-out",
                duration_s=cfg_ax.agentx_duration_s,
                concurrency=cfg_ax.agentx_concurrency,
                max_context_length=cfg_ax.context_length,
                temperature=cfg_ax.agentx_temperature,
                top_p=cfg_ax.agentx_top_p,
                top_k=cfg_ax.agentx_top_k,
                seed=cfg_ax.agentx_seed,
            )
            self.assertIn("--random-seed", ax_cmd)
            self.assertEqual(ax_cmd[ax_cmd.index("--random-seed") + 1], "42")
            self.assertIn("--extra-inputs", ax_cmd)
            extra = json.loads(ax_cmd[ax_cmd.index("--extra-inputs") + 1])
            self.assertEqual(extra, {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 42})

            # Splash and mlx-dspark receive isolated SSD cache flags during AgentX.
            eng_splash = BuiltEngine("splash", root / "splash", root, "abc", "1.0")
            scmd, _, _ = server_command(
                eng_splash,
                mlx_dir,
                8123,
                cfg_ax,
                prefix_cache=True,
                model=q38,
                draft_path=bf16_draft,
                dflash2=True,
                splash_cache_dir=root / "splash-ssd",
            )
            self.assertIn("--persistent-cache", scmd)
            self.assertIn("--cache-dir", scmd)
            self.assertIn("--max-cache-disk", scmd)
            self.assertEqual(scmd[scmd.index("--max-cache-disk") + 1], "8G")

            eng_dspark = BuiltEngine("mlx-dspark", root / "mlx-dspark", root, "abc", "1.0")
            dcmd, _, _ = server_command(
                eng_dspark,
                mlx_dir,
                8123,
                cfg_ax,
                prefix_cache=True,
                model=q38,
                dflash2=False,
                dspark_cache_dir=root / "dspark-ssd",
            )
            self.assertIn("--kv-bits", dcmd)
            self.assertEqual(dcmd[dcmd.index("--kv-bits") + 1], "8")
            self.assertIn("--prefix-cache-dir", dcmd)

            cfg_cd_default = parse_config(["--home", str(paths.home)])
            self.assertEqual(cfg_cd_default.cooldown_s, 30.0)
            cfg_cd = parse_config(["--home", str(paths.home), "--cooldown-s", "0"])
            self.assertEqual(cfg_cd.cooldown_s, 0.0)
            cfg_hq = parse_config(["--home", str(paths.home), "--genie-kv-format", "hqk4v3"])
            self.assertEqual(cfg_hq.genie_kv_format, "hqk4v3")
            with self.assertRaises(ValueError):
                BenchConfig(paths=paths, model=q38, cooldown_s=-5.0)

    def test_profile_resolution_conflict_rejection_and_reproduce_sh_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            # 1. native profile: each engine keeps its own true factory defaults (no splash coercion).
            cfg_native = parse_config(
                ["--home", str(home), "--model", "qwen3.8-27b", "--engines", "genie,splash", "--agentx", "--profile", "native"]
            )
            self.assertEqual(cfg_native.profile, "native")
            self.assertEqual(cfg_native.genie_kv_format, "bf16")
            self.assertEqual(cfg_native.genie_activation_format, "bf16")
            self.assertEqual(cfg_native.genie_cached_state_format, "exact")
            self.assertFalse(cfg_native.splash_aligned)
            self.assertFalse(cfg_native.splash_disable_ane)
            self.assertEqual(cfg_native.strata_preset, "default")

            # 2. genie profile: aligns splash/omlx/strata to genie's exact bf16 GPU baseline.
            cfg_qwen_genie = parse_config(
                ["--home", str(home), "--model", "qwen3.8-27b", "--engines", "genie,splash,omlx", "--agentx", "--profile", "genie"]
            )
            self.assertEqual(cfg_qwen_genie.profile, "genie")
            self.assertEqual(cfg_qwen_genie.genie_kv_format, "bf16")
            self.assertEqual(cfg_qwen_genie.genie_activation_format, "bf16")
            self.assertEqual(cfg_qwen_genie.genie_cached_state_format, "exact")
            self.assertTrue(cfg_qwen_genie.splash_aligned)
            self.assertTrue(cfg_qwen_genie.splash_disable_ane)
            self.assertEqual(cfg_qwen_genie.omlx_kv_format, "bf16")
            self.assertEqual(cfg_qwen_genie.strata_preset, "m5-exact")

            # 3. splash profile: aligns genie/omlx/strata/mlx-dspark to splash's int8/W4A8/ANE config.
            cfg_ink_splash = parse_config(
                ["--home", str(home), "--model", "inkling-2-mini", "--engines", "genie,omlx,mlx-dspark", "--agentx", "--profile", "splash"]
            )
            self.assertEqual(cfg_ink_splash.profile, "splash")
            self.assertEqual(cfg_ink_splash.genie_kv_format, "int8")
            self.assertEqual(cfg_ink_splash.genie_activation_format, "auto")
            self.assertIsNone(cfg_ink_splash.genie_cached_state_format)
            self.assertFalse(cfg_ink_splash.splash_aligned)
            self.assertEqual(cfg_ink_splash.omlx_kv_format, "affine8")
            self.assertTrue(cfg_ink_splash.omlx_ane_prefill)
            self.assertTrue(cfg_ink_splash.omlx_a8_prefill)
            self.assertEqual(cfg_ink_splash.strata_preset, "m5-fast")
            self.assertEqual(cfg_ink_splash.mlx_dspark_kv_bits, 8)
            self.assertTrue(cfg_ink_splash.genie_prefix_cache_cold)
            self.assertTrue(cfg_ink_splash.force_drafter)
            self.assertTrue(cfg_ink_splash.align_concurrency)
            self.assertEqual(cfg_ink_splash.prefix_cache_mode, "on")
            self.assertEqual(cfg_ink_splash.agentx_temperature, 0.6)
            self.assertEqual(cfg_ink_splash.agentx_top_p, 0.95)
            self.assertEqual(cfg_ink_splash.agentx_top_k, 20)
            self.assertEqual(cfg_ink_splash.agentx_seed, 42)

            # 3b. splash profile on qwen4-35b-a3b (hybrid 30 GDN + 10 QSA) forwards int8 cached state.
            cfg_qwen4_splash = parse_config(
                ["--home", str(home), "--model", "qwen4-35b-a3b", "--engines", "genie,splash", "--agentx", "--profile", "splash"]
            )
            self.assertEqual(cfg_qwen4_splash.genie_cached_state_format, "int8")
            self.assertTrue(cfg_qwen4_splash.genie_prefix_cache_cold)

            # 4. uzu profile: auto-binds genie to uzu checkpoint + pure GPU (ANE off).
            cfg_qwen_uzu = parse_config(
                ["--home", str(home), "--model", "qwen3.8-27b", "--engines", "genie,uzu", "--profile", "uzu"]
            )
            self.assertEqual(cfg_qwen_uzu.profile, "uzu")
            self.assertEqual(cfg_qwen_uzu.genie_kv_format, "bf16")
            self.assertEqual(cfg_qwen_uzu.genie_activation_format, "bf16")
            self.assertTrue(cfg_qwen_uzu.genie_no_ane_accelerate)
            self.assertEqual(
                cfg_qwen_uzu.model_overrides["genie"],
                (home / "models" / "qwen3.8-27b" / "uzu").resolve(),
            )

            # Conflicting manual flags or unsupported uzu model must fail fast.
            for bad_args in (
                ["--home", str(home), "--model", "inkling-2-mini", "--engines", "genie", "--profile", "splash", "--genie-activation-format", "bf16"],
                ["--home", str(home), "--model", "qwen3.8-27b", "--engines", "splash", "--profile", "native", "--splash-aligned"],
                ["--home", str(home), "--model", "inkling-2-mini", "--engines", "genie", "--profile", "uzu"],
            ):
                with self.assertRaises(SystemExit):
                    parse_config(bad_args)

            # reproduce.sh uses --profile native/genie/splash/uzu with no stale --profile factory.
            repro = (Path(__file__).resolve().parents[1] / "reproduce.sh").read_text(encoding="utf-8")
            self.assertIn("--profile uzu", repro)
            agentx_section = repro.split('if [[ "${RUN_AGENTX}" == "1" ]]; then', 1)[1]
            self.assertIn("--profile splash", agentx_section)
            self.assertIn("--profile genie", agentx_section)
            self.assertIn("--profile native", agentx_section)
            self.assertNotIn("--profile factory", repro)
            self.assertNotIn("--genie-kv-format int8 --genie-activation-format bf16", agentx_section)

    def test_kapitsa_engine_model_command_alignment_and_agentx_profiles(self) -> None:
        self.assertEqual(ENGINE_REPOS["kapitsa"].model_format, "mlx")
        self.assertEqual(ENGINE_REPOS["kapitsa"].dflash2_mode, "toggleable")
        self.assertEqual(ENGINE_REPOS["kapitsa"].draft_format, "bf16")
        qwen4 = MODEL_CATALOG["qwen4-35b-a3b"]
        self.assertEqual(qwen4.kapitsa_repo, "nace-ai/Qwen4-35B-A3B-MLX-4bit")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = BenchPaths(home=root / "bench-home", repo_root=root)

            # Genie profile aligns kapitsa to precise + fp16 KV; splash profile selects fast + NI_KV_I8=1.
            cfg_genie = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "qwen4-35b-a3b",
                "--engines",
                "kapitsa",
                "--speculative-mode",
                "on",
                "--agentx",
                "--suites",
                "agentx",
                "--profile",
                "genie",
                "--context",
                "131072",
                "--agentx-concurrency",
                "2",
                "--dry-run",
            ])
            self.assertEqual(cfg_genie.kapitsa_profile, "precise")
            self.assertFalse(cfg_genie.kapitsa_kv_int8)
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(root / "empty-hf")}):
                resolved = prepare_models(cfg_genie, model=qwen4)
            self.assertEqual(resolved["kapitsa"], cfg_genie.paths.model_format_dir("kapitsa", "qwen4-35b-a3b"))

            eng = BuiltEngine("kapitsa", root / "kapitsa" / "build" / "kapitsa", root / "kapitsa", "c3e5420f", "kapitsa 0.2.45 (c3e5420f)")
            model_dir = root / "qwen4-nace"
            draft_dir = root / "qwen4-df2"
            home_dir = root / "kapitsa-home"
            cmd_g, served_g, env_g = server_command(
                eng,
                model_dir,
                8125,
                cfg_genie,
                prefix_cache=True,
                model=qwen4,
                draft_path=draft_dir,
                dflash2=True,
                kapitsa_home_dir=home_dir,
            )
            self.assertEqual(served_g, "qwen4-35b-a3b")
            self.assertIn("--private", cmd_g)
            self.assertIn("--local", cmd_g)
            self.assertIn("--idle-unload", cmd_g)
            self.assertIn("--slots", cmd_g)
            self.assertIn("--dflash", cmd_g)
            self.assertIn(str(draft_dir), cmd_g)
            self.assertIn("--profile", cmd_g)
            self.assertIn("precise", cmd_g)
            self.assertIn("--disk-cache", cmd_g)
            self.assertEqual(env_g["KAPITSA_HOME"], str(home_dir))
            self.assertEqual(env_g["KAPITSA_NO_PROMPT"], "1")
            self.assertNotIn("NI_KV_I8", env_g)

            # On Qwen4, Kapitsa rejects block drafters and uses its built-in MTP head (`dflash2=True, draft_path=None`).
            cmd_mtp, _, _ = server_command(
                eng,
                model_dir,
                8125,
                cfg_genie,
                prefix_cache=True,
                model=qwen4,
                draft_path=None,
                dflash2=True,
                kapitsa_home_dir=home_dir,
            )
            self.assertIn("--dflash", cmd_mtp)
            self.assertIn("none", cmd_mtp)
            self.assertNotIn("--spec", cmd_mtp)

            # Baseline (dflash2=False) disables both dflash and MTP speculation.
            cmd_base, _, _ = server_command(
                eng,
                model_dir,
                8125,
                cfg_genie,
                prefix_cache=False,
                model=qwen4,
                draft_path=None,
                dflash2=False,
                kapitsa_home_dir=home_dir,
            )
            self.assertIn("--dflash", cmd_base)
            self.assertIn("none", cmd_base)
            self.assertIn("--spec", cmd_base)
            self.assertIn("0", cmd_base)
            self.assertIn("--disk-cache", cmd_base)

            # Splash profile selects fast + NI_KV_I8=1.
            cfg_splash = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "qwen4-35b-a3b",
                "--engines",
                "kapitsa",
                "--speculative-mode",
                "on",
                "--agentx",
                "--suites",
                "agentx",
                "--profile",
                "splash",
                "--context",
                "131072",
                "--agentx-concurrency",
                "2",
            ])
            self.assertEqual(cfg_splash.kapitsa_profile, "fast")
            self.assertTrue(cfg_splash.kapitsa_kv_int8)
            cmd_s, _, env_s = server_command(
                eng,
                model_dir,
                8126,
                cfg_splash,
                prefix_cache=True,
                model=qwen4,
                draft_path=draft_dir,
                dflash2=True,
                kapitsa_home_dir=home_dir,
            )
            self.assertIn("fast", cmd_s)
            self.assertEqual(env_s.get("NI_KV_I8"), "1")
            align_s = describe_arm_alignment("kapitsa", qwen4.key, cmd_s, cfg_splash, prefix_cache=True)
            self.assertIn("int8", align_s["kv_format"])
            self.assertIn("NI_KV_I8=1", align_s["flags"])

            # Conflicting --kapitsa-profile with --profile splash fails fast.
            with self.assertRaises(SystemExit):
                parse_config([
                    "--home",
                    str(paths.home),
                    "--model",
                    "qwen4-35b-a3b",
                    "--engines",
                    "kapitsa",
                    "--profile",
                    "splash",
                    "--kapitsa-profile",
                    "precise",
                ])

    def test_cyber_frost_35b_catalog_and_modelspec_capability_flags(self) -> None:
        from bench.config import resolve_bench_profile

        cf = MODEL_CATALOG["cyber-frost-35b"]
        self.assertEqual(cf.bundled_speculator_subdir, "speculator")
        self.assertEqual(cf.dflash2_bf16_repo, "Blackfrost-AI/Cyber-Frost-35B-DFlash2")
        self.assertEqual(cf.mlx_repo, "gpustack/Cyber-Frost-35B-MLX-4bit-dynamic")
        self.assertEqual(cf.base_repo, "Blackfrost-AI/Cyber-Frost-35B")
        self.assertTrue(cf.has_gdn_cached_state)
        self.assertFalse(cf.is_sparse_moe)
        self.assertTrue(cf.kapitsa_uses_mtp)
        self.assertEqual(cf.kapitsa_default_profile, "precise")

        qwen4 = MODEL_CATALOG["qwen4-35b-a3b"]
        self.assertTrue(qwen4.has_gdn_cached_state)
        self.assertFalse(qwen4.is_sparse_moe)
        self.assertTrue(qwen4.kapitsa_uses_mtp)

        ink = MODEL_CATALOG["inkling-2-mini"]
        self.assertFalse(ink.has_gdn_cached_state)
        self.assertTrue(ink.is_sparse_moe)
        self.assertFalse(ink.kapitsa_uses_mtp)
        self.assertEqual(ink.kapitsa_default_profile, "fast")

        hy4 = MODEL_CATALOG["hy4-flash"]
        self.assertFalse(hy4.has_gdn_cached_state)
        self.assertTrue(hy4.is_sparse_moe)

        # Profile resolution uses ModelSpec capability flags rather than key prefixes.
        prof = resolve_bench_profile("splash", ("cyber-frost-35b",), ("agentx",))
        self.assertEqual(prof["genie_cached_state_format"], "int8")
        self.assertFalse(prof["splash_disable_ane"])

        # Kapitsa MTP & Genie bundled speculator/ alignment work cleanly for cyber-frost-35b.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            model_dir = root / "Cyber-Frost-35B-MLX-4bit-dynamic"
            (model_dir / "speculator").mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_bytes(b"CF")
            (model_dir / "speculator" / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "speculator" / "model.safetensors").write_bytes(b"DF2")

            cfg = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "cyber-frost-35b",
                "--engines",
                "genie,kapitsa",
                "--model-dir",
                f"genie={model_dir}",
                "--model-dir",
                f"kapitsa={model_dir}",
                "--speculative-mode",
                "both",
                "--dry-run",
            ])
            m_paths = prepare_models(cfg, model=cf)
            d_paths = prepare_drafts(cfg, model=cf, model_paths=m_paths)
            self.assertEqual(d_paths["genie"], model_dir / "speculator")
            arms = plan_arms(cfg, cf, m_paths, d_paths)
            by_name = {a.display_name: a for a in arms}
            self.assertEqual(by_name["genie+dflash2"].draft_path, model_dir / "speculator")
            self.assertEqual(by_name["kapitsa+mtp"].variant, "mtp")
            self.assertIsNone(by_name["kapitsa+mtp"].draft_path)

            genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "abc", "0.1")
            g_cmd, _, _ = server_command(genie_eng, model_dir, 8000, cfg, prefix_cache=False, model=cf)
            g_align = describe_arm_alignment("genie", cf.key, g_cmd, cfg, prefix_cache=False)
            self.assertEqual(g_align["state_format"], "fp32 live / exact cached")
            self.assertEqual(g_align["ane"], "auto (Apple9+ Roofline)")

            # Ensure runner.py has no hardcoded model-key checks.
            runner_src = (Path(__file__).resolve().parents[1] / "bench" / "runner.py").read_text(encoding="utf-8")
            for forbidden in ('"qwen4-35b-a3b"', '"inkling-2-mini"', '"hy4-flash"'):
                self.assertNotIn(forbidden, runner_src)

    def test_eval_cli_xhigh_safe_defaults_and_off_reasoning_wire_mapping(self) -> None:
        from bench.config import ALL_SUITES, DEFAULT_TEXT_SUITES
        from bench.eval_suite import normalize_eval_reasoning_effort

        for ds in ("seceval", "humaneval", "math500", "aime2024"):
            self.assertIn(ds, ALL_SUITES)
            self.assertNotIn(ds, DEFAULT_TEXT_SUITES)

        # xhigh and high auto-raise context >= 65536, max_tokens = 32768, timeout >= 1800s.
        for effort in ("high", "xhigh"):
            cfg = parse_config([
                "--home",
                "/tmp/test-eval",
                "--suites",
                "math500,aime2024",
                "--eval-reasoning-effort",
                effort,
            ])
            self.assertGreaterEqual(cfg.context_length, 65536)
            self.assertEqual(cfg.eval_max_tokens, 32768)
            self.assertGreaterEqual(cfg.request_timeout_s, 1800.0)

        # Explicit --context and --eval-max-tokens override auto-defaults.
        cfg_override = parse_config([
            "--home",
            "/tmp/test-eval",
            "--suites",
            "math500",
            "--eval-reasoning-effort",
            "xhigh",
            "--context",
            "32768",
            "--eval-max-tokens",
            "16384",
        ])
        self.assertEqual(cfg_override.context_length, 32768)
        self.assertEqual(cfg_override.eval_max_tokens, 16384)
        self.assertGreaterEqual(cfg_override.request_timeout_s, 1800.0)

        # off -> wire "none" mapping.
        self.assertEqual(normalize_eval_reasoning_effort("off"), "none")
        self.assertEqual(normalize_eval_reasoning_effort("none"), "none")
        self.assertEqual(normalize_eval_reasoning_effort("xhigh"), "xhigh")
        self.assertIsNone(normalize_eval_reasoning_effort(None))

        cfg_off = parse_config([
            "--home",
            "/tmp/test-eval",
            "--suites",
            "seceval",
            "--eval-reasoning-effort",
            "off",
            "--eval-duration",
            "60",
            "--eval-drain-timeout",
            "15",
            "--eval-max-items",
            "10",
            "--eval-concurrency",
            "2",
            "--eval-temperature",
            "0.2",
            "--eval-top-p",
            "0.95",
            "--eval-top-k",
            "20",
            "--eval-seed",
            "123",
        ])
        self.assertEqual(cfg_off.context_length, 8192)
        self.assertEqual(cfg_off.eval_duration_s, 60.0)
        self.assertEqual(cfg_off.eval_drain_timeout_s, 15.0)
        self.assertEqual(cfg_off.eval_max_items, 10)
        self.assertEqual(cfg_off.eval_concurrency, 2)
        self.assertAlmostEqual(cfg_off.eval_temperature or 0.0, 0.2)
        self.assertAlmostEqual(cfg_off.eval_top_p or 0.0, 0.95)
        self.assertEqual(cfg_off.eval_top_k, 20)
        self.assertEqual(cfg_off.eval_seed, 123)

        # Invalid eval knobs fail fast.
        for bad_argv in (
            ["--eval-reasoning-effort", "extreme"],
            ["--eval-duration", "-1"],
            ["--eval-drain-timeout", "-1"],
            ["--eval-concurrency", "0"],
            ["--eval-max-items", "0"],
            ["--eval-seed", "-1"],
        ):
            with self.subTest(bad_argv=bad_argv), mock.patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_config(bad_argv)

    def test_eval_graders_thinking_split_and_collapse_counters(self) -> None:
        from bench.eval_suite import (
            detect_cjk_drift,
            detect_repetition_collapse,
            extract_boxed,
            grade_math,
            grade_seceval,
            split_thinking_and_answer,
        )

        # 1. Balanced-brace \boxed{...} extraction and Fraction/numeric equivalence.
        self.assertEqual(extract_boxed(r"Step 1 \boxed{x} then final \boxed{\frac{14}{3}}."), r"\frac{14}{3}")
        self.assertEqual(extract_boxed(r"Result is \boxed{\left( 3, \frac{\pi}{2} \right)}"), r"\left( 3, \frac{\pi}{2} \right)")
        self.assertTrue(grade_math(r"So $\boxed{\frac{14}{3}}$", r"\frac{14}{3}")[0])
        self.assertTrue(grade_math(r"\boxed{14/3}", r"\frac{14}{3}")[0])
        self.assertTrue(grade_math(r"\boxed{0.5}", r"\frac{1}{2}")[0])
        self.assertTrue(grade_math(r"\boxed{42}", r"42")[0])
        self.assertFalse(grade_math(r"\boxed{41}", r"42")[0])
        # AIME integer 0..999 normalization.
        self.assertTrue(grade_math(r"\boxed{25}", "025", aime=True)[0])
        self.assertTrue(grade_math(r"\boxed{025}", "25", aime=True)[0])
        self.assertTrue(grade_math(r"\boxed{000}", "0", aime=True)[0])
        self.assertFalse(grade_math(r"\boxed{1.05}", "1.5")[0])
        self.assertFalse(grade_math(r"\boxed{1025}", "25", aime=True)[0])

        # 2. SecEval MCQ single and multi-letter grading.
        self.assertTrue(grade_seceval("Reasoning complete.\nAnswer: B", "B")[0])
        self.assertTrue(grade_seceval("Answer: B, A", "AB")[0])
        self.assertTrue(grade_seceval(r"\boxed{ACD}", "DCA")[0])
        self.assertFalse(grade_seceval("Answer: A", "AB")[0])

        # 3. Separated reasoning_content vs content & inline <think>...</think> splitting.
        parsed_sep = split_thinking_and_answer(r"\boxed{42}", "", "length")
        self.assertEqual(parsed_sep.answer, "")
        self.assertTrue(parsed_sep.truncated_thinking)
        self.assertFalse(grade_math(parsed_sep.answer, "42")[0])

        parsed_inline = split_thinking_and_answer("", "<think>Wrong guess \\boxed{99}</think>\n\\boxed{42}", "stop")
        self.assertIn("Wrong guess", parsed_inline.reasoning)
        self.assertEqual(parsed_inline.answer.strip(), r"\boxed{42}")
        self.assertFalse(parsed_inline.truncated_thinking)
        self.assertTrue(grade_math(parsed_inline.answer, "42")[0])

        parsed_unclosed = split_thinking_and_answer("", "<think>Still thinking \\boxed{42}", "length")
        self.assertEqual(parsed_unclosed.answer, "")
        self.assertTrue(parsed_unclosed.truncated_thinking)
        self.assertFalse(grade_math(parsed_unclosed.answer, "42")[0])

        # 4. Repetition collapse and CJK drift detectors.
        loop_text = "Wait, let me re-check the equation carefully. " * 12
        self.assertTrue(detect_repetition_collapse(loop_text))
        self.assertFalse(detect_repetition_collapse("def add(a, b):\n    return a + b\n"))

        self.assertTrue(detect_cjk_drift("Let me solve this.\n但是如果我们仔细分析这个方程的解，就会发现问题。"))
        self.assertFalse(detect_cjk_drift("Normal English STEM derivation with x = 42."))

    def test_eval_dataset_sha256_verification_and_deterministic_shuffle(self) -> None:
        from bench.eval_suite import DATASET_MANIFESTS, load_eval_dataset

        with tempfile.TemporaryDirectory() as tmp:
            bench_home = Path(tmp) / "bench"
            paths = BenchPaths(home=bench_home, repo_root=Path(tmp))
            spec = DATASET_MANIFESTS["math500"]
            cache_file = paths.datasets_dir / "math500" / spec.filename
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text('{"problem":"x","answer":"1","unique_id":"1"}\n', encoding="utf-8")

            # Corrupted cached file must fail fast on SHA-256 mismatch.
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                load_eval_dataset("math500", paths=paths, seed=42)

            # Remote fetch SHA-256 mismatch must fail fast without writing cache.
            cache_file.unlink()
            fake_resp = mock.MagicMock()
            fake_resp.read.return_value = b'{"problem":"bad","answer":"1"}\n'
            fake_resp.__enter__.return_value = fake_resp
            with mock.patch("bench.eval_suite.urllib.request.urlopen", return_value=fake_resp):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    load_eval_dataset("math500", paths=paths, seed=42)
            self.assertFalse(cache_file.exists())

            # Local --eval-dataset-dir override loads custom JSONL and shuffles deterministically.
            local_dir = Path(tmp) / "local_ds"
            local_dir.mkdir()
            rows = [
                {"unique_id": f"m_{i}", "problem": f"Compute {i}+1", "answer": str(i + 1)}
                for i in range(10)
            ]
            (local_dir / "math500.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            a1 = load_eval_dataset("math500", paths=paths, seed=42, dataset_dir=local_dir)
            a2 = load_eval_dataset("math500", paths=paths, seed=42, dataset_dir=local_dir)
            b1 = load_eval_dataset("math500", paths=paths, seed=99, dataset_dir=local_dir)
            self.assertEqual([x.item_id for x in a1], [x.item_id for x in a2])
            self.assertNotEqual([x.item_id for x in a1], [x.item_id for x in b1])

    def test_eval_suite_duration_drain_cancel_and_paired_intersection_report(self) -> None:
        from bench.eval_suite import run_eval_suite
        from bench.report import compute_eval_paired_comparisons

        recorded_reqs: list[dict] = []

        class _EvalMockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_reqs.append(req)
                prompt = req["messages"][0]["content"]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                if "SLOW_HANG" in prompt:
                    # Simulate a slow request exceeding eval_duration + drain_timeout.
                    for _ in range(40):
                        time.sleep(0.1)
                    return

                if "HIDDEN_THINK" in prompt:
                    # Gold answer only inside reasoning_content; final content is empty -> MUST fail + count truncated_thinking.
                    ev1 = {"choices": [{"delta": {"reasoning_content": r"\boxed{7}"}, "finish_reason": None}]}
                    ev2 = {"choices": [{"delta": {}, "finish_reason": "length"}]}
                    self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(ev2)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                if "INLINE_THINK" in prompt:
                    ev1 = {"choices": [{"delta": {"content": "<think>wrong \\boxed{999}</think>\n\\boxed{5}"}, "finish_reason": "stop"}]}
                    self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                ev1 = {"choices": [{"delta": {"content": r"\boxed{42}"}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _EvalMockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = BenchPaths(home=root / "bench", repo_root=root)
                ds_dir = root / "ds"
                ds_dir.mkdir()
                items = [
                    {"unique_id": "p1", "problem": "INLINE_THINK p1", "answer": "5"},
                    {"unique_id": "p2", "problem": "HIDDEN_THINK p2", "answer": "7"},
                    {"unique_id": "p3", "problem": "FAST_OK p3", "answer": "42"},
                    {"unique_id": "p4", "problem": "SLOW_HANG p4", "answer": "99"},
                ]
                (ds_dir / "math500.jsonl").write_text(
                    "\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8"
                )

                cfg = parse_config([
                    "--home",
                    str(paths.home),
                    "--suites",
                    "math500",
                    "--eval-duration",
                    "0.4",
                    "--eval-drain-timeout",
                    "0.25",
                    "--eval-concurrency",
                    "4",
                    "--eval-reasoning-effort",
                    "off",
                    "--eval-dataset-dir",
                    str(ds_dir),
                ])

                metrics, item_records = run_eval_suite(
                    port=port,
                    model_id="mock-model",
                    suite="math500",
                    config=cfg,
                )

                # Verify wire reasoning_effort == "none" for --eval-reasoning-effort off.
                self.assertTrue(recorded_reqs)
                self.assertTrue(all(r.get("reasoning_effort") == "none" for r in recorded_reqs))

                # p4 hung past drain_timeout -> canceled_at_deadline, excluded from graded denominator!
                self.assertEqual(metrics["eval_math500_canceled"], 1)
                self.assertEqual(metrics["eval_math500_graded"], 3)
                # p1 passed (5), p2 failed (reasoning_content ignored, truncated_thinking), p3 passed (42).
                self.assertEqual(metrics["eval_math500_passed"], 2)
                self.assertEqual(metrics["eval_math500_truncated_thinking"], 1)
                self.assertAlmostEqual(metrics["eval_math500_accuracy_pct"], 66.67, places=2)

                # Paired intersection accuracy between two arms with partial overlap.
                arm_a = {
                    "model": "cyber-frost-35b",
                    "engine": "genie",
                    "variant": "baseline",
                    "display_name": "genie",
                    "metrics": metrics,
                    "eval_items": {"math500": item_records},
                }
                arm_b_items = [
                    {"item_id": "p1", "status": "graded", "passed": True},
                    {"item_id": "p2", "status": "graded", "passed": True},
                    {"item_id": "p3", "status": "canceled_at_deadline", "passed": False},
                    {"item_id": "p4", "status": "graded", "passed": True},
                ]
                arm_b = {
                    "model": "cyber-frost-35b",
                    "engine": "genie",
                    "variant": "dflash2",
                    "display_name": "genie+dflash2",
                    "dflash2": True,
                    "metrics": {
                        "eval_math500_passed": 3,
                        "eval_math500_graded": 3,
                        "eval_math500_completed": 3,
                        "eval_math500_canceled": 1,
                        "eval_math500_errors": 0,
                        "eval_math500_accuracy_pct": 100.0,
                        "eval_math500_duration_s": 1.0,
                        "eval_math500_repetition_collapse": 0,
                        "eval_math500_truncated_thinking": 0,
                        "eval_math500_cjk_drift": 0,
                        "eval_math500_empty_answer": 0,
                    },
                    "eval_items": {"math500": arm_b_items},
                }
                paired = compute_eval_paired_comparisons([arm_a, arm_b])
                self.assertEqual(len(paired), 1)
                # Shared graded IDs: p1 and p2 (p3 canceled in B, p4 canceled in A).
                self.assertEqual(paired[0]["shared_count"], 2)
                self.assertEqual(paired[0]["ref_passed"], 1)  # p1 True, p2 False
                self.assertEqual(paired[0]["arm_passed"], 2)  # p1 True, p2 True
                self.assertAlmostEqual(paired[0]["ref_acc_pct"], 50.0, places=2)
                self.assertAlmostEqual(paired[0]["arm_acc_pct"], 100.0, places=2)
                self.assertAlmostEqual(paired[0]["delta_pp"], 50.0, places=2)

                md = render_markdown(
                    "Cyber-Frost-35B (4-bit)",
                    {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                    [arm_a, arm_b],
                    (512,),
                    (4,),
                )
                self.assertIn("## Dataset Evaluation Results", md)
                self.assertIn("## Paired Intersection Accuracy", md)
                self.assertIn("math500", md)
                self.assertIn("+50.00", md)
        finally:
            server.shutdown()
            server.server_close()

    def test_humaneval_adversarial_sandbox_live_macos(self) -> None:
        from bench.eval_suite import grade_humaneval_item

        prompt = "def add_two(a: int, b: int) -> int:\n    \"\"\"Return a + b.\"\"\"\n"
        test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"

        # 1. Valid HumanEval candidate passes cleanly.
        valid_pred = "```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```"
        ok, detail = grade_humaneval_item(valid_pred, prompt=prompt, entry_point="add_two", test_code=test_code)
        self.assertTrue(ok, detail)

        # 2. Candidate reading HF_TOKEN when parent has HF_TOKEN=secret_test_token sees None.
        env_leak_pred = (
            "```python\n"
            "import os\n"
            "def add_two(a: int, b: int) -> int:\n"
            "    assert os.environ.get('HF_TOKEN') is None, 'leaked HF_TOKEN'\n"
            "    return a + b\n"
            "```"
        )
        with mock.patch.dict(os.environ, {"HF_TOKEN": "secret_test_token"}, clear=False):
            ok_env, detail_env = grade_humaneval_item(
                env_leak_pred, prompt=prompt, entry_point="add_two", test_code=test_code
            )
            self.assertTrue(ok_env, detail_env)

            # And asserting HF_TOKEN == secret_test_token MUST fail!
            env_expect_secret = (
                "```python\n"
                "import os\n"
                "def add_two(a: int, b: int) -> int:\n"
                "    assert os.environ.get('HF_TOKEN') == 'secret_test_token'\n"
                "    return a + b\n"
                "```"
            )
            ok_secret, _ = grade_humaneval_item(
                env_expect_secret, prompt=prompt, entry_point="add_two", test_code=test_code
            )
            self.assertFalse(ok_secret)

        # 3-4. OS-enforced filesystem and network isolation via macOS `/usr/bin/sandbox-exec`.
        # On non-macOS CI runners without `sandbox-exec`, env allowlist (#2) and process-group
        # orphan cleanup (#5) still run unconditionally.
        import sys

        if sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec"):
            # 3. Candidate trying to write a file outside tmpdir fails (denied by sandbox-exec on macOS).
            with tempfile.TemporaryDirectory() as outside_dir:
                outside_target = os.path.join(os.path.realpath(outside_dir), "pwned.txt")
                write_pred = (
                    "```python\n"
                    "def add_two(a: int, b: int) -> int:\n"
                    f"    with open({outside_target!r}, 'w') as f:\n"
                    "        f.write('owned')\n"
                    "    return a + b\n"
                    "```"
                )
                ok_write, _ = grade_humaneval_item(
                    write_pred, prompt=prompt, entry_point="add_two", test_code=test_code
                )
                self.assertFalse(ok_write)
                self.assertFalse(os.path.exists(outside_target))

            # 4. Candidate trying to open a TCP/UDP network socket fails.
            net_pred = (
                "```python\n"
                "import socket\n"
                "def add_two(a: int, b: int) -> int:\n"
                "    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
                "    s.sendto(b'hi', ('127.0.0.1', 9))\n"
                "    return a + b\n"
                "```"
            )
            ok_net, _ = grade_humaneval_item(
                net_pred, prompt=prompt, entry_point="add_two", test_code=test_code
            )
            self.assertFalse(ok_net)

        # 5. Candidate spawning a sleeping grandchild on timeout has entire process group killed (no orphan).
        import subprocess
        import uuid

        marker = f"genie_sandbox_orphan_{uuid.uuid4().hex}"
        fork_pred = (
            "```python\n"
            "import subprocess, sys, time\n"
            "def add_two(a: int, b: int) -> int:\n"
            f"    subprocess.Popen([sys.executable, '-I', '-B', '-S', '-c', 'import time; time.sleep(60) # {marker}'])\n"
            "    time.sleep(60)\n"
            "    return a + b\n"
            "```"
        )
        ok_timeout, detail_timeout = grade_humaneval_item(
            fork_pred,
            prompt=prompt,
            entry_point="add_two",
            test_code=test_code,
            timeout_s=0.5,
        )
        self.assertFalse(ok_timeout)
        self.assertIn("timeout", detail_timeout.lower())
        time.sleep(0.1)
        ps_out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
        self.assertNotIn(marker, ps_out, "orphan grandchild survived process-group kill")

        # 6. Hard RLIMIT_CPU cannot be raised back to RLIM_INFINITY by untrusted child code.
        rlimit_pred = (
            "```python\n"
            "import resource\n"
            "def add_two(a, b):\n"
            "    resource.setrlimit(resource.RLIMIT_CPU, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))\n"
            "    return a + b\n"
            "```"
        )
        ok_rl, _ = grade_humaneval_item(
            rlimit_pred,
            prompt=prompt,
            entry_point="add_two",
            test_code=test_code,
            timeout_s=5.0,
        )
        self.assertFalse(ok_rl, "hard RLIMIT_CPU should be irreversibly lowered")

        # 7. Stderr exfiltration scrubs hf_* tokens before returning.
        scrub_pred = (
            "```python\n"
            "def add_two(a, b):\n"
            "    raise RuntimeError('leak hf_AbCdEfGhIjKlMnOpQrStUvWxYz')\n"
            "```"
        )
        ok_scrub, detail_scrub = grade_humaneval_item(
            scrub_pred,
            prompt=prompt,
            entry_point="add_two",
            test_code=test_code,
            timeout_s=5.0,
        )
        self.assertFalse(ok_scrub)
        self.assertNotIn("hf_AbCdEfGhIjKlMnOpQrStUvWxYz", detail_scrub)
        self.assertIn("[REDACTED]", detail_scrub)

        # 8. Grader regressions: SecEval multi-letter 'and' / multiline / bold,
        # MATH-500 >=7-digit thousands commas & 3-digit tuples, paired delta_pp rounding.
        from bench.eval_suite import grade_math, grade_seceval
        from bench.report import compute_eval_paired_comparisons

        self.assertEqual(grade_seceval("Answer: A and C", "AC"), (True, "AC"))
        self.assertEqual(grade_seceval("Answer: B\nExplanation: because E is wrong", "B"), (True, "B"))
        self.assertEqual(grade_seceval("Answer: **B**", "B"), (True, "B"))
        self.assertEqual(grade_seceval(r"\boxed{\text{AC}}", "AC"), (True, "AC"))
        self.assertEqual(grade_math(r"\boxed{1,000,000}", "1000000")[0], True)
        self.assertEqual(grade_math(r"\boxed{(2,100)}", "(2, 100)")[0], True)

        rows_round = [
            {
                "engine": "genie",
                "variant": "baseline",
                "eval_items": {
                    "math500": [
                        {"item_id": "1", "status": "graded", "passed": True},
                        {"item_id": "2", "status": "graded", "passed": False},
                        {"item_id": "3", "status": "graded", "passed": False},
                    ]
                },
            },
            {
                "engine": "genie",
                "variant": "dflash2",
                "eval_items": {
                    "math500": [
                        {"item_id": "1", "status": "graded", "passed": True},
                        {"item_id": "2", "status": "graded", "passed": True},
                        {"item_id": "3", "status": "graded", "passed": False},
                    ]
                },
            },
        ]
        comps = compute_eval_paired_comparisons(rows_round)
        self.assertEqual(len(comps), 1)
        self.assertAlmostEqual(comps[0]["delta_pp"], 33.33, places=2)

        # 9. prepare_drafts skips engines with model_paths[engine] is None and detects <model>/dflash2/.
        with tempfile.TemporaryDirectory() as td:
            root_d = Path(td).resolve()
            paths_d = BenchPaths(home=root_d / "bench", repo_root=root_d)
            raw_cf = root_d / "Cyber-Frost-35B"
            (raw_cf / "dflash2").mkdir(parents=True)
            (raw_cf / "dflash2" / "config.json").write_text("{}", encoding="utf-8")
            (raw_cf / "dflash2" / "model.safetensors").write_bytes(b"DF2")
            cf_spec = MODEL_CATALOG["cyber-frost-35b"]
            cfg_d = BenchConfig(
                paths=paths_d,
                model=cf_spec,
                engines=("genie", "splash"),
                speculative_mode="both",
            )
            with mock.patch("bench.models._run", side_effect=AssertionError("should not download")):
                drafts = prepare_drafts(
                    cfg_d,
                    model=cf_spec,
                    model_paths={"genie": raw_cf, "splash": None},
                )
            self.assertEqual(drafts["genie"], raw_cf / "dflash2")
            self.assertIsNone(drafts["splash"])

    def test_benchmark_engine_eval_suites_e2e_and_cyber_frost_dry_run(self) -> None:
        class _MultiSuiteEvalHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = req["messages"][0]["content"]
                if "Warmup:" in prompt:
                    reply = "OK"
                elif "cybersecurity" in prompt:
                    reply = "Answer: B"
                elif "AIME" in prompt:
                    reply = r"\boxed{25}"
                elif "Complete the following Python function" in prompt:
                    reply = "```python\ndef mul(a, b):\n    return a * b\n```"
                else:
                    reply = r"\boxed{\frac{14}{3}}"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev = {"choices": [{"delta": {"content": reply}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MultiSuiteEvalHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        class _FakeProc:
            pid = 34567

            def poll(self) -> None:
                return None

            def send_signal(self, sig: int) -> None:
                return None

            def wait(self, timeout: float | None = None) -> int:
                return 0

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                paths = BenchPaths(home=root / "bench", repo_root=root)
                ds_dir = root / "datasets"
                ds_dir.mkdir()
                (ds_dir / "seceval.json").write_text(
                    json.dumps([
                        {"id": "s1", "question": "Q1", "choices": ["A: no", "B: yes"], "answer": "B"},
                        {"id": "s_empty", "question": "Skip me", "choices": ["A: x"], "answer": ""},
                    ]),
                    encoding="utf-8",
                )
                (ds_dir / "humaneval.jsonl").write_text(
                    json.dumps({
                        "task_id": "HumanEval/0",
                        "prompt": "def mul(a: int, b: int) -> int:\n    pass\n",
                        "entry_point": "mul",
                        "test": "def check(candidate):\n    assert candidate(3, 4) == 12\n",
                    }) + "\n",
                    encoding="utf-8",
                )
                (ds_dir / "math500.jsonl").write_text(
                    json.dumps({"unique_id": "m1", "problem": "14/3", "answer": r"\frac{14}{3}"}) + "\n",
                    encoding="utf-8",
                )
                (ds_dir / "aime2024.jsonl").write_text(
                    json.dumps({"id": "a1", "problem": "Find 25", "answer": "025"}) + "\n",
                    encoding="utf-8",
                )

                cf = MODEL_CATALOG["cyber-frost-35b"]
                genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "abc", "0.1")
                cfg = parse_config([
                    "--home",
                    str(paths.home),
                    "--model",
                    "cyber-frost-35b",
                    "--engines",
                    "genie",
                    "--suites",
                    "seceval,humaneval,math500,aime2024",
                    "--eval-reasoning-effort",
                    "xhigh",
                    "--eval-dataset-dir",
                    str(ds_dir),
                ])

                import subprocess as real_subprocess
                orig_popen = real_subprocess.Popen

                def _selective_popen(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and len(cmd) >= 2 and cmd[1] == "serve":
                        return _FakeProc()
                    return orig_popen(cmd, *args, **kwargs)

                with (
                    mock.patch("bench.runner.free_loopback_port", return_value=port),
                    mock.patch("bench.runner.subprocess.Popen", side_effect=_selective_popen),
                    mock.patch("bench.runner.wait_server_ready", return_value="cyber-frost"),
                    mock.patch("bench.runner.sample_rss_kib", return_value=2048),
                ):
                    row = benchmark_engine(genie_eng, root / "cf-model", cfg, root / "logs", model=cf)

                self.assertEqual(row["status"], "ok")
                m = row["metrics"]
                for s in ("seceval", "humaneval", "math500", "aime2024"):
                    self.assertEqual(m[f"eval_{s}_passed"], 1, f"{s} should pass")
                    self.assertEqual(m[f"eval_{s}_graded"], 1)
                    self.assertAlmostEqual(m[f"eval_{s}_accuracy_pct"], 100.0)

                md_path, json_path = write_outputs(
                    root / "out",
                    cf.display_name,
                    {"chip": "Apple M5 Max"},
                    [row],
                    cfg.prefill_lengths,
                    cfg.concurrencies,
                    models=[cf],
                )
                self.assertIn("## Dataset Evaluation Results", md_path.read_text(encoding="utf-8"))
                parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
                self.assertIn("eval_paired_comparisons", parsed_json)

                # Dry-run CLI with cyber-frost-35b + bundled speculator works across default engines.
                ckpt = root / "cf-ckpt"
                (ckpt / "speculator").mkdir(parents=True)
                (ckpt / "config.json").write_text("{}", encoding="utf-8")
                (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
                (ckpt / "model.safetensors").write_bytes(b"CF")
                (ckpt / "speculator" / "config.json").write_text("{}", encoding="utf-8")
                (ckpt / "speculator" / "model.safetensors").write_bytes(b"DF2")
                with mock.patch("sys.stdout", new=io.StringIO()):
                    rc = bench_main([
                        "--home",
                        str(paths.home),
                        "--model",
                        "cyber-frost-35b",
                        "--engines",
                        "genie,llama.cpp",
                        "--model-dir",
                        f"genie={ckpt}",
                        "--suites",
                        "seceval,math500",
                        "--eval-reasoning-effort",
                        "xhigh",
                        "--dry-run",
                    ])
                    self.assertEqual(rc, 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_eval_paired_comparisons_grouped_per_model_and_http_exception_cleanup(self) -> None:
        from bench.eval_suite import _send_eval_request
        from bench.report import compute_eval_paired_comparisons

        rows = [
            {
                "model": "model-a",
                "engine": "genie",
                "variant": "baseline",
                "eval_items": {
                    "math500": [
                        {"item_id": "1", "status": "graded", "passed": True},
                        {"item_id": "2", "status": "graded", "passed": False},
                    ]
                },
            },
            {
                "model": "model-a",
                "engine": "genie",
                "display_name": "genie+dflash2",
                "variant": "dflash2",
                "eval_items": {
                    "math500": [
                        {"item_id": "1", "status": "graded", "passed": True},
                        {"item_id": "2", "status": "graded", "passed": True},
                    ]
                },
            },
            {
                "model": "model-b",
                "engine": "genie",
                "variant": "baseline",
                "eval_items": {
                    "math500": [
                        {"item_id": "1", "status": "graded", "passed": False},
                        {"item_id": "2", "status": "graded", "passed": False},
                    ]
                },
            },
            {
                "model": "model-b",
                "engine": "omlx",
                "variant": "baseline",
                "eval_items": {
                    "math500": [
                        {"item_id": "1", "status": "graded", "passed": True},
                        {"item_id": "2", "status": "graded", "passed": False},
                    ]
                },
            },
        ]
        comps = compute_eval_paired_comparisons(rows)
        self.assertEqual(len(comps), 2)
        self.assertEqual(comps[0]["ref_label"], "model-a:genie")
        self.assertEqual(comps[0]["arm_label"], "model-a:genie+dflash2")
        self.assertAlmostEqual(comps[0]["delta_pp"], 50.0, places=2)
        self.assertEqual(comps[1]["ref_label"], "model-b:genie")
        self.assertEqual(comps[1]["arm_label"], "model-b:omlx")
        self.assertAlmostEqual(comps[1]["delta_pp"], 50.0, places=2)

        # BadStatusLine / CannotSendRequest must clean up active_conns and close conn.
        import http.client
        import threading

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            cfg = BenchConfig(paths=BenchPaths(home=root, repo_root=root), model=MODEL_CATALOG["qwen3.8-27b"])
            for exc_factory in (
                lambda: http.client.BadStatusLine("HTTP/1.1 bad"),
                lambda: http.client.CannotSendRequest("Request-sent"),
            ):
                fake_conn = mock.MagicMock()
                fake_conn.getresponse.side_effect = exc_factory()
                active_conns: set = set()
                conns_lock = threading.Lock()
                cancel_event = threading.Event()
                with mock.patch("http.client.HTTPConnection", return_value=fake_conn):
                    with self.assertRaises(http.client.HTTPException):
                        _send_eval_request(
                            port=12345,
                            model_id="test",
                            prompt="1+1",
                            config=cfg,
                            include_usage=False,
                            cache_salt=None,
                            active_conns=active_conns,
                            conns_lock=conns_lock,
                            cancel_event=cancel_event,
                        )
                self.assertEqual(active_conns, set())
                fake_conn.close.assert_called_once()

    def test_swift_qwen4_35b_a3b_catalog_variants_and_dry_run(self) -> None:
        from bench.config import resolve_bench_profile

        swift = MODEL_CATALOG["swift-qwen4-35b-a3b"]
        self.assertEqual(swift.key, "swift-qwen4-35b-a3b")
        self.assertEqual(swift.display_name, "Swift-Qwen4-35B-A3B (4-bit)")
        self.assertEqual(swift.gguf_repo, "ukisai/Swift-Qwen4-35B-A3B-GGUF")
        self.assertEqual(swift.gguf_file, "")
        self.assertEqual(swift.mlx_repo, "gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic")
        self.assertEqual(swift.base_repo, "ukisai/Swift-Qwen4-35B-A3B")
        self.assertEqual(swift.dflash2_bf16_repo, "RadixArk/Qwen4-35B-A3B-Dflash2")
        self.assertEqual(swift.bundled_speculator_subdir, "speculator")
        self.assertTrue(swift.has_gdn_cached_state)
        self.assertTrue(swift.kapitsa_uses_mtp)
        self.assertEqual(
            swift.resolve_mlx_repo("4bit-dynamic"),
            "gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic",
        )
        self.assertEqual(
            swift.resolve_mlx_repo("5bit-dynamic"),
            "gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic",
        )
        self.assertEqual(
            swift.resolve_mlx_repo("8bit-dynamic"),
            "gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic",
        )
        self.assertEqual(
            swift.unsupported_engines,
            MODEL_CATALOG["qwen4-35b-a3b"].unsupported_engines,
        )

        prof = resolve_bench_profile("splash", ("swift-qwen4-35b-a3b",), ("agentx",))
        self.assertEqual(prof["genie_cached_state_format"], "int8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            ckpt = root / "Swift-Qwen4-35B-A3B-MLX-4bit-dynamic"
            (ckpt / "speculator").mkdir(parents=True)
            (ckpt / "config.json").write_text("{}", encoding="utf-8")
            (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
            (ckpt / "model.safetensors").write_bytes(b"SW")
            (ckpt / "speculator" / "config.json").write_text("{}", encoding="utf-8")
            (ckpt / "speculator" / "model.safetensors").write_bytes(b"DF2")

            with mock.patch("sys.stdout", new=io.StringIO()):
                rc = bench_main([
                    "--home",
                    str(paths.home),
                    "--model",
                    "swift-qwen4-35b-a3b",
                    "--engines",
                    "genie,kapitsa",
                    "--model-dir",
                    f"genie={ckpt}",
                    "--model-dir",
                    f"kapitsa={ckpt}",
                    "--suites",
                    "humaneval,math500",
                    "--eval-reasoning-effort",
                    "xhigh",
                    "--dry-run",
                ])
                self.assertEqual(rc, 0)

    def test_eval_suite_token_and_latency_usage_and_fallbacks(self) -> None:
        from bench.eval_suite import run_eval_suite

        recorded_reqs: list[dict] = []

        class _TokenUsageHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_reqs.append(req)
                prompt = req["messages"][0]["content"]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                if "CASE_USAGE_DETAILS" in prompt:
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "step1 "}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": r"\boxed{1}"}, "finish_reason": "stop"}]},
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 20,
                                "completion_tokens": 100,
                                "completion_tokens_details": {"reasoning_tokens": 70},
                            },
                        },
                    ]
                elif "CASE_USAGE_TOPLEVEL" in prompt:
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "think"}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": r"\boxed{2}"}, "finish_reason": "stop"}]},
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 15,
                                "completion_tokens": 60,
                                "reasoning_tokens": 40,
                            },
                        },
                    ]
                elif "CASE_NO_USAGE" in prompt:
                    # Server omits usage -> must NOT substitute SSE chunk counts for tokens.
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "a"}, "finish_reason": None}]},
                        {"choices": [{"delta": {"reasoning_content": "b"}, "finish_reason": None}]},
                        {"choices": [{"delta": {"reasoning_content": ""}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": r"\boxed{3}"}, "finish_reason": "stop"}]},
                    ]
                elif "CASE_CHUNKS_WITH_USAGE" in prompt:
                    # Server emits usage.completion_tokens without reasoning_tokens while streaming
                    # multi-token reasoning_content chunks -> proportional split (NOT chunk count).
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "1234567890"}, "finish_reason": None}]},
                        {"choices": [{"delta": {"content": r"\boxed{5}1"}, "finish_reason": "stop"}]},
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 12,
                                "completion_tokens": 40,
                            },
                        },
                    ]
                else:
                    # CASE_INLINE_THINK: usage.completion_tokens present without reasoning_tokens,
                    # inline <think>...</think> with 0 reasoning_content chunks -> proportional estimate.
                    events = [
                        {
                            "choices": [
                                {
                                    "delta": {"content": "<think>1234567890</think>\\boxed{4}1"},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 20,
                            },
                        },
                    ]

                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _TokenUsageHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = BenchPaths(home=root / "bench", repo_root=root)
                ds_dir = root / "ds"
                ds_dir.mkdir()
                items = [
                    {"unique_id": "u1", "problem": "CASE_USAGE_DETAILS", "answer": "1"},
                    {"unique_id": "u2", "problem": "CASE_USAGE_TOPLEVEL", "answer": "2"},
                    {"unique_id": "u3", "problem": "CASE_NO_USAGE", "answer": "3"},
                    {"unique_id": "u4", "problem": "CASE_INLINE_THINK", "answer": "4"},
                    {"unique_id": "u5", "problem": "CASE_CHUNKS_WITH_USAGE", "answer": "5"},
                ]
                (ds_dir / "math500.jsonl").write_text(
                    "\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8"
                )
                cfg = parse_config([
                    "--home",
                    str(paths.home),
                    "--suites",
                    "math500",
                    "--eval-concurrency",
                    "2",
                    "--eval-dataset-dir",
                    str(ds_dir),
                ])

                metrics, records = run_eval_suite(
                    port=port,
                    model_id="mock-model",
                    suite="math500",
                    config=cfg,
                )

                # Default include_usage=True sends stream_options.include_usage=True.
                self.assertEqual(len(recorded_reqs), 5)
                self.assertTrue(
                    all(r.get("stream_options") == {"include_usage": True} for r in recorded_reqs)
                )

                by_id = {r["item_id"]: r for r in records}
                self.assertEqual(by_id["u1"]["prompt_tokens"], 20)
                self.assertEqual(by_id["u1"]["completion_tokens"], 100)
                self.assertEqual(by_id["u1"]["reasoning_tokens"], 70)
                self.assertEqual(by_id["u1"]["token_count_source"], "usage")
                self.assertEqual(by_id["u1"]["reasoning_token_source"], "usage")
                self.assertEqual(by_id["u1"]["reasoning_chars"], len("step1"))
                self.assertEqual(by_id["u1"]["answer_chars"], len(r"\boxed{1}"))
                self.assertGreaterEqual(by_id["u1"]["latency_s"], 0.0)

                self.assertEqual(by_id["u2"]["prompt_tokens"], 15)
                self.assertEqual(by_id["u2"]["completion_tokens"], 60)
                self.assertEqual(by_id["u2"]["reasoning_tokens"], 40)

                # u3 omitted usage: tokens must remain None rather than mixing SSE chunk counts.
                self.assertIsNone(by_id["u3"]["prompt_tokens"])
                self.assertIsNone(by_id["u3"]["completion_tokens"])
                self.assertIsNone(by_id["u3"]["reasoning_tokens"])
                self.assertEqual(by_id["u3"]["token_count_source"], "unavailable")
                self.assertEqual(by_id["u3"]["reasoning_token_source"], "unavailable")

                # u4: reasoning="1234567890" (len 10), answer="\\boxed{4}1" (len 10) -> 20 * 10 / 20 = 10.
                self.assertEqual(by_id["u4"]["prompt_tokens"], 10)
                self.assertEqual(by_id["u4"]["completion_tokens"], 20)
                self.assertEqual(by_id["u4"]["reasoning_tokens"], 10)
                self.assertEqual(by_id["u4"]["reasoning_token_source"], "estimated")
                self.assertEqual(by_id["u4"]["reasoning_chars"], 10)
                self.assertEqual(by_id["u4"]["answer_chars"], 10)

                # u5: 1 reasoning chunk of 10 chars + 1 content chunk of 10 chars, usage=40 -> 20 (NOT 1).
                self.assertEqual(by_id["u5"]["completion_tokens"], 40)
                self.assertEqual(by_id["u5"]["reasoning_tokens"], 20)
                self.assertEqual(by_id["u5"]["reasoning_token_source"], "estimated")

                # Usage-backed completion tokens: [20, 40, 60, 100] -> mean=55.0, median=50.0.
                self.assertAlmostEqual(metrics["eval_math500_mean_completion_tokens"], 55.0, places=2)
                self.assertAlmostEqual(metrics["eval_math500_median_completion_tokens"], 50.0, places=2)
                # Usage/estimated reasoning tokens: [10, 20, 40, 70] -> mean=35.0, median=30.0.
                self.assertAlmostEqual(metrics["eval_math500_mean_reasoning_tokens"], 35.0, places=2)
                self.assertAlmostEqual(metrics["eval_math500_median_reasoning_tokens"], 30.0, places=2)
                self.assertIn("eval_math500_mean_latency_s", metrics)
                self.assertIn("eval_math500_median_latency_s", metrics)
                # Mixed usage coverage omits aggregate tok/s to avoid dividing partial tokens by full wall_s.
                self.assertNotIn("eval_math500_agg_tok_s", metrics)
                self.assertIn("eval_math500_mean_tok_s", metrics)
                self.assertIn("eval_math500_median_tok_s", metrics)

                # All-usage suite emits aggregate tok/s alongside per-item tok/s.
                ds_usage = root / "ds_usage"
                ds_usage.mkdir()
                (ds_usage / "math500.jsonl").write_text(
                    json.dumps({"unique_id": "u1", "problem": "CASE_USAGE_DETAILS", "answer": "1"}) + "\n",
                    encoding="utf-8",
                )
                cfg_usage = parse_config([
                    "--home",
                    str(paths.home),
                    "--suites",
                    "math500",
                    "--eval-dataset-dir",
                    str(ds_usage),
                ])
                usage_metrics, _ = run_eval_suite(
                    port=port,
                    model_id="mock-model",
                    suite="math500",
                    config=cfg_usage,
                )
                self.assertIn("eval_math500_agg_tok_s", usage_metrics)

                # All-no-usage suite omits token and tok/s metrics cleanly instead of substituting chunks.
                ds_no_usage = root / "ds_no_usage"
                ds_no_usage.mkdir()
                (ds_no_usage / "math500.jsonl").write_text(
                    json.dumps({"unique_id": "u3", "problem": "CASE_NO_USAGE", "answer": "3"}) + "\n",
                    encoding="utf-8",
                )
                cfg_no_usage = parse_config([
                    "--home",
                    str(paths.home),
                    "--suites",
                    "math500",
                    "--eval-dataset-dir",
                    str(ds_no_usage),
                ])
                no_usage_metrics, _ = run_eval_suite(
                    port=port,
                    model_id="mock-model",
                    suite="math500",
                    config=cfg_no_usage,
                )
                self.assertNotIn("eval_math500_mean_completion_tokens", no_usage_metrics)
                self.assertNotIn("eval_math500_mean_reasoning_tokens", no_usage_metrics)
                self.assertNotIn("eval_math500_agg_tok_s", no_usage_metrics)
                self.assertNotIn("eval_math500_mean_tok_s", no_usage_metrics)
                self.assertIn("eval_math500_mean_latency_s", no_usage_metrics)

                # Zero graded items safely emits 0.0 aggregates without StatisticsError.
                ds_empty = root / "ds_empty"
                ds_empty.mkdir()
                (ds_empty / "math500.jsonl").write_text("", encoding="utf-8")
                cfg_empty = parse_config([
                    "--home",
                    str(paths.home),
                    "--suites",
                    "math500",
                    "--eval-dataset-dir",
                    str(ds_empty),
                ])
                empty_metrics, empty_records = run_eval_suite(
                    port=port,
                    model_id="mock-model",
                    suite="math500",
                    config=cfg_empty,
                )
                self.assertEqual(empty_records, [])
                self.assertEqual(empty_metrics["eval_math500_mean_completion_tokens"], 0.0)
                self.assertEqual(empty_metrics["eval_math500_median_completion_tokens"], 0.0)
                self.assertEqual(empty_metrics["eval_math500_agg_tok_s"], 0.0)
                self.assertEqual(empty_metrics["eval_math500_mean_tok_s"], 0.0)
                self.assertEqual(empty_metrics["eval_math500_mean_reasoning_tokens"], 0.0)
                self.assertEqual(empty_metrics["eval_math500_median_reasoning_tokens"], 0.0)
                self.assertEqual(empty_metrics["eval_math500_mean_latency_s"], 0.0)
                self.assertEqual(empty_metrics["eval_math500_median_latency_s"], 0.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_eval_request_latency_excludes_retry_backoff(self) -> None:
        from bench.eval_suite import _send_eval_request_with_meta

        clock = [100.0]
        attempts = [0]

        class _FakeResponse:
            status = 200

            def getheader(self, name: str, default: str | None = None) -> str | None:
                return "application/json" if name.lower() == "content-type" else default

            def read(self) -> bytes:
                # Simulate 0.25s request processing on the winning attempt.
                clock[0] += 0.25
                return json.dumps({
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 10},
                }).encode("utf-8")

        class _FakeConn:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.sock = None

            def connect(self) -> None:
                attempts[0] += 1
                if attempts[0] < 3:
                    clock[0] += 1.0
                    raise ConnectionRefusedError("transient startup error")

            def request(self, *args: object, **kwargs: object) -> None:
                pass

            def getresponse(self) -> _FakeResponse:
                return _FakeResponse()

            def close(self) -> None:
                pass

        def _fake_sleep(secs: float) -> None:
            clock[0] += secs

        with tempfile.TemporaryDirectory() as tmp:
            cfg = parse_config(["--home", str(Path(tmp) / "bench"), "--suites", "math500"])
            with (
                mock.patch("http.client.HTTPConnection", _FakeConn),
                mock.patch("bench.eval_suite.time.monotonic", side_effect=lambda: clock[0]),
                mock.patch("bench.eval_suite.time.sleep", side_effect=_fake_sleep),
            ):
                meta = _send_eval_request_with_meta(
                    port=12345,
                    model_id="mock",
                    prompt="hi",
                    config=cfg,
                    include_usage=True,
                    cache_salt=None,
                    active_conns=set(),
                    conns_lock=threading.Lock(),
                    cancel_event=threading.Event(),
                )
        self.assertEqual(attempts[0], 3)
        self.assertAlmostEqual(meta.latency_s, 0.25, places=3)

    def test_eval_cross_model_paired_comparisons_and_reporting(self) -> None:
        from bench.report import (
            compute_eval_cross_model_paired_comparisons,
            compute_eval_paired_comparisons,
            render_multi_model_markdown,
        )

        # Put swift BEFORE qwen4 to verify qwen4-35b-a3b is still chosen as reference.
        swift_row = {
            "model": "swift-qwen4-35b-a3b",
            "model_display_name": "Swift-Qwen4-35B-A3B (4-bit)",
            "engine": "genie",
            "variant": "baseline",
            "display_name": "genie",
            "metrics": {
                "eval_math500_passed": 3,
                "eval_math500_graded": 3,
                "eval_math500_completed": 3,
                "eval_math500_canceled": 0,
                "eval_math500_errors": 0,
                "eval_math500_accuracy_pct": 100.0,
                "eval_math500_duration_s": 6.0,
                "eval_math500_mean_completion_tokens": 500.0,
                "eval_math500_median_completion_tokens": 500.0,
                "eval_math500_mean_reasoning_tokens": 300.0,
                "eval_math500_median_reasoning_tokens": 300.0,
                "eval_math500_mean_latency_s": 2.0,
                "eval_math500_median_latency_s": 2.0,
                "eval_math500_repetition_collapse": 0,
                "eval_math500_truncated_thinking": 0,
                "eval_math500_cjk_drift": 0,
                "eval_math500_empty_answer": 0,
            },
            "eval_items": {
                "math500": [
                    {"item_id": "m1", "status": "graded", "passed": True, "completion_tokens": 400, "reasoning_tokens": 200, "latency_s": 1.5},
                    {"item_id": "m2", "status": "graded", "passed": True, "completion_tokens": 600, "reasoning_tokens": 400, "latency_s": 2.5},
                    {"item_id": "m3", "status": "graded", "passed": True, "completion_tokens": 500, "reasoning_tokens": 300, "latency_s": 2.0},
                ]
            },
        }
        qwen4_row = {
            "model": "qwen4-35b-a3b",
            "model_display_name": "Qwen4-35B-A3B (4-bit)",
            "engine": "genie",
            "variant": "baseline",
            "display_name": "genie",
            "metrics": {
                "eval_math500_passed": 1,
                "eval_math500_graded": 2,
                "eval_math500_completed": 2,
                "eval_math500_canceled": 1,
                "eval_math500_errors": 0,
                "eval_math500_accuracy_pct": 50.0,
                "eval_math500_duration_s": 8.0,
                "eval_math500_mean_completion_tokens": 1000.0,
                "eval_math500_median_completion_tokens": 1000.0,
                "eval_math500_mean_reasoning_tokens": 600.0,
                "eval_math500_median_reasoning_tokens": 600.0,
                "eval_math500_mean_latency_s": 4.0,
                "eval_math500_median_latency_s": 4.0,
                "eval_math500_repetition_collapse": 0,
                "eval_math500_truncated_thinking": 0,
                "eval_math500_cjk_drift": 0,
                "eval_math500_empty_answer": 0,
            },
            "eval_items": {
                "math500": [
                    {"item_id": "m1", "status": "graded", "passed": True, "completion_tokens": 800, "reasoning_tokens": 400, "latency_s": 3.0},
                    {"item_id": "m2", "status": "graded", "passed": False, "completion_tokens": 1200, "reasoning_tokens": 800, "latency_s": 5.0},
                    {"item_id": "m3", "status": "canceled_at_deadline", "passed": False},
                ]
            },
        }

        # Existing per-model comparison remains empty (1 arm per model).
        self.assertEqual(compute_eval_paired_comparisons([swift_row, qwen4_row]), [])

        # Cross-model comparison pairs on exact graded intersection {m1, m2} with qwen4 as ref.
        cross = compute_eval_cross_model_paired_comparisons([swift_row, qwen4_row])
        self.assertEqual(len(cross), 1)
        c = cross[0]
        self.assertEqual(c["suite"], "math500")
        self.assertEqual(c["engine"], "genie")
        self.assertEqual(c["variant"], "baseline")
        self.assertEqual(c["ref_model"], "qwen4-35b-a3b")
        self.assertEqual(c["arm_model"], "swift-qwen4-35b-a3b")
        self.assertEqual(c["shared_count"], 2)
        self.assertAlmostEqual(c["delta_pp"], 50.0, places=2)
        # Completion tokens: ref [800, 1200] (mean=1000, med=1000) vs arm [400, 600] (mean=500, med=500) -> -50.0%
        self.assertAlmostEqual(c["mean_completion_token_delta_pct"], -50.0, places=2)
        self.assertAlmostEqual(c["median_completion_token_delta_pct"], -50.0, places=2)
        # Reasoning tokens: ref [400, 800] (mean=600, med=600) vs arm [200, 400] (mean=300, med=300) -> -50.0%
        self.assertAlmostEqual(c["mean_reasoning_token_delta_pct"], -50.0, places=2)
        self.assertAlmostEqual(c["median_reasoning_token_delta_pct"], -50.0, places=2)
        # Latency: ref [3.0, 5.0] (mean=4.0, med=4.0) vs arm [1.5, 2.5] (mean=2.0, med=2.0) -> 2.0x speedup
        self.assertAlmostEqual(c["latency_speedup_x"], 2.0, places=2)
        self.assertAlmostEqual(c["median_latency_speedup_x"], 2.0, places=2)

        # Without qwen4-35b-a3b present, first model in results order is chosen as reference.
        first_ref = compute_eval_cross_model_paired_comparisons([
            {**swift_row, "model": "model-alpha"},
            {**qwen4_row, "model": "model-beta"},
        ])
        self.assertEqual(len(first_ref), 1)
        self.assertEqual(first_ref[0]["ref_model"], "model-alpha")
        self.assertEqual(first_ref[0]["arm_model"], "model-beta")

        # Per-model enrichment when two arms of same model carry token/latency fields.
        swift_spec_row = {
            **swift_row,
            "variant": "dflash2",
            "display_name": "genie+dflash2",
            "eval_items": {
                "math500": [
                    {"item_id": "m1", "status": "graded", "passed": True, "completion_tokens": 400, "reasoning_tokens": 200, "latency_s": 0.75},
                    {"item_id": "m2", "status": "graded", "passed": True, "completion_tokens": 600, "reasoning_tokens": 400, "latency_s": 1.25},
                ]
            },
        }
        per_model = compute_eval_paired_comparisons([swift_row, swift_spec_row])
        self.assertEqual(len(per_model), 1)
        self.assertAlmostEqual(per_model[0]["latency_speedup_x"], 2.0, places=2)
        self.assertAlmostEqual(per_model[0]["mean_completion_token_delta_pct"], 0.0, places=2)

        models = (MODEL_CATALOG["swift-qwen4-35b-a3b"], MODEL_CATALOG["qwen4-35b-a3b"])
        md = render_multi_model_markdown(
            models,
            {"chip": "Apple M2 Ultra", "memory_gib": 192, "os": "macOS"},
            [swift_row, qwen4_row],
            (512,),
            (4,),
        )
        self.assertIn("## Cross-Model Paired Evaluation Comparison", md)
        self.assertIn("`qwen4-35b-a3b`", md)
        self.assertIn("`swift-qwen4-35b-a3b`", md)
        self.assertIn("-50.0% / -50.0%", md)
        self.assertIn("2.00× / 2.00×", md)
        self.assertIn("Comp Tok (Mean/Med)", md)
        self.assertIn("Lat (Mean/Med)", md)

        with tempfile.TemporaryDirectory() as tmp:
            md_path, json_path = write_outputs(
                Path(tmp) / "out",
                "multi-model",
                {"chip": "Apple M2 Ultra"},
                [swift_row, qwen4_row],
                (512,),
                (4,),
                models=models,
            )
            self.assertIn("## Cross-Model Paired Evaluation Comparison", md_path.read_text(encoding="utf-8"))
            js = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(js["eval_cross_model_paired_comparisons"]), 1)
            self.assertEqual(js["eval_cross_model_paired_comparisons"][0]["ref_model"], "qwen4-35b-a3b")

    def test_rusage_info_v4_layout_and_memory_tracker_lifecycle(self) -> None:
        import ctypes
        import sys
        from bench.runner import (
            MemoryTracker,
            ProcessFootprint,
            _RUsageInfoV4,
            sample_pid_footprint,
        )

        # 1. Exact Darwin struct layout (296 bytes) and live self-PID query on macOS.
        self.assertEqual(ctypes.sizeof(_RUsageInfoV4), 296)
        self.assertEqual(_RUsageInfoV4.ri_wired_size.offset, 56)
        self.assertEqual(_RUsageInfoV4.ri_resident_size.offset, 64)
        self.assertEqual(_RUsageInfoV4.ri_phys_footprint.offset, 72)
        self.assertEqual(_RUsageInfoV4.ri_lifetime_max_phys_footprint.offset, 240)
        self.assertEqual(_RUsageInfoV4.ri_interval_max_phys_footprint.offset, 280)
        if sys.platform == "darwin":
            self_fp = sample_pid_footprint(os.getpid())
            self.assertIsNotNone(self_fp)
            assert self_fp is not None
            self.assertGreater(self_fp.phys_footprint_bytes, 0)
            self.assertGreaterEqual(
                self_fp.max_lifetime_phys_footprint_bytes, self_fp.phys_footprint_bytes
            )
            self.assertIsNone(sample_pid_footprint(0))

        GIB = 1024 ** 3

        # 2. Load peak capture before reset + multi-child + exited-descendant watermark retention.
        step = {"phase": 0}
        reset_calls: list[int] = []

        def discover(_root: int) -> tuple[list[int], int]:
            if step["phase"] == 0:
                return ([100, 101], 12 * 1024 * 1024)  # 12 GiB RSS at load
            if step["phase"] == 1:
                return ([100, 101], 16 * 1024 * 1024)  # 16 GiB RSS during suite 1 (worker alive)
            # Phase 2: worker 101 exited mid-suite!
            return ([100], 10 * 1024 * 1024)

        def query(pid: int) -> ProcessFootprint | None:
            if step["phase"] == 0:
                # Load spike: parent 2 GiB (lifetime 4 GiB), worker 6 GiB (lifetime 10 GiB) -> load_peak = 14 GiB.
                if pid == 100:
                    return ProcessFootprint(2 * GIB, 4 * GIB, 4 * GIB, 3 * GIB, 0)
                if pid == 101:
                    return ProcessFootprint(6 * GIB, 10 * GIB, 10 * GIB, 6 * GIB, 0)
            elif step["phase"] == 1:
                # Suite 1: parent spikes to 3 GiB, worker spikes to 15 GiB -> conservative sum = 18 GiB.
                if pid == 100:
                    return ProcessFootprint(2 * GIB, 4 * GIB, 3 * GIB, 3 * GIB, 0)
                if pid == 101:
                    return ProcessFootprint(12 * GIB, 15 * GIB, 15 * GIB, 12 * GIB, 0)
            else:
                # Worker 101 exited; parent steady at 2 GiB (interval 2 GiB).
                if pid == 100:
                    return ProcessFootprint(2 * GIB, 4 * GIB, 2 * GIB, 3 * GIB, 0)
            return None

        def reset_ok(pid: int) -> bool:
            reset_calls.append(pid)
            return True

        tracker = MemoryTracker(
            100,
            query_footprint_fn=query,
            reset_interval_fn=reset_ok,
            discover_tree_fn=discover,
            interval_reset_available=True,
        )
        load_gib = tracker.capture_load_peak_and_reset()
        self.assertEqual(load_gib, 14.0)
        self.assertTrue(tracker.interval_reset_supported)
        self.assertEqual(reset_calls, [100, 101])

        step["phase"] = 1
        tracker.poll()
        step["phase"] = 2
        # Worker 101 exited before suite end; its 15 GiB interval watermark must be retained.
        self.assertEqual(tracker.current_suite_peak_phys_footprint_gib(), 18.0)
        # Overall peak = max(load=14.0, steady=18.0) = 18.0 GiB.
        self.assertEqual(tracker.overall_peak_phys_footprint_gib(), 18.0)
        self.assertEqual(tracker.load_peak_phys_footprint_gib(), 14.0)
        self.assertEqual(tracker.peak_rss_kib, 16 * 1024 * 1024)

        # 3. SPI failure fallback: reset returns False -> degrades to pure polling peak.
        spi_tracker = MemoryTracker(
            200,
            query_footprint_fn=lambda _pid: ProcessFootprint(5 * GIB, 20 * GIB, 20 * GIB, 6 * GIB, 0),
            reset_interval_fn=lambda _pid: False,
            discover_tree_fn=lambda _root: ([200], 6 * 1024 * 1024),
            interval_reset_available=True,
        )
        self.assertEqual(spi_tracker.capture_load_peak_and_reset(), 20.0)
        self.assertFalse(spi_tracker.interval_reset_supported)
        spi_tracker.begin_sub_suite()
        # With interval reset unsupported, current suite peak uses polled live footprint (5 GiB),
        # not stale un-reset interval max (20 GiB).
        self.assertEqual(spi_tracker.current_suite_peak_phys_footprint_gib(), 5.0)
        self.assertEqual(spi_tracker.overall_peak_phys_footprint_gib(), 20.0)

        # 4. Non-Darwin / unavailable RUSAGE_INFO_V4 fallback -> None footprint, RSS still intact.
        non_darwin = MemoryTracker(
            300,
            query_footprint_fn=lambda _pid: None,
            discover_tree_fn=lambda _root: ([300], 8 * 1024 * 1024),
            interval_reset_available=False,
        )
        self.assertIsNone(non_darwin.capture_load_peak_and_reset())
        self.assertEqual(non_darwin.poll(), 8 * 1024 * 1024)
        self.assertIsNone(non_darwin.overall_peak_phys_footprint_gib())
        self.assertEqual(non_darwin.peak_rss_kib, 8 * 1024 * 1024)

    def test_report_renders_dual_metric_peak_footprint_and_rss_across_tables(self) -> None:
        from bench.report import (
            _render_asr_perf_table,
            _render_model_table,
            _render_multiturn_table,
            _render_systemone_perf_table,
            _render_vision_table,
        )

        # Dual-metric row (new JSON schema) + legacy RSS-only row (backward compatibility).
        dual_row = {
            "model": "qwen4-35b-a3b",
            "engine": "genie",
            "display_name": "genie",
            "variant": "baseline",
            "status": "ok",
            "git_sha": "abc1234",
            "metrics": {
                "prefill_512_tok_s": 1000.0,
                "prefill_512_ttft_ms": 500.0,
                "decode_tok_s": 90.0,
                "cached_ttft_ms": 50.0,
                "concurrent_4_agg_tok_s": 220.0,
                "multiturn_0_1x_tok_s": 200.0,
                "multiturn_0_8x_tok_s": 400.0,
                "multiturn_80_8x_wall_s": 12.0,
                "vision_size": "512x512",
                "vision_cold_ttft_ms": 120.0,
                "vision_decode_tok_s": 70.0,
                "vision_conc_4_ttft_p50_ms": 200.0,
                "vision_conc_4_agg_tok_s": 140.0,
                "vision_conc_4_wall_s": 3.0,
                "asr_perf_short_json_rtfx": 120.0,
                "asr_perf_peak_phys_footprint_gib": 1.45,
                "asr_perf_peak_rss_gib": 1.80,
                "systemone_cold_p50_ms": 10.0,
                "systemone_cold_p95_ms": 12.0,
                "systemone_cold_mean_ms": 10.5,
                "peak_phys_footprint_gib": 18.25,
                "peak_rss_gib": 24.50,
            },
        }
        legacy_row = {
            "model": "qwen4-35b-a3b",
            "engine": "mlx-lm",
            "display_name": "mlx-lm",
            "variant": "baseline",
            "status": "ok",
            "git_sha": "def5678",
            "metrics": {
                "prefill_512_tok_s": 900.0,
                "prefill_512_ttft_ms": 550.0,
                "decode_tok_s": 85.0,
                "multiturn_0_1x_tok_s": 180.0,
                "vision_size": "512x512",
                "vision_cold_ttft_ms": 150.0,
                "asr_perf_short_json_rtfx": 100.0,
                "asr_perf_peak_rss_gib": 2.10,
                "systemone_cold_p50_ms": 15.0,
                "systemone_cold_p95_ms": 18.0,
                "systemone_cold_mean_ms": 16.0,
                "peak_rss_gib": 20.90,
            },
        }
        rows = [dual_row, legacy_row]

        summary_md = "\n".join(_render_model_table(rows, (512,), (4,)))
        self.assertIn("Peak Footprint / RSS", summary_md)
        self.assertIn("18.25 / 24.50 GiB", summary_md)
        self.assertIn("20.90 GiB", summary_md)

        vision_md = "\n".join(_render_vision_table(rows, (4,)))
        self.assertIn("Peak Footprint / RSS", vision_md)
        self.assertIn("18.25 / 24.50 GiB", vision_md)
        self.assertIn("20.90 GiB", vision_md)

        mt_md = "\n".join(_render_multiturn_table(rows))
        self.assertIn("Peak Footprint / RSS", mt_md)
        self.assertIn("18.25 / 24.50 GiB", mt_md)
        self.assertIn("20.90 GiB", mt_md)

        asr_md = "\n".join(_render_asr_perf_table(rows))
        self.assertIn("Peak Footprint / RSS", asr_md)
        self.assertIn("1.45 / 1.80 GiB", asr_md)
        self.assertIn("2.10 GiB", asr_md)

        s1_md = "\n".join(_render_systemone_perf_table(rows))
        self.assertIn("Peak Footprint / RSS", s1_md)
        self.assertIn("18.25 / 24.50 GiB", s1_md)
        self.assertIn("20.90 GiB", s1_md)


if __name__ == "__main__":
    unittest.main()

