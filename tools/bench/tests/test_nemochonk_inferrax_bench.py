"""Offline unit tests for inferrax engine driver & nemochonk-nano-95b catalog entries (T5)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest import mock

from bench.config import (
    ALL_ENGINES,
    ALL_SUITES,
    BenchConfig,
    BenchPaths,
    ENGINE_REPOS,
    EVAL_REASONING_EFFORTS,
    HIGH_REASONING_EFFORTS,
    MODEL_CATALOG,
)
from bench.engines import BUILDERS, BuiltEngine, build_inferrax
from bench.eval_suite import (
    normalize_eval_reasoning_effort,
    run_eval_suite,
    split_thinking_and_answer,
)
from bench.models import prepare_drafts, prepare_models
from bench.runner import (
    benchmark_engine,
    describe_arm_alignment,
    plan_arms,
    server_command,
)
from run import main as bench_main, parse_config


def _make_paths(tmp: Path) -> BenchPaths:
    repo_root = Path(__file__).resolve().parents[3]
    return BenchPaths(home=tmp / "bench", repo_root=repo_root)


class NemochonkInferraxBenchTests(unittest.TestCase):
    def test_inferrax_registered_and_executable_resolution(self) -> None:
        self.assertIn("inferrax", ALL_ENGINES)
        self.assertIn("inferrax", ENGINE_REPOS)
        self.assertIn("inferrax", BUILDERS)

        repo_meta = ENGINE_REPOS["inferrax"]
        self.assertEqual(repo_meta.model_format, "mlx")
        self.assertEqual(repo_meta.dflash2_mode, "toggleable")
        self.assertEqual(repo_meta.draft_format, "bf16")
        self.assertEqual(repo_meta.vision_support, "unsupported")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paths = _make_paths(root)

            fake_bin = root / "bin" / "inferrax"
            fake_bin.parent.mkdir(parents=True)
            fake_bin.write_text("#!/bin/sh\necho 'inferrax 0.1.0'\n", encoding="utf-8")
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

            # 1. Explicit --engine-bin inferrax=<path>
            cfg_bin = parse_config([
                "--home", str(paths.home),
                "--model", "nemochonk-nano-95b",
                "--engines", "inferrax",
                "--engine-bin", f"inferrax={fake_bin}",
            ])
            built_bin = build_inferrax(cfg_bin)
            self.assertEqual(built_bin.name, "inferrax")
            self.assertEqual(built_bin.executable, fake_bin)
            self.assertIn("0.1.0", built_bin.version_text)

            # 2. INFERRAX_BIN env var
            cfg_default = parse_config([
                "--home", str(paths.home),
                "--model", "nemochonk-nano-95b",
                "--engines", "inferrax",
            ])
            with mock.patch.dict(os.environ, {"INFERRAX_BIN": str(fake_bin)}):
                built_env = build_inferrax(cfg_default)
            self.assertEqual(built_env.executable, fake_bin)

            # 3. PATH lookup via shutil.which("inferrax")
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch("bench.engines.shutil.which", side_effect=lambda name: str(fake_bin) if name == "inferrax" else None),
            ):
                os.environ.pop("INFERRAX_BIN", None)
                built_path = build_inferrax(cfg_default)
            self.assertEqual(built_path.executable, fake_bin)

            # 4. --skip-build without binary on PATH fails closed when not dry_run
            cfg_skip = parse_config([
                "--home", str(paths.home),
                "--model", "nemochonk-nano-95b",
                "--engines", "inferrax",
                "--skip-build",
            ])
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch("bench.engines.shutil.which", return_value=None),
            ):
                os.environ.pop("INFERRAX_BIN", None)
                with self.assertRaises(RuntimeError):
                    build_inferrax(cfg_skip)

    def test_inferrax_command_construction_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paths = _make_paths(root)
            model = MODEL_CATALOG["nemochonk-nano-95b"]
            q4 = MODEL_CATALOG["qwen4-35b-a3b"]
            eng = BuiltEngine("inferrax", root / "inferrax", root, "deadbeef", "inferrax 0.1.0")
            model_dir = root / "NemoChonk-MLX"
            draft_dir = root / "DFlash2"

            # 1. AgentX / concurrent command with quant, expert-cache-mib, lookahead, cc, max-model-len
            cfg = parse_config([
                "--home", str(paths.home),
                "--model", "nemochonk-nano-95b",
                "--engines", "inferrax",
                "--suites", "agentx",
                "--agentx-concurrency", "2",
                "--align-concurrency",
                "--context", "131072",
                "--inferrax-quant", "mxfp4",
                "--inferrax-kv-cache", "fp16",
                "--inferrax-expert-cache-mib", "19456",
                "--inferrax-lookahead", "3",
                "--dry-run",
            ])
            cmd_mtp, served_id, env_ov = server_command(
                eng,
                model_dir,
                8085,
                cfg,
                prefix_cache=True,
                model=model,
                draft_path=None,
                dflash2=True,
            )
            self.assertEqual(served_id, "nemochonk-nano-95b")
            self.assertEqual(env_ov, {})
            self.assertEqual(cmd_mtp[:3], [str(eng.executable), "serve", str(model_dir)])
            self.assertIn("--host", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--host") + 1], "127.0.0.1")
            self.assertIn("--port", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--port") + 1], "8085")
            self.assertIn("--max-model-len", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--max-model-len") + 1], "131072")
            self.assertIn("--cc", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--cc") + 1], "2")
            self.assertIn("--quant", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--quant") + 1], "mxfp4")
            self.assertIn("--kv-cache", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--kv-cache") + 1], "fp16")
            self.assertIn("--expert-cache-mib", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--expert-cache-mib") + 1], "19456")
            self.assertIn("--lookahead", cmd_mtp)
            self.assertEqual(cmd_mtp[cmd_mtp.index("--lookahead") + 1], "3")
            self.assertIn("--plain", cmd_mtp)
            self.assertNotIn("--prefix-cache-entries", cmd_mtp)

            align = describe_arm_alignment(
                "inferrax", model.key, cmd_mtp, cfg, prefix_cache=True, dflash2=True
            )
            self.assertIn("mxfp4", align["config_basis"])
            self.assertIn("19456", align["config_basis"])
            self.assertEqual(align["kv_format"], "fp16")
            self.assertEqual(align["concurrency"], "2")

            # 2. Prefix cache off disables prefix cache via --prefix-cache-entries 0; baseline sets --lookahead 0
            cfg_base = parse_config([
                "--home", str(paths.home),
                "--model", "nemochonk-nano-95b",
                "--engines", "inferrax",
                "--prefix-cache", "off",
            ])
            cmd_base, _, _ = server_command(
                eng,
                model_dir,
                8086,
                cfg_base,
                prefix_cache=False,
                model=model,
                draft_path=None,
                dflash2=False,
            )
            self.assertIn("--prefix-cache-entries", cmd_base)
            self.assertEqual(cmd_base[cmd_base.index("--prefix-cache-entries") + 1], "0")
            self.assertIn("--lookahead", cmd_base)
            self.assertEqual(cmd_base[cmd_base.index("--lookahead") + 1], "0")

            # 3. External DFlash2 draft model passes --draft <path>
            cmd_df, _, _ = server_command(
                eng,
                model_dir,
                8087,
                cfg_base,
                prefix_cache=True,
                model=q4,
                draft_path=draft_dir,
                dflash2=True,
            )
            self.assertIn("--draft", cmd_df)
            self.assertEqual(cmd_df[cmd_df.index("--draft") + 1], str(draft_dir))

            # 4. Invalid inferrax flag values fail fast
            for bad_argv in (
                ["--inferrax-quant", "q2_k"],
                ["--inferrax-kv-cache", "int8"],
                ["--inferrax-expert-cache-mib", "-1"],
                ["--inferrax-lookahead", "16"],
                ["--inferrax-lookahead", "-1"],
                ["--genie-spec-method", "eagle"],
            ):
                with self.subTest(bad_argv=bad_argv), mock.patch("sys.stderr", new=io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parse_config(bad_argv)

    def test_nemochonk_catalog_variants_speculative_modes_and_genie_inferrax(self) -> None:
        self.assertIn("nemochonk-nano-95b", MODEL_CATALOG)
        spec = MODEL_CATALOG["nemochonk-nano-95b"]
        self.assertEqual(spec.base_repo, "mistralai/NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(
            spec.mlx_repo,
            "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic",
        )
        self.assertEqual(
            spec.resolve_mlx_repo("4bit-dynamic"),
            "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic",
        )
        self.assertEqual(
            spec.resolve_mlx_repo("5bit-dynamic"),
            "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-5bit-dynamic",
        )
        self.assertEqual(
            spec.resolve_mlx_repo("8bit-dynamic"),
            "gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-8bit-dynamic",
        )
        self.assertEqual(
            spec.resolve_mlx_repo("oq4e-mtp"),
            "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        )
        self.assertEqual(spec.dflash2_bf16_repo, "TensorFold/NemoChonk-Nano-95B-A7B-DFlash2")
        self.assertEqual(spec.bundled_speculator_subdir, "speculator")
        self.assertTrue(spec.has_gdn_cached_state)
        self.assertTrue(spec.is_sparse_moe)
        self.assertTrue(spec.inferrax_uses_mtp)
        self.assertIsNone(spec.unsupported_engine_reason("genie"))
        self.assertIsNone(spec.unsupported_engine_reason("inferrax"))

        # All required suites are supported by nemochonk-nano-95b
        required_suites = (
            "prefill",
            "decode",
            "cached",
            "concurrent",
            "agentx",
            "livecodebench",
            "humaneval",
            "seceval",
            "mmmu-pro",
            "vision",
            "ppl",
        )
        for suite in required_suites:
            self.assertIn(suite, ALL_SUITES)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paths = _make_paths(root)
            hf_env = {
                "HF_HOME": str(root / "hf-home"),
                "HF_HUB_CACHE": str(root / "hf-hub"),
            }
            with mock.patch.dict(os.environ, hf_env):
                # 1. Resolve variants across 4bit-dynamic, 5bit-dynamic, 8bit-dynamic, oq4e-mtp
                for variant in ("4bit-dynamic", "5bit-dynamic", "8bit-dynamic", "oq4e-mtp"):
                    cfg_var = parse_config([
                        "--home", str(paths.home),
                        "--model", "nemochonk-nano-95b",
                        "--mlx-variant", variant,
                        "--engines", "genie,inferrax",
                        "--speculative-mode", "both",
                        "--dry-run",
                    ])
                    m_paths = prepare_models(cfg_var, model=spec)
                    self.assertEqual(m_paths["genie"], m_paths["inferrax"])
                    self.assertIn(f"mlx-{variant}", str(m_paths["genie"]).lower())

                    d_paths = prepare_drafts(cfg_var, model=spec, model_paths=m_paths)
                    self.assertEqual(d_paths["genie"], m_paths["genie"] / "speculator")
                    self.assertIsNone(d_paths["inferrax"])

                    arms = plan_arms(cfg_var, spec, m_paths, d_paths)
                    self.assertEqual(
                        [(a.display_name, a.variant, a.dflash2, a.skip_reason) for a in arms],
                        [
                            ("genie", "baseline", False, None),
                            ("genie+dflash2", "dflash2", True, None),
                            ("inferrax", "baseline", False, None),
                            ("inferrax+mtp", "mtp", True, None),
                        ],
                    )

                # 1b. Standalone TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (dflash2-bf16) when no bundled speculator exists
                standalone_model = root / "standalone-nemochonk"
                standalone_model.mkdir()
                (standalone_model / "config.json").write_text(json.dumps({"model_type": "mistral_large5"}))
                (standalone_model / "tokenizer.json").write_text("{}")
                (standalone_model / "model.safetensors").write_bytes(b"M5")
                standalone_draft = paths.draft_dir("bf16", spec.key)
                standalone_draft.mkdir(parents=True)
                (standalone_draft / "config.json").write_text("{}")
                (standalone_draft / "model.safetensors").write_bytes(b"DF2")
                cfg_standalone = parse_config([
                    "--home", str(paths.home),
                    "--model", "nemochonk-nano-95b",
                    "--engines", "genie,inferrax",
                    "--model-dir", f"genie={standalone_model}",
                    "--model-dir", f"inferrax={standalone_model}",
                    "--speculative-mode", "both",
                ])
                with mock.patch("bench.models._run", side_effect=AssertionError("unexpected download")):
                    d_standalone = prepare_drafts(
                        cfg_standalone,
                        model=spec,
                        model_paths={"genie": standalone_model, "inferrax": standalone_model},
                    )
                self.assertEqual(d_standalone["genie"], standalone_draft)
                self.assertIsNone(d_standalone["inferrax"])

                # 2. Native MTP speculative mode on genie skips DFlash2 download and produces genie+mtp
                cfg_mtp = parse_config([
                    "--home", str(paths.home),
                    "--model", "nemochonk-nano-95b",
                    "--engines", "genie,inferrax",
                    "--genie-spec-method", "mtp",
                    "--speculative-mode", "both",
                    "--dry-run",
                ])
                m_mtp = prepare_models(cfg_mtp, model=spec)
                d_mtp = prepare_drafts(cfg_mtp, model=spec, model_paths=m_mtp)
                self.assertIsNone(d_mtp["genie"])
                self.assertIsNone(d_mtp["inferrax"])
                arms_mtp = plan_arms(cfg_mtp, spec, m_mtp, d_mtp)
                self.assertEqual(
                    [(a.display_name, a.variant, a.dflash2, a.draft_path) for a in arms_mtp],
                    [
                        ("genie", "baseline", False, None),
                        ("genie+mtp", "mtp", True, None),
                        ("inferrax", "baseline", False, None),
                        ("inferrax+mtp", "mtp", True, None),
                    ],
                )
                genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "abc", "0.1")
                g_mtp_cmd, _, _ = server_command(
                    genie_eng,
                    m_mtp["genie"],  # type: ignore[arg-type]
                    8000,
                    cfg_mtp,
                    model=spec,
                    draft_path=None,
                    dflash2=True,
                )
                self.assertNotIn("--no-speculative", g_mtp_cmd)
                self.assertNotIn("--speculative", g_mtp_cmd)

                # 3. Bundled <model>/speculator/ and --model-dir override
                custom_dir = root / "custom-nemochonk"
                (custom_dir / "speculator").mkdir(parents=True)
                (custom_dir / "config.json").write_text(json.dumps({"model_type": "mistral_large5"}))
                (custom_dir / "tokenizer.json").write_text("{}")
                (custom_dir / "model.safetensors").write_bytes(b"M5")
                (custom_dir / "speculator" / "config.json").write_text("{}")
                (custom_dir / "speculator" / "model.safetensors").write_bytes(b"DF2")

                cfg_bundled = parse_config([
                    "--home", str(paths.home),
                    "--model", "nemochonk-nano-95b",
                    "--engines", "genie,inferrax",
                    "--model-dir", f"genie={custom_dir}",
                    "--model-dir", f"inferrax={custom_dir}",
                    "--suites", "prefill,decode,cached,concurrent,agentx,ppl",
                    "--speculative-mode", "on",
                    "--dry-run",
                ])
                m_custom = prepare_models(cfg_bundled, model=spec)
                d_custom = prepare_drafts(cfg_bundled, model=spec, model_paths=m_custom)
                self.assertEqual(m_custom["genie"], custom_dir)
                self.assertEqual(m_custom["inferrax"], custom_dir)
                self.assertEqual(d_custom["genie"], custom_dir / "speculator")
                self.assertIsNone(d_custom["inferrax"])

                # 4. End-to-end dry-run CLI with inferrax + genie on nemochonk-nano-95b
                fake_inferrax = root / "bin" / "inferrax"
                fake_inferrax.parent.mkdir(parents=True)
                fake_inferrax.write_text("#!/bin/sh\necho 'inferrax 0.1.0'\n", encoding="utf-8")
                fake_inferrax.chmod(fake_inferrax.stat().st_mode | stat.S_IXUSR)
                with mock.patch("sys.stdout", new=io.StringIO()):
                    rc = bench_main([
                        "--home", str(paths.home),
                        "--model", "nemochonk-nano-95b",
                        "--mlx-variant", "4bit-dynamic",
                        "--engines", "genie,inferrax",
                        "--engine-bin", f"inferrax={fake_inferrax}",
                        "--model-dir", f"genie={custom_dir}",
                        "--model-dir", f"inferrax={custom_dir}",
                        "--suites", "prefill,decode,cached,concurrent,agentx",
                        "--agentx",
                        "--agentx-concurrency", "2",
                        "--context", "131072",
                        "--dry-run",
                    ])
                self.assertEqual(rc, 0)

    def test_reasoning_effort_max_and_mistral_think_split(self) -> None:
        for effort in ("off", "none", "low", "medium", "high", "xhigh", "max"):
            self.assertIn(effort, EVAL_REASONING_EFFORTS)
        self.assertIn("max", HIGH_REASONING_EFFORTS)
        self.assertEqual(normalize_eval_reasoning_effort("max"), "max")
        self.assertEqual(normalize_eval_reasoning_effort("low"), "low")
        self.assertEqual(normalize_eval_reasoning_effort("high"), "high")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paths = _make_paths(root)
            cfg_max = parse_config([
                "--home", str(paths.home),
                "--model", "nemochonk-nano-95b",
                "--engines", "genie",
                "--suites", "livecodebench,humaneval,seceval,mmmu-pro",
                "--eval-reasoning-effort", "max",
            ])
            self.assertEqual(cfg_max.eval_reasoning_effort, "max")
            self.assertGreaterEqual(cfg_max.context_length, 65536)
            self.assertEqual(cfg_max.eval_max_tokens, 32768)
            self.assertGreaterEqual(cfg_max.request_timeout_s, 1800.0)

            # Inline [THINK]...[/THINK] fallback splitting
            parsed_m5 = split_thinking_and_answer(
                "",
                "[THINK]Step 1: check[/THINK]\nAnswer: B",
                "stop",
            )
            self.assertEqual(parsed_m5.reasoning, "Step 1: check")
            self.assertEqual(parsed_m5.answer.strip(), "Answer: B")
            self.assertFalse(parsed_m5.truncated_thinking)

            parsed_m5_trunc = split_thinking_and_answer(
                "",
                "[THINK]Still reasoning without close",
                "length",
            )
            self.assertTrue(parsed_m5_trunc.truncated_thinking)
            self.assertEqual(parsed_m5_trunc.answer, "")

            # Stray close tag after a completed pair must NOT demote earlier answer prose.
            parsed_m5_stray = split_thinking_and_answer(
                "",
                "Prefix [THINK]Thought[/THINK] Answer [/THINK] Tail",
                "stop",
            )
            self.assertEqual(parsed_m5_stray.reasoning, "Thought")
            self.assertEqual(parsed_m5_stray.answer, "Prefix  Answer  Tail")
            self.assertFalse(parsed_m5_stray.truncated_thinking)

    def test_inferrax_mock_http_readiness_and_eval_reasoning_effort_max(self) -> None:
        recorded_reqs: list[dict] = []

        class _MockInferraxHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "nemochonk-nano-95b"}]}).encode("utf-8")
                elif self.path == "/health":
                    body = json.dumps({"status": "ok", "engine": "inferrax"}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_reqs.append(req)
                prompt = req["messages"][0]["content"]
                reply = "OK" if "Warmup:" in prompt else "Answer: B"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev = {
                    "choices": [
                        {"delta": {"reasoning_content": "checking", "content": reply}, "finish_reason": None}
                    ]
                }
                final = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 4},
                }
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockInferraxHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        class _FakeProc:
            pid = 45678

            def poll(self) -> None:
                return None

            def send_signal(self, sig: int) -> None:
                return None

            def wait(self, timeout: float | None = None) -> int:
                return 0

        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td).resolve()
                paths = _make_paths(root)
                ds_dir = root / "ds"
                ds_dir.mkdir()
                (ds_dir / "seceval.json").write_text(
                    json.dumps([{"id": "sec1", "question": "Q", "choices": ["A: 1", "B: 2"], "answer": "B"}]),
                    encoding="utf-8",
                )
                cfg = parse_config([
                    "--home", str(paths.home),
                    "--model", "nemochonk-nano-95b",
                    "--engines", "inferrax",
                    "--suites", "decode,seceval",
                    "--reps", "1",
                    "--decode-tokens", "4",
                    "--eval-reasoning-effort", "max",
                    "--eval-dataset-dir", str(ds_dir),
                ])
                eng = BuiltEngine("inferrax", root / "inferrax", root, "abc", "inferrax 0.1.0")
                with (
                    mock.patch("bench.runner.free_loopback_port", return_value=port),
                    mock.patch("bench.runner.subprocess.Popen", return_value=_FakeProc()),
                    mock.patch("bench.runner.sample_rss_kib", return_value=4194304),
                ):
                    row = benchmark_engine(eng, root / "m5-model", cfg, root / "logs", model=cfg.model)

                self.assertEqual(row["status"], "ok")
                self.assertEqual(row["metrics"]["peak_rss_gib"], 4.0)
                self.assertEqual(row["metrics"]["eval_seceval_passed"], 1)
                eval_reqs = [r for r in recorded_reqs if "Warmup:" not in str(r["messages"]) and "work-stealing" not in str(r["messages"])]
                self.assertEqual(len(eval_reqs), 1)
                self.assertEqual(eval_reqs[0]["reasoning_effort"], "max")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
