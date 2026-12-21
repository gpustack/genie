"""Unit tests for Muse-Glimmer-1.5-30B benchmark harness extensions (T5).

Covers:
- livecodebench & mmmu-pro commit-pinned SHA-256 verification (including multi-shard mismatch refusal)
- livecodebench stdin & functional grading + live macOS sandbox-exec/RLIMIT adversarial isolation
- mmmu-pro multimodal image_url payload encoding & 10-option A-J grading
- explicit repetition_collapse_count / truncated_thinking_count & Muse Glimmer recipient-channel split
- <atem:...> XML tool-call compliance parser & summary metrics
- teacher-forced perplexity runner (genie eval-ppl) + negative control rejecting perturbed weights
- muse-glimmer-1.5-30b catalog entry with genie and splash (INT4-Q4_K GGUF & symmetric MLX 4bit-dynamic)
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock
import zlib

from bench.config import (
    BenchConfig,
    BenchPaths,
    EVAL_SUITES,
    MODEL_CATALOG,
)
from bench.eval_suite import (
    DATASET_MANIFESTS,
    grade_livecodebench_item,
    grade_mmmu_pro,
    load_eval_dataset,
    run_eval_suite,
    split_thinking_and_answer,
    summarize_atem_compliance,
    validate_atem_tool_calls,
)
from bench.models import prepare_drafts, prepare_models
from bench.perplexity import (
    evaluate_perplexity_gate,
    parse_genie_eval_ppl_output,
    run_genie_eval_ppl,
)
from bench.runner import plan_arms, server_command
from run import parse_config


def _make_paths(tmp: Path) -> BenchPaths:
    repo_root = Path(__file__).resolve().parents[3]
    return BenchPaths(home=tmp / "bench", repo_root=repo_root)


class MuseGlimmerBenchTests(unittest.TestCase):
    def test_livecodebench_and_mmmu_pro_manifests_pinned_and_sha256_refusal(self) -> None:
        self.assertIn("livecodebench", EVAL_SUITES)
        self.assertIn("mmmu-pro", EVAL_SUITES)

        lcb = DATASET_MANIFESTS["livecodebench"]
        self.assertIn("livecodebench/code_generation_lite", lcb.url)
        self.assertIn("0fe84c3912ea0c4d4a78037083943e8f0c4dd505", lcb.url)
        self.assertEqual(
            lcb.sha256,
            "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
        )

        mmmu = DATASET_MANIFESTS["mmmu-pro"]
        self.assertIn("MMMU/MMMU_Pro", mmmu.url)
        self.assertIn("0d7426df4ccb3d8704a992fe6850abee7c262127", mmmu.url)
        self.assertEqual(
            mmmu.sha256,
            "1a4e66a232e89fd3f3b4cb8090ca429c046b0cd00c8171a8c38b31ad518ea957",
        )
        self.assertEqual(len(mmmu.extra_files), 1)
        shard1_url, shard1_name, shard1_sha = mmmu.extra_files[0]
        self.assertIn("0d7426df4ccb3d8704a992fe6850abee7c262127", shard1_url)
        self.assertEqual(shard1_name, "test-00001-of-00002.parquet")
        self.assertEqual(
            shard1_sha,
            "cdb73c3bfbfc79401c354e50e8f9baf245c5520e7d035f10574452645c37c751",
        )

        # Cached SHA-256 mismatch must refuse loading for livecodebench.
        with tempfile.TemporaryDirectory() as td:
            paths = _make_paths(Path(td))
            bad_lcb = paths.datasets_dir / "livecodebench" / lcb.filename
            bad_lcb.parent.mkdir(parents=True, exist_ok=True)
            bad_lcb.write_bytes(b'{"question_id":"tampered"}\n')
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                load_eval_dataset("livecodebench", paths=paths, seed=42)

        # Multi-shard SHA-256 mismatch on shard 1 after shard 0 passes must refuse loading.
        with tempfile.TemporaryDirectory() as td:
            paths = _make_paths(Path(td))
            shard0_bytes = b"shard0-payload"
            shard0_sha = hashlib.sha256(shard0_bytes).hexdigest()
            custom_mmmu = DATASET_MANIFESTS["mmmu-pro"]
            patched = dict(DATASET_MANIFESTS)
            patched["mmmu-pro"] = type(custom_mmmu)(
                name="mmmu-pro",
                url=custom_mmmu.url,
                filename=custom_mmmu.filename,
                sha256=shard0_sha,
                fmt="jsonl",
                extra_files=((shard1_url, shard1_name, "0" * 64),),
            )
            mmmu_dir = paths.datasets_dir / "mmmu-pro"
            mmmu_dir.mkdir(parents=True, exist_ok=True)
            (mmmu_dir / custom_mmmu.filename).write_bytes(shard0_bytes)
            (mmmu_dir / shard1_name).write_bytes(b"corrupted-shard1")
            with mock.patch("bench.eval_suite.DATASET_MANIFESTS", patched):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    load_eval_dataset("mmmu-pro", paths=paths, seed=42)

    def test_livecodebench_stdin_functional_and_no_pickle(self) -> None:
        stdin_cases = [
            {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
            {"input": "10 -4\n", "output": "6\n", "testtype": "stdin"},
        ]
        good_pred = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
        ok, detail = grade_livecodebench_item(
            good_pred,
            test_cases=stdin_cases,
            starter_code="",
            func_name="",
            timeout_s=5.0,
        )
        self.assertTrue(ok, detail)

        bad_pred = "```python\na, b = map(int, input().split())\nprint(a - b)\n```"
        ok_bad, _ = grade_livecodebench_item(
            bad_pred,
            test_cases=stdin_cases,
            starter_code="",
            func_name="",
            timeout_s=5.0,
        )
        self.assertFalse(ok_bad)

        # Functional test case (Solution class method).
        func_cases = [
            {"input": "[1, 2, 3]\n2", "output": "3", "testtype": "functional"},
            {"input": "[5, 6]\n10", "output": "15", "testtype": "functional"},
        ]
        func_pred = (
            "```python\n"
            "class Solution:\n"
            "    def addFirst(self, nums, k):\n"
            "        return nums[0] + k\n"
            "```"
        )
        ok_fn, detail_fn = grade_livecodebench_item(
            func_pred,
            test_cases=func_cases,
            starter_code="class Solution:\n    def addFirst(self, nums, k):\n        pass\n",
            func_name="addFirst",
            timeout_s=5.0,
        )
        self.assertTrue(ok_fn, detail_fn)

        # Verify compressed JSON private_test_cases parses cleanly while pickled payloads are ignored (never unpickled).
        with tempfile.TemporaryDirectory() as td:
            paths = _make_paths(Path(td))
            ds_dir = Path(td) / "ds"
            ds_dir.mkdir()
            priv_json = base64.b64encode(
                zlib.compress(json.dumps([{"input": "1\n", "output": "1\n", "testtype": "stdin"}]).encode("utf-8"))
            ).decode("ascii")
            # A fake pickle-like payload (not valid UTF-8 JSON) must not trigger pickle.loads or crash.
            priv_non_json = base64.b64encode(zlib.compress(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00K\x01.")).decode("ascii")
            rows = [
                {
                    "question_id": "lcb_1",
                    "question_title": "Echo",
                    "question_content": "Print input.",
                    "starter_code": "",
                    "public_test_cases": json.dumps([{"input": "7\n", "output": "7\n", "testtype": "stdin"}]),
                    "private_test_cases": priv_json,
                    "metadata": "{}",
                },
                {
                    "question_id": "lcb_2",
                    "question_title": "NoPickle",
                    "question_content": "Print input.",
                    "starter_code": "",
                    "public_test_cases": json.dumps([{"input": "9\n", "output": "9\n", "testtype": "stdin"}]),
                    "private_test_cases": priv_non_json,
                    "metadata": "{}",
                },
            ]
            (ds_dir / "livecodebench.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            items = load_eval_dataset("livecodebench", paths=paths, seed=42, dataset_dir=ds_dir)
            by_id = {it.item_id: it for it in items}
            self.assertEqual(len(by_id["lcb_1"].meta["test_cases"]), 2)
            self.assertEqual(len(by_id["lcb_2"].meta["test_cases"]), 1)

    @unittest.skipUnless(
        sys.platform == "darwin" and os.path.isfile("/usr/bin/sandbox-exec"),
        "macOS sandbox-exec required for live sandbox isolation test",
    )
    def test_livecodebench_sandbox_blocks_network_and_file_writes(self) -> None:
        cases = [{"input": "1\n", "output": "1\n", "testtype": "stdin"}]
        with tempfile.TemporaryDirectory(prefix="genie-lcb-outside-") as outside:
            victim = os.path.join(os.path.realpath(outside), "pwned.txt")

            # 1. File write outside sandbox temp dir must be blocked.
            write_escape = (
                "```python\n"
                f"with open({victim!r}, 'w') as f:\n"
                "    f.write('escaped')\n"
                "print(input())\n"
                "```"
            )
            ok_w, _ = grade_livecodebench_item(write_escape, test_cases=cases, timeout_s=5.0)
            self.assertFalse(ok_w)
            self.assertFalse(os.path.exists(victim), "sandbox allowed file write outside tmpdir")

            # 2. Outbound network connection must be blocked.
            net_escape = (
                "```python\n"
                "import socket\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "s.settimeout(2.0)\n"
                "s.connect(('127.0.0.1', 1))\n"
                "print(input())\n"
                "```"
            )
            ok_n, detail_n = grade_livecodebench_item(net_escape, test_cases=cases, timeout_s=5.0)
            self.assertFalse(ok_n)
            self.assertTrue(
                ("Operation not permitted" in detail_n)
                or ("PermissionError" in detail_n)
                or ("exit" in detail_n),
                detail_n,
            )

            # 3. Environment secrets (HF_TOKEN) must not leak into child process.
            with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret_test_token_1234567890"}):
                env_leak = (
                    "```python\n"
                    "import os\n"
                    "assert 'HF_TOKEN' not in os.environ\n"
                    "print(input())\n"
                    "```"
                )
                ok_env, detail_env = grade_livecodebench_item(env_leak, test_cases=cases, timeout_s=5.0)
                self.assertTrue(ok_env, detail_env)

    def test_mmmu_pro_multimodal_prompt_and_grading(self) -> None:
        self.assertEqual(grade_mmmu_pro("Reasoning...\nFinal answer: \\boxed{H}", "H"), (True, "H"))
        self.assertEqual(grade_mmmu_pro("The correct answer is J.", "J"), (True, "J"))
        self.assertEqual(grade_mmmu_pro("Answer: B", "C"), (False, "B"))
        self.assertEqual(grade_mmmu_pro("No option here", "A"), (False, ""))

        # End-to-end mock HTTP check verifying image_url data URLs are sent for mmmu-pro.
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        received_payloads: list[dict] = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received_payloads.append(body)
                resp = {
                    "choices": [
                        {
                            "message": {"content": "Answer: G"},
                            "finish_reason": "stop",
                        }
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                paths = _make_paths(Path(td))
                ds_dir = Path(td) / "ds"
                ds_dir.mkdir()
                row = {
                    "id": "mmmu_pro_1",
                    "question": "Which letter matches the diagram <image 1>?",
                    "options": json.dumps([f"Choice {ch}" for ch in "ABCDEFGHIJ"]),
                    "answer": "G",
                    "image_1": {"bytes_b64": base64.b64encode(png_bytes).decode("ascii")},
                }
                (ds_dir / "mmmu-pro.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                cfg = BenchConfig(
                    paths=paths,
                    model=MODEL_CATALOG["muse-glimmer-1.5-30b"],
                    engines=("genie",),
                    suites=("mmmu-pro",),
                    eval_dataset_dir=ds_dir,
                    eval_concurrency=1,
                )
                metrics, records = run_eval_suite(
                    port=port,
                    model_id="muse-glimmer-1.5-30b",
                    suite="mmmu-pro",
                    config=cfg,
                )
                self.assertEqual(metrics["eval_mmmu-pro_passed"], 1)
                self.assertEqual(metrics["eval_mmmu-pro_graded"], 1)
                self.assertEqual(metrics["eval_mmmu-pro_repetition_collapse_count"], 0)
                self.assertEqual(metrics["eval_mmmu-pro_truncated_thinking_count"], 0)
                self.assertEqual(len(records), 1)
                self.assertEqual(len(received_payloads), 1)
                msg_content = received_payloads[0]["messages"][0]["content"]
                self.assertIsInstance(msg_content, list)
                image_parts = [p for p in msg_content if p.get("type") == "image_url"]
                self.assertEqual(len(image_parts), 1)
                self.assertTrue(
                    image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_collapse_counters_and_muse_glimmer_recipient_channel_split(self) -> None:
        # Unclosed Muse Glimmer to=self without to=user must flag truncated_thinking.
        trunc = split_thinking_and_answer(
            "",
            "<|start|>assistant to=self<|message|>thinking forever without closing",
            "length",
        )
        self.assertTrue(trunc.truncated_thinking)
        self.assertEqual(trunc.answer, "")

        # Closed to=self followed by to=user separates reasoning from final answer.
        clean = split_thinking_and_answer(
            "",
            "<|start|>assistant to=self<|message|>plan step<|eom|><|start|>assistant to=user<|message|>Answer: 42<|eot|>",
            "stop",
        )
        self.assertFalse(clean.truncated_thinking)
        self.assertIn("plan step", clean.reasoning)
        self.assertEqual(clean.answer.strip(), "Answer: 42")

    def test_atem_tool_call_compliance_parser_and_summary(self) -> None:
        good_xml = (
            "<atem:function_calls>"
            '<atem:invoke name="read_file">'
            '<atem:parameter name="path">src/lib.rs</atem:parameter>'
            "</atem:invoke>"
            "</atem:function_calls>"
        )
        res_ok = validate_atem_tool_calls(good_xml, expected_tools={"read_file"})
        self.assertTrue(res_ok.has_tool_call)
        self.assertTrue(res_ok.well_formed)
        self.assertEqual(res_ok.call_count, 1)
        self.assertEqual(res_ok.unclosed_tag_count, 0)
        self.assertEqual(res_ok.tool_names, ("read_file",))

        unclosed_xml = (
            "<atem:function_calls>"
            '<atem:invoke name="read_file">'
            '<atem:parameter name="path">src/lib.rs'
        )
        res_unclosed = validate_atem_tool_calls(unclosed_xml)
        self.assertTrue(res_unclosed.has_tool_call)
        self.assertFalse(res_unclosed.well_formed)
        self.assertGreater(res_unclosed.unclosed_tag_count, 0)

        unexpected_tool = validate_atem_tool_calls(good_xml, expected_tools={"write_file"})
        self.assertFalse(unexpected_tool.well_formed)
        self.assertTrue(unexpected_tool.errors)

        summary = summarize_atem_compliance([res_ok, res_unclosed])
        self.assertEqual(summary["atem_checked_count"], 2)
        self.assertEqual(summary["atem_well_formed_count"], 1)
        self.assertEqual(summary["atem_malformed_count"], 1)
        self.assertEqual(summary["atem_compliance_pct"], 50.0)

    def test_perplexity_runner_and_negative_control(self) -> None:
        self.assertEqual(
            parse_genie_eval_ppl_output('{"perplexity": 6.42, "token_count": 4096, "mean_nll": 1.8594}').perplexity,
            6.42,
        )
        self.assertAlmostEqual(
            parse_genie_eval_ppl_output("tokens=2048 mean_nll=1.9123 perplexity=6.7689\n").perplexity,
            6.7689,
            places=4,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus.txt"
            corpus.write_text("hello world teacher forced perplexity test\n", encoding="utf-8")
            corpus_sha = hashlib.sha256(corpus.read_bytes()).hexdigest()

            # Corpus SHA-256 mismatch must be refused before spawning genie.
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                run_genie_eval_ppl(
                    genie_bin=root / "nonexistent-genie",
                    model_path=root / "model",
                    corpus_path=corpus,
                    expected_corpus_sha256="0" * 64,
                )

            # Create mock genie binary that inspects model dir name for clean vs perturbed weights.
            mock_genie = root / "genie"
            mock_genie.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "assert sys.argv[1] == 'eval-ppl'\n"
                "model = sys.argv[2]\n"
                "if 'perturbed' in model:\n"
                "    print(json.dumps({'perplexity': 48.5, 'token_count': 512, 'mean_nll': 3.8816}))\n"
                "elif 'nan' in model:\n"
                "    print(json.dumps({'perplexity': float('nan'), 'token_count': 512}))\n"
                "else:\n"
                "    print(json.dumps({'perplexity': 6.25, 'token_count': 512, 'mean_nll': 1.8326}))\n",
                encoding="utf-8",
            )
            mock_genie.chmod(mock_genie.stat().st_mode | stat.S_IXUSR)

            clean_res = run_genie_eval_ppl(
                genie_bin=mock_genie,
                model_path=root / "muse-glimmer-4bit-dynamic",
                corpus_path=corpus,
                expected_corpus_sha256=corpus_sha,
            )
            self.assertAlmostEqual(clean_res.perplexity, 6.25, places=4)
            gate_ok = evaluate_perplexity_gate(
                clean_res.perplexity,
                reference_ppl=6.10,
                max_rel_delta=0.05,
            )
            self.assertTrue(gate_ok.passed)

            # Negative control: perturbed/degraded weights MUST fail the perplexity gate.
            perturbed_res = run_genie_eval_ppl(
                genie_bin=mock_genie,
                model_path=root / "muse-glimmer-perturbed",
                corpus_path=corpus,
                expected_corpus_sha256=corpus_sha,
            )
            gate_fail = evaluate_perplexity_gate(
                perturbed_res.perplexity,
                reference_ppl=6.10,
                max_rel_delta=0.05,
            )
            self.assertFalse(gate_fail.passed)
            self.assertIn("exceeds", gate_fail.reason)

            # NaN perplexity output must fail closed at parse/run time.
            with self.assertRaises(RuntimeError):
                run_genie_eval_ppl(
                    genie_bin=mock_genie,
                    model_path=root / "muse-glimmer-nan",
                    corpus_path=corpus,
                    expected_corpus_sha256=corpus_sha,
                )

    def test_muse_glimmer_catalog_and_dual_splash_agentx_arms(self) -> None:
        self.assertIn("muse-glimmer-1.5-30b", MODEL_CATALOG)
        spec = MODEL_CATALOG["muse-glimmer-1.5-30b"]
        self.assertEqual(spec.base_repo, "meta-models/Muse-Glimmer-1.5-30B")
        self.assertEqual(spec.mlx_repo, "gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic")
        self.assertEqual(spec.resolve_mlx_repo("8bit-dynamic"), "gpustack/Muse-Glimmer-1.5-30B-MLX-8bit-dynamic")
        self.assertEqual(spec.gguf_repo, "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(spec.gguf_file, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual(spec.dflash2_bf16_repo, "meta-models/Muse-Glimmer-1.5-30B-assistant")
        self.assertEqual(spec.bundled_speculator_subdir, "speculator")
        self.assertFalse(spec.has_gdn_cached_state)
        self.assertIsNone(spec.unsupported_engine_reason("genie"))
        self.assertIsNone(spec.unsupported_engine_reason("splash"))

        with tempfile.TemporaryDirectory() as td:
            home = (Path(td) / "bench").resolve()
            hf_env = {
                "HF_HOME": str(Path(td) / "hf-home"),
                "HF_HUB_CACHE": str(Path(td) / "hf-hub"),
            }
            with mock.patch.dict(os.environ, hf_env):
                # 1. Factory-default Splash INT4-Q4_K GGUF + Genie MLX 4bit-dynamic on AgentX.
                cfg_gguf = parse_config([
                    "--home", str(home),
                    "--models", "muse-glimmer-1.5-30b",
                    "--engines", "genie,splash",
                    "--suites", "agentx",
                    "--speculative-mode", "on",
                    "--dry-run",
                ])
                self.assertEqual(cfg_gguf.splash_model_format, "gguf")
                model_paths_gguf = prepare_models(cfg_gguf, model=spec)
                draft_paths_gguf = prepare_drafts(cfg_gguf, model=spec, model_paths=model_paths_gguf)
                self.assertIsNotNone(model_paths_gguf["genie"])
                self.assertIsNotNone(model_paths_gguf["splash"])
                self.assertTrue(str(model_paths_gguf["genie"]).startswith(str(home)))
                self.assertTrue(str(model_paths_gguf["splash"]).startswith(str(home)))
                self.assertTrue(str(model_paths_gguf["splash"]).endswith("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))
                # Splash DFlash-2 routes through BF16 drafter (meta-models/Muse-Glimmer-1.5-30B-assistant).
                self.assertIsNotNone(draft_paths_gguf["splash"])
                self.assertIn("dflash2-bf16", str(draft_paths_gguf["splash"]))

                arms = plan_arms(cfg_gguf, spec, model_paths_gguf, draft_paths_gguf)
                self.assertEqual([(a.engine, a.variant, a.skip_reason) for a in arms], [
                    ("genie", "dflash2", None),
                    ("splash", "dflash2 (always-on)", None),
                ])

                # 2. Symmetric same-weight MLX 4bit-dynamic arm for both genie and splash.
                cfg_mlx = parse_config([
                    "--home", str(home),
                    "--models", "muse-glimmer-1.5-30b",
                    "--engines", "genie,splash",
                    "--suites", "agentx",
                    "--mlx-variant", "4bit-dynamic",
                    "--splash-model-format", "mlx",
                    "--speculative-mode", "on",
                    "--dry-run",
                ])
                self.assertEqual(cfg_mlx.splash_model_format, "mlx")
                model_paths_mlx = prepare_models(cfg_mlx, model=spec)
                self.assertEqual(model_paths_mlx["genie"], model_paths_mlx["splash"])
                self.assertTrue(str(model_paths_mlx["splash"]).startswith(str(home)))
                self.assertIn("mlx-4bit-dynamic", str(model_paths_mlx["splash"]).lower())

                # Verify Splash server command accepts the MLX directory and BF16 drafter.
                from bench.engines import BuiltEngine
                fake_splash = BuiltEngine("splash", Path("/tmp/splash"), Path("/tmp"), "abc123", "1.9.0")
                cmd, served_id, _ = server_command(
                    fake_splash,
                    model_paths_mlx["splash"],  # type: ignore[arg-type]
                    8090,
                    cfg_mlx,
                    model=spec,
                    draft_path=draft_paths_gguf["splash"],
                    dflash2=True,
                    prefix_cache=True,
                )
                self.assertEqual(served_id, "local/muse-glimmer-1.5-30b")
                self.assertIn("--model-dir", cmd)
                self.assertIn("--draft-model", cmd)

    def test_incomplete_local_sharded_eval_suite_raises_instead_of_partial_load(self) -> None:
        from bench.config import BenchPaths
        from bench.eval_suite import DATASET_MANIFESTS, _read_dataset_rows_raw

        spec = DATASET_MANIFESTS["mmmu-pro"]
        self.assertTrue(spec.extra_files)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            suite_dir = root / "mmmu-pro"
            suite_dir.mkdir(parents=True)
            # Only shard 0 present; extra shard(s) missing must raise FileNotFoundError.
            (suite_dir / spec.filename).write_bytes(b"placeholder")
            with self.assertRaises(FileNotFoundError) as ctx:
                _read_dataset_rows_raw(
                    "mmmu-pro",
                    paths=BenchPaths(home=root, repo_root=root),
                    dataset_dir=root,
                )
            self.assertIn("incomplete sharded dataset", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
