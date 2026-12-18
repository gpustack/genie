"""Offline unit tests for Clover-35B-A3B catalog, GPQA-Diamond, ZebraLogic, and dllm.cpp arm."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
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
    EVAL_SUITES,
    MODEL_CATALOG,
)
from bench.engines import BuiltEngine, build_dllmcpp
from bench.eval_suite import (
    DATASET_MANIFESTS,
    extract_zebralogic_grid,
    grade_gpqa_diamond,
    grade_zebralogic,
    grade_zebralogic_detailed,
    load_eval_dataset,
    run_eval_suite,
)
from bench.models import prepare_drafts, prepare_models
from bench.parquet_stdlib import (
    CODEC_SNAPPY,
    PTYPE_BYTE_ARRAY,
    read_parquet_bytes,
)
from bench.report import compute_eval_paired_comparisons, render_markdown, write_outputs
from bench.runner import (
    benchmark_engine,
    describe_arm_alignment,
    plan_arms,
    server_command,
)
from run import parse_config

from tests.test_decision_bench import _build_synthetic_parquet


def _build_zebralogic_parquet(rows_data: list[dict]) -> bytes:
    """Build a synthetic WildEval/ZebraLogic Parquet file with nested solution.{header,rows}."""

    schema_spec = [
        {"name": "schema", "num_children": 5},
        {"name": "id", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
        {"name": "size", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
        {"name": "puzzle", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
        {"name": "solution", "rep": 1, "num_children": 2},
        {"name": "header", "rep": 1, "num_children": 1, "ctype": 3},
        {"name": "list", "rep": 2, "num_children": 1},
        {"name": "element", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
        {"name": "rows", "rep": 1, "num_children": 1, "ctype": 3},
        {"name": "list", "rep": 2, "num_children": 1},
        {"name": "element", "rep": 1, "num_children": 1, "ctype": 3},
        {"name": "list", "rep": 2, "num_children": 1},
        {"name": "element", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
        {"name": "created_at", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
    ]

    ids = [r["id"] for r in rows_data]
    sizes = [r["size"] for r in rows_data]
    puzzles = [r["puzzle"] for r in rows_data]
    created_ats = [r.get("created_at", "2026-01-01T00:00:00") for r in rows_data]

    h_reps: list[int] = []
    h_defs: list[int] = []
    h_vals: list[str] = []
    r_reps: list[int] = []
    r_defs: list[int] = []
    r_vals: list[str] = []

    for rec in rows_data:
        sol = rec["solution"]
        header = sol["header"]
        for hi, hcell in enumerate(header):
            h_reps.append(0 if hi == 0 else 1)
            h_defs.append(4)
            h_vals.append(hcell)

        grid_rows = sol["rows"]
        for ri, grow in enumerate(grid_rows):
            for ci, cell in enumerate(grow):
                if ri == 0 and ci == 0:
                    r_reps.append(0)
                elif ci == 0:
                    r_reps.append(1)
                else:
                    r_reps.append(2)
                r_defs.append(6)
                r_vals.append(cell)

    col_chunks = [
        {"path": ["id"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * len(ids), "values": ids},
        {"path": ["size"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * len(sizes), "values": sizes},
        {"path": ["puzzle"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * len(puzzles), "values": puzzles},
        {
            "path": ["solution", "header", "list", "element"],
            "ptype": PTYPE_BYTE_ARRAY,
            "max_rep": 1,
            "max_def": 4,
            "reps": h_reps,
            "defs": h_defs,
            "values": h_vals,
        },
        {
            "path": ["solution", "rows", "list", "element", "list", "element"],
            "ptype": PTYPE_BYTE_ARRAY,
            "max_rep": 2,
            "max_def": 6,
            "reps": r_reps,
            "defs": r_defs,
            "values": r_vals,
        },
        {
            "path": ["created_at"],
            "ptype": PTYPE_BYTE_ARRAY,
            "max_def": 1,
            "defs": [1] * len(created_ats),
            "values": created_ats,
        },
    ]
    return _build_synthetic_parquet(schema_spec, col_chunks, num_rows=len(rows_data), codec=CODEC_SNAPPY)


class CloverBenchTests(unittest.TestCase):
    def test_clover_catalog_and_mlx_dynamic_variants(self) -> None:
        self.assertIn("clover-35b-a3b", MODEL_CATALOG)
        self.assertIn("dllm.cpp", ALL_ENGINES)
        self.assertIn("dllm.cpp", ENGINE_REPOS)
        self.assertIn("gpqa-diamond", EVAL_SUITES)
        self.assertIn("zebralogic", EVAL_SUITES)
        self.assertIn("gpqa-diamond", ALL_SUITES)
        self.assertIn("zebralogic", ALL_SUITES)

        clover = MODEL_CATALOG["clover-35b-a3b"]
        self.assertEqual(clover.base_repo, "Diffuspace/Clover-35B-A3B-Preview")
        self.assertEqual(clover.gguf_repo, "Diffuspace/Clover-35B-A3B-Preview-GGUF")
        self.assertEqual(clover.gguf_file, "Clover-35B-A3B-Preview-Q4_0.gguf")
        self.assertEqual(clover.mlx_repo, "gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic")
        self.assertEqual(
            clover.resolve_mlx_repo("4bit-dynamic"),
            "gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic",
        )
        self.assertEqual(
            clover.resolve_mlx_repo("5bit-dynamic"),
            "gpustack/Clover-35B-A3B-Preview-MLX-5bit-dynamic",
        )
        self.assertEqual(
            clover.resolve_mlx_repo("8bit-dynamic"),
            "gpustack/Clover-35B-A3B-Preview-MLX-8bit-dynamic",
        )
        with self.assertRaises(ValueError):
            clover.resolve_mlx_repo("2bit-dynamic")
        self.assertTrue(clover.is_self_speculative)
        self.assertTrue(clover.has_gdn_cached_state)
        self.assertIsNone(clover.unsupported_engine_reason("genie"))
        self.assertIsNone(clover.unsupported_engine_reason("dllm.cpp"))
        self.assertIsNotNone(clover.unsupported_engine_reason("llama.cpp"))
        self.assertIsNotNone(clover.unsupported_engine_reason("mlx-lm"))

        # Check decoding policy metadata exists for genie and dllm.cpp
        self.assertIn("entropy", clover.decoding_policy_for("genie", "self-spec") or "")
        self.assertIn("e=8", clover.decoding_policy_for("genie", "self-spec") or "")
        self.assertIn("entropy", clover.decoding_policy_for("dllm.cpp", "self-spec") or "")
        self.assertIn("e=6", clover.decoding_policy_for("dllm.cpp", "self-spec") or "")

        # Verify MLX variant selection in prepare_models
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)
            for v in ("4bit-dynamic", "5bit-dynamic", "8bit-dynamic"):
                vdir = paths.model_format_dir(f"mlx-{v}", clover.key)
                vdir.mkdir(parents=True)
                (vdir / "config.json").write_text('{"model_type": "clover_moe"}', encoding="utf-8")
                (vdir / "tokenizer.json").write_text("{}", encoding="utf-8")
                (vdir / "model.safetensors").write_bytes(b"CLOVER")

            cfg_5bit = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "clover-35b-a3b",
                "--engines",
                "genie",
                "--mlx-variant",
                "5bit-dynamic",
            ])
            resolved = prepare_models(cfg_5bit, model=clover)
            self.assertEqual(resolved["genie"], paths.model_format_dir("mlx-5bit-dynamic", clover.key))

    def test_gpqa_diamond_manifest_formatting_extraction_and_grading(self) -> None:
        self.assertIn("gpqa-diamond", DATASET_MANIFESTS)
        spec = DATASET_MANIFESTS["gpqa-diamond"]
        self.assertEqual(spec.fmt, "parquet")
        self.assertEqual(spec.filename, "gpqa_diamond.parquet")
        self.assertEqual(len(spec.sha256), 64)
        self.assertIn("fingertap/GPQA-Diamond", spec.url)
        self.assertIn("68be7564497676e07a77a042fdb587deb88c51c3", spec.url)

        # Grading edge cases
        self.assertEqual(grade_gpqa_diamond(r"Reasoning...\nFinal: \boxed{C}", "C"), (True, "C"))
        self.assertEqual(grade_gpqa_diamond(r"\boxed{\text{(D)}}", "D"), (True, "D"))
        self.assertEqual(grade_gpqa_diamond("Analysis done.\nAnswer: B", "B"), (True, "B"))
        self.assertEqual(grade_gpqa_diamond("Answer: **A**.", "A"), (True, "A"))
        self.assertEqual(grade_gpqa_diamond("Therefore, the correct answer is (C).", "C"), (True, "C"))
        self.assertEqual(grade_gpqa_diamond("Step 1...\nB.", "B"), (True, "B"))
        self.assertEqual(grade_gpqa_diamond("Step 1...\n(D)", "D"), (True, "D"))
        # Must NOT false-match English article "A" in prose
        self.assertFalse(grade_gpqa_diamond("A planet with higher density is denser.", "A")[0])
        self.assertFalse(grade_gpqa_diamond("Answer: A", "D")[0])

        # Offline Parquet loading + prompt formatting + SHA-256 negative control
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            # Negative control: corrupt cached parquet fails SHA-256 check
            bad_cache = paths.datasets_dir / "gpqa-diamond" / spec.filename
            bad_cache.parent.mkdir(parents=True, exist_ok=True)
            bad_cache.write_bytes(b"PAR1badPAR1")
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                load_eval_dataset("gpqa-diamond", paths=paths, seed=42)

            ds_dir = root / "ds"
            ds_dir.mkdir()
            pq_bytes = _build_synthetic_parquet(
                [
                    {"name": "schema", "num_children": 2},
                    {"name": "question", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                    {"name": "answer", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                ],
                [
                    {
                        "path": ["question"],
                        "ptype": PTYPE_BYTE_ARRAY,
                        "max_def": 1,
                        "defs": [1, 1],
                        "values": [
                            "Q1?\nA. x\nB. y\nC. z\nD. w",
                            "Q2?\nA. 1\nB. 2\nC. 3\nD. 4",
                        ],
                    },
                    {
                        "path": ["answer"],
                        "ptype": PTYPE_BYTE_ARRAY,
                        "max_def": 1,
                        "defs": [1, 1],
                        "values": ["D", "B"],
                    },
                ],
                num_rows=2,
            )
            (ds_dir / "gpqa-diamond.parquet").write_bytes(pq_bytes)
            items = load_eval_dataset("gpqa-diamond", paths=paths, seed=42, dataset_dir=ds_dir)
            self.assertEqual(len(items), 2)
            self.assertTrue(all(it.suite == "gpqa-diamond" for it in items))
            self.assertTrue(all("Q1?" in it.prompt or "Q2?" in it.prompt for it in items))

    def test_zebralogic_nested_parquet_parsing_and_grid_grading(self) -> None:
        self.assertIn("zebralogic", DATASET_MANIFESTS)
        spec = DATASET_MANIFESTS["zebralogic"]
        self.assertEqual(spec.fmt, "parquet")
        self.assertEqual(len(spec.sha256), 64)
        self.assertIn("WildEval/ZebraLogic", spec.url)
        self.assertIn("0a473f5a0054835754ed156d5a79c6ce27178bb1", spec.url)

        gold = {
            "header": ["House", "Name", "Color", "Animal"],
            "rows": [
                ["1", "Bob", "yellow", "dog"],
                ["2", "Alice", "blue", "cat"],
            ],
        }
        gold_json = json.dumps(gold)

        # 1. Exact JSON (case-insensitive & whitespace trimmed)
        pred_json = """Let's solve step by step.
```json
{
  "header": [" house ", "name", "COLOR", "animal"],
  "rows": [
    ["1", "  bob ", "Yellow", "DOG"],
    ["2", "ALICE", " blue", "cat "]
  ]
}
```"""
        d1 = grade_zebralogic_detailed(pred_json, gold_json)
        self.assertTrue(d1["passed"])
        self.assertEqual(d1["matched_cells"], 8)
        self.assertEqual(d1["total_cells"], 8)
        self.assertAlmostEqual(d1["cell_accuracy"], 1.0)

        # 2. Markdown table with reordered columns and 1 wrong cell -> partial cell credit, puzzle fail
        pred_md = """Final Table:
| House | Animal | Name | Color |
| --- | --- | --- | --- |
| 1 | dog | Bob | yellow |
| 2 | bird | Alice | blue |
"""
        d2 = grade_zebralogic_detailed(pred_md, gold_json)
        self.assertFalse(d2["passed"])
        self.assertEqual(d2["matched_cells"], 7)
        self.assertEqual(d2["total_cells"], 8)
        self.assertAlmostEqual(d2["cell_accuracy"], 0.875)
        self.assertEqual(grade_zebralogic(pred_md, gold_json)[0], False)

        # 3. No valid grid -> 0 matched cells
        self.assertIsNone(extract_zebralogic_grid("I do not know."))
        d3 = grade_zebralogic_detailed("I do not know.", gold_json)
        self.assertFalse(d3["passed"])
        self.assertEqual(d3["matched_cells"], 0)
        self.assertEqual(d3["total_cells"], 8)

        # 4. Synthetic nested Parquet stdlib decoding + SHA-256 negative control
        pq_bytes = _build_zebralogic_parquet([
            {
                "id": "lgp-test-2x3-1",
                "size": "2*3",
                "puzzle": "There are 2 houses...",
                "solution": gold,
            },
            {
                "id": "lgp-test-2x2-2",
                "size": "2*2",
                "puzzle": "There are 2 more houses...",
                "solution": {
                    "header": ["House", "Name", "Food"],
                    "rows": [["1", "Eric", "pizza"], ["2", "Peter", "stew"]],
                },
            },
        ])
        decoded = read_parquet_bytes(pq_bytes, force_stdlib=True)
        self.assertEqual(len(decoded), 2)
        self.assertEqual(decoded[0]["solution"], gold)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            bad_cache = paths.datasets_dir / "zebralogic" / spec.filename
            bad_cache.parent.mkdir(parents=True, exist_ok=True)
            bad_cache.write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                load_eval_dataset("zebralogic", paths=paths, seed=42)

            ds_dir = root / "ds"
            ds_dir.mkdir()
            (ds_dir / "zebralogic.parquet").write_bytes(pq_bytes)
            items = load_eval_dataset("zebralogic", paths=paths, seed=42, dataset_dir=ds_dir)
            self.assertEqual(len(items), 2)
            by_id = {it.item_id: it for it in items}
            self.assertIn("lgp-test-2x3-1", by_id)
            self.assertIn('"header"', by_id["lgp-test-2x3-1"].prompt)

    def test_dllm_cpp_engine_command_errors_policy_and_mock_e2e(self) -> None:
        clover = MODEL_CATALOG["clover-35b-a3b"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            # 1. Configurable binary via DLLM_CPP_BIN & missing binary error
            cfg_env = BenchConfig(
                paths=paths,
                model=clover,
                engines=("dllm.cpp",),
                suites=("gpqa-diamond", "zebralogic"),
                skip_build=True,
            )
            with mock.patch.dict(os.environ, {"DLLM_CPP_BIN": str(root / "missing-llama-server")}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "DLLM_CPP_BIN|--engine-bin"):
                    build_dllmcpp(cfg_env)

            fake_bin = root / "llama-server"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            with mock.patch.dict(os.environ, {"DLLM_CPP_BIN": str(fake_bin)}, clear=False):
                built = build_dllmcpp(cfg_env)
            self.assertEqual(built.executable, fake_bin.resolve())

            # 2. Missing GGUF model fails with clear error
            with mock.patch.dict(os.environ, {"PATH": ""}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "dllm.cpp"):
                    prepare_models(cfg_env, model=clover)

            # 3. plan_arms + prepare_drafts for self-speculative Clover on genie + dllm.cpp
            gguf_file = root / "Clover-35B-A3B-Preview-Q4_0.gguf"
            gguf_file.write_bytes(b"GGUF")
            mlx_dir = root / "Clover-MLX-4bit"
            mlx_dir.mkdir()
            (mlx_dir / "config.json").write_text('{"model_type": "clover_moe"}', encoding="utf-8")
            (mlx_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (mlx_dir / "model.safetensors").write_bytes(b"CLOVER")

            cfg_both = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "clover-35b-a3b",
                "--engines",
                "genie,dllm.cpp",
                "--speculative-mode",
                "both",
                "--model-dir",
                f"genie={mlx_dir}",
                "--model-dir",
                f"dllm.cpp={gguf_file}",
                "--suites",
                "decode,gpqa-diamond,zebralogic",
            ])
            m_paths = prepare_models(cfg_both, model=clover)
            d_paths = prepare_drafts(cfg_both, model=clover, model_paths=m_paths)
            self.assertIsNone(d_paths["genie"])
            self.assertIsNone(d_paths["dllm.cpp"])

            arms = plan_arms(cfg_both, clover, m_paths, d_paths)
            self.assertEqual(
                [(a.display_name, a.variant, a.dflash2, a.skip_reason) for a in arms],
                [
                    ("genie", "baseline", False, None),
                    ("genie+self-spec", "self-spec", True, None),
                    ("dllm.cpp", "baseline", False, None),
                    ("dllm.cpp+self-spec", "self-spec", True, None),
                ],
            )

            # 4. server_command for dllm.cpp baseline vs self-spec & genie self-spec vs AR
            dllm_eng = BuiltEngine("dllm.cpp", fake_bin, root, "abc123", "dllm-server")
            genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "def456", "genie 0.1")

            cmd_d_self, mid_d, _ = server_command(
                dllm_eng, gguf_file, 8080, cfg_both, prefix_cache=False, model=clover, dflash2=True
            )
            self.assertIn("--spec-type", cmd_d_self)
            self.assertEqual(cmd_d_self[cmd_d_self.index("--spec-type") + 1], "self")
            self.assertIn("-np", cmd_d_self)
            self.assertEqual(cmd_d_self[cmd_d_self.index("-np") + 1], "1")
            self.assertIn("-ngl", cmd_d_self)
            self.assertIn("--host", cmd_d_self)
            self.assertIn("--port", cmd_d_self)
            self.assertEqual(mid_d, gguf_file.name)

            # Penalties off override passes --spec-self-think-end-bias 0 --spec-self-length-bias 0
            cfg_no_pen = parse_config([
                "--home",
                str(paths.home),
                "--model",
                "clover-35b-a3b",
                "--engines",
                "dllm.cpp",
                "--clover-penalties",
                "off",
            ])
            cmd_d_nopen, _, _ = server_command(
                dllm_eng, gguf_file, 8080, cfg_no_pen, prefix_cache=False, model=clover, dflash2=True
            )
            self.assertIn("--spec-self-think-end-bias", cmd_d_nopen)
            self.assertIn("--spec-self-length-bias", cmd_d_nopen)

            cmd_g_self, _, _ = server_command(
                genie_eng, mlx_dir, 8081, cfg_both, prefix_cache=False, model=clover, dflash2=True
            )
            self.assertNotIn("--no-speculative", cmd_g_self)
            self.assertNotIn("--speculative", cmd_g_self)

            cmd_g_ar, _, _ = server_command(
                genie_eng, mlx_dir, 8081, cfg_both, prefix_cache=False, model=clover, dflash2=False
            )
            self.assertIn("--no-speculative", cmd_g_ar)

            align_d = describe_arm_alignment("dllm.cpp", clover.key, cmd_d_self, cfg_both, prefix_cache=False, dflash2=True)
            self.assertIn("entropy", align_d["decoding_policy"])
            self.assertIn("e=6", align_d["decoding_policy"])
            self.assertIn("c=1", align_d["concurrency"])

            # 5. Mock HTTP server e2e lifecycle + GPQA/ZebraLogic + collapse/truncated + paired delta + report labeling
            health_calls = 0

            class _CloverMockHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def do_GET(self) -> None:  # noqa: N802
                    nonlocal health_calls
                    if self.path == "/v1/models":
                        body = json.dumps({"data": [{"id": "clover"}]}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if self.path == "/health":
                        health_calls += 1
                        if health_calls == 1:
                            self.send_response(503)
                            self.end_headers()
                            self.wfile.write(b'{"error":{"message":"Loading model"}}')
                            return
                        body = json.dumps({"status": "ok"}).encode("utf-8")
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
                    prompt = req["messages"][0]["content"]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()

                    if "Warmup:" in prompt:
                        evs = [{"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]}]
                    elif "Q1?" in prompt:
                        evs = [{"choices": [{"delta": {"content": r"\boxed{D}"}, "finish_reason": "stop"}]}]
                    elif "Q2?" in prompt:
                        # Repetition collapse + truncated thinking
                        loop = "Wait let me double check this carefully.\n" * 8
                        evs = [{"choices": [{"delta": {"content": "<think>" + loop}, "finish_reason": "length"}]}]
                    elif "2 houses" in prompt:
                        grid = json.dumps({
                            "header": ["House", "Name", "Color", "Animal"],
                            "rows": [["1", "Bob", "yellow", "dog"], ["2", "Alice", "blue", "cat"]],
                        })
                        evs = [{"choices": [{"delta": {"content": f"```json\n{grid}\n```"}, "finish_reason": "stop"}]}]
                    else:
                        evs = [{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}]

                    for ev in evs:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

            server = ThreadingHTTPServer(("127.0.0.1", 0), _CloverMockHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            class _FakeProc:
                pid = 56789

                def poll(self) -> None:
                    return None

                def send_signal(self, sig: int) -> None:
                    return None

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            try:
                ds_dir = root / "eval_ds"
                ds_dir.mkdir()
                (ds_dir / "gpqa-diamond.parquet").write_bytes(
                    _build_synthetic_parquet(
                        [
                            {"name": "schema", "num_children": 2},
                            {"name": "question", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                            {"name": "answer", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                        ],
                        [
                            {
                                "path": ["question"],
                                "ptype": PTYPE_BYTE_ARRAY,
                                "max_def": 1,
                                "defs": [1, 1],
                                "values": ["Q1?\nA. x\nB. y\nC. z\nD. w", "Q2?\nA. 1\nB. 2\nC. 3\nD. 4"],
                            },
                            {
                                "path": ["answer"],
                                "ptype": PTYPE_BYTE_ARRAY,
                                "max_def": 1,
                                "defs": [1, 1],
                                "values": ["D", "B"],
                            },
                        ],
                        num_rows=2,
                    )
                )
                (ds_dir / "zebralogic.parquet").write_bytes(
                    _build_zebralogic_parquet([
                        {
                            "id": "z1",
                            "size": "2*3",
                            "puzzle": "There are 2 houses.",
                            "solution": {
                                "header": ["House", "Name", "Color", "Animal"],
                                "rows": [["1", "Bob", "yellow", "dog"], ["2", "Alice", "blue", "cat"]],
                            },
                        }
                    ])
                )

                cfg_run = parse_config([
                    "--home",
                    str(paths.home),
                    "--model",
                    "clover-35b-a3b",
                    "--engines",
                    "dllm.cpp",
                    "--speculative-mode",
                    "on",
                    "--model-dir",
                    f"dllm.cpp={gguf_file}",
                    "--suites",
                    "gpqa-diamond,zebralogic",
                    "--eval-dataset-dir",
                    str(ds_dir),
                ])

                with (
                    mock.patch("bench.runner.free_loopback_port", return_value=port),
                    mock.patch("bench.runner.subprocess.Popen", return_value=_FakeProc()),
                    mock.patch("bench.runner.sample_rss_kib", return_value=1024 * 1024),
                ):
                    row_dllm = benchmark_engine(
                        dllm_eng, gguf_file, cfg_run, root / "logs", model=clover, arm=arms[3]
                    )

                self.assertEqual(row_dllm["status"], "ok")
                self.assertGreaterEqual(health_calls, 2)
                m = row_dllm["metrics"]
                self.assertEqual(m["eval_gpqa-diamond_passed"], 1)
                self.assertEqual(m["eval_gpqa-diamond_graded"], 2)
                self.assertEqual(m["eval_gpqa-diamond_repetition_collapse"], 1)
                self.assertEqual(m["eval_gpqa-diamond_truncated_thinking"], 1)
                self.assertEqual(m["eval_zebralogic_passed"], 1)
                self.assertAlmostEqual(m["eval_zebralogic_cell_accuracy_pct"], 100.0)

                # Paired comparison + Markdown policy labeling
                row_genie = {
                    "model": clover.key,
                    "model_display_name": clover.display_name,
                    "engine": "genie",
                    "variant": "baseline",
                    "display_name": "genie",
                    "dflash2": False,
                    "decoding_policy": {
                        "mode": "ar",
                        "width": 1,
                        "acceptance": "exact",
                        "verify_experts": 8,
                        "penalties": "off",
                        "label": "AR (width=1, exact, e=8, penalties=off)",
                    },
                    "metrics": {
                        "eval_gpqa-diamond_passed": 2,
                        "eval_gpqa-diamond_graded": 2,
                        "eval_gpqa-diamond_accuracy_pct": 100.0,
                        "eval_gpqa-diamond_repetition_collapse": 0,
                        "eval_gpqa-diamond_truncated_thinking": 0,
                        "eval_gpqa-diamond_cjk_drift": 0,
                        "eval_gpqa-diamond_empty_answer": 0,
                        "eval_zebralogic_passed": 1,
                        "eval_zebralogic_graded": 1,
                        "eval_zebralogic_accuracy_pct": 100.0,
                        "eval_zebralogic_cell_accuracy_pct": 100.0,
                        "eval_zebralogic_repetition_collapse": 0,
                        "eval_zebralogic_truncated_thinking": 0,
                        "eval_zebralogic_cjk_drift": 0,
                        "eval_zebralogic_empty_answer": 0,
                    },
                    "eval_items": {
                        "gpqa-diamond": [
                            {"item_id": "gpqa-diamond_0", "status": "graded", "passed": True},
                            {"item_id": "gpqa-diamond_1", "status": "graded", "passed": True},
                        ],
                        "zebralogic": [
                            {"item_id": "z1", "status": "graded", "passed": True},
                        ],
                    },
                }

                comps = compute_eval_paired_comparisons([row_genie, row_dllm])
                gpqa_comp = next(c for c in comps if c["suite"] == "gpqa-diamond")
                self.assertEqual(gpqa_comp["shared_count"], 2)
                self.assertAlmostEqual(gpqa_comp["delta_pp"], -50.0)

                md_path, json_path = write_outputs(
                    root / "out",
                    clover.display_name,
                    {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                    [row_genie, row_dllm],
                    (512,),
                    (4,),
                )
                md = md_path.read_text(encoding="utf-8")
                self.assertIn("entropy", md)
                self.assertIn("e=6", md)
                self.assertIn("e=8", md)
                self.assertIn("penalties=on", md)
                self.assertIn("penalties=off", md)
                self.assertIn("gpqa-diamond", md)
                self.assertIn("zebralogic", md)
                parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
                self.assertEqual(parsed_json["results"][1]["decoding_policy"]["verify_experts"], 6)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
