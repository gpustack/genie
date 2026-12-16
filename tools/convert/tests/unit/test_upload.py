"""Hugging Face Hub upload, collection registration, token resolution, Inkling2-aligned model card, and safety tests.

All tests run purely offline with mocked `huggingface_hub.HfApi` and
`snapshot_download`. No network calls and no native runtimes are loaded.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from convert.cli import build_parser, main
from convert.convert.drive import convert_model
from convert.convert.upload import (
    UploadError,
    ensure_model_card,
    redact_token,
    render_model_card,
    resolve_hf_token,
    upload_model_dir,
    validate_collection_slug,
    validate_repo_id,
)

from .test_mixed_precision import _build_mini_vlm_checkpoint
from .test_speculator import _build_speculator_dir


class RepoIdAndTokenResolutionTest(unittest.TestCase):
    def test_validate_repo_id_accepts_owner_slash_name(self):
        self.assertEqual(
            validate_repo_id("thxcode/Qwen3.8-27B-Q4-Dynamic"),
            "thxcode/Qwen3.8-27B-Q4-Dynamic",
        )
        self.assertEqual(validate_repo_id("  org_1/model.v2  "), "org_1/model.v2")

    def test_validate_repo_id_rejects_malformed_shapes(self):
        for bad in (
            "",
            "   ",
            "just-a-name",
            "/abs/path",
            "a/b/c",
            "owner/",
            "/repo",
            "owner/bad repo",
            "../escape",
            "./local",
            "~/home",
            "owner/..",
            "owner\\repo",
        ):
            with self.subTest(repo_id=bad):
                with self.assertRaises(UploadError):
                    validate_repo_id(bad)

    def test_validate_collection_slug(self):
        self.assertEqual(validate_collection_slug("gpustack/genie"), "gpustack/genie")
        self.assertEqual(
            validate_collection_slug("  gpustack/genie-67abc123  "),
            "gpustack/genie-67abc123",
        )
        for bad in ("", "just-slug", "/abs/slug", "a/b/c", "gpustack/bad slug", "../x"):
            with self.subTest(slug=bad):
                with self.assertRaises(UploadError):
                    validate_collection_slug(bad)

    def test_token_resolution_precedence(self):
        env_both = {
            "HF_TOKEN": "env_hf_token",
            "HUGGING_FACE_HUB_TOKEN": "env_legacy_token",
        }
        with mock.patch.dict(os.environ, env_both, clear=True):
            self.assertEqual(resolve_hf_token("explicit_tok"), "explicit_tok")
            self.assertEqual(resolve_hf_token(None), "env_hf_token")
            self.assertEqual(resolve_hf_token("   "), "env_hf_token")

        with mock.patch.dict(
            os.environ, {"HUGGING_FACE_HUB_TOKEN": "env_legacy_token"}, clear=True
        ):
            self.assertEqual(resolve_hf_token(None), "env_legacy_token")

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(resolve_hf_token(None))


class ModelCardRenderingTest(unittest.TestCase):
    def test_inkling2_aligned_vlm_card_with_speculator(self):
        card = render_model_card(
            source_label="Qwen/Qwen4-35B-A3B",
            quantization={
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
                "overrides": {
                    "model.embed_tokens": {"bits": 8, "group_size": 64},
                    "lm_head": {"bits": 8, "group_size": 64},
                    "model.layers.0.self_attn.q_proj": {"bits": 6, "group_size": 64},
                },
            },
            method="rtn",
            preset="q4-dynamic",
            speculator={
                "path": "speculator",
                "source": "RadixArk/Qwen4-35B-A3B-Dflash2",
            },
            repo_id="gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            source_license="apache-2.0",
            source_license_link="https://www.apache.org/licenses/LICENSE-2.0",
            speculator_license="apache-2.0",
            speculator_license_link="https://www.apache.org/licenses/LICENSE-2.0",
            model_type="qwen4_moe",
            is_vlm=True,
            total_size=16 * (1024 ** 3),
            shard_count=7,
        )
        # YAML frontmatter checks matching gpustack/Inkling-2-Mini-MLX-4bit-dynamic/README.md.
        self.assertIn("library_name: mlx", card)
        self.assertIn("license: apache-2.0", card)
        self.assertIn("license_link: https://www.apache.org/licenses/LICENSE-2.0", card)
        self.assertIn("pipeline_tag: image-text-to-text", card)
        self.assertIn("base_model:\n  - Qwen/Qwen4-35B-A3B\n  - RadixArk/Qwen4-35B-A3B-Dflash2", card)
        self.assertIn("base_model_relation: quantized", card)
        for tag in (
            "  - gpustack",
            "  - genie",
            "  - mlx",
            "  - mlx-vlm",
            "  - qwen4_moe",
            "  - quantized",
            "  - mixed-precision",
            "  - dynamic-quantization",
            "  - 4-bit",
            "  - dflash2",
            "  - multimodal",
        ):
            self.assertIn(tag, card)

        # Tables & Usage sections.
        self.assertIn("## Original Models & License", card)
        self.assertIn("| Target Model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |", card)
        self.assertIn("| Speculative Drafter (`speculator/`) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |", card)
        self.assertIn("## Quantization Details (`4-bit dynamic`, preset `q4-dynamic`, ~16.00 GiB weights, 7 Shards)", card)
        self.assertIn("| **8-bit (`Q8G64`)** |", card)
        self.assertIn("| **6-bit (`Q6G64`)** |", card)
        self.assertIn("| **4-bit (`Q4G64`)** | Remaining quantized projections | base |", card)
        self.assertIn("## Usage (Recommended: Genie)", card)
        self.assertIn("npm install -g --ignore-scripts @gpustack/genie", card)
        self.assertIn("pnpm add -g --ignore-scripts @gpustack/genie", card)
        self.assertIn("genie serve --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic", card)
        self.assertIn("genie start --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic", card)

    def test_text_only_minicpm5_card_uses_text_generation_pipeline_and_genie(self):
        card = render_model_card(
            source_label="openbmb/MiniCPM5-15B-A2.5B",
            quantization={
                "mode": "affine",
                "bits": 8,
                "group_size": 64,
                "overrides": {
                    "model.embed_tokens": False,
                    "lm_head": False,
                },
            },
            method="rtn",
            preset="q8-dynamic",
            repo_id="gpustack/MiniCPM5-15B-A2.5B-MLX-8bit-dynamic",
            model_type="minicpm5_moe",
            is_vlm=False,
            total_size=15 * (1024 ** 3),
            shard_count=4,
        )
        self.assertIn("pipeline_tag: text-generation", card)
        self.assertIn("  - genie", card)
        self.assertIn("  - minicpm5_moe", card)
        self.assertNotIn("  - mlx-lm", card)
        self.assertNotIn("  - multimodal", card)
        self.assertIn("| **BF16 (unquantized)** |", card)
        self.assertIn("npm install -g --ignore-scripts @gpustack/genie", card)
        self.assertIn("genie serve --model-hf gpustack/MiniCPM5-15B-A2.5B-MLX-8bit-dynamic", card)


class UploadFlowAndSafetyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.source = _build_mini_vlm_checkpoint(self.tmp / "src_vlm")

    def test_bad_upload_repo_and_collection_fail_fast_before_creating_output(self):
        out = self.tmp / "out_fast_fail"
        with self.assertRaises(UploadError):
            convert_model(
                self.source,
                out,
                preset="q4",
                upload_repo="not-a-valid-repo-id",
                quantize_backend="stdlib",
            )
        self.assertFalse(out.exists())

        # --upload-collection without --upload-repo fails fast too.
        with self.assertRaises(UploadError):
            convert_model(
                self.source,
                out,
                preset="q4",
                upload_collection="gpustack/genie",
                quantize_backend="stdlib",
            )
        self.assertFalse(out.exists())

        # Malformed --upload-collection fails fast too.
        with self.assertRaises(UploadError):
            convert_model(
                self.source,
                out,
                preset="q4",
                upload_repo="gpustack/test-model",
                upload_collection="bad-slug-without-owner",
                quantize_backend="stdlib",
            )
        self.assertFalse(out.exists())

        # Same fast-fail via CLI.
        out_cli = self.tmp / "out_cli_fast_fail"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = main(
                [
                    "convert",
                    "--source",
                    str(self.source),
                    "--out",
                    str(out_cli),
                    "--upload-repo",
                    "bad/repo/extra",
                ]
            )
        self.assertEqual(code, 1)
        self.assertFalse(out_cli.exists())
        self.assertIn("invalid Hugging Face repo ID", stderr.getvalue())

    def test_validate_before_upload_gate_refuses_corrupt_output(self):
        out = self.tmp / "out_corrupt"
        convert_model(self.source, out, preset="q4", quantize_backend="stdlib")
        index_path = out / "index.json"
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        doc["metadata"]["total_size"] = 1
        index_path.write_text(json.dumps(doc), encoding="utf-8")

        fake_hub = mock.MagicMock()
        with mock.patch("convert.convert.upload.importlib.import_module", return_value=fake_hub):
            with self.assertRaises(UploadError) as caught:
                upload_model_dir(out, "org/model-q4", token="hf_secret_123")
        self.assertIn("failed validation", str(caught.exception))
        fake_hub.HfApi.assert_not_called()

    def test_missing_huggingface_hub_raises_actionable_error(self):
        out = self.tmp / "out_no_hub"
        convert_model(self.source, out, preset="q4", quantize_backend="stdlib")

        with mock.patch(
            "convert.convert.upload.importlib.import_module",
            side_effect=ImportError("No module named 'huggingface_hub'"),
        ):
            with self.assertRaises(UploadError) as caught:
                upload_model_dir(out, "org/model-q4")
        self.assertIn("pip install huggingface-hub", str(caught.exception))

    def test_end_to_end_upload_with_collection_creates_model_card_and_never_leaks_token(self):
        secret = "hf_SUPER_SECRET_TOKEN_987654321"
        spec_dir = _build_speculator_dir(self.tmp / "dflash2_drafter")
        out = self.tmp / "out_upload"

        fake_api = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.commit_url = "https://huggingface.co/owner/qwen-dynamic/commit/abc123"
        fake_api.upload_folder.return_value = fake_resp
        fake_hub = mock.MagicMock()
        fake_hub.HfApi.return_value = fake_api

        real_import = __import__("importlib").import_module

        def _fake_import(name):
            if name == "huggingface_hub":
                return fake_hub
            return real_import(name)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch("convert.convert.upload.importlib.import_module", side_effect=_fake_import),
            mock.patch("convert.cli.convert_model", wraps=convert_model),
            mock.patch(
                "convert.convert.drive.quantize_block",
                side_effect=lambda payload, shape, *, group_size, bits, pre_scales=None, backend="auto": __import__(
                    "convert.convert.quantize", fromlist=["quantize_block_stdlib"]
                ).quantize_block_stdlib(
                    payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
                ),
            ),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(
                [
                    "convert",
                    "--source",
                    str(self.source),
                    "--out",
                    str(out),
                    "--preset",
                    "q4-dynamic",
                    "--speculator",
                    str(spec_dir),
                    "--upload-repo",
                    "owner/qwen-dynamic",
                    "--upload-collection",
                    "gpustack/genie",
                    "--hf-token",
                    secret,
                    "--upload-private",
                    "--upload-commit-message",
                    "Initial dynamic upload",
                ]
            )

        self.assertEqual(code, 0, stderr.getvalue())
        fake_hub.HfApi.assert_called_once_with(token=secret)
        fake_api.create_repo.assert_called_once_with(
            repo_id="owner/qwen-dynamic",
            repo_type="model",
            exist_ok=True,
            private=True,
        )
        fake_api.upload_folder.assert_called_once_with(
            folder_path=str(out),
            repo_id="owner/qwen-dynamic",
            repo_type="model",
            commit_message="Initial dynamic upload",
        )
        fake_api.add_collection_item.assert_called_once_with(
            collection_slug="gpustack/genie",
            item_id="owner/qwen-dynamic",
            item_type="model",
            exists_ok=True,
        )

        # Model card README.md was created with Inkling2-aligned portable metadata.
        readme = out / "README.md"
        self.assertTrue(readme.is_file())
        card_text = readme.read_text(encoding="utf-8")
        self.assertIn("src_vlm", card_text)
        self.assertIn("  - gpustack", card_text)
        self.assertIn("  - genie", card_text)
        self.assertIn("pipeline_tag: image-text-to-text", card_text)
        self.assertIn("## Original Models & License", card_text)
        self.assertIn("## Quantization Details", card_text)
        self.assertIn("## Usage (Recommended: Genie)", card_text)
        self.assertIn("npm install -g --ignore-scripts @gpustack/genie", card_text)
        self.assertIn("genie serve --model-hf owner/qwen-dynamic", card_text)
        self.assertIn("q4-dynamic", card_text)
        self.assertIn("Speculator", card_text)
        # No host path and no token in README.md.
        self.assertNotIn(str(self.tmp), card_text)
        self.assertNotIn(secret, card_text)

        # Secret token MUST NOT appear in stdout, stderr, or ANY emitted text file.
        self.assertNotIn(secret, stdout.getvalue())
        self.assertNotIn(secret, stderr.getvalue())
        for path in out.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".md", ".jinja", ".txt"):
                self.assertNotIn(secret, path.read_text(encoding="utf-8"), str(path))

    def test_existing_readme_is_preserved_by_ensure_model_card(self):
        out = self.tmp / "out_existing_readme"
        out.mkdir()
        (out / "README.md").write_text("# Custom Card\n", encoding="utf-8")
        created = ensure_model_card(
            out,
            source_label="org/base",
            quantization={"mode": "affine", "bits": 4, "group_size": 64},
            method="rtn",
            preset="q4",
            repo_id="org/out",
        )
        self.assertFalse(created)
        self.assertEqual((out / "README.md").read_text(encoding="utf-8"), "# Custom Card\n")

    def test_hf_token_is_forwarded_to_gated_source_and_speculator_downloads(self):
        spec_dir = _build_speculator_dir(self.tmp / "spec_src")
        out = self.tmp / "out_gated"
        secret = "hf_GATED_TOKEN_42"

        fake_hub = mock.MagicMock()

        def _fake_download(repo_id, token=None):
            if repo_id == "gated/model":
                return str(self.source)
            if repo_id == "gated/speculator":
                return str(spec_dir)
            raise AssertionError(f"unexpected repo_id {repo_id}")

        fake_hub.snapshot_download.side_effect = _fake_download

        real_import = __import__("importlib").import_module

        def _fake_import(name):
            if name == "huggingface_hub":
                return fake_hub
            return real_import(name)

        with (
            mock.patch("convert.convert.drive.importlib.import_module", side_effect=_fake_import),
            mock.patch("convert.convert.speculator.importlib.import_module", side_effect=_fake_import),
        ):
            convert_model(
                "gated/model",
                out,
                preset="q4",
                speculator="gated/speculator",
                hf_token=secret,
                quantize_backend="stdlib",
            )

        fake_hub.snapshot_download.assert_any_call(repo_id="gated/model", token=secret)
        fake_hub.snapshot_download.assert_any_call(
            repo_id="gated/speculator", token=secret
        )

    def test_cli_parser_accepts_upload_and_collection_flags(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "convert",
                "--source",
                "org/model",
                "--out",
                "out",
                "--upload-repo",
                "me/model-q4",
                "--upload-collection",
                "gpustack/genie",
                "--hf-token",
                "tok",
                "--upload-private",
                "--upload-commit-message",
                "msg",
            ]
        )
        self.assertEqual(args.upload_repo, "me/model-q4")
        self.assertEqual(args.upload_collection, "gpustack/genie")
        self.assertEqual(args.hf_token, "tok")
        self.assertTrue(args.upload_private)
        self.assertEqual(args.upload_commit_message, "msg")

    def test_convert_always_emits_readme_without_upload_repo(self):
        out = self.tmp / "out_local_readme"
        convert_model(
            self.source,
            out,
            preset="q4-dynamic",
            preserve_sensitive="gates",
            quantize_backend="stdlib",
        )
        readme = out / "README.md"
        self.assertTrue(readme.is_file(), "convert_model must always emit README.md")
        card = readme.read_text(encoding="utf-8")
        self.assertIn("q4-dynamic", card)
        self.assertIn("gates", card)
        self.assertIn("genie serve --model <model-dir>", card)
        self.assertNotIn(str(self.tmp), card)

    def test_standalone_upload_subcommand_validates_updates_readme_and_uploads(self):
        out = self.tmp / "out_standalone_upload"
        convert_model(self.source, out, preset="q4-dynamic", quantize_backend="stdlib")
        self.assertTrue((out / "README.md").is_file())
        self.assertIn("--model <model-dir>", (out / "README.md").read_text(encoding="utf-8"))

        secret = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        fake_api = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.commit_url = "https://huggingface.co/gpustack/test-model/commit/deadbeef"
        fake_api.upload_folder.return_value = fake_resp
        fake_hub = mock.MagicMock()
        fake_hub.HfApi.return_value = fake_api

        real_import = __import__("importlib").import_module

        def _fake_import(name):
            if name == "huggingface_hub":
                return fake_hub
            return real_import(name)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch("convert.convert.upload.importlib.import_module", side_effect=_fake_import),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(
                [
                    "upload",
                    "--out",
                    str(out),
                    "--upload-repo",
                    "gpustack/test-model",
                    "--upload-collection",
                    "gpustack/genie",
                    "--private",
                    "--hf-token",
                    secret,
                ]
            )

        self.assertEqual(code, 0, stderr.getvalue())
        fake_hub.HfApi.assert_called_once_with(token=secret)
        fake_api.create_repo.assert_called_once_with(
            repo_id="gpustack/test-model",
            repo_type="model",
            exist_ok=True,
            private=True,
        )
        fake_api.upload_folder.assert_called_once()
        fake_api.add_collection_item.assert_called_once_with(
            collection_slug="gpustack/genie",
            item_id="gpustack/test-model",
            item_type="model",
            exists_ok=True,
        )
        # Placeholder README.md was specialized to the target repo ID.
        card = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("genie serve --model-hf gpustack/test-model", card)
        self.assertNotIn(secret, card)
        self.assertNotIn(secret, stdout.getvalue())
        self.assertNotIn(secret, stderr.getvalue())

        # Corrupt output is refused by standalone upload before touching Hub.
        index_path = out / "index.json"
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        doc["metadata"]["total_size"] = 1
        index_path.write_text(json.dumps(doc), encoding="utf-8")
        fake_hub.reset_mock()
        err2 = io.StringIO()
        with (
            mock.patch("convert.convert.upload.importlib.import_module", side_effect=_fake_import),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(err2),
        ):
            code2 = main(
                [
                    "upload",
                    "--out",
                    str(out),
                    "--upload-repo",
                    "gpustack/test-model",
                ]
            )
        self.assertEqual(code2, 1)
        self.assertIn("failed validation", err2.getvalue())
        fake_hub.HfApi.assert_not_called()

    def test_redact_token_scrubs_arbitrary_hf_token_substrings(self):
        leaked = "401 Unauthorized for token hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456 on hub"
        self.assertEqual(
            redact_token(leaked, None),
            "401 Unauthorized for token [REDACTED] on hub",
        )
        both = "explicit=custom_secret_val and env=hf_0123456789abcdef0123"
        self.assertEqual(
            redact_token(both, "custom_secret_val"),
            "explicit=[REDACTED] and env=[REDACTED]",
        )
        # Short strings are not falsely scrubbed.
        self.assertEqual(redact_token("prefix hf_short123 ok", None), "prefix hf_short123 ok")

    def test_source_repo_and_speculator_source_repo_populate_base_model_links(self):
        spec_dir = _build_speculator_dir(self.tmp / "spec_local")
        out = self.tmp / "out_local_with_source_repo"
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(
                [
                    "convert",
                    "--source",
                    str(self.source),
                    "--out",
                    str(out),
                    "--preset",
                    "q4-dynamic",
                    "--speculator",
                    str(spec_dir),
                    "--source-repo",
                    "Blackfrost-AI/Cyber-Frost-35B",
                    "--speculator-source-repo",
                    "Blackfrost-AI/Cyber-Frost-35B-DFlash2",
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        card = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("base_model:\n  - Blackfrost-AI/Cyber-Frost-35B\n  - Blackfrost-AI/Cyber-Frost-35B-DFlash2", card)
        self.assertIn("base_model_relation: quantized", card)
        self.assertIn(
            "[Blackfrost-AI/Cyber-Frost-35B](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B)",
            card,
        )
        self.assertIn(
            "[Blackfrost-AI/Cyber-Frost-35B-DFlash2](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2)",
            card,
        )
        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(
            profile["speculator"]["source"], "Blackfrost-AI/Cyber-Frost-35B-DFlash2"
        )

        # --speculator-source-repo without --speculator / --bundle-drafter is refused.
        out_bad = self.tmp / "out_bad_spec_source"
        err2 = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err2):
            code2 = main(
                [
                    "convert",
                    "--source",
                    str(self.source),
                    "--out",
                    str(out_bad),
                    "--preset",
                    "q4",
                    "--speculator-source-repo",
                    "Blackfrost-AI/Cyber-Frost-35B-DFlash2",
                ]
            )
        self.assertEqual(code2, 1)
        self.assertIn("--speculator-source-repo requires", err2.getvalue())

    def test_speculator_source_repo_does_not_clobber_bundle_drafter_source(self):
        spec_dir = _build_speculator_dir(self.tmp / "spec_primary")
        drafter_dir = _build_speculator_dir(self.tmp / "Local-DFlash2-Drafter")
        out = self.tmp / "out_both_spec_and_drafter"
        convert_model(
            self.source,
            out,
            preset="q4-dynamic",
            speculator=spec_dir,
            bundle_drafter=drafter_dir,
            speculator_source_repo="org/Primary-Speculator",
            quantize_backend="stdlib",
        )
        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        index = json.loads((out / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["speculator"]["source"], "org/Primary-Speculator")
        self.assertEqual(profile["drafter"]["source"], "Local-DFlash2-Drafter")
        self.assertEqual(index["metadata"]["drafter"]["source"], "Local-DFlash2-Drafter")

    def test_prepare_model_card_raises_upload_error_on_malformed_json(self):
        from convert.convert.upload import _prepare_model_card_for_upload

        out = self.tmp / "out_malformed_profile"
        convert_model(self.source, out, preset="q4", quantize_backend="stdlib")
        (out / "README.md").unlink()
        (out / "profile.json").write_text("{not valid json", encoding="utf-8")

        with self.assertRaises(UploadError) as caught:
            _prepare_model_card_for_upload(out, "org/model-q4")
        self.assertIn("profile.json is unreadable", str(caught.exception))

        fake_hub = mock.MagicMock()
        with mock.patch("convert.convert.upload.importlib.import_module", return_value=fake_hub):
            with self.assertRaises(UploadError) as caught_upload:
                upload_model_dir(out, "org/model-q4", token="hf_secret_123")
        self.assertIn("profile.json is unreadable", str(caught_upload.exception))
        fake_hub.HfApi.assert_not_called()

    def test_awq_method_and_preserve_sensitive_fallback_in_model_card(self):
        from convert.convert.awq import AwqPlan
        from convert.convert.upload import _prepare_model_card_for_upload

        out = self.tmp / "out_awq_card"
        norm_key = "model.language_model.layers.0.input_layernorm.weight"
        proj_key = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        scales = tuple(2.0 if i < 8 else 0.8 for i in range(64))
        plan = AwqPlan(
            norm_scales={norm_key: scales},
            weight_scales={proj_key: scales},
            summary={"groups_calibrated": 1, "mean_alpha": 0.5},
        )
        convert_model(
            self.source,
            out,
            preset="q4-dynamic",
            method="awq",
            awq_plan=plan,
            preserve_sensitive="gates",
            quantize_backend="stdlib",
        )
        profile_path = out / "profile.json"
        profile_doc = json.loads(profile_path.read_text(encoding="utf-8"))
        self.assertEqual(profile_doc["method"], "awq")

        # Legacy/partial profile_doc dict missing preserve_sensitive falls back to index.json metadata.
        del profile_doc["preserve_sensitive"]
        profile_path.write_text(json.dumps(profile_doc), encoding="utf-8")
        (out / "README.md").unlink()
        _prepare_model_card_for_upload(out, "org/model-awq")
        card = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("awq", card.lower())
        self.assertNotIn("**Method:** `rtn`", card)
        self.assertIn("gates", card)

        # profile_doc == null (None) also falls back cleanly to index.json metadata and default method.
        profile_path.write_text("null", encoding="utf-8")
        (out / "README.md").unlink()
        _prepare_model_card_for_upload(out, "org/model-awq")
        card_null = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("gates", card_null)


if __name__ == "__main__":
    unittest.main()
