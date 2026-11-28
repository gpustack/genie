"""DFlash2 `--speculator` bundling and validation unit tests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from convert.convert.drive import convert_model
from convert.convert.speculator import SpeculatorError, bundle_speculator
from convert.convert.validate import validate_output

from .test_mixed_precision import _bf16_payload, _build_mini_vlm_checkpoint, _write_safetensors


def _build_speculator_dir(root: Path, *, include_config: bool = True, include_weights: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if include_config:
        (root / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "dflash2",
                    "architectures": ["DFlash2Drafter"],
                    "block_size": 16,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if include_weights:
        _write_safetensors(
            root / "model.safetensors",
            [("draft.weight", "BF16", (4, 64), _bf16_payload(256, 3))],
        )
    return root


class SpeculatorBundlingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.source = _build_mini_vlm_checkpoint(self.tmp / "src_model")

    def test_valid_speculator_bundles_into_out_and_records_in_profile(self):
        spec_dir = _build_speculator_dir(self.tmp / "dflash2_drafter")
        out = self.tmp / "out_with_spec"
        summary = convert_model(
            self.source,
            out,
            preset="q4",
            speculator=spec_dir,
            quantize_backend="stdlib",
        )

        self.assertTrue((out / "speculator" / "config.json").is_file())
        self.assertTrue((out / "speculator" / "model.safetensors").is_file())
        self.assertEqual(validate_output(out), ())

        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        self.assertIn("speculator", profile)
        self.assertEqual(profile["speculator"]["path"], "speculator")
        self.assertEqual(profile["speculator"]["source"], "dflash2_drafter")
        self.assertEqual(profile["speculator"]["model_type"], "dflash2")
        self.assertEqual(profile["speculator"]["safetensors_files"], ["model.safetensors"])
        self.assertEqual(summary["speculator"], profile["speculator"])
        # No absolute host path leaks into profile.json speculator metadata.
        self.assertNotIn(str(self.tmp), json.dumps(profile["speculator"]))

    def test_missing_config_or_weights_is_refused_before_writing_output(self):
        no_cfg = _build_speculator_dir(self.tmp / "bad_no_cfg", include_config=False)
        out1 = self.tmp / "out_no_cfg"
        with self.assertRaises(SpeculatorError) as caught:
            convert_model(
                self.source, out1, preset="q4", speculator=no_cfg, quantize_backend="stdlib"
            )
        self.assertIn("config.json", str(caught.exception))
        self.assertFalse(out1.exists())

        no_st = _build_speculator_dir(self.tmp / "bad_no_st", include_weights=False)
        out2 = self.tmp / "out_no_st"
        with self.assertRaises(SpeculatorError) as caught:
            convert_model(
                self.source, out2, preset="q4", speculator=no_st, quantize_backend="stdlib"
            )
        self.assertIn(".safetensors", str(caught.exception))
        self.assertFalse(out2.exists())

        with self.assertRaises(SpeculatorError):
            bundle_speculator(self.tmp / "nonexistent_dir", self.tmp / "out3")

    def test_validator_rejects_corrupted_bundled_speculator(self):
        spec_dir = _build_speculator_dir(self.tmp / "dflash2_ok")
        out = self.tmp / "out_corrupt_spec"
        convert_model(
            self.source, out, preset="q4", speculator=spec_dir, quantize_backend="stdlib"
        )
        self.assertEqual(validate_output(out), ())

        (out / "speculator" / "config.json").unlink()
        findings = validate_output(out)
        self.assertTrue(
            any("missing config.json" in f.detail for f in findings),
            f"expected missing speculator config finding, got: {findings}",
        )

    def test_hf_repo_speculator_lazily_uses_snapshot_download(self):
        spec_dir = _build_speculator_dir(self.tmp / "hf_spec_cache")
        fake_hub = mock.MagicMock()
        fake_hub.snapshot_download.return_value = str(spec_dir)
        out = self.tmp / "out_hf_spec"

        real_import = __import__("importlib").import_module

        def _fake_import(name):
            if name == "huggingface_hub":
                return fake_hub
            return real_import(name)

        with (
            mock.patch.dict(
                __import__("os").environ,
                {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""},
                clear=False,
            ),
            mock.patch("convert.convert.speculator.importlib.import_module", side_effect=_fake_import),
        ):
            convert_model(
                self.source,
                out,
                preset="q4",
                speculator="org/dflash2-drafter",
                quantize_backend="stdlib",
            )
        fake_hub.snapshot_download.assert_called_once_with(repo_id="org/dflash2-drafter")
        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["speculator"]["source"], "org/dflash2-drafter")
        self.assertEqual(validate_output(out), ())


if __name__ == "__main__":
    unittest.main()
