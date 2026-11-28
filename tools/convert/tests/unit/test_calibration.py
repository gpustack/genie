"""Calibration dataset presets, local files, and on-demand atomic cache tests.

Every test runs completely offline with mocked fetchers and temporary cache
directories. No network requests and no third-party imports occur.
"""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from convert.convert.calibration import (
    CACHE_ENV_VAR,
    CALIBRATION_PRESETS,
    CalibrationError,
    default_calibration_cache_dir,
    load_calibration_data,
    render_record_text,
)


class CalibrationCacheTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cache_dir = self.tmp / "cal_cache"
        self.addCleanup(self._tmp.cleanup)

    def test_all_four_named_presets_are_registered(self):
        for name in ("tulu3", "bartowski-v3", "pile-val", "neuralmagic"):
            self.assertIn(name, CALIBRATION_PRESETS)

    def test_preset_cache_miss_then_hit_avoids_second_download(self):
        calls: list[tuple[str, int]] = []

        def fake_fetcher(repo_id, splits, max_samples, fallback_url):
            calls.append((repo_id, max_samples))
            return [f"sample {i} from {repo_id}" for i in range(max_samples)], repo_id

        first = load_calibration_data(
            "tulu3", samples=4, cache_dir=self.cache_dir, fetcher=fake_fetcher
        )
        self.assertFalse(first.from_cache)
        self.assertEqual(first.preset, "tulu3")
        self.assertEqual(first.source, "allenai/tulu-3-sft-mixture")
        self.assertEqual(len(first.samples), 4)
        self.assertEqual(len(calls), 1)

        data_file = self.cache_dir / "tulu3-n4.jsonl"
        meta_file = self.cache_dir / "tulu3-n4.meta.json"
        self.assertTrue(data_file.is_file())
        self.assertTrue(meta_file.is_file())

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        self.assertEqual(meta["preset"], "tulu3")
        self.assertEqual(meta["samples"], 4)
        self.assertEqual(meta["source"], "allenai/tulu-3-sft-mixture")
        self.assertEqual(
            meta["sha256"], hashlib.sha256(data_file.read_bytes()).hexdigest()
        )

        # Second call MUST reuse cache with zero fetcher invocations!
        def forbidden_fetcher(*args, **kwargs):
            raise AssertionError("cache hit must not invoke fetcher")

        second = load_calibration_data(
            "tulu3", samples=4, cache_dir=self.cache_dir, fetcher=forbidden_fetcher
        )
        self.assertTrue(second.from_cache)
        self.assertEqual(second.samples, first.samples)
        self.assertEqual(second.sha256, first.sha256)

    def test_corrupted_cache_sha256_triggers_refetch(self):
        fetch_count = 0

        def fake_fetcher(repo_id, splits, max_samples, fallback_url):
            nonlocal fetch_count
            fetch_count += 1
            return [f"fresh {fetch_count} {i}" for i in range(max_samples)], repo_id

        load_calibration_data(
            "pile-val", samples=2, cache_dir=self.cache_dir, fetcher=fake_fetcher
        )
        self.assertEqual(fetch_count, 1)

        # Corrupt cached jsonl so SHA-256 no longer matches .meta.json.
        data_file = self.cache_dir / "pile-val-n2.jsonl"
        data_file.write_text('{"text": "tampered"}\n', encoding="utf-8")

        reloaded = load_calibration_data(
            "pile-val", samples=2, cache_dir=self.cache_dir, fetcher=fake_fetcher
        )
        self.assertFalse(reloaded.from_cache)
        self.assertEqual(fetch_count, 2)
        self.assertEqual(reloaded.samples, ("fresh 2 0", "fresh 2 1"))

    def test_hf_repo_spec_uses_sanitized_cache_key(self):
        def fake_fetcher(repo_id, splits, max_samples, fallback_url):
            return [f"row {i}" for i in range(max_samples)], repo_id

        ds = load_calibration_data(
            "hf:org/custom_ds",
            samples=3,
            cache_dir=self.cache_dir,
            fetcher=fake_fetcher,
        )
        self.assertFalse(ds.from_cache)
        self.assertIsNone(ds.preset)
        self.assertTrue((self.cache_dir / "hf-org-custom_ds-n3.jsonl").is_file())
        self.assertTrue((self.cache_dir / "hf-org-custom_ds-n3.meta.json").is_file())

    def test_local_txt_and_jsonl_files_load_without_network(self):
        txt_path = self.tmp / "local.txt"
        txt_path.write_text("First paragraph.\n\nSecond paragraph.\n\nThird.", encoding="utf-8")
        ds_txt = load_calibration_data(str(txt_path), samples=2)
        self.assertTrue(ds_txt.from_cache)
        self.assertEqual(ds_txt.samples, ("First paragraph.", "Second paragraph."))

        jsonl_path = self.tmp / "chat.jsonl"
        jsonl_path.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there!"},
                    ]
                }
            )
            + "\n"
            + json.dumps({"text": "Plain text row"})
            + "\n",
            encoding="utf-8",
        )
        ds_jsonl = load_calibration_data(str(jsonl_path), samples=5)
        self.assertEqual(
            ds_jsonl.samples,
            ("user: Hello\nassistant: Hi there!", "Plain text row"),
        )

    def test_render_record_text_handles_prompt_completion(self):
        self.assertEqual(
            render_record_text({"prompt": "Q:", "completion": "A."}),
            "Q:\nA.",
        )

    def test_env_var_overrides_default_cache_dir(self):
        custom = str(self.tmp / "env_root")
        with mock.patch.dict(os.environ, {CACHE_ENV_VAR: custom}):
            self.assertEqual(
                default_calibration_cache_dir(),
                Path(custom) / "calibration",
            )

    def test_error_paths(self):
        with self.assertRaises(CalibrationError):
            load_calibration_data("unknown-preset", samples=4, cache_dir=self.cache_dir)
        with self.assertRaises(CalibrationError):
            load_calibration_data(str(self.tmp / "missing.jsonl"), samples=4)
        with self.assertRaises(CalibrationError):
            load_calibration_data("tulu3", samples=0, cache_dir=self.cache_dir)


if __name__ == "__main__":
    unittest.main()
