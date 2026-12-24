"""Deterministic unit tests for PII scanning and bundle metadata auditing."""

from __future__ import annotations

import copy
import unittest

from report.audit import (
    ALLOWED_NOT_REPORTED,
    audit_bundle,
    parse_not_reported_fields,
    scan_bundle_for_leaks,
)

VALID_WEIGHTS_HASH = "a" * 64


def _make_valid_bundle() -> dict:
    return {
        "formatVersion": "2",
        "runs": [
            {
                "runId": "run-001",
                "engine": "Genie",
                "engineBackend": "Metal",
                "engineVersion": "0.5.0",
                "weightsHash": VALID_WEIGHTS_HASH,
                "quant": "4bit-dynamic",
                "contextLength": 262144,
                "passed": True,
                "activeSeconds": 120.5,
                "tokensPerSecond": 118.4,
            }
        ],
    }


class TestPiiScanner(unittest.TestCase):
    def test_clean_bundle_has_zero_leaks(self) -> None:
        clean_text = (
            '{"formatVersion":"2","engine":"Genie","repo":"gpustack/Qwen4@abcdef1234",'
            '"weightsHash":"' + VALID_WEIGHTS_HASH + '"}'
        )
        self.assertEqual(scan_bundle_for_leaks(clean_text), [])

    def test_rejects_macos_and_linux_home_paths(self) -> None:
        mac_text = '{"path": "/Users/' + 'alice/cache/model"}'
        linux_text = '{"path": "/home/' + 'bob/cache/model"}'
        mac_leaks = scan_bundle_for_leaks(mac_text)
        linux_leaks = scan_bundle_for_leaks(linux_text)
        self.assertTrue(any("home_path_macos" in f for f in mac_leaks))
        self.assertTrue(any("home_path_linux" in f for f in linux_leaks))

    def test_rejects_local_claude_paths(self) -> None:
        text = '{"note": "saved under .claude/' + 'handoffs/report.md"}'
        leaks = scan_bundle_for_leaks(text)
        self.assertTrue(any("local_claude_path" in f for f in leaks))

    def test_rejects_email_addresses(self) -> None:
        text = '{"author": "researcher@example.invalid"}'
        leaks = scan_bundle_for_leaks(text)
        self.assertTrue(any("email_address" in f for f in leaks))

    def test_rejects_bearer_and_api_tokens_without_echoing_secret(self) -> None:
        secret_bearer = "Bearer super-secret-placeholder-value-9999"
        secret_hf = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz"
        secret_sk = "sk-ant-" + "0123456789abcdef012345"
        secret_assign = "upload_token=dmx_live_secret_placeholder_1234"
        for sample in (secret_bearer, secret_hf, secret_sk, secret_assign):
            leaks = scan_bundle_for_leaks(sample)
            self.assertTrue(leaks, f"expected leak for pattern: {sample[:10]}...")
            for finding in leaks:
                self.assertNotIn("super-secret-placeholder", finding)
                self.assertNotIn("AbCdEfGhIjKlMnOpQrStUvWxYz", finding)
                self.assertNotIn("0123456789abcdef012345", finding)
                self.assertNotIn("dmx_live_secret_placeholder_1234", finding)


class TestBundleAudit(unittest.TestCase):
    def test_valid_bundle_with_kv_cache_dtype_not_reported_passes(self) -> None:
        bundle = _make_valid_bundle()
        cli_out = "Wrote dry-run bundle.\nnot reported: kvCacheDtype\n"
        result = audit_bundle(
            bundle,
            expected_engine="Genie",
            expected_backend="Metal",
            expected_version="0.5.0",
            expected_quant="4bit-dynamic",
            expected_weights_hash=VALID_WEIGHTS_HASH,
            cli_output=cli_out,
            eval_slug="pepper-grinder",
            model_id="gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
        )
        self.assertTrue(result.ok, f"unexpected errors: {result.errors} {result.pii_leaks}")
        self.assertEqual(result.format_version, "2")
        self.assertEqual(result.engine, "Genie")
        self.assertEqual(result.engine_backend, "Metal")
        self.assertEqual(result.engine_version, "0.5.0")
        self.assertEqual(result.weights_hash, VALID_WEIGHTS_HASH)
        self.assertEqual(result.quant, "4bit-dynamic")
        self.assertEqual(result.context_length, 262144)
        self.assertEqual(result.not_reported, ["kvCacheDtype"])
        self.assertEqual(ALLOWED_NOT_REPORTED, frozenset({"kvCacheDtype"}))

    def test_rejects_missing_format_version(self) -> None:
        bundle = _make_valid_bundle()
        del bundle["formatVersion"]
        result = audit_bundle(bundle)
        self.assertFalse(result.ok)
        self.assertTrue(any("formatVersion" in e for e in result.errors))

    def test_rejects_invalid_or_missing_weights_hash(self) -> None:
        for bad_hash in ("", "not-hex", "a" * 63, "g" * 64, None):
            bundle = _make_valid_bundle()
            bundle["runs"][0]["weightsHash"] = bad_hash
            result = audit_bundle(bundle)
            self.assertFalse(result.ok, f"expected rejection for weightsHash={bad_hash!r}")
            self.assertTrue(any("weightsHash" in e for e in result.errors))

    def test_rejects_missing_quant_and_mismatched_expectations(self) -> None:
        bundle = _make_valid_bundle()
        bundle["runs"][0]["quant"] = ""
        result = audit_bundle(bundle)
        self.assertFalse(result.ok)
        self.assertTrue(any("quant" in e for e in result.errors))

        bundle2 = _make_valid_bundle()
        result2 = audit_bundle(
            bundle2,
            expected_engine="Genie",
            expected_backend="Metal",
            expected_version="0.6.0",
            expected_quant="5bit-dynamic",
            expected_weights_hash="b" * 64,
        )
        self.assertFalse(result2.ok)
        self.assertTrue(any("engineVersion mismatch" in e for e in result2.errors))
        self.assertTrue(any("quant mismatch" in e for e in result2.errors))
        self.assertTrue(any("weightsHash mismatch" in e for e in result2.errors))

    def test_rejects_non_positive_context_length(self) -> None:
        bundle = _make_valid_bundle()
        bundle["runs"][0]["contextLength"] = 0
        result = audit_bundle(bundle)
        self.assertFalse(result.ok)
        self.assertTrue(any("contextLength" in e for e in result.errors))

    def test_rejects_disallowed_not_reported_fields(self) -> None:
        bundle = _make_valid_bundle()
        cli_out = "not reported: kvCacheDtype, weightsHash, quant\n"
        result = audit_bundle(bundle, cli_output=cli_out)
        self.assertFalse(result.ok)
        self.assertTrue(any("disallowed fields" in e for e in result.errors))
        self.assertIn("weightsHash", result.not_reported)
        self.assertIn("quant", result.not_reported)

        bundle_json_nr = copy.deepcopy(bundle)
        bundle_json_nr["notReported"] = ["kvCacheDtype", "quant"]
        result_json = audit_bundle(bundle_json_nr)
        self.assertFalse(result_json.ok)
        self.assertTrue(any("quant" in e for e in result_json.errors))

    def test_rejects_bundle_containing_pii_leak(self) -> None:
        bundle = _make_valid_bundle()
        bundle["runs"][0]["notes"] = "cached at /Users/" + "alice/weights"
        result = audit_bundle(bundle)
        self.assertFalse(result.ok)
        self.assertTrue(result.pii_leaks)

    def test_valid_format8_stack_bundle_passes(self) -> None:
        bundle = {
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
                    "key": "run-key-01",
                    "passed": True,
                    "activeSeconds": 245.2,
                    "tokensPerSecond": 122.7,
                    "stack": {
                        "engine": "Genie",
                        "engineBackend": "Metal",
                        "engineVersion": "0.8.0",
                        "model": "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                        "weightsHash": VALID_WEIGHTS_HASH,
                        "quant": "4bit-dynamic",
                        "contextLength": 262144,
                        "kvCacheDtype": None,
                    },
                }
            ],
        }
        result = audit_bundle(
            bundle,
            expected_engine="Genie",
            expected_backend="Metal",
            expected_version="0.8.0",
            expected_quant="4bit-dynamic",
            expected_weights_hash=VALID_WEIGHTS_HASH,
            eval_slug="pepper-grinder",
            model_id="gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
        )
        self.assertTrue(result.ok, f"unexpected errors: {result.errors} {result.pii_leaks}")
        self.assertEqual(result.format_version, "8")
        self.assertEqual(result.engine, "Genie")
        self.assertEqual(result.engine_backend, "Metal")
        self.assertEqual(result.engine_version, "0.8.0")
        self.assertEqual(result.weights_hash, VALID_WEIGHTS_HASH)
        self.assertEqual(result.quant, "4bit-dynamic")
        self.assertEqual(result.context_length, 262144)

    def test_cli_allow_paths_permits_local_cli_echo_but_keeps_bundle_strict(self) -> None:
        weights_path = "/Users/" + "alice/.cache/huggingface/hub/models--org--m/snapshots/abc"
        out_path = "/Users/" + "alice/out/bundle.json"
        bundle = _make_valid_bundle()
        cli_out = f"Using --weights-dir {weights_path}\nWrote {out_path}\nnot reported: kvCacheDtype\n"

        # Clean bundle + allowlisted local CLI paths passes.
        ok_res = audit_bundle(
            bundle,
            expected_engine="Genie",
            expected_backend="Metal",
            expected_version="0.5.0",
            expected_quant="4bit-dynamic",
            cli_output=cli_out,
            cli_allow_paths=(weights_path,),
            bundle_path=out_path,
        )
        self.assertTrue(ok_res.ok, f"unexpected failure: {ok_res.pii_leaks} {ok_res.errors}")

        # Same path leaked inside the uploaded bundle JSON MUST still fail.
        leaked_bundle = _make_valid_bundle()
        leaked_bundle["runs"][0]["notes"] = weights_path
        bad_res = audit_bundle(
            leaked_bundle,
            expected_engine="Genie",
            expected_backend="Metal",
            expected_version="0.5.0",
            expected_quant="4bit-dynamic",
            cli_output=cli_out,
            cli_allow_paths=(weights_path,),
            bundle_path=out_path,
        )
        self.assertFalse(bad_res.ok)
        self.assertTrue(any("home_path_macos" in leak for leak in bad_res.pii_leaks))

    def test_parse_not_reported_bulleted_output(self) -> None:
        cli_out = "Summary:\nnot reported:\n  - kvCacheDtype\n  - weightsHash\nDone\n"
        parsed = parse_not_reported_fields(cli_output=cli_out)
        self.assertEqual(parsed, ["kvCacheDtype", "weightsHash"])


if __name__ == "__main__":
    unittest.main()
