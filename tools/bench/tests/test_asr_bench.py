"""Unit and mock-server integration tests for ASR benchmark suites (`asr_eval.py`)."""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

import run as bench_run  # noqa: E402
from bench.asr_eval import (  # noqa: E402
    ASR_ANTI_COLLAPSE_TOLERANCES,
    ASR_SAMPLES_COMMIT,
    ASR_SAMPLES_NANO_COMMIT,
    ASR_SAMPLES_REPO,
    ASR_SUPPORTED_LANGUAGES,
    CJK_CER_LANGUAGES,
    FLEURS_DATASET_COMMIT,
    FLEURS_LOCALE_TO_ISO,
    ISO_TO_FLEURS_LOCALE,
    OPEN_ASR_DATASET_COMMIT,
    OPEN_ASR_SUBSETS,
    PINNED_ASR_DATASETS,
    SILENCE_HALLUCINATION_MAX_PCT,
    compare_asr_variant_against_bf16,
    edit_distance,
    generate_silence_probes,
    iter_stratified_parquet_rows,
    load_asr_samples,
    make_noise_wav_bytes,
    make_silence_wav_bytes,
    normalize_asr_text,
    resolve_fleurs_iso,
    resolve_fleurs_locale,
    run_asr_perf_suite,
    run_asr_samples_suite,
    run_asr_silence_suite,
    run_fleurs_suite,
    run_open_asr_suite,
    score_asr_error_rate,
    score_word_timestamps,
    select_stratified_row_groups,
    send_audio_alignment,
    send_audio_transcription,
    summarize_asr_error_rates,
    summarize_word_timestamp_scores,
    tokenize_for_error_rate,
    wav_duration_s,
)
from bench.config import (  # noqa: E402
    ASR_SUITES,
    BenchConfig,
    BenchPaths,
    MODEL_CATALOG,
)
from bench.models import prepare_drafts  # noqa: E402
from bench.parquet_stdlib import (  # noqa: E402
    CODEC_UNCOMPRESSED,
    ENC_PLAIN,
    PAGE_DATA,
    PARQUET_MAGIC,
    PTYPE_BYTE_ARRAY,
    PTYPE_INT64,
    ParquetFileMeta,
    ParquetRowGroupMeta,
    REP_REQUIRED,
    read_parquet_metadata,
    read_parquet_row_group,
)
from bench.report import render_markdown, render_multi_model_markdown  # noqa: E402
from bench.runner import partition_suites_for_model, plan_arms  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal Thrift Compact writer for synthetic multi-row-group Parquet files
# ---------------------------------------------------------------------------


def _tc_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _tc_zigzag(n: int) -> bytes:
    return _tc_varint((n << 1) ^ (n >> 63))


def _tc_field_hdr(prev_id: int, fid: int, ftype: int) -> bytes:
    delta = fid - prev_id
    if 0 < delta <= 15:
        return bytes([(delta << 4) | ftype])
    return bytes([ftype]) + _tc_zigzag(fid)


def _tc_struct(fields: list[tuple[int, int, bytes]]) -> bytes:
    out = bytearray()
    prev = 0
    for fid, ftype, payload in fields:
        out.extend(_tc_field_hdr(prev, fid, ftype))
        out.extend(payload)
        prev = fid
    out.append(0)
    return bytes(out)


def _tc_list(elem_type: int, elems: list[bytes]) -> bytes:
    n = len(elems)
    hdr = bytes([(n << 4) | elem_type]) if n < 15 else bytes([0xF0 | elem_type]) + _tc_varint(n)
    return hdr + b"".join(elems)


def _tc_bin(b: bytes) -> bytes:
    return _tc_varint(len(b)) + b


def _encode_data_page(payload: bytes, nvals: int) -> bytes:
    dph = _tc_struct([
        (1, 5, _tc_zigzag(nvals)),
        (2, 5, _tc_zigzag(ENC_PLAIN)),
        (3, 5, _tc_zigzag(ENC_PLAIN)),
        (4, 5, _tc_zigzag(ENC_PLAIN)),
    ])
    ph = _tc_struct([
        (1, 5, _tc_zigzag(PAGE_DATA)),
        (2, 5, _tc_zigzag(len(payload))),
        (3, 5, _tc_zigzag(len(payload))),
        (5, 12, dph),
    ])
    return ph + payload


def _build_multi_rg_parquet(row_groups: list[list[dict[str, int | bytes]]]) -> bytes:
    """Build a valid multi-row-group Parquet file with columns `(id: int64, text: utf8)`."""

    buf = bytearray(PARQUET_MAGIC)
    rg_structs: list[bytes] = []
    total_rows = 0

    for rg_rows in row_groups:
        n = len(rg_rows)
        total_rows += n
        col_chunks: list[bytes] = []

        # Column 1: id (INT64)
        id_off = len(buf)
        id_raw = b"".join(struct.pack("<q", int(r["id"])) for r in rg_rows)
        id_page = _encode_data_page(id_raw, n)
        buf.extend(id_page)
        id_cm = _tc_struct([
            (1, 5, _tc_zigzag(PTYPE_INT64)),
            (2, 9, _tc_list(5, [_tc_zigzag(ENC_PLAIN)])),
            (3, 9, _tc_list(8, [_tc_bin(b"id")])),
            (4, 5, _tc_zigzag(CODEC_UNCOMPRESSED)),
            (5, 6, _tc_zigzag(n)),
            (6, 6, _tc_zigzag(len(id_page))),
            (7, 6, _tc_zigzag(len(id_page))),
            (9, 6, _tc_zigzag(id_off)),
        ])
        col_chunks.append(_tc_struct([(2, 6, _tc_zigzag(id_off)), (3, 12, id_cm)]))

        # Column 2: text (UTF8 BYTE_ARRAY)
        tx_off = len(buf)
        tx_parts = []
        for r in rg_rows:
            raw = r["text"] if isinstance(r["text"], bytes) else str(r["text"]).encode("utf-8")
            tx_parts.append(struct.pack("<I", len(raw)) + raw)
        tx_page = _encode_data_page(b"".join(tx_parts), n)
        buf.extend(tx_page)
        tx_cm = _tc_struct([
            (1, 5, _tc_zigzag(PTYPE_BYTE_ARRAY)),
            (2, 9, _tc_list(5, [_tc_zigzag(ENC_PLAIN)])),
            (3, 9, _tc_list(8, [_tc_bin(b"text")])),
            (4, 5, _tc_zigzag(CODEC_UNCOMPRESSED)),
            (5, 6, _tc_zigzag(n)),
            (6, 6, _tc_zigzag(len(tx_page))),
            (7, 6, _tc_zigzag(len(tx_page))),
            (9, 6, _tc_zigzag(tx_off)),
        ])
        col_chunks.append(_tc_struct([(2, 6, _tc_zigzag(tx_off)), (3, 12, tx_cm)]))

        rg_byte_size = len(id_page) + len(tx_page)
        rg_structs.append(_tc_struct([
            (1, 9, _tc_list(12, col_chunks)),
            (2, 6, _tc_zigzag(rg_byte_size)),
            (3, 6, _tc_zigzag(n)),
        ]))

    schema = [
        _tc_struct([(4, 8, _tc_bin(b"schema")), (5, 5, _tc_zigzag(2))]),
        _tc_struct([
            (1, 5, _tc_zigzag(PTYPE_INT64)),
            (3, 5, _tc_zigzag(REP_REQUIRED)),
            (4, 8, _tc_bin(b"id")),
        ]),
        _tc_struct([
            (1, 5, _tc_zigzag(PTYPE_BYTE_ARRAY)),
            (3, 5, _tc_zigzag(REP_REQUIRED)),
            (4, 8, _tc_bin(b"text")),
            (6, 5, _tc_zigzag(0)),  # UTF8
        ]),
    ]
    footer = _tc_struct([
        (1, 5, _tc_zigzag(1)),
        (2, 9, _tc_list(12, schema)),
        (3, 6, _tc_zigzag(total_rows)),
        (4, 9, _tc_list(12, rg_structs)),
    ])
    buf.extend(footer)
    buf.extend(struct.pack("<I", len(footer)))
    buf.extend(PARQUET_MAGIC)
    return bytes(buf)


# ---------------------------------------------------------------------------
# Mock OpenAI / Cohere audio HTTP server
# ---------------------------------------------------------------------------


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, list[str]], dict[str, tuple[str, bytes]]]:
    msg = BytesParser(policy=email_default_policy).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    )
    fields: dict[str, list[str]] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if not name:
            continue
        if filename is not None:
            files[name] = (filename, payload)
        else:
            fields.setdefault(name, []).append(payload.decode("utf-8", errors="replace"))
    return fields, files


def _make_mock_audio_server(handler_state: dict) -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            fields, files = _parse_multipart(ctype, raw)
            handler_state.setdefault("requests", []).append({
                "path": self.path,
                "fields": fields,
                "file_names": {k: v[0] for k, v in files.items()},
                "file_sizes": {k: len(v[1]) for k, v in files.items()},
            })

            if handler_state.get("force_status"):
                code = int(handler_state["force_status"])
                payload = json.dumps({"error": "forced error"}).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path == "/v1/audio/transcriptions":
                resp_fmt = (fields.get("response_format") or ["json"])[0]
                ts_res = (fields.get("timestamp_resolution") or ["10ms"])[0]
                fn = files.get("file", ("", b""))[0]
                text = handler_state.get("transcription_text", "hello world")
                if "silence" in fn and not handler_state.get("hallucinate_silence"):
                    text = ""
                if resp_fmt == "text":
                    payload = text.encode("utf-8")
                    out_ct = "text/plain; charset=utf-8"
                elif resp_fmt == "verbose_json":
                    words = handler_state.get(
                        f"words_{ts_res}",
                        [
                            {"word": "hello", "start": 0.10, "end": 0.50},
                            {"word": "world", "start": 0.52, "end": 0.90},
                        ],
                    )
                    payload = json.dumps({
                        "task": "transcribe",
                        "language": (fields.get("language") or ["unknown"])[0],
                        "duration": 1.0,
                        "text": text,
                        "words": words if text else [],
                        "segments": [],
                    }).encode("utf-8")
                    out_ct = "application/json"
                else:
                    payload = json.dumps({"text": text}).encode("utf-8")
                    out_ct = "application/json"
            elif self.path == "/v1/audio/alignments":
                words = handler_state.get(
                    "align_words",
                    [
                        {"word": "hello", "start": 0.10, "end": 0.50},
                        {"word": "world", "start": 0.52, "end": 0.90},
                    ],
                )
                payload = json.dumps({
                    "words": words,
                    "unaligned_words": [],
                    "alignment_error": None,
                    "duration": 1.0,
                }).encode("utf-8")
                out_ct = "application/json"
            else:
                self.send_response(404)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Type", out_ct)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


class _FakeTable:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    def to_pylist(self) -> list[dict]:
        return list(self._rows)


class _FakeRowGroupMeta:
    def __init__(self, num_rows: int) -> None:
        self.num_rows = num_rows
        self.total_byte_size = num_rows * 128


class _FakeMetadata:
    def __init__(self, rgs: list[list[dict]]) -> None:
        self.num_row_groups = len(rgs)
        self.num_rows = sum(len(g) for g in rgs)
        self._rgs = [_FakeRowGroupMeta(len(g)) for g in rgs]

    def row_group(self, idx: int) -> _FakeRowGroupMeta:
        return self._rgs[idx]


class _FakeParquetFile:
    def __init__(self, path: Path, rgs: list[list[dict]], log: list[tuple[str, int, list[str] | None]]) -> None:
        self._path = path
        self._rgs = rgs
        self._log = log
        self.metadata = _FakeMetadata(rgs)
        self.schema_arrow = type("Schema", (), {"names": list(rgs[0][0].keys()) if rgs and rgs[0] else []})()

    def read_row_group(self, idx: int, columns: list[str] | None = None) -> _FakeTable:
        self._log.append((self._path.name, idx, columns))
        rows = self._rgs[idx]
        if columns is not None:
            rows = [{c: r[c] for c in columns if c in r} for r in rows]
        return _FakeTable(rows)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestAsrCatalogAndManifests(unittest.TestCase):
    def test_catalog_registration_and_repos(self) -> None:
        expected = {
            "cohere-transcribe-2.0-nano": (
                "CohereLabs/cohere-transcribe-2.0-nano",
                "gpustack/Cohere-Transcribe-2.0-Nano-MLX-{q}-dynamic",
            ),
            "cohere-transcribe-2.0": (
                "CohereLabs/cohere-transcribe-2.0",
                "gpustack/Cohere-Transcribe-2.0-MLX-{q}-dynamic",
            ),
        }
        for key, (base_repo, q_tmpl) in expected.items():
            spec = MODEL_CATALOG[key]
            self.assertTrue(spec.is_asr_model)
            self.assertFalse(spec.is_decision_model)
            self.assertEqual(spec.base_repo, base_repo)
            self.assertEqual(spec.default_suites, ASR_SUITES)
            for q in ("4bit", "5bit", "8bit"):
                self.assertEqual(spec.resolve_mlx_repo(f"{q}-dynamic"), q_tmpl.format(q=q))
            self.assertIsNone(spec.unsupported_engine_reason("genie"))
            self.assertIsNotNone(spec.unsupported_engine_reason("llama.cpp"))
            self.assertIsNotNone(spec.unsupported_engine_reason("mlx-lm"))

    def test_pinned_manifest_commits(self) -> None:
        self.assertEqual(ASR_SAMPLES_REPO, "CohereLabs/cohere-transcribe-2.0")
        self.assertEqual(ASR_SAMPLES_COMMIT, "e7a14c47621a0b2f905fe22e42f601ac0e218201")
        self.assertEqual(ASR_SAMPLES_NANO_COMMIT, "d99838e261282b5198596c33d7a106ca66230ff0")
        self.assertEqual(OPEN_ASR_DATASET_COMMIT, "de79e57adf9983993bcc72586d7313460825f5eb")
        self.assertEqual(FLEURS_DATASET_COMMIT, "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
        self.assertEqual(
            OPEN_ASR_SUBSETS,
            ("ami", "earnings22", "gigaspeech", "spgispeech", "urgent2024", "voxpopuli"),
        )
        self.assertEqual(PINNED_ASR_DATASETS["asr-samples"].revision, ASR_SAMPLES_COMMIT)
        self.assertEqual(PINNED_ASR_DATASETS["open-asr"].revision, OPEN_ASR_DATASET_COMMIT)
        self.assertEqual(PINNED_ASR_DATASETS["fleurs"].revision, FLEURS_DATASET_COMMIT)

        # Download URLs must use pinned commit SHAs, never mutable `/resolve/main/`.
        with tempfile.TemporaryDirectory() as tmp:
            downloaded_urls: list[str] = []

            def fake_download(url: str, dest: Path) -> Path:
                downloaded_urls.append(url)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.name == "samples.json":
                    dest.write_text(
                        json.dumps({
                            "samples": [{
                                "sample_id": "s0",
                                "language": "en",
                                "audio": "audio/s0.wav",
                                "reference": "hello",
                            }]
                        }),
                        encoding="utf-8",
                    )
                else:
                    dest.write_bytes(make_silence_wav_bytes(0.1))
                return dest

            for model_key, expected_sha in (
                ("cohere-transcribe-2.0", ASR_SAMPLES_COMMIT),
                ("cohere-transcribe-2.0-nano", ASR_SAMPLES_NANO_COMMIT),
            ):
                downloaded_urls.clear()
                cfg_dl = BenchConfig(
                    paths=BenchPaths(home=Path(tmp) / f"dl_{model_key}", repo_root=Path(tmp)),
                    models=(MODEL_CATALOG[model_key],),
                    engines=("genie",),
                    suites=ASR_SUITES,
                    reps=1,
                    cooldown_s=0.0,
                )
                with patch.dict("os.environ", {"BENCH_MODELS_DIR": "", "HF_HOME": ""}, clear=False), patch(
                    "bench.asr_eval._download_file", side_effect=fake_download
                ):
                    loaded = load_asr_samples(cfg_dl, model_id=model_key)
                self.assertEqual(len(loaded), 1)
                self.assertEqual(len(downloaded_urls), 2)
                for u in downloaded_urls:
                    self.assertIn(f"/resolve/{expected_sha}/", u)
                    self.assertNotIn("/resolve/main/", u)

    def test_fleurs_14_language_round_trip(self) -> None:
        expected_pairs = {
            "ar_eg": "ar",
            "de_de": "de",
            "el_gr": "el",
            "en_us": "en",
            "es_419": "es",
            "fr_fr": "fr",
            "it_it": "it",
            "ja_jp": "ja",
            "ko_kr": "ko",
            "nl_nl": "nl",
            "pl_pl": "pl",
            "pt_br": "pt",
            "vi_vn": "vi",
            "cmn_hans_cn": "zh",
        }
        self.assertEqual(len(FLEURS_LOCALE_TO_ISO), 14)
        self.assertEqual(FLEURS_LOCALE_TO_ISO, expected_pairs)
        self.assertEqual(len(ISO_TO_FLEURS_LOCALE), 14)
        self.assertEqual(set(ASR_SUPPORTED_LANGUAGES), set(expected_pairs.values()))
        for loc, iso in expected_pairs.items():
            self.assertEqual(resolve_fleurs_iso(loc), iso)
            self.assertEqual(resolve_fleurs_locale(iso), loc)
        with self.assertRaises(ValueError):
            resolve_fleurs_iso("xx_yy")
        with self.assertRaises(ValueError):
            resolve_fleurs_locale("zz")


class TestStreamingParquetStratification(unittest.TestCase):
    def test_stratified_plan_covers_all_shards_and_row_group_positions(self) -> None:
        metas = [
            ParquetFileMeta(
                num_rows=30,
                column_names=("id", "audio", "text"),
                row_groups=tuple(
                    ParquetRowGroupMeta(index=i, num_rows=10, total_byte_size=1024)
                    for i in range(3)
                ),
            )
            for _ in range(3)
        ]
        plan = select_stratified_row_groups(metas, max_items=9, seed=7)
        self.assertEqual(sum(b for _, _, b in plan), 9)
        shards_hit = {s for s, _, _ in plan}
        self.assertEqual(shards_hit, {0, 1, 2})
        # With 3 row groups per shard and 3 items per shard, every position (0=long, 1=mid, 2=short) is hit.
        for s in (0, 1, 2):
            rgs_hit = {rg for si, rg, _ in plan if si == s}
            self.assertEqual(rgs_hit, {0, 1, 2})

    def test_iter_stratified_parquet_rows_with_mocked_parquet_file(self) -> None:
        # 3 shards, 3 row groups per shard, sorted duration descending (dur 90..1).
        shards_data: dict[str, list[list[dict]]] = {}
        shard_paths: list[Path] = []
        for s in range(3):
            name = f"shard_{s}.parquet"
            shard_paths.append(Path(f"/fake/{name}"))
            rgs = []
            for rg in range(3):
                rgs.append([
                    {"id": f"s{s}_rg{rg}_r{r}", "duration": 90 - (s * 30 + rg * 10 + r), "text": f"t {s} {rg} {r}"}
                    for r in range(5)
                ])
            shards_data[name] = rgs

        calls: list[tuple[str, int, list[str] | None]] = []

        def factory(p: Path) -> _FakeParquetFile:
            return _FakeParquetFile(p, shards_data[p.name], calls)

        rows = list(
            iter_stratified_parquet_rows(
                shard_paths,
                max_items=9,
                columns=("id", "duration", "text"),
                seed=42,
                parquet_file_factory=factory,
            )
        )
        self.assertEqual(len(rows), 9)
        self.assertEqual({name for name, _, _ in calls}, {"shard_0.parquet", "shard_1.parquet", "shard_2.parquet"})
        for _, _, cols in calls:
            self.assertEqual(cols, ["id", "duration", "text"])
        durations = [r["duration"] for r in rows]
        self.assertGreater(max(durations) - min(durations), 50)

    def test_seek_based_stdlib_row_group_reader(self) -> None:
        rg0 = [{"id": 10, "text": "long clip one"}, {"id": 11, "text": "long clip two"}]
        rg1 = [{"id": 20, "text": "mid clip one"}, {"id": 21, "text": "mid clip two"}]
        rg2 = [{"id": 30, "text": "short clip one"}, {"id": 31, "text": "short clip two"}]
        raw = _build_multi_rg_parquet([rg0, rg1, rg2])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test-00000-of-00001.parquet"
            p.write_bytes(raw)
            meta = read_parquet_metadata(p, force_stdlib=True)
            self.assertEqual(meta.num_rows, 6)
            self.assertEqual(meta.column_names, ("id", "text"))
            self.assertEqual(len(meta.row_groups), 3)

            # Column projection reads only requested column from a single row group.
            only_rg2 = read_parquet_row_group(p, 2, columns=("text",), force_stdlib=True)
            self.assertEqual(only_rg2, [{"text": "short clip one"}, {"text": "short clip two"}])

            streamed = list(
                iter_stratified_parquet_rows([p], max_items=3, columns=("id", "text"), seed=1, force_stdlib=True)
            )
            self.assertEqual(len(streamed), 3)
            self.assertEqual({r["id"] // 10 for r in streamed}, {1, 2, 3})
            with self.assertRaises(IndexError):
                read_parquet_row_group(p, 5, force_stdlib=True)


class TestAsrScoring(unittest.TestCase):
    def test_normalizer_and_wer_cer(self) -> None:
        self.assertEqual(normalize_asr_text("Hello, World! Don't stop — café."), "hello world dont stop café")
        self.assertEqual(normalize_asr_text("Straße", language="de"), "strasse")
        self.assertEqual(normalize_asr_text("你好，世界！", language="zh"), "你好世界")
        self.assertEqual(tokenize_for_error_rate("こんにちは。", language="ja"), list("こんにちは"))
        self.assertEqual(tokenize_for_error_rate("안녕하세요!", language="ko"), list("안녕하세요"))
        self.assertEqual(CJK_CER_LANGUAGES, frozenset({"zh", "ja", "ko"}))

        self.assertEqual(edit_distance(["a", "b", "c"], ["a", "x", "c"]), 1)
        en = score_asr_error_rate("The cat sat on the mat.", "the cat sat on a mat", language="en")
        self.assertEqual(en["metric"], "wer")
        self.assertEqual(en["errors"], 1)
        self.assertEqual(en["ref_len"], 6)
        self.assertAlmostEqual(en["rate_pct"], 16.6667, places=3)

        zh = score_asr_error_rate("你好世界", "你好世间", language="zh")
        self.assertEqual(zh["metric"], "cer")
        self.assertEqual(zh["errors"], 1)
        self.assertEqual(zh["ref_len"], 4)
        self.assertAlmostEqual(zh["rate_pct"], 25.0, places=3)

        empty_ok = score_asr_error_rate("", "", language="en")
        self.assertEqual(empty_ok["errors"], 0)
        self.assertEqual(empty_ok["rate"], 0.0)

        empty_hal = score_asr_error_rate("", "phantom words", language="en")
        self.assertEqual(empty_hal["errors"], 2)
        self.assertEqual(empty_hal["rate"], 1.0)

        agg = summarize_asr_error_rates([
            {"status": "graded", "language": "en", "metric": "wer", "errors": 1, "ref_len": 10},
            {"status": "graded", "language": "zh", "metric": "cer", "errors": 2, "ref_len": 10},
        ])
        self.assertAlmostEqual(agg["error_rate_pct"], 15.0, places=3)
        self.assertEqual(agg["per_language"]["zh"]["metric"], "cer")

    def test_word_timestamp_f1_and_boundary_errors(self) -> None:
        ref = [
            {"word": "hello", "start": 0.100, "end": 0.500},
            {"word": "world", "start": 0.520, "end": 0.900},
        ]
        # Start/end offsets: 10ms, 15ms, 30ms, 60ms.
        hyp = [
            {"word": "hello", "start": 0.110, "end": 0.515},
            {"word": "world", "start": 0.550, "end": 0.960},
        ]
        s = score_word_timestamps(ref, hyp, language="en")
        self.assertEqual(s["matched_words"], 2)
        self.assertAlmostEqual(s["f1_20ms_pct"], 50.0, places=3)  # 2 of 4 boundaries <= 20ms
        self.assertAlmostEqual(s["f1_50ms_pct"], 75.0, places=3)  # 3 of 4 boundaries <= 50ms
        self.assertAlmostEqual(s["mean_start_err_ms"], 20.0, places=3)
        self.assertAlmostEqual(s["max_start_err_ms"], 30.0, places=3)
        self.assertAlmostEqual(s["mean_end_err_ms"], 37.5, places=3)
        self.assertAlmostEqual(s["max_end_err_ms"], 60.0, places=3)

        # Insertion does not shift remaining matched word timestamps.
        hyp_ins = [
            {"word": "um", "start": 0.010, "end": 0.090},
            {"word": "hello", "start": 0.100, "end": 0.500},
            {"word": "world", "start": 0.520, "end": 0.900},
        ]
        si = score_word_timestamps(ref, hyp_ins, language="en")
        self.assertEqual(si["matched_words"], 2)
        # 4 hits; precision = 4/6, recall = 4/4 -> F1 = 0.8.
        self.assertAlmostEqual(si["f1_20ms_pct"], 80.0, places=3)

        # Empty edge cases.
        self.assertEqual(score_word_timestamps([], [], language="en")["f1_20ms_pct"], 100.0)
        self.assertEqual(score_word_timestamps(ref, [], language="en")["f1_20ms_pct"], 0.0)

        agg = summarize_word_timestamp_scores([s, si])
        self.assertEqual(agg["clips"], 2)
        self.assertAlmostEqual(agg["max_boundary_err_ms"], 60.0, places=3)

    def test_anti_collapse_comparison_helper(self) -> None:
        self.assertEqual(ASR_ANTI_COLLAPSE_TOLERANCES["8bit-dynamic"]["max_wer_delta_pp"], 0.15)
        self.assertEqual(ASR_ANTI_COLLAPSE_TOLERANCES["5bit-dynamic"]["max_wer_delta_pp"], 0.35)
        self.assertEqual(ASR_ANTI_COLLAPSE_TOLERANCES["4bit-dynamic"]["max_wer_delta_pp"], 0.75)

        ref = [{"item_id": "a", "status": "graded", "language": "en", "errors": 5, "ref_len": 100, "f1_20ms_pct": 80.0}]
        ok_4bit = [{"item_id": "a", "status": "graded", "language": "en", "errors": 5, "ref_len": 100, "f1_20ms_pct": 79.0}]
        res_ok = compare_asr_variant_against_bf16(
            ref, ok_4bit, variant="4bit-dynamic", silence_hallucination_pct=0.0
        )
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["violations"], [])

        bad_8bit = [{"item_id": "a", "status": "graded", "language": "en", "errors": 6, "ref_len": 100, "f1_20ms_pct": 78.0}]
        res_bad = compare_asr_variant_against_bf16(
            ref, bad_8bit, variant="8bit-dynamic", silence_hallucination_pct=2.0
        )
        self.assertFalse(res_bad["passed"])
        self.assertEqual(len(res_bad["violations"]), 3)

        with self.assertRaises(ValueError):
            compare_asr_variant_against_bf16(ref, ok_4bit, variant="2bit-invalid")


class TestSilenceGeneration(unittest.TestCase):
    def test_digital_silence_and_low_level_noise_wavs(self) -> None:
        sil = make_silence_wav_bytes(1.0)
        self.assertAlmostEqual(wav_duration_s(sil), 1.0, places=4)
        with wave.open(io.BytesIO(sil), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            self.assertEqual(frames, b"\x00" * (16000 * 2))

        noise_a = make_noise_wav_bytes(1.0, dbfs=-60.0, seed=42)
        noise_b = make_noise_wav_bytes(1.0, dbfs=-60.0, seed=42)
        self.assertEqual(noise_a, noise_b)
        with wave.open(io.BytesIO(noise_a), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
        rms = math.sqrt(sum(x * x for x in samples) / len(samples))
        dbfs = 20.0 * math.log10(rms / 32767.0)
        self.assertAlmostEqual(dbfs, -60.0, delta=0.5)

        probes = generate_silence_probes()
        self.assertEqual(len(probes), 8)
        self.assertEqual(SILENCE_HALLUCINATION_MAX_PCT, 1.0)


class TestMockServerAndCliWiring(unittest.TestCase):
    def _make_config(self, tmp: str, *, suites: tuple[str, ...] = ASR_SUITES) -> BenchConfig:
        root = Path(tmp)
        paths = BenchPaths(home=root / "bench", repo_root=root)
        return BenchConfig(
            paths=paths,
            models=(MODEL_CATALOG["cohere-transcribe-2.0-nano"],),
            engines=("genie",),
            suites=suites,
            reps=1,
            cooldown_s=0.0,
        )

    def test_mock_http_client_and_asr_suites(self) -> None:
        state: dict = {}
        server, port = _make_mock_audio_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = self._make_config(tmp)
                wav = make_silence_wav_bytes(1.0)

                resp_json, lat = send_audio_transcription(
                    port=port,
                    model_id="cohere-transcribe-2.0-nano",
                    audio_bytes=wav,
                    filename="clip.wav",
                    language="en",
                    response_format="json",
                )
                self.assertEqual(resp_json, {"text": "hello world"})
                self.assertGreater(lat, 0.0)

                resp_v, _ = send_audio_transcription(
                    port=port,
                    model_id="cohere-transcribe-2.0-nano",
                    audio_bytes=wav,
                    filename="clip.wav",
                    language="en",
                    response_format="verbose_json",
                    timestamp_granularities=("word",),
                    timestamp_resolution="10ms",
                )
                self.assertEqual(len(resp_v["words"]), 2)

                resp_t, _ = send_audio_transcription(
                    port=port,
                    model_id="cohere-transcribe-2.0-nano",
                    audio_bytes=wav,
                    filename="clip.wav",
                    response_format="text",
                )
                self.assertEqual(resp_t, "hello world")

                resp_a, _ = send_audio_alignment(
                    port=port,
                    model_id="cohere-transcribe-2.0-nano",
                    audio_bytes=wav,
                    filename="clip.wav",
                    text="hello world",
                    language="en",
                    timestamp_resolution="10ms",
                )
                self.assertIsNone(resp_a["alignment_error"])
                self.assertEqual(len(resp_a["words"]), 2)

                # Verify suites end-to-end against the mock server.
                sample_items = [{
                    "item_id": "en_01",
                    "language": "en",
                    "audio_bytes": wav,
                    "filename": "en_01.wav",
                    "reference_text": "hello world",
                    "reference_words_10ms": [
                        {"word": "hello", "start": 0.10, "end": 0.50},
                        {"word": "world", "start": 0.52, "end": 0.90},
                    ],
                    "reference_words_80ms": [
                        {"word": "hello", "start": 0.10, "end": 0.50},
                        {"word": "world", "start": 0.52, "end": 0.90},
                    ],
                }]
                sm_m, sm_recs = run_asr_samples_suite(
                    port=port, model_id="m", config=cfg, samples_override=sample_items
                )
                self.assertEqual(sm_m["asr_samples_error_rate_pct"], 0.0)
                self.assertEqual(sm_m["asr_samples_10ms_f1_20ms_pct"], 100.0)
                self.assertEqual(sm_m["asr_samples_80ms_f1_20ms_pct"], 100.0)
                self.assertEqual(sm_m["asr_samples_align_f1_20ms_pct"], 100.0)
                self.assertEqual(len(sm_recs), 1)

                # Omitting reference_words_80ms must NOT silently fall back to reference_words_10ms.
                no_80_items = [{
                    "item_id": "en_02",
                    "language": "en",
                    "audio_bytes": wav,
                    "filename": "en_02.wav",
                    "reference_text": "hello world",
                    "reference_words_10ms": [
                        {"word": "hello", "start": 0.10, "end": 0.50},
                        {"word": "world", "start": 0.52, "end": 0.90},
                    ],
                }]
                sm_no80, sm_no80_recs = run_asr_samples_suite(
                    port=port, model_id="m", config=cfg, samples_override=no_80_items
                )
                self.assertEqual(sm_no80["asr_samples_10ms_f1_20ms_pct"], 100.0)
                self.assertNotIn("asr_samples_80ms_f1_20ms_pct", sm_no80)
                self.assertNotIn("f1_80ms_20ms_pct", sm_no80_recs[0])

                sil_m, _ = run_asr_silence_suite(port=port, model_id="m", config=cfg)
                self.assertTrue(sil_m["asr_silence_passed"])
                self.assertEqual(sil_m["asr_silence_hallucination_pct"], 0.0)

                state["hallucinate_silence"] = True
                sil_bad, _ = run_asr_silence_suite(port=port, model_id="m", config=cfg)
                self.assertFalse(sil_bad["asr_silence_passed"])
                self.assertEqual(sil_bad["asr_silence_hallucination_pct"], 100.0)
                state["hallucinate_silence"] = False

                perf_m = run_asr_perf_suite(
                    port=port,
                    model_id="m",
                    config=cfg,
                    short_durations_s=(0.2,),
                    long_duration_s=0.4,
                    concurrencies=(1, 2),
                    reps=1,
                )
                self.assertEqual(perf_m["asr_perf_errors"], 0)
                self.assertGreater(perf_m["asr_perf_short_json_rtfx"], 0.0)
                self.assertGreater(perf_m["asr_perf_long_10ms_rtfx"], 0.0)
                self.assertGreater(perf_m["asr_perf_short_80ms_rtfx"], 0.0)
                self.assertGreater(perf_m["asr_perf_short_align_rtfx"], 0.0)
                self.assertGreater(perf_m["asr_perf_conc_2_rtfx"], 0.0)

                # Verify HTTP 400 error propagation.
                state["force_status"] = 400
                with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                    send_audio_transcription(
                        port=port, model_id="m", audio_bytes=wav, response_format="json"
                    )
                # When ALL modes fail in asr-perf, raise instead of reporting fake 0.0 metrics.
                with patch("sys.stderr", io.StringIO()), self.assertRaisesRegex(
                    RuntimeError, "all .* requests across every mode errored"
                ):
                    run_asr_perf_suite(
                        port=port,
                        model_id="m",
                        config=cfg,
                        short_durations_s=(0.2,),
                        long_duration_s=0.4,
                        concurrencies=(1,),
                        reps=1,
                    )
                state["force_status"] = None

                # Partial failure in one asr-perf mode emits None (not 0.0) for that mode.
                with patch("sys.stderr", io.StringIO()), patch(
                    "bench.asr_eval.send_audio_alignment",
                    side_effect=RuntimeError("simulated alignment failure"),
                ):
                    partial_m = run_asr_perf_suite(
                        port=port,
                        model_id="m",
                        config=cfg,
                        short_durations_s=(0.2,),
                        long_duration_s=0.4,
                        concurrencies=(1,),
                        reps=1,
                    )
                self.assertGreater(partial_m["asr_perf_errors"], 0)
                self.assertGreater(partial_m["asr_perf_short_json_rtfx"], 0.0)
                self.assertIsNone(partial_m["asr_perf_short_align_rtfx"])
                self.assertIsNone(partial_m["asr_perf_short_align_p50_ms"])
                self.assertIsNone(partial_m["asr_perf_short_align_p95_ms"])
                self.assertIsNone(partial_m["asr_perf_long_align_rtfx"])

                # Verify fail-closed guard when ANY item has empty reference_text
                # across all 3 accuracy suites (asr-samples, open-asr, fleurs).
                empty_ref_items = [
                    {
                        "item_id": "ok_ref",
                        "language": "en",
                        "audio_bytes": wav,
                        "filename": "ok_ref.wav",
                        "reference_text": "hello world",
                    },
                    {
                        "item_id": "empty_ref",
                        "language": "en",
                        "audio_bytes": wav,
                        "filename": "empty_ref.wav",
                        "reference_text": "",
                    },
                ]
                with self.assertRaisesRegex(RuntimeError, "empty reference_text"):
                    run_asr_samples_suite(
                        port=port, model_id="m", config=cfg, samples_override=empty_ref_items
                    )

                empty_open_asr_shard = Path(tmp) / "open_asr_empty.parquet"
                empty_open_asr_shard.write_bytes(b"fake")
                with patch(
                    "bench.asr_eval.iter_stratified_parquet_rows",
                    return_value=iter(
                        [{"id": "e0", "audio": {"bytes": wav, "path": "e0.wav"}, "text": ""}]
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "empty reference_text"):
                        run_open_asr_suite(
                            port=port,
                            model_id="m",
                            config=cfg,
                            subset_shards={"ami": [empty_open_asr_shard]},
                        )

                empty_fleurs_shard = Path(tmp) / "fleurs_empty.parquet"
                empty_fleurs_shard.write_bytes(b"fake")
                with patch(
                    "bench.asr_eval.iter_stratified_parquet_rows",
                    return_value=iter(
                        [{"id": "f0", "audio": {"bytes": wav, "path": "f0.wav"}, "transcription": "   "}]
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "empty reference_text"):
                        run_fleurs_suite(
                            port=port,
                            model_id="m",
                            config=cfg,
                            locale_shards={"en_us": [empty_fleurs_shard]},
                        )

                # Verify BENCH_MODELS_DIR resolution works without hardcoded home paths.
                env_models_root = Path(tmp) / "env_models"
                env_manifest_dir = env_models_root / "CohereLabs" / "cohere-transcribe-2.0" / "tests"
                (env_manifest_dir / "audio").mkdir(parents=True, exist_ok=True)
                (env_manifest_dir / "audio" / "env_clip.wav").write_bytes(wav)
                (env_manifest_dir / "samples.json").write_text(
                    json.dumps({
                        "samples": [{
                            "sample_id": "env_sample_01",
                            "language": "en",
                            "audio": "audio/env_clip.wav",
                            "reference": "hello world",
                        }]
                    }),
                    encoding="utf-8",
                )
                cfg_env = BenchConfig(
                    paths=BenchPaths(home=Path(tmp) / "bench_env", repo_root=Path(tmp)),
                    models=(MODEL_CATALOG["cohere-transcribe-2.0"],),
                    engines=("genie",),
                    suites=ASR_SUITES,
                    reps=1,
                    cooldown_s=0.0,
                )
                with patch.dict("os.environ", {"BENCH_MODELS_DIR": str(env_models_root)}, clear=False):
                    env_loaded = load_asr_samples(cfg_env, model_id="cohere-transcribe-2.0")
                self.assertEqual(len(env_loaded), 1)
                self.assertEqual(env_loaded[0]["item_id"], "env_sample_01")

                # Verify real nested `outputs.verbatim.{nemo_transcript, words, ctc_words}`
                # schema, 3-element `[word, start, end]` lists, top-level `reference` / `sample_id`,
                # and per-model Nano vs 2.0 `samples.json` resolution.
                ds_root = Path(tmp) / "datasets"
                for sub, label, ref_val, oracle_val in (
                    ("asr-samples", "v2_sample_01", "hello world", "hello world"),
                    ("asr-samples-nano", "nano_sample_01", "hello world", "hello world"),
                ):
                    tdir = ds_root / sub / "tests"
                    (tdir / "audio").mkdir(parents=True, exist_ok=True)
                    (tdir / "audio" / f"{label}.wav").write_bytes(wav)
                    (tdir / "samples.json").write_text(
                        json.dumps({
                            "samples": [{
                                "sample_id": label,
                                "language": "en",
                                "audio": f"audio/{label}.wav",
                                "reference": ref_val,
                                "outputs": {
                                    "verbatim": {
                                        "nemo_transcript": oracle_val,
                                        "transcript": oracle_val,
                                        "words": [["hello", 0.10, 0.50], ["world", 0.52, 0.90]],
                                        "ctc_words": [["hello", 0.08, 0.48], ["world", 0.52, 0.92]],
                                    }
                                },
                            }]
                        }),
                        encoding="utf-8",
                    )

                cfg_nested = BenchConfig(
                    paths=BenchPaths(home=Path(tmp) / "bench2", repo_root=Path(tmp)),
                    models=(MODEL_CATALOG["cohere-transcribe-2.0-nano"],),
                    engines=("genie",),
                    suites=ASR_SUITES,
                    eval_dataset_dir=ds_root,
                    reps=1,
                    cooldown_s=0.0,
                )
                nano_loaded = load_asr_samples(cfg_nested, model_id="cohere-transcribe-2.0-nano")
                self.assertEqual(len(nano_loaded), 1)
                self.assertEqual(nano_loaded[0]["item_id"], "nano_sample_01")
                self.assertEqual(nano_loaded[0]["reference_text"], "hello world")
                self.assertEqual(nano_loaded[0]["oracle_text"], "hello world")
                self.assertEqual(
                    nano_loaded[0]["reference_words_10ms"],
                    [
                        {"word": "hello", "start": 0.10, "end": 0.50},
                        {"word": "world", "start": 0.52, "end": 0.90},
                    ],
                )
                self.assertEqual(len(nano_loaded[0]["reference_words_80ms"]), 2)

                v2_loaded = load_asr_samples(cfg_nested, model_id="cohere-transcribe-2.0")
                self.assertEqual(v2_loaded[0]["item_id"], "v2_sample_01")

                nested_m, nested_recs = run_asr_samples_suite(
                    port=port,
                    model_id="cohere-transcribe-2.0-nano",
                    config=cfg_nested,
                )
                self.assertEqual(nested_m["asr_samples_error_rate_pct"], 0.0)
                self.assertEqual(nested_m["asr_samples_oracle_error_rate_pct"], 0.0)
                self.assertEqual(nested_m["asr_samples_10ms_f1_20ms_pct"], 100.0)
                self.assertEqual(nested_recs[0]["item_id"], "nano_sample_01")
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_wiring_plan_arms_and_report(self) -> None:
        cfg = bench_run.parse_config([
            "--models", "cohere-transcribe-2.0-nano,cohere-transcribe-2.0",
            "--engines", "genie",
            "--suites", ",".join(ASR_SUITES),
            "--dry-run",
        ])
        self.assertEqual(cfg.suites, ASR_SUITES)
        self.assertEqual([m.key for m in cfg.models], ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"])

        # Default suites for ASR models resolve automatically to ASR_SUITES.
        cfg_default = bench_run.parse_config([
            "--model", "cohere-transcribe-2.0-nano",
            "--engines", "genie",
        ])
        self.assertEqual(cfg_default.suites, ASR_SUITES)

        # Reject invalid cross-family suite combinations (both single and mixed model kinds).
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            bench_run.parse_config(["--model", "cohere-transcribe-2.0-nano", "--suites", "prefill"])
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            bench_run.parse_config(["--model", "qwen3.8-27b", "--suites", "asr-samples"])
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            bench_run.parse_config([
                "--models", "qwen3.8-27b,cohere-transcribe-2.0-nano",
                "--suites", "asr-samples",
            ])
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            bench_run.parse_config([
                "--models", "qwen3.8-27b,cohere-transcribe-2.0-nano",
                "--suites", "prefill",
            ])

        # Drafts are skipped for ASR models.
        self.assertEqual(prepare_drafts(cfg_default), {"genie": None})

        # partition_suites_for_model isolates ASR suites cleanly.
        allowed, rejected = partition_suites_for_model(
            MODEL_CATALOG["cohere-transcribe-2.0-nano"], ("asr-samples", "prefill", "decode")
        )
        self.assertEqual(allowed, ("asr-samples",))
        self.assertEqual(rejected, ["prefill", "decode"])

        # plan_arms emits baseline arm and skips speculative-only arm.
        arms = plan_arms(cfg_default, cfg_default.model, {"genie": Path("/tmp/fake")}, {"genie": None})
        self.assertEqual(len(arms), 1)
        self.assertEqual(arms[0].variant, "baseline")
        self.assertIsNone(arms[0].skip_reason)

        cfg_spec = BenchConfig(
            paths=cfg_default.paths,
            model=cfg_default.model,
            engines=("genie",),
            suites=("asr-samples",),
            speculative_mode="on",
        )
        spec_arms = plan_arms(cfg_spec, cfg_spec.model, {"genie": Path("/tmp/fake")}, {"genie": None})
        self.assertIsNotNone(spec_arms[0].skip_reason)

        # Report renders ASR tables without generative prefill/decode table.
        results = [{
            "model": "cohere-transcribe-2.0-nano",
            "engine": "genie",
            "variant": "baseline",
            "dflash2": False,
            "status": "ok",
            "metrics": {
                "asr_samples_error_rate_pct": 1.25,
                "asr_samples_10ms_f1_20ms_pct": 72.5,
                "asr_samples_10ms_f1_50ms_pct": 84.0,
                "asr_open_asr_wer_pct": 5.5,
                "asr_fleurs_error_rate_pct": 4.2,
                "asr_silence_hallucination_pct": 0.0,
                "asr_perf_short_json_rtfx": 120.0,
                "asr_perf_long_json_rtfx": 240.0,
                "asr_perf_short_10ms_rtfx": 110.0,
                "asr_perf_long_10ms_rtfx": 210.0,
                "asr_perf_short_80ms_rtfx": 115.0,
                "asr_perf_short_align_rtfx": 300.0,
                "asr_perf_long_align_rtfx": 450.0,
                "asr_perf_conc_1_rtfx": 120.0,
                "asr_perf_conc_4_rtfx": 310.0,
                "asr_perf_conc_8_rtfx": 420.0,
                "asr_perf_peak_phys_footprint_gib": 1.35,
                "asr_perf_peak_rss_gib": 1.8,
            },
        }]
        md = render_markdown("Cohere-Transcribe-2.0-Nano", {"chip": "Apple M5 Max", "memory_gib": 64}, results, (512,), 4)
        self.assertIn("## ASR Evaluation", md)
        self.assertIn("## ASR Performance", md)
        self.assertIn("Peak Footprint / RSS", md)
        self.assertIn("1.35 / 1.80 GiB", md)
        self.assertNotIn("Cold Prefill", md)
        multi_md = render_multi_model_markdown(
            (MODEL_CATALOG["cohere-transcribe-2.0-nano"],),
            {"chip": "Apple M5 Max", "memory_gib": 64},
            results,
            (512,),
            4,
        )
        self.assertIn("ASR Evaluation", multi_md)
        self.assertIn("ASR Performance", multi_md)

    def test_iter_stratified_parquet_rows_closes_handles_on_exhaustion_and_early_exit(self) -> None:
        class _FakeRgMeta:
            def __init__(self, num_rows: int) -> None:
                self.num_rows = num_rows
                self.total_byte_size = 64

        class _FakeSchema:
            names = ["id", "text"]

        class _FakeMeta:
            def __init__(self) -> None:
                self.num_rows = 4
                self.num_row_groups = 2
                self.schema = _FakeSchema()

            def row_group(self, idx: int) -> _FakeRgMeta:
                return _FakeRgMeta(2)

        class _FakeTable:
            def __init__(self, rows: list[dict]) -> None:
                self._rows = rows

            def to_pylist(self) -> list[dict]:
                return list(self._rows)

        opened: list[object] = []

        class _FakeParquetFile:
            def __init__(self, path: Path) -> None:
                self.path = path
                self.metadata = _FakeMeta()
                self.closed = False
                opened.append(self)

            def read_row_group(self, rg_idx: int, columns: list[str] | None = None) -> _FakeTable:
                return _FakeTable([{"id": f"{self.path.name}:{rg_idx}:{i}", "text": "hi"} for i in range(2)])

            def close(self) -> None:
                self.closed = True

        # 1. Exhaustion closes all handles.
        rows = list(
            iter_stratified_parquet_rows(
                [Path("a.parquet"), Path("b.parquet")],
                max_items=4,
                parquet_file_factory=_FakeParquetFile,
            )
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(opened), 2)
        self.assertTrue(all(f.closed for f in opened))

        # 2. Early generator close (GeneratorExit) also closes all handles.
        opened.clear()
        gen = iter_stratified_parquet_rows(
            [Path("a.parquet"), Path("b.parquet")],
            max_items=4,
            parquet_file_factory=_FakeParquetFile,
        )
        first = next(gen)
        self.assertIn("id", first)
        gen.close()
        self.assertEqual(len(opened), 2)
        self.assertTrue(all(f.closed for f in opened))

    def test_iter_stratified_parquet_rows_intersects_requested_columns_with_schema(self) -> None:
        class _FakeRG:
            num_rows = 2
            total_byte_size = 64

        class _FakeMeta:
            num_row_groups = 1
            num_rows = 2

            def row_group(self, idx: int) -> _FakeRG:
                return _FakeRG()

        class _FakeSchema:
            names = ("id", "audio", "text")

        class _FakeTable:
            def __init__(self, rows: list[dict]) -> None:
                self._rows = rows

            def to_pylist(self) -> list[dict]:
                return list(self._rows)

        requested_cols: list[list[str] | None] = []

        class _StrictParquetFile:
            def __init__(self, path: Path) -> None:
                self.metadata = _FakeMeta()
                self.schema_arrow = _FakeSchema()

            def read_row_group(self, rg_idx: int, columns: list[str] | None = None) -> _FakeTable:
                requested_cols.append(columns)
                if columns is not None:
                    missing = [c for c in columns if c not in self.schema_arrow.names]
                    if missing:
                        raise ValueError(f"ArrowInvalid: unknown columns {missing}")
                return _FakeTable([{"id": "0", "audio": {}, "text": "hello"}])

            def close(self) -> None:
                pass

        rows = list(
            iter_stratified_parquet_rows(
                [Path("shard.parquet")],
                columns=("id", "audio", "text", "transcript"),
                parquet_file_factory=_StrictParquetFile,
            )
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(requested_cols, [["id", "audio", "text"]])

        with self.assertRaisesRegex(RuntimeError, "none of the requested columns"):
            list(
                iter_stratified_parquet_rows(
                    [Path("shard.parquet")],
                    columns=("nonexistent_a", "nonexistent_b"),
                    parquet_file_factory=_StrictParquetFile,
                )
            )

    def test_accuracy_suites_fail_closed_when_zero_items_graded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BenchConfig(
                paths=BenchPaths(home=Path(tmp) / "h", repo_root=Path(tmp)),
                models=(MODEL_CATALOG["cohere-transcribe-2.0"],),
                engines=("genie",),
                eval_dataset_dir=Path(tmp) / "empty_datasets",
                request_timeout_s=5.0,
            )
            with self.assertRaisesRegex(RuntimeError, "graded 0 items"):
                run_open_asr_suite(port=1, model_id="m", config=cfg, subset_shards={})
            with self.assertRaisesRegex(RuntimeError, "graded 0 items"):
                run_fleurs_suite(port=1, model_id="m", config=cfg, locale_shards={})
            with self.assertRaisesRegex(RuntimeError, "graded 0 items"):
                run_asr_samples_suite(port=1, model_id="m", config=cfg, samples_override=[])


if __name__ == "__main__":
    unittest.main()
