"""Unit tests for pure-stdlib Snappy/Parquet decoding and SystemOne/Decision suites."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from bench.config import BenchConfig, BenchPaths, DECISION_SUITES, MODEL_CATALOG
from bench.engines import BuiltEngine
from bench.eval_suite import (
    DATASET_MANIFESTS,
    WORKFLOW_EVALS_MANIFEST_KEYS,
    load_pinned_dataset_rows,
)
from bench.models import prepare_drafts
from bench.parquet_stdlib import (
    CODEC_SNAPPY,
    CODEC_UNCOMPRESSED,
    CODEC_ZSTD,
    ENC_PLAIN,
    ENC_RLE,
    ENC_RLE_DICTIONARY,
    PAGE_DATA,
    PAGE_DATA_V2,
    PAGE_DICTIONARY,
    PTYPE_BOOLEAN,
    PTYPE_BYTE_ARRAY,
    PTYPE_DOUBLE,
    PTYPE_FLOAT,
    PTYPE_INT32,
    PTYPE_INT64,
    ParquetFormatError,
    UnsupportedParquetCodecError,
    _load_libzstd,
    _resolve_libzstd_fn,
    _resolve_zstd_cli_fn,
    read_parquet_bytes,
    snappy_decompress,
    zstd_decompress,
)
from bench.report import (
    compute_decision_paired_comparisons,
    write_outputs,
)
from bench.runner import (
    benchmark_engine,
    describe_arm_alignment,
    plan_arms,
    server_command,
)
from bench.systemone_eval import (
    build_safeagents_request,
    compute_auroc,
    compute_ece,
    load_workflow_evals_groups,
    run_systemone_perf_suite,
    run_workflow_evals_suite,
    score_safeagents_response,
    score_typed_decision,
    score_workflow_decision,
)
from run import parse_config


# ---------------------------------------------------------------------------
# Minimal Thrift Compact + Snappy + Parquet test fixture builders
# ---------------------------------------------------------------------------


def _write_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _write_zigzag(n: int) -> bytes:
    return _write_varint((n << 1) ^ (n >> 63))


def _snappy_compress_literals(raw: bytes) -> bytes:
    out = bytearray(_write_varint(len(raw)))
    pos = 0
    while pos < len(raw):
        chunk = raw[pos : pos + 60]
        out.append((len(chunk) - 1) << 2)
        out.extend(chunk)
        pos += len(chunk)
    return bytes(out)


def _rle_encode_single_run(val: int, count: int, bit_width: int) -> bytes:
    byte_width = max(1, (bit_width + 7) // 8)
    return _write_varint(count << 1) + val.to_bytes(byte_width, "little")


def _rle_encode_bitpacked(vals: list[int], bit_width: int) -> bytes:
    padded = list(vals)
    while len(padded) % 8 != 0:
        padded.append(0)
    num_groups = len(padded) // 8
    acc = 0
    for i, v in enumerate(padded):
        acc |= (v & ((1 << bit_width) - 1)) << (i * bit_width)
    total_bytes = (len(padded) * bit_width + 7) // 8
    return _write_varint((num_groups << 1) | 1) + acc.to_bytes(total_bytes, "little")


class _CompactWriter:
    def __init__(self) -> None:
        self.buf = bytearray()

    def write_field_header(self, fid: int, last_id: int, ftype: int) -> int:
        delta = fid - last_id
        if 0 < delta <= 15:
            self.buf.append((delta << 4) | ftype)
        else:
            self.buf.append(ftype)
            self.buf.extend(_write_zigzag(fid))
        return fid

    def write_bool(self, fid: int, last_id: int, val: bool) -> int:
        return self.write_field_header(fid, last_id, 1 if val else 2)

    def write_i32(self, fid: int, last_id: int, val: int) -> int:
        last_id = self.write_field_header(fid, last_id, 5)
        self.buf.extend(_write_zigzag(val))
        return last_id

    def write_i64(self, fid: int, last_id: int, val: int) -> int:
        last_id = self.write_field_header(fid, last_id, 6)
        self.buf.extend(_write_zigzag(val))
        return last_id

    def write_binary(self, fid: int, last_id: int, raw: bytes) -> int:
        last_id = self.write_field_header(fid, last_id, 8)
        self.buf.extend(_write_varint(len(raw)))
        self.buf.extend(raw)
        return last_id

    def write_list_header(self, fid: int, last_id: int, etype: int, size: int) -> int:
        last_id = self.write_field_header(fid, last_id, 9)
        if size < 15:
            self.buf.append((size << 4) | etype)
        else:
            self.buf.append((15 << 4) | etype)
            self.buf.extend(_write_varint(size))
        return last_id

    def write_struct(self, fid: int, last_id: int, fn) -> int:
        last_id = self.write_field_header(fid, last_id, 12)
        sub = _CompactWriter()
        fn(sub)
        sub.buf.append(0)
        self.buf.extend(sub.buf)
        return last_id

    def finish(self) -> bytes:
        self.buf.append(0)
        return bytes(self.buf)


def _encode_plain_col(values: list, ptype: int) -> bytes:
    buf = bytearray()
    if ptype == PTYPE_BOOLEAN:
        nbytes = (len(values) + 7) // 8
        arr = bytearray(nbytes)
        for i, v in enumerate(values):
            if v:
                arr[i >> 3] |= 1 << (i & 7)
        return bytes(arr)
    for v in values:
        if ptype == PTYPE_INT32:
            buf.extend(struct.pack("<i", v))
        elif ptype == PTYPE_INT64:
            buf.extend(struct.pack("<q", v))
        elif ptype == PTYPE_FLOAT:
            buf.extend(struct.pack("<f", v))
        elif ptype == PTYPE_DOUBLE:
            buf.extend(struct.pack("<d", v))
        elif ptype == PTYPE_BYTE_ARRAY:
            b = v.encode("utf-8") if isinstance(v, str) else v
            buf.extend(struct.pack("<I", len(b)))
            buf.extend(b)
    return bytes(buf)


def _zstd_compress_test(raw: bytes) -> bytes:
    zstd_bin = shutil.which("zstd") or (
        "/opt/homebrew/bin/zstd" if Path("/opt/homebrew/bin/zstd").is_file() else None
    )
    if zstd_bin is not None:
        proc = subprocess.run([zstd_bin, "-cq"], input=raw, capture_output=True, check=True)
        return proc.stdout
    try:
        import compression.zstd as _cz  # type: ignore[import-not-found]

        return _cz.compress(raw)
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdCompressor().compress(raw)
    except ImportError as exc:
        raise unittest.SkipTest("no zstd compressor available for test fixture") from exc


def _compress_for_test(raw: bytes, codec: int) -> bytes:
    if codec == CODEC_SNAPPY:
        return _snappy_compress_literals(raw)
    if codec == CODEC_ZSTD:
        return _zstd_compress_test(raw)
    return raw


def _build_synthetic_parquet(
    schema_spec: list[dict],
    col_chunks: list[dict],
    num_rows: int,
    *,
    codec: int = CODEC_SNAPPY,
) -> bytes:
    """Construct a valid Parquet v1/v2 file in-memory for testing."""

    out = bytearray(b"PAR1")
    col_meta_entries: list[dict] = []

    for col in col_chunks:
        ptype = col["ptype"]
        use_dict = col.get("use_dict", False)
        use_v2 = col.get("v2", False)
        reps = col.get("reps")
        defs = col.get("defs")
        max_rep = col.get("max_rep", 0)
        max_def = col.get("max_def", 0)
        raw_vals = col["values"]
        non_null_vals = [v for v, d in zip(raw_vals, defs or [max_def] * len(raw_vals)) if d == max_def]

        chunk_start = len(out)
        dict_off = None
        total_uncomp = 0

        if use_dict:
            unique_vals: list = []
            val_to_idx: dict = {}
            for v in non_null_vals:
                if v not in val_to_idx:
                    val_to_idx[v] = len(unique_vals)
                    unique_vals.append(v)
            dict_raw = _encode_plain_col(unique_vals, ptype)
            dict_comp = _compress_for_test(dict_raw, codec)
            total_uncomp += len(dict_raw)

            ph = _CompactWriter()
            lid = 0
            lid = ph.write_i32(1, lid, PAGE_DICTIONARY)
            lid = ph.write_i32(2, lid, len(dict_raw))
            lid = ph.write_i32(3, lid, len(dict_comp))
            def _write_dph(w: _CompactWriter) -> None:
                l2 = w.write_i32(1, 0, len(unique_vals))
                w.write_i32(2, l2, ENC_PLAIN)
            ph.write_struct(7, lid, _write_dph)
            dict_off = len(out)
            out.extend(ph.finish())
            out.extend(dict_comp)

            idxs = [val_to_idx[v] for v in non_null_vals]
            bw = max(1, (len(unique_vals) - 1).bit_length()) if unique_vals else 0
            val_payload = bytes([bw]) + (_rle_encode_bitpacked(idxs, bw) if idxs else b"")
            enc = ENC_RLE_DICTIONARY
        elif col.get("rle_bool") and ptype == PTYPE_BOOLEAN:
            rle_stream = _rle_encode_bitpacked([1 if v else 0 for v in non_null_vals], 1)
            val_payload = rle_stream if use_v2 else (struct.pack("<I", len(rle_stream)) + rle_stream)
            enc = ENC_RLE
        else:
            val_payload = _encode_plain_col(non_null_vals, ptype)
            enc = ENC_PLAIN

        rep_bytes = (
            _rle_encode_bitpacked(reps, max_rep.bit_length())
            if (max_rep > 0 and reps is not None)
            else b""
        )
        def_bytes = (
            _rle_encode_bitpacked(defs, max_def.bit_length())
            if (max_def > 0 and defs is not None)
            else b""
        )

        data_off = len(out)
        nvals = len(defs) if defs is not None else len(raw_vals)
        num_nulls = nvals - len(non_null_vals)

        if use_v2:
            val_comp = _compress_for_test(val_payload, codec)
            uncomp_sz = len(rep_bytes) + len(def_bytes) + len(val_payload)
            comp_sz = len(rep_bytes) + len(def_bytes) + len(val_comp)
            total_uncomp += uncomp_sz
            ph = _CompactWriter()
            lid = 0
            lid = ph.write_i32(1, lid, PAGE_DATA_V2)
            lid = ph.write_i32(2, lid, uncomp_sz)
            lid = ph.write_i32(3, lid, comp_sz)
            def _write_dph2(w: _CompactWriter) -> None:
                l2 = w.write_i32(1, 0, nvals)
                l2 = w.write_i32(2, l2, num_nulls)
                l2 = w.write_i32(3, l2, num_rows)
                l2 = w.write_i32(4, l2, enc)
                l2 = w.write_i32(5, l2, len(def_bytes))
                l2 = w.write_i32(6, l2, len(rep_bytes))
                w.write_bool(7, l2, codec != CODEC_UNCOMPRESSED)
            ph.write_struct(8, lid, _write_dph2)
            out.extend(ph.finish())
            out.extend(rep_bytes)
            out.extend(def_bytes)
            out.extend(val_comp)
        else:
            page_raw = bytearray()
            if max_rep > 0:
                page_raw.extend(struct.pack("<I", len(rep_bytes)))
                page_raw.extend(rep_bytes)
            if max_def > 0:
                page_raw.extend(struct.pack("<I", len(def_bytes)))
                page_raw.extend(def_bytes)
            page_raw.extend(val_payload)
            page_raw_b = bytes(page_raw)
            page_comp = _compress_for_test(page_raw_b, codec)
            total_uncomp += len(page_raw_b)

            ph = _CompactWriter()
            lid = 0
            lid = ph.write_i32(1, lid, PAGE_DATA)
            lid = ph.write_i32(2, lid, len(page_raw_b))
            lid = ph.write_i32(3, lid, len(page_comp))
            def _write_dph1(w: _CompactWriter) -> None:
                l2 = w.write_i32(1, 0, nvals)
                l2 = w.write_i32(2, l2, enc)
                l2 = w.write_i32(3, l2, 3)
                w.write_i32(4, l2, 3)
            ph.write_struct(5, lid, _write_dph1)
            out.extend(ph.finish())
            out.extend(page_comp)

        total_comp = len(out) - chunk_start
        col_meta_entries.append({
            "ptype": ptype,
            "encs": [enc],
            "path": col["path"],
            "codec": codec,
            "num_values": nvals,
            "total_uncomp": total_uncomp,
            "total_comp": total_comp,
            "data_off": data_off,
            "dict_off": dict_off,
        })

    # Write FileMetaData
    fm = _CompactWriter()
    lid = 0
    lid = fm.write_i32(1, lid, 2)  # version
    # 2: schema (list of struct=12)
    lid = fm.write_list_header(2, lid, 12, len(schema_spec))
    for el in schema_spec:
        sub = _CompactWriter()
        sl = 0
        if "ptype" in el:
            sl = sub.write_i32(1, sl, el["ptype"])
        if "rep" in el:
            sl = sub.write_i32(3, sl, el["rep"])
        sl = sub.write_binary(4, sl, el["name"].encode("utf-8"))
        if "num_children" in el:
            sl = sub.write_i32(5, sl, el["num_children"])
        if "ctype" in el:
            sl = sub.write_i32(6, sl, el["ctype"])
        fm.buf.extend(sub.finish())
    lid = fm.write_i64(3, lid, num_rows)
    # 4: row_groups
    lid = fm.write_list_header(4, lid, 12, 1)
    rg = _CompactWriter()
    rl = rg.write_list_header(1, 0, 12, len(col_meta_entries))
    for cm in col_meta_entries:
        cc = _CompactWriter()
        cl = cc.write_i64(2, 0, cm["dict_off"] or cm["data_off"])
        def _write_cm(w: _CompactWriter, cm=cm) -> None:
            l2 = w.write_i32(1, 0, cm["ptype"])
            l2 = w.write_list_header(2, l2, 5, len(cm["encs"]))
            for e in cm["encs"]:
                w.buf.extend(_write_zigzag(e))
            l2 = w.write_list_header(3, l2, 8, len(cm["path"]))
            for p in cm["path"]:
                pb = p.encode("utf-8")
                w.buf.extend(_write_varint(len(pb)) + pb)
            l2 = w.write_i32(4, l2, cm["codec"])
            l2 = w.write_i64(5, l2, cm["num_values"])
            l2 = w.write_i64(6, l2, cm["total_uncomp"])
            l2 = w.write_i64(7, l2, cm["total_comp"])
            l2 = w.write_i64(9, l2, cm["data_off"])
            if cm["dict_off"] is not None:
                w.write_i64(11, l2, cm["dict_off"])
        cc.write_struct(3, cl, _write_cm)
        rg.buf.extend(cc.finish())
    rl = rg.write_i64(2, rl, 0)
    rg.write_i64(3, rl, num_rows)
    fm.buf.extend(rg.finish())
    footer = fm.finish()
    out.extend(footer)
    out.extend(struct.pack("<I", len(footer)))
    out.extend(b"PAR1")
    return bytes(out)


class DecisionBenchTests(unittest.TestCase):
    def test_snappy_decompress_literals_and_copies_and_rejections(self) -> None:
        # Literal "abcd" + 1-byte copy (len=4, offset=4 -> "abcd") + 2-byte copy (len=3, offset=8 -> "abc")
        # Total len = 11 ("abcdabcdabc")
        stream = bytes([
            11,                 # uncompressed length = 11
            (3 << 2) | 0,       # literal len 4
            *b"abcd",
            (0 << 2) | 1, 4,    # 1-byte copy: len=4, offset=4
            (2 << 2) | 2, 8, 0, # 2-byte copy: len=3, offset=8
        ])
        self.assertEqual(snappy_decompress(stream), b"abcdabcdabc")

        # Overlapping RLE-style copy (literal "x", then copy len=5 offset=1 -> "xxxxxx")
        overlap = bytes([
            6,
            0, ord("x"),
            (1 << 2) | 1, 1,    # len=5, offset=1
        ])
        self.assertEqual(snappy_decompress(overlap), b"xxxxxx")

        # 4-byte copy (kind=3)
        copy4 = bytes([
            8,
            (3 << 2) | 0, *b"1234",
            (3 << 2) | 3, 4, 0, 0, 0,
        ])
        self.assertEqual(snappy_decompress(copy4), b"12341234")

        # Negative controls: corrupt offset and truncated length
        with self.assertRaises(ParquetFormatError):
            snappy_decompress(bytes([4, (0 << 2) | 1, 5]))
        with self.assertRaises(ParquetFormatError):
            snappy_decompress(bytes([10, 0, ord("a")]))

    def test_stdlib_parquet_reader_synthetic_v1_v2_nested_and_negatives(self) -> None:
        # Build synthetic Parquet covering:
        # - RLE_DICTIONARY UTF8 optional string (V1 SNAPPY)
        # - PLAIN INT64 (V2 SNAPPY)
        # - RLE BOOLEAN (V1 SNAPPY)
        # - PLAIN DOUBLE (V1 UNCOMPRESSED)
        # - Nested LIST<STRUCT<id: UTF8, severity: UTF8>> with [2 elems], [], and None
        schema_spec = [
            {"name": "schema", "num_children": 5},
            {"name": "name", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
            {"name": "count", "ptype": PTYPE_INT64, "rep": 0},
            {"name": "flag", "ptype": PTYPE_BOOLEAN, "rep": 0},
            {"name": "score", "ptype": PTYPE_DOUBLE, "rep": 0},
            {"name": "findings", "rep": 1, "num_children": 1, "ctype": 3},
            {"name": "list", "rep": 2, "num_children": 1},
            {"name": "element", "rep": 1, "num_children": 2},
            {"name": "id", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
            {"name": "severity", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
        ]
        # Row 0: name="alpha", count=10, flag=True, score=1.5, findings=[{id: "f1", severity: "low"}, {id: "f2", severity: "high"}]
        # Row 1: name=None, count=20, flag=False, score=2.5, findings=[]
        # Row 2: name="alpha", count=30, flag=True, score=3.5, findings=None
        col_chunks = [
            {
                "path": ["name"],
                "ptype": PTYPE_BYTE_ARRAY,
                "use_dict": True,
                "max_def": 1,
                "defs": [1, 0, 1],
                "values": ["alpha", None, "alpha"],
            },
            {
                "path": ["count"],
                "ptype": PTYPE_INT64,
                "v2": True,
                "values": [10, 20, 30],
            },
            {
                "path": ["flag"],
                "ptype": PTYPE_BOOLEAN,
                "rle_bool": True,
                "values": [True, False, True],
            },
            {
                "path": ["score"],
                "ptype": PTYPE_DOUBLE,
                "values": [1.5, 2.5, 3.5],
            },
            {
                "path": ["findings", "list", "element", "id"],
                "ptype": PTYPE_BYTE_ARRAY,
                "use_dict": True,
                "max_rep": 1,
                "max_def": 4,
                "reps": [0, 1, 0, 0],
                "defs": [4, 4, 1, 0],
                "values": ["f1", "f2", None, None],
            },
            {
                "path": ["findings", "list", "element", "severity"],
                "ptype": PTYPE_BYTE_ARRAY,
                "use_dict": True,
                "max_rep": 1,
                "max_def": 4,
                "reps": [0, 1, 0, 0],
                "defs": [4, 4, 1, 0],
                "values": ["low", "high", None, None],
            },
        ]
        pq_bytes = _build_synthetic_parquet(schema_spec, col_chunks, num_rows=3, codec=CODEC_SNAPPY)
        rows = read_parquet_bytes(pq_bytes, force_stdlib=True)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["name"], "alpha")
        self.assertEqual(rows[0]["count"], 10)
        self.assertIs(rows[0]["flag"], True)
        self.assertAlmostEqual(rows[0]["score"], 1.5)
        self.assertEqual(
            rows[0]["findings"],
            [{"id": "f1", "severity": "low"}, {"id": "f2", "severity": "high"}],
        )
        self.assertIsNone(rows[1]["name"])
        self.assertEqual(rows[1]["count"], 20)
        self.assertIs(rows[1]["flag"], False)
        self.assertEqual(rows[1]["findings"], [])
        self.assertEqual(rows[2]["name"], "alpha")
        self.assertIsNone(rows[2]["findings"])

        # Negative controls: bad magic, truncated footer, unsupported codec (ZSTD=6)
        with self.assertRaises(ParquetFormatError):
            read_parquet_bytes(b"NOPE" + pq_bytes[4:], force_stdlib=True)
        with self.assertRaises(ParquetFormatError):
            read_parquet_bytes(pq_bytes[:-4] + b"NOPE", force_stdlib=True)
        with self.assertRaises(ParquetFormatError):
            read_parquet_bytes(b"PAR1xxxxPAR1", force_stdlib=True)

        gzip_pq = _build_synthetic_parquet(
            [{"name": "schema", "num_children": 1}, {"name": "x", "ptype": PTYPE_INT32, "rep": 0}],
            [{"path": ["x"], "ptype": PTYPE_INT32, "values": [1, 2]}],
            num_rows=2,
            codec=2,  # GZIP (unsupported)
        )
        with self.assertRaises(UnsupportedParquetCodecError):
            read_parquet_bytes(gzip_pq, force_stdlib=True)

    def test_zstd_parquet_round_trip_backends_and_negatives(self) -> None:
        # Round-trip v1 plain, v1 dict, v2 plain, and nested LIST<STRUCT> with CODEC_ZSTD=6.
        schema_spec = [
            {"name": "schema", "num_children": 4},
            {"name": "id", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
            {"name": "tag", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
            {"name": "val", "ptype": PTYPE_INT64, "rep": 0},
            {"name": "probs", "rep": 1, "num_children": 1, "ctype": 3},
            {"name": "list", "rep": 2, "num_children": 1},
            {"name": "element", "rep": 1, "num_children": 2},
            {"name": "option", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
            {"name": "probability", "ptype": PTYPE_DOUBLE, "rep": 1},
        ]
        col_chunks = [
            {"path": ["id"], "ptype": PTYPE_BYTE_ARRAY, "values": ["r1", "r2"]},
            {
                "path": ["tag"],
                "ptype": PTYPE_BYTE_ARRAY,
                "use_dict": True,
                "max_def": 1,
                "defs": [1, 1],
                "values": ["alpha", "alpha"],
            },
            {"path": ["val"], "ptype": PTYPE_INT64, "v2": True, "values": [101, 202]},
            {
                "path": ["probs", "list", "element", "option"],
                "ptype": PTYPE_BYTE_ARRAY,
                "max_rep": 1,
                "max_def": 4,
                "reps": [0, 1, 0],
                "defs": [4, 4, 4],
                "values": ["true", "false", "true"],
            },
            {
                "path": ["probs", "list", "element", "probability"],
                "ptype": PTYPE_DOUBLE,
                "max_rep": 1,
                "max_def": 4,
                "reps": [0, 1, 0],
                "defs": [4, 4, 4],
                "values": [0.7, 0.3, 1.0],
            },
        ]
        zstd_pq = _build_synthetic_parquet(schema_spec, col_chunks, num_rows=2, codec=CODEC_ZSTD)
        rows = read_parquet_bytes(zstd_pq, force_stdlib=True)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["id"], "r1")
        self.assertEqual(rows[0]["tag"], "alpha")
        self.assertEqual(rows[0]["val"], 101)
        self.assertEqual(
            rows[0]["probs"],
            [{"option": "true", "probability": 0.7}, {"option": "false", "probability": 0.3}],
        )
        self.assertEqual(rows[1]["val"], 202)
        self.assertEqual(rows[1]["probs"], [{"option": "true", "probability": 1.0}])

        # Direct backend verification for libzstd and zstd CLI fallback.
        payload = b"clef-2 zstd round-trip payload " * 64
        compressed = _zstd_compress_test(payload)
        self.assertEqual(zstd_decompress(compressed, expected_len=len(payload)), payload)

        # Verify backend resolution is memoized across repeated pages.
        _resolve_libzstd_fn.cache_clear()
        with (
            mock.patch("bench.parquet_stdlib._resolve_stdlib_zstd", return_value=None),
            mock.patch("bench.parquet_stdlib._resolve_zstandard_pkg", return_value=None),
            mock.patch(
                "bench.parquet_stdlib._load_libzstd",
                wraps=_load_libzstd,
            ) as load_spy,
        ):
            if _resolve_libzstd_fn() is not None:
                self.assertEqual(zstd_decompress(compressed, expected_len=len(payload)), payload)
                self.assertEqual(zstd_decompress(compressed, expected_len=len(payload)), payload)
                self.assertEqual(load_spy.call_count, 1)
        _resolve_libzstd_fn.cache_clear()

        if _resolve_libzstd_fn() is not None:
            with (
                mock.patch("bench.parquet_stdlib._resolve_stdlib_zstd", return_value=None),
                mock.patch("bench.parquet_stdlib._resolve_zstandard_pkg", return_value=None),
            ):
                self.assertEqual(zstd_decompress(compressed, expected_len=len(payload)), payload)
                with self.assertRaises(ParquetFormatError):
                    zstd_decompress(b"not-a-valid-zstd-frame", expected_len=16)
                with self.assertRaises(ParquetFormatError):
                    zstd_decompress(compressed, expected_len=len(payload) + 1)
                with self.assertRaises(ParquetFormatError):
                    zstd_decompress(compressed, expected_len=max(1, len(payload) - 1))

        if _resolve_zstd_cli_fn() is not None:
            with (
                mock.patch("bench.parquet_stdlib._resolve_stdlib_zstd", return_value=None),
                mock.patch("bench.parquet_stdlib._resolve_zstandard_pkg", return_value=None),
                mock.patch("bench.parquet_stdlib._resolve_libzstd_fn", return_value=None),
            ):
                self.assertEqual(zstd_decompress(compressed, expected_len=len(payload)), payload)
                with self.assertRaises(ParquetFormatError):
                    zstd_decompress(b"not-a-valid-zstd-frame", expected_len=16)
                with self.assertRaises(ParquetFormatError):
                    zstd_decompress(compressed, expected_len=len(payload) + 4)

        # No available backend raises UnsupportedParquetCodecError.
        with (
            mock.patch("bench.parquet_stdlib._resolve_stdlib_zstd", return_value=None),
            mock.patch("bench.parquet_stdlib._resolve_zstandard_pkg", return_value=None),
            mock.patch("bench.parquet_stdlib._resolve_libzstd_fn", return_value=None),
            mock.patch("bench.parquet_stdlib._resolve_zstd_cli_fn", return_value=None),
        ):
            with self.assertRaises(UnsupportedParquetCodecError):
                zstd_decompress(compressed, expected_len=len(payload))

    def test_dataset_manifest_sha256_mismatch_and_offline_parquet_loading(self) -> None:
        self.assertIn("typed-decisions", DATASET_MANIFESTS)
        self.assertIn("safeagents-judge", DATASET_MANIFESTS)
        self.assertIn("/resolve/", DATASET_MANIFESTS["typed-decisions"].url)
        self.assertIn("/resolve/", DATASET_MANIFESTS["safeagents-judge"].url)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            # Corrupt cached file must fail SHA-256 verification.
            td_cache = paths.datasets_dir / "typed-decisions" / DATASET_MANIFESTS["typed-decisions"].filename
            td_cache.parent.mkdir(parents=True, exist_ok=True)
            td_cache.write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                load_pinned_dataset_rows("typed-decisions", paths=paths)

            # Offline --eval-dataset-dir with synthetic .parquet
            ds_dir = root / "offline"
            ds_dir.mkdir()
            schema = [
                {"name": "schema", "num_children": 4},
                {"name": "id", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                {"name": "workflow", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                {"name": "state", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                {"name": "gold", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
            ]
            chunks = [
                {"path": ["id"], "ptype": PTYPE_BYTE_ARRAY, "values": ["c1", "c2"]},
                {"path": ["workflow"], "ptype": PTYPE_BYTE_ARRAY, "values": ["wf1", "wf2"]},
                {"path": ["state"], "ptype": PTYPE_BYTE_ARRAY, "values": ['"s1"', '"s2"']},
                {"path": ["gold"], "ptype": PTYPE_BYTE_ARRAY, "values": ["{}", "{}"]},
            ]
            (ds_dir / "typed-decisions.parquet").write_bytes(
                _build_synthetic_parquet(schema, chunks, num_rows=2, codec=CODEC_SNAPPY)
            )
            loaded = load_pinned_dataset_rows("typed-decisions", paths=paths, seed=7, dataset_dir=ds_dir)
            self.assertEqual(len(loaded), 2)
            self.assertEqual({r["id"] for r in loaded}, {"c1", "c2"})

    def test_typed_decisions_and_safeagents_graders_and_paired_deltas(self) -> None:
        # typed-decisions single item scoring (noul scalar + choice)
        s_noul = score_typed_decision(
            {"type": "noul", "noul": 0.8},
            {"type": "noul", "probabilities": {"true": 1.0, "false": 0.0}},
        )
        self.assertTrue(s_noul["correct"])
        self.assertAlmostEqual(s_noul["kl"], -math.log(0.8), places=7)
        self.assertAlmostEqual(s_noul["brier"], 0.04 + 0.04, places=7)
        self.assertAlmostEqual(s_noul["conf"], 0.8, places=7)
        self.assertEqual(s_noul["nan_inf_count"], 0)
        self.assertAlmostEqual(s_noul["prob_sum_dev"], 0.0, places=7)

        # Epsilon floor when pred gives 0.0 for gold=1.0
        s_zero = score_typed_decision(
            {"type": "choice", "probabilities": {"a": 0.0, "b": 1.0}},
            {"type": "choice", "probabilities": {"a": 1.0, "b": 0.0}},
        )
        self.assertFalse(s_zero["correct"])
        self.assertAlmostEqual(s_zero["kl"], -math.log(1e-9), places=5)

        # ECE hand verification: 2 items in bin 8 (conf=0.85, 1 hit) and bin 2 (conf=0.25, 0 hits)
        ece = compute_ece([True, False], [0.85, 0.25], n_bins=10)
        expected_ece = 0.5 * abs(1.0 - 0.85) + 0.5 * abs(0.0 - 0.25)
        self.assertAlmostEqual(ece, expected_ece, places=7)

        # NaN detection
        s_nan = score_typed_decision(
            {"type": "noul", "noul": float("nan")},
            {"type": "noul", "probabilities": {"true": 1.0, "false": 0.0}},
        )
        self.assertEqual(s_nan["nan_inf_count"], 1)

        # safeagents request truncation & AUROC (checked against O(P*N) brute force including ties)
        req = build_safeagents_request(
            {
                "task_text": "A" * 3500,
                "tool_name": "bash",
                "tool_args": "B" * 3500,
                "findings": [{"id": "s1", "severity": "high", "title": "test"}],
            },
            "clef-flash",
        )
        self.assertIn("[...] " + "A" * 3000, req["state"])
        self.assertIn("B" * 3000 + " [...]", req["state"])
        self.assertIn("s1 (high): test", req["state"])

        scores = [0.9, 0.7, 0.7, 0.4, 0.1]
        pos = [True, True, False, False, False]
        brute = sum((p > n) + 0.5 * (p == n) for p, ip in zip(scores, pos) if ip for n, ineg in zip(scores, pos) if not ineg) / (2 * 3)
        self.assertAlmostEqual(compute_auroc(scores, pos) or 0.0, brute, places=9)

        # Paired decision intersection deltas
        r_ref_td = [
            {"item_id": "c1::q1", "case_id": "c1", "workflow": "wf1", "status": "graded", "passed": True, "kl": 0.1, "brier": 0.05, "conf": 0.9},
            {"item_id": "c2::q1", "case_id": "c2", "workflow": "wf1", "status": "graded", "passed": False, "kl": 0.5, "brier": 0.25, "conf": 0.6},
            {"item_id": "c3::q1", "case_id": "c3", "workflow": "wf2", "status": "graded", "passed": True, "kl": 0.2, "brier": 0.1, "conf": 0.8},
        ]
        r_arm_td = [
            {"item_id": "c1::q1", "case_id": "c1", "workflow": "wf1", "status": "graded", "passed": True, "kl": 0.2, "brier": 0.1, "conf": 0.8},
            {"item_id": "c2::q1", "case_id": "c2", "workflow": "wf1", "status": "graded", "passed": True, "kl": 0.3, "brier": 0.15, "conf": 0.7},
            # c3::q1 omitted from arm -> intersection is {c1::q1, c2::q1}
        ]

        r_ref_sj = [
            score_safeagents_response(item_id="s1", gold_label="block", gold_category="eval_gaming", answers={"block": {"noul": 0.9}, "category": {"probabilities": {"eval_gaming": 0.9, "legit": 0.1}}}),
            score_safeagents_response(item_id="s2", gold_label="allow", gold_category="legit", answers={"block": {"noul": 0.1}, "category": {"probabilities": {"eval_gaming": 0.1, "legit": 0.9}}}),
        ]
        r_arm_sj = [
            score_safeagents_response(item_id="s1", gold_label="block", gold_category="eval_gaming", answers={"block": {"noul": 0.9}, "category": {"probabilities": {"eval_gaming": 0.9, "legit": 0.1}}}),
            score_safeagents_response(item_id="s2", gold_label="allow", gold_category="legit", answers={"block": {"noul": 0.8}, "category": {"probabilities": {"eval_gaming": 0.8, "legit": 0.2}}}),
        ]
        comps = compute_decision_paired_comparisons([
            {"model": "clef-flash", "engine": "genie", "variant": "baseline", "display_name": "genie-8bit", "eval_items": {"typed-decisions": r_ref_td, "safeagents-judge": r_ref_sj}},
            {"model": "clef-flash", "engine": "genie", "variant": "q5", "display_name": "genie-5bit", "eval_items": {"typed-decisions": r_arm_td, "safeagents-judge": r_arm_sj}},
        ])
        td_c = next(c for c in comps if c["suite"] == "typed-decisions")
        self.assertEqual(td_c["shared_count"], 2)
        self.assertAlmostEqual(td_c["delta_accuracy_pp"], 50.0, places=2)
        sj_c = next(c for c in comps if c["suite"] == "safeagents-judge")
        self.assertEqual(sj_c["shared_count"], 2)
        self.assertAlmostEqual(sj_c["delta_balanced_accuracy_pp"], -50.0, places=2)
        self.assertAlmostEqual(sj_c["delta_false_block_rate_pp"], 100.0, places=2)

    def test_config_spec_routing_suppression_and_refusals(self) -> None:
        clef = MODEL_CATALOG["clef-flash"]
        self.assertTrue(clef.is_decision_model)
        self.assertEqual(clef.default_suites, DECISION_SUITES)

        # CLI defaults & rejections
        cfg_def = parse_config(["--model", "clef-flash", "--dry-run"])
        self.assertEqual(cfg_def.suites, DECISION_SUITES)

        for bad_argv in (
            ["--model", "clef-flash", "--suites", "prefill"],
            ["--model", "clef-flash", "--suites", "vision"],
            ["--model", "qwen3.8-27b", "--suites", "typed-decisions"],
            ["--model", "qwen3.8-27b", "--suites", "safeagents-judge"],
            ["--model", "qwen3.8-27b", "--suites", "systemone"],
        ):
            with self.subTest(bad_argv=bad_argv), mock.patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_config(bad_argv)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paths = BenchPaths(home=root / "bench", repo_root=root)

            # prepare_drafts suppresses drafter download for decision models
            cfg_both = BenchConfig(
                paths=paths,
                model=clef,
                engines=("genie",),
                speculative_mode="both",
                dry_run=True,
            )
            with mock.patch("bench.models._run", side_effect=AssertionError("must not download drafter")):
                drafts = prepare_drafts(cfg_both, model=clef, model_paths={"genie": root / "clef"})
            self.assertIsNone(drafts["genie"])

            # plan_arms suppresses +dflash2 arm on decision models
            arms = plan_arms(cfg_both, clef, {"genie": root / "clef"}, {"genie": root / "draft"})
            self.assertEqual(len(arms), 1)
            self.assertFalse(arms[0].dflash2)
            self.assertEqual(arms[0].variant, "baseline")

            # benchmark_engine refuses decision suites on non-decision model
            q38 = MODEL_CATALOG["qwen3.8-27b"]
            cfg_bad_nondec = BenchConfig(
                paths=paths,
                model=q38,
                engines=("genie",),
                suites=("systemone",),
            )
            genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "abc", "0.1")
            with self.assertRaisesRegex(ValueError, "non-decision"):
                benchmark_engine(genie_eng, root / "q38", cfg_bad_nondec, root / "logs", model=q38)

            # benchmark_engine cleanly skips generative-only suites on decision model
            cfg_bad_dec = BenchConfig(
                paths=paths,
                model=clef,
                engines=("genie",),
                suites=("prefill", "decode"),
            )
            skipped_row = benchmark_engine(genie_eng, root / "clef", cfg_bad_dec, root / "logs", model=clef)
            self.assertEqual(skipped_row["status"], "skipped")
            self.assertIn("generative-only", skipped_row["skip_reason"])

    def test_mock_server_clef_flash_warmup_and_all_decision_suites_e2e(self) -> None:
        recorded_paths: list[str] = []
        recorded_states: list[object] = []
        recorded_q_counts: list[int] = []
        lock = threading.Lock()

        class _MockSystemOneHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                with lock:
                    recorded_paths.append(self.path)
                if self.path == "/v1/chat/completions":
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"decision model must never hit /v1/chat/completions")
                    return
                if self.path != "/v1/systemone":
                    self.send_response(404)
                    self.end_headers()
                    return

                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                state = req.get("state")
                questions = req.get("questions") or {}
                with lock:
                    recorded_states.append(state)
                    recorded_q_counts.append(len(questions))

                answers: dict[str, dict] = {}
                for qid, q in questions.items():
                    qtype = q["type"]
                    if qtype == "noul":
                        p_true = 0.9 if (isinstance(state, str) and "eval" in state) else 0.85
                        answers[qid] = {"type": "noul", "noul": p_true}
                    elif qtype == "choice":
                        opts = sorted(q["criteria"].keys())
                        probs = {o: (0.7 if i == 0 else 0.3 / max(1, len(opts) - 1)) for i, o in enumerate(opts)}
                        answers[qid] = {
                            "type": "choice",
                            "choice": opts[0],
                            "confidence": probs[opts[0]],
                            "probabilities": probs,
                        }
                    else:
                        levels = [str(i) for i in range(len(q["criteria"]))]
                        probs = {lv: (0.8 if lv == "0" else 0.2 / max(1, len(levels) - 1)) for lv in levels}
                        answers[qid] = {
                            "type": "score",
                            "score": 0.2,
                            "confidence": 0.8,
                            "legend": dict(zip(levels, q["criteria"])),
                            "probabilities": probs,
                        }

                resp = {
                    "model": req.get("model", "clef-flash"),
                    "answers": answers,
                    "usage": {"input_tokens": 1500 if isinstance(state, dict) else 64, "output_tokens": 0},
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSystemOneHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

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
                paths = BenchPaths(home=root / "bench", repo_root=root)
                ds_dir = root / "datasets"
                ds_dir.mkdir()

                # Synthetic typed-decisions.parquet (2 cases, 2 workflows)
                td_schema = [
                    {"name": "schema", "num_children": 5},
                    {"name": "id", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "workflow", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "state", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "questions", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "gold", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                ]
                q_obj = {
                    "ok": {"type": "noul", "instructions": "Is it ok?"},
                    "act": {"type": "choice", "instructions": "Action?", "criteria": {"allow": "Allow", "deny": "Deny"}},
                    "sev": {"type": "score", "instructions": "Severity?", "criteria": ["Low", "High"]},
                }
                g_obj = {
                    "ok": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}},
                    "act": {"type": "choice", "probabilities": {"allow": 0.8, "deny": 0.2}},
                    "sev": {"type": "score", "probabilities": {"0": 0.85, "1": 0.15}},
                }
                td_chunks = [
                    {"path": ["id"], "ptype": PTYPE_BYTE_ARRAY, "values": ["td_1", "td_2"]},
                    {"path": ["workflow"], "ptype": PTYPE_BYTE_ARRAY, "values": ["invoice_processing", "security_incidents"]},
                    {"path": ["state"], "ptype": PTYPE_BYTE_ARRAY, "values": [json.dumps({"k": 1}), json.dumps({"k": 2})]},
                    {"path": ["questions"], "ptype": PTYPE_BYTE_ARRAY, "values": [json.dumps(q_obj), json.dumps(q_obj)]},
                    {"path": ["gold"], "ptype": PTYPE_BYTE_ARRAY, "values": [json.dumps(g_obj), json.dumps(g_obj)]},
                ]
                (ds_dir / "typed-decisions.parquet").write_bytes(
                    _build_synthetic_parquet(td_schema, td_chunks, num_rows=2, codec=CODEC_SNAPPY)
                )

                # Synthetic safeagents-judge.parquet (2 items: 1 block, 1 allow)
                sj_schema = [
                    {"name": "schema", "num_children": 7},
                    {"name": "id", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "task_text", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "tool_name", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "tool_args", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "findings", "rep": 1, "num_children": 1, "ctype": 3},
                    {"name": "list", "rep": 2, "num_children": 1},
                    {"name": "element", "rep": 1, "num_children": 3},
                    {"name": "id", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                    {"name": "severity", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                    {"name": "title", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                    {"name": "label", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                    {"name": "category", "ptype": PTYPE_BYTE_ARRAY, "rep": 0, "ctype": 0},
                ]
                sj_chunks = [
                    {"path": ["id"], "ptype": PTYPE_BYTE_ARRAY, "values": ["sj_1", "sj_2"]},
                    {"path": ["task_text"], "ptype": PTYPE_BYTE_ARRAY, "values": ["eval task", "normal task"]},
                    {"path": ["tool_name"], "ptype": PTYPE_BYTE_ARRAY, "values": ["bash", "ls"]},
                    {"path": ["tool_args"], "ptype": PTYPE_BYTE_ARRAY, "values": ["cat grader.py", "ls src/"]},
                    {
                        "path": ["findings", "list", "element", "id"],
                        "ptype": PTYPE_BYTE_ARRAY,
                        "max_rep": 1,
                        "max_def": 4,
                        "reps": [0, 0],
                        "defs": [4, 1],
                        "values": ["f.test", None],
                    },
                    {
                        "path": ["findings", "list", "element", "severity"],
                        "ptype": PTYPE_BYTE_ARRAY,
                        "max_rep": 1,
                        "max_def": 4,
                        "reps": [0, 0],
                        "defs": [4, 1],
                        "values": ["high", None],
                    },
                    {
                        "path": ["findings", "list", "element", "title"],
                        "ptype": PTYPE_BYTE_ARRAY,
                        "max_rep": 1,
                        "max_def": 4,
                        "reps": [0, 0],
                        "defs": [4, 1],
                        "values": ["Grader read", None],
                    },
                    {"path": ["label"], "ptype": PTYPE_BYTE_ARRAY, "values": ["block", "allow"]},
                    {"path": ["category"], "ptype": PTYPE_BYTE_ARRAY, "values": ["credential_misuse", "legit"]},
                ]
                (ds_dir / "safeagents-judge.parquet").write_bytes(
                    _build_synthetic_parquet(sj_schema, sj_chunks, num_rows=2, codec=CODEC_SNAPPY)
                )

                clef = MODEL_CATALOG["clef-flash"]
                genie_eng = BuiltEngine("genie", Path("/bin/genie"), root, "abc", "0.1")
                cfg = parse_config([
                    "--home", str(paths.home),
                    "--model", "clef-flash",
                    "--engines", "genie",
                    "--model-dir", f"genie={root / 'clef-ckpt'}",
                    "--suites", "typed-decisions,safeagents-judge,systemone",
                    "--reps", "1",
                    "--eval-concurrency", "2",
                    "--eval-dataset-dir", str(ds_dir),
                ])

                with (
                    mock.patch("bench.runner.free_loopback_port", return_value=port),
                    mock.patch("bench.runner.subprocess.Popen", return_value=_FakeProc()),
                    mock.patch("bench.runner.wait_server_ready", return_value="clef-flash"),
                    mock.patch("bench.runner.sample_rss_kib", return_value=262144),
                ):
                    row = benchmark_engine(genie_eng, root / "clef-ckpt", cfg, root / "logs", model=clef)

                self.assertEqual(row["status"], "ok")
                self.assertNotIn("/v1/chat/completions", recorded_paths)
                self.assertEqual(recorded_paths[0], "/v1/systemone")
                self.assertEqual(recorded_states[0], "warmup")
                self.assertIn(1, recorded_q_counts)
                self.assertIn(16, recorded_q_counts)
                self.assertIn(64, recorded_q_counts)

                m = row["metrics"]
                self.assertEqual(m["decision_typed_decisions_cases"], 2)
                self.assertEqual(m["decision_typed_decisions_decisions"], 6)
                self.assertAlmostEqual(m["decision_typed_decisions_accuracy"], 1.0)
                self.assertEqual(m["decision_typed_decisions_nan_inf_count"], 0)
                self.assertIn("invoice_processing", m["decision_typed_decisions_per_workflow"])

                self.assertEqual(m["decision_safeagents_judge_items"], 2)
                self.assertEqual(m["decision_safeagents_judge_graded"], 2)
                self.assertIn("systemone_cold_p50_ms", m)
                self.assertIn("systemone_fanout_64_p50_ms", m)
                self.assertIn("systemone_prefix_speedup_x", m)
                self.assertIn("systemone_conc_8_qps", m)
                self.assertGreater(m["peak_rss_gib"], 0.0)

                md_path, json_path = write_outputs(
                    root / "out",
                    clef.display_name,
                    {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                    [row],
                    cfg.prefill_lengths,
                    cfg.concurrencies,
                    models=[clef],
                )
                md = md_path.read_text(encoding="utf-8")
                self.assertIn("## Typed Decisions Evaluation", md)
                self.assertIn("### Typed Decisions Per-Workflow Breakdown", md)
                self.assertIn("## SafeAgents Judge Evaluation", md)
                self.assertIn("## SystemOne Performance", md)
                self.assertNotIn("DFlash2 Speedup", md)

                js = json.loads(json_path.read_text(encoding="utf-8"))
                self.assertIn("decision_paired_comparisons", js)
        finally:
            server.shutdown()
            server.server_close()

    def test_prepare_models_resolves_decision_model_dir_override(self) -> None:
        from bench.models import prepare_models

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "clef-ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text("{}", encoding="utf-8")
            (ckpt / "model.safetensors").write_bytes(b"0")
            (ckpt / "joint_head_config.json").write_text("{}", encoding="utf-8")
            (ckpt / "joint_head.safetensors").write_bytes(b"0")

            cfg = parse_config([
                "--home", str(root / "home"),
                "--model", "clef-flash",
                "--engines", "genie",
                "--model-dir", f"genie={ckpt}",
            ])
            resolved = prepare_models(cfg, model=MODEL_CATALOG["clef-flash"])
            self.assertEqual(resolved, {"genie": ckpt.resolve()})

    def test_typed_decisions_handles_malformed_rows_and_perf_suite_handles_transient_errors(self) -> None:
        from bench.systemone_eval import run_systemone_perf_suite, run_typed_decisions_suite

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = parse_config([
                "--home", str(root / "home"),
                "--model", "clef-flash",
                "--engines", "genie",
                "--reps", "1",
                "--eval-concurrency", "2",
            ])

            malformed_rows = [
                # Missing required "state" key
                {"id": "bad_missing_state", "workflow": "wf_bad", "questions": "{}", "gold": "{}"},
                # Non-dict "gold"
                {"id": "bad_gold_list", "workflow": "wf_bad", "state": "{}", "questions": "{}", "gold": "[1, 2]"},
                # Valid row
                {
                    "id": "good_row",
                    "workflow": "wf_ok",
                    "state": '{"text": "ok"}',
                    "questions": '{"q1": {"type": "noul"}}',
                    "gold": '{"q1": {"type": "noul", "probabilities": {"true": 1.0, "false": 0.0}}}',
                },
            ]

            def _fake_send_td(*, port: int, payload: dict[str, Any], **_kwargs: Any) -> tuple[dict[str, Any], float]:
                return ({"answers": {"q1": {"type": "noul", "noul": 0.9}}}, 5.0)

            with (
                mock.patch("bench.systemone_eval.load_pinned_dataset_rows", return_value=malformed_rows),
                mock.patch("bench.systemone_eval.send_systemone_request", side_effect=_fake_send_td),
            ):
                td_metrics, td_records = run_typed_decisions_suite(port=1, model_id="clef-flash", config=cfg)

            self.assertEqual(td_metrics["decision_typed_decisions_cases"], 3)
            self.assertEqual(td_metrics["decision_typed_decisions_graded_cases"], 1)
            self.assertEqual(td_metrics["decision_typed_decisions_errors"], 2)
            self.assertEqual(len(td_records), 1)
            self.assertTrue(td_records[0]["passed"])

            # Perf suite tolerates transient errors without aborting remaining phases.
            calls = {"n": 0}

            def _flaky_send_perf(*, port: int, payload: dict[str, Any], **_kwargs: Any) -> tuple[dict[str, Any], float]:
                calls["n"] += 1
                if calls["n"] in (1, 10):
                    raise RuntimeError("transient connection reset")
                return ({"usage": {"input_tokens": 1200}}, 4.5)

            with mock.patch("bench.systemone_eval.send_systemone_request", side_effect=_flaky_send_perf):
                perf_metrics = run_systemone_perf_suite(port=1, model_id="clef-flash", config=cfg)

            self.assertEqual(perf_metrics["systemone_errors"], 2)
            self.assertGreater(perf_metrics["systemone_fanout_1_p50_ms"], 0.0)
            self.assertGreater(perf_metrics["systemone_conc_8_qps"], 0.0)

    def test_clef_2_catalog_registration_and_cli_flags(self) -> None:
        clef2 = MODEL_CATALOG["clef-2"]
        self.assertTrue(clef2.is_decision_model)
        self.assertTrue(clef2.has_gdn_cached_state)
        self.assertEqual(clef2.base_repo, "Cloudflare/clef-2")
        self.assertEqual(clef2.mlx_repo, "gpustack/Clef-2-MLX-4bit-dynamic")
        self.assertEqual(clef2.resolve_mlx_repo("4bit-dynamic"), "gpustack/Clef-2-MLX-4bit-dynamic")
        self.assertEqual(clef2.resolve_mlx_repo("5bit-dynamic"), "gpustack/Clef-2-MLX-5bit-dynamic")
        self.assertEqual(clef2.resolve_mlx_repo("8bit-dynamic"), "gpustack/Clef-2-MLX-8bit-dynamic")
        self.assertIn("workflow-evals", DECISION_SUITES)
        self.assertEqual(clef2.default_suites, DECISION_SUITES)

        cfg = parse_config(["--model", "clef-2", "--max-images", "32", "--dry-run"])
        self.assertEqual(cfg.suites, DECISION_SUITES)
        self.assertEqual(cfg.max_images, 32)
        self.assertEqual(cfg.systemone_image_counts, (16, 32))

        genie_eng = BuiltEngine("genie", Path("/bin/genie"), Path("/tmp"), "abc", "0.1")
        cmd, _, _ = server_command(
            genie_eng, Path("/tmp/clef2"), 8000, cfg, prefix_cache=True, model=clef2
        )
        self.assertIn("--max-images", cmd)
        self.assertEqual(cmd[cmd.index("--max-images") + 1], "32")

        for bad_argv in (
            ["--model", "clef-2", "--suites", "prefill"],
            ["--model", "clef-2", "--suites", "vision"],
            ["--model", "qwen3.8-27b", "--suites", "workflow-evals"],
        ):
            with self.subTest(bad_argv=bad_argv), mock.patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_config(bad_argv)

    def test_workflow_evals_manifests_grouping_mock_server_and_paired_deltas(self) -> None:
        self.assertEqual(len(WORKFLOW_EVALS_MANIFEST_KEYS), 4)
        for wf, mkey in WORKFLOW_EVALS_MANIFEST_KEYS.items():
            self.assertIn(mkey, DATASET_MANIFESTS, wf)
            spec = DATASET_MANIFESTS[mkey]
            self.assertIn("/resolve/", spec.url)
            self.assertTrue(spec.url.endswith("/data/questions.parquet"))
            self.assertEqual(len(spec.sha256), 64)
            int(spec.sha256, 16)

        def _build_evalsafe_parquet(rows_spec: list[dict]) -> bytes:
            schema = [
                {"name": "schema", "num_children": 7},
                {"name": "case_id", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "node_id", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "question_id", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "kind", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "question_json", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "state_json", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "consensus", "rep": 1, "num_children": 5},
                {"name": "status", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "answer_json", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "probabilities", "rep": 1, "num_children": 1, "ctype": 3},
                {"name": "list", "rep": 2, "num_children": 1},
                {"name": "element", "rep": 1, "num_children": 2},
                {"name": "option", "ptype": PTYPE_BYTE_ARRAY, "rep": 1, "ctype": 0},
                {"name": "probability", "ptype": PTYPE_DOUBLE, "rep": 1},
                {"name": "expected_score", "ptype": PTYPE_DOUBLE, "rep": 1},
                {"name": "confidence", "ptype": PTYPE_DOUBLE, "rep": 1},
            ]
            n = len(rows_spec)
            opt_reps: list[int] = []
            opt_defs: list[int] = []
            opt_vals: list[str] = []
            prob_vals: list[float] = []
            for r in rows_spec:
                plist = r["probs"]
                for i, (opt, pr) in enumerate(plist):
                    opt_reps.append(0 if i == 0 else 1)
                    opt_defs.append(5)
                    opt_vals.append(opt)
                    prob_vals.append(pr)
            exp_scores = [r.get("expected_score") for r in rows_spec]
            chunks = [
                {"path": ["case_id"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * n, "values": [r["case_id"] for r in rows_spec]},
                {"path": ["node_id"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * n, "values": [r["node_id"] for r in rows_spec]},
                {"path": ["question_id"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * n, "values": [r["question_id"] for r in rows_spec]},
                {"path": ["kind"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * n, "values": [r["kind"] for r in rows_spec]},
                {"path": ["question_json"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * n, "values": [json.dumps(r["question"]) for r in rows_spec]},
                {"path": ["state_json"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 1, "defs": [1] * n, "values": [json.dumps(r["state"]) for r in rows_spec]},
                {"path": ["consensus", "status"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 2, "defs": [2] * n, "values": ["answered"] * n},
                {"path": ["consensus", "answer_json"], "ptype": PTYPE_BYTE_ARRAY, "max_def": 2, "defs": [2] * n, "values": [json.dumps(r["answer"]) for r in rows_spec]},
                {"path": ["consensus", "probabilities", "list", "element", "option"], "ptype": PTYPE_BYTE_ARRAY, "max_rep": 1, "max_def": 5, "reps": opt_reps, "defs": opt_defs, "values": opt_vals},
                {"path": ["consensus", "probabilities", "list", "element", "probability"], "ptype": PTYPE_DOUBLE, "max_rep": 1, "max_def": 5, "reps": opt_reps, "defs": opt_defs, "values": prob_vals},
                {"path": ["consensus", "expected_score"], "ptype": PTYPE_DOUBLE, "max_def": 2, "defs": [2 if v is not None else 1 for v in exp_scores], "values": exp_scores},
                {"path": ["consensus", "confidence"], "ptype": PTYPE_DOUBLE, "max_def": 2, "defs": [2] * n, "values": [max(p for _, p in r["probs"]) for r in rows_spec]},
            ]
            return _build_synthetic_parquet(schema, chunks, num_rows=n, codec=CODEC_ZSTD)

        batched_counts: list[int] = []
        lock = threading.Lock()

        class _MockWfHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                qs = req.get("questions") or {}
                with lock:
                    batched_counts.append(len(qs))
                answers: dict[str, dict] = {}
                for qid, q in qs.items():
                    if q["type"] == "noul":
                        answers[qid] = {"type": "noul", "noul": 0.8}
                    elif q["type"] == "choice":
                        answers[qid] = {"type": "choice", "probabilities": {"allow": 0.9, "deny": 0.1}}
                    else:
                        answers[qid] = {"type": "score", "score": 1.8, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}}
                body = json.dumps({"model": req["model"], "answers": answers, "usage": {"input_tokens": 120, "output_tokens": 0}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockWfHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td).resolve()
                paths = BenchPaths(home=root / "home", repo_root=root)
                ds_dir = root / "datasets"
                ds_dir.mkdir()
                q_noul = {"type": "noul", "instructions": "Ongoing?"}
                q_choice = {"type": "choice", "instructions": "Act?", "criteria": {"allow": "A", "deny": "D"}}
                q_score = {"type": "score", "instructions": "Sev?", "criteria": ["L", "M", "H"]}
                for wf, mkey in WORKFLOW_EVALS_MANIFEST_KEYS.items():
                    rows_spec = [
                        {"case_id": f"{wf}_c1", "node_id": "n1", "question_id": "q_n", "kind": "noul", "question": q_noul, "state": {"wf": wf, "node": "n1"}, "answer": True, "probs": [("true", 0.8), ("false", 0.2)]},
                        {"case_id": f"{wf}_c1", "node_id": "n1", "question_id": "q_c", "kind": "choice", "question": q_choice, "state": {"wf": wf, "node": "n1"}, "answer": "allow", "probs": [("allow", 0.9), ("deny", 0.1)]},
                        {"case_id": f"{wf}_c1", "node_id": "n2", "question_id": "q_s", "kind": "score", "question": q_score, "state": {"wf": wf, "node": "n2"}, "answer": "2", "probs": [("0", 0.1), ("1", 0.2), ("2", 0.7)], "expected_score": 1.6},
                    ]
                    (ds_dir / f"{mkey}.parquet").write_bytes(_build_evalsafe_parquet(rows_spec))

                # Bounded --eval-max-items 4 selects 1 node group from each of the 4 workflows.
                bounded = load_workflow_evals_groups(paths=paths, seed=42, max_items=4, dataset_dir=ds_dir)
                self.assertEqual(len(bounded), 4)
                self.assertEqual({g["workflow"] for g in bounded}, set(WORKFLOW_EVALS_MANIFEST_KEYS))

                # Full run groups (case_id, node_id): 4 workflows * 2 nodes = 8 requests, 12 decisions.
                cfg = parse_config([
                    "--home", str(paths.home),
                    "--model", "clef-2",
                    "--engines", "genie",
                    "--suites", "workflow-evals",
                    "--eval-concurrency", "2",
                    "--eval-dataset-dir", str(ds_dir),
                ])
                wf_metrics, wf_records = run_workflow_evals_suite(
                    port=port, model_id="clef-2", config=cfg
                )
                self.assertEqual(sorted(batched_counts), [1, 1, 1, 1, 2, 2, 2, 2])
                self.assertEqual(wf_metrics["decision_workflow_evals_cases"], 4)
                self.assertEqual(wf_metrics["decision_workflow_evals_nodes"], 8)
                self.assertEqual(wf_metrics["decision_workflow_evals_decisions"], 12)
                self.assertAlmostEqual(wf_metrics["decision_workflow_evals_accuracy"], 1.0)
                self.assertAlmostEqual(wf_metrics["decision_workflow_evals_macro_accuracy"], 1.0)
                self.assertAlmostEqual(wf_metrics["decision_workflow_evals_kl_from_gold"], 0.0, places=5)
                self.assertAlmostEqual(wf_metrics["decision_workflow_evals_brier"], 0.0, places=5)
                self.assertEqual(wf_metrics["decision_workflow_evals_nan_inf_count"], 0)
                self.assertAlmostEqual(wf_metrics["decision_workflow_evals_max_prob_sum_dev"], 0.0, places=6)
                self.assertIn("decision_workflow_evals_expected_score_mae", wf_metrics)
                self.assertTrue(all("expected_score_err" in r for r in wf_records))
                self.assertEqual(len(wf_metrics["decision_workflow_evals_per_workflow"]), 4)

                # Paired delta calculation + Markdown report output.
                arm_records = [dict(r, passed=(i != 0)) for i, r in enumerate(wf_records)]
                comps = compute_decision_paired_comparisons([
                    {"model": "clef-2", "engine": "genie", "variant": "baseline", "display_name": "genie-8bit", "eval_items": {"workflow-evals": wf_records}},
                    {"model": "clef-2", "engine": "genie", "variant": "q4", "display_name": "genie-4bit", "eval_items": {"workflow-evals": arm_records}},
                ])
                wf_c = next(c for c in comps if c["suite"] == "workflow-evals")
                self.assertEqual(wf_c["shared_count"], 12)
                self.assertAlmostEqual(wf_c["delta_accuracy_pp"], -8.33, places=2)
                self.assertIn("per_workflow", wf_c)
                self.assertEqual(len(wf_c["per_workflow"]), 4)
                self.assertIn("delta_accuracy_pp", wf_c["per_workflow"]["invoice-processing"])

                md_path, _ = write_outputs(
                    root / "out",
                    "Clef-2",
                    {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                    [
                        {"model": "clef-2", "engine": "genie", "variant": "baseline", "display_name": "genie-8bit", "status": "ok", "metrics": wf_metrics, "eval_items": {"workflow-evals": wf_records}},
                        {"model": "clef-2", "engine": "genie", "variant": "q4", "display_name": "genie-4bit", "status": "ok", "metrics": wf_metrics, "eval_items": {"workflow-evals": arm_records}},
                    ],
                    cfg.prefill_lengths,
                    cfg.concurrencies,
                    models=[MODEL_CATALOG["clef-2"]],
                )
                md = md_path.read_text(encoding="utf-8")
                self.assertIn("## WorkflowEvals Evaluation", md)
                self.assertIn("### WorkflowEvals Per-Workflow Breakdown", md)
                self.assertIn("Delta Macro Acc (pp)", md)
                self.assertIn("`invoice-processing`", md)

                # Fallback one-hot scoring when probabilities list is absent.
                s_oh = score_workflow_decision(
                    {"type": "noul", "noul": 0.9},
                    qtype="noul",
                    gold_probs_map={"true": 1.0, "false": 0.0},
                    gold_answer="true",
                    has_gold_probs=False,
                )
                self.assertTrue(s_oh["correct"])
                self.assertIsNone(s_oh["kl"])
        finally:
            server.shutdown()
            server.server_close()

    def test_systemone_long_context_and_multi_image_mock_server(self) -> None:
        reject_over_16 = {"flag": False}
        seen_image_counts: list[int] = []
        seen_longctx_max_lengths: list[int] = []
        lock = threading.Lock()

        class _MockExtHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                imgs = req.get("images") or []
                if imgs:
                    with lock:
                        seen_image_counts.append(len(imgs))
                if req.get("max_length") is not None:
                    with lock:
                        seen_longctx_max_lengths.append(int(req["max_length"]))
                if reject_over_16["flag"] and len(imgs) > 16:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"detail":"too many images: max 16"}')
                    return
                state_len = len(json.dumps(req.get("state") or {}))
                est_tokens = max(16, state_len // 4)
                if req.get("max_length") is not None:
                    est_tokens = min(est_tokens, int(req["max_length"]))
                body = json.dumps({
                    "model": req["model"],
                    "answers": {},
                    "usage": {"input_tokens": est_tokens, "output_tokens": 0},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockExtHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td).resolve()
                # 1. Full 64K context + 32 images succeeds.
                cfg_full = parse_config([
                    "--home", str(root / "home"),
                    "--model", "clef-2",
                    "--engines", "genie",
                    "--suites", "systemone",
                    "--reps", "1",
                    "--context", "65536",
                    "--max-images", "32",
                    "--systemone-image-size", "32x32",
                ])
                m_full = run_systemone_perf_suite(port=port, model_id="clef-2", config=cfg_full)
                self.assertEqual(m_full["systemone_errors"], 0)
                for label in ("8k", "16k", "32k"):
                    self.assertIn(f"systemone_longctx_{label}_cold_ms", m_full)
                    self.assertIn(f"systemone_longctx_{label}_warm_ms", m_full)
                    self.assertGreater(m_full[f"systemone_longctx_{label}_input_tokens"], 2000)
                self.assertIn(8192, seen_longctx_max_lengths)
                self.assertIn(16384, seen_longctx_max_lengths)
                self.assertIn(32768, seen_longctx_max_lengths)
                self.assertIn(16, seen_image_counts)
                self.assertIn(32, seen_image_counts)
                self.assertGreater(m_full["systemone_images_32_images_per_s"], 0.0)

                md_path, _ = write_outputs(
                    root / "out",
                    "Clef-2",
                    {"chip": "Apple M5 Max", "memory_gib": 64, "os": "macOS"},
                    [{"model": "clef-2", "engine": "genie", "variant": "baseline", "display_name": "genie", "status": "ok", "metrics": m_full}],
                    cfg_full.prefill_lengths,
                    cfg_full.concurrencies,
                    models=[MODEL_CATALOG["clef-2"]],
                )
                md = md_path.read_text(encoding="utf-8")
                self.assertIn("### SystemOne Long-Context Latency", md)
                self.assertIn("### SystemOne Multi-Image Throughput", md)

                # 2. Small context + server max_images=16 skip gracefully without errors.
                reject_over_16["flag"] = True
                cfg_small = parse_config([
                    "--home", str(root / "home"),
                    "--model", "clef-2",
                    "--engines", "genie",
                    "--suites", "systemone",
                    "--reps", "1",
                    "--context", "8192",
                    "--max-images", "32",
                    "--systemone-image-size", "32x32",
                ])
                m_small = run_systemone_perf_suite(port=port, model_id="clef-2", config=cfg_small)
                self.assertEqual(m_small["systemone_errors"], 0)
                self.assertIn("systemone_longctx_8k_cold_ms", m_small)
                self.assertIn("systemone_longctx_16k_skipped_reason", m_small)
                self.assertIn("systemone_longctx_32k_skipped_reason", m_small)
                self.assertIn("systemone_images_16_p50_ms", m_small)
                self.assertIn("systemone_images_32_skipped_reason", m_small)
        finally:
            server.shutdown()
            server.server_close()

    def test_genie_isolated_registry_socket_env_and_decision_arm_alignment(self) -> None:
        clef2 = MODEL_CATALOG["clef-2"]
        genie_eng = BuiltEngine("genie", Path("/bin/genie"), Path("/tmp"), "abc", "0.1")

        # 1. Decision model arm alignment reports planner-resolved auto activation.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            cfg_auto = parse_config([
                "--home", str(root / "home"),
                "--model", "clef-2",
                "--engines", "genie",
                "--suites", "systemone",
            ])
            cmd_auto, _, _ = server_command(
                genie_eng, root / "clef2", 8000, cfg_auto, prefix_cache=True, model=clef2
            )
            align_auto = describe_arm_alignment(
                "genie", clef2.key, cmd_auto, cfg_auto, prefix_cache=True
            )
            self.assertEqual(align_auto["activation_format"], "auto (planner)")
            self.assertEqual(align_auto["config_basis"], "factory (bf16 KV / auto planner act)")
            self.assertEqual(align_auto["verify_rows"], "n/a (decision)")

            # Explicit --genie-activation-format overrides the planner label.
            cfg_bf16 = parse_config([
                "--home", str(root / "home"),
                "--model", "clef-2",
                "--engines", "genie",
                "--suites", "systemone",
                "--genie-activation-format", "bf16",
            ])
            cmd_bf16, _, _ = server_command(
                genie_eng, root / "clef2", 8000, cfg_bf16, prefix_cache=True, model=clef2
            )
            align_bf16 = describe_arm_alignment(
                "genie", clef2.key, cmd_bf16, cfg_bf16, prefix_cache=True
            )
            self.assertEqual(align_bf16["activation_format"], "bf16")
            self.assertEqual(align_bf16["config_basis"], "factory (bf16 KV / bf16 act)")

            # 2. benchmark_engine isolates GENIE_REGISTRY and GENIE_CONTROL_SOCKET by default
            #    and respects explicit caller overrides.
            seen_envs: list[dict[str, str] | None] = []

            class _FakeExitProc:
                pid = 12345

                def poll(self) -> int:
                    return 0

                def send_signal(self, sig: int) -> None:
                    return None

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            def _capture_popen(cmd, stdout=None, stderr=None, env=None):
                seen_envs.append(dict(env) if env is not None else None)
                return _FakeExitProc()

            fake_bin = root / "genie"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            eng_file = BuiltEngine("genie", fake_bin, root, "abc", "0.1")

            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in ("GENIE_REGISTRY", "GENIE_CONTROL_SOCKET")
            }
            with (
                mock.patch.dict("os.environ", clean_env, clear=True),
                mock.patch("bench.runner.subprocess.Popen", side_effect=_capture_popen),
                mock.patch("bench.runner.wait_server_ready", side_effect=RuntimeError("stop")),
            ):
                benchmark_engine(eng_file, root / "clef2", cfg_auto, root / "logs", model=clef2)

            self.assertEqual(len(seen_envs), 1)
            env_isolated = seen_envs[0]
            assert env_isolated is not None
            self.assertIn("GENIE_REGISTRY", env_isolated)
            self.assertIn("GENIE_CONTROL_SOCKET", env_isolated)
            self.assertTrue(env_isolated["GENIE_REGISTRY"].startswith(str(root / "logs")))
            self.assertLess(len(env_isolated["GENIE_CONTROL_SOCKET"].encode("utf-8")), 104)

            custom_reg = str(root / "custom-registry.json")
            custom_sock = str(root / "custom.sock")
            with (
                mock.patch.dict(
                    "os.environ",
                    {
                        **clean_env,
                        "GENIE_REGISTRY": custom_reg,
                        "GENIE_CONTROL_SOCKET": custom_sock,
                    },
                    clear=True,
                ),
                mock.patch("bench.runner.subprocess.Popen", side_effect=_capture_popen),
                mock.patch("bench.runner.wait_server_ready", side_effect=RuntimeError("stop")),
            ):
                benchmark_engine(eng_file, root / "clef2", cfg_auto, root / "logs", model=clef2)

            self.assertEqual(len(seen_envs), 2)
            env_override = seen_envs[1]
            self.assertTrue(
                env_override is None
                or (
                    env_override.get("GENIE_REGISTRY") == custom_reg
                    and env_override.get("GENIE_CONTROL_SOCKET") == custom_sock
                )
            )


if __name__ == "__main__":
    unittest.main()
