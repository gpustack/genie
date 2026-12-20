"""Pure-stdlib Snappy + zero-dep ZSTD + Thrift Compact + Parquet reader with optional pyarrow fast path.

Supports Parquet v1/v2 data pages, dictionary pages (`PLAIN`, `PLAIN_DICTIONARY`,
`RLE_DICTIONARY`, `RLE`), `UNCOMPRESSED`, `SNAPPY`, and `ZSTD` block codecs,
primitive types (`BOOLEAN`, `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BYTE_ARRAY`,
`FIXED_LEN_BYTE_ARRAY`), and Dremel nested `LIST` / `STRUCT` reconstruction.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass, field
import functools
import importlib
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any, Callable


PARQUET_MAGIC = b"PAR1"

# Parquet Thrift Type enum
PTYPE_BOOLEAN = 0
PTYPE_INT32 = 1
PTYPE_INT64 = 2
PTYPE_INT96 = 3
PTYPE_FLOAT = 4
PTYPE_DOUBLE = 5
PTYPE_BYTE_ARRAY = 6
PTYPE_FIXED_LEN_BYTE_ARRAY = 7

# Parquet Thrift Encoding enum
ENC_PLAIN = 0
ENC_PLAIN_DICTIONARY = 2
ENC_RLE = 3
ENC_RLE_DICTIONARY = 8

# Parquet Thrift CompressionCodec enum
CODEC_UNCOMPRESSED = 0
CODEC_SNAPPY = 1
CODEC_ZSTD = 6

_ZSTD_CONTENTSIZE_UNKNOWN = (1 << 64) - 1
_ZSTD_CONTENTSIZE_ERROR = (1 << 64) - 2
_ZSTD_CLI_CANDIDATES = ("/opt/homebrew/bin/zstd", "/usr/local/bin/zstd")
_LIBZSTD_CANDIDATES = (
    "/opt/homebrew/lib/libzstd.dylib",
    "/usr/local/lib/libzstd.dylib",
    "libzstd.dylib",
    "libzstd.so.1",
    "libzstd.so",
)

# Parquet Thrift PageType enum
PAGE_DATA = 0
PAGE_INDEX = 1
PAGE_DICTIONARY = 2
PAGE_DATA_V2 = 3

# Parquet Thrift FieldRepetitionType enum
REP_REQUIRED = 0
REP_OPTIONAL = 1
REP_REPEATED = 2

# Parquet Thrift ConvertedType enum (relevant subset)
CTYPE_UTF8 = 0
CTYPE_LIST = 3
CTYPE_ENUM = 4
CTYPE_JSON = 22


class ParquetError(ValueError):
    """Base error for invalid or unsupported Parquet files."""


class ParquetFormatError(ParquetError):
    """Raised on corrupt magic, Thrift framing, Snappy stream, or RLE payload."""


class UnsupportedParquetCodecError(ParquetError):
    """Raised when a Parquet column chunk uses an unsupported compression codec."""


def snappy_decompress(src: bytes | bytearray | memoryview) -> bytes:
    """Decompress a raw Google Snappy block using pure Python stdlib."""

    mv = memoryview(src)
    n = len(mv)
    if n == 0:
        raise ParquetFormatError("empty Snappy block")

    pos = 0
    uncompressed_len = 0
    shift = 0
    while True:
        if pos >= n:
            raise ParquetFormatError("truncated Snappy uncompressed-length varint")
        b = mv[pos]
        pos += 1
        uncompressed_len |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
        if shift > 35:
            raise ParquetFormatError("overflow in Snappy uncompressed-length varint")

    out = bytearray()
    while pos < n:
        tag = mv[pos]
        pos += 1
        kind = tag & 0x03

        if kind == 0:
            # Literal run
            lit_len = tag >> 2
            if lit_len < 60:
                lit_len += 1
            else:
                extra_bytes = lit_len - 59
                if pos + extra_bytes > n:
                    raise ParquetFormatError("truncated Snappy literal length")
                lit_len = int.from_bytes(mv[pos : pos + extra_bytes], "little") + 1
                pos += extra_bytes
            if pos + lit_len > n:
                raise ParquetFormatError("truncated Snappy literal payload")
            out.extend(mv[pos : pos + lit_len])
            pos += lit_len
            continue

        if kind == 1:
            length = ((tag >> 2) & 0x07) + 4
            if pos >= n:
                raise ParquetFormatError("truncated Snappy 1-byte copy offset")
            offset = ((tag & 0xE0) << 3) | mv[pos]
            pos += 1
        elif kind == 2:
            length = (tag >> 2) + 1
            if pos + 2 > n:
                raise ParquetFormatError("truncated Snappy 2-byte copy offset")
            offset = int.from_bytes(mv[pos : pos + 2], "little")
            pos += 2
        else:
            length = (tag >> 2) + 1
            if pos + 4 > n:
                raise ParquetFormatError("truncated Snappy 4-byte copy offset")
            offset = int.from_bytes(mv[pos : pos + 4], "little")
            pos += 4

        if offset <= 0 or offset > len(out):
            raise ParquetFormatError(
                f"invalid Snappy backreference offset {offset} at output length {len(out)}"
            )
        if offset >= length:
            start = len(out) - offset
            out.extend(out[start : start + length])
        else:
            for _ in range(length):
                out.append(out[-offset])

    if len(out) != uncompressed_len:
        raise ParquetFormatError(
            f"Snappy uncompressed length mismatch: expected {uncompressed_len}, got {len(out)}"
        )
    return bytes(out)


@functools.lru_cache(maxsize=1)
def _resolve_stdlib_zstd() -> Callable[[bytes], bytes] | None:
    try:
        mod = importlib.import_module("compression.zstd")
    except ImportError:
        return None
    dec = getattr(mod, "decompress", None)
    return dec if callable(dec) else None


@functools.lru_cache(maxsize=1)
def _resolve_zstandard_pkg() -> Callable[[bytes, int | None], bytes] | None:
    try:
        mod = importlib.import_module("zstandard")
    except ImportError:
        return None
    cls = getattr(mod, "ZstdDecompressor", None)
    if cls is None:
        return None

    def _dec(raw: bytes, expected_len: int | None) -> bytes:
        dctx = cls()
        if expected_len is not None:
            return dctx.decompress(raw, max_output_size=expected_len)
        return dctx.decompress(raw)

    return _dec


def _load_libzstd() -> Any | None:
    candidates: list[str] = []
    found = ctypes.util.find_library("zstd")
    if found:
        candidates.append(found)
    candidates.extend(_LIBZSTD_CANDIDATES)
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        if not (hasattr(lib, "ZSTD_decompress") and hasattr(lib, "ZSTD_isError") and hasattr(lib, "ZSTD_getErrorName")):
            continue
        lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_decompress.restype = ctypes.c_size_t
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
        lib.ZSTD_getErrorName.restype = ctypes.c_char_p
        if hasattr(lib, "ZSTD_getFrameContentSize"):
            lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
        return lib
    return None


@functools.lru_cache(maxsize=1)
def _resolve_libzstd_fn() -> Callable[[bytes, int | None], bytes] | None:
    lib = _load_libzstd()
    if lib is None:
        return None

    def _dec(raw: bytes, expected_len: int | None) -> bytes:
        if expected_len is None:
            if not hasattr(lib, "ZSTD_getFrameContentSize"):
                raise ParquetFormatError("libzstd missing ZSTD_getFrameContentSize and no expected length provided")
            content_sz = int(lib.ZSTD_getFrameContentSize(raw, len(raw)))
            if content_sz == _ZSTD_CONTENTSIZE_ERROR:
                raise ParquetFormatError("corrupt ZSTD frame header")
            if content_sz == _ZSTD_CONTENTSIZE_UNKNOWN:
                raise ParquetFormatError("ZSTD frame has unknown content size and no expected length provided")
            dst_cap = content_sz
        else:
            dst_cap = expected_len
        if dst_cap < 0:
            raise ParquetFormatError(f"invalid ZSTD uncompressed length {dst_cap}")
        dst = ctypes.create_string_buffer(dst_cap)
        ret = int(lib.ZSTD_decompress(dst, dst_cap, raw, len(raw)))
        if lib.ZSTD_isError(ret):
            err_raw = lib.ZSTD_getErrorName(ret)
            err_msg = err_raw.decode("utf-8", errors="replace") if err_raw else f"code {ret}"
            raise ParquetFormatError(f"ZSTD decompression failed: {err_msg}")
        return dst.raw[:ret]

    return _dec


def _find_zstd_cli() -> str | None:
    which = shutil.which("zstd")
    if which:
        return which
    for cand in _ZSTD_CLI_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return None


@functools.lru_cache(maxsize=1)
def _resolve_zstd_cli_fn() -> Callable[[bytes, int | None], bytes] | None:
    zstd_bin = _find_zstd_cli()
    if zstd_bin is None:
        return None

    def _dec(raw: bytes, _expected_len: int | None) -> bytes:
        proc = subprocess.run([zstd_bin, "-dc"], input=raw, capture_output=True, check=False)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ParquetFormatError(f"zstd CLI decompression failed: {stderr[:240]}")
        return proc.stdout

    return _dec


def zstd_decompress(
    src: bytes | bytearray | memoryview,
    expected_len: int | None = None,
) -> bytes:
    """Decompress a ZSTD frame with zero mandatory third-party Python dependencies.

    Backend priority:
    1. Python 3.14+ stdlib ``compression.zstd.decompress``
    2. Optional ``zstandard.ZstdDecompressor``
    3. Optional ``ctypes`` ``libzstd`` (``ZSTD_decompress``)
    4. Subprocess fallback ``zstd -dc``
    """

    raw = bytes(src)
    if not raw:
        if expected_len == 0:
            return b""
        raise ParquetFormatError("empty ZSTD block")
    if expected_len is not None and expected_len < 0:
        raise ParquetFormatError(f"invalid expected ZSTD uncompressed length {expected_len}")

    out: bytes | None = None
    stdlib_dec = _resolve_stdlib_zstd()
    if stdlib_dec is not None:
        try:
            out = stdlib_dec(raw)
        except Exception as exc:
            raise ParquetFormatError(f"ZSTD decompression failed: {exc}") from exc
    else:
        pkg_dec = _resolve_zstandard_pkg()
        if pkg_dec is not None:
            try:
                out = pkg_dec(raw, expected_len)
            except Exception as exc:
                raise ParquetFormatError(f"ZSTD decompression failed: {exc}") from exc
        else:
            lib_dec = _resolve_libzstd_fn()
            if lib_dec is not None:
                out = lib_dec(raw, expected_len)
            else:
                cli_dec = _resolve_zstd_cli_fn()
                if cli_dec is not None:
                    out = cli_dec(raw, expected_len)

    if out is None:
        raise UnsupportedParquetCodecError(
            "ZSTD Parquet decompression unavailable: install Python 3.14+ (compression.zstd), "
            "libzstd, zstd CLI, or zstandard"
        )
    if expected_len is not None and len(out) != expected_len:
        raise ParquetFormatError(
            f"ZSTD uncompressed length mismatch: expected {expected_len}, got {len(out)}"
        )
    return out


def _decompress_payload(raw: bytes, codec: int, *, expected_len: int | None = None) -> bytes:
    if codec == CODEC_UNCOMPRESSED:
        return raw
    if codec == CODEC_SNAPPY:
        return snappy_decompress(raw)
    if codec == CODEC_ZSTD:
        return zstd_decompress(raw, expected_len=expected_len)
    raise UnsupportedParquetCodecError(
        f"unsupported Parquet compression codec {codec} "
        "(supported: UNCOMPRESSED=0, SNAPPY=1, ZSTD=6)"
    )


class ThriftCompactReader:
    """Minimal Apache Thrift Compact Protocol decoder."""

    def __init__(self, buf: bytes | bytearray | memoryview, pos: int = 0) -> None:
        self.buf = memoryview(buf)
        self.pos = pos
        self.end = len(self.buf)

    def read_byte(self) -> int:
        if self.pos >= self.end:
            raise ParquetFormatError("unexpected EOF in Thrift Compact stream")
        b = self.buf[self.pos]
        self.pos += 1
        return b

    def read_varint(self) -> int:
        shift = 0
        res = 0
        while True:
            b = self.read_byte()
            res |= (b & 0x7F) << shift
            if not (b & 0x80):
                return res
            shift += 7
            if shift > 70:
                raise ParquetFormatError("varint overflow in Thrift Compact stream")

    def read_zigzag(self) -> int:
        n = self.read_varint()
        return (n >> 1) ^ -(n & 1)

    def read_binary(self) -> bytes:
        n = self.read_varint()
        if n < 0 or self.pos + n > self.end:
            raise ParquetFormatError("truncated Thrift binary field")
        data = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return data

    def read_struct(self) -> dict[int, Any]:
        fields: dict[int, Any] = {}
        last_field_id = 0
        while True:
            b = self.read_byte()
            if b == 0:
                break
            delta = (b >> 4) & 0x0F
            ftype = b & 0x0F
            if delta == 0:
                field_id = self.read_zigzag()
            else:
                field_id = last_field_id + delta
            last_field_id = field_id
            fields[field_id] = self._read_field_value(ftype)
        return fields

    def _read_field_value(self, ftype: int) -> Any:
        if ftype == 1:
            return True
        if ftype == 2:
            return False
        return self._read_collection_elem(ftype)

    def _read_collection_elem(self, etype: int) -> Any:
        if etype in (1, 2):
            return self.read_byte() != 0
        if etype == 3:
            b = self.read_byte()
            return b - 256 if b >= 128 else b
        if etype in (4, 5, 6):
            return self.read_zigzag()
        if etype == 7:
            if self.pos + 8 > self.end:
                raise ParquetFormatError("truncated Thrift double field")
            val = struct.unpack_from("<d", self.buf, self.pos)[0]
            self.pos += 8
            return val
        if etype == 8:
            return self.read_binary()
        if etype in (9, 10):
            hdr = self.read_byte()
            size = (hdr >> 4) & 0x0F
            if size == 15:
                size = self.read_varint()
            elem_type = hdr & 0x0F
            return [self._read_collection_elem(elem_type) for _ in range(size)]
        if etype == 11:
            size = self.read_varint()
            if size == 0:
                return {}
            kv = self.read_byte()
            kt = (kv >> 4) & 0x0F
            vt = kv & 0x0F
            return {
                self._read_collection_elem(kt): self._read_collection_elem(vt)
                for _ in range(size)
            }
        if etype == 12:
            return self.read_struct()
        raise ParquetFormatError(f"unknown Thrift Compact type {etype}")


def decode_rle_bit_packed(buf: bytes | memoryview, bit_width: int, count: int) -> list[int]:
    """Decode Parquet RLE / bit-packing hybrid integer sequence."""

    if count == 0:
        return []
    if bit_width == 0:
        return [0] * count

    mv = memoryview(buf)
    n = len(mv)
    pos = 0
    byte_width = (bit_width + 7) // 8
    mask = (1 << bit_width) - 1
    out: list[int] = []

    while len(out) < count:
        if pos >= n:
            raise ParquetFormatError("truncated RLE/bit-packed stream")
        hdr = 0
        shift = 0
        while True:
            if pos >= n:
                raise ParquetFormatError("truncated RLE/bit-packed header varint")
            b = mv[pos]
            pos += 1
            hdr |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7

        if hdr & 1:
            num_vals = (hdr >> 1) * 8
            total_bytes = (num_vals * bit_width + 7) // 8
            if pos + total_bytes > n:
                raise ParquetFormatError("truncated bit-packed run")
            bit_acc = int.from_bytes(mv[pos : pos + total_bytes], "little")
            pos += total_bytes
            take = min(num_vals, count - len(out))
            for i in range(take):
                out.append((bit_acc >> (i * bit_width)) & mask)
        else:
            run_len = hdr >> 1
            if pos + byte_width > n:
                raise ParquetFormatError("truncated RLE run value")
            val = int.from_bytes(mv[pos : pos + byte_width], "little")
            pos += byte_width
            need = min(run_len, count - len(out))
            out.extend([val] * need)

    return out


def _decode_plain_values(
    buf: bytes | memoryview,
    physical_type: int,
    count: int,
    *,
    type_length: int | None = None,
    decode_utf8: bool = False,
) -> list[Any]:
    if count == 0:
        return []
    mv = memoryview(buf)
    n = len(mv)
    vals: list[Any] = []
    pos = 0

    if physical_type == PTYPE_BOOLEAN:
        need_bytes = (count + 7) // 8
        if need_bytes > n:
            raise ParquetFormatError("truncated PLAIN boolean buffer")
        for i in range(count):
            vals.append(bool((mv[i >> 3] >> (i & 7)) & 1))
        return vals

    for _ in range(count):
        if physical_type == PTYPE_INT32:
            if pos + 4 > n:
                raise ParquetFormatError("truncated PLAIN INT32 buffer")
            vals.append(struct.unpack_from("<i", mv, pos)[0])
            pos += 4
        elif physical_type == PTYPE_INT64:
            if pos + 8 > n:
                raise ParquetFormatError("truncated PLAIN INT64 buffer")
            vals.append(struct.unpack_from("<q", mv, pos)[0])
            pos += 8
        elif physical_type == PTYPE_INT96:
            if pos + 12 > n:
                raise ParquetFormatError("truncated PLAIN INT96 buffer")
            vals.append(bytes(mv[pos : pos + 12]))
            pos += 12
        elif physical_type == PTYPE_FLOAT:
            if pos + 4 > n:
                raise ParquetFormatError("truncated PLAIN FLOAT buffer")
            vals.append(struct.unpack_from("<f", mv, pos)[0])
            pos += 4
        elif physical_type == PTYPE_DOUBLE:
            if pos + 8 > n:
                raise ParquetFormatError("truncated PLAIN DOUBLE buffer")
            vals.append(struct.unpack_from("<d", mv, pos)[0])
            pos += 8
        elif physical_type == PTYPE_BYTE_ARRAY:
            if pos + 4 > n:
                raise ParquetFormatError("truncated PLAIN BYTE_ARRAY length")
            length = struct.unpack_from("<I", mv, pos)[0]
            pos += 4
            if pos + length > n:
                raise ParquetFormatError("truncated PLAIN BYTE_ARRAY payload")
            raw = bytes(mv[pos : pos + length])
            pos += length
            if decode_utf8:
                try:
                    vals.append(raw.decode("utf-8"))
                except UnicodeDecodeError as exc:
                    raise ParquetFormatError(f"invalid UTF-8 string in Parquet column: {exc}") from exc
            else:
                vals.append(raw)
        elif physical_type == PTYPE_FIXED_LEN_BYTE_ARRAY:
            if not type_length or type_length < 0:
                raise ParquetFormatError("missing type_length for FIXED_LEN_BYTE_ARRAY")
            if pos + type_length > n:
                raise ParquetFormatError("truncated PLAIN FIXED_LEN_BYTE_ARRAY payload")
            raw = bytes(mv[pos : pos + type_length])
            pos += type_length
            vals.append(raw.decode("utf-8") if decode_utf8 else raw)
        else:
            raise ParquetFormatError(f"unsupported Parquet physical type {physical_type}")

    return vals


@dataclass
class _SchemaNode:
    name: str
    path: tuple[str, ...]
    physical_type: int | None
    type_length: int | None
    repetition_type: int | None
    converted_type: int | None
    logical_type: dict[int, Any] | None
    cur_def: int
    cur_rep: int
    children: list[_SchemaNode] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0 and self.physical_type is not None

    @property
    def is_utf8(self) -> bool:
        if self.converted_type in (CTYPE_UTF8, CTYPE_ENUM, CTYPE_JSON):
            return True
        if isinstance(self.logical_type, dict):
            # LogicalType union field IDs: 1=STRING, 4=ENUM, 12=JSON
            return any(fid in self.logical_type for fid in (1, 4, 12))
        return False

    @property
    def is_list(self) -> bool:
        if self.converted_type == CTYPE_LIST:
            return True
        if isinstance(self.logical_type, dict) and 3 in self.logical_type:
            # LogicalType union field 3 is LIST.
            return len(self.children) > 0
        return len(self.children) == 1 and self.children[0].repetition_type == REP_REPEATED


def _build_schema_tree(schema_elems: list[dict[int, Any]]) -> _SchemaNode:
    if not schema_elems:
        raise ParquetFormatError("Parquet schema is empty")

    def _walk(idx: int, parent_def: int, parent_rep: int, prefix: tuple[str, ...]) -> tuple[_SchemaNode, int]:
        el = schema_elems[idx]
        raw_name = el.get(4)
        name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name or "")
        rep = el.get(3)
        cur_def = parent_def
        cur_rep = parent_rep
        if idx > 0:
            if rep == REP_OPTIONAL:
                cur_def += 1
            elif rep == REP_REPEATED:
                cur_def += 1
                cur_rep += 1
        path = prefix + ((name,) if idx > 0 else ())
        node = _SchemaNode(
            name=name,
            path=path,
            physical_type=el.get(1),
            type_length=el.get(2),
            repetition_type=rep,
            converted_type=el.get(6),
            logical_type=el.get(10) if isinstance(el.get(10), dict) else None,
            cur_def=cur_def,
            cur_rep=cur_rep,
        )
        num_children = el.get(5)
        nxt = idx + 1
        if num_children:
            for _ in range(int(num_children)):
                if nxt >= len(schema_elems):
                    raise ParquetFormatError("truncated Parquet schema element list")
                child, nxt = _walk(nxt, cur_def, cur_rep, path)
                node.children.append(child)
        return node, nxt

    root, consumed = _walk(0, 0, 0, ())
    if consumed != len(schema_elems):
        raise ParquetFormatError(
            f"Parquet schema tree consumed {consumed} of {len(schema_elems)} elements"
        )
    return root


def _collect_leaves(node: _SchemaNode, out: dict[tuple[str, ...], _SchemaNode]) -> None:
    if node.is_leaf:
        out[node.path] = node
        return
    for child in node.children:
        _collect_leaves(child, out)


def _decode_column_chunk(
    data: memoryview,
    col_meta: dict[int, Any],
    leaf: _SchemaNode,
    *,
    base_offset: int = 0,
) -> tuple[list[int], list[int], list[Any]]:
    """Decode all pages of one ColumnChunk into parallel `(reps, defs, non_null_values)`."""

    ptype = col_meta.get(1)
    if ptype is None:
        raise ParquetFormatError(f"missing physical type for column {leaf.path}")
    codec = int(col_meta.get(4, CODEC_UNCOMPRESSED))
    total_compressed = int(col_meta.get(7, 0))

    offsets = [
        off
        for off in (col_meta.get(11), col_meta.get(9))
        if isinstance(off, int) and off > 0
    ]
    if not offsets:
        raise ParquetFormatError(f"missing page offset for column {leaf.path}")
    start_off = min(offsets) - base_offset
    end_off = start_off + total_compressed
    if start_off < 0 or end_off > len(data):
        raise ParquetFormatError(f"column chunk {leaf.path} extends past file end")

    max_def = leaf.cur_def
    max_rep = leaf.cur_rep
    decode_utf8 = leaf.is_utf8
    type_length = leaf.type_length

    dictionary: list[Any] | None = None
    all_reps: list[int] = []
    all_defs: list[int] = []
    all_values: list[Any] = []

    pos = start_off
    while pos < end_off:
        cr = ThriftCompactReader(data, pos)
        ph = cr.read_struct()
        pos = cr.pos
        ph_type = ph.get(1)
        uncomp_sz = int(ph.get(2, 0))
        comp_sz = int(ph.get(3, 0))
        if comp_sz < 0 or pos + comp_sz > end_off:
            raise ParquetFormatError(f"corrupt page size in column {leaf.path}")
        page_slice = bytes(data[pos : pos + comp_sz])
        pos += comp_sz

        if ph_type == PAGE_DICTIONARY:
            dph = ph.get(7) or {}
            dict_count = int(dph.get(1, 0))
            page_raw = _decompress_payload(page_slice, codec, expected_len=uncomp_sz)
            if len(page_raw) != uncomp_sz:
                raise ParquetFormatError("dictionary page uncompressed size mismatch")
            dictionary = _decode_plain_values(
                page_raw,
                ptype,
                dict_count,
                type_length=type_length,
                decode_utf8=decode_utf8,
            )
            continue

        if ph_type == PAGE_DATA:
            dph = ph.get(5) or {}
            nvals = int(dph.get(1, 0))
            enc = int(dph.get(2, ENC_PLAIN))
            page_raw = _decompress_payload(page_slice, codec, expected_len=uncomp_sz)
            if len(page_raw) != uncomp_sz:
                raise ParquetFormatError("data page v1 uncompressed size mismatch")
            ppos = 0
            if max_rep > 0:
                if ppos + 4 > len(page_raw):
                    raise ParquetFormatError("truncated v1 repetition level length")
                rlen = struct.unpack_from("<I", page_raw, ppos)[0]
                ppos += 4
                reps = decode_rle_bit_packed(
                    memoryview(page_raw)[ppos : ppos + rlen],
                    max_rep.bit_length(),
                    nvals,
                )
                ppos += rlen
            else:
                reps = [0] * nvals

            if max_def > 0:
                if ppos + 4 > len(page_raw):
                    raise ParquetFormatError("truncated v1 definition level length")
                dlen = struct.unpack_from("<I", page_raw, ppos)[0]
                ppos += 4
                defs = decode_rle_bit_packed(
                    memoryview(page_raw)[ppos : ppos + dlen],
                    max_def.bit_length(),
                    nvals,
                )
                ppos += dlen
            else:
                defs = [0] * nvals

            val_buf = memoryview(page_raw)[ppos:]
            is_v2 = False
        elif ph_type == PAGE_DATA_V2:
            dph2 = ph.get(8) or {}
            nvals = int(dph2.get(1, 0))
            enc = int(dph2.get(4, ENC_PLAIN))
            dlen = int(dph2.get(5, 0))
            rlen = int(dph2.get(6, 0))
            is_compressed = bool(dph2.get(7, True))
            ppos = 0
            if rlen + dlen > len(page_slice):
                raise ParquetFormatError("truncated v2 rep/def levels")
            if max_rep > 0 and rlen > 0:
                reps = decode_rle_bit_packed(
                    memoryview(page_slice)[ppos : ppos + rlen],
                    max_rep.bit_length(),
                    nvals,
                )
            else:
                reps = [0] * nvals
            ppos += rlen
            if max_def > 0 and dlen > 0:
                defs = decode_rle_bit_packed(
                    memoryview(page_slice)[ppos : ppos + dlen],
                    max_def.bit_length(),
                    nvals,
                )
            else:
                defs = [0] * nvals
            ppos += dlen
            raw_vals = page_slice[ppos:]
            if is_compressed and codec != CODEC_UNCOMPRESSED:
                expected_val_len = uncomp_sz - rlen - dlen
                if expected_val_len < 0 and codec == CODEC_ZSTD:
                    raise ParquetFormatError(
                        f"corrupt v2 page uncompressed size {uncomp_sz} smaller than levels {rlen + dlen}"
                    )
                raw_vals = _decompress_payload(
                    raw_vals,
                    codec,
                    expected_len=expected_val_len if expected_val_len >= 0 else None,
                )
            val_buf = memoryview(raw_vals)
            is_v2 = True
        elif ph_type == PAGE_INDEX:
            continue
        else:
            raise ParquetFormatError(f"unsupported Parquet page type {ph_type}")

        non_null = sum(1 for d in defs if d == max_def)
        if enc == ENC_PLAIN:
            decoded = _decode_plain_values(
                val_buf,
                ptype,
                non_null,
                type_length=type_length,
                decode_utf8=decode_utf8,
            )
        elif enc in (ENC_PLAIN_DICTIONARY, ENC_RLE_DICTIONARY):
            if dictionary is None:
                raise ParquetFormatError(
                    f"dictionary-encoded page in {leaf.path} appeared before dictionary page"
                )
            if non_null == 0:
                decoded = []
            else:
                if len(val_buf) < 1:
                    raise ParquetFormatError("missing bit-width byte for dictionary indices")
                bw = val_buf[0]
                idxs = decode_rle_bit_packed(val_buf[1:], bw, non_null)
                dict_len = len(dictionary)
                decoded = []
                for idx in idxs:
                    if idx < 0 or idx >= dict_len:
                        raise ParquetFormatError(
                            f"dictionary index {idx} out of range (size {dict_len}) in {leaf.path}"
                        )
                    decoded.append(dictionary[idx])
        elif enc == ENC_RLE and ptype == PTYPE_BOOLEAN:
            if non_null == 0:
                decoded = []
            else:
                if is_v2:
                    bits = decode_rle_bit_packed(val_buf, 1, non_null)
                else:
                    if len(val_buf) < 4:
                        raise ParquetFormatError("truncated RLE boolean length")
                    blen = struct.unpack_from("<I", val_buf, 0)[0]
                    bits = decode_rle_bit_packed(val_buf[4 : 4 + blen], 1, non_null)
                decoded = [bool(b) for b in bits]
        else:
            raise ParquetFormatError(
                f"unsupported Parquet encoding {enc} for physical type {ptype} in {leaf.path}"
            )

        all_reps.extend(reps)
        all_defs.extend(defs)
        all_values.extend(decoded)

    return all_reps, all_defs, all_values


def _collect_leaf_paths(node: _SchemaNode) -> list[tuple[str, ...]]:
    leaf_map: dict[tuple[str, ...], _SchemaNode] = {}
    _collect_leaves(node, leaf_map)
    return list(leaf_map.keys())


def _reconstruct_node(
    node: _SchemaNode,
    leaf_slices: dict[tuple[str, ...], list[tuple[int, int, Any]]],
    parent_def: int = 0,
) -> Any:
    """Recursively reconstruct a Parquet Dremel subtree for one instance."""

    if node.is_leaf:
        entries = leaf_slices[node.path]
        if node.repetition_type == REP_REPEATED:
            if len(entries) == 1 and entries[0][1] < node.cur_def:
                return None if entries[0][1] < parent_def else []
            return [v if d == node.cur_def else None for _, d, v in entries]
        _, d, v = entries[0]
        return v if d == node.cur_def else None

    leaf_paths = _collect_leaf_paths(node)
    if not leaf_paths:
        return [] if node.is_list else {}

    if node.is_list:
        list_def = node.cur_def
        if len(node.children) == 1 and node.children[0].repetition_type == REP_REPEATED:
            rep_node = node.children[0]
            elem_node = rep_node.children[0] if len(rep_node.children) == 1 else rep_node
        else:
            rep_node = node
            elem_node = node
        rep_def = rep_node.cur_def
        rep_level = rep_node.cur_rep
        elem_def = elem_node.cur_def

        first_d = leaf_slices[leaf_paths[0]][0][1]
        if first_d < list_def:
            return None
        if first_d < rep_def:
            return []

        num_elems: int | None = None
        per_leaf_groups: dict[tuple[str, ...], list[list[tuple[int, int, Any]]]] = {}
        for lp in leaf_paths:
            groups: list[list[tuple[int, int, Any]]] = []
            for entry in leaf_slices[lp]:
                if not groups or entry[0] <= rep_level:
                    groups.append([entry])
                else:
                    groups[-1].append(entry)
            if num_elems is None:
                num_elems = len(groups)
            elif len(groups) != num_elems:
                raise ParquetFormatError(f"inconsistent list element counts under {node.path}")
            per_leaf_groups[lp] = groups

        out: list[Any] = []
        for ei in range(num_elems or 0):
            elem_slices = {lp: per_leaf_groups[lp][ei] for lp in leaf_paths}
            if elem_node is rep_node:
                if elem_node.is_leaf:
                    _, d, v = elem_slices[elem_node.path][0]
                    out.append(v if d == elem_node.cur_def else None)
                else:
                    out.append({
                        ch.name: _reconstruct_node(ch, elem_slices, rep_def)
                        for ch in elem_node.children
                    })
            else:
                if elem_node.repetition_type == REP_OPTIONAL and all(
                    elem_slices[lp][0][1] < elem_def for lp in leaf_paths
                ):
                    out.append(None)
                else:
                    out.append(_reconstruct_node(elem_node, elem_slices, rep_def))
        return out

    if node.repetition_type == REP_OPTIONAL and all(
        leaf_slices[lp][0][1] < node.cur_def for lp in leaf_paths
    ):
        return None
    return {
        ch.name: _reconstruct_node(ch, leaf_slices, node.cur_def)
        for ch in node.children
    }


def _reconstruct_column(
    col_node: _SchemaNode,
    col_data: dict[tuple[str, ...], tuple[list[int], list[int], list[Any]]],
    num_rows: int,
) -> list[Any]:
    """Reconstruct a top-level Parquet column (scalar, nested LIST, or nested STRUCT)."""

    if num_rows == 0:
        return []

    if col_node.is_leaf and col_node.repetition_type != REP_REPEATED:
        _, defs, values = col_data[col_node.path]
        max_def = col_node.cur_def
        it = iter(values)
        return [next(it) if d == max_def else None for d in defs]

    leaf_map: dict[tuple[str, ...], _SchemaNode] = {}
    _collect_leaves(col_node, leaf_map)
    if not leaf_map:
        return [([] if col_node.is_list else {}) for _ in range(num_rows)]

    row_slices: dict[tuple[str, ...], list[list[tuple[int, int, Any]]]] = {}
    for lp, ln in leaf_map.items():
        reps, defs, values = col_data[lp]
        max_def = ln.cur_def
        it = iter(values)
        rows_for_leaf: list[list[tuple[int, int, Any]]] = []
        for r, d in zip(reps, defs):
            val = next(it) if d == max_def else None
            if r == 0 or not rows_for_leaf:
                rows_for_leaf.append([(r, d, val)])
            else:
                rows_for_leaf[-1].append((r, d, val))
        if len(rows_for_leaf) != num_rows:
            raise ParquetFormatError(
                f"column {lp} decoded {len(rows_for_leaf)} rows, expected {num_rows}"
            )
        row_slices[lp] = rows_for_leaf

    return [
        _reconstruct_node(col_node, {lp: row_slices[lp][row_idx] for lp in leaf_map})
        for row_idx in range(num_rows)
    ]


def _reconstruct_leaf_rows(
    leaf: _SchemaNode,
    reps: list[int],
    defs: list[int],
    values: list[Any],
) -> list[Any]:
    max_def = leaf.cur_def
    it = iter(values)
    return [next(it) if d == max_def else None for d in defs]


def _reconstruct_list_column(
    list_node: _SchemaNode,
    col_data: dict[tuple[str, ...], tuple[list[int], list[int], list[Any]]],
    num_rows: int,
) -> list[Any]:
    return _reconstruct_column(list_node, col_data, num_rows)


def _reconstruct_struct_column(
    struct_node: _SchemaNode,
    col_data: dict[tuple[str, ...], tuple[list[int], list[int], list[Any]]],
    num_rows: int,
) -> list[Any]:
    return _reconstruct_column(struct_node, col_data, num_rows)


def read_parquet_bytes_stdlib(data: bytes | bytearray | memoryview) -> list[dict[str, Any]]:
    """Decode a Parquet byte buffer into row dicts using pure Python stdlib."""

    mv = memoryview(data)
    if len(mv) < 12:
        raise ParquetFormatError("file too short to be valid Parquet")
    if bytes(mv[:4]) != PARQUET_MAGIC or bytes(mv[-4:]) != PARQUET_MAGIC:
        raise ParquetFormatError("invalid Parquet magic header or footer (expected PAR1)")

    footer_len = struct.unpack_from("<I", mv, len(mv) - 8)[0]
    if footer_len <= 0 or 8 + footer_len + 4 > len(mv):
        raise ParquetFormatError(f"invalid Parquet footer length {footer_len}")

    footer_start = len(mv) - 8 - footer_len
    meta = ThriftCompactReader(mv[footer_start : len(mv) - 8]).read_struct()

    schema_elems = meta.get(2) or []
    root = _build_schema_tree(schema_elems)
    leaf_nodes: dict[tuple[str, ...], _SchemaNode] = {}
    _collect_leaves(root, leaf_nodes)

    total_rows_expected = int(meta.get(3, 0))
    row_groups = meta.get(4) or []
    all_rows: list[dict[str, Any]] = []

    for rg in row_groups:
        rg_rows = int(rg.get(3, 0))
        col_data: dict[tuple[str, ...], tuple[list[int], list[int], list[Any]]] = {}
        for col in rg.get(1) or []:
            cm = col.get(3) or {}
            raw_path = cm.get(3) or []
            path = tuple(p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in raw_path)
            leaf = leaf_nodes.get(path)
            if leaf is None:
                raise ParquetFormatError(f"column {path} missing from Parquet schema")
            col_data[path] = _decode_column_chunk(mv, cm, leaf)

        top_cols: dict[str, list[Any]] = {}
        for child in root.children:
            if child.is_leaf:
                reps, defs, values = col_data[child.path]
                if child.repetition_type == REP_REPEATED:
                    top_cols[child.name] = _reconstruct_list_column(child, col_data, rg_rows)
                else:
                    top_cols[child.name] = _reconstruct_leaf_rows(child, reps, defs, values)
            elif child.is_list or any(c.repetition_type == REP_REPEATED for c in child.children):
                top_cols[child.name] = _reconstruct_list_column(child, col_data, rg_rows)
            else:
                top_cols[child.name] = _reconstruct_struct_column(child, col_data, rg_rows)

        for idx in range(rg_rows):
            row_dict: dict[str, Any] = {}
            for name, col_vals in top_cols.items():
                if idx >= len(col_vals):
                    raise ParquetFormatError(
                        f"column {name!r} decoded {len(col_vals)} rows, expected {rg_rows}"
                    )
                row_dict[name] = col_vals[idx]
            all_rows.append(row_dict)

    if total_rows_expected and len(all_rows) != total_rows_expected:
        raise ParquetFormatError(
            f"Parquet row count mismatch: footer says {total_rows_expected}, decoded {len(all_rows)}"
        )
    return all_rows


def read_parquet_bytes(
    data: bytes | bytearray | memoryview,
    *,
    force_stdlib: bool = False,
) -> list[dict[str, Any]]:
    """Decode Parquet bytes using `pyarrow` if installed, else pure-stdlib reader."""

    mv = memoryview(data)
    if len(mv) < 12 or bytes(mv[:4]) != PARQUET_MAGIC or bytes(mv[-4:]) != PARQUET_MAGIC:
        raise ParquetFormatError("invalid Parquet magic header or footer (expected PAR1)")

    if not force_stdlib:
        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            table = pq.read_table(pa.BufferReader(bytes(mv)))
            return table.to_pylist()
        except ImportError:
            pass

    return read_parquet_bytes_stdlib(mv)


def read_parquet_file(path: Path, *, force_stdlib: bool = False) -> list[dict[str, Any]]:
    """Read and decode a `.parquet` file into a list of row dicts."""

    return read_parquet_bytes(Path(path).read_bytes(), force_stdlib=force_stdlib)


@dataclass(frozen=True)
class ParquetRowGroupMeta:
    """Metadata summary for one row group read from a Parquet footer."""

    index: int
    num_rows: int
    total_byte_size: int


@dataclass(frozen=True)
class ParquetFileMeta:
    """Metadata summary parsed from a Parquet file footer without loading data pages."""

    num_rows: int
    column_names: tuple[str, ...]
    row_groups: tuple[ParquetRowGroupMeta, ...]


def _read_parquet_footer_stdlib(path: Path) -> tuple[dict[int, Any], _SchemaNode, dict[tuple[str, ...], _SchemaNode]]:
    """Seek directly to the Parquet footer and parse Thrift FileMetaData + schema."""

    file_path = Path(path)
    file_size = file_path.stat().st_size
    if file_size < 12:
        raise ParquetFormatError("file too short to be valid Parquet")
    with file_path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(file_size - 8)
        tail = fh.read(8)
        if head != PARQUET_MAGIC or tail[4:] != PARQUET_MAGIC:
            raise ParquetFormatError("invalid Parquet magic header or footer (expected PAR1)")
        footer_len = struct.unpack_from("<I", tail, 0)[0]
        if footer_len <= 0 or 8 + footer_len + 4 > file_size:
            raise ParquetFormatError(f"invalid Parquet footer length {footer_len}")
        fh.seek(file_size - 8 - footer_len)
        footer_bytes = fh.read(footer_len)
    meta = ThriftCompactReader(footer_bytes).read_struct()
    schema_elems = meta.get(2) or []
    root = _build_schema_tree(schema_elems)
    leaf_nodes: dict[tuple[str, ...], _SchemaNode] = {}
    _collect_leaves(root, leaf_nodes)
    return meta, root, leaf_nodes


def _close_parquet_file(pf: Any) -> None:
    close_fn = getattr(pf, "close", None)
    if callable(close_fn):
        close_fn()


def read_parquet_metadata(path: Path, *, force_stdlib: bool = False) -> ParquetFileMeta:
    """Inspect Parquet row-group counts and column names without loading data pages."""

    file_path = Path(path)
    if not force_stdlib:
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            pf = pq.ParquetFile(str(file_path))
            try:
                md = pf.metadata
                rgs = tuple(
                    ParquetRowGroupMeta(
                        index=i,
                        num_rows=int(md.row_group(i).num_rows),
                        total_byte_size=int(md.row_group(i).total_byte_size),
                    )
                    for i in range(md.num_row_groups)
                )
                return ParquetFileMeta(
                    num_rows=int(md.num_rows),
                    column_names=tuple(pf.schema_arrow.names),
                    row_groups=rgs,
                )
            finally:
                _close_parquet_file(pf)
        except ImportError:
            pass

    meta, root, _ = _read_parquet_footer_stdlib(file_path)
    raw_rgs = meta.get(4) or []
    rgs = tuple(
        ParquetRowGroupMeta(
            index=i,
            num_rows=int(rg.get(3, 0)),
            total_byte_size=int(rg.get(2, 0)),
        )
        for i, rg in enumerate(raw_rgs)
    )
    return ParquetFileMeta(
        num_rows=int(meta.get(3, 0)),
        column_names=tuple(child.name for child in root.children),
        row_groups=rgs,
    )


def read_parquet_row_group(
    path: Path,
    row_group_idx: int,
    *,
    columns: list[str] | tuple[str, ...] | None = None,
    force_stdlib: bool = False,
) -> list[dict[str, Any]]:
    """Decode exactly one row group from disk, reading only its selected column chunks."""

    file_path = Path(path)
    if not force_stdlib:
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            pf = pq.ParquetFile(str(file_path))
            try:
                if row_group_idx < 0 or row_group_idx >= pf.metadata.num_row_groups:
                    raise IndexError(f"row_group_idx {row_group_idx} out of range")
                if columns is not None:
                    req_cols = list(columns)
                    schema_cols = set(pf.schema_arrow.names)
                    col_list = [c for c in req_cols if c in schema_cols]
                    if req_cols and not col_list:
                        raise ValueError(
                            f"none of the requested columns {req_cols} exist in {file_path} "
                            f"(schema: {sorted(schema_cols)})"
                        )
                else:
                    col_list = None
                table = pf.read_row_group(row_group_idx, columns=col_list)
                return table.to_pylist()
            finally:
                _close_parquet_file(pf)
        except ImportError:
            pass

    meta, root, leaf_nodes = _read_parquet_footer_stdlib(file_path)
    row_groups = meta.get(4) or []
    if row_group_idx < 0 or row_group_idx >= len(row_groups):
        raise IndexError(
            f"row_group_idx {row_group_idx} out of range for {len(row_groups)} row group(s)"
        )
    rg = row_groups[row_group_idx]
    rg_rows = int(rg.get(3, 0))
    selected_children = (
        [c for c in root.children if c.name in set(columns)]
        if columns is not None
        else list(root.children)
    )
    selected_top = {c.name for c in selected_children}
    col_data: dict[tuple[str, ...], tuple[list[int], list[int], list[Any]]] = {}

    with file_path.open("rb") as fh:
        for col in rg.get(1) or []:
            cm = col.get(3) or {}
            raw_path = cm.get(3) or []
            col_path = tuple(p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in raw_path)
            if not col_path or col_path[0] not in selected_top:
                continue
            leaf = leaf_nodes.get(col_path)
            if leaf is None:
                raise ParquetFormatError(f"column {col_path} missing from Parquet schema")
            total_compressed = int(cm.get(7, 0))
            offsets = [
                off
                for off in (cm.get(11), cm.get(9))
                if isinstance(off, int) and off > 0
            ]
            if not offsets:
                raise ParquetFormatError(f"missing page offset for column {leaf.path}")
            start_off = min(offsets)
            fh.seek(start_off)
            chunk_bytes = fh.read(total_compressed)
            if len(chunk_bytes) != total_compressed:
                raise ParquetFormatError(f"column chunk {leaf.path} extends past file end")
            col_data[col_path] = _decode_column_chunk(
                memoryview(chunk_bytes),
                cm,
                leaf,
                base_offset=start_off,
            )

    top_cols: dict[str, list[Any]] = {}
    for child in selected_children:
        if child.is_leaf:
            reps, defs, values = col_data[child.path]
            if child.repetition_type == REP_REPEATED:
                top_cols[child.name] = _reconstruct_list_column(child, col_data, rg_rows)
            else:
                top_cols[child.name] = _reconstruct_leaf_rows(child, reps, defs, values)
        elif child.is_list or any(c.repetition_type == REP_REPEATED for c in child.children):
            top_cols[child.name] = _reconstruct_list_column(child, col_data, rg_rows)
        else:
            top_cols[child.name] = _reconstruct_struct_column(child, col_data, rg_rows)

    rows: list[dict[str, Any]] = []
    for idx in range(rg_rows):
        row_dict: dict[str, Any] = {}
        for name, col_vals in top_cols.items():
            if idx >= len(col_vals):
                raise ParquetFormatError(
                    f"column {name!r} decoded {len(col_vals)} rows, expected {rg_rows}"
                )
            row_dict[name] = col_vals[idx]
        rows.append(row_dict)
    return rows
