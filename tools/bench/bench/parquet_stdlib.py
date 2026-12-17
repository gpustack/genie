"""Pure-stdlib Snappy + Thrift Compact + Parquet reader with optional pyarrow fast path.

Supports Parquet v1/v2 data pages, dictionary pages (`PLAIN`, `PLAIN_DICTIONARY`,
`RLE_DICTIONARY`, `RLE`), `UNCOMPRESSED` and `SNAPPY` block codecs, primitive
types (`BOOLEAN`, `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BYTE_ARRAY`,
`FIXED_LEN_BYTE_ARRAY`), and Dremel nested `LIST` / `STRUCT` reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Any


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


def _decompress_payload(raw: bytes, codec: int) -> bytes:
    if codec == CODEC_UNCOMPRESSED:
        return raw
    if codec == CODEC_SNAPPY:
        return snappy_decompress(raw)
    raise UnsupportedParquetCodecError(
        f"unsupported Parquet compression codec {codec} (supported: UNCOMPRESSED=0, SNAPPY=1)"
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
    start_off = min(offsets)
    end_off = start_off + total_compressed
    if end_off > len(data):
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
            page_raw = _decompress_payload(page_slice, codec)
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
            page_raw = _decompress_payload(page_slice, codec)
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
                raw_vals = _decompress_payload(raw_vals, codec)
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
    """Reconstruct a top-level LIST column (scalar or struct elements) from Dremel levels."""

    list_def = list_node.cur_def
    # Determine repeated node and element node (standard 3-level or 2-level Parquet LIST).
    if len(list_node.children) == 1 and list_node.children[0].repetition_type == REP_REPEATED:
        rep_node = list_node.children[0]
        rep_def = rep_node.cur_def
        if len(rep_node.children) == 1:
            elem_node = rep_node.children[0]
        else:
            elem_node = rep_node
    else:
        rep_node = list_node
        rep_def = list_node.cur_def
        elem_node = list_node
    elem_def = elem_node.cur_def

    leaf_nodes: list[_SchemaNode] = []
    if elem_node.is_leaf:
        leaf_nodes.append(elem_node)
    else:
        for ch in elem_node.children:
            if ch.is_leaf:
                leaf_nodes.append(ch)
            else:
                leaf_map: dict[tuple[str, ...], _SchemaNode] = {}
                _collect_leaves(ch, leaf_map)
                leaf_nodes.extend(leaf_map.values())

    if not leaf_nodes:
        return [[] for _ in range(num_rows)]

    # Decode each leaf into per-row lists of (def_level, value).
    per_leaf_lists: list[list[list[tuple[int, Any]] | None]] = []
    for ln in leaf_nodes:
        reps, defs, values = col_data[ln.path]
        max_def = ln.cur_def
        it = iter(values)
        rows_for_leaf: list[list[tuple[int, Any]] | None] = []
        cur_list: list[tuple[int, Any]] | None = None
        has_started = False
        for r, d in zip(reps, defs):
            val = next(it) if d == max_def else None
            if r == 0:
                if has_started:
                    rows_for_leaf.append(cur_list)
                has_started = True
                if d < list_def:
                    cur_list = None
                elif d < rep_def:
                    cur_list = []
                else:
                    cur_list = [(d, val)]
            else:
                if cur_list is None:
                    cur_list = []
                cur_list.append((d, val))
        if has_started:
            rows_for_leaf.append(cur_list)
        per_leaf_lists.append(rows_for_leaf)

    if elem_node.is_leaf:
        out_rows: list[Any] = []
        for row_items in per_leaf_lists[0]:
            if row_items is None:
                out_rows.append(None)
            else:
                out_rows.append([val for _, val in row_items])
        return out_rows

    # Element is a struct with len(leaf_nodes) fields.
    field_names = [ln.name for ln in leaf_nodes]
    out_struct_rows: list[Any] = []
    for row_idx in range(num_rows):
        first_list = per_leaf_lists[0][row_idx]
        if first_list is None:
            out_struct_rows.append(None)
            continue
        elems: list[dict[str, Any] | None] = []
        for elem_idx in range(len(first_list)):
            # Check if element itself is null (all leaves below elem_def)
            if elem_node.repetition_type == REP_OPTIONAL and all(
                per_leaf_lists[li][row_idx][elem_idx][0] < elem_def  # type: ignore[index]
                for li in range(len(leaf_nodes))
            ):
                elems.append(None)
            else:
                elems.append({
                    field_names[li]: per_leaf_lists[li][row_idx][elem_idx][1]  # type: ignore[index]
                    for li in range(len(leaf_nodes))
                })
        out_struct_rows.append(elems)
    return out_struct_rows


def _reconstruct_struct_column(
    struct_node: _SchemaNode,
    col_data: dict[tuple[str, ...], tuple[list[int], list[int], list[Any]]],
    num_rows: int,
) -> list[Any]:
    struct_def = struct_node.cur_def
    leaf_map: dict[tuple[str, ...], _SchemaNode] = {}
    _collect_leaves(struct_node, leaf_map)
    leaves = list(leaf_map.values())
    if not leaves:
        return [{} for _ in range(num_rows)]

    leaf_defs: list[list[int]] = []
    leaf_vals: list[list[Any]] = []
    for ln in leaves:
        _, defs, values = col_data[ln.path]
        leaf_defs.append(defs)
        leaf_vals.append(_reconstruct_leaf_rows(ln, [], defs, values))

    out: list[Any] = []
    for row_idx in range(num_rows):
        if struct_node.repetition_type == REP_OPTIONAL and all(
            leaf_defs[li][row_idx] < struct_def for li in range(len(leaves))
        ):
            out.append(None)
        else:
            out.append({
                leaves[li].name: leaf_vals[li][row_idx]
                for li in range(len(leaves))
            })
    return out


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
